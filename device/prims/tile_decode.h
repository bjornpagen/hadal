// SPDX-License-Identifier: AGPL-3.0-only
//
// Unified compile-time WeightTileDecoder concept and Bf16Tile pass-through: lets the persistent megakernel and prefill
// GEMMs instantiate identically across Tier A NVFP4, Tier B Official FP8 E4M3FN, per-channel INT8 dense, and lossless
// BF16 weight tiers with zero runtime dispatch.
#pragma once

#include "prims/fp8_e4m3.h"
#include "prims/int8_tile.h"
#include "prims/nvfp4.h"

namespace engine::device::prims {

namespace detail {

template<class A, class B>
inline constexpr bool same_type = false;

template<class A>
inline constexpr bool same_type<A, A> = true;

template<class A, class B>
concept SameAs = same_type<A, B>;

}

// A byte tile packs each m16n8k16 A fragment into two consecutive words. Only the byte decoding and scale granularity differ.
template<class Format>
struct ByteTile {
	static constexpr int bits_per_element = 8, k_steps_per_chunk = 2, tile_rows = 128;
	static constexpr int tile_k_per_chunk = 16 * k_steps_per_chunk, scale_block = Format::scale_block;
	struct Decoded { AFragment step[k_steps_per_chunk]; };
	struct StepScale {};
	using EpilogueScale = typename Format::EpilogueScale;

	template<auto Word>
	[[nodiscard]] static constexpr auto expand(Chunk chunk) -> Decoded {
		Decoded decoded{};
#pragma unroll
		for (auto step = 0UZ; step < k_steps_per_chunk; ++step) {
			auto const lo = Word(chunk.word[2 * step]), hi = Word(chunk.word[2 * step + 1]);
			decoded.step[step] = {.reg = {lo.lo.bits, lo.hi.bits, hi.lo.bits, hi.hi.bits}};
		}
		return decoded;
	}

	[[nodiscard]] static constexpr auto decode_model(Chunk chunk) -> Decoded { return expand<Format::model_word>(chunk); }
	[[nodiscard]] static constexpr auto apply_step_scale_model(AFragment value, StepScale const&) -> AFragment { return value; }
	[[nodiscard]] static constexpr auto apply_epilogue(Accumulator acc, EpilogueScale const& scale) -> Accumulator {
#pragma unroll
		for (int i = 0; i < 4; ++i) {
			if constexpr (requires { scale.block_scale; }) { acc.reg[i] *= scale.block_scale; }
			else { acc.reg[i] *= i < 2 ? scale.row_top : scale.row_bottom; }
		}
		return acc;
	}

#if defined(__CUDA_ARCH__)
	[[nodiscard]] __attribute__((device)) static auto decode(Chunk chunk) -> Decoded { return expand<Format::device_word>(chunk); }
	[[nodiscard]] __attribute__((device)) static auto apply_step_scale(AFragment value, StepScale const&) -> AFragment { return value; }
#endif
};

using Int8PerChanTile = ByteTile<Int8Channels>;
using Fp8E4m3Tile = ByteTile<E4m3Blocks>;

/** Lossless BF16 tile decoder: 16 bytes per lane already hold one complete m16n8k16 AFragment (K = 16). */
struct Bf16Tile {
	static constexpr int bits_per_element = 16;
	static constexpr int k_steps_per_chunk = 1;
	static constexpr int tile_rows = 128;
	static constexpr int tile_k_per_chunk = 16 * k_steps_per_chunk;

	struct Decoded {
		AFragment step[k_steps_per_chunk];
	};

	struct StepScale {};

	struct EpilogueScale {};

	[[nodiscard]] static constexpr auto decode_model(Chunk chunk) -> Decoded {
		return {.step = {{.reg = {chunk.word[0], chunk.word[1], chunk.word[2], chunk.word[3]}}}};
	}

	[[nodiscard]] static constexpr auto apply_step_scale_model(AFragment fragment, StepScale const&) -> AFragment {
		return fragment;
	}

	[[nodiscard]] static constexpr auto apply_epilogue(Accumulator accumulator, EpilogueScale const&) -> Accumulator {
		return accumulator;
	}

#if defined(__CUDA_ARCH__)
	[[nodiscard]] __attribute__((device)) static auto decode(Chunk chunk) -> Decoded {
		return decode_model(chunk);
	}

	[[nodiscard]] __attribute__((device)) static auto apply_step_scale(AFragment fragment, StepScale const&) -> AFragment {
		return fragment;
	}
#endif
};

/**
 * Structural contract every compile-time weight-tile decoder satisfies: turns one lane's 16-byte Chunk into
 * `k_steps_per_chunk` m16n8k16 AFragments, applies any per-k16-step scale before mma, and applies any block, channel,
 * or tensor scale at the FP32 accumulator epilogue.
 */
template<class D>
concept WeightTileDecoder =
    requires(Chunk chunk, AFragment fragment, typename D::StepScale const& step_scale, Accumulator acc,
	         typename D::EpilogueScale const& epilogue_scale) {
	    { +D::bits_per_element } -> detail::SameAs<int>;
	    { +D::k_steps_per_chunk } -> detail::SameAs<int>;
	    { +D::tile_rows } -> detail::SameAs<int>;
	    { +D::tile_k_per_chunk } -> detail::SameAs<int>;
	    typename D::Decoded;
	    typename D::StepScale;
	    typename D::EpilogueScale;
	    { D::decode_model(chunk) } -> detail::SameAs<typename D::Decoded>;
	    { D::apply_step_scale_model(fragment, step_scale) } -> detail::SameAs<AFragment>;
	    { D::apply_epilogue(acc, epilogue_scale) } -> detail::SameAs<Accumulator>;
#if defined(__CUDA_ARCH__)
	    { D::decode(chunk) } -> detail::SameAs<typename D::Decoded>;
	    { D::apply_step_scale(fragment, step_scale) } -> detail::SameAs<AFragment>;
#endif
    } &&
    (D::bits_per_element * D::k_steps_per_chunk == 16) && (D::tile_k_per_chunk == 16 * D::k_steps_per_chunk) &&
    (sizeof(typename D::Decoded) == static_cast<decltype(sizeof(0))>(D::k_steps_per_chunk) * sizeof(AFragment));

static_assert(WeightTileDecoder<NvFp4Tile>, "NvFp4Tile must satisfy WeightTileDecoder");
static_assert(WeightTileDecoder<Fp8E4m3Tile>, "Fp8E4m3Tile must satisfy WeightTileDecoder");
static_assert(WeightTileDecoder<Int8PerChanTile>, "Int8PerChanTile must satisfy WeightTileDecoder");
static_assert(WeightTileDecoder<Bf16Tile>, "Bf16Tile must satisfy WeightTileDecoder");

/** Structural scale-classification concepts for compile-time decoder dispatch without nominal type allowlists. */
template<class D>
concept HasGroup16StepScale = WeightTileDecoder<D> && requires(typename D::StepScale s) {
	{ s.row_top } -> detail::SameAs<E4m3&>;
	{ s.row_bottom } -> detail::SameAs<E4m3&>;
};

template<class D>
concept HasPerChannelEpilogue = WeightTileDecoder<D> && requires(typename D::EpilogueScale s) {
	{ s.row_top } -> detail::SameAs<float&>;
	{ s.row_bottom } -> detail::SameAs<float&>;
};

template<class D>
concept HasTensorScale2Epilogue = WeightTileDecoder<D> && requires(typename D::EpilogueScale s) {
	{ s.scale_2 } -> detail::SameAs<float&>;
};

template<class D>
concept HasBlockScaleEpilogue = WeightTileDecoder<D> && requires(typename D::EpilogueScale s) {
	{ s.block_scale } -> detail::SameAs<float&>;
};

static_assert(HasGroup16StepScale<NvFp4Tile> && HasTensorScale2Epilogue<NvFp4Tile>);
static_assert(!HasBlockScaleEpilogue<NvFp4Tile> && !HasPerChannelEpilogue<NvFp4Tile>);
static_assert(HasBlockScaleEpilogue<Fp8E4m3Tile> && !HasGroup16StepScale<Fp8E4m3Tile>);
static_assert(HasPerChannelEpilogue<Int8PerChanTile> && !HasBlockScaleEpilogue<Int8PerChanTile>);
static_assert(!HasGroup16StepScale<Bf16Tile> && !HasPerChannelEpilogue<Bf16Tile> && !HasTensorScale2Epilogue<Bf16Tile> &&
              !HasBlockScaleEpilogue<Bf16Tile>);

/** Compile-time baker-pack -> device-unpack roundtrip proof across all 4 WeightTileDecoder tiers. */
[[nodiscard]] consteval auto verify_all_decoders_roundtrip() -> bool {
	// 1. Bf16Tile pass-through: 4 packed Bf16x2 words survive bit-identically.
	Bf16 const bf_vals[8] = {round_to_bf16(-3.5F), round_to_bf16(0.0F), round_to_bf16(-0.0F), round_to_bf16(0.25F),
	                         round_to_bf16(1.0F),  round_to_bf16(-1.5F), round_to_bf16(42.0F), round_to_bf16(448.0F)};
	Chunk const bf_chunk = {.word = {pack(bf_vals[0], bf_vals[1]).bits, pack(bf_vals[2], bf_vals[3]).bits,
	                                 pack(bf_vals[4], bf_vals[5]).bits, pack(bf_vals[6], bf_vals[7]).bits}};
	auto const bf_dec = Bf16Tile::decode_model(bf_chunk);
	for (decltype(sizeof(0)) r = 0; r < 4; ++r) {
		if (bf_dec.step[0].reg[r] != bf_chunk.word[r]) { return false; }
	}
	if (Bf16Tile::apply_step_scale_model(bf_dec.step[0], {}).reg[0] != bf_chunk.word[0]) { return false; }

	// 2. Int8PerChanTile: signed boundary values (-128..+127) + per-channel epilogue scale.
	signed char const i8[16] = {-128, -127, -64, -1, 0, 1, 63, 127, -42, 42, -17, 17, -100, 100, -2, 2};
	Chunk const i8_chunk = {.word = {pack_int8_x4(i8[0], i8[1], i8[2], i8[3]), pack_int8_x4(i8[4], i8[5], i8[6], i8[7]),
	                                 pack_int8_x4(i8[8], i8[9], i8[10], i8[11]), pack_int8_x4(i8[12], i8[13], i8[14], i8[15])}};
	auto const i8_dec = Int8PerChanTile::decode_model(i8_chunk);
	for (decltype(sizeof(0)) s = 0; s < 2; ++s) {
		for (decltype(sizeof(0)) r = 0; r < 4; ++r) {
			decltype(sizeof(0)) const base = s * 8 + r * 2;
			if (i8_dec.step[s].reg[r] != pack(to_bf16(i8[base]), to_bf16(i8[base + 1])).bits) { return false; }
		}
	}
	Accumulator const i8_ep = Int8PerChanTile::apply_epilogue({.reg = {2.0F, -4.0F, 6.0F, -8.0F}}, {.row_top = 0.5F, .row_bottom = -0.25F});
	if (i8_ep.reg[0] != 1.0F || i8_ep.reg[1] != -2.0F || i8_ep.reg[2] != -1.5F || i8_ep.reg[3] != 2.0F) { return false; }

	// 3. Fp8E4m3Tile: +-0, subnormals, min normal, +-1, +-max finite (448.0) + block scale epilogue.
	E4m3 const fp8[16] = {{0x00}, {0x80}, {0x01}, {0x81}, {0x07}, {0x08}, {0x38}, {0xb8},
	                      {0x3c}, {0xbc}, {0x40}, {0xc0}, {0x7e}, {0xfe}, {0x55}, {0xd5}};
	Chunk const fp8_chunk = {.word = {pack_e4m3_x4_bytes(fp8[0], fp8[1], fp8[2], fp8[3]),
	                                  pack_e4m3_x4_bytes(fp8[4], fp8[5], fp8[6], fp8[7]),
	                                  pack_e4m3_x4_bytes(fp8[8], fp8[9], fp8[10], fp8[11]),
	                                  pack_e4m3_x4_bytes(fp8[12], fp8[13], fp8[14], fp8[15])}};
	auto const fp8_dec = Fp8E4m3Tile::decode_model(fp8_chunk);
	for (decltype(sizeof(0)) s = 0; s < 2; ++s) {
		for (decltype(sizeof(0)) r = 0; r < 4; ++r) {
			decltype(sizeof(0)) const base = s * 8 + r * 2;
			if (fp8_dec.step[s].reg[r] != pack(to_bf16(fp8[base]), to_bf16(fp8[base + 1])).bits) { return false; }
		}
	}
	Accumulator const fp8_ep = Fp8E4m3Tile::apply_epilogue({.reg = {2.0F, -4.0F, 6.0F, -8.0F}}, {.block_scale = 0.25F});
	if (fp8_ep.reg[0] != 0.5F || fp8_ep.reg[1] != -1.0F || fp8_ep.reg[2] != 1.5F || fp8_ep.reg[3] != -2.0F) { return false; }

	// 4. NvFp4Tile: all 16 E2M1 codes across 4 steps + group-16 E4M3 step scale + scale_2 epilogue.
	Chunk nv_chunk{};
	for (decltype(sizeof(0)) s = 0; s < 4; ++s) {
		unsigned char const b = static_cast<unsigned char>((s * 4) & 0xfU);
		nv_chunk.word[s] = encode_nvfp4_fragment(
		    {static_cast<unsigned char>((b + 0U) & 0xfU)}, {static_cast<unsigned char>((b + 1U) & 0xfU)},
		    {static_cast<unsigned char>((b + 2U) & 0xfU)}, {static_cast<unsigned char>((b + 3U) & 0xfU)},
		    {static_cast<unsigned char>((b + 4U) & 0xfU)}, {static_cast<unsigned char>((b + 5U) & 0xfU)},
		    {static_cast<unsigned char>((b + 6U) & 0xfU)}, {static_cast<unsigned char>((b + 7U) & 0xfU)});
	}
	auto const nv_dec = NvFp4Tile::decode_model(nv_chunk);
	E4m3 const s_top = {.bits = 0x3c};  // 1.5
	E4m3 const s_bot = {.bits = 0xb0};  // -0.5
	for (decltype(sizeof(0)) s = 0; s < 4; ++s) {
		unsigned char const b = static_cast<unsigned char>((s * 4) & 0xfU);
		AFragment const scaled = NvFp4Tile::apply_step_scale_model(nv_dec.step[s], {.row_top = s_top, .row_bottom = s_bot});
		for (decltype(sizeof(0)) r = 0; r < 4; ++r) {
			E2m1 const e0 = {static_cast<unsigned char>((b + 2 * r) & 0xfU)};
			E2m1 const e1 = {static_cast<unsigned char>((b + 2 * r + 1) & 0xfU)};
			if (nv_dec.step[s].reg[r] != pack(to_bf16(e0), to_bf16(e1)).bits) { return false; }
			float const row_sc = (r % 2 == 0) ? value(s_top) : value(s_bot);
			if (scaled.reg[r] != pack(round_to_bf16(value(e0) * row_sc), round_to_bf16(value(e1) * row_sc)).bits) { return false; }
		}
	}
	Accumulator const nv_ep = NvFp4Tile::apply_epilogue({.reg = {2.0F, -4.0F, 6.0F, -8.0F}}, {.scale_2 = 0.5F});
	return nv_ep.reg[0] == 1.0F && nv_ep.reg[1] == -2.0F && nv_ep.reg[2] == 3.0F && nv_ep.reg[3] == -4.0F;
}

static_assert(verify_all_decoders_roundtrip(), "all 4 WeightTileDecoders must round-trip baker-packed tiles exactly");

/**
 * Exact running-scale tracker for 128x128 FP8 block-scaled K-loops: avoids a second accumulator register bank by
 * rescaling the live accumulator by `active_scale / s_b` on each nonzero block transition and multiplying by
 * `final_scale()` once at the epilogue.
 */
struct Fp8BlockScaleTracker {
	float active_scale = 1.0F;
	bool has_nonzero = false;

	/**
	 * Updates scale state for the current K-block; invokes `rescale(ratio)` when `active_scale` changes between
	 * nonzero blocks, and returns `true` when the block scale is exact zero so the caller can skip its MMA steps.
	 */
	template<class RescaleFn>
#if defined(__CUDA_ARCH__)
	[[nodiscard]] [[clang::always_inline]] constexpr auto begin_block(float s_b, RescaleFn&& rescale) -> bool {
#else
	[[nodiscard]] constexpr auto begin_block(float s_b, RescaleFn&& rescale) -> bool {
#endif
		if (s_b == 0.0F) {
			return true;
		}
		if (!has_nonzero) {
			active_scale = s_b;
			has_nonzero = true;
		} else if (s_b != active_scale) {
			rescale(active_scale / s_b);
			active_scale = s_b;
		}
		return false;
	}

	/** Final epilogue block scale (`0.0F` if every K-block had an exact zero scale). */
#if defined(__CUDA_ARCH__)
	[[nodiscard]] [[clang::always_inline]] constexpr auto final_scale() const -> float {
#else
	[[nodiscard]] constexpr auto final_scale() const -> float {
#endif
		return has_nonzero ? active_scale : 0.0F;
	}
};

}
