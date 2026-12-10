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

}
