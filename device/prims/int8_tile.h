// SPDX-License-Identifier: AGPL-3.0-only
//
// Per-channel INT8 W8A16 tile decoder for dense projections and Hyper-Connections: 3-op per Bf16x2 pair mantissa
// construction (`prmt` + `prmt` + `fma.rn.bf16x2`) exact for all 256/256 signed int8 values (-128..+127), plus
// per-output-channel FP32 epilogue scaling aligned to mma.sync.m16n8k16 accumulator rows.
#pragma once

#include "prims/chunk.h"
#include "prims/fragment.h"
#include "prims/numeric.h"

#if defined(__CUDA_ARCH__)
#include "prims/isa.h"
#endif

namespace engine::device::prims {

namespace int8_tile {

// Every signed int8 byte b satisfies:
//   (0x4300 | (b & 0x7F)) + (0xC300 | (b & 0x80))
//   = (128 + b)       + (-128) = b             when b in [0, 127]
//   = (128 + b + 128) + (-256) = b             when b in [-128, -1].
// Both operands and all 256 sums are exact BF16 values, so one fma.rn.bf16x2 by 1.0 computes all 256/256 codes exactly.
inline constexpr unsigned mag_mask = 0x7f7f7f7fU;
inline constexpr unsigned sign_mask = 0x80808080U;
// Byte 4 = 0x43 (+128.0 high byte), byte 5 = 0xC3 (-128.0 / -256.0 high byte).
inline constexpr unsigned exp_hi_bytes = 0x0000c343U;
inline constexpr Bf16x2 one = {.bits = 0x3f803f80U};
inline constexpr unsigned lo_mag_selector = 0x4140U;
inline constexpr unsigned lo_off_selector = 0x5150U;
inline constexpr unsigned hi_mag_selector = 0x4342U;
inline constexpr unsigned hi_off_selector = 0x5352U;

}

/** Two Bf16x2 registers unpacked from 4 signed int8 bytes: lo = (b0, b1), hi = (b2, b3). */
struct Int8DecodedPairs {
	Bf16x2 lo;
	Bf16x2 hi;

	[[nodiscard]] constexpr auto operator==(Int8DecodedPairs const&) const -> bool = default;
};

/** Packs 4 signed int8 values into one 32-bit word: byte i in bits [8i+7 : 8i]. */
[[nodiscard]] constexpr auto pack_int8_x4(signed char b0, signed char b1, signed char b2, signed char b3) -> unsigned {
	return static_cast<unsigned>(static_cast<unsigned char>(b0)) | (static_cast<unsigned>(static_cast<unsigned char>(b1)) << 8U) |
	       (static_cast<unsigned>(static_cast<unsigned char>(b2)) << 16U) | (static_cast<unsigned>(static_cast<unsigned char>(b3)) << 24U);
}

/** Exact BF16 representation of a signed int8 value (-128..+127). */
[[nodiscard]] constexpr auto to_bf16(signed char value) -> Bf16 {
	return {.bits = static_cast<unsigned short>(__builtin_bit_cast(unsigned, static_cast<float>(value)) >> 16U)};
}

/** Host/constexpr model of the 3-op-per-pair int8x4 -> 2x Bf16x2 decoder (256/256 exact). */
[[nodiscard]] constexpr auto decode_int8_x4_model(unsigned packed) -> Int8DecodedPairs {
	unsigned const mag = packed & int8_tile::mag_mask;
	unsigned const sgn = packed & int8_tile::sign_mask;
	unsigned const a0 = ptx::prmt(mag, int8_tile::exp_hi_bytes, int8_tile::lo_mag_selector);
	unsigned const c0 = ptx::prmt(sgn, int8_tile::exp_hi_bytes, int8_tile::lo_off_selector);
	unsigned const a1 = ptx::prmt(mag, int8_tile::exp_hi_bytes, int8_tile::hi_mag_selector);
	unsigned const c1 = ptx::prmt(sgn, int8_tile::exp_hi_bytes, int8_tile::hi_off_selector);
	return {
	    .lo = ptx::fma_rn(Bf16x2{.bits = a0}, int8_tile::one, Bf16x2{.bits = c0}),
	    .hi = ptx::fma_rn(Bf16x2{.bits = a1}, int8_tile::one, Bf16x2{.bits = c1}),
	};
}

#if defined(__CUDA_ARCH__)
static_assert(available(isa::mma_bf16) && available(isa::fma_bf16x2) && available(isa::byte_permute),
              "INT8 tile decoding requires sm_80+ fma.rn.bf16x2 and prmt");

/** 3-op per pair PTX unpack (`prmt` + `prmt` + `fma.rn.bf16x2` over shared masks) for 4x int8 -> 2x Bf16x2. */
[[nodiscard]] __attribute__((device)) inline auto decode_int8_x4(unsigned packed) -> Int8DecodedPairs {
	unsigned lo = 0;
	unsigned hi = 0;
	// Why ptx: exact mantissa-construction unpack matches the host model and fma.rn.bf16x2 is gated at ptx 9.3.
	asm("{\n\t.reg .b32 mag, sgn, a0, c0, a1, c1;\n\t"
	    "and.b32 mag, %2, 0x7F7F7F7F;\n\t"
	    "and.b32 sgn, %2, 0x80808080;\n\t"
	    "prmt.b32 a0, mag, %3, 0x4140;\n\t"
	    "prmt.b32 c0, sgn, %3, 0x5150;\n\t"
	    "fma.rn.bf16x2 %0, a0, %4, c0;\n\t"
	    "prmt.b32 a1, mag, %3, 0x4342;\n\t"
	    "prmt.b32 c1, sgn, %3, 0x5352;\n\t"
	    "fma.rn.bf16x2 %1, a1, %4, c1;\n\t}"
	    : "=&r"(lo), "=&r"(hi)
	    : "r"(packed), "r"(int8_tile::exp_hi_bytes), "r"(int8_tile::one.bits));
	return {.lo = {.bits = lo}, .hi = {.bits = hi}};
}
#endif

/**
 * Per-channel INT8 W8A16 tile decoder for dense projections and Hyper-Connections: 16 bytes per lane decode to 2 k16
 * mma AFragments (K = 32), with per-output-channel FP32 scales applied to accumulator rows g (`reg[0..1]`) and g+8
 * (`reg[2..3]`) in the epilogue.
 */
struct Int8PerChanTile {
	static constexpr int bits_per_element = 8;
	static constexpr int k_steps_per_chunk = 2;
	static constexpr int tile_rows = 128;
	static constexpr int tile_k_per_chunk = 16 * k_steps_per_chunk;

	struct Decoded {
		AFragment step[k_steps_per_chunk];
	};

	struct StepScale {};

	struct EpilogueScale {
		float row_top;
		float row_bottom;
	};

	[[nodiscard]] static constexpr auto decode_model(Chunk chunk) -> Decoded {
		Decoded decoded{};
		for (decltype(sizeof(0)) s = 0; s < static_cast<decltype(sizeof(0))>(k_steps_per_chunk); ++s) {
			Int8DecodedPairs const low_k = decode_int8_x4_model(chunk.word[2 * s]);
			Int8DecodedPairs const high_k = decode_int8_x4_model(chunk.word[2 * s + 1]);
			decoded.step[s] = {.reg = {low_k.lo.bits, low_k.hi.bits, high_k.lo.bits, high_k.hi.bits}};
		}
		return decoded;
	}

	[[nodiscard]] static constexpr auto apply_step_scale_model(AFragment fragment, StepScale const&) -> AFragment {
		return fragment;
	}

	[[nodiscard]] static constexpr auto apply_epilogue(Accumulator accumulator, EpilogueScale const& scale) -> Accumulator {
		return {.reg = {
		            accumulator.reg[0] * scale.row_top,
		            accumulator.reg[1] * scale.row_top,
		            accumulator.reg[2] * scale.row_bottom,
		            accumulator.reg[3] * scale.row_bottom,
		        }};
	}

#if defined(__CUDA_ARCH__)
	[[nodiscard]] __attribute__((device)) static auto decode(Chunk chunk) -> Decoded {
		Decoded decoded{};
#pragma unroll
		for (decltype(sizeof(0)) s = 0; s < static_cast<decltype(sizeof(0))>(k_steps_per_chunk); ++s) {
			Int8DecodedPairs const low_k = decode_int8_x4(chunk.word[2 * s]);
			Int8DecodedPairs const high_k = decode_int8_x4(chunk.word[2 * s + 1]);
			decoded.step[s] = {.reg = {low_k.lo.bits, low_k.hi.bits, high_k.lo.bits, high_k.hi.bits}};
		}
		return decoded;
	}

	[[nodiscard]] __attribute__((device)) static auto apply_step_scale(AFragment fragment, StepScale const&) -> AFragment {
		return fragment;
	}
#endif
};

}
