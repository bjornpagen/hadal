// SPDX-License-Identifier: AGPL-3.0-only
//
// Tier B Official FP8 (IEEE E4M3FN) 5-op bit-exact standard-byte register decoder and fast saturating FP32/BF16 ->
// E4M3FN encoder for Software FP8 KV writes on sm_86 (which lacks native sm_89+ FP8 cvt instructions).
#pragma once

#include "prims/chunk.h"
#include "prims/fragment.h"
#include "prims/numeric.h"

#if defined(__CUDA_ARCH__)
#include "prims/isa.h"
#endif

namespace engine::device::prims {

namespace fp8_e4m3 {

// 5-op unpack constants: prmt puts 2 standard E4M3FN bytes into bytes 1 and 3 so sign bits already sit at 15 and 31;
// and + shr shifts the 7-bit exponent+mantissa right by 4 into BF16 positions [10:4] (exact value * 2^-120); lop3
// reattaches the signs; fma.rn.bf16x2 by 2^120 with -0.0 restores all 254 finite E4M3FN values bit-exactly.
inline constexpr unsigned payload_mask = 0x7f007f00U;
inline constexpr unsigned sign_mask = 0x80008000U;
// `lop3` with 0xEC computes (a & c) | b.
inline constexpr unsigned merge_lut = 0xecU;
inline constexpr unsigned lo_pair_selector = 0x1404U;
inline constexpr unsigned hi_pair_selector = 0x3424U;
inline constexpr Bf16x2 two_to_120 = {.bits = 0x7b807b80U};
inline constexpr Bf16x2 negative_zero = {.bits = 0x80008000U};
inline constexpr float max_finite = 448.0F;
inline constexpr unsigned max_finite_fp32_bits = 0x43e00000U;
inline constexpr unsigned min_normal_fp32_bits = 0x3c800000U;
inline constexpr unsigned fp32_inf_bits = 0x7f800000U;
// Adding 2^14 aligns the FP32 ulp to 2^-9 (the exact E4M3FN subnormal quantum), so one IEEE add rounds to nearest even.
inline constexpr float subnormal_round_shifter = 0x1p14F;
inline constexpr unsigned subnormal_round_base = 0x46800000U;

}

/** Two Bf16x2 registers unpacked from 4 standard IEEE E4M3FN bytes: lo = (b0, b1), hi = (b2, b3). */
struct E4m3DecodedPairs {
	Bf16x2 lo;
	Bf16x2 hi;

	[[nodiscard]] constexpr auto operator==(E4m3DecodedPairs const&) const -> bool = default;
};

/** Packs 4 standard IEEE E4M3FN bytes into one 32-bit word: byte i in bits [8i+7 : 8i]. */
[[nodiscard]] constexpr auto pack_e4m3_x4_bytes(E4m3 b0, E4m3 b1, E4m3 b2, E4m3 b3) -> unsigned {
	return static_cast<unsigned>(b0.bits) | (static_cast<unsigned>(b1.bits) << 8U) | (static_cast<unsigned>(b2.bits) << 16U) |
	       (static_cast<unsigned>(b3.bits) << 24U);
}

/** Host/constexpr model of the 5-op PTX E4M3FN pair decoder (`prmt` + `and` + `shr` + `lop3` + `fma.rn.bf16x2`). */
[[nodiscard]] constexpr auto decode_e4m3_x2_model(unsigned packed_bytes, unsigned selector) -> Bf16x2 {
	unsigned const placed = ptx::prmt(packed_bytes, 0U, selector);
	unsigned const payload = (placed & fp8_e4m3::payload_mask) >> 4U;
	unsigned const scaled = ptx::lop3(placed, payload, fp8_e4m3::sign_mask, fp8_e4m3::merge_lut);
	return ptx::fma_rn(Bf16x2{.bits = scaled}, fp8_e4m3::two_to_120, fp8_e4m3::negative_zero);
}

/** Host/constexpr model converting 4 standard E4M3FN bytes -> 2x Bf16x2 (254/254 finite values bit-exact). */
[[nodiscard]] constexpr auto decode_e4m3_x4_model(unsigned packed_bytes) -> E4m3DecodedPairs {
	return {
	    .lo = decode_e4m3_x2_model(packed_bytes, fp8_e4m3::lo_pair_selector),
	    .hi = decode_e4m3_x2_model(packed_bytes, fp8_e4m3::hi_pair_selector),
	};
}

/**
 * IEEE FP32 -> E4M3FN round-to-nearest ties-to-even with finite saturation to +-448.0 (0x7e/0xfe); NaN encodes to
 * canonical signed NaN (0x7f/0xff). Used for Software FP8 KV writes on sm_86.
 */
[[nodiscard]] constexpr auto round_to_e4m3(float x) -> E4m3 {
	unsigned const bits = __builtin_bit_cast(unsigned, x);
	unsigned const sign = (bits >> 24U) & 0x80U;
	unsigned const abs_bits = bits & 0x7fffffffU;
	if (abs_bits > fp8_e4m3::fp32_inf_bits) {
		return {.bits = static_cast<unsigned char>(sign | 0x7fU)};
	}
	if (abs_bits >= fp8_e4m3::max_finite_fp32_bits) {
		return {.bits = static_cast<unsigned char>(sign | 0x7eU)};
	}
	if (abs_bits < fp8_e4m3::min_normal_fp32_bits) {
		float const abs_x = __builtin_bit_cast(float, abs_bits);
		unsigned const shifted = __builtin_bit_cast(unsigned, abs_x + fp8_e4m3::subnormal_round_shifter);
		return {.bits = static_cast<unsigned char>(sign | (shifted - fp8_e4m3::subnormal_round_base))};
	}
	unsigned const lsb = (abs_bits >> 20U) & 1U;
	unsigned const rounded = (abs_bits - (120U << 23U)) + 0x7ffffU + lsb;
	return {.bits = static_cast<unsigned char>(sign | (rounded >> 20U))};
}

/** BF16 -> E4M3FN saturation-round encoder (widening BF16 to FP32 is exact). */
[[nodiscard]] constexpr auto round_to_e4m3(Bf16 x) -> E4m3 {
	return round_to_e4m3(widen(x));
}

/** Encodes 4 BF16 values (2x Bf16x2) into 4 packed standard E4M3FN bytes for Software FP8 KV storage. */
[[nodiscard]] constexpr auto pack_e4m3_x4(Bf16x2 lo, Bf16x2 hi) -> unsigned {
	return pack_e4m3_x4_bytes(round_to_e4m3(first(lo)), round_to_e4m3(second(lo)), round_to_e4m3(first(hi)), round_to_e4m3(second(hi)));
}

/** Encodes 4 FP32 values into 4 packed standard E4M3FN bytes. */
[[nodiscard]] constexpr auto pack_e4m3_x4(float v0, float v1, float v2, float v3) -> unsigned {
	return pack_e4m3_x4_bytes(round_to_e4m3(v0), round_to_e4m3(v1), round_to_e4m3(v2), round_to_e4m3(v3));
}

#if defined(__CUDA_ARCH__)
static_assert(available(isa::mma_bf16) && available(isa::fma_bf16x2) && available(isa::integer_logic) && available(isa::byte_permute),
              "5-op E4M3FN decoding requires sm_80+ fma.rn.bf16x2, lop3 and prmt");

/** 5-op PTX decoder (`prmt` + `and` + `shr` + `lop3` + `fma.rn.bf16x2`) for 2 standard E4M3FN bytes -> 1 Bf16x2. */
template<unsigned selector>
[[nodiscard]] __attribute__((device)) inline auto decode_e4m3_x2(unsigned packed_bytes) -> Bf16x2 {
	unsigned out = 0;
	// Why ptx: exact 5-op register decode matches the host model instruction-for-instruction and fma.rn.bf16x2 is gated at ptx 9.3.
	asm("{\n\t.reg .b32 p, m, q;\n\t"
	    "prmt.b32 p, %1, 0, %2;\n\t"
	    "and.b32 m, p, 0x7F007F00;\n\t"
	    "shr.u32 m, m, 4;\n\t"
	    "lop3.b32 q, p, m, 0x80008000, 0xEC;\n\t"
	    "fma.rn.bf16x2 %0, q, %3, %4;\n\t}"
	    : "=r"(out)
	    : "r"(packed_bytes), "n"(selector), "r"(fp8_e4m3::two_to_120.bits), "r"(fp8_e4m3::negative_zero.bits));
	return {.bits = out};
}

/** 5-op per pair PTX decoder converting 4 standard E4M3FN bytes -> 2x Bf16x2 (254/254 bit-exact). */
[[nodiscard]] __attribute__((device)) inline auto decode_e4m3_x4(unsigned packed_bytes) -> E4m3DecodedPairs {
	return {
	    .lo = decode_e4m3_x2<fp8_e4m3::lo_pair_selector>(packed_bytes),
	    .hi = decode_e4m3_x2<fp8_e4m3::hi_pair_selector>(packed_bytes),
	};
}
#endif

/**
 * Tier B Official FP8 E4M3FN tile decoder: 16 bytes per lane hold 4 words of standard E4M3FN bytes in fragment
 * order (word 2s holds k 0..7 top/bot, word 2s+1 holds k 8..15 top/bot), decoding to 2 k16 mma AFragments (K = 32)
 * with a 128x128 FP32 block scale applied at the epilogue.
 */
struct Fp8E4m3Tile {
	static constexpr int bits_per_element = 8;
	static constexpr int k_steps_per_chunk = 2;
	static constexpr int tile_rows = 128;
	static constexpr int tile_k_per_chunk = 16 * k_steps_per_chunk;
	static constexpr int scale_block = 128;

	struct Decoded {
		AFragment step[k_steps_per_chunk];
	};

	struct StepScale {};

	struct EpilogueScale {
		float block_scale;
	};

	[[nodiscard]] static constexpr auto decode_model(Chunk chunk) -> Decoded {
		Decoded decoded{};
		for (decltype(sizeof(0)) s = 0; s < static_cast<decltype(sizeof(0))>(k_steps_per_chunk); ++s) {
			E4m3DecodedPairs const low_k = decode_e4m3_x4_model(chunk.word[2 * s]);
			E4m3DecodedPairs const high_k = decode_e4m3_x4_model(chunk.word[2 * s + 1]);
			decoded.step[s] = {.reg = {low_k.lo.bits, low_k.hi.bits, high_k.lo.bits, high_k.hi.bits}};
		}
		return decoded;
	}

	[[nodiscard]] static constexpr auto apply_step_scale_model(AFragment fragment, StepScale const&) -> AFragment {
		return fragment;
	}

	[[nodiscard]] static constexpr auto apply_epilogue(Accumulator accumulator, EpilogueScale const& scale) -> Accumulator {
		return {.reg = {
		            accumulator.reg[0] * scale.block_scale,
		            accumulator.reg[1] * scale.block_scale,
		            accumulator.reg[2] * scale.block_scale,
		            accumulator.reg[3] * scale.block_scale,
		        }};
	}

#if defined(__CUDA_ARCH__)
	[[nodiscard]] __attribute__((device)) static auto decode(Chunk chunk) -> Decoded {
		Decoded decoded{};
#pragma unroll
		for (decltype(sizeof(0)) s = 0; s < static_cast<decltype(sizeof(0))>(k_steps_per_chunk); ++s) {
			E4m3DecodedPairs const low_k = decode_e4m3_x4(chunk.word[2 * s]);
			E4m3DecodedPairs const high_k = decode_e4m3_x4(chunk.word[2 * s + 1]);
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
