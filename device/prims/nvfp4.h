// SPDX-License-Identifier: AGPL-3.0-only
//
// Tier A NVFP4 (E2M1) format, pure-ALU 8-nibble -> 4x Bf16x2 register decoder (zero LUTs, zero SMEM bank conflicts),
// inline group-16 E4M3 scale application (mathematically exact in BF16 for all 16 x 254 pairs), and per-tensor
// scale_2 epilogue for mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
#pragma once

#include "prims/chunk.h"
#include "prims/fragment.h"
#include "prims/numeric.h"

#if defined(__CUDA_ARCH__)
#include "prims/isa.h"
#endif

namespace engine::device::prims {

/** A 4-bit IEEE E2M1 FP4 code in bits [3:0]: 1 sign, 2 exponent (bias 1), 1 mantissa; all 16 codes are finite. */
struct E2m1 {
	unsigned char bits;

	[[nodiscard]] constexpr auto operator==(E2m1 const&) const -> bool = default;
};

/** Exact value of an E2M1 code: +-{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}. */
[[nodiscard]] constexpr auto value(E2m1 code) -> float {
	unsigned const raw = static_cast<unsigned>(code.bits) & 0xfU;
	unsigned const exponent = (raw >> 1U) & 0x3U;
	unsigned const mantissa = raw & 0x1U;
	float const magnitude =
	    exponent == 0U ? static_cast<float>(mantissa) * 0.5F : __builtin_bit_cast(float, ((exponent + 126U) << 23U) | (mantissa << 22U));
	return (raw & 0x8U) != 0U ? -magnitude : magnitude;
}

/** Exact BF16 representation of an E2M1 code. */
[[nodiscard]] constexpr auto to_bf16(E2m1 code) -> Bf16 {
	return {.bits = static_cast<unsigned short>(__builtin_bit_cast(unsigned, value(code)) >> 16U)};
}

/**
 * FP32 to E2M1, round-to-nearest ties-to-even, saturating to +-6.0; preserves -0.0 and maps NaN to +0.0 (E2M1 has
 * no NaN or infinity encoding).
 */
[[nodiscard]] constexpr auto round_to_e2m1(float x) -> E2m1 {
	if (x != x) {
		return {.bits = 0U};
	}
	unsigned const bits = __builtin_bit_cast(unsigned, x);
	unsigned const sign = (bits >> 28U) & 0x8U;
	float const magnitude = __builtin_bit_cast(float, bits & 0x7fffffffU);
	unsigned mag = 7U;
	if (magnitude <= 0.25F) {
		mag = 0U;
	} else if (magnitude < 0.75F) {
		mag = 1U;
	} else if (magnitude <= 1.25F) {
		mag = 2U;
	} else if (magnitude < 1.75F) {
		mag = 3U;
	} else if (magnitude <= 2.5F) {
		mag = 4U;
	} else if (magnitude < 3.5F) {
		mag = 5U;
	} else if (magnitude <= 5.0F) {
		mag = 6U;
	}
	return {.bits = static_cast<unsigned char>(sign | mag)};
}

/** Packs 8 E2M1 nibbles into one 32-bit word: nibble i in bits [4i+3 : 4i]. */
[[nodiscard]] constexpr auto pack_e2m1_x8(E2m1 n0, E2m1 n1, E2m1 n2, E2m1 n3, E2m1 n4, E2m1 n5, E2m1 n6, E2m1 n7) -> unsigned {
	return (static_cast<unsigned>(n0.bits) & 0xfU) | ((static_cast<unsigned>(n1.bits) & 0xfU) << 4U) |
	       ((static_cast<unsigned>(n2.bits) & 0xfU) << 8U) | ((static_cast<unsigned>(n3.bits) & 0xfU) << 12U) |
	       ((static_cast<unsigned>(n4.bits) & 0xfU) << 16U) | ((static_cast<unsigned>(n5.bits) & 0xfU) << 20U) |
	       ((static_cast<unsigned>(n6.bits) & 0xfU) << 24U) | ((static_cast<unsigned>(n7.bits) & 0xfU) << 28U);
}

/**
 * Packs one lane's 8 E2M1 weights for a single mma.sync.m16n8k16 K=16 step into one 32-bit word so the pure-ALU
 * decoder produces all 4 AFragment registers directly with zero extra permutations: even nibbles hold row g
 * (top0..top3), odd nibbles hold row g+8 (bot0..bot3).
 */
[[nodiscard]] constexpr auto encode_nvfp4_fragment(E2m1 top0, E2m1 top1, E2m1 bot0, E2m1 bot1, E2m1 top2, E2m1 top3, E2m1 bot2, E2m1 bot3)
    -> unsigned {
	return pack_e2m1_x8(top0, bot0, top1, bot1, top2, bot2, top3, bot3);
}

/** Four packed Bf16x2 registers (8 BF16 values), produced by unpacking one 32-bit 8-nibble E2M1 word. */
struct Bf16x2x4 {
	Bf16x2 pair[4];

	[[nodiscard]] constexpr auto operator==(Bf16x2x4 const&) const -> bool = default;
};

namespace nvfp4 {

// Placing an E2M1 nibble s e1 e0 m0 at BF16 bit positions [15]=s, [8:7]=e1 e0, [6]=m0 yields exact value * 2^-126
// (subnormal 0x0040 = 2^-127 for 0.5, normal 0x0080..0x01C0 for 1.0..6.0). One fma.rn.bf16x2 by 2^126 with -0.0
// restores all 16/16 codes exactly, including +-0.0 and +-0.5.
inline constexpr Bf16x2 two_to_126 = {.bits = 0x7e807e80U};
inline constexpr Bf16x2 negative_zero = {.bits = 0x80008000U};
inline constexpr unsigned sign_byte_mask = 0x80808080U;
inline constexpr unsigned exp_hi_byte_mask = 0x01010101U;
inline constexpr unsigned low_byte_mask = 0xc0c0c0c0U;
// `lop3` with 0xEC computes (a & c) | b.
inline constexpr unsigned merge_lut = 0xecU;
inline constexpr unsigned pair_02_selector = 0x5140U;
inline constexpr unsigned pair_46_selector = 0x7362U;
inline constexpr unsigned interleave_lo_selector = 0x5410U;
inline constexpr unsigned interleave_hi_selector = 0x7632U;

}

/**
 * Host/constexpr model of the pure-ALU 8-nibble E2M1 -> 4x Bf16x2 decoder in sequential nibble order:
 * pair[0]=(n0,n1), pair[1]=(n2,n3), pair[2]=(n4,n5), pair[3]=(n6,n7).
 */
[[nodiscard]] constexpr auto decode_e2m1_x8_model(unsigned packed) -> Bf16x2x4 {
	unsigned const even_sign = packed << 4U;
	unsigned const even_e1 = (packed >> 2U) & nvfp4::exp_hi_byte_mask;
	unsigned const even_hi = ptx::lop3(even_sign, even_e1, nvfp4::sign_byte_mask, nvfp4::merge_lut);
	unsigned const even_lo = (packed << 6U) & nvfp4::low_byte_mask;

	unsigned const odd_e1 = (packed >> 6U) & nvfp4::exp_hi_byte_mask;
	unsigned const odd_hi = ptx::lop3(packed, odd_e1, nvfp4::sign_byte_mask, nvfp4::merge_lut);
	unsigned const odd_lo = (packed << 2U) & nvfp4::low_byte_mask;

	unsigned const e02 = ptx::prmt(even_lo, even_hi, nvfp4::pair_02_selector);
	unsigned const e46 = ptx::prmt(even_lo, even_hi, nvfp4::pair_46_selector);
	unsigned const o13 = ptx::prmt(odd_lo, odd_hi, nvfp4::pair_02_selector);
	unsigned const o57 = ptx::prmt(odd_lo, odd_hi, nvfp4::pair_46_selector);

	unsigned const raw0 = ptx::prmt(e02, o13, nvfp4::interleave_lo_selector);
	unsigned const raw1 = ptx::prmt(e02, o13, nvfp4::interleave_hi_selector);
	unsigned const raw2 = ptx::prmt(e46, o57, nvfp4::interleave_lo_selector);
	unsigned const raw3 = ptx::prmt(e46, o57, nvfp4::interleave_hi_selector);

	return {.pair = {
	            ptx::fma_rn(Bf16x2{.bits = raw0}, nvfp4::two_to_126, nvfp4::negative_zero),
	            ptx::fma_rn(Bf16x2{.bits = raw1}, nvfp4::two_to_126, nvfp4::negative_zero),
	            ptx::fma_rn(Bf16x2{.bits = raw2}, nvfp4::two_to_126, nvfp4::negative_zero),
	            ptx::fma_rn(Bf16x2{.bits = raw3}, nvfp4::two_to_126, nvfp4::negative_zero),
	        }};
}

/**
 * Host/constexpr model of the pre-permuted NVFP4 AFragment decoder (`encode_nvfp4_fragment` order): skips the final
 * interleave permutes so 19 instructions produce all 4 AFragment registers directly.
 */
[[nodiscard]] constexpr auto decode_nvfp4_fragment_model(unsigned word) -> AFragment {
	unsigned const even_sign = word << 4U;
	unsigned const even_e1 = (word >> 2U) & nvfp4::exp_hi_byte_mask;
	unsigned const even_hi = ptx::lop3(even_sign, even_e1, nvfp4::sign_byte_mask, nvfp4::merge_lut);
	unsigned const even_lo = (word << 6U) & nvfp4::low_byte_mask;

	unsigned const odd_e1 = (word >> 6U) & nvfp4::exp_hi_byte_mask;
	unsigned const odd_hi = ptx::lop3(word, odd_e1, nvfp4::sign_byte_mask, nvfp4::merge_lut);
	unsigned const odd_lo = (word << 2U) & nvfp4::low_byte_mask;

	unsigned const r0 = ptx::prmt(even_lo, even_hi, nvfp4::pair_02_selector);
	unsigned const r1 = ptx::prmt(odd_lo, odd_hi, nvfp4::pair_02_selector);
	unsigned const r2 = ptx::prmt(even_lo, even_hi, nvfp4::pair_46_selector);
	unsigned const r3 = ptx::prmt(odd_lo, odd_hi, nvfp4::pair_46_selector);

	return {.reg = {
	            ptx::fma_rn(Bf16x2{.bits = r0}, nvfp4::two_to_126, nvfp4::negative_zero).bits,
	            ptx::fma_rn(Bf16x2{.bits = r1}, nvfp4::two_to_126, nvfp4::negative_zero).bits,
	            ptx::fma_rn(Bf16x2{.bits = r2}, nvfp4::two_to_126, nvfp4::negative_zero).bits,
	            ptx::fma_rn(Bf16x2{.bits = r3}, nvfp4::two_to_126, nvfp4::negative_zero).bits,
	        }};
}

/**
 * Applies group-16 E4M3 scales to a decoded NVFP4 AFragment (`row_top` for reg[0], reg[2]; `row_bottom` for reg[1],
 * reg[3]). Because E2M1 has 2 significand bits and E4M3 has 4, their product fits in 6 bits and is 100% exact in BF16.
 */
[[nodiscard]] constexpr auto apply_group16_scales_model(AFragment raw, E4m3 row_top, E4m3 row_bottom) -> AFragment {
	Bf16 const top_bf = to_bf16(row_top);
	Bf16 const bot_bf = to_bf16(row_bottom);
	Bf16x2 const top_x2 = pack(top_bf, top_bf);
	Bf16x2 const bot_x2 = pack(bot_bf, bot_bf);
	return {.reg = {
	            ptx::fma_rn(Bf16x2{.bits = raw.reg[0]}, top_x2, nvfp4::negative_zero).bits,
	            ptx::fma_rn(Bf16x2{.bits = raw.reg[1]}, bot_x2, nvfp4::negative_zero).bits,
	            ptx::fma_rn(Bf16x2{.bits = raw.reg[2]}, top_x2, nvfp4::negative_zero).bits,
	            ptx::fma_rn(Bf16x2{.bits = raw.reg[3]}, bot_x2, nvfp4::negative_zero).bits,
	        }};
}

#if defined(__CUDA_ARCH__)
static_assert(available(isa::mma_bf16) && available(isa::fma_bf16x2) && available(isa::integer_logic) && available(isa::byte_permute),
              "NVFP4 tile decoding requires sm_80+ fma.rn.bf16x2, lop3 and prmt");

/** Pure-ALU PTX decoder: 8 sequential E2M1 nibbles -> 4x Bf16x2, zero LUTs and zero SMEM accesses. */
[[nodiscard]] __attribute__((device)) inline auto decode_e2m1_x8(unsigned packed) -> Bf16x2x4 {
	unsigned out0 = 0;
	unsigned out1 = 0;
	unsigned out2 = 0;
	unsigned out3 = 0;
	// Why ptx: pure-ALU bit-shuffle + fma.rn.bf16x2 avoids LUT bank conflicts and fma.rn.bf16x2 is gated at ptx 9.3.
	asm("{\n\t.reg .b32 t1, t2, t3, eh, el, oh, ol, e02, e46, o13, o57;\n\t"
	    "shl.b32 t1, %4, 4;\n\t"
	    "shr.u32 t2, %4, 2;\n\t"
	    "and.b32 t2, t2, 0x01010101;\n\t"
	    "lop3.b32 eh, t1, t2, 0x80808080, 0xEC;\n\t"
	    "shl.b32 el, %4, 6;\n\t"
	    "and.b32 el, el, 0xC0C0C0C0;\n\t"
	    "shr.u32 t3, %4, 6;\n\t"
	    "and.b32 t3, t3, 0x01010101;\n\t"
	    "lop3.b32 oh, %4, t3, 0x80808080, 0xEC;\n\t"
	    "shl.b32 ol, %4, 2;\n\t"
	    "and.b32 ol, ol, 0xC0C0C0C0;\n\t"
	    "prmt.b32 e02, el, eh, 0x5140;\n\t"
	    "prmt.b32 e46, el, eh, 0x7362;\n\t"
	    "prmt.b32 o13, ol, oh, 0x5140;\n\t"
	    "prmt.b32 o57, ol, oh, 0x7362;\n\t"
	    "prmt.b32 %0, e02, o13, 0x5410;\n\t"
	    "prmt.b32 %1, e02, o13, 0x7632;\n\t"
	    "prmt.b32 %2, e46, o57, 0x5410;\n\t"
	    "prmt.b32 %3, e46, o57, 0x7632;\n\t"
	    "fma.rn.bf16x2 %0, %0, %5, %6;\n\t"
	    "fma.rn.bf16x2 %1, %1, %5, %6;\n\t"
	    "fma.rn.bf16x2 %2, %2, %5, %6;\n\t"
	    "fma.rn.bf16x2 %3, %3, %5, %6;\n\t}"
	    : "=&r"(out0), "=&r"(out1), "=&r"(out2), "=&r"(out3)
	    : "r"(packed), "r"(nvfp4::two_to_126.bits), "r"(nvfp4::negative_zero.bits));
	return {.pair = {{.bits = out0}, {.bits = out1}, {.bits = out2}, {.bits = out3}}};
}

/** Pure-ALU PTX decoder: 1 pre-permuted 32-bit NVFP4 word -> 1 complete m16n8k16 AFragment in 19 instructions. */
[[nodiscard]] __attribute__((device)) inline auto decode_nvfp4_fragment(unsigned word) -> AFragment {
	unsigned r0 = 0;
	unsigned r1 = 0;
	unsigned r2 = 0;
	unsigned r3 = 0;
	// Why ptx: pre-permuted fragment word unpacks straight into mma A-fragment registers with zero extra shuffles.
	asm("{\n\t.reg .b32 t1, t2, t3, eh, el, oh, ol;\n\t"
	    "shl.b32 t1, %4, 4;\n\t"
	    "shr.u32 t2, %4, 2;\n\t"
	    "and.b32 t2, t2, 0x01010101;\n\t"
	    "lop3.b32 eh, t1, t2, 0x80808080, 0xEC;\n\t"
	    "shl.b32 el, %4, 6;\n\t"
	    "and.b32 el, el, 0xC0C0C0C0;\n\t"
	    "shr.u32 t3, %4, 6;\n\t"
	    "and.b32 t3, t3, 0x01010101;\n\t"
	    "lop3.b32 oh, %4, t3, 0x80808080, 0xEC;\n\t"
	    "shl.b32 ol, %4, 2;\n\t"
	    "and.b32 ol, ol, 0xC0C0C0C0;\n\t"
	    "prmt.b32 %0, el, eh, 0x5140;\n\t"
	    "prmt.b32 %1, ol, oh, 0x5140;\n\t"
	    "prmt.b32 %2, el, eh, 0x7362;\n\t"
	    "prmt.b32 %3, ol, oh, 0x7362;\n\t"
	    "fma.rn.bf16x2 %0, %0, %5, %6;\n\t"
	    "fma.rn.bf16x2 %1, %1, %5, %6;\n\t"
	    "fma.rn.bf16x2 %2, %2, %5, %6;\n\t"
	    "fma.rn.bf16x2 %3, %3, %5, %6;\n\t}"
	    : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3)
	    : "r"(word), "r"(nvfp4::two_to_126.bits), "r"(nvfp4::negative_zero.bits));
	return {.reg = {r0, r1, r2, r3}};
}

/** Multiplies an NVFP4 AFragment by broadcasted BF16 group-16 scales for rows g and g+8 via sm_86 fma.rn.bf16x2. */
[[nodiscard]] __attribute__((device)) inline auto apply_group16_scales(AFragment raw, Bf16x2 top_x2, Bf16x2 bot_x2) -> AFragment {
	unsigned r0 = raw.reg[0];
	unsigned r1 = raw.reg[1];
	unsigned r2 = raw.reg[2];
	unsigned r3 = raw.reg[3];
	// Why ptx: sm_86 has fma.rn.bf16x2 (no standalone mul.rn.bf16x2), gated at ptx 9.3.
	asm("fma.rn.bf16x2 %0, %0, %4, %6;\n\t"
	    "fma.rn.bf16x2 %1, %1, %5, %6;\n\t"
	    "fma.rn.bf16x2 %2, %2, %4, %6;\n\t"
	    "fma.rn.bf16x2 %3, %3, %5, %6;"
	    : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3)
	    : "r"(top_x2.bits), "r"(bot_x2.bits), "r"(nvfp4::negative_zero.bits));
	return {.reg = {r0, r1, r2, r3}};
}

static_assert(ptx::prmt(0x000000abU, 0x000000cdU, 0x4101U) == 0xcd00ab00U,
              "prmt 0x4101 must place zero-extended top and bottom E4M3 bytes directly into bytes 1 and 3");

/** Decodes two E4M3 group-16 scales into broadcasted Bf16x2 registers and multiplies them onto `raw`. */
[[nodiscard]] __attribute__((device)) inline auto apply_group16_scales(AFragment raw, E4m3 row_top, E4m3 row_bottom) -> AFragment {
	unsigned const top_u = static_cast<unsigned>(row_top.bits);
	unsigned const bot_u = static_cast<unsigned>(row_bottom.bits);
	unsigned top_x2 = 0;
	unsigned bot_x2 = 0;
	// Why ptx: packs zero-extended top/bot bytes via one prmt 0x4101 and unpacks both E4M3 scales into duplicated Bf16x2.
	asm("{\n\t.reg .b32 p, m, q;\n\t"
	    "prmt.b32 p, %2, %3, 0x4101;\n\t"
	    "and.b32 m, p, 0x7F007F00;\n\t"
	    "shr.u32 m, m, 4;\n\t"
	    "lop3.b32 q, p, m, 0x80008000, 0xEC;\n\t"
	    "fma.rn.bf16x2 q, q, %4, %5;\n\t"
	    "prmt.b32 %0, q, 0, 0x1010;\n\t"
	    "prmt.b32 %1, q, 0, 0x3232;\n\t}"
	    : "=&r"(top_x2), "=&r"(bot_x2)
	    : "r"(top_u), "r"(bot_u), "r"(decode::two_to_120.bits), "r"(nvfp4::negative_zero.bits));
	return apply_group16_scales(raw, Bf16x2{.bits = top_x2}, Bf16x2{.bits = bot_x2});
}
#endif

/** Tier A NVFP4 W4A16 group-16 tile decoder: 16 bytes per lane decode to 4 k16 mma AFragments (K = 64). */
struct NvFp4Tile {
	static constexpr int bits_per_element = 4;
	static constexpr int k_steps_per_chunk = 4;
	static constexpr int tile_rows = 128;
	static constexpr int tile_k_per_chunk = 16 * k_steps_per_chunk;
	static constexpr int group_size = 16;

	struct Decoded {
		AFragment step[k_steps_per_chunk];
	};

	struct StepScale {
		E4m3 row_top;
		E4m3 row_bottom;
	};

	struct EpilogueScale {
		float scale_2;
	};

	[[nodiscard]] static constexpr auto decode_model(Chunk chunk) -> Decoded {
		return {.step = {
		            decode_nvfp4_fragment_model(chunk.word[0]),
		            decode_nvfp4_fragment_model(chunk.word[1]),
		            decode_nvfp4_fragment_model(chunk.word[2]),
		            decode_nvfp4_fragment_model(chunk.word[3]),
		        }};
	}

	[[nodiscard]] static constexpr auto apply_step_scale_model(AFragment fragment, StepScale const& scale) -> AFragment {
		return apply_group16_scales_model(fragment, scale.row_top, scale.row_bottom);
	}

	[[nodiscard]] static constexpr auto apply_epilogue(Accumulator accumulator, EpilogueScale const& scale) -> Accumulator {
		return {.reg = {
		            accumulator.reg[0] * scale.scale_2,
		            accumulator.reg[1] * scale.scale_2,
		            accumulator.reg[2] * scale.scale_2,
		            accumulator.reg[3] * scale.scale_2,
		        }};
	}

#if defined(__CUDA_ARCH__)
	[[nodiscard]] __attribute__((device)) static auto decode(Chunk chunk) -> Decoded {
		return {.step = {
		            decode_nvfp4_fragment(chunk.word[0]),
		            decode_nvfp4_fragment(chunk.word[1]),
		            decode_nvfp4_fragment(chunk.word[2]),
		            decode_nvfp4_fragment(chunk.word[3]),
		        }};
	}

	[[nodiscard]] __attribute__((device)) static auto apply_step_scale(AFragment fragment, StepScale const& scale) -> AFragment {
		return apply_group16_scales(fragment, scale.row_top, scale.row_bottom);
	}
#endif
};

}
