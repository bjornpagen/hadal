// SPDX-License-Identifier: AGPL-3.0-only
//
// Qwen4 interleaved partial mRoPE trigonometry (`device/model.h`): switches from fast FP32 below `fp64_threshold` to
// exact 53-bit FP64 from `fp64_threshold` through `max_context - 1` so 1M-context attention never suffers FP32 phase
// drift. Pure constexpr: compiles identically on host and sm_86 device.
#pragma once

#include "model.h"

namespace engine::device::prims::rope {

/**
 * Partial rotary dimension, theta, FP64 switchover threshold, maximum context, and interleaved mRoPE section counts,
 * derived directly from `device/model.h` (`engine::model`).
 * @limitKind derived
 * @owner device/prims/rope.h
 * @unit dimensions / positions / base
 * @scope Qwen4 partial interleaved mRoPE trigonometry
 * @derivation `engine::model::{qsa_rope_dim, rope_theta, rope_fp64_threshold, max_positions, mrope_section}`
 * @from device/model.h engine::model
 */
inline constexpr unsigned rotary_dim = static_cast<unsigned>(engine::model::qsa_rope_dim);
inline constexpr unsigned pairs = rotary_dim / 2U;
inline constexpr double theta = engine::model::rope_theta;
inline constexpr unsigned fp64_threshold = static_cast<unsigned>(engine::model::rope_fp64_threshold);
inline constexpr unsigned max_context = static_cast<unsigned>(engine::model::max_positions);
inline constexpr unsigned mrope_section[3] = {
    static_cast<unsigned>(engine::model::mrope_section[0]),
    static_cast<unsigned>(engine::model::mrope_section[1]),
    static_cast<unsigned>(engine::model::mrope_section[2]),
};

static_assert(pairs == 32U, "inverse_frequency tables hold 32 pairs matching engine::model::qsa_rope_dim");
static_assert(mrope_section[0] + mrope_section[1] + mrope_section[2] == pairs, "interleaved mRoPE sections must cover all 32 rotary pairs");

/** 3D position coordinates (temporal, height, width) for interleaved mRoPE; text sets all three to the token index. */
struct Position3 {
	unsigned t;
	unsigned h;
	unsigned w;
};

/** Cosine and sine of one rotary pair's angle at a position. */
struct Rotation {
	float cos;
	float sin;
};

/** One rotated feature pair (feature j and feature j + 32). */
struct RotatedPair {
	float lo;
	float hi;
};

/** Exact 53-bit IEEE double values of `10_000_000^(-2j / 64)` for `j = 0..31`. */
inline constexpr double inverse_frequency_f64[pairs] = {
    0x1.0000000000000p+0,  0x1.3566562253c7ep-1,  0x1.75f034d79e965p-2,  0x1.c3f06b4e265cep-3,  0x1.111aedafb9a9dp-3,
    0x1.4a12ad8379eb8p-4,  0x1.8eec7def5d56cp-5,  0x1.e222ec75094e2p-6,  0x1.235a71c5ee5ccp-6,  0x1.6020a364b1284p-7,
    0x1.a99428b3d26b3p-8,  0x1.012cfaad0da13p-8,  0x1.36d219065ac0cp-9,  0x1.77a7d87ee61b0p-10, 0x1.c603c39630446p-11,
    0x1.125c04ab2d71fp-11, 0x1.4b96be9c2da2cp-12, 0x1.90c181b38fe22p-13, 0x1.e459c57e28a47p-14, 0x1.24b0fd0e890d4p-14,
    0x1.61bea2721385fp-15, 0x1.ab88830de4ad5p-16, 0x1.025b57369650bp-16, 0x1.383f8796f72a9p-17, 0x1.7961810874a9fp-18,
    0x1.c8198c91f9fccp-19, 0x1.139e9527f964ep-19, 0x1.4d1c97f4e952fp-20, 0x1.9298ace36f12ep-21, 0x1.e69338f8adcd3p-22,
    0x1.26091b11c8665p-22, 0x1.635e883bbc816p-23,
};

/** Nearest FP32 values of `10_000_000^(-2j / 64)` for fast evaluation below `fp64_threshold`. */
inline constexpr float inverse_frequency_f32[pairs] = {
    0x1.000000p+0F,  0x1.356656p-1F,  0x1.75f034p-2F,  0x1.c3f06cp-3F,  0x1.111aeep-3F,  0x1.4a12aep-4F,  0x1.8eec7ep-5F,  0x1.e222ecp-6F,
    0x1.235a72p-6F,  0x1.6020a4p-7F,  0x1.a99428p-8F,  0x1.012cfap-8F,  0x1.36d21ap-9F,  0x1.77a7d8p-10F, 0x1.c603c4p-11F, 0x1.125c04p-11F,
    0x1.4b96bep-12F, 0x1.90c182p-13F, 0x1.e459c6p-14F, 0x1.24b0fep-14F, 0x1.61bea2p-15F, 0x1.ab8884p-16F, 0x1.025b58p-16F, 0x1.383f88p-17F,
    0x1.796182p-18F, 0x1.c8198cp-19F, 0x1.139e96p-19F, 0x1.4d1c98p-20F, 0x1.9298acp-21F, 0x1.e69338p-22F, 0x1.26091cp-22F, 0x1.635e88p-23F,
};

/** Which stream axis (0 = temporal, 1 = height, 2 = width) supplies pair `pair`'s position in interleaved mRoPE. */
[[nodiscard]] constexpr auto mrope_axis(unsigned pair) -> unsigned {
	if ((pair % 3U) == 1U && pair < 3U * mrope_section[1]) {
		return 1U;
	}
	if ((pair % 3U) == 2U && pair < 3U * mrope_section[2]) {
		return 2U;
	}
	return 0U;
}

/** The position coordinate selected for `pair` under interleaved mRoPE `{11, 11, 10}`. */
[[nodiscard]] constexpr auto mrope_position(Position3 pos, unsigned pair) -> unsigned {
	unsigned const axis = mrope_axis(pair);
	if (axis == 1U) {
		return pos.h;
	}
	if (axis == 2U) {
		return pos.w;
	}
	return pos.t;
}

namespace detail {

// Three-part FP64 pi/2: the high (31 sig bits) and middle (32 sig bits) parts multiply every k < 2^20 exactly.
inline constexpr double half_pi_hi_f64 = 0x1.921fb544p+0;
inline constexpr double half_pi_mid_f64 = 0x1.0b4611a6p-34;
inline constexpr double half_pi_lo_f64 = 0x1.3198a2e037073p-69;
inline constexpr double two_over_pi_f64 = 0x1.45f306dc9c883p-1;
inline constexpr double round_shifter_f64 = 0x1.8p52;

// Four-part FP32 pi/2: first three parts each have <= 6 sig bits, so k * hp_i is exact for every k < 2^18 (pos < 262,144).
inline constexpr float half_pi_0_f32 = 0x1.90p+0F;
inline constexpr float half_pi_1_f32 = 0x1.08p-7F;
inline constexpr float half_pi_2_f32 = 0x1.f0p-13F;
inline constexpr float half_pi_3_f32 = 0x1.aa2216p-19F;
inline constexpr float two_over_pi_f32 = 0x1.45f306p-1F;
inline constexpr float round_shifter_f32 = 0x1.8p23F;

[[nodiscard]] consteval auto sqrt_f64(double x) -> double {
	double y = x > 0.0 ? 0.5 * (x + 1.0) : 0.0;
	for (int iter = 0; iter < 64; ++iter) {
		y = 0.5 * (y + x / y);
	}
	return y;
}

[[nodiscard]] consteval auto step_ratio_64_f64() -> double {
	double r = 1.0 / theta;
	for (int s = 0; s < 6; ++s) {
		r = sqrt_f64(r);
	}
	return r;
}

inline constexpr double odd_pair_ratio_64 = step_ratio_64_f64();

static_assert((odd_pair_ratio_64 * odd_pair_ratio_64 - inverse_frequency_f64[1]) < 1e-15 &&
                  (inverse_frequency_f64[1] - odd_pair_ratio_64 * odd_pair_ratio_64) < 1e-15,
              "64-pair odd-pair frequency ratio matches 1e7^(-1/64) to double precision");

template<unsigned Pairs>
[[nodiscard]] consteval auto build_inv_freq_f64() -> engine::model::Array<double, Pairs> {
	static_assert(Pairs == 32U || Pairs == 64U, "Qwen4 RoPE supports 32-pair (QSA/Indexer) and 64-pair (DFlash2) tables");
	engine::model::Array<double, Pairs> table{};
	if constexpr (Pairs == 32U) {
		for (engine::model::Count m = 0; m < pairs; ++m) {
			table[m] = inverse_frequency_f64[m];
		}
	} else {
		for (engine::model::Count m = 0; m < pairs; ++m) {
			table[2 * m] = inverse_frequency_f64[m];
			table[2 * m + 1] = inverse_frequency_f64[m] * odd_pair_ratio_64;
		}
	}
	return table;
}

template<unsigned Pairs>
[[nodiscard]] consteval auto build_inv_freq_f32() -> engine::model::Array<float, Pairs> {
	static_assert(Pairs == 32U || Pairs == 64U, "Qwen4 RoPE supports 32-pair (QSA/Indexer) and 64-pair (DFlash2) tables");
	engine::model::Array<float, Pairs> table{};
	if constexpr (Pairs == 32U) {
		for (engine::model::Count m = 0; m < pairs; ++m) {
			table[m] = inverse_frequency_f32[m];
		}
	} else {
		auto const f64 = build_inv_freq_f64<Pairs>();
		for (engine::model::Count j = 0; j < Pairs; ++j) {
			table[j] = static_cast<float>(f64[j]);
		}
	}
	return table;
}

template<unsigned Pairs>
inline constexpr engine::model::Array<double, Pairs> inv_freq_f64_table = build_inv_freq_f64<Pairs>();

template<unsigned Pairs>
inline constexpr engine::model::Array<float, Pairs> inv_freq_f32_table = build_inv_freq_f32<Pairs>();

[[nodiscard]] constexpr auto sine_series_f64(double r) -> double {
	double const z = r * r;
	double p = 1.0 / 355687428096000.0;
	p = p * z - 1.0 / 1307674368000.0;
	p = p * z + 1.0 / 6227020800.0;
	p = p * z - 1.0 / 39916800.0;
	p = p * z + 1.0 / 362880.0;
	p = p * z - 1.0 / 5040.0;
	p = p * z + 1.0 / 120.0;
	p = p * z - 1.0 / 6.0;
	return r + r * (z * p);
}

[[nodiscard]] constexpr auto cosine_series_f64(double r) -> double {
	double const z = r * r;
	double p = -1.0 / 6402373705728000.0;
	p = p * z + 1.0 / 20922789888000.0;
	p = p * z - 1.0 / 87178291200.0;
	p = p * z + 1.0 / 479001600.0;
	p = p * z - 1.0 / 3628800.0;
	p = p * z + 1.0 / 40320.0;
	p = p * z - 1.0 / 720.0;
	p = p * z + 1.0 / 24.0;
	p = p * z - 0.5;
	return 1.0 + z * p;
}

[[nodiscard]] constexpr auto sine_series_f32(float r) -> float {
	float const z = r * r;
	float p = 1.0F / 362880.0F;
	p = __builtin_fmaf(p, z, -1.0F / 5040.0F);
	p = __builtin_fmaf(p, z, 1.0F / 120.0F);
	p = __builtin_fmaf(p, z, -1.0F / 6.0F);
	return __builtin_fmaf(r * z, p, r);
}

[[nodiscard]] constexpr auto cosine_series_f32(float r) -> float {
	float const z = r * r;
	float p = -1.0F / 3628800.0F;
	p = __builtin_fmaf(p, z, 1.0F / 40320.0F);
	p = __builtin_fmaf(p, z, -1.0F / 720.0F);
	p = __builtin_fmaf(p, z, 1.0F / 24.0F);
	p = __builtin_fmaf(p, z, -0.5F);
	return __builtin_fmaf(z, p, 1.0F);
}

/** Branchless quadrant rotation for `q = k & 3`: eliminates 4-way divergent `brx.idx` jump tables bit-exactly. */
[[nodiscard]] constexpr auto quadrant_rotate(float c, float s, unsigned q) -> Rotation {
	unsigned const cb = __builtin_bit_cast(unsigned, c);
	unsigned const sb = __builtin_bit_cast(unsigned, s);
	bool const odd = (q & 1U) != 0U;
	unsigned const cos_flip = ((q + 1U) & 2U) << 30U;
	unsigned const sin_flip = (q & 2U) << 30U;
	return {
	    .cos = __builtin_bit_cast(float, (odd ? sb : cb) ^ cos_flip),
	    .sin = __builtin_bit_cast(float, (odd ? cb : sb) ^ sin_flip),
	};
}

}

/** Fast FP32 RoPE cos/sin from pre-multiplied angle `x` for positions below `fp64_threshold` (262,144). */
[[nodiscard]] constexpr auto rotation_angle_f32(float x) -> Rotation {
	float const k = __builtin_fmaf(x, detail::two_over_pi_f32, detail::round_shifter_f32) - detail::round_shifter_f32;
	float r = __builtin_fmaf(-k, detail::half_pi_0_f32, x);
	r = __builtin_fmaf(-k, detail::half_pi_1_f32, r);
	r = __builtin_fmaf(-k, detail::half_pi_2_f32, r);
	r = __builtin_fmaf(-k, detail::half_pi_3_f32, r);
	return detail::quadrant_rotate(detail::cosine_series_f32(r), detail::sine_series_f32(r), static_cast<unsigned>(k) & 3U);
}

/** Exact FP64 RoPE cos/sin from pre-multiplied angle `x` using 3-part pi/2 reduction (accurate through 1M). */
[[nodiscard]] constexpr auto rotation_angle_f64(double x) -> Rotation {
	double const k = (x * detail::two_over_pi_f64 + detail::round_shifter_f64) - detail::round_shifter_f64;
	double const r = ((x - k * detail::half_pi_hi_f64) - k * detail::half_pi_mid_f64) - k * detail::half_pi_lo_f64;
	return detail::quadrant_rotate(static_cast<float>(detail::cosine_series_f64(r)), static_cast<float>(detail::sine_series_f64(r)),
	                               static_cast<unsigned>(static_cast<unsigned long long>(k) & 3ULL));
}

/** Fast FP32 RoPE cos/sin for positions below `fp64_threshold` (262,144) on QSA 32-pair tables. */
[[nodiscard]] constexpr auto rotation_f32(unsigned pos, unsigned pair) -> Rotation {
	return rotation_angle_f32(static_cast<float>(pos) * inverse_frequency_f32[pair]);
}

/** Exact FP64 RoPE cos/sin using 53-bit `inverse_frequency_f64` and 3-part pi/2 reduction (accurate through 1M). */
[[nodiscard]] constexpr auto rotation_f64(unsigned pos, unsigned pair) -> Rotation {
	return rotation_angle_f64(static_cast<double>(pos) * inverse_frequency_f64[pair]);
}

/** Generalized RoPE cos/sin for `Pairs` (`32` QSA/Indexer partial mRoPE64 or `64` DFlash2 full RoPE128). */
template<unsigned Pairs>
[[nodiscard]] constexpr auto rotation(unsigned pos, unsigned pair) -> Rotation {
	static_assert(Pairs == 32U || Pairs == 64U, "Qwen4 RoPE supports 32-pair and 64-pair tables");
	// Essential branch: FP32 angle arithmetic drifts past 262,144 while FP64 has 1/64 throughput on sm_86 below it.
	if (pos >= fp64_threshold) {
		return rotation_angle_f64(static_cast<double>(pos) * detail::inv_freq_f64_table<Pairs>[pair]);
	}
	return rotation_angle_f32(static_cast<float>(pos) * detail::inv_freq_f32_table<Pairs>[pair]);
}

/** Qwen4 QSA 32-pair RoPE cos/sin for text token index `pos` and rotary pair `pair` (0..31). */
[[nodiscard]] constexpr auto rotation(unsigned pos, unsigned pair) -> Rotation {
	return rotation<pairs>(pos, pair);
}

/** Interleaved mRoPE cos/sin for 3D position `pos` and rotary pair `pair` (0..31). */
[[nodiscard]] constexpr auto rotation(Position3 pos, unsigned pair) -> Rotation {
	return rotation(mrope_position(pos, pair), pair);
}

/** Applies half-split rotary turn `rot` to feature pair `(lo, hi)`. */
[[nodiscard]] constexpr auto apply_pair(float lo, float hi, Rotation rot) -> RotatedPair {
	return {
	    .lo = __builtin_fmaf(lo, rot.cos, -(hi * rot.sin)),
	    .hi = __builtin_fmaf(hi, rot.cos, lo * rot.sin),
	};
}

}
