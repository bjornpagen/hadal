// SPDX-License-Identifier: AGPL-3.0-only
//
// Hardware SFU fast math primitives for ML-lossless Qwen4 kernels (`ex2.approx.ftz.f32`, `rsqrt.approx.f32`,
// `rcp.approx.f32`, `lg2.approx.ftz.f32`) with constexpr host equivalents so every composite activation can be
// verified exhaustively on the host.
#pragma once

#include "prims/transcendental.h"

#if defined(__CUDA_ARCH__)
#include "prims/isa.h"
#define ENGINE_SFU_QUAL __attribute__((device)) inline
#else
#define ENGINE_SFU_QUAL constexpr
#endif

namespace engine::device::prims::sfu {

inline constexpr float log2_e = 1.4426950408889634F;
inline constexpr float ln2 = 0.6931471805599453F;

#if defined(__CUDA_ARCH__)
static_assert(ptx_isa >= 70, "SFU primitives require PTX ISA >= 7.0");
static_assert(sm >= 80, "SFU primitives require sm_80 or newer");
static_assert(available(isa::sfu), "SFU primitives require isa::sfu");

// PTX 7.0+, sm_80+. A plain cast can round a negative or positive screening bound below its exact value.
[[nodiscard]] __attribute__((device)) inline auto narrow_up(double value) -> float {
	float out;
	asm("cvt.rp.f32.f64 %0, %1;" : "=f"(out) : "d"(value));
	return out;
}

/** Hardware SFU 2^x with subnormal flush-to-zero (`ex2.approx.ftz.f32`). */
[[nodiscard]] __attribute__((device)) inline auto ex2_approx(float x) -> float {
	float out = 0.0F;
	// Why ptx: ex2.approx.ftz.f32 has no ungated nvvm builtin at ptx 9.3.
	asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
	return out;
}

/** Hardware SFU reciprocal square root (`rsqrt.approx.f32`). */
[[nodiscard]] __attribute__((device)) inline auto rsqrt_approx(float x) -> float {
	float out = 0.0F;
	// Why ptx: rsqrt.approx.f32 has no ungated nvvm builtin at ptx 9.3.
	asm("rsqrt.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
	return out;
}

/** Hardware SFU reciprocal (`rcp.approx.f32`). */
[[nodiscard]] __attribute__((device)) inline auto rcp_approx(float x) -> float {
	float out = 0.0F;
	// Why ptx: rcp.approx.f32 has no ungated nvvm builtin at ptx 9.3.
	asm("rcp.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
	return out;
}

/** Hardware SFU base-2 logarithm (`lg2.approx.ftz.f32`). */
[[nodiscard]] __attribute__((device)) inline auto lg2_approx(float x) -> float {
	float out = 0.0F;
	// Why ptx: lg2.approx.ftz.f32 has no ungated nvvm builtin at ptx 9.3.
	asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
	return out;
}
#else
/** Host constexpr equivalent of `ex2.approx.ftz.f32`: exact range split with subnormals flushed to zero. */
[[nodiscard]] constexpr auto ex2_approx(float x) -> float {
	if (x != x) {
		return x + x;
	}
	if (x >= 128.0F) {
		return math::infinity;
	}
	if (x < -126.0F) {
		return 0.0F;
	}
	constexpr float shifter = 0x1.8p23F;
	float const shifted = x + shifter;
	float const k_float = shifted - shifter;
	int const k = static_cast<int>(math::bits(shifted)) - static_cast<int>(math::bits(shifter));
	float const frac = x - k_float;
	float const r = frac * ln2;
	float q = 1.0F / 5040.0F;
	q = math::fma(q, r, 1.0F / 720.0F);
	q = math::fma(q, r, 1.0F / 120.0F);
	q = math::fma(q, r, 1.0F / 24.0F);
	q = math::fma(q, r, 1.0F / 6.0F);
	q = math::fma(q, r, 0.5F);
	float const mantissa = 1.0F + math::fma(q, r * r, r);
	float const scaled = math::scale(mantissa, k);
	return scaled < 0x1p-126F ? 0.0F : scaled;
}

/** Host constexpr equivalent of `rsqrt.approx.f32`. */
[[nodiscard]] constexpr auto rsqrt_approx(float x) -> float {
	return math::rsqrt(x);
}

/** Host constexpr equivalent of `rcp.approx.f32`. */
[[nodiscard]] constexpr auto rcp_approx(float x) -> float {
	return 1.0F / x;
}

/** Host constexpr equivalent of `lg2.approx.ftz.f32`. */
[[nodiscard]] constexpr auto lg2_approx(float x) -> float {
	return math::log(x) * log2_e;
}
#endif

// An empty tile shifts by zero so every masked score stays at negative infinity.
[[nodiscard]] ENGINE_SFU_QUAL auto attention_mass(float score, float maximum) -> float {
	float const origin = maximum == -math::infinity ? 0.0F : maximum;
#if defined(__CUDA_ARCH__)
	// PTX 7.0+, sm_80+. Fusing the scale into this subtraction would shift the rounded peak away from zero.
	asm("sub.rn.f32 %0, %0, %1;" : "+f"(score) : "f"(origin));
#else
	score -= origin;
#endif
	return ex2_approx(score);
}

/** Fast e^x via hardware SFU `ex2_approx(x * log2_e)`. */
[[nodiscard]] ENGINE_SFU_QUAL auto fast_exp(float x) -> float {
	return ex2_approx(x * log2_e);
}

/** Fast sigmoid `1 / (1 + e^-x)` via `ex2_approx` and `rcp_approx`. */
[[nodiscard]] ENGINE_SFU_QUAL auto fast_sigmoid(float x) -> float {
	return rcp_approx(1.0F + ex2_approx(-x * log2_e));
}

/** Fast SiLU `x * sigmoid(x)` via `fast_sigmoid`. */
[[nodiscard]] ENGINE_SFU_QUAL auto fast_silu(float x) -> float {
	return x * fast_sigmoid(x);
}

/**
 * Fast softplus `ln(1 + e^x)` without overflow or cancellation: returns `x` above 20, evaluates the 4-term log1p
 * series of `fast_exp(x)` below -4 (avoiding `1 + u` cancellation near 1), and uses `lg2_approx` in [-4, 20].
 */
[[nodiscard]] ENGINE_SFU_QUAL auto fast_softplus(float x) -> float {
	if (x != x) {
		return x + x;
	}
	if (x > 20.0F) {
		return x;
	}
	if (x < -4.0F) {
		float const u = fast_exp(x);
		float p = -0.25F;
		p = math::fma(p, u, 1.0F / 3.0F);
		p = math::fma(p, u, -0.5F);
		return math::fma(u * u, p, u);
	}
	float const abs_x = x < 0.0F ? -x : x;
	float const tail = ln2 * lg2_approx(1.0F + fast_exp(-abs_x));
	return x > 0.0F ? x + tail : tail;
}

}

#undef ENGINE_SFU_QUAL
