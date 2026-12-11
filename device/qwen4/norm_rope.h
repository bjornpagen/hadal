// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4 RMSNorm (`OnePlusWeight` and plain `Weight`), per-head RMSNorm + fused FP32/FP64 RoPE
// (`32` pairs for QSA/Indexer, `64` pairs for DFlash2, `ChunkedShuffle` and `StridedInReg` warp layouts),
// and BF16x2 vectorized SwiGLU.
#pragma once

#include "prims/rope.h"
#include "prims/sfu.h"
#include "qwen4/common.h"

namespace engine::device::qwen4 {

enum class RopeLayout : unsigned char { ChunkedShuffle, StridedInReg };
enum class NormDst : unsigned char { Global, Shared };

#if defined(__CUDA_ARCH__)

template<model::NormScale Scale>
[[nodiscard]] __attribute__((device, always_inline)) inline auto norm_weight(float w) -> float {
	if constexpr (Scale == model::NormScale::OnePlusWeight) { return 1.0F + w; } else { return w; }
}

/** True 1-pass deterministic 256-thread 128-bit vectorized RMSNorm over `Dim` BF16 elements (global or SMEM output). */
template<unsigned Dim, model::NormScale Scale, NormDst Dst, SyncPolicy Sync>
__attribute__((device, always_inline)) inline void rmsnorm_block256(prims::Bf16 const* input, prims::Bf16 const* weight,
                                                                    prims::Bf16* output, float* warp_scratch, Sync& sync) {
	static_assert(Dim % (256U * 8U) == 0U);
	constexpr unsigned chunks_per_thread = Dim / (256U * 8U);
	unsigned const tid = prims::thread_in_block();
	auto const [once, reused] = policies();
	auto const* const in_c = aligned_ptr<prims::Chunk>(input);
	auto const* const w_c = aligned_ptr<prims::Chunk>(weight);
	float vals[chunks_per_thread][8];
	float sum_sq = 0.0F;
#pragma unroll
	for (unsigned c = 0U; c < chunks_per_thread; ++c) {
		Count const off = static_cast<Count>(c) * 256U + tid;
		sum_sq += unpack_chunk_f32(prims::load(in_c + off, reused), vals[c]);
	}
	float const inv_rms = prims::sfu::rsqrt_approx(
	    __builtin_fmaf(prims::block_sum_f32<8U>(sum_sq, warp_scratch, sync), 1.0F / static_cast<float>(Dim), model::rms_eps));
#pragma unroll
	for (unsigned c = 0U; c < chunks_per_thread; ++c) {
		Count const off = static_cast<Count>(c) * 256U + tid;
		float wv[8];
		unpack_chunk_only(prims::load_constant(w_c + off, once), wv);
#pragma unroll
		for (int i = 0; i < 8; ++i) { vals[c][i] = vals[c][i] * inv_rms * norm_weight<Scale>(wv[i]); }
		prims::Chunk const out_c = pack_chunk_bf16(vals[c]);
		if constexpr (Dst == NormDst::Global) {
			prims::store(aligned_ptr<prims::Chunk>(output) + off, out_c, reused);
		} else {
			prims::store_shared(prims::shared_address(aligned_ptr<prims::Chunk>(output) + off), out_c);
		}
	}
	if constexpr (Dst == NormDst::Shared) { sync.sync(); }
}

/** Warp-cooperative per-head RMSNorm + half-split RoPE in registers (`0xffffffff` full-warp convergence). */
template<unsigned HeadDim, unsigned RopePairs, model::NormScale Scale, RopeLayout Layout>
__attribute__((device, always_inline)) inline void head_rmsnorm_rope_warp(float (&vals)[HeadDim / 32U], prims::Bf16 const* norm_w,
                                                                          unsigned pos, unsigned lane) {
	constexpr unsigned elems = HeadDim / 32U;
	static_assert((HeadDim == 128U || HeadDim == 256U) && (RopePairs == 32U || RopePairs == 64U) && 2U * RopePairs <= HeadDim);
	auto const once = prims::policy<prims::Eviction::First>();
	float sq = 0.0F;
#pragma unroll
	for (unsigned j = 0U; j < elems; ++j) { sq = __builtin_fmaf(vals[j], vals[j], sq); }
	float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(prims::warp_sum(sq), 1.0F / static_cast<float>(HeadDim), model::rms_eps));

	if constexpr (Layout == RopeLayout::ChunkedShuffle) {
		static_assert(RopePairs % elems == 0U);
		constexpr unsigned dist = RopePairs / elems;
		float wv[elems];
		if constexpr (elems == 8U) { unpack_chunk_only(prims::load_constant(aligned_ptr<prims::Chunk>(norm_w) + lane, once), wv); }
		else { load_bf16_quad(norm_w, lane, once, wv); }
#pragma unroll
		for (unsigned j = 0U; j < elems; ++j) { vals[j] *= inv_rms * norm_weight<Scale>(wv[j]); }
		unsigned const is_hi = lane / dist, pair_base = (lane % dist) * elems;
#pragma unroll
		for (unsigned j = 0U; j < elems; ++j) {
			float const partner = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, vals[j]), dist));
			if (lane < 2U * dist) {
				prims::rope::RotatedPair const turned = prims::rope::apply_pair(
				    is_hi == 0U ? vals[j] : partner, is_hi == 0U ? partner : vals[j], prims::rope::rotation<RopePairs>(pos, pair_base + j));
				vals[j] = is_hi == 0U ? turned.lo : turned.hi;
			}
		}
	} else {
#pragma unroll
		for (unsigned s = 0U; s < elems; ++s) { vals[s] *= inv_rms * norm_weight<Scale>(prims::widen(norm_w[s * 32U + lane])); }
		if constexpr (RopePairs == 32U) {
			prims::rope::RotatedPair const t = prims::rope::apply_pair(vals[0], vals[1], prims::rope::rotation<32U>(pos, lane));
			vals[0] = t.lo; vals[1] = t.hi;
		} else {
			prims::rope::RotatedPair const t0 = prims::rope::apply_pair(vals[0], vals[2], prims::rope::rotation<64U>(pos, lane));
			prims::rope::RotatedPair const t1 = prims::rope::apply_pair(vals[1], vals[3], prims::rope::rotation<64U>(pos, lane + 32U));
			vals[0] = t0.lo; vals[2] = t0.hi; vals[1] = t1.lo; vals[3] = t1.hi;
		}
	}
}

/** Convenience in-place BF16 warp head RMSNorm + RoPE (handles both `ChunkedShuffle` and `StridedInReg`). */
template<unsigned HeadDim, unsigned RopePairs, model::NormScale Scale, RopeLayout Layout>
__attribute__((device, always_inline)) inline void head_rmsnorm_rope_in_place(prims::Bf16* vec, prims::Bf16 const* norm_w,
                                                                              unsigned pos, unsigned lane) {
	constexpr unsigned elems = HeadDim / 32U;
	float vals[elems];
	if constexpr (Layout == RopeLayout::ChunkedShuffle) {
		auto const reused = prims::policy<prims::Eviction::Last>();
		if constexpr (elems == 8U) {
			auto* const chunks = aligned_ptr<prims::Chunk>(vec);
			unpack_chunk_only(prims::load(chunks + lane, reused), vals);
			head_rmsnorm_rope_warp<HeadDim, RopePairs, Scale, Layout>(vals, norm_w, pos, lane);
			prims::store(chunks + lane, pack_chunk_bf16(vals), reused);
		} else {
			load_bf16_quad(vec, lane, reused, vals);
			head_rmsnorm_rope_warp<HeadDim, RopePairs, Scale, Layout>(vals, norm_w, pos, lane);
			store_bf16_quad(vec, lane, vals, reused);
		}
	} else {
#pragma unroll
		for (unsigned s = 0U; s < elems; ++s) { vals[s] = prims::widen(vec[s * 32U + lane]); }
		head_rmsnorm_rope_warp<HeadDim, RopePairs, Scale, Layout>(vals, norm_w, pos, lane);
#pragma unroll
		for (unsigned s = 0U; s < elems; ++s) { vec[s * 32U + lane] = prims::round_to_bf16(vals[s]); }
	}
}

/** 128-bit `Chunk`-vectorized elementwise SwiGLU: `out[i] = fast_silu(gate[i]) * up[i]` across `total_chunks` 8-BF16 chunks. */
__attribute__((device, always_inline)) inline void swiglu_range(prims::Bf16 const* gate, prims::Bf16 const* up, prims::Bf16* out,
                                                                Count total_chunks, Count start_chunk, Count stride) {
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto const* const gc = aligned_ptr<prims::Chunk>(gate);
	auto const* const uc = aligned_ptr<prims::Chunk>(up);
	auto* const oc = aligned_ptr<prims::Chunk>(out);
	for (Count idx = start_chunk; idx < total_chunks; idx += stride) {
		float gv[8], uv[8];
		unpack_chunk_only(prims::load(gc + idx, reused), gv);
		unpack_chunk_only(prims::load(uc + idx, reused), uv);
#pragma unroll
		for (int i = 0; i < 8; ++i) { gv[i] = prims::sfu::fast_silu(gv[i]) * uv[i]; }
		prims::store(oc + idx, pack_chunk_bf16(gv), reused);
	}
}

#endif

}
