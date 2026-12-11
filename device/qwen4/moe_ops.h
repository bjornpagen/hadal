// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4 Mixture-of-Experts and Split-KV helpers:
// - Deterministic 256-expert softmax + top-8 selection (ties broken strictly to lowest expert ID) + renormalization
// - Deterministic MoE token combine (shared-expert scalar sigmoid gate + fixed ascending route order `k = 0..7`)
// - Deterministic ascending Split-KV online-softmax merge across split partials
#pragma once

#include "prims/sfu.h"
#include "qwen4/common.h"

namespace engine::device::qwen4 {

#if defined(__CUDA_ARCH__)

/** Deterministic warp-cooperative 256-expert softmax + top-8 selection (zero local arrays, zero `.local` spill). */
template<class LogitElem, class EmitFn>
__attribute__((device, always_inline)) inline void moe_router_top8_softmax_warp(LogitElem const* logits, unsigned lane, EmitFn&& emit) {
	float vals[8], local_max = -__builtin_inff(), local_sum = 0.0F;
#pragma unroll
	for (int e = 0; e < 8; ++e) {
		vals[e] = act_as_f32(logits[static_cast<unsigned>(e) * 32U + lane]);
		local_max = __builtin_fmaxf(local_max, vals[e]);
	}
	float const max_l = prims::warp_max(local_max);
#pragma unroll
	for (int e = 0; e < 8; ++e) { vals[e] = prims::sfu::fast_exp(vals[e] - max_l); local_sum += vals[e]; }
	float const inv_sum = prims::sfu::rcp_approx(prims::warp_sum(local_sum));
#pragma unroll
	for (int e = 0; e < 8; ++e) { vals[e] *= inv_sum; }

	unsigned chosen_e = 0U;
	float chosen_w = 0.0F, top_sum = 0.0F;
	for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
		float lane_best = -1.0F;
		unsigned lane_best_e = static_cast<unsigned>(model::num_experts);
#pragma unroll
		for (int e = 0; e < 8; ++e) {
			unsigned const exp_id = static_cast<unsigned>(e) * 32U + lane;
			if (vals[e] > lane_best || (vals[e] == lane_best && exp_id < lane_best_e)) { lane_best = vals[e]; lane_best_e = exp_id; }
		}
		float const best_p = prims::warp_max(lane_best);
		unsigned const best_e = prims::warp_min(lane_best == best_p ? lane_best_e : static_cast<unsigned>(model::num_experts));
		if (lane == k) { chosen_e = best_e; chosen_w = best_p; }
		top_sum += best_p;
#pragma unroll
		for (int e = 0; e < 8; ++e) { if (static_cast<unsigned>(e) * 32U + lane == best_e) { vals[e] = -2.0F; } }
	}
	float const inv_top = top_sum > 0.0F ? prims::sfu::rcp_approx(top_sum) : 0.0F;
	if (lane < static_cast<unsigned>(model::top_k_experts)) { emit(lane, chosen_e, chosen_w * inv_top); }
}

/** Combines one 8-BF16 chunk of `sg_val * shared_chunk + sum_{k=0..7}(route_weight(k) * routed_chunk(k))`. */
template<class WeightFn, class RoutedChunkFn>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
moe_combine_chunk(prims::Chunk shared_chunk, float sg_val, WeightFn&& route_weight, RoutedChunkFn&& routed_chunk) -> prims::Chunk {
	float acc[8];
	unpack_chunk_only(shared_chunk, acc);
#pragma unroll
	for (int i = 0; i < 8; ++i) { acc[i] *= sg_val; }
#pragma unroll
	for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
		float const wk = route_weight(k);
		float rv[8];
		unpack_chunk_only(routed_chunk(k), rv);
#pragma unroll
		for (int i = 0; i < 8; ++i) { acc[i] = __builtin_fmaf(wk, rv[i], acc[i]); }
	}
	return pack_chunk_bf16(acc);
}

/** Deterministic 256-thread MoE token combine (shared-expert sigmoid gate + ascending `k = 0..7` sum). */
template<SyncPolicy Sync, class WeightFn, class RoutedRowFn>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
moe_combine_token_chunk(prims::Bf16 const* sub_in_row, prims::Chunk sg_w, prims::Bf16 const* shared_out_row, float* warp_scratch,
                        unsigned tid, Sync& sync, WeightFn&& route_weight, RoutedRowFn&& routed_row_ptr) -> prims::Chunk {
	auto const [once, reused] = policies();
	float const sg_part = fma_chunk_dot(prims::load(aligned_ptr<prims::Chunk>(sub_in_row) + tid, reused), sg_w, 0.0F);
	float const sg_val = prims::sfu::fast_sigmoid(prims::block_sum_f32<8U>(sg_part, warp_scratch, sync));
	return moe_combine_chunk(
	    prims::load(aligned_ptr<prims::Chunk>(shared_out_row) + tid, once), sg_val, route_weight,
	    [&] __attribute__((always_inline)) (unsigned k) -> prims::Chunk {
		    return prims::load(aligned_ptr<prims::Chunk>(routed_row_ptr(k)) + tid, once);
	    });
}

/** Deterministic ascending Split-KV online-softmax merge over `NumSplits` base-2 log2-scaled partials. */
template<unsigned NumSplits, class GetMaxFn, class GetSumFn, class GetAccFn>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
split_kv_online_merge(GetMaxFn&& get_max, GetSumFn&& get_sum, GetAccFn&& get_acc) -> float {
	float m_global = -__builtin_inff(), l_global = 0.0F, o_merged = 0.0F;
#pragma unroll
	for (unsigned s = 0U; s < NumSplits; ++s) { m_global = __builtin_fmaxf(m_global, get_max(s)); }
#pragma unroll
	for (unsigned s = 0U; s < NumSplits; ++s) {
		float const sum_e = get_sum(s);
		float const w_s = sum_e > 0.0F ? prims::sfu::ex2_approx(get_max(s) - m_global) : 0.0F;
		l_global = __builtin_fmaf(sum_e, w_s, l_global);
		o_merged = __builtin_fmaf(get_acc(s), w_s, o_merged);
	}
	return l_global > 0.0F ? o_merged * prims::sfu::rcp_approx(l_global) : 0.0F;
}

#endif

}
