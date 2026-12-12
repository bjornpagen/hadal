// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4 Mixture-of-Experts and Split-KV helpers:
// - Deterministic 256-expert softmax + top-8 selection (ties broken strictly to lowest expert ID) + renormalization
// - Deterministic MoE token combine (shared-expert scalar sigmoid gate + fixed ascending route order `k = 0..7`)
// - Deterministic ascending Split-KV online-softmax merge across split partials
#pragma once

#include "prims/budget.h"
#include "prims/sfu.h"
#include "qwen4/common.h"

namespace engine::device::qwen4 {

using RouteWarps = prims::Warps<0, model::num_experts / prims::sm86.warp_threads>;

#if defined(__CUDA_ARCH__)

struct RoutePrefix { unsigned pair_begin, tile_begin, tile_count; };

// Each nonempty tile consumes at least one pair, so neither 16-bit prefix can overflow or carry into its neighbor.
template<unsigned TileRows>
[[nodiscard]] __attribute__((device, always_inline)) inline auto route_prefix(unsigned pairs, unsigned (&totals)[RouteWarps::count]) -> RoutePrefix {
	static_assert(model::num_experts == prims::NamedBarrier<1, RouteWarps::count>::threads && TileRows > 0 && TileRows <= model::prefill_max_chunk_tokens &&
	              model::max_verify_rows <= model::prefill_max_chunk_tokens && model::prefill_max_chunk_tokens * model::top_k_experts < (1U << 16U));
	unsigned const tiles = (pairs + TileRows - 1U) / TileRows;
	unsigned const lane = prims::lane(), warp = prims::warp_in_block(), packed = pairs | (tiles << 16U);
	unsigned sum = packed;
#pragma unroll
	for (unsigned d = 1U; d < 32U; d *= 2U) {
		unsigned const prev = prims::shuffle_up(sum, d);
		if (lane >= d) { sum += prev; }
	}
	if (lane == 31U) { totals[warp] = sum; }
	prims::NamedBarrier<1, RouteWarps::count>::sync();
	sum -= packed;
	sum += prims::warp_sum(lane < warp ? totals[lane] : 0U);
	return {.pair_begin = sum & 0xffffU, .tile_begin = sum >> 16U, .tile_count = tiles};
}

/** Deterministic warp-cooperative 256-expert softmax + top-8 selection (zero local arrays, zero `.local` spill). */
template<class LogitElem, class EmitFn>
__attribute__((device, always_inline)) inline void moe_router_top8_softmax_warp(LogitElem const* logits, unsigned row, LogitStatus& status, EmitFn&& emit) {
	unsigned const lane = prims::lane();
	float vals[RouteWarps::count], local_max = -__builtin_inff(), local_sum = 0.0F;
#pragma unroll
	for (int e = 0; e < RouteWarps::count; ++e) {
		vals[e] = act_as_f32(logits[static_cast<unsigned>(e) * 32U + lane]);
		local_max = __builtin_fmaxf(local_max, rankable_logit(vals[e]));
	}
	float const max_l = prims::warp_max(local_max);
	// A failed row must still finish both ranks' exchanges. The existing max vote covers even a single negative infinity.
	if (lane == 0U && max_l == __builtin_inff()) { status = LogitStatus::Nonfinite; }
#pragma unroll
	for (int e = 0; e < RouteWarps::count; ++e) { vals[e] = prims::sfu::fast_exp(vals[e] - max_l); local_sum += vals[e]; }
	float const inv_sum = prims::sfu::rcp_approx(prims::warp_sum(local_sum));
	// Nonnegative FP32 magnitudes sort as unsigned words. The sign bit distinguishes every live choice from zeroed winners.
	unsigned keys[RouteWarps::count];
#pragma unroll
	for (int e = 0; e < RouteWarps::count; ++e) { keys[e] = __builtin_bit_cast(unsigned, vals[e] * inv_sum) | 0x8000'0000U; }

	unsigned chosen_e = 0U;
	float chosen_w = 0.0F, top_sum = 0.0F;
	for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
		unsigned lane_best = 0U, lane_best_e = lane;
#pragma unroll
		for (unsigned e = 0U; e < RouteWarps::count; ++e) {
			if (keys[e] > lane_best) { lane_best = keys[e]; lane_best_e = e * 32U + lane; }
		}
		unsigned const best = prims::warp_max(lane_best);
		unsigned const best_e = prims::warp_min(lane_best == best ? lane_best_e : static_cast<unsigned>(model::num_experts));
		float const best_p = __builtin_bit_cast(float, best & 0x7fff'ffffU);
		if (lane == k) { chosen_e = best_e; chosen_w = best_p; }
		top_sum += best_p;
#pragma unroll
		for (unsigned e = 0U; e < RouteWarps::count; ++e) { if (e * 32U + lane == best_e) { keys[e] = 0U; } }
	}
	if (lane < static_cast<unsigned>(model::top_k_experts)) { emit(row * static_cast<unsigned>(model::top_k_experts) + lane, chosen_e, chosen_w * prims::sfu::rcp_approx(top_sum)); }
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
	float const sg_part = fma_chunk_dot(prims::load(vector_at<prims::Chunk>(sub_in_row, tid), reused), sg_w, 0.0F);
	float const sg_val = prims::sfu::fast_sigmoid(prims::block_sum_f32<8U>(sg_part, warp_scratch, sync));
	return moe_combine_chunk(
	    prims::load(vector_at<prims::Chunk>(shared_out_row, tid), once), sg_val, route_weight,
	    [&] __attribute__((always_inline)) (unsigned k) -> prims::Chunk {
		    return prims::load(vector_at<prims::Chunk>(routed_row_ptr(k), tid), once);
	    });
}

/** Deterministic ascending Split-KV online-softmax merge over `NumSplits` base-2 log2-scaled partials. */
template<unsigned NumSplits, class GetMaxFn, class GetSumFn, class GetAccFn>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
split_kv_online_merge(GetMaxFn&& get_max, GetSumFn&& get_sum, GetAccFn&& get_acc) -> float {
	float m_global = -prims::math::infinity, l_global = 0.0F, o_merged = 0.0F;
#pragma unroll
	for (unsigned s = 0U; s < NumSplits; ++s) { m_global = __builtin_fmaxf(m_global, get_max(s)); }
#pragma unroll
	for (unsigned s = 0U; s < NumSplits; ++s) {
		float const w_s = prims::sfu::attention_mass(get_max(s), m_global);
		l_global = __builtin_fmaf(get_sum(s), w_s, l_global);
		o_merged = __builtin_fmaf(get_acc(s), w_s, o_merged);
	}
	return l_global > 0.0F ? o_merged * prims::sfu::rcp_approx(l_global) : 0.0F;
}

#endif

}
