// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4 Lightning Indexer 4-head ReLU block scorer and atomic-free 4-pass 8-bit MSB radix-threshold top-512
// selector in SMEM (`DET=1`: zero global sorting, zero atomics, strictly ascending emission, ties broken to lowest ID).
#pragma once

#include "qwen4/common.h"

namespace engine::device::qwen4 {

inline constexpr unsigned radix_bins = 256U, radix_top_k = static_cast<unsigned>(model::idx_budget_blocks);
inline constexpr float inv_sqrt_idx_dim = 0.08838834764831845F;
static_assert(radix_top_k == 512U && model::idx_q_heads == 4 && model::idx_head_dim == 128);

struct alignas(128) RadixTop512Shared {
	unsigned warp_hist[8][radix_bins], hist[radix_bins], warp_eq[8], warp_sel[8];
	unsigned prefix, remaining, strict_above;
};

#if defined(__CUDA_ARCH__)

/** Warp-cooperative 4-head ReLU Indexer score of one 128-dim K vector -> order-preserving `uint32_t` bit key. */
[[nodiscard]] __attribute__((device, always_inline)) inline auto
score_indexer_block_warp(float const (&q_idx)[model::idx_q_heads][model::idx_head_dim], prims::Bf16 const* k_vec_ptr,
                         unsigned lane) -> unsigned {
	float k[4];
	load_bf16_quad(k_vec_ptr, lane, prims::policy<prims::Eviction::First>(), k);
	float score_sum = 0.0F;
	Count const base4 = Count{4} * lane;
#pragma unroll
	for (unsigned h = 0U; h < static_cast<unsigned>(model::idx_q_heads); ++h) {
		float const d = __builtin_fmaf(
		    q_idx[h][base4 + 3], k[3],
		    __builtin_fmaf(q_idx[h][base4 + 2], k[2], __builtin_fmaf(q_idx[h][base4 + 1], k[1], q_idx[h][base4] * k[0])));
		score_sum += __builtin_fmaxf(prims::warp_sum(d), 0.0F);
	}
	float const total = score_sum * inv_sqrt_idx_dim;
	return __builtin_bit_cast(unsigned, total > 0.0F ? total : 0.0F);
}

/** Atomic-free 256-thread 4-pass 8-bit MSB radix-threshold top-512 selector in SMEM (strictly ascending emission). */
template<SyncPolicy Sync, class EmitFn>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
select_top512_radix(RadixTop512Shared& sh, unsigned const* score_u32, unsigned total_blocks, unsigned tid, unsigned warp, unsigned lane,
                    Sync& sync, EmitFn&& emit) -> unsigned {
	auto const once = prims::policy<prims::Eviction::First>();
	if (total_blocks <= radix_top_k) {
		for (unsigned g = tid; g < total_blocks; g += 256U) { emit(g, g); }
		return total_blocks;
	}
	if (tid == 0U) { sh.prefix = 0U; sh.remaining = radix_top_k; sh.strict_above = 0U; }
	sync.sync();

	unsigned const aligned_end = ((total_blocks + 255U) / 256U) * 256U;
	for (unsigned pass = 0U; pass < 4U; ++pass) {
		unsigned const shift = 24U - pass * 8U, prefix_mask = pass == 0U ? 0U : (~0U << (shift + 8U)), cur_prefix = sh.prefix;
#pragma unroll
		for (unsigned b = 0U; b < 8U; ++b) { sh.warp_hist[warp][b * 32U + lane] = 0U; }
		prims::sync_warp();
		for (unsigned base = 0U; base < aligned_end; base += 256U) {
			unsigned const g = base + tid;
			bool valid = false;
			unsigned bin = 0U;
			if (g < total_blocks) {
				unsigned const s = prims::load_word(score_u32 + g, once);
				if ((s & prefix_mask) == cur_prefix) { valid = true; bin = (s >> shift) & 0xffU; }
			}
			for (unsigned pending = prims::ballot(valid); pending != 0U; pending = prims::ballot(valid)) {
				unsigned const leader = static_cast<unsigned>(__builtin_ctz(pending));
				unsigned const leader_bin = prims::broadcast(bin, leader), same = prims::ballot(valid && bin == leader_bin);
				// A bin's leader can change between batches. Its initializing lane owns every update, even in a partial batch.
				if (lane == (leader_bin & 31U)) { sh.warp_hist[warp][leader_bin] += static_cast<unsigned>(__builtin_popcount(same)); }
				if (valid && bin == leader_bin) { valid = false; }
			}
		}
		sync.sync();
		unsigned bin_total = 0U;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) { bin_total += sh.warp_hist[w][tid]; }
		sh.hist[tid] = bin_total;
		sync.sync();
		if (tid == 0U) {
			unsigned acc_above = 0U, chosen_bin = 0U;
			for (int b = static_cast<int>(radix_bins) - 1; b >= 0; --b) {
				unsigned const c = sh.hist[static_cast<unsigned>(b)];
				if (acc_above + c >= sh.remaining) { chosen_bin = static_cast<unsigned>(b); break; }
				acc_above += c;
			}
			sh.strict_above += acc_above;
			sh.remaining -= acc_above;
			sh.prefix = cur_prefix | (chosen_bin << shift);
		}
		sync.sync();
	}

	unsigned const tau = sh.prefix, tie_quota = radix_top_k - sh.strict_above;
	auto prefix_rank = [&] __attribute__((always_inline)) (bool flag, unsigned (&warp_counts)[8], unsigned base_offset,
	                                                       unsigned& out_total) -> unsigned {
		unsigned const mask = prims::ballot(flag), in_warp = static_cast<unsigned>(__builtin_popcount(mask & prims::lanes_below()));
		if (lane == 0U) { warp_counts[warp] = static_cast<unsigned>(__builtin_popcount(mask)); }
		sync.sync();
		unsigned before = base_offset, tot = 0U;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) { if (w < warp) { before += warp_counts[w]; } tot += warp_counts[w]; }
		out_total = tot;
		return before + in_warp;
	};
	unsigned eq_seen = 0U, emitted = 0U;
	for (unsigned base = 0U; base < aligned_end && emitted < radix_top_k; base += 256U) {
		unsigned const g = base + tid, s = g < total_blocks ? prims::load_word(score_u32 + g, once) : 0U;
		bool const is_gt = g < total_blocks && s > tau, is_eq = g < total_blocks && s == tau;
		unsigned chunk_eq = 0U, chunk_sel = 0U;
		unsigned const eq_rank = prefix_rank(is_eq, sh.warp_eq, eq_seen, chunk_eq);
		bool const take = is_gt || (is_eq && eq_rank < tie_quota);
		unsigned const sel_rank = prefix_rank(take, sh.warp_sel, emitted, chunk_sel);
		if (take) { emit(sel_rank, g); }
		eq_seen += chunk_eq;
		emitted += chunk_sel;
	}
	return emitted;
}

#endif

}
