// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared sm_86 device primitives for Qwen4-35B-A3B speculative drafters: cluster L2 epoch handoff (zero atomic grid
// barriers), (1 + w)-centered RMSNorm, deterministic top-K ranking/merge, and full-248K 3-plane screened exact &
// FP8 E4M3 `lm_head` with 0-cost mask-free fast path and warp-broadcast 32-bit grammar draft-masking.
#pragma once

#include "prims/fp8_e4m3.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/numeric.h"
#include "prims/nvlink.h"
#include "prims/order.h"
#include "prims/reduce.h"
#include "prims/sfu.h"
#include "prims/sync.h"
#include "prims/thread.h"
#include "qwen4_draft/layout.h"

namespace engine::device::qwen4_draft {

inline constexpr float neg_inf_score = -1.0e30F;
inline constexpr unsigned short lo12_escape_nonzero = 0xfffU;
inline constexpr unsigned short lo12_escape_zero_mag = 0x7ffU;

/** Total order on draft candidates: higher score first, lower token ID breaks ties (`DET=1`). */
[[nodiscard]] __attribute__((device, always_inline)) inline auto ranks_before(DraftCandidate a, DraftCandidate b) -> bool {
	return a.score > b.score || (a.score == b.score && a.token_id < b.token_id);
}

/** Publishes one CTA's completion to its single-writer L2-resident epoch flag (`st.release.gpu.global.u64`). */
__attribute__((device, always_inline)) inline void cluster_publish(unsigned long long* cta_epochs, unsigned cta,
                                                                   unsigned long long epoch) {
	prims::sync_block();
	if (prims::thread_in_block() == 0U) {
		prims::EpochWriter<prims::Scope::Gpu>{.flag = cta_epochs + cta}.publish(epoch);
	}
}

/** Waits for producers `[first_cta, first_cta + ProducerCount)` via per-CTA acquire loads (zero atomic barriers). */
template<unsigned ProducerCount>
__attribute__((device, always_inline)) inline void cluster_await(unsigned long long const* cta_epochs, unsigned first_cta,
                                                                 unsigned long long epoch) {
	static_assert(ProducerCount >= 1U && ProducerCount <= 80U, "producer span fits within 80 co-resident CTAs");
	if (prims::warp_in_block() == 0U) {
		unsigned const ln = prims::lane();
		if (ln < ProducerCount) {
			prims::EpochReader<prims::Scope::Gpu>{.flag = cta_epochs + first_cta + ln}.await(epoch, prims::remote_backoff);
		}
		if constexpr (ProducerCount > 32U) {
			if (ln + 32U < ProducerCount) {
				prims::EpochReader<prims::Scope::Gpu>{.flag = cta_epochs + first_cta + ln + 32U}.await(epoch, prims::remote_backoff);
			}
		}
		if constexpr (ProducerCount > 64U) {
			if (ln + 64U < ProducerCount) {
				prims::EpochReader<prims::Scope::Gpu>{.flag = cta_epochs + first_cta + ln + 64U}.await(epoch, prims::remote_backoff);
			}
		}
	}
	prims::sync_block();
}

/** Combined single-writer publish and cluster acquire across `ProducerCount` co-resident CTAs. */
template<unsigned ProducerCount>
__attribute__((device, always_inline)) inline void cluster_handoff(unsigned long long* cta_epochs, unsigned my_cta,
                                                                   unsigned long long& epoch) {
	++epoch;
	if (my_cta < ProducerCount) {
		cluster_publish(cta_epochs, my_cta, epoch);
	} else {
		prims::sync_block();
	}
	cluster_await<ProducerCount>(cta_epochs, 0U, epoch);
}

/** Deterministic `(1 + w)`-centered Qwen4 RMSNorm over `Dim` BF16 elements using 256 threads in one CTA. */
template<unsigned Dim>
__attribute__((device, always_inline)) inline void rmsnorm_one_plus_w_256(prims::Bf16 const* input, prims::Bf16 const* weight,
                                                                          prims::Bf16* output, float* smem_warp_sums) {
	static_assert(Dim % 256U == 0U, "RMSNorm dimension divides 256 threads evenly");
	unsigned const tid = prims::thread_in_block();
	unsigned const warp = prims::warp_in_block();
	unsigned const ln = prims::lane();
	float sum_sq = 0.0F;
	for (unsigned idx = tid; idx < Dim; idx += 256U) {
		float const v = prims::widen(input[idx]);
		sum_sq += v * v;
	}
	float const w_sum = prims::warp_sum(sum_sq);
	if (ln == 0U) {
		smem_warp_sums[warp] = w_sum;
	}
	prims::sync_block();
	// Fixed ascending order across warps 0..7 guarantees identical bits across runs.
	float total_sq = 0.0F;
#pragma unroll
	for (unsigned w = 0U; w < 8U; ++w) {
		total_sq += smem_warp_sums[w];
	}
	float const inv_rms = prims::sfu::rsqrt_approx(total_sq * (1.0F / static_cast<float>(Dim)) + model::rms_eps);
	for (unsigned idx = tid; idx < Dim; idx += 256U) {
		float const v = prims::widen(input[idx]);
		float const w = 1.0F + prims::widen(weight[idx]);
		output[idx] = prims::round_to_bf16(v * inv_rms * w);
	}
	prims::sync_block();
}

/** Inserts `cand` into sorted descending `top[0..K-1]` in shared memory (single thread, zero `.local` spills). */
template<unsigned K>
__attribute__((device, always_inline)) inline void insert_topk_sorted(DraftCandidate* top, DraftCandidate cand) {
	if (!ranks_before(cand, top[K - 1U])) {
		return;
	}
	unsigned pos = K - 1U;
	while (pos > 0U && ranks_before(cand, top[pos - 1U])) {
		top[pos] = top[pos - 1U];
		--pos;
	}
	top[pos] = cand;
}

/** Merges two descending sorted arrays `a[0..K-1]` and `b[0..K-1]` into `dst[0..K-1]` deterministically. */
template<unsigned K>
__attribute__((device, always_inline)) inline void merge_sorted_topk(DraftCandidate* dst, DraftCandidate const* a,
                                                                     DraftCandidate const* b) {
	unsigned ia = 0U;
	unsigned ib = 0U;
	for (unsigned out = 0U; out < K; ++out) {
		if (ranks_before(a[ia], b[ib])) {
			dst[out] = a[ia++];
		} else {
			dst[out] = b[ib++];
		}
	}
}

/**
 * Checks whether `local_row` is legal to propose: masks padding rows `>= sampled_vocab`, takes a 0-cost fast path when
 * `grammar_mask == nullptr`, and otherwise performs one scalar 32-bit word load per 32 tokens broadcast across the warp.
 */
[[nodiscard]] __attribute__((device, always_inline)) inline auto warp_token_allowed(unsigned const* grammar_mask, unsigned local_row,
                                                                                    unsigned global_row, unsigned ln) -> bool {
	if (global_row >= static_cast<unsigned>(sampled_vocab)) {
		return false;
	}
	// Essential branch: unconstrained requests pay zero grammar-mask bandwidth.
	if (grammar_mask == nullptr) {
		return true;
	}
	auto const reused = prims::policy<prims::Eviction::Last>();
	unsigned const word_idx = local_row >> 5U;
	unsigned const raw = ln == 0U ? prims::load_word(grammar_mask + word_idx, reused) : 0U;
	unsigned const mask_word = prims::broadcast(raw, 0U);
	return ((mask_word >> (local_row & 31U)) & 1U) != 0U;
}

/** Reads one 4-bit nibble from a byte-packed plane (even index in low nibble, odd index in high nibble). */
[[nodiscard]] __attribute__((device, always_inline)) inline auto read_nibble_byte(unsigned char byte, unsigned flat_idx) -> unsigned {
	return (flat_idx & 1U) == 0U ? (static_cast<unsigned>(byte) & 0xfU) : (static_cast<unsigned>(byte) >> 4U);
}

/**
 * Reconstructs one exact 0-ULP BF16 row of the 3-plane bit-split `lm_head` and computes its exact FP32 dot product
 * with `x_smem[0..2047]` across one warp (`32` lanes × `64` cols/lane, deterministic butterfly reduction).
 */
[[nodiscard]] __attribute__((device, always_inline)) inline auto decode_exact_lm_head_dot(ScreenedLmHeadShard const& shard,
                                                                                          unsigned local_row, prims::Bf16 const* x_smem,
                                                                                          unsigned ln) -> float {
	LmHeadRowMetaDevice const meta = shard.row_meta[local_row];
	Count const row_chunks_nibble = static_cast<Count>(local_row) * 64U;
	Count const row_chunks_lo8 = static_cast<Count>(local_row) * 128U;
	unsigned const col_start = ln * 64U;
	unsigned const base_zero_exp = meta.max_exp >= 3U ? static_cast<unsigned>(meta.max_exp) - 3U : static_cast<unsigned>(meta.max_exp);
	auto const once = prims::policy<prims::Eviction::First>();

	// Each row holds 64 nibble chunks (hi4, mid4) and 128 byte chunks (lo8): 2 nibble + 4 lo8 chunks per lane.
	prims::Chunk const* const hi4_chunks = shard.hi4 + row_chunks_nibble + static_cast<Count>(ln) * 2U;
	prims::Chunk const* const mid4_chunks = shard.mid4 + row_chunks_nibble + static_cast<Count>(ln) * 2U;
	prims::Chunk const* const lo8_chunks = shard.lo8 + row_chunks_lo8 + static_cast<Count>(ln) * 4U;

	float acc = 0.0F;
	for (Count half_idx = 0U; half_idx < 2U; ++half_idx) {
		prims::Chunk const hi_c = prims::load_constant(hi4_chunks + half_idx, once);
		prims::Chunk const mid_c = prims::load_constant(mid4_chunks + half_idx, once);
		prims::Chunk const lo_c0 = prims::load_constant(lo8_chunks + 2U * half_idx, once);
		prims::Chunk const lo_c1 = prims::load_constant(lo8_chunks + 2U * half_idx + 1U, once);

#pragma unroll
		for (Count word_i = 0U; word_i < 4U; ++word_i) {
			unsigned const hi_w = hi_c.word[word_i];
			unsigned const mid_w = mid_c.word[word_i];
			unsigned const lo_w0 = word_i < 2U ? lo_c0.word[2U * word_i] : lo_c1.word[2U * (word_i - 2U)];
			unsigned const lo_w1 = word_i < 2U ? lo_c0.word[2U * word_i + 1U] : lo_c1.word[2U * (word_i - 2U) + 1U];

#pragma unroll
			for (unsigned elem = 0U; elem < 8U; ++elem) {
				unsigned const col = col_start + static_cast<unsigned>(half_idx) * 32U + static_cast<unsigned>(word_i) * 8U + elem;
				unsigned const hi_nib = (hi_w >> (4U * elem)) & 0xfU;
				unsigned const mid_nib = (mid_w >> (4U * elem)) & 0xfU;
				unsigned const lo_word = elem < 4U ? lo_w0 : lo_w1;
				unsigned const lo_byte = (lo_word >> (8U * (elem & 3U))) & 0xffU;
				unsigned const lo12 = (mid_nib << 8U) | lo_byte;
				int const q4 = static_cast<int>(hi_nib) - 7;

				unsigned short bf16_bits = 0U;
				if (q4 != 0) {
					if (lo12 == lo12_escape_nonzero) {
						for (unsigned e = 0U; e < meta.exception_count; ++e) {
							LmHeadExceptionDevice const exc = shard.exceptions[meta.exception_begin + e];
							if (exc.col == static_cast<unsigned short>(col)) {
								bf16_bits = exc.bf16_bits;
								break;
							}
						}
					} else {
						unsigned const sign = q4 < 0 ? 1U : 0U;
						unsigned const delta_exp = lo12 >> 7U;
						unsigned const mant = lo12 & 0x7fU;
						unsigned const exp = static_cast<unsigned>(meta.max_exp) - delta_exp;
						bf16_bits = static_cast<unsigned short>((sign << 15U) | (exp << 7U) | mant);
					}
				} else {
					unsigned const sign = (lo12 >> 11U) & 1U;
					unsigned const mag11 = lo12 & 0x7ffU;
					if (mag11 == 0U) {
						bf16_bits = static_cast<unsigned short>(sign << 15U);
					} else if (mag11 == lo12_escape_zero_mag) {
						for (unsigned e = 0U; e < meta.exception_count; ++e) {
							LmHeadExceptionDevice const exc = shard.exceptions[meta.exception_begin + e];
							if (exc.col == static_cast<unsigned short>(col)) {
								bf16_bits = exc.bf16_bits;
								break;
							}
						}
					} else {
						unsigned const code = mag11 - 1U;
						unsigned const rel_exp = code >> 7U;
						unsigned const mant = code & 0x7fU;
						unsigned const exp = base_zero_exp - rel_exp;
						bf16_bits = static_cast<unsigned short>((sign << 15U) | (exp << 7U) | mant);
					}
				}
				acc += prims::widen(x_smem[col]) * prims::widen(prims::Bf16{.bits = bf16_bits});
			}
		}
	}
	return prims::warp_sum(acc);
}

/**
 * Full 124,160-row 3-plane bit-split screened exact `lm_head` pass executed across 64 CTAs (`1,940` rows/CTA):
 * 1) Screens every legal row using Plane 0 (`hi4`) alone with sound Cauchy-Schwarz/Holder + Higham bounds;
 * 2) Exact-rescores the top-`K` seed rows by `approx` to establish exact threshold `tau`;
 * 3) Exact-rescores every survivor with `upper >= tau` and emits the CTA's exact deterministic top-`K`.
 */
template<unsigned TopK>
__attribute__((device, always_inline)) inline void screened_lm_head_cta(ScreenedLmHeadShard const& shard, prims::Bf16 const* x_smem,
                                                                        unsigned const* grammar_mask, float* approx_buf, float* upper_buf,
                                                                        DraftCandidate* cta_topk_out, DraftCandidate* smem_topk,
                                                                        float* smem_warp_sums, unsigned cta) {
	static_assert(vocab_per_card % 64U == 0U, "124,160 shard rows divide 64 CTAs evenly");
	constexpr unsigned rows_per_cta = static_cast<unsigned>(vocab_per_card / 64U);
	unsigned const tid = prims::thread_in_block();
	unsigned const warp = prims::warp_in_block();
	unsigned const ln = prims::lane();
	unsigned const row_begin = cta * rows_per_cta;
	unsigned const row_end = row_begin + rows_per_cta;

	// Compute activation L1 and L2 norms once per CTA for sound screening intervals.
	float local_l1 = 0.0F;
	float local_l2_sq = 0.0F;
	for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
		float const v = prims::widen(x_smem[idx]);
		float const av = v < 0.0F ? -v : v;
		local_l1 += av;
		local_l2_sq += v * v;
	}
	float const w_l1 = prims::warp_sum(local_l1);
	float const w_l2_sq = prims::warp_sum(local_l2_sq);
	if (ln == 0U) {
		smem_warp_sums[warp] = w_l1;
		smem_warp_sums[8U + warp] = w_l2_sq;
	}
	prims::sync_block();

	float norm_l1 = 0.0F;
	float norm_l2_sq = 0.0F;
#pragma unroll
	for (unsigned w = 0U; w < 8U; ++w) {
		norm_l1 += smem_warp_sums[w];
		norm_l2_sq += smem_warp_sums[8U + w];
	}
	float const norm_l2 = norm_l2_sq > 0.0F ? (norm_l2_sq * prims::sfu::rsqrt_approx(norm_l2_sq)) : 0.0F;

	auto const once = prims::policy<prims::Eviction::First>();
	constexpr float f32_u = 0x1p-24F;
	constexpr float n_u = static_cast<float>(df2_hidden + 4U) * f32_u;
	constexpr float gamma_n = n_u / (1.0F - n_u);

	// Stage 1: Plane-0 (hi4) screening across all 1,940 rows owned by this CTA.
	for (unsigned local_row = row_begin + warp; local_row < row_end; local_row += 8U) {
		unsigned const global_row = shard.row_offset + local_row;
		if (!warp_token_allowed(grammar_mask, local_row, global_row, ln)) {
			if (ln == 0U) {
				approx_buf[local_row] = neg_inf_score;
				upper_buf[local_row] = neg_inf_score;
			}
			continue;
		}
		unsigned const col_start = ln * 64U;
		prims::Chunk const* const hi4_chunks = shard.hi4 + static_cast<Count>(local_row) * 64U + static_cast<Count>(ln) * 2U;
		float qsum = 0.0F;
#pragma unroll
		for (unsigned half_idx = 0U; half_idx < 2U; ++half_idx) {
			prims::Chunk const c = prims::load_constant(hi4_chunks + half_idx, once);
#pragma unroll
			for (unsigned word_i = 0U; word_i < 4U; ++word_i) {
				unsigned const w = c.word[word_i];
#pragma unroll
				for (unsigned elem = 0U; elem < 8U; ++elem) {
					int const q4 = static_cast<int>((w >> (4U * elem)) & 0xfU) - 7;
					unsigned const col = col_start + half_idx * 32U + word_i * 8U + elem;
					qsum += prims::widen(x_smem[col]) * static_cast<float>(q4);
				}
			}
		}
		float const total_qsum = prims::warp_sum(qsum);
		if (ln == 0U) {
			LmHeadRowMetaDevice const meta = shard.row_meta[local_row];
			float const approx = total_qsum * meta.scale;
			float const l2_b = norm_l2 * meta.l2_err;
			float const l1_b = norm_l1 * meta.max_err;
			float const q_rad = l2_b < l1_b ? l2_b : l1_b;
			float const abs_approx = approx < 0.0F ? -approx : approx;
			float const fp_slack = (2.0F * gamma_n * norm_l2 * (meta.row_l2 + meta.l2_err)) + (4.0F * f32_u * abs_approx);
			approx_buf[local_row] = approx;
			upper_buf[local_row] = approx + q_rad + fp_slack;
		}
	}
	prims::sync_block();

	// Stage 2: Pick the TopK seed rows by `approx` on thread 0 (kept in SMEM, zero `.local` spills).
	if (tid == 0U) {
		for (unsigned i = 0U; i < TopK; ++i) {
			smem_topk[i] = {.score = neg_inf_score, .token_id = 0xffffffffU};
		}
		for (unsigned local_row = row_begin; local_row < row_end; ++local_row) {
			float const ap = approx_buf[local_row];
			if (ap > neg_inf_score * 0.5F) {
				insert_topk_sorted<TopK>(smem_topk, {.score = ap, .token_id = local_row});
			}
		}
	}
	prims::sync_block();

	// Exact-rescore the TopK seed rows across the 8 warps to establish a tight exact lower bound `tau`.
	for (unsigned idx = warp; idx < TopK; idx += 8U) {
		unsigned const local_row = smem_topk[idx].token_id;
		if (local_row < static_cast<unsigned>(vocab_per_card)) {
			float const exact = decode_exact_lm_head_dot(shard, local_row, x_smem, ln);
			if (ln == 0U) {
				smem_topk[idx] = {.score = exact, .token_id = shard.row_offset + local_row};
				upper_buf[local_row] = neg_inf_score;
			}
		}
	}
	prims::sync_block();

	// Sort the rescored seed rows deterministically and establish `tau = smem_topk[TopK - 1].score`.
	if (tid == 0U) {
		for (unsigned i = 1U; i < TopK; ++i) {
			DraftCandidate const key = smem_topk[i];
			unsigned j = i;
			while (j > 0U && ranks_before(key, smem_topk[j - 1U])) {
				smem_topk[j] = smem_topk[j - 1U];
				--j;
			}
			smem_topk[j] = key;
		}
		smem_warp_sums[0] = smem_topk[TopK - 1U].score;
	}
	prims::sync_block();

	float const tau = smem_warp_sums[0];

	// Stage 3: Exact-rescore only surviving rows whose upper bound >= tau (typically < 1% of rows).
	for (unsigned local_row = row_begin + warp; local_row < row_end; local_row += 8U) {
		if (upper_buf[local_row] >= tau) {
			float const exact = decode_exact_lm_head_dot(shard, local_row, x_smem, ln);
			if (ln == 0U) {
				approx_buf[local_row] = exact;
			}
		} else if (ln == 0U) {
			approx_buf[local_row] = neg_inf_score;
		}
	}
	prims::sync_block();

	// Merge rescored survivors into `smem_topk[0..TopK-1]` and publish this CTA's exact top-K.
	if (tid == 0U) {
		for (unsigned local_row = row_begin; local_row < row_end; ++local_row) {
			if (upper_buf[local_row] >= tau) {
				float const exact = approx_buf[local_row];
				insert_topk_sorted<TopK>(smem_topk, {.score = exact, .token_id = shard.row_offset + local_row});
			}
		}
		for (unsigned i = 0U; i < TopK; ++i) {
			cta_topk_out[cta * TopK + i] = smem_topk[i];
		}
	}
	prims::sync_block();
}

/**
 * Full 124,160-row FP8 E4M3 draft `lm_head` pass across 64 CTAs (`1,940` rows/CTA) using 5-op bit-exact
 * `decode_e4m3_x4`, 128x128 FP32 block scales, and optional warp-broadcast 32-bit grammar draft-masking.
 */
template<unsigned TopK>
__attribute__((device, always_inline)) inline void fp8_lm_head_cta(Fp8DraftHeadShard const& shard, prims::Bf16 const* x_smem,
                                                                   unsigned const* grammar_mask, DraftCandidate* cta_topk_out,
                                                                   DraftCandidate* smem_topk, float* smem_warp_scores, unsigned cta) {
	constexpr unsigned rows_per_cta = static_cast<unsigned>(vocab_per_card / 64U);
	constexpr unsigned k_blocks_128 = static_cast<unsigned>(df2_hidden / 128U);
	unsigned const tid = prims::thread_in_block();
	unsigned const warp = prims::warp_in_block();
	unsigned const ln = prims::lane();
	unsigned const row_begin = cta * rows_per_cta;
	unsigned const row_end = row_begin + rows_per_cta;
	auto const once = prims::policy<prims::Eviction::First>();

	if (tid == 0U) {
		for (unsigned i = 0U; i < TopK; ++i) {
			smem_topk[i] = {.score = neg_inf_score, .token_id = 0xffffffffU};
		}
	}
	prims::sync_block();

	for (unsigned row_group = row_begin; row_group < row_end; row_group += 8U) {
		unsigned const local_row = row_group + warp;
		float score = neg_inf_score;
		if (local_row < row_end) {
			unsigned const global_row = shard.row_offset + local_row;
			if (warp_token_allowed(grammar_mask, local_row, global_row, ln)) {
				unsigned const scale_row = local_row / 128U;
				/* SAFETY: each row holds `2048` E4M3 bytes = `128` 16-byte chunks (`4` chunks per lane). */
				prims::Chunk const* const row_chunks = shard.packed_e4m3 + static_cast<Count>(local_row) * 128U;
				float total = 0.0F;
				for (unsigned kb = 0U; kb < k_blocks_128; ++kb) {
					float const bscale = shard.block_scales[scale_row * k_blocks_128 + kb];
					// 128 elements / 32 lanes = 4 E4M3 bytes per lane (one 32-bit word).
					unsigned const chunk_idx = kb * 8U + (ln >> 2U);
					prims::Chunk const c = prims::load_constant(row_chunks + chunk_idx, once);
					unsigned const lane_mod = ln & 3U;
					unsigned const word =
					    lane_mod == 0U ? c.word[0] : (lane_mod == 1U ? c.word[1] : (lane_mod == 2U ? c.word[2] : c.word[3]));
					prims::E4m3DecodedPairs const p = prims::decode_e4m3_x4(word);
					unsigned const col = kb * 128U + ln * 4U;
					float block_sum = prims::widen_first(p.lo) * prims::widen(x_smem[col + 0U]);
					block_sum += prims::widen_second(p.lo) * prims::widen(x_smem[col + 1U]);
					block_sum += prims::widen_first(p.hi) * prims::widen(x_smem[col + 2U]);
					block_sum += prims::widen_second(p.hi) * prims::widen(x_smem[col + 3U]);
					total += prims::warp_sum(block_sum) * bscale;
				}
				score = total;
			}
		}
		if (ln == 0U) {
			smem_warp_scores[warp] = score;
		}
		prims::sync_block();
		if (tid == 0U) {
#pragma unroll
			for (unsigned w = 0U; w < 8U; ++w) {
				unsigned const lr = row_group + w;
				if (lr < row_end && smem_warp_scores[w] > neg_inf_score * 0.5F) {
					insert_topk_sorted<TopK>(smem_topk, {.score = smem_warp_scores[w], .token_id = shard.row_offset + lr});
				}
			}
		}
		prims::sync_block();
	}

	if (tid == 0U) {
		for (unsigned i = 0U; i < TopK; ++i) {
			cta_topk_out[cta * TopK + i] = smem_topk[i];
		}
	}
	prims::sync_block();
}

}
