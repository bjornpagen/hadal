// SPDX-License-Identifier: AGPL-3.0-only
//
// Vocab-parallel TP2 `lm_head` (`124,160` rows/card) and exact device-side verification & sampling:
// - Fast Path (`LmHeadMode::ScreenedFast`): 3-plane bit-split exact BF16 (`hi4` + `mid4` + `lo8` + `LmHeadRowMeta`,
//   binary-compatible with `src/bake/lm_head_split.cc`). Pass 1 streams ONLY `hi4` (`Eviction::First`) computing exact
//   Higham/Cauchy-Schwarz/Holder sound upper bounds and finding the local 64th lower bound; Pass 2 exact-rescores ONLY
//   surviving rows; exchanges 64 `(float logit, int token_id)` pairs (512 B) over NVLink4 via `PeerTilePush<512U>`.
// - Constrained / Logprobs Path (`LmHeadMode::ConstrainedOrLogprobs`): full exact BF16 reconstruction with warp-broadcast
//   32-bit grammar bitmask (1 scalar load per 32 tokens broadcast via `prims::broadcast`).
// - Exact Verification & Sampling (`device/sampling/draw.h`) executed with all `Survivors` structs in SMEM (zero `.local`
//   stack spills, zero distribution shift at both T = 0 and T > 0).
#pragma once

#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/memory.h"
#include "prims/nvlink.h"
#include "prims/reduce.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "sampling/draw.h"
#endif

namespace engine::device::qwen4_mega::lm_head {

inline constexpr unsigned lo12_escape_nonzero = 0xfffU;
inline constexpr unsigned lo12_escape_zero_mag = 0x7ffU;
inline constexpr unsigned nvlink_top64_bytes = static_cast<unsigned>(lm_head_top_k * sizeof(sampling::Candidate));

static_assert(nvlink_top64_bytes == 512U, "64 (float logit, int id) candidates equal exactly 512 bytes over NVLink4");
static_assert(model::vocab_per_card == 124'160 && model::vocab_per_card % 32 == 0);

#if defined(__CUDA_ARCH__)

/** Binary search inside a row's tiny sorted exception slice `[begin, begin + count)` for column `col`. */
[[nodiscard]] __attribute__((device)) inline auto lookup_exception(LmHeadException const* exceptions, unsigned begin, unsigned count,
                                                                   unsigned col) -> unsigned short {
	unsigned lo = 0U;
	unsigned hi = count;
	while (lo < hi) {
		unsigned const mid = lo + (hi - lo) / 2U;
		unsigned const c = static_cast<unsigned>(exceptions[begin + mid].col);
		if (c == col) {
			return exceptions[begin + mid].bf16_bits;
		}
		if (c < col) {
			lo = mid + 1U;
		} else {
			hi = mid;
		}
	}
	return 0U;
}

/** Exact 0-ULP BF16 reconstruction matching `engine::bake::decode_lm_head_row` bit-for-bit. */
[[nodiscard]] __attribute__((device)) inline auto reconstruct_bf16(unsigned hi4_nibble, unsigned mid4_nibble, unsigned lo8_byte,
                                                                   LmHeadRowMeta const& meta, LmHeadException const* exceptions,
                                                                   unsigned col) -> float {
	int const q4 = static_cast<int>(hi4_nibble) - 7;
	unsigned const lo12 = (mid4_nibble << 8U) | lo8_byte;
	unsigned short bits = 0U;
	if (q4 != 0) {
		if (lo12 == lo12_escape_nonzero) {
			bits = lookup_exception(exceptions, meta.exception_begin, meta.exception_count, col);
		} else {
			unsigned const sign = q4 < 0 ? 1U : 0U;
			unsigned const delta_exp = lo12 >> 7U;
			unsigned const mant = lo12 & 0x7fU;
			unsigned const exp = static_cast<unsigned>(meta.max_exp) - delta_exp;
			bits = static_cast<unsigned short>((sign << 15U) | (exp << 7U) | mant);
		}
	} else {
		unsigned const sign = (lo12 >> 11U) & 1U;
		unsigned const mag11 = lo12 & 0x7ffU;
		if (mag11 == 0U) {
			bits = static_cast<unsigned short>(sign << 15U);
		} else if (mag11 == lo12_escape_zero_mag) {
			bits = lookup_exception(exceptions, meta.exception_begin, meta.exception_count, col);
		} else {
			unsigned const base_zero_exp = meta.max_exp >= 3U ? static_cast<unsigned>(meta.max_exp - 3U) : static_cast<unsigned>(meta.max_exp);
			unsigned const code = mag11 - 1U;
			unsigned const rel_exp = code >> 7U;
			unsigned const mant = code & 0x7fU;
			unsigned const exp = base_zero_exp - rel_exp;
			bits = static_cast<unsigned short>((sign << 15U) | (exp << 7U) | mant);
		}
	}
	return prims::widen(prims::Bf16{.bits = bits});
}

/** Warp-cooperative exact BF16 dot product for one `lm_head` row (`2048` cols = 64 cols/lane) with `Eviction::First`. */
[[nodiscard]] __attribute__((device, always_inline)) inline auto exact_row_dot_warp(LmHeadWeights const& w, float const* h_smem, unsigned local_row,
                                                                     unsigned lane) -> float {
	auto const once = prims::policy<prims::Eviction::First>();
	LmHeadRowMeta const meta = w.row_meta[local_row];
	model::Count const row_base = static_cast<model::Count>(local_row) * model::hidden;
	auto const* const hi4_chunks = aligned_ptr<prims::Chunk>(w.hi4 + row_base / 2);
	auto const* const mid4_chunks = aligned_ptr<prims::Chunk>(w.mid4 + row_base / 2);
	auto const* const lo8_chunks = aligned_ptr<prims::Chunk>(w.lo8 + row_base);

	// Each lane processes 2 x 16-byte hi4/mid4 chunks (64 columns) and 4 x 16-byte lo8 chunks.
	float dot = 0.0F;
#pragma unroll
	for (model::Count c = 0; c < 2; ++c) {
		model::Count const chunk_idx = c * 32 + lane;
		prims::Chunk const h4c = prims::load_constant(hi4_chunks + chunk_idx, once);
		prims::Chunk const m4c = prims::load_constant(mid4_chunks + chunk_idx, once);
		prims::Chunk const l8_lo = prims::load_constant(lo8_chunks + 2 * chunk_idx, once);
		prims::Chunk const l8_hi = prims::load_constant(lo8_chunks + 2 * chunk_idx + 1, once);

#pragma unroll
		for (model::Count word_i = 0; word_i < 4; ++word_i) {
			unsigned const hw = h4c.word[word_i];
			unsigned const mw = m4c.word[word_i];
			unsigned const lw0 = word_i < 2 ? l8_lo.word[2 * word_i] : l8_hi.word[2 * (word_i - 2)];
			unsigned const lw1 = word_i < 2 ? l8_lo.word[2 * word_i + 1] : l8_hi.word[2 * (word_i - 2) + 1];
			unsigned const col_base = static_cast<unsigned>(chunk_idx * 32 + word_i * 8);
#pragma unroll
			for (unsigned n = 0U; n < 8U; ++n) {
				unsigned const hi_nib = (hw >> (4U * n)) & 0xfU;
				unsigned const mid_nib = (mw >> (4U * n)) & 0xfU;
				unsigned const lo_b = ((n < 4U ? lw0 : lw1) >> (8U * (n & 3U))) & 0xffU;
				float const wf = reconstruct_bf16(hi_nib, mid_nib, lo_b, meta, w.exceptions, col_base + n);
				dot = __builtin_fmaf(h_smem[col_base + n], wf, dot);
			}
		}
	}
	return prims::warp_sum(dot);
}

/** Inserts one candidate into a sorted `top_k_bound` (64) SMEM array in descending `ranks_before` order. */
__attribute__((device)) inline void insert_top64(sampling::Candidate* top64, sampling::Candidate cand) {
	if (!sampling::ranks_before(cand, top64[lm_head_top_k - 1])) {
		return;
	}
	unsigned pos = static_cast<unsigned>(lm_head_top_k - 1);
	while (pos > 0U && sampling::ranks_before(cand, top64[pos - 1U])) {
		top64[pos] = top64[pos - 1U];
		--pos;
	}
	top64[pos] = cand;
}

/** Merges two sorted 64-entry candidate arrays `lhs` and `rhs` deterministically into `out[0..63]`. */
__attribute__((device)) inline void merge_top64_sorted(sampling::Candidate const* lhs, sampling::Candidate const* rhs,
                                                       sampling::Candidate* out) {
	unsigned i = 0U;
	unsigned j = 0U;
	for (unsigned k = 0U; k < static_cast<unsigned>(lm_head_top_k); ++k) {
		if (sampling::ranks_before(lhs[i], rhs[j])) {
			out[k] = lhs[i++];
		} else {
			out[k] = rhs[j++];
		}
	}
}

/**
 * In-place SMEM population of `sampling::Survivors` matching `device/sampling/draw.h::survivors` bit-for-bit without
 * placing a 784-byte struct on the thread stack (eliminating `.local` spills completely!).
 */
__attribute__((device, always_inline)) inline void build_survivors_in_smem(sampling::Candidate const* sorted, int available,
                                                            sampling::Filter const& filter, sampling::Survivors& kept) {
	int count = filter.top_k < available ? filter.top_k : available;
	if (filter.nucleus == sampling::Nucleus::On) {
		double mass = 0.0;
		for (int index = 0; index < count; ++index) {
			mass += sampling::exp_nonpositive(sampling::logit_gap(sorted, index));
		}
		double const reach = filter.top_p * mass;
		double cumulative = 0.0;
		for (int index = 0; index < count; ++index) {
			cumulative += sampling::exp_nonpositive(sampling::logit_gap(sorted, index));
			if (cumulative >= reach) {
				count = index + 1;
				break;
			}
		}
	}
	for (int index = 1; index < count; ++index) {
		if (sampling::exp_nonpositive(sampling::logit_gap(sorted, index)) < filter.min_p) {
			count = index;
			break;
		}
	}
	kept.count = count;
	kept.total = 0.0;
	for (int index = 0; index < count; ++index) {
		kept.id[index] = sorted[index].id;
		kept.weight[index] = sampling::exp_nonpositive(sampling::logit_gap(sorted, index) / filter.temperature);
		kept.total += kept.weight[index];
	}
}

/** In-place SMEM point-mass distribution matching `sampling::point_mass` bit-for-bit (zero `.local` stack). */
__attribute__((device, always_inline)) inline void build_point_mass_in_smem(int token_id, sampling::Survivors& out) {
	out.count = 1;
	out.id[0] = token_id;
	out.weight[0] = 1.0;
	out.total = 1.0;
}

/** In-place SMEM residual distribution `norm(max(0, p - q))` matching `sampling::residual` bit-for-bit (zero `.local`). */
__attribute__((device, always_inline)) inline void build_residual_in_smem(sampling::Survivors const& target, sampling::Survivors const& draft,
                                                           sampling::Survivors& rest) {
	rest.count = target.count;
	rest.total = 0.0;
	for (int index = 0; index < target.count; ++index) {
		double const excess = target.weight[index] / target.total - sampling::probability_of(draft, target.id[index]);
		rest.id[index] = target.id[index];
		rest.weight[index] = excess > 0.0 ? excess : 0.0;
		rest.total += rest.weight[index];
	}
}

/**
 * Bit-identical always-inlined Philox4x32-10 uniform using `sampling::philox_round`, preventing LLVM from emitting
 * a non-inlined `call.uni` ABI frame around `sampling::philox` inside the persistent megakernel.
 */
[[nodiscard]] constexpr auto uniform_exact(sampling::Key const& k) -> double {
	constexpr unsigned int weyl0 = 0x9E3779B9U;
	constexpr unsigned int weyl1 = 0xBB67AE85U;
	sampling::Philox_key pk = {.k0 = static_cast<unsigned int>(k.seed), .k1 = static_cast<unsigned int>(k.seed >> 32U)};
	sampling::Block blk = {
	    .w0 = k.position,
	    .w1 = k.request,
	    .w2 = k.step,
	    .w3 = static_cast<unsigned int>(k.purpose),
	};
	[[clang::always_inline]] blk = sampling::philox_round(blk, pk);
#pragma unroll
	for (int round = 1; round < 10; ++round) {
		pk.k0 += weyl0;
		pk.k1 += weyl1;
		[[clang::always_inline]] blk = sampling::philox_round(blk, pk);
	}
	unsigned long long const fraction = (static_cast<unsigned long long>(blk.w0) << 21U) | (blk.w1 >> 11U);
	return static_cast<double>(fraction) * 0x1p-53;
}

static_assert(uniform_exact(sampling::Key{.seed = 0x299f31d0a4093822ULL,
                                          .request = 0x85a308d3U,
                                          .position = 0x243f6a88U,
                                          .step = 0x13198a2eU,
                                          .purpose = sampling::Purpose::Sample}) ==
                  sampling::uniform(sampling::Key{.seed = 0x299f31d0a4093822ULL,
                                                  .request = 0x85a308d3U,
                                                  .position = 0x243f6a88U,
                                                  .step = 0x13198a2eU,
                                                  .purpose = sampling::Purpose::Sample}),
              "inlined Philox uniform must match device/sampling/philox.h bit for bit");

/** Evaluates `uniform_exact` using SMEM-backed `Key` storage (`always_inline` -> zero `.local` frame, zero calls). */
[[nodiscard]] __attribute__((device, always_inline)) inline auto draw_uniform_smem(sampling::Rule const& rule, sampling::Key& key_smem,
                                                                                   unsigned pos, unsigned step, sampling::Purpose purpose)
    -> double {
	key_smem = sampling::key(rule, pos, step, purpose);
	[[clang::always_inline]] return uniform_exact(key_smem);
}

/**
 * Executes vocab-parallel TP2 `lm_head` (either 3-plane screened exact fast path OR constrained warp-broadcast grammar
 * bitmask path), exchanges 512 B top-64 candidates over NVLink4, and runs exact device verification & sampling.
 */
__attribute__((device, always_inline)) inline void run_lm_head_and_sample(MegaExec& exec, MegaParams const& params, unsigned nvlink_gen) {
	struct LmHeadShared {
		alignas(128) float h[model::hidden];
		double norm_l1_warp[8];
		double norm_l2_warp[8];
		sampling::Candidate warp_top64[8][lm_head_top_k];
		sampling::Candidate cta_top64[lm_head_top_k];
		sampling::Candidate tmp_top64[lm_head_top_k];
		sampling::Survivors target_surv;
		sampling::Survivors draft_surv;
		sampling::Survivors residual_surv;
		sampling::Rule rule_smem;
		sampling::Key key_smem;
		double norm_l1;
		double norm_l2;
	};
	static_assert(sizeof(LmHeadShared) <= sizeof(MegaShared::arena), "LmHeadShared fits comfortably inside 76 KiB arena");

	LmHeadShared& sh = arena_as<LmHeadShared>(*exec.smem);
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	LmHeadWeights const& w = params.weights->lm_head;
	auto const* const h_final = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_final);
	auto* const row_approx = ws_ptr<float>(params.workspace, mega_workspace.lm_head_row_approx);
	auto* const row_upper = ws_ptr<float>(params.workspace, mega_workspace.lm_head_row_upper);
	auto* const cta_top64_buf = ws_ptr<sampling::Candidate>(params.workspace, mega_workspace.lm_head_cta_top64);
	auto* const local_top64_buf = ws_ptr<sampling::Candidate>(params.workspace, mega_workspace.lm_head_local_top64);
	auto* const peer_top64_buf = ws_ptr<sampling::Candidate>(params.workspace, mega_workspace.lm_head_peer_top64);
	auto* const local_peer_flags = ws_ptr<unsigned>(params.workspace, mega_workspace.lm_head_peer_flag);
	auto* const merged_top64_buf = ws_ptr<sampling::Candidate>(params.workspace, mega_workspace.lm_head_merged_top64);
	auto* const threshold_buf = ws_ptr<float>(params.workspace, mega_workspace.lm_head_threshold);

	auto* const remote_peer_top64 = ws_ptr<sampling::Candidate>(params.peer_workspace, mega_workspace.lm_head_peer_top64);
	auto* const remote_peer_flags = ws_ptr<unsigned>(params.peer_workspace, mega_workspace.lm_head_peer_flag);

	unsigned const card_vocab_base = params.card == model::Card::One ? static_cast<unsigned>(model::vocab_per_card) : 0U;
	constexpr sampling::Candidate neg_inf_cand = {.logit = -__builtin_inff(), .id = static_cast<int>(model::vocab)};

	// Higham gamma_n constant for FP32 inner product of length H = 2048 (matches `src/bake/lm_head_split.cc`!).
	constexpr double f32_u = 0x1p-24;
	constexpr double n_u = static_cast<double>(model::hidden + 4) * f32_u;
	constexpr double gamma_n = n_u / (1.0 - n_u);

	for (unsigned row = 0U; row < params.active_rows; ++row) {
		if (!row_is_active(params.active_row_mask, row)) {
			continue;
		}
		// Load `h_final[row, 0..2047]` into SMEM once + compute exact FP64 activation L1 and L2 norms.
		auto const* const h_chunks = aligned_ptr<prims::Chunk>(h_final + static_cast<model::Count>(row) * model::hidden);
		prims::Chunk const hc = prims::load(h_chunks + exec.tid, reused);
		double l1_part = 0.0;
		double l2_part = 0.0;
#pragma unroll
		for (unsigned p = 0U; p < 4U; ++p) {
			prims::Bf16x2 const hp = {.bits = hc.word[p]};
			float const v0 = prims::widen_first(hp);
			float const v1 = prims::widen_second(hp);
			sh.h[exec.tid * 8U + 2U * p] = v0;
			sh.h[exec.tid * 8U + 2U * p + 1U] = v1;
			double const d0 = static_cast<double>(v0 < 0.0F ? -v0 : v0);
			double const d1 = static_cast<double>(v1 < 0.0F ? -v1 : v1);
			l1_part += d0 + d1;
			l2_part += d0 * d0 + d1 * d1;
		}
		// Deterministic warp FP64 reduction via split hi/lo 32-bit butterfly shuffles.
		auto warp_sum_f64 = [](double val) -> double {
			for (unsigned dist = 16U; dist != 0U; dist /= 2U) {
				unsigned long long const bits = __builtin_bit_cast(unsigned long long, val);
				unsigned const lo = prims::exchange(static_cast<unsigned>(bits & 0xffffffffULL), dist);
				unsigned const hi = prims::exchange(static_cast<unsigned>(bits >> 32U), dist);
				val += __builtin_bit_cast(double, (static_cast<unsigned long long>(hi) << 32ULL) | static_cast<unsigned long long>(lo));
			}
			return val;
		};
		double const wl1 = warp_sum_f64(l1_part);
		double const wl2 = warp_sum_f64(l2_part);
		if (exec.lane == 0U) {
			sh.norm_l1_warp[exec.warp] = wl1;
			sh.norm_l2_warp[exec.warp] = wl2;
		}
		// Reset per-warp top-64 buffers.
		for (unsigned i = exec.lane; i < static_cast<unsigned>(lm_head_top_k); i += 32U) {
			sh.warp_top64[exec.warp][i] = neg_inf_cand;
		}
		exec.sync_cta();

		if (exec.tid == 0U) {
			double tot_l1 = 0.0;
			double tot_l2_sq = 0.0;
#pragma unroll
			for (unsigned w_i = 0U; w_i < 8U; ++w_i) {
				tot_l1 += sh.norm_l1_warp[w_i];
				tot_l2_sq += sh.norm_l2_warp[w_i];
			}
			sh.norm_l1 = tot_l1;
			sh.norm_l2 = __builtin_sqrt(tot_l2_sq);
		}
		exec.sync_cta();

		double const act_l1 = sh.norm_l1;
		double const act_l2 = sh.norm_l2;
		unsigned const total_warps = static_cast<unsigned>(persistent_ctas) * 8U;
		unsigned const global_warp = exec.cta * 8U + exec.warp;

		if (params.lm_head_mode == LmHeadMode::ScreenedFast && params.grammar_mask == nullptr && params.logprobs_out == nullptr) {
			// --- FAST PATH: 3-Plane Bit-Split Screened Exact TP2 lm_head ---
			float* const approx_row = row_approx + static_cast<model::Count>(row) * model::vocab_per_card;
			float* const upper_row = row_upper + static_cast<model::Count>(row) * model::vocab_per_card;

			// Pass 1: Stream ONLY `hi4` (`1024 B/row`, `Eviction::First`) computing sound upper/lower bounds.
			for (unsigned local_r = global_warp; local_r < static_cast<unsigned>(model::vocab_per_card); local_r += total_warps) {
				unsigned const global_tok = card_vocab_base + local_r;
				if (global_tok >= static_cast<unsigned>(model::sampled_vocabulary)) {
					if (exec.lane == 0U) {
						approx_row[local_r] = -__builtin_inff();
						upper_row[local_r] = -__builtin_inff();
					}
					continue;
				}
				LmHeadRowMeta const meta = w.row_meta[local_r];
				auto const* const hi4_chunks =
				    aligned_ptr<prims::Chunk>(w.hi4 + (static_cast<model::Count>(local_r) * model::hidden) / 2);

				float qsum = 0.0F;
#pragma unroll
				for (unsigned c = 0U; c < 2U; ++c) {
					unsigned const chunk_idx = c * 32U + exec.lane;
					prims::Chunk const h4c = prims::load_constant(hi4_chunks + chunk_idx, once);
#pragma unroll
					for (unsigned word_i = 0U; word_i < 4U; ++word_i) {
						unsigned const hw = h4c.word[word_i];
						unsigned const col_base = chunk_idx * 32U + word_i * 8U;
#pragma unroll
						for (unsigned n = 0U; n < 8U; ++n) {
							int const q4 = static_cast<int>((hw >> (4U * n)) & 0xfU) - 7;
							qsum = __builtin_fmaf(sh.h[col_base + n], static_cast<float>(q4), qsum);
						}
					}
				}
				float const qtotal = prims::warp_sum(qsum);
				if (exec.lane == 0U) {
					float const approx = qtotal * meta.scale;
					double const approx_d = static_cast<double>(approx);
					double const l2_b = act_l2 * static_cast<double>(meta.l2_err);
					double const l1_b = act_l1 * static_cast<double>(meta.max_err);
					double const quant_rad = l2_b < l1_b ? l2_b : l1_b;
					double const abs_a = approx_d < 0.0 ? -approx_d : approx_d;
					double const fp_slack = (2.0 * gamma_n * act_l2 * (static_cast<double>(meta.row_l2) + static_cast<double>(meta.l2_err))) +
					                        (4.0 * f32_u * abs_a);
					double const total_rad = quant_rad + fp_slack;
					// Slightly conservative upward rounding (+1 ULP slack) guarantees `exact_dot <= upper` unconditionally.
					float const upper = static_cast<float>((approx_d + total_rad) * (1.0 + 2.0 * f32_u) + 1e-6);
					approx_row[local_r] = approx;
					upper_row[local_r] = upper;
					insert_top64(sh.warp_top64[exec.warp], {.logit = approx, .id = static_cast<int>(local_r)});
				}
			}
			exec.sync_cta();

			// Merge this CTA's 8 warp top-64 seed lists into `lm_head_cta_top64[cta, row]`.
			if (exec.tid == 0U) {
				for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
					sh.cta_top64[i] = sh.warp_top64[0][i];
				}
				for (unsigned w_i = 1U; w_i < 8U; ++w_i) {
					merge_top64_sorted(sh.cta_top64, sh.warp_top64[w_i], sh.tmp_top64);
					for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
						sh.cta_top64[i] = sh.tmp_top64[i];
					}
				}
				sampling::Candidate* const dst =
				    cta_top64_buf + (static_cast<model::Count>(exec.cta) * model::max_verify_rows + row) * lm_head_top_k;
				for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
					dst[i] = sh.cta_top64[i];
				}
			}
			exec.sync_grid(params.workspace);

			// CTA 0 merges all 82 CTA seed lists and exact-rescores the top-64 seeds to obtain exact sound threshold `tau`.
			if (exec.cta == 0U) {
				if (exec.tid == 0U) {
					for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
						sh.cta_top64[i] = neg_inf_cand;
					}
					for (unsigned c = 0U; c < static_cast<unsigned>(persistent_ctas); ++c) {
						sampling::Candidate const* const src =
						    cta_top64_buf + (static_cast<model::Count>(c) * model::max_verify_rows + row) * lm_head_top_k;
						merge_top64_sorted(sh.cta_top64, src, sh.tmp_top64);
						for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
							sh.cta_top64[i] = sh.tmp_top64[i];
						}
					}
				}
				exec.sync_cta();

				// 8 warps exact-rescore the 64 seed rows (8 seeds/warp) to get exact lower bound on the true 64th logit!
				float min_seed = __builtin_inff();
				for (unsigned s_idx = exec.warp; s_idx < static_cast<unsigned>(lm_head_top_k); s_idx += 8U) {
					int const seed_row = sh.cta_top64[s_idx].id;
					if (seed_row >= 0 && static_cast<unsigned>(seed_row) < static_cast<unsigned>(model::vocab_per_card)) {
						float const exact_l = exact_row_dot_warp(w, sh.h, static_cast<unsigned>(seed_row), exec.lane);
						if (exec.lane == 0U) {
							min_seed = exact_l < min_seed ? exact_l : min_seed;
						}
					}
				}
				if (exec.lane == 0U) {
					sh.norm_l1_warp[exec.warp] = static_cast<double>(min_seed);
				}
				exec.sync_cta();
				if (exec.tid == 0U) {
					float tau = __builtin_inff();
#pragma unroll
					for (unsigned w_i = 0U; w_i < 8U; ++w_i) {
						float const v = static_cast<float>(sh.norm_l1_warp[w_i]);
						tau = v < tau ? v : tau;
					}
					threshold_buf[static_cast<model::Count>(row) * (l2_line_bytes / sizeof(float))] = tau;
				}
			}
			exec.broadcast_from_cta0(params.workspace);

			// Pass 2: Exact BF16 rescore of ONLY surviving rows (`upper >= tau`, typically < 300 of 124,160!).
			float const tau = threshold_buf[static_cast<model::Count>(row) * (l2_line_bytes / sizeof(float))];
			for (unsigned i = exec.lane; i < static_cast<unsigned>(lm_head_top_k); i += 32U) {
				sh.warp_top64[exec.warp][i] = neg_inf_cand;
			}
			exec.sync_cta();

			for (unsigned local_r = global_warp; local_r < static_cast<unsigned>(model::vocab_per_card); local_r += total_warps) {
				if (upper_row[local_r] < tau) {
					continue;
				}
				unsigned const global_tok = card_vocab_base + local_r;
				if (global_tok >= static_cast<unsigned>(model::sampled_vocabulary)) {
					continue;
				}
				float const exact_logit = exact_row_dot_warp(w, sh.h, local_r, exec.lane);
				if (exec.lane == 0U) {
					insert_top64(sh.warp_top64[exec.warp], {.logit = exact_logit, .id = static_cast<int>(global_tok)});
				}
			}
			exec.sync_cta();
		} else {
			// --- CONSTRAINED / LOGPROBS PATH: Full Exact BF16 + Warp-Broadcast 32-Bit Grammar Bitmask ---
			unsigned const* const mask_row =
			    params.grammar_mask != nullptr ? params.grammar_mask + static_cast<model::Count>(row) * lm_head_mask_words_u32 : nullptr;
			float* const lp_row =
			    params.logprobs_out != nullptr ? params.logprobs_out + static_cast<model::Count>(row) * model::vocab_per_card : nullptr;

			for (unsigned g = global_warp; g < static_cast<unsigned>(lm_head_mask_words_u32); g += total_warps) {
				// 1 scalar load per 32 tokens broadcast across the entire warp via `prims::broadcast`!
				unsigned mask_word = 0xffffffffU;
				if (mask_row != nullptr) {
					unsigned const loaded = exec.lane == 0U ? prims::load_word(mask_row + g, once) : 0U;
					mask_word = prims::broadcast(loaded, 0U);
				}
				if (mask_word == 0U && lp_row == nullptr) {
					continue;
				}
				for (unsigned bit = 0U; bit < 32U; ++bit) {
					unsigned const local_r = g * 32U + bit;
					unsigned const global_tok = card_vocab_base + local_r;
					bool const allowed =
					    ((mask_word >> bit) & 1U) != 0U && global_tok < static_cast<unsigned>(model::sampled_vocabulary);
					if (!allowed) {
						if (lp_row != nullptr && exec.lane == 0U) {
							lp_row[local_r] = -__builtin_inff();
						}
						continue;
					}
					float const exact_logit = exact_row_dot_warp(w, sh.h, local_r, exec.lane);
					if (exec.lane == 0U) {
						if (lp_row != nullptr) {
							lp_row[local_r] = exact_logit;
						}
						insert_top64(sh.warp_top64[exec.warp], {.logit = exact_logit, .id = static_cast<int>(global_tok)});
					}
				}
			}
			exec.sync_cta();
		}

		// Merge exact local top-64 across 8 warps -> store to `lm_head_cta_top64[cta, row]`.
		if (exec.tid == 0U) {
			for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
				sh.cta_top64[i] = sh.warp_top64[0][i];
			}
			for (unsigned w_i = 1U; w_i < 8U; ++w_i) {
				merge_top64_sorted(sh.cta_top64, sh.warp_top64[w_i], sh.tmp_top64);
				for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
					sh.cta_top64[i] = sh.tmp_top64[i];
				}
			}
			sampling::Candidate* const dst =
			    cta_top64_buf + (static_cast<model::Count>(exec.cta) * model::max_verify_rows + row) * lm_head_top_k;
			for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
				dst[i] = sh.cta_top64[i];
			}
		}
		exec.sync_grid(params.workspace);

		// CTA 0 finalizes local top-64, pushes 512 B over NVLink4 (`PeerTilePush<512U>`), awaits peer, and merges!
		if (exec.cta == 0U) {
			if (exec.tid == 0U) {
				for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
					sh.cta_top64[i] = neg_inf_cand;
				}
				for (unsigned c = 0U; c < static_cast<unsigned>(persistent_ctas); ++c) {
					sampling::Candidate const* const src =
					    cta_top64_buf + (static_cast<model::Count>(c) * model::max_verify_rows + row) * lm_head_top_k;
					merge_top64_sorted(sh.cta_top64, src, sh.tmp_top64);
					for (unsigned i = 0U; i < static_cast<unsigned>(lm_head_top_k); ++i) {
						sh.cta_top64[i] = sh.tmp_top64[i];
					}
				}
				sampling::Candidate* const loc_dst = local_top64_buf + static_cast<model::Count>(row) * lm_head_top_k;
				sampling::Candidate* const peer_dst = remote_peer_top64 + static_cast<model::Count>(row) * lm_head_top_k;
				unsigned* const peer_flag = remote_peer_flags + static_cast<model::Count>(row) * (l2_line_bytes / sizeof(unsigned));
				prims::nvlink::PeerTilePush<nvlink_top64_bytes> const pusher = {
				    .local_tile = aligned_ptr<prims::Chunk>(loc_dst),
				    .peer_tile = aligned_ptr<prims::Chunk>(peer_dst),
				    .peer_flag = peer_flag,
				};
				pusher.push(aligned_ptr<prims::Chunk>(sh.cta_top64), nvlink_gen);

				unsigned const* const my_flag = local_peer_flags + static_cast<model::Count>(row) * (l2_line_bytes / sizeof(unsigned));
				prims::nvlink::poll_local_sentinel(my_flag, nvlink_gen);

				sampling::Candidate const* const peer_src = peer_top64_buf + static_cast<model::Count>(row) * lm_head_top_k;
				sampling::Candidate* const merged_dst = merged_top64_buf + static_cast<model::Count>(row) * lm_head_top_k;
				merge_top64_sorted(sh.cta_top64, peer_src, merged_dst);
			}
		}
		exec.sync_grid(params.workspace);
	}

	// Device-side exact speculative verification & sampling (all `Survivors`, `Rule`, and `Key` in SMEM -> zero `.local` spills!).
	if (exec.cta == 0U && exec.tid == 0U && params.sampling_rules != nullptr && params.settled_out != nullptr && params.active_rows > 0U) {
		unsigned const slot = params.row_slots[0];
		unsigned const base_pos = params.row_positions[0];
		sh.rule_smem = params.sampling_rules[slot];
		unsigned const depth = params.draft_tokens != nullptr ? params.draft_depth : 0U;

		// Exact Leviathan/Chen rejection sampling loop matching `sampling::settle` bit-for-bit (0% distribution shift!).
		// Plain decode (`depth == 0`) executes zero rejection iterations and falls straight into the exact sample draw.
		bool rejected = false;
		int settled_accepted = static_cast<int>(depth);
		int settled_token = 0;

		for (unsigned step = 0U; step < depth; ++step) {
			sampling::Candidate const* const top64 = merged_top64_buf + static_cast<model::Count>(step) * lm_head_top_k;
			int const drafted_tok = params.draft_tokens[step];
			if (sh.rule_smem.filter.top_k <= 1) {
				build_point_mass_in_smem(top64[0].id, sh.target_surv);
			} else {
				build_survivors_in_smem(top64, static_cast<int>(lm_head_top_k), sh.rule_smem.filter, sh.target_surv);
			}

			int draft_idx = 0;
			if (params.draft_candidates == nullptr || sh.rule_smem.filter.top_k <= 1) {
				build_point_mass_in_smem(drafted_tok, sh.draft_surv);
			} else {
				sampling::Candidate const* const d_cands =
				    params.draft_candidates + static_cast<model::Count>(step) * params.draft_candidate_stride;
				build_survivors_in_smem(d_cands, static_cast<int>(params.draft_candidate_stride), sh.rule_smem.filter, sh.draft_surv);
				for (int idx = 0; idx < sh.draft_surv.count; ++idx) {
					if (sh.draft_surv.id[idx] == drafted_tok) {
						draft_idx = idx;
						break;
					}
				}
			}

			double const u_accept = draw_uniform_smem(sh.rule_smem, sh.key_smem, base_pos + step, step, sampling::Purpose::Accept);
			double const u_residual = draw_uniform_smem(sh.rule_smem, sh.key_smem, base_pos + step, step, sampling::Purpose::Residual);
			double const proposed = sh.draft_surv.weight[draft_idx] / sh.draft_surv.total;
			double const wanted = sampling::probability_of(sh.target_surv, drafted_tok);

			if (!(u_accept * proposed < wanted)) {
				build_residual_in_smem(sh.target_surv, sh.draft_surv, sh.residual_surv);
				if (sh.residual_surv.total >= 0x1p-1022) {
					settled_accepted = static_cast<int>(step);
					settled_token = sh.residual_surv.id[sampling::pick(sh.residual_surv, u_residual)];
					rejected = true;
					break;
				}
			}
		}

		if (!rejected) {
			sampling::Candidate const* const bonus_top64 = merged_top64_buf + static_cast<model::Count>(depth) * lm_head_top_k;
			if (sh.rule_smem.filter.top_k <= 1) {
				settled_token = bonus_top64[0].id;
			} else {
				build_survivors_in_smem(bonus_top64, static_cast<int>(lm_head_top_k), sh.rule_smem.filter, sh.target_surv);
				double const u = draw_uniform_smem(sh.rule_smem, sh.key_smem, base_pos + depth, depth, sampling::Purpose::Sample);
				settled_token = sh.target_surv.id[sampling::pick(sh.target_surv, u)];
			}
		}
		params.settled_out[slot] = {.accepted = settled_accepted, .token = settled_token};
	}
	exec.sync_grid(params.workspace);
}

#endif

}
