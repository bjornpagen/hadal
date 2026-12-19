// SPDX-License-Identifier: AGPL-3.0-only
//
// Vocab-parallel TP2 `lm_head` (`124,160` rows/card) and exact device-side verification & sampling:
// delegates 3-plane reconstruction, tiled `hi4` screening, exact dots, top-64 merges, NVLink4 exchange,
// and SMEM distribution math to `device/qwen4/lm_head.h` & `device/sampling/{draw,philox}.h` (0 `.local` spills).
#pragma once

#include "qwen4/lm_head.h"
#include "qwen4_mega/layout.h"

namespace engine::device::qwen4_mega::lm_head {

#if defined(__CUDA_ARCH__)

[[nodiscard]] __attribute__((device, always_inline)) inline auto
token_presence_penalty(MegaParams const& params, unsigned row, unsigned slot, unsigned local_r, unsigned global_tok) -> float {
	float const penalty = params.presence_penalties[slot];
	if (!(penalty > 0.0F)) { return 0.0F; }
	bool present = qwen4::present(params.presence_bitsets + static_cast<model::Count>(slot) * lm_head_mask_words_u32, local_r);
	// The committed bitset covers the anchor. Each later row consumes one proposal before predicting the next.
	for (unsigned i = row; !present && i > 0U && params.row_slots[i - 1U] == slot; --i) {
		present = params.token_ids[i] == global_tok;
	}
	return present ? penalty : 0.0F;
}

/** 4-row-tiled 3-plane screened exact TP2 `lm_head`, 512 B NVLink4 top-64 push, and SMEM verification & sampling. */
__attribute__((device, always_inline)) inline void run_lm_head_and_sample(MegaExec& exec, MegaParams const& params) {
	constexpr unsigned row_tile = lm_head_row_tile, top_k = static_cast<unsigned>(lm_head_top_k);
	constexpr unsigned warps = static_cast<unsigned>(prims::warps(mega_budget));
	static_assert(warps == 8U && row_tile >= 2U && persistent_ctas >= warps);
	struct LmHeadShared {
		alignas(128) float h[row_tile][model::hidden];
		double norm_l1_warp[warps], norm_l2_warp[warps];
		sampling::Candidate warp_top64[row_tile][warps * top_k], cta_top64[lm_head_top_k], tmp_top64[lm_head_top_k];
		sampling::Survivors target_surv;
		sampling::Rule rule_smem;
		double norm_l1[row_tile], norm_l2[row_tile];
	};
	auto& sh = arena_as<LmHeadShared>(*exec.smem);
	model::Count const warp_base = static_cast<model::Count>(exec.warp) * top_k;
	auto const [once, reused] = qwen4::policies();

	LmHeadWeights const& w = params.weights->lm_head;
	unsigned const card_vocab_base = params.card == model::Card::One ? static_cast<unsigned>(model::vocab_per_card) : 0U;
	qwen4::LmHeadPlanes const planes = {.hi4 = aligned_ptr<prims::Chunk>(w.hi4), .mid4 = aligned_ptr<prims::Chunk>(w.mid4),
	                                    .lo8 = aligned_ptr<prims::Chunk>(w.lo8), .row_meta = w.row_meta,
	                                    .exceptions = w.exceptions, .row_offset = card_vocab_base};
	auto ws = [&] __attribute__((always_inline)) <class T>(model::Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto const* const h_final = ws.template operator()<prims::Bf16>(mega_workspace.hc_final);
	auto* const row_upper = ws.template operator()<float>(mega_workspace.lm_head_row_upper);
	auto* const cta_top64_buf = ws.template operator()<sampling::Candidate>(mega_workspace.lm_head_cta_top64);
	auto* const merged_top64_buf = ws.template operator()<sampling::Candidate>(mega_workspace.lm_head_merged_top64);
	auto* const threshold_buf = ws.template operator()<float>(mega_workspace.lm_head_threshold);

	auto publish_tile_to_grid = [&] __attribute__((always_inline)) (unsigned base, unsigned nb) {
		// Each warp owns a separate list per row until thread zero reduces the tile.
		exec.sync_cta();
		if (exec.tid == 0U) {
			for (unsigned b = 0U; b < nb; ++b) {
				qwen4::reduce_cta_topk<top_k>(sh.cta_top64, sh.tmp_top64, sh.warp_top64[b], warps);
				sampling::Candidate* const dst = cta_top64_buf + (static_cast<model::Count>(exec.cta) * model::max_verify_rows + base + b) * lm_head_top_k;
				for (unsigned i = 0U; i < top_k; ++i) { dst[i] = sh.cta_top64[i]; }
			}
		}
		exec.sync_grid(params.workspace);
	};
	// Each warp needs two disjoint rows for its strided merge before thread zero consumes the first.
	auto reduce_all_ctas_row = [&] __attribute__((always_inline)) (unsigned row) {
		if (exec.lane == 0U) {
			constexpr model::Count stride = model::max_verify_rows * lm_head_top_k;
			qwen4::reduce_cta_topk_strided<top_k>(sh.warp_top64[0] + warp_base, sh.warp_top64[1] + warp_base,
			                                      cta_top64_buf + (static_cast<model::Count>(exec.warp) * model::max_verify_rows + row) * lm_head_top_k,
			                                      (static_cast<unsigned>(persistent_ctas) - exec.warp + warps - 1U) / warps, warps * stride);
		}
		exec.sync_cta();
		if (exec.tid == 0U) { qwen4::reduce_cta_topk<top_k>(sh.cta_top64, sh.tmp_top64, sh.warp_top64[0], warps); }
		exec.sync_cta();
	};
	auto score_exact = [&] __attribute__((always_inline)) (unsigned b, unsigned row, unsigned slot, unsigned local_r, unsigned global_tok) -> float {
		return qwen4::exact_row_dot_warp(planes, sh.h[b], local_r, exec.lane) - token_presence_penalty(params, row, slot, local_r, global_tok);
	};

	unsigned const total_warps = static_cast<unsigned>(persistent_ctas) * warps, global_warp = exec.cta * warps + exec.warp;
	static_assert(model::sampled_vocabulary >= model::vocab_per_card + top_k);
	unsigned const rows = static_cast<unsigned>(params.card == model::Card::One ? model::sampled_vocabulary - model::vocab_per_card : model::vocab_per_card);
	bool can_sample = exec.cta == 0U && exec.tid == 0U && params.card == model::Card::Zero;

	// Other CTAs can publish the next tile while CTA 0 is still reducing this one. Keep full row offsets.
	for (unsigned base = 0U; base < params.active_rows;) {
		unsigned const nb = params.masks.width(base, params.active_rows - base);
		auto const work = params.masks.work(base);
		auto const mask = [&] __attribute__((always_inline)) (unsigned b) {
			return params.grammar_mask + (static_cast<model::Count>(params.masks.index(base)) + b) * lm_head_mask_words_u32;
		};

		for (unsigned b = 0U; b < nb; ++b) {
			unsigned const row = base + b;
			float hv[8];
			qwen4::unpack_chunk_only(prims::load(qwen4::vector_at<prims::Chunk>(h_final + static_cast<model::Count>(row) * model::hidden, exec.tid), reused), hv);
#pragma unroll
			for (unsigned i = 0U; i < 8U; ++i) { sh.h[b][exec.tid * 8U + i] = hv[i]; }
			for (unsigned i = exec.lane; i < top_k; i += 32U) { sh.warp_top64[b][warp_base + i] = qwen4::padding; }
			if (work != LogitWork::Sparse) {
				exec.sync_cta();
				double l1 = 0.0, l2 = 0.0;
				qwen4::compute_act_norms_f64(sh.h[b], sh.norm_l1_warp, sh.norm_l2_warp, exec.tid, exec.warp, exec.lane, exec, l1, l2);
				if (exec.tid == 0U) { sh.norm_l1[b] = l1; sh.norm_l2[b] = l2; }
			}
		}
		exec.sync_cta();

		if (work != LogitWork::Sparse) {
			for (unsigned local_r = global_warp; local_r < rows; local_r += total_warps) {
				unsigned const global_tok = card_vocab_base + local_r;
				auto const meta = qwen4::load_screen_meta(planes.row_meta[local_r], once);
				float qsum[row_tile];
				qwen4::hi4_tile_dot_warp<row_tile>(planes.hi4, sh.h, local_r, nb, exec.lane, qsum);
				if (exec.lane == 0U) {
#pragma unroll
					for (unsigned b = 0U; b < row_tile; ++b) {
						if (b >= nb) { break; }
						// An illegal high score must never contribute a seed or raise the exact cutoff.
						if (work == LogitWork::Screened && !qwen4::present(mask(b), local_r)) {
							row_upper[b * model::vocab_per_card + local_r] = qwen4::padding.logit;
							continue;
						}
						unsigned const row = base + b;
						auto const score = qwen4::compute_sound_screen_bounds(qsum[b], meta, sh.norm_l1[b], sh.norm_l2[b],
						    token_presence_penalty(params, row, params.row_slots[row], local_r, global_tok));
						row_upper[b * model::vocab_per_card + local_r] = score.upper;
						qwen4::insert_topk_sorted<top_k>(sh.warp_top64[b] + warp_base, {.logit = score.approx, .id = static_cast<int>(local_r)});
					}
				}
			}
			publish_tile_to_grid(base, nb);

			if (exec.cta == 0U) {
				for (unsigned b = 0U; b < nb; ++b) {
					unsigned const row = base + b, slot = params.row_slots[row];
					reduce_all_ctas_row(row);
					float min_seed = __builtin_inff();
					for (unsigned s_idx = exec.warp; s_idx < top_k; s_idx += warps) {
						unsigned const sr = static_cast<unsigned>(sh.cta_top64[s_idx].id);
						// A globally broad legal set may have fewer than top_k candidates on this rank.
						if (sr >= rows) { min_seed = qwen4::padding.logit; break; }
						float const exact_l = score_exact(b, row, slot, sr, card_vocab_base + sr);
						if (exec.lane == 0U) { min_seed = __builtin_fminf(min_seed, exact_l); }
					}
					if (exec.lane == 0U) { sh.norm_l1_warp[exec.warp] = static_cast<double>(min_seed); }
					exec.sync_cta();
					if (exec.tid == 0U) {
						float tau = __builtin_inff();
#pragma unroll
						for (unsigned wi = 0U; wi < warps; ++wi) { tau = __builtin_fminf(tau, static_cast<float>(sh.norm_l1_warp[wi])); }
						threshold_buf[b] = tau;
					}
				}
			}
			exec.broadcast_from_cta0(params.workspace);

			for (unsigned b = 0U; b < nb; ++b) {
				unsigned const row = base + b, slot = params.row_slots[row];
				float const* const upper_row = row_upper + b * model::vocab_per_card;
				float const tau = threshold_buf[b];
				for (unsigned i = exec.lane; i < top_k; i += 32U) { sh.warp_top64[b][warp_base + i] = qwen4::padding; }
				prims::sync_warp();
				for (unsigned local_r = global_warp; local_r < rows; local_r += total_warps) {
					unsigned const global_tok = card_vocab_base + local_r;
					if (!qwen4::can_rescore(upper_row[local_r], tau)) { continue; }
					float const exact_logit = score_exact(b, row, slot, local_r, global_tok);
					if (exec.lane == 0U) { qwen4::insert_topk_sorted<top_k>(sh.warp_top64[b] + warp_base, {.logit = exact_logit, .id = static_cast<int>(global_tok)}); }
				}
			}
		} else {
			for (unsigned b = 0U; b < nb; ++b) {
				unsigned const row = base + b, slot = params.row_slots[row];
				unsigned const* const mask_row = mask(b);
				for (unsigned g = global_warp; g < static_cast<unsigned>(lm_head_mask_words_u32); g += total_warps) {
					for (unsigned m = prims::broadcast(exec.lane == 0U ? prims::load_word(mask_row + g, once) : 0U, 0U); m != 0U; m &= m - 1U) {
						unsigned const local_r = g * 32U + static_cast<unsigned>(__builtin_ctz(m)), global_tok = card_vocab_base + local_r;
						if (local_r >= rows) { continue; }
						float const exact_logit = score_exact(b, row, slot, local_r, global_tok);
						if (exec.lane == 0U) { qwen4::insert_topk_sorted<top_k>(sh.warp_top64[b] + warp_base, {.logit = exact_logit, .id = static_cast<int>(global_tok)}); }
					}
				}
			}
		}

		publish_tile_to_grid(base, nb);
		if (exec.cta == 0U) {
			for (unsigned b = 0U; b < nb; ++b) {
				unsigned const row = base + b;
				reduce_all_ctas_row(row);
				// Consecutive tiles advance the same sentinel. A later publication also covers every earlier row in its own inbox.
				unsigned const generation = static_cast<unsigned>(exec.gpu_epoch * model::max_verify_rows + row);
				model::Count const off = static_cast<model::Count>(row) * lm_head_top_k;
				if (exec.warp == 0U) {
					auto* const sampler = params.card == model::Card::One ? params.peer_workspace : params.workspace;
					can_sample = qwen4::merge_top64_on_sampler(params.card, exec.lane, sh.cta_top64,
					    ws_ptr<sampling::Candidate>(sampler, mega_workspace.lm_head_peer_top64) + off,
					    ws_ptr<unsigned>(sampler, model::decode_flags.lm_head_peer_flag), generation, merged_top64_buf + off, params.results->score_status) && can_sample;
				}
			}
		}
		base += nb;
	}

	// A bad row must still complete every later exchange before the host can refuse this step.
	if (!can_sample) { return; }
	auto settle = [&] __attribute__((always_inline)) (unsigned slot, unsigned first, unsigned end) -> sampling::Settled {
		for (unsigned row = first; ; ++row) {
			unsigned const step = row - first, pos = params.row_positions[row];
			model::Count const offset = static_cast<model::Count>(row) * lm_head_top_k;
			auto const* const top64 = merged_top64_buf + offset;
			if ((params.score_slots & (1U << slot)) != 0U) {
				for (unsigned i = 0U; i < top_k; ++i) { params.results->scores[offset + i] = top64[i]; }
			}
			auto& target = sh.target_surv;
			if (sh.rule_smem.filter.top_k <= 1) { sampling::write_point_mass(top64[0].id, target); }
			else { sampling::write_survivors(top64, static_cast<int>(top_k), sh.rule_smem.filter, target); }
			auto draw = [&] __attribute__((always_inline)) (sampling::Purpose purpose) {
				return sampling::uniform(sampling::key(sh.rule_smem, pos, step, purpose));
			};
			// The final row predicts the bonus even for a one-row group with no proposals.
			if (row + 1U == end) {
				return {.accepted = static_cast<int>(step), .token = target.count == 1 ? target.id[0] : sampling::draw_from_survivors(target, draw(sampling::Purpose::Sample))};
			}
			// All proposal sources are deterministic, so q(proposal) is one at every target temperature.
			unsigned const proposal = params.token_ids[row + 1U];
			int const token = static_cast<int>(proposal);
			if (!(draw(sampling::Purpose::Accept) < sampling::probability_of(target, token))) {
				sampling::subtract_draft(target, [token] __attribute__((always_inline)) (int id) { return id == token ? 1.0 : 0.0; });
				if (target.total >= 0x1p-1022) {
					return {.accepted = static_cast<int>(step), .token = sampling::draw_from_survivors(target, draw(sampling::Purpose::Residual))};
				}
			}
			if (proposal == model::eos_token || proposal == model::im_end_token) {
				return {.accepted = static_cast<int>(step + 1U), .token = token};
			}
		}
	};
	for (unsigned first = 0U; first < params.active_rows;) {
		unsigned const slot = params.row_slots[first];
		unsigned end = first + 1U;
		while (end < params.active_rows && params.row_slots[end] == slot) { ++end; }
		sh.rule_smem = params.sampling_rules[slot];
		params.results->settled[slot] = settle(slot, first, end);
		first = end;
	}
}

#endif

}
