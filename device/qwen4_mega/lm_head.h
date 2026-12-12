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
	if (params.presence_penalties == nullptr || !(params.presence_penalties[slot] > 0.0F)) {
		return 0.0F;
	}
	bool present = params.presence_bitsets != nullptr &&
	               (((params.presence_bitsets[static_cast<model::Count>(slot) * lm_head_mask_words_u32 + (local_r >> 5U)] >> (local_r & 31U)) &
	                 1U) != 0U);
	if (!present && params.draft_tokens != nullptr && params.draft_depth > 0U) {
		unsigned const prefix = row < params.draft_depth ? row : params.draft_depth;
		for (unsigned prev = 0U; prev < prefix; ++prev) {
			if (params.draft_tokens[prev] == static_cast<int>(global_tok)) { present = true; break; }
		}
	}
	return present ? params.presence_penalties[slot] : 0.0F;
}

/** 4-row-tiled 3-plane screened exact TP2 `lm_head`, 512 B NVLink4 top-64 exchange, and SMEM verification & sampling. */
__attribute__((device, always_inline)) inline void run_lm_head_and_sample(MegaExec& exec, MegaParams const& params, unsigned nvlink_gen) {
	constexpr unsigned row_tile = 4U, top_k = static_cast<unsigned>(lm_head_top_k);
	struct LmHeadShared {
		alignas(128) float h[row_tile][model::hidden];
		double norm_l1_warp[8], norm_l2_warp[8];
		sampling::Candidate warp_top64[row_tile][8][lm_head_top_k], cta_top64[lm_head_top_k], tmp_top64[lm_head_top_k];
		sampling::Survivors target_surv, draft_surv, residual_surv;
		sampling::Rule rule_smem;
		double norm_l1[row_tile], norm_l2[row_tile];
		unsigned tile_rows[row_tile];
	};
	auto& sh = arena_as<LmHeadShared>(*exec.smem);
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

	constexpr sampling::Candidate neg_inf_cand = {.logit = -__builtin_inff(), .id = static_cast<int>(model::vocab)};
	auto ranks_before = [] __attribute__((always_inline)) (sampling::Candidate a, sampling::Candidate b) -> bool { return sampling::ranks_before(a, b); };
	auto publish_tile_to_grid = [&] __attribute__((always_inline)) (unsigned nb) {
		if (exec.tid == 0U) {
			for (unsigned b = 0U; b < nb; ++b) {
				qwen4::reduce_cta_topk<top_k>(sh.cta_top64, sh.tmp_top64, &sh.warp_top64[b][0][0], 8U, ranks_before);
				sampling::Candidate* const dst = cta_top64_buf + (static_cast<model::Count>(exec.cta) * model::max_verify_rows + sh.tile_rows[b]) * lm_head_top_k;
				for (unsigned i = 0U; i < top_k; ++i) { dst[i] = sh.cta_top64[i]; }
			}
		}
		exec.sync_grid(params.workspace);
	};
	// Parallel 8-warp CTA-0 tree merge over all 82 CTAs; `ranks_before` is a strict total order on unique token IDs.
	auto reduce_all_ctas_row = [&] __attribute__((always_inline)) (unsigned row) {
		if (exec.lane == 0U) {
			constexpr model::Count stride = model::max_verify_rows * lm_head_top_k;
			qwen4::reduce_cta_topk_strided<top_k>(sh.warp_top64[0][exec.warp], sh.warp_top64[1][exec.warp],
			                                      cta_top64_buf + (static_cast<model::Count>(exec.warp) * model::max_verify_rows + row) * lm_head_top_k,
			                                      (static_cast<unsigned>(persistent_ctas) - exec.warp + 7U) / 8U, 8 * stride, ranks_before);
		}
		exec.sync_cta();
		if (exec.tid == 0U) { qwen4::reduce_cta_topk<top_k>(sh.cta_top64, sh.tmp_top64, &sh.warp_top64[0][0][0], 8U, ranks_before); }
		exec.sync_cta();
	};
	auto score_exact = [&] __attribute__((always_inline)) (unsigned b, unsigned row, unsigned slot, unsigned local_r, unsigned global_tok) -> float {
		return qwen4::exact_row_dot_warp(planes, sh.h[b], local_r, exec.lane) - token_presence_penalty(params, row, slot, local_r, global_tok);
	};

	unsigned const total_warps = static_cast<unsigned>(persistent_ctas) * 8U, global_warp = exec.cta * 8U + exec.warp;
	bool const use_screened_fast = params.grammar_mask == nullptr;

	for (unsigned cursor = 0U; cursor < params.active_rows;) {
		unsigned nb = 0U;
		while (cursor < params.active_rows && nb < row_tile) {
			if (unsigned const r = cursor++; row_is_active(params.active_row_mask, r)) {
				if (exec.tid == 0U) { sh.tile_rows[nb] = r; }
				++nb;
			}
		}
		if (nb == 0U) { break; }
		exec.sync_cta();

		for (unsigned b = 0U; b < nb; ++b) {
			unsigned const row = sh.tile_rows[b];
			float hv[8];
			qwen4::unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(h_final + static_cast<model::Count>(row) * model::hidden) + exec.tid, reused), hv);
#pragma unroll
			for (unsigned i = 0U; i < 8U; ++i) { sh.h[b][exec.tid * 8U + i] = hv[i]; }
			for (unsigned i = exec.lane; i < top_k; i += 32U) { sh.warp_top64[b][exec.warp][i] = neg_inf_cand; }
			exec.sync_cta();
			if (use_screened_fast) {
				double l1 = 0.0, l2 = 0.0;
				qwen4::compute_act_norms_f64(sh.h[b], sh.norm_l1_warp, sh.norm_l2_warp, exec.tid, exec.warp, exec.lane, exec, l1, l2);
				if (exec.tid == 0U) { sh.norm_l1[b] = l1; sh.norm_l2[b] = l2; }
				exec.sync_cta();
			}
		}

		if (use_screened_fast) {
			for (unsigned local_r = global_warp; local_r < static_cast<unsigned>(model::vocab_per_card); local_r += total_warps) {
				unsigned const global_tok = card_vocab_base + local_r;
				if (global_tok >= static_cast<unsigned>(model::sampled_vocabulary)) {
					if (exec.lane == 0U) {
						for (unsigned b = 0U; b < nb; ++b) { row_upper[static_cast<model::Count>(sh.tile_rows[b]) * model::vocab_per_card + local_r] = -__builtin_inff(); }
					}
					continue;
				}
				LmHeadRowMeta const meta = qwen4::load_lm_head_row_meta(planes.row_meta, local_r, once);
				float qsum[row_tile];
				qwen4::hi4_tile_dot_warp<row_tile>(planes.hi4, sh.h, local_r, nb, exec.lane, qsum);
				if (exec.lane == 0U) {
#pragma unroll
					for (unsigned b = 0U; b < row_tile; ++b) {
						if (b >= nb) { break; }
						unsigned const row = sh.tile_rows[b];
						float approx = -__builtin_inff(), upper = -__builtin_inff();
						qwen4::compute_sound_screen_bounds(qsum[b], meta, sh.norm_l1[b], sh.norm_l2[b],
						                                   token_presence_penalty(params, row, params.row_slots[row], local_r, global_tok), approx, upper);
						row_upper[static_cast<model::Count>(row) * model::vocab_per_card + local_r] = upper;
						qwen4::insert_topk_sorted<top_k>(sh.warp_top64[b][exec.warp], {.logit = approx, .id = static_cast<int>(local_r)}, ranks_before);
					}
				}
			}
			exec.sync_cta();
			publish_tile_to_grid(nb);

			if (exec.cta == 0U) {
				for (unsigned b = 0U; b < nb; ++b) {
					unsigned const row = sh.tile_rows[b], slot = params.row_slots[row];
					reduce_all_ctas_row(row);
					float min_seed = __builtin_inff();
					for (unsigned s_idx = exec.warp; s_idx < top_k; s_idx += 8U) {
						if (int const sr = sh.cta_top64[s_idx].id; sr >= 0 && static_cast<unsigned>(sr) < static_cast<unsigned>(model::vocab_per_card)) {
							float const exact_l = score_exact(b, row, slot, static_cast<unsigned>(sr), card_vocab_base + static_cast<unsigned>(sr));
							if (exec.lane == 0U) { min_seed = __builtin_fminf(min_seed, exact_l); }
						}
					}
					if (exec.lane == 0U) { sh.norm_l1_warp[exec.warp] = static_cast<double>(min_seed); }
					exec.sync_cta();
					if (exec.tid == 0U) {
						float tau = __builtin_inff();
#pragma unroll
						for (unsigned wi = 0U; wi < 8U; ++wi) { tau = __builtin_fminf(tau, static_cast<float>(sh.norm_l1_warp[wi])); }
						threshold_buf[static_cast<model::Count>(row) * (l2_line_bytes / sizeof(float))] = tau;
					}
					exec.sync_cta();
				}
			}
			exec.broadcast_from_cta0(params.workspace);

			for (unsigned b = 0U; b < nb; ++b) {
				unsigned const row = sh.tile_rows[b], slot = params.row_slots[row];
				float const* const upper_row = row_upper + static_cast<model::Count>(row) * model::vocab_per_card;
				float const tau = threshold_buf[static_cast<model::Count>(row) * (l2_line_bytes / sizeof(float))];
				for (unsigned i = exec.lane; i < top_k; i += 32U) { sh.warp_top64[b][exec.warp][i] = neg_inf_cand; }
				exec.sync_cta();
				for (unsigned local_r = global_warp; local_r < static_cast<unsigned>(model::vocab_per_card); local_r += total_warps) {
					unsigned const global_tok = card_vocab_base + local_r;
					if (upper_row[local_r] < tau || global_tok >= static_cast<unsigned>(model::sampled_vocabulary)) { continue; }
					float const exact_logit = score_exact(b, row, slot, local_r, global_tok);
					if (exec.lane == 0U) { qwen4::insert_topk_sorted<top_k>(sh.warp_top64[b][exec.warp], {.logit = exact_logit, .id = static_cast<int>(global_tok)}, ranks_before); }
				}
				exec.sync_cta();
			}
		} else {
			for (unsigned b = 0U; b < nb; ++b) {
				unsigned const row = sh.tile_rows[b], slot = params.row_slots[row];
				unsigned const* const mask_row = params.grammar_mask + static_cast<model::Count>(row) * lm_head_mask_words_u32;
				for (unsigned g = global_warp; g < static_cast<unsigned>(lm_head_mask_words_u32); g += total_warps) {
					for (unsigned m = prims::broadcast(exec.lane == 0U ? prims::load_word(mask_row + g, once) : 0U, 0U); m != 0U; m &= m - 1U) {
						unsigned const local_r = g * 32U + static_cast<unsigned>(__builtin_ctz(m)), global_tok = card_vocab_base + local_r;
						if (global_tok >= static_cast<unsigned>(model::sampled_vocabulary)) { continue; }
						float const exact_logit = score_exact(b, row, slot, local_r, global_tok);
						if (exec.lane == 0U) { qwen4::insert_topk_sorted<top_k>(sh.warp_top64[b][exec.warp], {.logit = exact_logit, .id = static_cast<int>(global_tok)}, ranks_before); }
					}
				}
				exec.sync_cta();
			}
		}

		publish_tile_to_grid(nb);
		if (exec.cta == 0U) {
			for (unsigned b = 0U; b < nb; ++b) {
				unsigned const row = sh.tile_rows[b];
				reduce_all_ctas_row(row);
				if (exec.tid == 0U) {
					model::Count const r_off = static_cast<model::Count>(row) * lm_head_top_k, f_off = static_cast<model::Count>(row) * (l2_line_bytes / sizeof(unsigned));
					qwen4::nvlink_exchange_and_merge_top64(
					    sh.cta_top64, ws.template operator()<sampling::Candidate>(mega_workspace.lm_head_local_top64) + r_off,
					    ws_ptr<sampling::Candidate>(params.peer_workspace, mega_workspace.lm_head_peer_top64) + r_off,
					    ws.template operator()<sampling::Candidate>(mega_workspace.lm_head_peer_top64) + r_off,
					    ws_ptr<unsigned>(params.peer_workspace, mega_workspace.lm_head_peer_flag) + f_off,
					    ws.template operator()<unsigned>(mega_workspace.lm_head_peer_flag) + f_off, nvlink_gen, merged_top64_buf + r_off);
				}
				exec.sync_cta();
			}
		}
	}

	if (exec.cta == 0U && exec.tid == 0U && params.sampling_rules != nullptr && params.settled_out != nullptr && params.active_rows > 0U) {
		auto draw_u = [] __attribute__((always_inline)) (sampling::Rule const& rule, unsigned pos, unsigned step, sampling::Purpose purpose) -> double {
			return sampling::uniform(sampling::key(rule, pos, step, purpose));
		};
		unsigned const depth = params.draft_tokens != nullptr ? params.draft_depth : 0U;
		if (depth > 0U) {
			unsigned const slot = params.row_slots[0], base_pos = params.row_positions[0];
			sh.rule_smem = params.sampling_rules[slot];
			bool rejected = false;
			int settled_accepted = static_cast<int>(depth), settled_token = 0;
			for (unsigned step = 0U; step < depth; ++step) {
				sampling::Candidate const* const top64 = merged_top64_buf + static_cast<model::Count>(step) * lm_head_top_k;
				int const drafted_tok = params.draft_tokens[step];
				if (sh.rule_smem.filter.top_k <= 1) { sampling::write_point_mass(top64[0].id, sh.target_surv); }
				else { sampling::write_survivors(top64, static_cast<int>(lm_head_top_k), sh.rule_smem.filter, sh.target_surv); }
				int draft_idx = 0;
				if (params.draft_candidates == nullptr || sh.rule_smem.filter.top_k <= 1) {
					sampling::write_point_mass(drafted_tok, sh.draft_surv);
				} else {
					sampling::write_survivors(params.draft_candidates + static_cast<model::Count>(step) * params.draft_candidate_stride,
					                          static_cast<int>(params.draft_candidate_stride), sh.rule_smem.filter, sh.draft_surv);
					for (int idx = 0; idx < sh.draft_surv.count; ++idx) {
						if (sh.draft_surv.id[idx] == drafted_tok) { draft_idx = idx; break; }
					}
				}
				double const proposed = sh.draft_surv.weight[draft_idx] / sh.draft_surv.total;
				if (!(draw_u(sh.rule_smem, base_pos + step, step, sampling::Purpose::Accept) * proposed < sampling::probability_of(sh.target_surv, drafted_tok))) {
					sampling::write_residual(sh.target_surv, sh.draft_surv, sh.residual_surv);
					if (sh.residual_surv.total >= 0x1p-1022) {
						settled_accepted = static_cast<int>(step);
						settled_token = sampling::draw_from_survivors(sh.residual_surv, draw_u(sh.rule_smem, base_pos + step, step, sampling::Purpose::Residual));
						rejected = true;
						break;
					}
				}
			}
			if (!rejected) {
				settled_token = qwen4::sample_top64_from_rule(
				    sh.rule_smem, merged_top64_buf + static_cast<model::Count>(depth) * lm_head_top_k, base_pos + depth, depth, sh.target_surv);
			}
			params.settled_out[slot] = {.accepted = settled_accepted, .token = settled_token};
			if (params.top64_out != nullptr) {
				model::Count const emitted_cands = static_cast<model::Count>(static_cast<unsigned>(settled_accepted) + 1U) * lm_head_top_k;
				for (model::Count i = 0; i < emitted_cands; ++i) { params.top64_out[i] = merged_top64_buf[i]; }
			}
		} else {
			for (unsigned row = 0U; row < params.active_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row)) { continue; }
				unsigned const slot = params.row_slots[row];
				sh.rule_smem = params.sampling_rules[slot];
				model::Count const r_off = static_cast<model::Count>(row) * lm_head_top_k;
				params.settled_out[slot] = {.accepted = 0,
				                            .token = qwen4::sample_top64_from_rule(sh.rule_smem, merged_top64_buf + r_off,
				                                                                   params.row_positions[row], 0U, sh.target_surv)};
				if (params.top64_out != nullptr) {
					for (model::Count i = 0; i < lm_head_top_k; ++i) { params.top64_out[r_off + i] = merged_top64_buf[r_off + i]; }
				}
			}
		}
	}
}

#endif

}
