// SPDX-License-Identifier: AGPL-3.0-only
//
// Mixture-of-Experts organ for Qwen4-35B-A3B (256 routed experts, top_k=8, 256 cols/card + fused 256-col shared expert):
// - Router GEMV (2048 -> 256 BF16, Eviction::Last) + deterministic top-8 softmax + renormalization (tie-break: lowest ID)
// - Deterministic route-order Unique-Expert CSR grouping (`moe_group_unique_det`, zero atomics!)
// - Warp-persistent `cp.async` Unique-Expert MoE streaming each unique expert ONCE across all M_e assigned tokens with
//   `Eviction::First`, XOR-swizzled SMEM, `StageRing` mbarriers, and `mma.sync.m16n8k16` templated over `NvFp4Tile` /
//   `Fp8E4m3Tile` (via structural scale concepts), plus fused shared-expert accumulation into the exact same output
//   tiles in deterministic route order `k = 0..7` before the inline NVLink4 tile-push.
#pragma once

#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/order.h"
#include "prims/reduce.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/sync.h"
#endif

namespace engine::device::qwen4_mega::moe {

static_assert(model::num_experts == 256 && model::top_k_experts == 8);
static_assert(model::moe_inter_per_card == 256 && model::shared_inter_per_card == 256);

#if defined(__CUDA_ARCH__)

/**
 * Router GEMV (2048 -> 256 BF16, `Eviction::Last`) + deterministic top-8 softmax + renormalization with ties broken
 * strictly to the lowest expert ID.
 */
__attribute__((device, always_inline)) inline void run_router_topk(MegaExec& exec, MegaParams const& params, MoeLayerWeights const& w) {
	struct RouterShared {
		alignas(128) prims::Chunk x_chunks[model::hidden / 8];
		float logits[model::num_experts];
		float probs[model::num_experts];
		float warp_max[8];
		float warp_sum[8];
		unsigned warp_id[8];
	};
	static_assert(sizeof(RouterShared) <= sizeof(MegaShared::arena));

	RouterShared& sh = arena_as<RouterShared>(*exec.smem);
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto const* const sub_in = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_sub_in);
	auto* const topk_out = ws_ptr<RouterChoice>(params.workspace, mega_workspace.moe_router_topk);

	constexpr unsigned chunks_per_h = static_cast<unsigned>(model::hidden / 8);

	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (!row_is_active(params.active_row_mask, row)) {
			continue;
		}
		auto const* const x_src = aligned_ptr<prims::Chunk>(sub_in + static_cast<model::Count>(row) * model::hidden);
		sh.x_chunks[exec.tid] = prims::load(x_src + exec.tid, reused);
		exec.sync_cta();

		// 8 warps compute 32 experts each (256 experts total); router weights stay Eviction::Last per hardware law.
		for (unsigned local_e = 0U; local_e < 32U; ++local_e) {
			unsigned const e = exec.warp * 32U + local_e;
			auto const* const w_row = aligned_ptr<prims::Chunk>(w.router_weight + static_cast<model::Count>(e) * model::hidden);
			float dot = 0.0F;
#pragma unroll 4
			for (unsigned ci = 0U; ci < chunks_per_h / 32U; ++ci) {
				unsigned const c = ci * 32U + exec.lane;
				prims::Chunk const xc = sh.x_chunks[c];
				prims::Chunk const wc = prims::load_constant(w_row + c, reused);
#pragma unroll
				for (unsigned p = 0U; p < 4U; ++p) {
					prims::Bf16x2 const xp = {.bits = xc.word[p]};
					prims::Bf16x2 const wp = {.bits = wc.word[p]};
					dot = __builtin_fmaf(prims::widen_first(xp), prims::widen_first(wp), dot);
					dot = __builtin_fmaf(prims::widen_second(xp), prims::widen_second(wp), dot);
				}
			}
			float const logit = prims::warp_sum(dot);
			if (exec.lane == 0U) {
				sh.logits[e] = logit;
			}
		}
		exec.sync_cta();

		// Deterministic full-256 softmax (1 thread per expert!).
		float const my_logit = sh.logits[exec.tid];
		float const w_max = prims::warp_max(my_logit);
		if (exec.lane == 0U) {
			sh.warp_max[exec.warp] = w_max;
		}
		exec.sync_cta();
		float g_max = sh.warp_max[0];
#pragma unroll
		for (unsigned w_i = 1U; w_i < 8U; ++w_i) {
			g_max = __builtin_fmaxf(g_max, sh.warp_max[w_i]);
		}
		float const my_exp = prims::sfu::fast_exp(my_logit - g_max);
		float const g_sum = exec.block_sum_f32(my_exp, sh.warp_sum);
		float const my_prob = my_exp * prims::sfu::rcp_approx(g_sum);
		sh.probs[exec.tid] = my_prob;
		exec.sync_cta();

		// Exact deterministic top-8 selection (ties broken strictly to lowest expert ID) + renormalization.
		float top_sum = 0.0F;
		float chosen_w = 0.0F;
		unsigned chosen_e = 0U;
		for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
			float best_v = sh.probs[exec.tid];
			unsigned best_id = exec.tid;
			// Deterministic warp butterfly argmax breaking equal ties to lowest expert ID.
#pragma unroll
			for (unsigned dist = 16U; dist != 0U; dist /= 2U) {
				float const pv = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, best_v), dist));
				unsigned const pid = prims::exchange(best_id, dist);
				if (pv > best_v || (pv == best_v && pid < best_id)) {
					best_v = pv;
					best_id = pid;
				}
			}
			if (exec.lane == 0U) {
				sh.warp_max[exec.warp] = best_v;
				sh.warp_id[exec.warp] = best_id;
			}
			exec.sync_cta();
			float win_v = sh.warp_max[0];
			unsigned win_id = sh.warp_id[0];
#pragma unroll
			for (unsigned w_i = 1U; w_i < 8U; ++w_i) {
				float const cv = sh.warp_max[w_i];
				unsigned const cid = sh.warp_id[w_i];
				if (cv > win_v || (cv == win_v && cid < win_id)) {
					win_v = cv;
					win_id = cid;
				}
			}
			if (exec.tid == win_id) {
				sh.probs[win_id] = -1.0F;
			}
			if (exec.tid == k) {
				chosen_e = win_id;
				chosen_w = win_v;
			}
			top_sum += win_v;
			exec.sync_cta();
		}
		if (exec.tid < static_cast<unsigned>(model::top_k_experts)) {
			float const inv_top = top_sum > 0.0F ? prims::sfu::rcp_approx(top_sum) : 0.0F;
			topk_out[static_cast<model::Count>(row) * model::top_k_experts + exec.tid] = {
			    .expert_id = chosen_e,
			    .weight = chosen_w * inv_top,
			};
		}
		exec.sync_cta();
	}
}

/**
 * Deterministic Route-Order Unique-Expert CSR Grouping (`moe_group_unique_det`, ZERO atomics!):
 * CTA 0 assigns 1 thread per expert `e in 0..255`, producing strictly ascending `active_experts[0..U-1]` and
 * per-expert token pairs strictly ordered by ascending `(row, top_k_slot)`.
 */
__attribute__((device, always_inline)) inline void moe_group_unique_det(MegaExec& exec, MegaParams const& params) {
	if (exec.cta == 0U) {
		struct CsrShared {
			unsigned count[model::num_experts];
			unsigned active_flag[model::num_experts];
			unsigned warp_cnt[8];
			unsigned warp_act[8];
		};
		static_assert(sizeof(CsrShared) <= sizeof(MegaShared::arena));

		CsrShared& sh = arena_as<CsrShared>(*exec.smem);
		auto const* const topk = ws_ptr<RouterChoice>(params.workspace, mega_workspace.moe_router_topk);
		auto* const csr_offsets = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_offsets);
		auto* const active_experts = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_active_experts);
		auto* const active_count = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_active_count);
		auto* const csr_pairs = ws_ptr<MoeRoutePair>(params.workspace, mega_workspace.moe_csr_pairs);
		auto* const work_counter = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_work_counter);

		unsigned const e = exec.tid;
		unsigned cnt = 0U;
		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) {
				continue;
			}
#pragma unroll
			for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
				if (topk[static_cast<model::Count>(row) * model::top_k_experts + k].expert_id == e) {
					++cnt;
				}
			}
		}
		sh.count[e] = cnt;
		sh.active_flag[e] = cnt > 0U ? 1U : 0U;
		exec.sync_cta();

		// Deterministic warp sums -> exclusive prefix sums across all 256 experts (zero atomics!).
		unsigned const w_cnt = prims::warp_sum(cnt);
		unsigned const w_act = prims::warp_sum(sh.active_flag[e]);
		if (exec.lane == 0U) {
			sh.warp_cnt[exec.warp] = w_cnt;
			sh.warp_act[exec.warp] = w_act;
		}
		exec.sync_cta();

		unsigned off_before = 0U;
		unsigned act_before = 0U;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) {
			if (w < exec.warp) {
				off_before += sh.warp_cnt[w];
				act_before += sh.warp_act[w];
			}
		}
		unsigned const warp_base = exec.warp * 32U;
		for (unsigned l = 0U; l < exec.lane; ++l) {
			off_before += sh.count[warp_base + l];
			act_before += sh.active_flag[warp_base + l];
		}

		csr_offsets[e] = off_before;
		if (cnt > 0U) {
			active_experts[act_before] = e;
			unsigned cursor = off_before;
			for (unsigned row = 0U; row < params.active_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row)) {
					continue;
				}
#pragma unroll
				for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
					RouterChoice const choice = topk[static_cast<model::Count>(row) * model::top_k_experts + k];
					if (choice.expert_id == e) {
						csr_pairs[cursor] = {
						    .row = static_cast<unsigned short>(row),
						    .top_k_slot = static_cast<unsigned short>(k),
						    .weight = choice.weight,
						};
						++cursor;
					}
				}
			}
		}
		if (e == static_cast<unsigned>(model::num_experts - 1)) {
			csr_offsets[model::num_experts] = off_before + cnt;
			*active_count = act_before + (cnt > 0U ? 1U : 0U);
			*work_counter = 0U;
		}
	}
	exec.broadcast_from_cta0(params.workspace);
}

/**
 * Warp-specialized `cp.async` + `StageRing` + `WeightTileDecoder<ExpertDecoder>` + `mma.sync.m16n8k16` GEMM for one
 * unique active expert: streams the expert's weights ONCE from GDDR6X (`Eviction::First`) and reuses every decoded
 * `AFragment` in registers across all `M_e` assigned tokens (`1 <= M_e <= 64`)!
 */
template<prims::WeightTileDecoder ExpertDecoder, unsigned OutRows, unsigned InCols, bool ScatterToSlotOut>
__attribute__((device, always_inline)) inline void expert_unique_tile_gemm(MegaExec& exec, unsigned expert_id, unsigned rtile,
                                                            MoeRoutePair const* pairs, unsigned pair_begin, unsigned pair_count,
                                                            prims::Bf16 const* input_buf, bool input_indexed_by_row,
                                                            prims::Chunk const* all_experts_w, void const* all_experts_scales,
                                                            float const* all_experts_scale2, prims::Bf16* out_buf) {
	static_assert(OutRows % 64U == 0U);
	static_assert(InCols % static_cast<unsigned>(ExpertDecoder::tile_k_per_chunk) == 0U);

	constexpr unsigned k_chunk_stride = static_cast<unsigned>(ExpertDecoder::tile_k_per_chunk);
	constexpr unsigned act_chunks_per_row = k_chunk_stride / 8U;
	constexpr unsigned k_iters = InCols / k_chunk_stride;
	constexpr unsigned chunks_per_row_tile = 4U * 32U;
	constexpr unsigned row_tiles_per_expert = OutRows / 64U;
	constexpr model::Count expert_chunk_stride = static_cast<model::Count>(row_tiles_per_expert) * k_iters * chunks_per_row_tile;

	struct ExpertStage {
		alignas(128) prims::Chunk weights[4U * 32U];
		alignas(128) unsigned char act_tile[ActTile64x64::bytes];
	};
	struct ExpertGemmShared {
		ExpertStage stages[mma_ring_stages];
		float out_scratch[4][16][8];
		unsigned char g16_scales[4][16][4];
	};
	static_assert(sizeof(ExpertGemmShared) <= sizeof(MegaShared::arena), "3-stage unique-expert SMEM fits in 76 KiB arena");

	ExpertGemmShared& sh = arena_as<ExpertGemmShared>(*exec.smem);
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto const ring = MmaStageRing::at(exec.smem->mma_barriers);

	unsigned const out_row_base = rtile * 64U;
	unsigned const n_tiles = (pair_count + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);
	prims::Chunk const* const expert_w =
	    all_experts_w + static_cast<model::Count>(expert_id) * expert_chunk_stride +
	    static_cast<model::Count>(rtile) * k_iters * chunks_per_row_tile;

	// For M_e <= 64, process all assigned token N-tiles reusing each streamed weight stage ONCE from GDDR6X!
	// To keep accumulator registers bounded with zero spills, run up to 2 N-tiles (16 tokens) per register pass,
	// or 1 N-tile when M_e <= 8 (all M=1..8 decode/verify steps stream every weight strictly ONCE!).
	for (unsigned nt_group = 0U; nt_group < n_tiles; nt_group += 2U) {
		unsigned const nt_active = (nt_group + 2U <= n_tiles) ? 2U : 1U;
		prims::Accumulator acc0 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		prims::Accumulator acc1 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		MmaStageRing::Cursor cur = exec.ring_cursor;

		if (ProducerRole::holds(exec.warp)) {
			unsigned const p_tid = ProducerRole::rank(exec.warp) * 32U + exec.lane;
			unsigned const group_rows = nt_active * 8U;
			unsigned const total_act_chunks = group_rows * act_chunks_per_row;
			for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
				ring.await_free(cur, prims::block_backoff);
				ExpertStage& stage = sh.stages[cur.stage];
				prims::Chunk const* const w_src = expert_w + static_cast<model::Count>(k_iter) * chunks_per_row_tile + p_tid;
				prims::copy_async<prims::Prefetch::Chunk256>(prims::shared_address(stage.weights + p_tid), w_src, once);

				unsigned const k_base = k_iter * k_chunk_stride;
				for (unsigned a_idx = p_tid; a_idx < total_act_chunks; a_idx += static_cast<unsigned>(ProducerRole::threads)) {
					unsigned const r_loc = a_idx / act_chunks_per_row;
					unsigned const c_chunk = a_idx % act_chunks_per_row;
					unsigned const local_pair = nt_group * 8U + r_loc;
					unsigned const clamped_pair = local_pair < pair_count ? local_pair : 0U;
					unsigned const src_row = input_indexed_by_row ? static_cast<unsigned>(pairs[pair_begin + clamped_pair].row)
					                                              : (pair_begin + clamped_pair);
					auto const* const a_src = aligned_ptr<prims::Chunk>(
					    input_buf + static_cast<model::Count>(src_row) * InCols + k_base + model::Count{8} * c_chunk);
					int const swiz_off = ActTile64x64::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk));
					prims::copy_async<prims::Prefetch::None>(prims::shared_address(stage.act_tile + swiz_off), a_src, reused);
				}
				ring.filled_on_copies(cur);
				cur = cur.next();
			}
		} else {
			unsigned const cw = ConsumerRole::rank(exec.warp);
			unsigned const g = exec.lane / 4U;
			unsigned const row_top = out_row_base + cw * 16U + g;
			unsigned const row_bot = row_top + 8U;

			for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
				ring.await_filled(cur, prims::block_backoff);
				ExpertStage const& stage = sh.stages[cur.stage];
				prims::Chunk const w_chunk = prims::load_shared(prims::shared_address(stage.weights + cw * 32U + exec.lane));
				typename ExpertDecoder::Decoded const decoded = ExpertDecoder::decode(w_chunk);

#pragma unroll
				for (int step = 0; step < ExpertDecoder::k_steps_per_chunk; ++step) {
					typename ExpertDecoder::StepScale step_scale{};
					if constexpr (HasGroup16StepScale<ExpertDecoder>) {
						// Tier A NVFP4: load exact group-16 E4M3 scales for (row_top, row_bot) at this k16 step.
						constexpr model::Count groups_per_row = InCols / model::nvfp4_scale_group;
						constexpr model::Count scales_per_expert = static_cast<model::Count>(OutRows) * groups_per_row;
						auto const* const e4m3_scales = static_cast<unsigned char const*>(all_experts_scales) +
						                                static_cast<model::Count>(expert_id) * scales_per_expert;
						unsigned const k_group = k_iter * static_cast<unsigned>(ExpertDecoder::k_steps_per_chunk) +
						                         static_cast<unsigned>(step);
						step_scale = {
						    .row_top = {.bits = e4m3_scales[static_cast<model::Count>(row_top) * groups_per_row + k_group]},
						    .row_bottom = {.bits = e4m3_scales[static_cast<model::Count>(row_bot) * groups_per_row + k_group]},
						};
					}
					prims::AFragment const a_frag = ExpertDecoder::apply_step_scale(decoded.step[step], step_scale);

					// Reuse `a_frag` in registers across N-tile 0 and (if active) N-tile 1!
					unsigned const b_chunk = static_cast<unsigned>(step) * 2U + ((exec.lane / 8U) % 2U);
					{
						unsigned const b_row0 = exec.lane % 8U;
						int const swiz0 = ActTile64x64::offset(static_cast<int>(b_row0), static_cast<int>(b_chunk));
						prims::Matrices4 const m0 =
						    prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(stage.act_tile + swiz0));
						prims::BFragment const b0 = {.reg = {m0.reg[0], m0.reg[1]}};
						prims::mma(acc0, a_frag, b0);
					}
					if (nt_active == 2U) {
						unsigned const b_row1 = 8U + (exec.lane % 8U);
						int const swiz1 = ActTile64x64::offset(static_cast<int>(b_row1), static_cast<int>(b_chunk));
						prims::Matrices4 const m1 =
						    prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(stage.act_tile + swiz1));
						prims::BFragment const b1 = {.reg = {m1.reg[0], m1.reg[1]}};
						prims::mma(acc1, a_frag, b1);
					}
				}
				ring.drained(cur);
				cur = cur.next();
			}

			// Apply Tier A per-tensor `scale_2` or Tier B `128x128` block scale epilogue.
			if constexpr (HasTensorScale2Epilogue<ExpertDecoder>) {
				float const s2 = all_experts_scale2 != nullptr ? all_experts_scale2[expert_id] : 1.0F;
				acc0 = ExpertDecoder::apply_epilogue(acc0, {.scale_2 = s2});
				if (nt_active == 2U) {
					acc1 = ExpertDecoder::apply_epilogue(acc1, {.scale_2 = s2});
				}
			} else if constexpr (HasBlockScaleEpilogue<ExpertDecoder>) {
				constexpr model::Count s_rows = model::divide_up(OutRows, model::fp8_scale_block);
				constexpr model::Count s_cols = model::divide_up(InCols, model::fp8_scale_block);
				auto const* const blk_scales =
				    static_cast<float const*>(all_experts_scales) + static_cast<model::Count>(expert_id) * s_rows * s_cols;
				float const bs = blk_scales[(out_row_base / static_cast<unsigned>(model::fp8_scale_block)) * s_cols];
				acc0 = ExpertDecoder::apply_epilogue(acc0, {.block_scale = bs});
				if (nt_active == 2U) {
					acc1 = ExpertDecoder::apply_epilogue(acc1, {.block_scale = bs});
				}
			}

			unsigned const t = exec.lane % 4U;
			for (unsigned sub = 0U; sub < nt_active; ++sub) {
				prims::Accumulator const& a = sub == 0U ? acc0 : acc1;
				sh.out_scratch[cw][g][2U * t] = a.reg[0];
				sh.out_scratch[cw][g][2U * t + 1U] = a.reg[1];
				sh.out_scratch[cw][g + 8U][2U * t] = a.reg[2];
				sh.out_scratch[cw][g + 8U][2U * t + 1U] = a.reg[3];
				prims::sync_warp();

				unsigned const local_base = (nt_group + sub) * 8U;
				for (unsigned col_n = 0U; col_n < 8U; ++col_n) {
					unsigned const local_pair = local_base + col_n;
					if (local_pair < pair_count && exec.lane < 8U) {
						unsigned const r_pair = exec.lane * 2U;
						prims::Bf16x2 const packed =
						    prims::pack_bf16x2(sh.out_scratch[cw][r_pair][col_n], sh.out_scratch[cw][r_pair + 1U][col_n]);
						if constexpr (ScatterToSlotOut) {
							// Disjoint per-(row, top_k_slot) output: ZERO atomics, deterministic epilogue sum!
							MoeRoutePair const pr = pairs[pair_begin + local_pair];
							model::Count const dst_base =
							    (static_cast<model::Count>(pr.row) * model::top_k_experts + pr.top_k_slot) * OutRows + out_row_base +
							    model::Count{16} * cw;
							store_bf16x2_at(out_buf + dst_base, static_cast<model::Count>(exec.lane), packed, reused);
						} else {
							model::Count const dst_base =
							    static_cast<model::Count>(pair_begin + local_pair) * OutRows + out_row_base + model::Count{16} * cw;
							store_bf16x2_at(out_buf + dst_base, static_cast<model::Count>(exec.lane), packed, reused);
						}
					}
				}
				prims::sync_warp();
			}
		}
		exec.ring_cursor = cur;
		exec.sync_cta();
	}
}

/** Runs one complete MoE layer (router + deterministic CSR + unique-expert MoE + fused shared expert + NVLink4 push). */
template<prims::WeightTileDecoder ExpertDecoder, prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void run_moe_layer(MegaExec& exec, MegaParams const& params, unsigned layer, unsigned nvlink_slot,
                                                  unsigned nvlink_gen) {
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	MoeLayerWeights const& w = params.weights->moe[layer];
	auto const* const sub_in = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_sub_in);
	auto const* const topk = ws_ptr<RouterChoice>(params.workspace, mega_workspace.moe_router_topk);
	auto const* const csr_offsets = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_offsets);
	auto const* const active_experts = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_active_experts);
	unsigned const* const active_count_ptr = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_active_count);
	auto const* const csr_pairs = ws_ptr<MoeRoutePair>(params.workspace, mega_workspace.moe_csr_pairs);
	auto* const gate_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_gate_buf);
	auto* const up_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_up_buf);
	auto* const hidden_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_hidden_buf);
	auto* const shared_gate = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_shared_gate);
	auto* const shared_up = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_shared_up);
	auto* const shared_hidden = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_shared_hidden);
	auto* const shared_out = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_shared_out);
	auto* const slot_out = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.moe_slot_out);
	auto* const work_counter = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_work_counter);
	auto* const local_part = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.sublayer_local_partial) +
	                         static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;

	// Step 1: Router GEMV + deterministic top-8 softmax + renormalization.
	run_router_topk(exec, params, w);
	exec.sync_grid(params.workspace);

	// Step 2: Deterministic route-order Unique-Expert CSR grouping (zero atomics!).
	moe_group_unique_det(exec, params);
	unsigned const unique_count = *active_count_ptr;
	unsigned const total_pairs = csr_offsets[model::num_experts];

	// Step 3: Concurrent Shared Expert Gate/Up (CTAs 0..7) + Warp-Persistent Unique-Expert Gate/Up (CTAs 8..81).
	constexpr unsigned inter_row_tiles = static_cast<unsigned>(model::moe_inter_per_card / 64);
	static_assert(inter_row_tiles == 4U);

	if (exec.cta < inter_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::shared_inter_per_card), static_cast<unsigned>(model::hidden)>(
		    exec, sub_in, w.shared_gate_w, w.shared_gate_scales, shared_gate, params.active_rows, exec.cta, exec.cta + 1U);
	} else if (exec.cta < 2U * inter_row_tiles) {
		unsigned const rtile = exec.cta - inter_row_tiles;
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::shared_inter_per_card), static_cast<unsigned>(model::hidden)>(
		    exec, sub_in, w.shared_up_w, w.shared_up_scales, shared_up, params.active_rows, rtile, rtile + 1U);
	} else {
		unsigned const total_gate_up_units = unique_count * inter_row_tiles * 2U;
		struct ClaimShared {
			unsigned work_id;
		};
		for (;;) {
			if (exec.tid == 0U) {
				arena_as<ClaimShared>(*exec.smem).work_id = prims::fetch_add(work_counter, 1U);
			}
			exec.sync_cta();
			unsigned const wid = arena_as<ClaimShared>(*exec.smem).work_id;
			exec.sync_cta();
			if (wid >= total_gate_up_units) {
				break;
			}
			unsigned const u_idx = wid / (inter_row_tiles * 2U);
			unsigned const rem = wid % (inter_row_tiles * 2U);
			unsigned const is_up = rem / inter_row_tiles;
			unsigned const rtile = rem % inter_row_tiles;
			unsigned const e = active_experts[u_idx];
			unsigned const p_begin = csr_offsets[e];
			unsigned const p_count = csr_offsets[e + 1U] - p_begin;

			if (is_up == 0U) {
				expert_unique_tile_gemm<ExpertDecoder, static_cast<unsigned>(model::moe_inter_per_card),
				                        static_cast<unsigned>(model::hidden), false>(
				    exec, e, rtile, csr_pairs, p_begin, p_count, sub_in, true, w.expert_gate_w, w.expert_gate_scales,
				    w.expert_gate_scale2, gate_buf);
			} else {
				expert_unique_tile_gemm<ExpertDecoder, static_cast<unsigned>(model::moe_inter_per_card),
				                        static_cast<unsigned>(model::hidden), false>(
				    exec, e, rtile, csr_pairs, p_begin, p_count, sub_in, true, w.expert_up_w, w.expert_up_scales,
				    w.expert_up_scale2, up_buf);
			}
		}
	}
	exec.sync_grid(params.workspace);

	// Step 4: SwiGLU `fast_silu(gate) * up` for routed pairs and shared expert, and reset work counter for down_proj.
	if (exec.cta == 0U && exec.tid == 0U) {
		*work_counter = 0U;
	}
	for (unsigned pair_idx = exec.cta; pair_idx < total_pairs; pair_idx += static_cast<unsigned>(persistent_ctas)) {
		if (exec.tid < static_cast<unsigned>(model::moe_inter_per_card / 2)) {
			model::Count const base = static_cast<model::Count>(pair_idx) * model::moe_inter_per_card;
			prims::Bf16x2 const gp = load_bf16x2_at(gate_buf + base, exec.tid, reused);
			prims::Bf16x2 const up = load_bf16x2_at(up_buf + base, exec.tid, reused);
			float const h0 = prims::sfu::fast_silu(prims::widen_first(gp)) * prims::widen_first(up);
			float const h1 = prims::sfu::fast_silu(prims::widen_second(gp)) * prims::widen_second(up);
			store_bf16x2_at(hidden_buf + base, exec.tid, prims::pack_bf16x2(h0, h1), reused);
		}
	}
	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (exec.tid < static_cast<unsigned>(model::shared_inter_per_card / 2)) {
			model::Count const base = static_cast<model::Count>(row) * model::shared_inter_per_card;
			prims::Bf16x2 const gp = load_bf16x2_at(shared_gate + base, exec.tid, reused);
			prims::Bf16x2 const up = load_bf16x2_at(shared_up + base, exec.tid, reused);
			float const h0 = prims::sfu::fast_silu(prims::widen_first(gp)) * prims::widen_first(up);
			float const h1 = prims::sfu::fast_silu(prims::widen_second(gp)) * prims::widen_second(up);
			store_bf16x2_at(shared_hidden + base, exec.tid, prims::pack_bf16x2(h0, h1), reused);
		}
	}
	exec.sync_grid(params.workspace);

	// Step 5: Concurrent Shared Expert Down (CTAs 0..31) + Warp-Persistent Unique-Expert Down (CTAs 32..81).
	constexpr unsigned down_row_tiles = static_cast<unsigned>(model::hidden / 64);
	static_assert(down_row_tiles == 32U && down_row_tiles < persistent_ctas);

	if (exec.cta < down_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::hidden), static_cast<unsigned>(model::shared_inter_per_card)>(
		    exec, shared_hidden, w.shared_down_w, w.shared_down_scales, shared_out, params.active_rows, exec.cta, exec.cta + 1U);
	} else {
		unsigned const total_down_units = unique_count * down_row_tiles;
		struct ClaimShared {
			unsigned work_id;
		};
		for (;;) {
			if (exec.tid == 0U) {
				arena_as<ClaimShared>(*exec.smem).work_id = prims::fetch_add(work_counter, 1U);
			}
			exec.sync_cta();
			unsigned const wid = arena_as<ClaimShared>(*exec.smem).work_id;
			exec.sync_cta();
			if (wid >= total_down_units) {
				break;
			}
			unsigned const u_idx = wid / down_row_tiles;
			unsigned const rtile = wid % down_row_tiles;
			unsigned const e = active_experts[u_idx];
			unsigned const p_begin = csr_offsets[e];
			unsigned const p_count = csr_offsets[e + 1U] - p_begin;

			expert_unique_tile_gemm<ExpertDecoder, static_cast<unsigned>(model::hidden), static_cast<unsigned>(model::moe_inter_per_card),
			                        true>(exec, e, rtile, csr_pairs, p_begin, p_count, hidden_buf, false, w.expert_down_w,
			                              w.expert_down_scales, w.expert_down_scale2, slot_out);
		}
	}
	exec.sync_grid(params.workspace);

	// Step 6: Fused shared-expert scalar sigmoid gate + deterministic route-order sum (`k = 0..7`) + inline NVLink4 push!
	if (exec.cta < static_cast<unsigned>(nvlink_tiles)) {
		struct SharedGateSmem {
			float warp_scratch[8];
		};
		static_assert(sizeof(SharedGateSmem) <= sizeof(MegaShared::arena));
		SharedGateSmem& sh = arena_as<SharedGateSmem>(*exec.smem);

		unsigned const tile = exec.cta;
		auto* const peer_base = ws_ptr<prims::Bf16>(params.peer_workspace, mega_workspace.nvlink_peer_inbox) +
		                        static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;
		auto* const peer_flag = ws_ptr<unsigned>(params.peer_workspace, mega_workspace.nvlink_tile_flags) +
		                        (static_cast<model::Count>(nvlink_slot) * nvlink_tiles + tile) * (l2_line_bytes / sizeof(unsigned));
		auto const* const sg_chunks = aligned_ptr<prims::Chunk>(w.shared_gate_vec);

		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) {
				continue;
			}
			// Shared expert scalar gate `g_s = fast_sigmoid(w_shared_gate_vec . sub_in[row])`.
			auto const* const x_chunks = aligned_ptr<prims::Chunk>(sub_in + static_cast<model::Count>(row) * model::hidden);
			prims::Chunk const xc = prims::load(x_chunks + exec.tid, reused);
			prims::Chunk const sgc = prims::load_constant(sg_chunks + exec.tid, once);
			float g_part = 0.0F;
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const xp = {.bits = xc.word[p]};
				prims::Bf16x2 const sp = {.bits = sgc.word[p]};
				g_part = __builtin_fmaf(prims::widen_first(xp), prims::widen_first(sp), g_part);
				g_part = __builtin_fmaf(prims::widen_second(xp), prims::widen_second(sp), g_part);
			}
			float const g_s = prims::sfu::fast_sigmoid(exec.block_sum_f32(g_part, sh.warp_scratch));

			// Sum 256 tile columns across 32 x 16-byte chunks (first 32 threads own 1 chunk = 8 BF16 each, coalesced!).
			if (exec.tid < static_cast<unsigned>(nvlink_tile_bytes_m1 / sizeof(prims::Chunk))) {
				unsigned const c = exec.tid;
				model::Count const col_base = static_cast<model::Count>(tile) * nvlink_tile_cols + static_cast<model::Count>(c) * 8U;
				model::Count const row_tile_off = static_cast<model::Count>(row) * model::hidden + static_cast<model::Count>(tile) * nvlink_tile_cols;

				auto const* const sh_src =
				    aligned_ptr<prims::Chunk>(shared_out + static_cast<model::Count>(row) * model::hidden + col_base);
				prims::Chunk const sc = prims::load(sh_src, reused);
				float acc[8];
#pragma unroll
				for (model::Count p = 0; p < 4; ++p) {
					prims::Bf16x2 const sp = {.bits = sc.word[p]};
					acc[2 * p] = g_s * prims::widen_first(sp);
					acc[2 * p + 1] = g_s * prims::widen_second(sp);
				}

				// Deterministic route-order accumulation `k = 0..7` (zero arrival-order atomics!).
#pragma unroll
				for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
					float const wk = topk[static_cast<model::Count>(row) * model::top_k_experts + k].weight;
					auto const* const r_src = aligned_ptr<prims::Chunk>(
					    slot_out + (static_cast<model::Count>(row) * model::top_k_experts + k) * model::hidden + col_base);
					prims::Chunk const rc = prims::load(r_src, reused);
#pragma unroll
					for (model::Count p = 0; p < 4; ++p) {
						prims::Bf16x2 const rp = {.bits = rc.word[p]};
						acc[2 * p] = __builtin_fmaf(wk, prims::widen_first(rp), acc[2 * p]);
						acc[2 * p + 1] = __builtin_fmaf(wk, prims::widen_second(rp), acc[2 * p + 1]);
					}
				}

				prims::Chunk out_chunk{};
#pragma unroll
				for (model::Count p = 0; p < 4; ++p) {
					out_chunk.word[p] = prims::pack_bf16x2(acc[2 * p], acc[2 * p + 1]).bits;
				}
				auto* const local_tile_chunks = aligned_ptr<prims::Chunk>(local_part + row_tile_off);
				auto* const peer_tile_chunks = aligned_ptr<prims::Chunk>(peer_base + row_tile_off);
				prims::nvlink::PeerTilePush<static_cast<unsigned>(nvlink_tile_bytes_m1)> const pusher = {
				    .local_tile = local_tile_chunks,
				    .peer_tile = peer_tile_chunks,
				    .peer_flag = peer_flag,
				};
				pusher.store_chunk(c, out_chunk, reused);
			}
			exec.sync_cta();
		}

		// Publish single `st.release.sys.global.u32` monotonic generation sentinel for this 256-col tile.
		if (exec.tid == 0U) {
			prims::nvlink::PeerTilePush<static_cast<unsigned>(nvlink_tile_bytes_m1)> const sentinel = {
			    .local_tile = nullptr,
			    .peer_tile = nullptr,
			    .peer_flag = peer_flag,
			};
			sentinel.publish(nvlink_gen);
		}
	}
}

#endif

}
