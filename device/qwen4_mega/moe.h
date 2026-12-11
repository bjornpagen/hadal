// SPDX-License-Identifier: AGPL-3.0-only
//
// Mixture-of-Experts organ for persistent megakernel:
// delegates unique-expert GEMM to `mega_tile_gemm_step`, expert slicing to `qwen4/mma_gemm.h`, top-8 softmax and
// combine to `qwen4/moe_ops.h`, and SwiGLU to `qwen4/norm_rope.h`.
#pragma once

#include "qwen4/mma_gemm.h"
#include "qwen4/moe_ops.h"
#include "qwen4/norm_rope.h"
#include "qwen4_mega/layout.h"

namespace engine::device::qwen4_mega::moe {

static_assert(model::num_experts == 256 && model::top_k_experts == 8 && model::moe_inter_per_card == 256 &&
              model::shared_inter_per_card == 256);

enum class MoeInputMode : unsigned char { TokenRow = 0, PairIndex = 1 };
enum class MoeOutputMode : unsigned char { CompactPair = 0, ScatterSlot = 1 };

#if defined(__CUDA_ARCH__)

/** Router MMA GEMV (2048 -> 256 canonical `Bf16Mma`) + deterministic top-8 softmax + renormalization. */
__attribute__((device, always_inline)) inline void run_router_topk(MegaExec& exec, MegaParams const& params, MoeLayerWeights const& w) {
	struct RouterShared {
		alignas(128) prims::Bf16 x_bf16[model::hidden];
		float logits[model::num_experts];
	};
	auto& sh = arena_as<RouterShared>(*exec.smem);
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto const* const sub_in = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_sub_in);
	auto* const topk_out = ws_ptr<RouterChoice>(params.workspace, mega_workspace.moe_router_topk);

	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (!row_is_active(params.active_row_mask, row)) { continue; }
		aligned_ptr<prims::Chunk>(sh.x_bf16)[exec.tid] =
		    prims::load(aligned_ptr<prims::Chunk>(sub_in + static_cast<model::Count>(row) * model::hidden) + exec.tid, reused);
		exec.sync_cta();
		for (unsigned pass = 0U; pass < 2U; ++pass) {
			unsigned const rt16 = exec.warp * 2U + pass;
			qwen4::emit_m16_vec(qwen4::matvec_m16_tile<prims::Bf16Tile, static_cast<unsigned>(model::hidden)>(
			                        w.router_weight, nullptr, 1.0F, sh.x_bf16, rt16, exec.lane),
			                    exec.lane, [&] __attribute__((always_inline)) (unsigned r, float v) { sh.logits[rt16 * 16U + r] = v; });
		}
		exec.sync_cta();
		if (exec.warp == 0U) {
			qwen4::moe_router_top8_softmax_warp(sh.logits, exec.lane,
			                                    [&] __attribute__((always_inline)) (unsigned k, unsigned expert_id, float weight) {
				                                    topk_out[static_cast<model::Count>(row) * model::top_k_experts + k] = {
				                                        .expert_id = expert_id, .weight = weight};
			                                    });
		}
		exec.sync_cta();
	}
}

/** Deterministic route-order Unique-Expert CSR grouping (`moe_group_unique_det`, zero atomics). */
__attribute__((device, always_inline)) inline void moe_group_unique_det(MegaExec& exec, MegaParams const& params) {
	if (exec.cta == 0U) {
		struct CsrShared {
			unsigned count[model::num_experts], active_flag[model::num_experts], warp_cnt[8], warp_act[8];
		};
		auto& sh = arena_as<CsrShared>(*exec.smem);
		auto const* const topk = ws_ptr<RouterChoice>(params.workspace, mega_workspace.moe_router_topk);
		auto* const csr_offsets = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_offsets);
		auto* const active_experts = ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_active_experts);
		auto* const csr_pairs = ws_ptr<MoeRoutePair>(params.workspace, mega_workspace.moe_csr_pairs);

		unsigned const e = exec.tid;
		unsigned cnt = 0U;
		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) { continue; }
#pragma unroll
			for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
				cnt += topk[static_cast<model::Count>(row) * model::top_k_experts + k].expert_id == e ? 1U : 0U;
			}
		}
		sh.count[e] = cnt;
		sh.active_flag[e] = cnt > 0U ? 1U : 0U;
		exec.sync_cta();

		unsigned const w_cnt = prims::warp_sum(cnt), w_act = prims::warp_sum(sh.active_flag[e]);
		if (exec.lane == 0U) {
			sh.warp_cnt[exec.warp] = w_cnt;
			sh.warp_act[exec.warp] = w_act;
		}
		exec.sync_cta();

		unsigned off_before = 0U, act_before = 0U;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) {
			if (w < exec.warp) { off_before += sh.warp_cnt[w]; act_before += sh.warp_act[w]; }
		}
		for (unsigned l = 0U; l < exec.lane; ++l) {
			off_before += sh.count[exec.warp * 32U + l];
			act_before += sh.active_flag[exec.warp * 32U + l];
		}

		csr_offsets[e] = off_before;
		if (cnt > 0U) {
			active_experts[act_before] = e;
			unsigned cursor = off_before;
			for (unsigned row = 0U; row < params.active_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row)) { continue; }
#pragma unroll
				for (unsigned k = 0U; k < static_cast<unsigned>(model::top_k_experts); ++k) {
					RouterChoice const choice = topk[static_cast<model::Count>(row) * model::top_k_experts + k];
					if (choice.expert_id == e) {
						csr_pairs[cursor++] = {.row = static_cast<unsigned short>(row),
						                       .top_k_slot = static_cast<unsigned short>(k),
						                       .weight = choice.weight};
					}
				}
			}
		}
		if (e == static_cast<unsigned>(model::num_experts - 1)) {
			csr_offsets[model::num_experts] = off_before + cnt;
			*ws_ptr<unsigned>(params.workspace, mega_workspace.moe_csr_active_count) = act_before + (cnt > 0U ? 1U : 0U);
			*ws_ptr<unsigned>(params.workspace, mega_workspace.moe_work_counter) = 0U;
		}
	}
	exec.broadcast_from_cta0(params.workspace);
}

/** Warp-specialized unique-expert GEMM delegating to `mega_tile_gemm_step` with 2-subtile activation reuse. */
template<prims::WeightTileDecoder ExpertDecoder, unsigned OutRows, unsigned InCols, MoeInputMode InMode, MoeOutputMode OutMode>
__attribute__((device, always_inline)) inline void
expert_unique_tile_gemm(MegaExec& exec, unsigned expert_id, unsigned rtile, MoeRoutePair const* pairs, unsigned pair_begin,
                        unsigned pair_count, prims::Bf16 const* input_buf, prims::Chunk const* all_experts_w,
                        void const* all_experts_scales, float const* all_experts_scale2, prims::Bf16* out_buf) {
	using GemmShared = MegaGemmShared<ActTile64x64, prims::HasGroup16StepScale<ExpertDecoder> ? qwen4::StepScaleLayout::Present
	                                                                                         : qwen4::StepScaleLayout::Absent>;
	auto& sh = arena_as<GemmShared>(*exec.smem);
	qwen4::ExpertWeightSlice const exp =
	    qwen4::select_expert_weights<ExpertDecoder, OutRows, InCols>(all_experts_w, all_experts_scales, all_experts_scale2, expert_id);
	unsigned const out_row_base = rtile * 64U;
	unsigned const n_tiles = (pair_count + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);
	for (unsigned nt_group = 0U; nt_group < n_tiles; nt_group += 2U) {
		unsigned const nt_active = (nt_group + 2U <= n_tiles) ? 2U : 1U;
		mega_tile_gemm_step<ExpertDecoder, OutRows, InCols, ActTile64x64, 2U>(
		    exec, sh, rtile, nt_group, nt_active, pair_count, input_buf, exp.w, exp.scales, exp.scale2,
		    [&] __attribute__((always_inline)) (unsigned clamped) -> unsigned {
			    return InMode == MoeInputMode::TokenRow ? static_cast<unsigned>(pairs[pair_begin + clamped].row) : (pair_begin + clamped);
		    },
		    [&] __attribute__((always_inline)) (unsigned cw, prims::Accumulator acc0, prims::Accumulator acc1) {
			    auto dst_off = [&] __attribute__((always_inline)) (unsigned local_pair) -> model::Count {
				    if constexpr (OutMode == MoeOutputMode::ScatterSlot) {
					    MoeRoutePair const pr = pairs[pair_begin + local_pair];
					    return (static_cast<model::Count>(pr.row) * model::top_k_experts + pr.top_k_slot) * OutRows + out_row_base + model::Count{16} * cw;
				    }
				    return static_cast<model::Count>(pair_begin + local_pair) * OutRows + out_row_base + model::Count{16} * cw;
			    };
			    scatter_gemm_tile(sh.scratch, cw, acc0, exec.lane, nt_group * 8U, pair_count, out_buf, dst_off);
			    if (nt_active == 2U) {
				    scatter_gemm_tile(sh.scratch, cw, acc1, exec.lane, (nt_group + 1U) * 8U, pair_count, out_buf, dst_off);
			    }
		    });
	}
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto claim_work_unit(MegaExec& exec, unsigned* counter) -> unsigned {
	struct ClaimShared { unsigned work_id; };
	if (exec.tid == 0U) { arena_as<ClaimShared>(*exec.smem).work_id = prims::fetch_add(counter, 1U); }
	exec.sync_cta();
	unsigned const wid = arena_as<ClaimShared>(*exec.smem).work_id;
	exec.sync_cta();
	return wid;
}

/** Runs one complete MoE layer (router + CSR + unique-expert MoE + shared expert + inline NVLink4 push). */
template<prims::WeightTileDecoder ExpertDecoder, prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void run_moe_layer(MegaExec& exec, MegaParams const& params, unsigned layer,
                                                                 unsigned nvlink_slot, unsigned nvlink_gen) {
	auto const [once, reused] = qwen4::policies();
	MoeLayerWeights const& w = params.weights->moe[layer];
	auto ws = [&] __attribute__((always_inline)) <class T>(model::Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto const* const sub_in = ws.template operator()<prims::Bf16>(mega_workspace.hc_sub_in);
	auto const* const csr_offsets = ws.template operator()<unsigned>(mega_workspace.moe_csr_offsets);
	auto const* const active_experts = ws.template operator()<unsigned>(mega_workspace.moe_csr_active_experts);
	auto const* const csr_pairs = ws.template operator()<MoeRoutePair>(mega_workspace.moe_csr_pairs);
	auto* const gate_buf = ws.template operator()<prims::Bf16>(mega_workspace.moe_gate_buf);
	auto* const up_buf = ws.template operator()<prims::Bf16>(mega_workspace.moe_up_buf);
	auto* const hidden_buf = ws.template operator()<prims::Bf16>(mega_workspace.moe_hidden_buf);
	auto* const shared_gate = ws.template operator()<prims::Bf16>(mega_workspace.moe_shared_gate);
	auto* const shared_up = ws.template operator()<prims::Bf16>(mega_workspace.moe_shared_up);
	auto* const shared_hidden = ws.template operator()<prims::Bf16>(mega_workspace.moe_shared_hidden);
	auto* const shared_out = ws.template operator()<prims::Bf16>(mega_workspace.moe_shared_out);
	auto* const slot_out = ws.template operator()<prims::Bf16>(mega_workspace.moe_slot_out);
	auto* const work_counter = ws.template operator()<unsigned>(mega_workspace.moe_work_counter);

	run_router_topk(exec, params, w);
	exec.sync_grid(params.workspace);
	moe_group_unique_det(exec, params);
	unsigned const unique_count = *ws.template operator()<unsigned>(mega_workspace.moe_csr_active_count);
	unsigned const total_pairs = csr_offsets[model::num_experts];

	constexpr unsigned inter_row_tiles = static_cast<unsigned>(model::moe_inter_per_card / 64), down_row_tiles = static_cast<unsigned>(model::hidden / 64);
	static_assert(inter_row_tiles == 4U && down_row_tiles == 32U && down_row_tiles < persistent_ctas);

	if (exec.cta < 2U * inter_row_tiles) {
		unsigned const rtile = exec.cta % inter_row_tiles;
		bool const is_up = exec.cta >= inter_row_tiles;
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::shared_inter_per_card), static_cast<unsigned>(model::hidden)>(
		    exec, sub_in, is_up ? w.shared_up_w : w.shared_gate_w, is_up ? w.shared_up_scales : w.shared_gate_scales,
		    is_up ? shared_up : shared_gate, params.active_rows, rtile, rtile + 1U);
	} else {
		unsigned const total_units = unique_count * inter_row_tiles * 2U;
		for (unsigned wid = claim_work_unit(exec, work_counter); wid < total_units; wid = claim_work_unit(exec, work_counter)) {
			unsigned const e = active_experts[wid / (inter_row_tiles * 2U)], rem = wid % (inter_row_tiles * 2U), p_begin = csr_offsets[e];
			bool const is_up = (rem / inter_row_tiles) != 0U;
			expert_unique_tile_gemm<ExpertDecoder, static_cast<unsigned>(model::moe_inter_per_card), static_cast<unsigned>(model::hidden),
			                        MoeInputMode::TokenRow, MoeOutputMode::CompactPair>(
			    exec, e, rem % inter_row_tiles, csr_pairs, p_begin, csr_offsets[e + 1U] - p_begin, sub_in,
			    is_up ? w.expert_up_w : w.expert_gate_w, is_up ? w.expert_up_scales : w.expert_gate_scales,
			    is_up ? w.expert_up_scale2 : w.expert_gate_scale2, is_up ? up_buf : gate_buf);
		}
	}
	exec.sync_grid(params.workspace);

	if (exec.cta == 0U && exec.tid == 0U) { *work_counter = 0U; }
	model::Count const g_tid = static_cast<model::Count>(exec.cta) * static_cast<model::Count>(mega_threads) + exec.tid;
	model::Count const g_stride = persistent_ctas * static_cast<model::Count>(mega_threads);
	qwen4::swiglu_range(gate_buf, up_buf, hidden_buf, static_cast<model::Count>(total_pairs) * (model::moe_inter_per_card / 8), g_tid, g_stride);
	qwen4::swiglu_range(shared_gate, shared_up, shared_hidden, static_cast<model::Count>(params.active_rows) * (model::shared_inter_per_card / 8), g_tid, g_stride);
	// Precompute shared-expert scalar sigmoid gate once per active row in unused L2 bytes [32..63] of moe_csr_active_count.
	auto* const shared_gate_scalars = ws.template operator()<float>(mega_workspace.moe_csr_active_count) + 8U;
	if (exec.cta < params.active_rows && row_is_active(params.active_row_mask, exec.cta)) {
		struct SharedGateSmem { float warp_scratch[8]; };
		auto& sh = arena_as<SharedGateSmem>(*exec.smem);
		prims::Chunk const sgc = prims::load_constant(aligned_ptr<prims::Chunk>(w.shared_gate_vec) + exec.tid, once);
		prims::Chunk const xc = prims::load(aligned_ptr<prims::Chunk>(sub_in + static_cast<model::Count>(exec.cta) * model::hidden) + exec.tid, reused);
		float const g_s = prims::sfu::fast_sigmoid(exec.block_sum_f32(qwen4::fma_chunk_dot(xc, sgc, 0.0F), sh.warp_scratch));
		if (exec.tid == 0U) { shared_gate_scalars[exec.cta] = g_s; }
	}
	exec.sync_grid(params.workspace);

	if (exec.cta < down_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::hidden), static_cast<unsigned>(model::shared_inter_per_card)>(
		    exec, shared_hidden, w.shared_down_w, w.shared_down_scales, shared_out, params.active_rows, exec.cta, exec.cta + 1U);
	} else {
		unsigned const total_units = unique_count * down_row_tiles;
		for (unsigned wid = claim_work_unit(exec, work_counter); wid < total_units; wid = claim_work_unit(exec, work_counter)) {
			unsigned const e = active_experts[wid / down_row_tiles], p_begin = csr_offsets[e];
			expert_unique_tile_gemm<ExpertDecoder, static_cast<unsigned>(model::hidden), static_cast<unsigned>(model::moe_inter_per_card),
			                        MoeInputMode::PairIndex, MoeOutputMode::ScatterSlot>(
			    exec, e, wid % down_row_tiles, csr_pairs, p_begin, csr_offsets[e + 1U] - p_begin, hidden_buf, w.expert_down_w,
			    w.expert_down_scales, w.expert_down_scale2, slot_out);
		}
	}
	exec.sync_grid(params.workspace);

	if (exec.cta < static_cast<unsigned>(nvlink_tiles) && exec.warp == 0U) {
		unsigned const tile = exec.cta;
		model::Count const slot_off = static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;
		auto const* const topk = ws.template operator()<RouterChoice>(mega_workspace.moe_router_topk);
		auto* const local_part = ws.template operator()<prims::Bf16>(mega_workspace.sublayer_local_partial) + slot_off;
		auto* const peer_base = ws_ptr<prims::Bf16>(params.peer_workspace, mega_workspace.nvlink_peer_inbox) + slot_off;
		auto* const peer_flag = ws_ptr<unsigned>(params.peer_workspace, mega_workspace.nvlink_tile_flags) +
		                        (static_cast<model::Count>(nvlink_slot) * nvlink_tiles + tile) * (l2_line_bytes / sizeof(unsigned));
		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) { continue; }
			float const g_s = shared_gate_scalars[row];
			model::Count const col_base = static_cast<model::Count>(tile) * nvlink_tile_cols + static_cast<model::Count>(exec.lane) * 8U;
			model::Count const row_tile_off = static_cast<model::Count>(row) * model::hidden + static_cast<model::Count>(tile) * nvlink_tile_cols;
			prims::Chunk const combined = qwen4::moe_combine_chunk(
			    prims::load(aligned_ptr<prims::Chunk>(shared_out + static_cast<model::Count>(row) * model::hidden + col_base), reused), g_s,
			    [&] __attribute__((always_inline)) (unsigned k) -> float { return topk[static_cast<model::Count>(row) * model::top_k_experts + k].weight; },
			    [&] __attribute__((always_inline)) (unsigned k) -> prims::Chunk {
				    return prims::load(aligned_ptr<prims::Chunk>(slot_out + (static_cast<model::Count>(row) * model::top_k_experts + k) * model::hidden + col_base), reused);
			    });
			prims::nvlink::PeerTilePush<static_cast<unsigned>(nvlink_tile_bytes_m1)>{
			    .local_tile = aligned_ptr<prims::Chunk>(local_part + row_tile_off),
			    .peer_tile = aligned_ptr<prims::Chunk>(peer_base + row_tile_off),
			    .peer_flag = peer_flag}
			    .store_local_and_peer_chunk(exec.lane, combined, reused);
		}
		prims::sync_warp();
		if (exec.lane == 0U) {
			[[maybe_unused]] prims::PeerDrained const sent = prims::nvlink::publish_ready(peer_flag, nvlink_gen);
			auto* const local_ready_flag = ws.template operator()<unsigned long long>(mega_workspace.local_tile_ready_flags) +
			                               (static_cast<model::Count>(nvlink_slot) * nvlink_tiles + tile) * (l2_line_bytes / sizeof(unsigned long long));
			prims::EpochWriter<prims::Scope::Gpu>{.flag = local_ready_flag}.publish(nvlink_gen);
		}
	}
}

#endif

}
