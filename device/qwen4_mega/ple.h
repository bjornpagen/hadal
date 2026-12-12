// SPDX-License-Identifier: AGPL-3.0-only
//
// Layer-2 (`layer_idx == 1`) PLE / N-gram Engram organ for persistent megakernel:
// delegates staging unpack, K/Q norm + signed-sqrt gate + conv_in norm, and dilated causal conv1d to `device/qwen4/hc_ple.h`.
#pragma once

#include "qwen4/hc_ple.h"
#include "qwen4_mega/layout.h"

namespace engine::device::qwen4_mega::ple {

static_assert(model::ple_layer_idx == 1 && model::ple_num_heads == 16 && model::ple_head_dim == 128 &&
              model::ple_conv_k == 4 && model::ple_conv_dilation == 3 && model::ple_conv_state_len == 9 &&
              model::ple_num_heads * model::ple_head_dim == model::hidden);

#if defined(__CUDA_ARCH__)

/** Executes Layer-2 PLE Engram injection in-place on `hc_stream` before Layer 1's `attn_hyper_connection`. */
__attribute__((device, always_inline)) inline void run_ple_engram(MegaExec& exec, MegaParams const& params) {
	struct PleShared { float warp_scratch[32]; };
	auto const [once, reused] = qwen4::policies();

	if (params.ple_ready_flag != nullptr) {
		if (exec.cta == 0U && exec.tid == 0U) {
			prims::EpochReader<prims::Scope::System>{.flag = params.ple_ready_flag}.await(params.ple_ready_epoch, prims::remote_backoff);
		}
		exec.broadcast_from_cta0(params.workspace);
	}

	auto ws = [&] __attribute__((always_inline)) <class T>(model::Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto* const staging_bf16 = ws.template operator()<prims::Bf16>(mega_workspace.ple_staging);
	auto* const k_buf = ws.template operator()<prims::Bf16>(mega_workspace.ple_k_buf);
	auto* const v_buf = ws.template operator()<prims::Bf16>(mega_workspace.ple_v_buf);
	auto* const gv_buf = ws.template operator()<prims::Bf16>(mega_workspace.ple_gv);
	auto* const conv_in_buf = ws.template operator()<prims::Bf16>(mega_workspace.ple_conv_in_ring);
	auto* const h_stream = ws.template operator()<prims::Bf16>(mega_workspace.hc_stream);
	PleWeights const& w = params.weights->ple;

	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		qwen4::ple_unpack_row(params.ple_staging_host, staging_bf16 + static_cast<model::Count>(row) * model::hidden, row,
		                      params.ple_format, params.ple_weight_scale, exec.tid);
	}
	exec.sync_grid(params.workspace);

	constexpr unsigned key_row_tiles = static_cast<unsigned>(model::hc_hidden / 64), val_row_tiles = static_cast<unsigned>(model::hidden / 64);
	constexpr unsigned conv_ctas = static_cast<unsigned>(model::hc_hidden / static_cast<model::Count>(mega_threads));
	static_assert(key_row_tiles == 128U && val_row_tiles == 32U && conv_ctas == 32U && conv_ctas <= persistent_ctas);
	for (unsigned rtile = exec.cta; rtile < key_row_tiles; rtile += static_cast<unsigned>(persistent_ctas)) {
		warp_specialized_dense_gemm<GemmOutput::Linear, prims::Bf16Tile, static_cast<unsigned>(model::hc_hidden), static_cast<unsigned>(model::hidden)>(
		    exec, staging_bf16, w.w_key, nullptr, k_buf, params.active_rows, rtile);
	}
	if (exec.cta < val_row_tiles) {
		warp_specialized_dense_gemm<GemmOutput::Linear, prims::Bf16Tile, static_cast<unsigned>(model::hidden), static_cast<unsigned>(model::hidden)>(
		    exec, staging_bf16, w.w_val, nullptr, v_buf, params.active_rows, exec.cta);
	}
	exec.sync_grid(params.workspace);

	for (unsigned work = exec.cta; work < params.active_rows * static_cast<unsigned>(model::hc_count); work += static_cast<unsigned>(persistent_ctas)) {
		unsigned const row = work / static_cast<unsigned>(model::hc_count), lane_c = work % static_cast<unsigned>(model::hc_count);
		model::Count const lane_off = static_cast<model::Count>(row) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden;
		model::Count const w_off = static_cast<model::Count>(lane_c) * model::hidden;
		qwen4::ple_gate_and_conv_norm_lane(k_buf + lane_off, h_stream + lane_off, v_buf + static_cast<model::Count>(row) * model::hidden,
		                                   w.k_norm + w_off, w.q_norm + w_off, w.conv_norm + w_off, gv_buf + lane_off, nullptr,
		                                   conv_in_buf + lane_off, arena_as<PleShared>(*exec.smem).warp_scratch, exec.tid, exec);
	}
	exec.sync_grid(params.workspace);

	if (exec.cta < conv_ctas && exec.tid < static_cast<unsigned>(mega_threads / 2)) {
		unsigned const ch_pair = exec.cta * static_cast<unsigned>(mega_threads / 2) + exec.tid;
		float w0[model::ple_conv_k], w1[model::ple_conv_k];
#pragma unroll
		for (model::Count k = 0; k < model::ple_conv_k; ++k) {
			w0[k] = load_bf16_at(w.conv_weight, static_cast<model::Count>(2U * ch_pair) * model::ple_conv_k + k, once);
			w1[k] = load_bf16_at(w.conv_weight, static_cast<model::Count>(2U * ch_pair + 1U) * model::ple_conv_k + k, once);
		}
		unsigned const slot_mask = qwen4::active_slot_mask(params.active_row_mask, params.row_slots, params.active_rows);
		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) { continue; }
			model::Count const st_base = static_cast<model::Count>(slot) * model::ple_conv_state_len * model::hc_hidden;
			prims::Bf16x2 ring[model::ple_conv_state_len];
#pragma unroll
			for (model::Count s = 0; s < model::ple_conv_state_len; ++s) {
				ring[s] = load_bf16x2_at(params.ple_conv_states + st_base + s * model::hc_hidden, ch_pair, once);
			}
			for (unsigned row = 0U; row < params.active_rows; ++row) {
				// Essential guard: padded/inactive rows never advance the register conv ring.
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) { continue; }
				model::Count const ro = static_cast<model::Count>(row) * model::hc_hidden;
				prims::Bf16x2 const gv_p = load_bf16x2_at(gv_buf + ro, ch_pair, reused);
				store_bf16x2_at(h_stream + ro, ch_pair,
				                qwen4::ple_dilated_conv_pair_step(w0, w1, ring, load_bf16x2_at(conv_in_buf + ro, ch_pair, reused),
				                                                  prims::widen_first(gv_p), prims::widen_second(gv_p),
				                                                  load_bf16x2_at(h_stream + ro, ch_pair, reused)), reused);
			}
		}
	}
	exec.sync_grid(params.workspace);
}

#endif

}
