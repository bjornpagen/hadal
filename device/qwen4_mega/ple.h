// SPDX-License-Identifier: AGPL-3.0-only
//
// Layer-2 (`layer_idx == 1`) PLE / N-gram Engram organ: reads prefetched 16 x 128 BF16 or FP8 E4M3 rows from staging,
// projects `K = group_rmsnorm(W_key @ e)`, `V = W_val @ e`, `Q = group_rmsnorm(h)`, computes the signed-sqrt dot gate
// `g = sign(dot) * sqrt(max(|dot|, 1e-6))`, `gv = fast_sigmoid(g) * V`, and applies the dilated causal depthwise
// `conv1d(k=4, d=3, state_len=9)` + `fast_silu` with strict active-row masking so padded rows never mutate conv state.
#pragma once

#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/fp8_e4m3.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/order.h"
#include "prims/sfu.h"
#endif

namespace engine::device::qwen4_mega::ple {

static_assert(model::ple_layer_idx == 1 && model::ple_num_heads == 16 && model::ple_head_dim == 128);
static_assert(model::ple_conv_k == 4 && model::ple_conv_dilation == 3 && model::ple_conv_state_len == 9);
static_assert(model::ple_num_heads * model::ple_head_dim == model::hidden);

#if defined(__CUDA_ARCH__)

/** Executes Layer-2 PLE Engram injection in-place on `hc_stream` before Layer 1's `attn_hyper_connection`. */
__attribute__((device, always_inline)) inline void run_ple_engram(MegaExec& exec, MegaParams const& params) {
	struct PleShared {
		float warp_scratch[8];
	};
	static_assert(sizeof(PleShared) <= sizeof(MegaShared::arena));

	PleShared& sh = arena_as<PleShared>(*exec.smem);
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	// Step 0: Ensure async host-RAM PLE gather has landed before reading staging.
	if (params.ple_ready_flag != nullptr) {
		if (exec.cta == 0U && exec.tid == 0U) {
			prims::EpochReader<prims::Scope::System>{.flag = params.ple_ready_flag}.await(params.ple_ready_epoch, prims::remote_backoff);
		}
		exec.broadcast_from_cta0(params.workspace);
	}

	auto* const staging_bf16 = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.ple_staging);
	auto* const k_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.ple_k_buf);
	auto* const v_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.ple_v_buf);
	auto* const gv_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.ple_gv);
	auto* const conv_in_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_norm_scratch);
	auto* const h_stream = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_stream);
	PleWeights const& w = params.weights->ple;

	// Step 1: Unpack 16 x 128 BF16 or FP8 E4M3 PLE staging rows into BF16 workspace (`Eviction::First` on host read).
	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		model::Count const dst_row_off = static_cast<model::Count>(row) * model::hidden;
		if (params.ple_format == PleStorageFormat::Bf16) {
			auto const* const src_chunks =
			    aligned_ptr<prims::Chunk>(params.ple_staging_host) + static_cast<model::Count>(row) * (model::hidden / 8);
			auto* const dst_chunks = aligned_ptr<prims::Chunk>(staging_bf16 + dst_row_off);
			prims::Chunk const val = prims::load_constant(src_chunks + exec.tid, once);
			prims::store(dst_chunks + exec.tid, val, reused);
		} else {
			auto const* const src_words =
			    aligned_ptr<unsigned>(params.ple_staging_host) + static_cast<model::Count>(row) * (model::hidden / 4);
			for (unsigned w_idx = exec.tid; w_idx < static_cast<unsigned>(model::hidden / 4); w_idx += static_cast<unsigned>(mega_threads)) {
				unsigned const packed_fp8 = prims::load_word(src_words + w_idx, once);
				prims::E4m3DecodedPairs const decoded = prims::decode_e4m3_x4(packed_fp8);
				store_bf16x2_at(staging_bf16 + dst_row_off, model::Count{2} * w_idx, decoded.lo, reused);
				store_bf16x2_at(staging_bf16 + dst_row_off, model::Count{2} * w_idx + 1, decoded.hi, reused);
			}
		}
	}
	exec.sync_grid(params.workspace);

	// Step 2: Lossless BF16 projections K_raw = W_key @ e [8192 x 2048] and V = W_val @ e [2048 x 2048].
	constexpr unsigned key_row_tiles = static_cast<unsigned>(model::hc_hidden / 64);
	constexpr unsigned val_row_tiles = static_cast<unsigned>(model::hidden / 64);
	static_assert(key_row_tiles == 128U && val_row_tiles == 32U);
	for (unsigned rtile = exec.cta; rtile < key_row_tiles; rtile += static_cast<unsigned>(persistent_ctas)) {
		warp_specialized_dense_gemm<prims::Bf16Tile, static_cast<unsigned>(model::hc_hidden), static_cast<unsigned>(model::hidden)>(
		    exec, staging_bf16, w.w_key, nullptr, k_buf, params.active_rows, rtile, rtile + 1U);
	}
	if (exec.cta < val_row_tiles) {
		warp_specialized_dense_gemm<prims::Bf16Tile, static_cast<unsigned>(model::hidden), static_cast<unsigned>(model::hidden)>(
		    exec, staging_bf16, w.w_val, nullptr, v_buf, params.active_rows, exec.cta, exec.cta + 1U);
	}
	exec.sync_grid(params.workspace);

	// Step 3: Per-lane group RMSNorm of K and Q (= h), signed-sqrt dot gate, gv = sigmoid(g) * V, and conv_in norm.
	constexpr float inv_hidden = 1.0F / static_cast<float>(model::hidden);
	constexpr float inv_sqrt_hidden = 0.02209708691207961F; // 1 / sqrt(2048)
	constexpr float gate_eps = 1e-6F;
	unsigned const total_lanes = params.active_rows * static_cast<unsigned>(model::hc_count);

	for (unsigned work = exec.cta; work < total_lanes; work += static_cast<unsigned>(persistent_ctas)) {
		unsigned const row = work / static_cast<unsigned>(model::hc_count);
		unsigned const lane_c = work % static_cast<unsigned>(model::hc_count);
		model::Count const lane_off =
		    static_cast<model::Count>(row) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden;
		model::Count const w_off = static_cast<model::Count>(lane_c) * model::hidden;

		auto const* const k_chunks = aligned_ptr<prims::Chunk>(k_buf + lane_off);
		auto const* const h_chunks = aligned_ptr<prims::Chunk>(h_stream + lane_off);
		auto const* const v_chunks = aligned_ptr<prims::Chunk>(v_buf + static_cast<model::Count>(row) * model::hidden);
		auto const* const wk_chunks = aligned_ptr<prims::Chunk>(w.k_norm + w_off);
		auto const* const wq_chunks = aligned_ptr<prims::Chunk>(w.q_norm + w_off);
		auto const* const wc_chunks = aligned_ptr<prims::Chunk>(w.conv_norm + w_off);

		prims::Chunk const kc = prims::load(k_chunks + exec.tid, reused);
		prims::Chunk const hc = prims::load(h_chunks + exec.tid, reused);
		prims::Chunk const vc = prims::load(v_chunks + exec.tid, reused);
		prims::Chunk const wkc = prims::load_constant(wk_chunks + exec.tid, once);
		prims::Chunk const wqc = prims::load_constant(wq_chunks + exec.tid, once);
		prims::Chunk const wcc = prims::load_constant(wc_chunks + exec.tid, once);

		float k_val[8];
		float q_val[8];
		float k_sq = 0.0F;
		float q_sq = 0.0F;
#pragma unroll
		for (model::Count p = 0; p < 4; ++p) {
			prims::Bf16x2 const kp = {.bits = kc.word[p]};
			prims::Bf16x2 const hp = {.bits = hc.word[p]};
			k_val[2 * p] = prims::widen_first(kp);
			k_val[2 * p + 1] = prims::widen_second(kp);
			q_val[2 * p] = prims::widen_first(hp);
			q_val[2 * p + 1] = prims::widen_second(hp);
			k_sq = __builtin_fmaf(k_val[2 * p], k_val[2 * p], k_sq);
			k_sq = __builtin_fmaf(k_val[2 * p + 1], k_val[2 * p + 1], k_sq);
			q_sq = __builtin_fmaf(q_val[2 * p], q_val[2 * p], q_sq);
			q_sq = __builtin_fmaf(q_val[2 * p + 1], q_val[2 * p + 1], q_sq);
		}
		float const k_inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(exec.block_sum_f32(k_sq, sh.warp_scratch), inv_hidden, model::rms_eps));
		float const q_inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(exec.block_sum_f32(q_sq, sh.warp_scratch), inv_hidden, model::rms_eps));

		float dot_part = 0.0F;
#pragma unroll
		for (model::Count p = 0; p < 4; ++p) {
			prims::Bf16x2 const wkp = {.bits = wkc.word[p]};
			prims::Bf16x2 const wqp = {.bits = wqc.word[p]};
			float const kn0 = k_val[2 * p] * k_inv_rms * (1.0F + prims::widen_first(wkp));
			float const kn1 = k_val[2 * p + 1] * k_inv_rms * (1.0F + prims::widen_second(wkp));
			float const qn0 = q_val[2 * p] * q_inv_rms * (1.0F + prims::widen_first(wqp));
			float const qn1 = q_val[2 * p + 1] * q_inv_rms * (1.0F + prims::widen_second(wqp));
			dot_part = __builtin_fmaf(kn0, qn0, dot_part);
			dot_part = __builtin_fmaf(kn1, qn1, dot_part);
		}
		float const dot_scaled = exec.block_sum_f32(dot_part, sh.warp_scratch) * inv_sqrt_hidden;
		float const abs_dot = dot_scaled < 0.0F ? -dot_scaled : dot_scaled;
		float const clamped = abs_dot > gate_eps ? abs_dot : gate_eps;
		float const sign_dot = dot_scaled > 0.0F ? 1.0F : (dot_scaled < 0.0F ? -1.0F : 0.0F);
		float const g_c = sign_dot * (clamped * prims::sfu::rsqrt_approx(clamped));
		float const sig_g = prims::sfu::fast_sigmoid(g_c);

		float gv_val[8];
		float gv_sq = 0.0F;
		prims::Chunk gv_store{};
#pragma unroll
		for (model::Count p = 0; p < 4; ++p) {
			prims::Bf16x2 const vp = {.bits = vc.word[p]};
			gv_val[2 * p] = sig_g * prims::widen_first(vp);
			gv_val[2 * p + 1] = sig_g * prims::widen_second(vp);
			gv_store.word[p] = prims::pack_bf16x2(gv_val[2 * p], gv_val[2 * p + 1]).bits;
			gv_sq = __builtin_fmaf(gv_val[2 * p], gv_val[2 * p], gv_sq);
			gv_sq = __builtin_fmaf(gv_val[2 * p + 1], gv_val[2 * p + 1], gv_sq);
		}
		auto* const gv_chunks = aligned_ptr<prims::Chunk>(gv_buf + lane_off);
		prims::store(gv_chunks + exec.tid, gv_store, reused);

		float const gv_inv_rms =
		    prims::sfu::rsqrt_approx(__builtin_fmaf(exec.block_sum_f32(gv_sq, sh.warp_scratch), inv_hidden, model::rms_eps));
		prims::Chunk conv_in_store{};
#pragma unroll
		for (model::Count p = 0; p < 4; ++p) {
			prims::Bf16x2 const wcp = {.bits = wcc.word[p]};
			float const cn0 = gv_val[2 * p] * gv_inv_rms * (1.0F + prims::widen_first(wcp));
			float const cn1 = gv_val[2 * p + 1] * gv_inv_rms * (1.0F + prims::widen_second(wcp));
			conv_in_store.word[p] = prims::pack_bf16x2(cn0, cn1).bits;
		}
		auto* const cin_chunks = aligned_ptr<prims::Chunk>(conv_in_buf + lane_off);
		prims::store(cin_chunks + exec.tid, conv_in_store, reused);
	}
	exec.sync_grid(params.workspace);

	// Step 4: Dilated causal depthwise conv1d (k=4, d=3, state_len=9) + fast_silu + residual `h += gv + conv_out`.
	// 32 CTAs x 256 threads = 8192 channels (one channel per thread, zero inter-CTA sync inside causal rollout).
	constexpr unsigned conv_ctas = static_cast<unsigned>(model::hc_hidden / static_cast<model::Count>(mega_threads));
	static_assert(conv_ctas == 32U && conv_ctas <= persistent_ctas);
	if (exec.cta < conv_ctas) {
		// Each thread processes a pair of adjacent channels (2*ch, 2*ch+1) so BF16x2 global stores are 32-bit aligned.
		if (exec.tid < static_cast<unsigned>(mega_threads / 2)) {
			unsigned const ch_pair = exec.cta * static_cast<unsigned>(mega_threads / 2) + exec.tid;
			unsigned const ch0 = 2U * ch_pair;
			unsigned const ch1 = ch0 + 1U;

			// Load 4 depthwise kernel taps for channels ch0 and ch1 with Eviction::First.
			float w0_t0 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::ple_conv_k + 0U, once);
			float w0_t1 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::ple_conv_k + 1U, once);
			float w0_t2 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::ple_conv_k + 2U, once);
			float w0_t3 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::ple_conv_k + 3U, once);
			float w1_t0 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::ple_conv_k + 0U, once);
			float w1_t1 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::ple_conv_k + 1U, once);
			float w1_t2 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::ple_conv_k + 2U, once);
			float w1_t3 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::ple_conv_k + 3U, once);

			for (unsigned row = 0U; row < params.active_rows; ++row) {
				// Essential guard: padded/inactive rows never mutate PLE conv state and emit zero contribution.
				if (!row_is_active(params.active_row_mask, row)) {
					continue;
				}
				unsigned const slot = params.row_slots[row];
				model::Count const slot_state_base = static_cast<model::Count>(slot) * model::ple_conv_state_len * model::hc_hidden;
				model::Count const pair_off = static_cast<model::Count>(ch_pair);
				prims::Bf16x2 const x_pair = load_bf16x2_at(conv_in_buf + static_cast<model::Count>(row) * model::hc_hidden, pair_off, reused);
				float const x0 = prims::widen_first(x_pair);
				float const x1 = prims::widen_second(x_pair);

				// Dilated taps at lags 9 (state[0]), 6 (state[3]), 3 (state[6]), and 0 (x).
				prims::Bf16x2 const st0 = load_bf16x2_at(params.ple_conv_states + slot_state_base + 0 * model::hc_hidden, pair_off, once);
				prims::Bf16x2 const st3 = load_bf16x2_at(params.ple_conv_states + slot_state_base + 3 * model::hc_hidden, pair_off, once);
				prims::Bf16x2 const st6 = load_bf16x2_at(params.ple_conv_states + slot_state_base + 6 * model::hc_hidden, pair_off, once);

				float acc0 = __builtin_fmaf(w0_t0, prims::widen_first(st0), 0.0F);
				acc0 = __builtin_fmaf(w0_t1, prims::widen_first(st3), acc0);
				acc0 = __builtin_fmaf(w0_t2, prims::widen_first(st6), acc0);
				acc0 = __builtin_fmaf(w0_t3, x0, acc0);

				float acc1 = __builtin_fmaf(w1_t0, prims::widen_second(st0), 0.0F);
				acc1 = __builtin_fmaf(w1_t1, prims::widen_second(st3), acc1);
				acc1 = __builtin_fmaf(w1_t2, prims::widen_second(st6), acc1);
				acc1 = __builtin_fmaf(w1_t3, x1, acc1);

				// Shift 9-element ring left by 1 and append x at state[8] (only when plain decode; speculative
				// verify updates only on accepted rows via active_row_mask or host prefix-state restore).
#pragma unroll
				for (model::Count s = 0; s + 1 < model::ple_conv_state_len; ++s) {
					prims::Bf16x2 const next_s =
					    load_bf16x2_at(params.ple_conv_states + slot_state_base + (s + 1) * model::hc_hidden, pair_off, once);
					store_bf16x2_at(params.ple_conv_states + slot_state_base + s * model::hc_hidden, pair_off, next_s, reused);
				}
				store_bf16x2_at(params.ple_conv_states + slot_state_base + (model::ple_conv_state_len - 1) * model::hc_hidden, pair_off,
				                x_pair, reused);

				float const co0 = prims::sfu::fast_silu(acc0);
				float const co1 = prims::sfu::fast_silu(acc1);

				model::Count const row_off = static_cast<model::Count>(row) * model::hc_hidden;
				prims::Bf16x2 const gv_p = load_bf16x2_at(gv_buf + row_off, pair_off, reused);
				prims::Bf16x2 const h_p = load_bf16x2_at(h_stream + row_off, pair_off, reused);
				float const out0 = prims::widen_first(h_p) + prims::widen_first(gv_p) + co0;
				float const out1 = prims::widen_second(h_p) + prims::widen_second(gv_p) + co1;
				store_bf16x2_at(h_stream + row_off, pair_off, prims::pack_bf16x2(out0, out1), reused);
			}
		}
	}
	exec.sync_grid(params.workspace);
}

#endif

}
