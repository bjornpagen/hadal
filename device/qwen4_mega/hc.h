// SPDX-License-Identifier: AGPL-3.0-only
//
// 4-lane Hyper-Connection organ for Qwen4-35B-A3B:
// - Pre-Block Mix (`group_rmsnorm` with `(1+w)` centering and `eps=1e-6`, `W_down/4 + fast_silu`, `W_up + fast_sigmoid`,
//   lane-mean `sub_in`, DFlash2 `mix` tap capture at layers {19,23,27,31,35}, `inj[0..3] = 2 * fast_sigmoid(W_inj @ hn / 4)`).
// - Fused Post-Block Inject (`h[c] += inj[c] * (local + peer)`) + Next HC Group-RMSNorm in one register pass right after
//   NVLink4 tile sentinel arrival, overlapped with 1,500 ns staggered L2 prefetch on spare CTAs.
// - Final `hyper_connection_mixer` (`use_combine = false`, zero extra final RMSNorm) producing `h_final[2048]`.
#pragma once

#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/nvlink.h"
#include "prims/reduce.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/sync.h"
#endif

namespace engine::device::qwen4_mega::hc {

static_assert(model::rms_norm_scale == model::NormScale::OnePlusWeight, "HC group RMSNorm uses (1 + w) centering");
static_assert(model::hc_count == 4 && model::hc_hidden == 8192 && model::hc_lowrank == 256);

#if defined(__CUDA_ARCH__)

/** Deterministic per-lane (1+w) group RMSNorm across all active rows: `hc_stream[r, c, :] -> hc_norm_scratch[r, c, :]`. */
__attribute__((device, always_inline)) inline void group_rmsnorm_4lane(MegaExec& exec, unsigned char* workspace, prims::Bf16 const* norm_weights,
                                                        unsigned active_rows) {
	struct NormShared {
		float warp_scratch[8];
	};
	static_assert(sizeof(NormShared) <= sizeof(MegaShared::arena));

	NormShared& sh = arena_as<NormShared>(*exec.smem);
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	auto const* const h_stream = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_stream);
	auto* const hn_out = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_norm_scratch);

	constexpr float inv_hidden = 1.0F / static_cast<float>(model::hidden);
	unsigned const total_lanes = active_rows * static_cast<unsigned>(model::hc_count);

	// 256 threads x 8 BF16 elements (16-byte Chunk) = 2048 elements per lane with zero reloads.
	for (unsigned work = exec.cta; work < total_lanes; work += static_cast<unsigned>(persistent_ctas)) {
		unsigned const row = work / static_cast<unsigned>(model::hc_count);
		unsigned const lane_c = work % static_cast<unsigned>(model::hc_count);
		model::Count const vec_off =
		    static_cast<model::Count>(row) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden;
		model::Count const chunk_idx = static_cast<model::Count>(exec.tid);

		auto const* const h_chunks = aligned_ptr<prims::Chunk>(h_stream + vec_off);
		auto const* const w_chunks = aligned_ptr<prims::Chunk>(norm_weights + static_cast<model::Count>(lane_c) * model::hidden);
		auto* const out_chunks = aligned_ptr<prims::Chunk>(hn_out + vec_off);

		prims::Chunk const hc = prims::load(h_chunks + chunk_idx, reused);
		prims::Chunk const wc = prims::load_constant(w_chunks + chunk_idx, once);

		float h_val[8];
		float sq = 0.0F;
#pragma unroll
		for (model::Count p = 0; p < 4; ++p) {
			prims::Bf16x2 const pair = {.bits = hc.word[p]};
			h_val[2 * p] = prims::widen_first(pair);
			h_val[2 * p + 1] = prims::widen_second(pair);
			sq = __builtin_fmaf(h_val[2 * p], h_val[2 * p], sq);
			sq = __builtin_fmaf(h_val[2 * p + 1], h_val[2 * p + 1], sq);
		}
		float const total_sq = exec.block_sum_f32(sq, sh.warp_scratch);
		float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(total_sq, inv_hidden, model::rms_eps));

		prims::Chunk out_c{};
#pragma unroll
		for (model::Count p = 0; p < 4; ++p) {
			prims::Bf16x2 const wp = {.bits = wc.word[p]};
			float const s0 = 1.0F + prims::widen_first(wp);
			float const s1 = 1.0F + prims::widen_second(wp);
			out_c.word[p] = prims::pack_bf16x2(h_val[2 * p] * inv_rms * s0, h_val[2 * p + 1] * inv_rms * s1).bits;
		}
		prims::store(out_chunks + chunk_idx, out_c, reused);
	}
}

/**
 * Shared tail of Hyper-Connection mixing once `hc_norm_scratch` (`hn[r, 0..3, 0..2047]`) is ready:
 * 1. `z = fast_silu((W_down @ hn) / 4)` (`[256]`)
 * 2. Fused `W_up @ z -> fast_sigmoid -> lane_mean(m * hn) -> sub_in` (`[2048]`, optionally capturing DFlash2 `mix`)
 * 3. Optional `inj[c] = 2 * fast_sigmoid((W_inj[c] . hn) / 4)` when `compute_inject` is true (`false` on final mixer).
 */
template<prims::WeightTileDecoder DenseDecoder, DFlash2Tap TapMode>
__attribute__((device, always_inline)) inline void mix_from_normalized(MegaExec& exec, unsigned char* workspace, HcWeights const& weights,
                                                        unsigned active_rows, int tap_slot, bool compute_inject, prims::Bf16* sub_in_out) {
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	auto const* const hn = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_norm_scratch);
	auto* const z_buf = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_z_scratch);
	auto* const inj_out = ws_ptr<float>(workspace, mega_workspace.hc_inj);
	auto* const df2_taps = ws_ptr<prims::Bf16>(workspace, mega_workspace.df2_mix_taps);

	// Step 1: W_down [256 x 8192] = 4 row-tiles of 64 rows across CTAs 0..3.
	constexpr unsigned down_row_tiles = static_cast<unsigned>(model::hc_lowrank / 64);
	static_assert(down_row_tiles == 4U);
	if (exec.cta < down_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::hc_lowrank), static_cast<unsigned>(model::hc_hidden)>(
		    exec, hn, weights.w_down, weights.w_down_scales, z_buf, active_rows, exec.cta, exec.cta + 1U);
	}
	exec.sync_grid(workspace);

	// Apply `/ 4` + `fast_silu` to `z_buf` across CTAs 0..active_rows-1 (256 threads = 256 lowrank dims!).
	for (unsigned row = exec.cta; row < active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (exec.tid < static_cast<unsigned>(model::hc_lowrank / 2)) {
			model::Count const row_base = static_cast<model::Count>(row) * model::hc_lowrank;
			prims::Bf16x2 const raw = load_bf16x2_at(z_buf + row_base, static_cast<model::Count>(exec.tid), reused);
			float const z0 = prims::sfu::fast_silu(prims::widen_first(raw) * 0.25F);
			float const z1 = prims::sfu::fast_silu(prims::widen_second(raw) * 0.25F);
			store_bf16x2_at(z_buf + row_base, static_cast<model::Count>(exec.tid), prims::pack_bf16x2(z0, z1), reused);
		}
	}
	exec.sync_grid(workspace);

	// Step 2: Fused W_up [4 x 2048 x 256] -> fast_sigmoid -> lane-mean sub_in (CTAs 0..31 own 32 x 64-col slices).
	// Concurrently, CTAs 32..35 compute `inj[0..3] = 2 * fast_sigmoid((W_inj[c] . hn) / 4)` when requested.
	constexpr unsigned up_col_tiles = static_cast<unsigned>(model::hidden / 64);
	static_assert(up_col_tiles == 32U && up_col_tiles + model::hc_count <= persistent_ctas);

	if (exec.cta < up_col_tiles) {
		constexpr unsigned k_chunk_stride = static_cast<unsigned>(DenseDecoder::tile_k_per_chunk);
		constexpr unsigned k_iters = static_cast<unsigned>(model::hc_lowrank) / k_chunk_stride;
		constexpr unsigned act_chunks_per_row = k_chunk_stride / 8U;
		constexpr unsigned chunks_per_row_tile = 4U * 32U;
		constexpr unsigned row_tile_chunk_stride = k_iters * chunks_per_row_tile;

		struct StageSlot {
			alignas(128) prims::Chunk weights[4U * 32U];
			alignas(128) unsigned char act_tile[ActTile8x64::bytes];
		};
		struct UpFusedShared {
			StageSlot stages[mma_ring_stages];
			float acc_tile[4][16][8];
		};
		static_assert(sizeof(UpFusedShared) <= sizeof(MegaShared::arena));

		UpFusedShared& sh = arena_as<UpFusedShared>(*exec.smem);
		auto const ring = MmaStageRing::at(exec.smem->mma_barriers);
		unsigned const col_base = exec.cta * 64U;
		unsigned const n_tiles = (active_rows + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);

		for (unsigned nt = 0U; nt < n_tiles; ++nt) {
			unsigned const tok_base = nt * 8U;
			// Accumulate lane-mean `0.25 * sum_{c=0..3} sigmoid(m[c]) * hn[c]` directly in SMEM across all 4 lanes.
			if (ConsumerRole::holds(exec.warp)) {
				unsigned const cw = ConsumerRole::rank(exec.warp);
				for (unsigned idx = exec.lane; idx < 16U * 8U; idx += 32U) {
					sh.acc_tile[cw][idx / 8U][idx % 8U] = 0.0F;
				}
			}
			exec.sync_cta();

			for (unsigned lane_c = 0U; lane_c < static_cast<unsigned>(model::hc_count); ++lane_c) {
				unsigned const rtile = lane_c * up_col_tiles + exec.cta;
				unsigned const out_row_base = rtile * 64U;
				prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
				MmaStageRing::Cursor cur = exec.ring_cursor;

				if (ProducerRole::holds(exec.warp)) {
					unsigned const p_tid = ProducerRole::rank(exec.warp) * 32U + exec.lane;
					for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
						ring.await_free(cur, prims::block_backoff);
						StageSlot& slot = sh.stages[cur.stage];
						prims::Chunk const* const w_src =
						    weights.w_up + static_cast<model::Count>(rtile) * row_tile_chunk_stride +
						    static_cast<model::Count>(k_iter) * chunks_per_row_tile + p_tid;
						prims::copy_async<prims::Prefetch::Chunk256>(prims::shared_address(slot.weights + p_tid), w_src, once);
						if (p_tid < 8U * act_chunks_per_row) {
							unsigned const r_loc = p_tid / act_chunks_per_row;
							unsigned const c_chunk = p_tid % act_chunks_per_row;
							unsigned const tok = tok_base + r_loc < active_rows ? tok_base + r_loc : 0U;
							auto const* const a_src = aligned_ptr<prims::Chunk>(
							    z_buf + static_cast<model::Count>(tok) * model::hc_lowrank +
							    static_cast<model::Count>(k_iter) * k_chunk_stride + model::Count{8} * c_chunk);
							int const swiz_off = ActTile8x64::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk));
							prims::copy_async<prims::Prefetch::None>(prims::shared_address(slot.act_tile + swiz_off), a_src, reused);
						}
						ring.filled_on_copies(cur);
						cur = cur.next();
					}
				} else {
					unsigned const cw = ConsumerRole::rank(exec.warp);
					for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
						ring.await_filled(cur, prims::block_backoff);
						StageSlot const& slot = sh.stages[cur.stage];
						prims::Chunk const w_chunk = prims::load_shared(prims::shared_address(slot.weights + cw * 32U + exec.lane));
						typename DenseDecoder::Decoded const decoded = DenseDecoder::decode(w_chunk);
#pragma unroll
						for (int step = 0; step < DenseDecoder::k_steps_per_chunk; ++step) {
							unsigned const b_row = exec.lane % 8U;
							unsigned const b_chunk = static_cast<unsigned>(step) * 2U + ((exec.lane / 8U) % 2U);
							int const swiz_off = ActTile8x64::offset(static_cast<int>(b_row), static_cast<int>(b_chunk));
							prims::Matrices4 const mats =
							    prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(slot.act_tile + swiz_off));
							prims::BFragment const b_frag = {.reg = {mats.reg[0], mats.reg[1]}};
							typename DenseDecoder::StepScale const step_scale{};
							prims::AFragment const a_frag = DenseDecoder::apply_step_scale(decoded.step[step], step_scale);
							prims::mma(acc, a_frag, b_frag);
						}
						ring.drained(cur);
						cur = cur.next();
					}

					unsigned const g = exec.lane / 4U;
					unsigned const t = exec.lane % 4U;
					unsigned const row_top = out_row_base + cw * 16U + g;
					unsigned const row_bot = row_top + 8U;
					if constexpr (HasPerChannelEpilogue<DenseDecoder>) {
						float const s_top = weights.w_up_scales != nullptr ? weights.w_up_scales[row_top] : 1.0F;
						float const s_bot = weights.w_up_scales != nullptr ? weights.w_up_scales[row_bot] : 1.0F;
						acc = DenseDecoder::apply_epilogue(acc, {.row_top = s_top, .row_bottom = s_bot});
					} else {
						typename DenseDecoder::EpilogueScale const ep{};
						acc = DenseDecoder::apply_epilogue(acc, ep);
					}

					unsigned const d_top = col_base + cw * 16U + g;
					unsigned const d_bot = d_top + 8U;
					unsigned const tok0 = tok_base + 2U * t;
					unsigned const tok1 = tok0 + 1U;
					if (tok0 < active_rows) {
						float const hn_top0 = load_bf16_at(
						    hn + static_cast<model::Count>(tok0) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden,
						    static_cast<model::Count>(d_top), reused);
						float const hn_bot0 = load_bf16_at(
						    hn + static_cast<model::Count>(tok0) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden,
						    static_cast<model::Count>(d_bot), reused);
						sh.acc_tile[cw][g][2U * t] =
						    __builtin_fmaf(0.25F * prims::sfu::fast_sigmoid(acc.reg[0]), hn_top0, sh.acc_tile[cw][g][2U * t]);
						sh.acc_tile[cw][g + 8U][2U * t] =
						    __builtin_fmaf(0.25F * prims::sfu::fast_sigmoid(acc.reg[2]), hn_bot0, sh.acc_tile[cw][g + 8U][2U * t]);
					}
					if (tok1 < active_rows) {
						float const hn_top1 = load_bf16_at(
						    hn + static_cast<model::Count>(tok1) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden,
						    static_cast<model::Count>(d_top), reused);
						float const hn_bot1 = load_bf16_at(
						    hn + static_cast<model::Count>(tok1) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden,
						    static_cast<model::Count>(d_bot), reused);
						sh.acc_tile[cw][g][2U * t + 1U] =
						    __builtin_fmaf(0.25F * prims::sfu::fast_sigmoid(acc.reg[1]), hn_top1, sh.acc_tile[cw][g][2U * t + 1U]);
						sh.acc_tile[cw][g + 8U][2U * t + 1U] =
						    __builtin_fmaf(0.25F * prims::sfu::fast_sigmoid(acc.reg[3]), hn_bot1, sh.acc_tile[cw][g + 8U][2U * t + 1U]);
					}
				}
				exec.ring_cursor = cur;
				exec.sync_cta();
			}

			if (ConsumerRole::holds(exec.warp)) {
				unsigned const cw = ConsumerRole::rank(exec.warp);
				prims::sync_warp();
				for (unsigned col_n = 0U; col_n < 8U; ++col_n) {
					unsigned const tok = tok_base + col_n;
					if (tok < active_rows && exec.lane < 8U) {
						unsigned const r_pair = exec.lane * 2U;
						prims::Bf16x2 const packed =
						    prims::pack_bf16x2(sh.acc_tile[cw][r_pair][col_n], sh.acc_tile[cw][r_pair + 1U][col_n]);
						model::Count const dst_base = static_cast<model::Count>(tok) * model::hidden + col_base + model::Count{16} * cw;
						store_bf16x2_at(sub_in_out + dst_base, static_cast<model::Count>(exec.lane), packed, reused);
						if constexpr (TapMode == DFlash2Tap::Capture) {
							// Critical DFlash2 invariant: capture attn_hyper_connection output (`mix`), never mean(h).
							model::Count const tap_base =
							    (static_cast<model::Count>(tap_slot) * model::max_verify_rows + tok) * model::hidden + col_base +
							    model::Count{16} * cw;
							store_bf16x2_at(df2_taps + tap_base, static_cast<model::Count>(exec.lane), packed, reused);
						}
					}
				}
			}
			exec.sync_cta();
		}
	} else if (compute_inject && exec.cta < up_col_tiles + static_cast<unsigned>(model::hc_count)) {
		struct InjShared {
			float warp_scratch[8];
		};
		static_assert(sizeof(InjShared) <= sizeof(MegaShared::arena));

		InjShared& sh = arena_as<InjShared>(*exec.smem);
		unsigned const lane_c = exec.cta - up_col_tiles;
		auto const* const w_row = aligned_ptr<prims::Chunk>(weights.w_inj + static_cast<model::Count>(lane_c) * model::hc_hidden);
		constexpr unsigned chunks_per_hc = static_cast<unsigned>(model::hc_hidden / 8);

		for (unsigned row = 0U; row < active_rows; ++row) {
			auto const* const hn_row = aligned_ptr<prims::Chunk>(hn + static_cast<model::Count>(row) * model::hc_hidden);
			float partial = 0.0F;
			for (unsigned c = exec.tid; c < chunks_per_hc; c += static_cast<unsigned>(mega_threads)) {
				prims::Chunk const wc = prims::load_constant(w_row + c, once);
				prims::Chunk const xc = prims::load(hn_row + c, reused);
#pragma unroll
				for (unsigned p = 0U; p < 4U; ++p) {
					prims::Bf16x2 const wp = {.bits = wc.word[p]};
					prims::Bf16x2 const xp = {.bits = xc.word[p]};
					partial = __builtin_fmaf(prims::widen_first(wp), prims::widen_first(xp), partial);
					partial = __builtin_fmaf(prims::widen_second(wp), prims::widen_second(xp), partial);
				}
			}
			float const dot = exec.block_sum_f32(partial, sh.warp_scratch);
			if (exec.tid == 0U) {
				inj_out[static_cast<model::Count>(row) * model::hc_count + lane_c] = 2.0F * prims::sfu::fast_sigmoid(dot * 0.25F);
			}
		}
	}
	exec.sync_grid(workspace);
}

/** Standalone HC Pre-Mix (used at Layer 0 entry and Layer 1 immediately after PLE Engram injection). */
template<prims::WeightTileDecoder DenseDecoder, DFlash2Tap TapMode>
__attribute__((device, always_inline)) inline void pre_mix(MegaExec& exec, unsigned char* workspace, HcWeights const& weights, unsigned active_rows,
                                            int tap_slot) {
	group_rmsnorm_4lane(exec, workspace, weights.norm, active_rows);
	exec.sync_grid(workspace);
	auto* const sub_in = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_sub_in);
	mix_from_normalized<DenseDecoder, TapMode>(exec, workspace, weights, active_rows, tap_slot, true, sub_in);
}

/**
 * Post-Block Inject ONLY (`h[c] += inj[c] * (local + peer)`) after NVLink4 arrival, overlapped with staggered L2
 * prefetch of the next phase (used at the end of Layer 0 MoE right before Layer 1 PLE runs).
 */
__attribute__((device, always_inline)) inline void post_inject_only(MegaExec& exec, unsigned char* workspace, unsigned nvlink_slot, unsigned expected_gen,
                                                     unsigned active_rows, void const* prefetch_addr, model::Count prefetch_bytes) {
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	auto const* const local_flags = ws_ptr<unsigned>(workspace, mega_workspace.nvlink_tile_flags) +
	                                static_cast<model::Count>(nvlink_slot) * nvlink_tiles * (l2_line_bytes / sizeof(unsigned));
	auto const* const local_part = ws_ptr<prims::Bf16>(workspace, mega_workspace.sublayer_local_partial) +
	                               static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;
	auto const* const peer_in = ws_ptr<prims::Bf16>(workspace, mega_workspace.nvlink_peer_inbox) +
	                            static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;
	auto* const h_stream = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_stream);
	auto const* const inj_buf = ws_ptr<float>(workspace, mega_workspace.hc_inj);

	if (exec.cta < active_rows) {
		if (exec.warp == 0U && exec.lane < static_cast<unsigned>(nvlink_tiles)) {
			prims::nvlink::poll_local_sentinel(local_flags + exec.lane * (l2_line_bytes / sizeof(unsigned)), expected_gen);
		}
		exec.sync_cta();

		unsigned const row = exec.cta;
		{
			model::Count const y_off = static_cast<model::Count>(row) * model::hidden;
			auto const* const loc_chunks = aligned_ptr<prims::Chunk>(local_part + y_off);
			auto const* const peer_chunks = aligned_ptr<prims::Chunk>(peer_in + y_off);
			prims::Chunk const lc = prims::load(loc_chunks + exec.tid, reused);
			prims::Chunk const pc = prims::load(peer_chunks + exec.tid, once);
			float y_val[8];
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const lp = {.bits = lc.word[p]};
				prims::Bf16x2 const pp = {.bits = pc.word[p]};
				y_val[2 * p] = prims::widen_first(lp) + prims::widen_first(pp);
				y_val[2 * p + 1] = prims::widen_second(lp) + prims::widen_second(pp);
			}
#pragma unroll
			for (unsigned c = 0U; c < static_cast<unsigned>(model::hc_count); ++c) {
				float const g = inj_buf[static_cast<model::Count>(row) * model::hc_count + c];
				model::Count const h_off = static_cast<model::Count>(row) * model::hc_hidden + static_cast<model::Count>(c) * model::hidden;
				auto* const h_chunks = aligned_ptr<prims::Chunk>(h_stream + h_off);
				prims::Chunk const hc = prims::load(h_chunks + exec.tid, reused);
				prims::Chunk out_c{};
#pragma unroll
				for (model::Count p = 0; p < 4; ++p) {
					prims::Bf16x2 const hp = {.bits = hc.word[p]};
					float const n0 = __builtin_fmaf(g, y_val[2 * p], prims::widen_first(hp));
					float const n1 = __builtin_fmaf(g, y_val[2 * p + 1], prims::widen_second(hp));
					out_c.word[p] = prims::pack_bf16x2(n0, n1).bits;
				}
				prims::store(h_chunks + exec.tid, out_c, reused);
			}
		}
	} else if (exec.cta < active_rows + static_cast<unsigned>(nvlink_prefetch_ctas) && prefetch_addr != nullptr) {
		// Spare CTAs sleep 1,500 ns so NVLink4 traffic clears the memory controller, then warm L2 for next weights.
		unsigned const p_idx = exec.cta - active_rows;
		model::Count const slice = prefetch_bytes / nvlink_prefetch_ctas;
		if (exec.tid == 0U && slice >= l2_line_bytes) {
			/* SAFETY: caller guarantees [prefetch_addr, prefetch_addr + prefetch_bytes) is a valid weight tensor. */
			auto const* const ptr = static_cast<unsigned char const*>(prefetch_addr) + static_cast<model::Count>(p_idx) * slice;
			prims::nvlink::staggered_l2_prefetch(ptr, slice);
		}
	}
	exec.sync_grid(workspace);
}

/**
 * Fused Post-Block Inject + Next HC Pre-Mix (single register pass over all 4 lanes right after NVLink4 arrival):
 * eliminates the extra global reload of `h` between inject and the next RMSNorm, overlapped with 1,500 ns staggered
 * L2 prefetch of the next HC weights on spare CTAs.
 */
template<prims::WeightTileDecoder DenseDecoder, DFlash2Tap TapMode>
__attribute__((device, always_inline)) inline void fused_inject_and_pre_mix(MegaExec& exec, unsigned char* workspace, HcWeights const& next_hc,
                                                             unsigned nvlink_slot, unsigned expected_gen, unsigned active_rows, int tap_slot,
                                                             bool compute_inject, prims::Bf16* sub_in_out) {
	struct FusedNormShared {
		float warp_scratch[8];
	};
	static_assert(sizeof(FusedNormShared) <= sizeof(MegaShared::arena));

	FusedNormShared& sh = arena_as<FusedNormShared>(*exec.smem);
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	auto const* const local_flags = ws_ptr<unsigned>(workspace, mega_workspace.nvlink_tile_flags) +
	                                static_cast<model::Count>(nvlink_slot) * nvlink_tiles * (l2_line_bytes / sizeof(unsigned));
	auto const* const local_part = ws_ptr<prims::Bf16>(workspace, mega_workspace.sublayer_local_partial) +
	                               static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;
	auto const* const peer_in = ws_ptr<prims::Bf16>(workspace, mega_workspace.nvlink_peer_inbox) +
	                            static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;
	auto* const h_stream = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_stream);
	auto* const hn_out = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_norm_scratch);
	auto const* const inj_buf = ws_ptr<float>(workspace, mega_workspace.hc_inj);

	constexpr float inv_hidden = 1.0F / static_cast<float>(model::hidden);
	unsigned const prefetch_begin = active_rows < persistent_ctas ? active_rows : static_cast<unsigned>(persistent_ctas);
	unsigned const prefetch_end =
	    prefetch_begin + static_cast<unsigned>(nvlink_prefetch_ctas) <= static_cast<unsigned>(persistent_ctas)
	        ? prefetch_begin + static_cast<unsigned>(nvlink_prefetch_ctas)
	        : static_cast<unsigned>(persistent_ctas);

	if (exec.cta < active_rows) {
		if (exec.warp == 0U && exec.lane < static_cast<unsigned>(nvlink_tiles)) {
			prims::nvlink::poll_local_sentinel(local_flags + exec.lane * (l2_line_bytes / sizeof(unsigned)), expected_gen);
		}
		exec.sync_cta();

		model::Count const y_off = static_cast<model::Count>(exec.cta) * model::hidden;
		auto const* const loc_chunks = aligned_ptr<prims::Chunk>(local_part + y_off);
		auto const* const peer_chunks = aligned_ptr<prims::Chunk>(peer_in + y_off);
		prims::Chunk const lc = prims::load(loc_chunks + exec.tid, reused);
		prims::Chunk const pc = prims::load(peer_chunks + exec.tid, once);
		float y_val[8];
#pragma unroll
		for (model::Count p = 0; p < 4; ++p) {
			prims::Bf16x2 const lp = {.bits = lc.word[p]};
			prims::Bf16x2 const pp = {.bits = pc.word[p]};
			y_val[2 * p] = prims::widen_first(lp) + prims::widen_first(pp);
			y_val[2 * p + 1] = prims::widen_second(lp) + prims::widen_second(pp);
		}

		// Single register pass per HC lane: h_new = h + inj * y -> store h_new -> RMSNorm -> store hn.
#pragma unroll
		for (unsigned c = 0U; c < static_cast<unsigned>(model::hc_count); ++c) {
			float const g = inj_buf[static_cast<model::Count>(exec.cta) * model::hc_count + c];
			model::Count const h_off = static_cast<model::Count>(exec.cta) * model::hc_hidden + static_cast<model::Count>(c) * model::hidden;
			auto* const h_chunks = aligned_ptr<prims::Chunk>(h_stream + h_off);
			auto* const hn_chunks = aligned_ptr<prims::Chunk>(hn_out + h_off);
			auto const* const w_chunks = aligned_ptr<prims::Chunk>(next_hc.norm + static_cast<model::Count>(c) * model::hidden);

			prims::Chunk const hc = prims::load(h_chunks + exec.tid, reused);
			prims::Chunk const wc = prims::load_constant(w_chunks + exec.tid, once);

			float h_new[8];
			float sq = 0.0F;
			prims::Chunk h_store{};
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const hp = {.bits = hc.word[p]};
				h_new[2 * p] = __builtin_fmaf(g, y_val[2 * p], prims::widen_first(hp));
				h_new[2 * p + 1] = __builtin_fmaf(g, y_val[2 * p + 1], prims::widen_second(hp));
				h_store.word[p] = prims::pack_bf16x2(h_new[2 * p], h_new[2 * p + 1]).bits;
				sq = __builtin_fmaf(h_new[2 * p], h_new[2 * p], sq);
				sq = __builtin_fmaf(h_new[2 * p + 1], h_new[2 * p + 1], sq);
			}
			prims::store(h_chunks + exec.tid, h_store, reused);

			float const total_sq = exec.block_sum_f32(sq, sh.warp_scratch);
			float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(total_sq, inv_hidden, model::rms_eps));

			prims::Chunk hn_store{};
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const wp = {.bits = wc.word[p]};
				float const s0 = 1.0F + prims::widen_first(wp);
				float const s1 = 1.0F + prims::widen_second(wp);
				hn_store.word[p] = prims::pack_bf16x2(h_new[2 * p] * inv_rms * s0, h_new[2 * p + 1] * inv_rms * s1).bits;
			}
			prims::store(hn_chunks + exec.tid, hn_store, reused);
		}
	} else if (exec.cta >= prefetch_begin && exec.cta < prefetch_end) {
		// 1,500 ns staggered L2 prefetch warming next HC W_down weights during NVLink4 transit.
		constexpr model::Count w_down_bytes =
		    model::hc_lowrank * model::hc_hidden * static_cast<model::Count>(DenseDecoder::bits_per_element) / 8;
		unsigned const p_count = prefetch_end - prefetch_begin;
		unsigned const p_idx = exec.cta - prefetch_begin;
		model::Count const slice = w_down_bytes / p_count;
		if (exec.tid == 0U && slice >= l2_line_bytes) {
			auto const* const base = aligned_ptr<unsigned char>(next_hc.w_down);
			prims::nvlink::staggered_l2_prefetch(base + static_cast<model::Count>(p_idx) * slice, slice);
		}
	}
	exec.sync_grid(workspace);

	mix_from_normalized<DenseDecoder, TapMode>(exec, workspace, next_hc, active_rows, tap_slot, compute_inject, sub_in_out);
}

/**
 * Final Layer-39 Post-Inject + Final `hyper_connection_mixer` (`use_combine = false`, NO extra final RMSNorm):
 * writes `h_final[active_rows, 2048]` directly for `lm_head`.
 */
template<prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void fused_inject_and_final_mix(MegaExec& exec, unsigned char* workspace, HcWeights const& final_hc,
                                                               unsigned nvlink_slot, unsigned expected_gen, unsigned active_rows) {
	auto* const h_final = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_final);
	fused_inject_and_pre_mix<DenseDecoder, DFlash2Tap::None>(exec, workspace, final_hc, nvlink_slot, expected_gen, active_rows, -1, false,
	                                                         h_final);
}

#endif

}
