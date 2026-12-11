// SPDX-License-Identifier: AGPL-3.0-only
//
// 4-lane Hyper-Connection organ for Qwen4-35B-A3B persistent megakernel:
// delegates 4-lane `(1+w)` RMSNorm, `z` SiLU, and NVLink4 reduce+inject to `device/qwen4/hc_ple.h` and `W_down`/`W_up` to `mega_tile_gemm_step`.
#pragma once

#include "qwen4/hc_ple.h"
#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/nvlink.h"
#endif

namespace engine::device::qwen4_mega::hc {

static_assert(model::rms_norm_scale == model::NormScale::OnePlusWeight && model::hc_count == 4 && model::hc_hidden == 8192 &&
              model::hc_lowrank == 256);

#if defined(__CUDA_ARCH__)

/** Awaits all producer NVLink4 peer sentinels and local ready flags for `NvlinkSlot` (`0`: 32 attn CTAs; `1`: 8 MoE CTAs). */
template<unsigned NvlinkSlot>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
await_nvlink_slot(MegaExec& exec, unsigned char const* workspace, unsigned expected_gen) -> prims::PeerArrived {
	static_assert(NvlinkSlot < static_cast<unsigned>(nvlink_slots));
	constexpr unsigned num_producers = NvlinkSlot == 0U ? 32U : static_cast<unsigned>(nvlink_tiles);
	constexpr unsigned stride_u32 = NvlinkSlot == 0U ? 8U : static_cast<unsigned>(l2_line_bytes / sizeof(unsigned));
	constexpr unsigned stride_u64 = NvlinkSlot == 0U ? 4U : static_cast<unsigned>(l2_line_bytes / sizeof(unsigned long long));
	auto const* const local_flags = ws_ptr<unsigned>(workspace, mega_workspace.nvlink_tile_flags) +
	                                static_cast<model::Count>(NvlinkSlot) * nvlink_tiles * (l2_line_bytes / sizeof(unsigned));
	auto const* const local_ready_flags = ws_ptr<unsigned long long>(workspace, mega_workspace.local_tile_ready_flags) +
	                                      static_cast<model::Count>(NvlinkSlot) * nvlink_tiles * (l2_line_bytes / sizeof(unsigned long long));
	if (exec.warp == 0U && exec.lane < num_producers) {
		prims::EpochReader<prims::Scope::Gpu>{.flag = local_ready_flags + static_cast<model::Count>(exec.lane) * stride_u64}.await(
		    expected_gen, prims::block_backoff);
	}
	return prims::nvlink::await_peer_tiles_cta<num_producers>(local_flags, stride_u32, expected_gen, exec.warp, exec.lane, exec);
}

/** Deterministic per-lane (1+w) group RMSNorm across all active rows: `hc_stream -> hc_norm_scratch`. */
__attribute__((device, always_inline)) inline void group_rmsnorm_4lane(MegaExec& exec, unsigned char* workspace,
                                                                       prims::Bf16 const* norm_weights, unsigned active_rows) {
	struct NormShared { float warp_scratch[32]; };
	auto& sh = arena_as<NormShared>(*exec.smem);
	auto const* const h_stream = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_stream);
	auto* const hn_out = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_norm_scratch);
	for (unsigned row = exec.cta; row < active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		model::Count const off = static_cast<model::Count>(row) * model::hc_hidden;
		qwen4::hc_group_rmsnorm_4lane(h_stream + off, norm_weights, hn_out + off, nullptr, nullptr, sh.warp_scratch, exec.tid, exec);
	}
}

/** Shared tail of HC mixing once `hc_norm_scratch` (`hn`) is ready: `W_down`, `W_up + lane_mean`, optional `W_inj`. */
template<prims::WeightTileDecoder DenseDecoder, DFlash2Tap TapMode, HcInjectMode InjectMode>
__attribute__((device, always_inline)) inline void mix_from_normalized(MegaExec& exec, unsigned char* workspace, HcWeights const& weights,
                                                                       unsigned active_rows, int tap_slot, prims::Bf16* sub_in_out) {
	auto const [once, reused] = qwen4::policies();
	auto const* const hn = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_norm_scratch);
	auto* const z_buf = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_z_scratch);
	auto* const inj_out = ws_ptr<float>(workspace, mega_workspace.hc_inj);
	auto* const df2_taps = ws_ptr<prims::Bf16>(workspace, mega_workspace.df2_mix_taps);

	constexpr unsigned down_row_tiles = static_cast<unsigned>(model::hc_lowrank / 64), up_col_tiles = static_cast<unsigned>(model::hidden / 64);
	static_assert(down_row_tiles == 4U && up_col_tiles == 32U && up_col_tiles + model::hc_count <= persistent_ctas);

	if (exec.cta < down_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::hc_lowrank), static_cast<unsigned>(model::hc_hidden)>(
		    exec, hn, weights.w_down, weights.w_down_scales, z_buf, active_rows, exec.cta, exec.cta + 1U);
	}
	exec.sync_grid(workspace);

	for (unsigned row = exec.cta; row < active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		qwen4::hc_z_silu_row(z_buf + static_cast<model::Count>(row) * model::hc_lowrank, exec.tid);
	}
	exec.sync_grid(workspace);

	if (exec.cta < up_col_tiles) {
		auto& sh = arena_as<MegaGemmShared<ActTile8x64>>(*exec.smem);
		unsigned const col_base = exec.cta * 64U, n_tiles = (active_rows + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);

		for (unsigned nt = 0U; nt < n_tiles; ++nt) {
			unsigned const tok_base = nt * 8U;
			if (ConsumerRole::holds(exec.warp)) {
				unsigned const cw = ConsumerRole::rank(exec.warp);
				for (unsigned idx = exec.lane; idx < 16U * 8U; idx += 32U) {
					sh.scratch[cw][idx / 8U][idx % 8U] = 0.0F;
				}
			}
			exec.sync_cta();

			for (unsigned lane_c = 0U; lane_c < static_cast<unsigned>(model::hc_count); ++lane_c) {
				mega_tile_gemm_step<DenseDecoder, static_cast<unsigned>(model::hc_hidden), static_cast<unsigned>(model::hc_lowrank),
				                    ActTile8x64, 1U>(
				    exec, sh, lane_c * up_col_tiles + exec.cta, nt, 1U, active_rows, z_buf, weights.w_up, weights.w_up_scales, 1.0F,
				    [] __attribute__((always_inline)) (unsigned r) -> unsigned { return r; },
				    [&] __attribute__((always_inline)) (unsigned cw, prims::Accumulator acc, prims::Accumulator) {
					    unsigned const g = exec.lane / 4U, t = exec.lane % 4U, d_top = col_base + cw * 16U + g;
#pragma unroll
					    for (unsigned sub = 0U; sub < 2U; ++sub) {
						    unsigned const tok = tok_base + 2U * t + sub;
						    if (tok < active_rows) {
							    model::Count const hn_off =
							        static_cast<model::Count>(tok) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden;
							    sh.scratch[cw][g][2U * t + sub] = __builtin_fmaf(
							        0.25F * prims::sfu::fast_sigmoid(acc.reg[sub]), load_bf16_at(hn + hn_off, static_cast<model::Count>(d_top), reused),
							        sh.scratch[cw][g][2U * t + sub]);
							    sh.scratch[cw][g + 8U][2U * t + sub] = __builtin_fmaf(
							        0.25F * prims::sfu::fast_sigmoid(acc.reg[2U + sub]),
							        load_bf16_at(hn + hn_off, static_cast<model::Count>(d_top) + 8, reused), sh.scratch[cw][g + 8U][2U * t + sub]);
						    }
					    }
				    });
			}

			if (ConsumerRole::holds(exec.warp)) {
				unsigned const cw = ConsumerRole::rank(exec.warp);
				prims::sync_warp();
				for (unsigned col_n = 0U; col_n < 8U; ++col_n) {
					unsigned const tok = tok_base + col_n;
					if (tok < active_rows && exec.lane < 8U) {
						unsigned const rp = exec.lane * 2U;
						prims::Bf16x2 const packed = prims::pack_bf16x2(sh.scratch[cw][rp][col_n], sh.scratch[cw][rp + 1U][col_n]);
						model::Count const col_off = col_base + model::Count{16} * cw;
						store_bf16x2_at(sub_in_out + static_cast<model::Count>(tok) * model::hidden + col_off, static_cast<model::Count>(exec.lane), packed, reused);
						if constexpr (TapMode == DFlash2Tap::Capture) {
							// Capture `attn_hyper_connection` mix output (never `mean(h)`) for DFlash2 taps.
							store_bf16x2_at(df2_taps + (static_cast<model::Count>(tap_slot) * model::max_verify_rows + tok) * model::hidden + col_off,
							                static_cast<model::Count>(exec.lane), packed, reused);
						}
					}
				}
			}
			exec.sync_cta();
		}
	} else if constexpr (InjectMode == HcInjectMode::Enabled) {
		if (exec.cta < up_col_tiles + static_cast<unsigned>(model::hc_count)) {
			struct InjShared { float warp_scratch[8]; };
			auto& sh = arena_as<InjShared>(*exec.smem);
			unsigned const lane_c = exec.cta - up_col_tiles;
			auto const* const w_row = aligned_ptr<prims::Chunk>(weights.w_inj + static_cast<model::Count>(lane_c) * model::hc_hidden);
			constexpr unsigned chunks_per_hc = static_cast<unsigned>(model::hc_hidden / 8);
			for (unsigned row = 0U; row < active_rows; ++row) {
				auto const* const hn_row = aligned_ptr<prims::Chunk>(hn + static_cast<model::Count>(row) * model::hc_hidden);
				float partial = 0.0F;
				for (unsigned c = exec.tid; c < chunks_per_hc; c += static_cast<unsigned>(mega_threads)) {
					partial = qwen4::fma_chunk_dot(prims::load_constant(w_row + c, once), prims::load(hn_row + c, reused), partial);
				}
				float const dot = exec.block_sum_f32(partial, sh.warp_scratch);
				if (exec.tid == 0U) {
					inj_out[static_cast<model::Count>(row) * model::hc_count + lane_c] = 2.0F * prims::sfu::fast_sigmoid(dot * 0.25F);
				}
			}
		}
	}
	exec.sync_grid(workspace);
}

/** Standalone HC Pre-Mix (used at Layer 0 entry and Layer 1 immediately after PLE Engram injection). */
template<prims::WeightTileDecoder DenseDecoder, DFlash2Tap TapMode>
__attribute__((device, always_inline)) inline void pre_mix(MegaExec& exec, unsigned char* workspace, HcWeights const& weights,
                                                           unsigned active_rows, int tap_slot) {
	group_rmsnorm_4lane(exec, workspace, weights.norm, active_rows);
	exec.sync_grid(workspace);
	mix_from_normalized<DenseDecoder, TapMode, HcInjectMode::Enabled>(
	    exec, workspace, weights, active_rows, tap_slot, ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_sub_in));
}

enum class PostInjectMode : unsigned char { InjectOnly = 0, InjectAndNorm = 1 };

template<PostInjectMode Mode, unsigned NvlinkSlot>
__attribute__((device, always_inline)) inline void
nvlink_reduce_inject_and_prefetch(MegaExec& exec, unsigned char* workspace, prims::Bf16 const* next_norm, unsigned expected_gen,
                                  unsigned active_rows, void const* prefetch_addr, model::Count prefetch_bytes) {
	struct NormShared { float warp_scratch[32]; };
	model::Count const slot_off = static_cast<model::Count>(NvlinkSlot) * model::max_verify_rows * model::hidden;
	auto const* const local_part = ws_ptr<prims::Bf16>(workspace, mega_workspace.sublayer_local_partial) + slot_off;
	auto const* const peer_in = ws_ptr<prims::Bf16>(workspace, mega_workspace.nvlink_peer_inbox) + slot_off;
	auto* const h_stream = ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_stream);
	auto const* const inj_buf = ws_ptr<float>(workspace, mega_workspace.hc_inj);

	unsigned const prefetch_begin = active_rows < persistent_ctas ? active_rows : static_cast<unsigned>(persistent_ctas);
	unsigned const prefetch_end = prefetch_begin + static_cast<unsigned>(nvlink_prefetch_ctas) <= static_cast<unsigned>(persistent_ctas)
	                                  ? prefetch_begin + static_cast<unsigned>(nvlink_prefetch_ctas)
	                                  : static_cast<unsigned>(persistent_ctas);
	if (exec.cta < active_rows) {
		prims::PeerArrived const arrived = await_nvlink_slot<NvlinkSlot>(exec, workspace, expected_gen);
		model::Count const y_off = static_cast<model::Count>(exec.cta) * model::hidden, h_off = static_cast<model::Count>(exec.cta) * model::hc_hidden;
		float y_val[8];
		qwen4::hc_load_reduced_y(local_part + y_off, peer_in + y_off, exec.tid, y_val, arrived);
		if constexpr (Mode == PostInjectMode::InjectOnly) {
			qwen4::hc_inject_4lane(y_val, inj_buf + static_cast<model::Count>(exec.cta) * model::hc_count, h_stream + h_off, exec.tid);
		} else {
			qwen4::hc_inject_and_rmsnorm_4lane(y_val, inj_buf + static_cast<model::Count>(exec.cta) * model::hc_count, next_norm,
			                                   h_stream + h_off, ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_norm_scratch) + h_off,
			                                   arena_as<NormShared>(*exec.smem).warp_scratch, exec.tid, exec);
		}
	} else if (exec.cta >= prefetch_begin && exec.cta < prefetch_end && prefetch_addr != nullptr) {
		model::Count const slice = prefetch_bytes / (prefetch_end - prefetch_begin);
		if (exec.tid == 0U && slice >= l2_line_bytes) {
			/* SAFETY: caller guarantees [prefetch_addr, prefetch_addr + prefetch_bytes) is a valid weight tensor. */
			prims::nvlink::staggered_l2_prefetch(
			    static_cast<unsigned char const*>(prefetch_addr) + static_cast<model::Count>(exec.cta - prefetch_begin) * slice, slice);
		}
	}
	exec.sync_grid(workspace);
}

template<unsigned NvlinkSlot>
__attribute__((device, always_inline)) inline void post_inject_only(MegaExec& exec, unsigned char* workspace, unsigned expected_gen,
                                                                    unsigned active_rows, void const* prefetch_addr,
                                                                    model::Count prefetch_bytes) {
	nvlink_reduce_inject_and_prefetch<PostInjectMode::InjectOnly, NvlinkSlot>(exec, workspace, nullptr, expected_gen, active_rows,
	                                                                          prefetch_addr, prefetch_bytes);
}

template<prims::WeightTileDecoder DenseDecoder, DFlash2Tap TapMode, HcInjectMode InjectMode, unsigned NvlinkSlot>
__attribute__((device, always_inline)) inline void fused_inject_and_pre_mix(MegaExec& exec, unsigned char* workspace,
                                                                            HcWeights const& next_hc, unsigned expected_gen,
                                                                            unsigned active_rows, int tap_slot, prims::Bf16* sub_in_out) {
	constexpr model::Count w_down_bytes = model::hc_lowrank * model::hc_hidden * static_cast<model::Count>(DenseDecoder::bits_per_element) / 8;
	nvlink_reduce_inject_and_prefetch<PostInjectMode::InjectAndNorm, NvlinkSlot>(exec, workspace, next_hc.norm, expected_gen, active_rows,
	                                                                             next_hc.w_down, w_down_bytes);
	mix_from_normalized<DenseDecoder, TapMode, InjectMode>(exec, workspace, next_hc, active_rows, tap_slot, sub_in_out);
}

template<prims::WeightTileDecoder DenseDecoder, unsigned NvlinkSlot>
__attribute__((device, always_inline)) inline void fused_inject_and_final_mix(MegaExec& exec, unsigned char* workspace,
                                                                              HcWeights const& final_hc, unsigned expected_gen,
                                                                              unsigned active_rows) {
	fused_inject_and_pre_mix<DenseDecoder, DFlash2Tap::None, HcInjectMode::Disabled, NvlinkSlot>(
	    exec, workspace, final_hc, expected_gen, active_rows, -1, ws_ptr<prims::Bf16>(workspace, mega_workspace.hc_final));
}

#endif

}
