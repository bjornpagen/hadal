// SPDX-License-Identifier: AGPL-3.0-only
//
// Native Qwen4 Multi-Token Prediction (`blk.40` — 4-lane HC stream fusion via replicated `fc_embedding`/`fc_hidden`,
// 3 HC mixers `attn_hc`/`mlp_hc`/`final_hc`, interleaved `[8, 2, 256]` paged QSA with 8-warp MSB radix top-512,
// consolidated `[256]` routed experts + shared expert, distinct peer NVLink4 inboxes, and screened exact 248K `lm_head`).
#pragma once

#include "prims/fp8_e4m3.h"
#include "prims/int8_tile.h"
#include "prims/nvfp4.h"
#include "prims/nvlink.h"
#include "prims/sfu.h"
#include "qwen4/common.h"
#include "qwen4/lm_head.h"
#include "qwen4/mma_gemm.h"
#include "qwen4/moe_ops.h"
#include "qwen4/norm_rope.h"
#include "qwen4/paged_kv.h"
#include "qwen4/radix_top512.h"
#include "qwen4_draft/layout.h"

namespace engine::device::qwen4_draft {

using MtpKvPool = qwen4::PagedKvPool<model::mtp_layers>;

struct alignas(128) MtpCatchupShared {
	prims::Bf16 x_vec[model::hc_hidden];
	float head_buf[model::qsa_head_dim];
	float warp_partials[32];
};

struct alignas(128) MtpDraftShared {
	prims::Bf16 x_hc[model::hc_hidden];
	float head_buf[model::qsa_head_dim];
	float warp_partials[64];
	union Phase {
		struct KvAttn {
			float q_smem[model::qsa_q_heads_per_card * model::qsa_head_dim];
			prims::Bf16 k_tile[8 * model::qsa_head_dim];
			prims::Bf16 v_tile[8 * model::qsa_head_dim];
		} kv;
		struct Indexer {
			float q_smem[model::idx_q_heads][model::idx_head_dim];
			qwen4::RadixTop512Shared radix;
		} idx;
		struct LmHead {
			DraftCandidate top64_buf[mtp_top_k_merge], tmp_buf[mtp_top_k_merge];
			float scores[mtp_top_k_merge];
			double top64_weights[mtp_top_k_merge], norm_l1_warp[8], norm_l2_warp[8];
		} lm;
	} phase;
};

struct MtpCatchupSchedule {
	static constexpr prims::Budget budget = mtp_catchup_budget;
	static constexpr int smem_bytes = static_cast<int>(sizeof(MtpCatchupShared));
	static constexpr int named_barriers_used = 0;
};
struct MtpDraftSchedule {
	static constexpr prims::Budget budget = mtp_draft_budget;
	static constexpr int smem_bytes = static_cast<int>(sizeof(MtpDraftShared));
	static constexpr int named_barriers_used = 0;
};
static_assert(prims::ValidKernelSchedule<MtpCatchupSchedule> && prims::ValidKernelSchedule<MtpDraftSchedule>);

#if defined(__CUDA_ARCH__)

enum class MtpKvRole : unsigned char { Key = 0, Value = 1, IdxKey = 2 };

template<prims::WeightTileDecoder Decoder, unsigned KDim>
__attribute__((device, always_inline)) inline void matvec_store_bf16(prims::Chunk const* w, void const* scales, prims::Bf16 const* x_smem,
                                                                     unsigned rt, unsigned ln, prims::Bf16* dst_base) {
	qwen4::emit_m16_vec(qwen4::matvec_m16_tile<Decoder, KDim>(w, scales, 1.0F, x_smem, rt, ln), ln,
	                    [&] __attribute__((always_inline)) (unsigned r, float v) { dst_base[r] = prims::round_to_bf16(v); });
}

template<prims::WeightTileDecoder Decoder, unsigned KDim>
__attribute__((device, always_inline)) inline void matvec_store_f32(prims::Chunk const* w, void const* scales, float s2,
                                                                    prims::Bf16 const* x_smem, unsigned rt, unsigned ln, float* dst_base) {
	qwen4::emit_m16_vec(qwen4::matvec_m16_tile<Decoder, KDim>(w, scales, s2, x_smem, rt, ln), ln,
	                    [&] __attribute__((always_inline)) (unsigned r, float v) { dst_base[r] = v; });
}

__attribute__((device, always_inline)) inline void mtp_load_kv_paged(MtpParams const& params, prims::Bf16* dst_smem, unsigned pos,
                                                                     unsigned is_v, unsigned tid_base, unsigned stride) {
	qwen4::KvAddress const addr = MtpKvPool::resolve_address(params.block_tables, params.slot, pos);
	auto* const dst_c = aligned_ptr<prims::Chunk>(dst_smem);
	for (unsigned c = tid_base; c < 32U; c += stride) {
		dst_c[c] = params.kv_format == model::KvFormat::Bf16
		               ? MtpKvPool::load_kv_chunk_as_bf16<model::KvFormat::Bf16>(params.kv_pool, addr.phys_block, 0U, is_v, addr.in_block, c)
		               : MtpKvPool::load_kv_chunk_as_bf16<model::KvFormat::Fp8E4m3>(params.kv_pool, addr.phys_block, 0U, is_v, addr.in_block, c);
	}
}

/** Warp-0-only Indexer K tail update + 4-token compressed pool write (0 CTA barriers, 64-bit `v2.u32` IO). */
__attribute__((device, always_inline)) inline void mtp_update_indexer_k_paged(MtpParams const& params, float const* head_buf,
                                                                              unsigned pos, unsigned warp, unsigned ln) {
	if (warp != 0U) { return; }
	auto const [once, reused] = qwen4::policies();
	unsigned const tail_slot = pos & 3U;
	float cur_vals[4];
#pragma unroll
	for (unsigned i = 0U; i < 4U; ++i) { cur_vals[i] = head_buf[ln * 4U + i]; }
	qwen4::store_bf16_quad(params.idx_k_tail + MtpKvPool::idx_k_tail_offset(params.slot, 0U, tail_slot), ln, cur_vals, reused);
	if (tail_slot != 3U) { return; }
	float mean[4];
#pragma unroll
	for (unsigned i = 0U; i < 4U; ++i) { mean[i] = prims::widen(prims::round_to_bf16(cur_vals[i])); }
#pragma unroll
	for (unsigned s = 0U; s < 3U; ++s) {
		float prev[4];
		qwen4::load_bf16_quad(params.idx_k_tail + MtpKvPool::idx_k_tail_offset(params.slot, 0U, s), ln, once, prev);
#pragma unroll
		for (unsigned i = 0U; i < 4U; ++i) { mean[i] += prev[i]; }
	}
#pragma unroll
	for (unsigned i = 0U; i < 4U; ++i) { mean[i] *= 0.25F; }
	qwen4::head_rmsnorm_rope_warp<128U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(
	    mean, params.weights->idx_k_norm, pos - 3U, ln);
	qwen4::KvAddress const addr = MtpKvPool::resolve_address(params.block_tables, params.slot, pos - 3U);
	qwen4::store_bf16_quad(
	    params.idx_k_pool + MtpKvPool::idx_k_elem_offset(addr.phys_block, 0U, addr.in_block / static_cast<unsigned>(model::idx_compress_ratio)),
	    ln, mean, once);
}

template<prims::WeightTileDecoder Decoder>
__attribute__((device, always_inline)) inline void mtp_swiglu_proj(prims::Chunk const* gw, void const* gs, float gs2,
                                                                   prims::Chunk const* uw, void const* us, float us2,
                                                                   prims::Bf16 const* x_smem, prims::Bf16* dst, unsigned warp,
                                                                   unsigned ln) {
	constexpr unsigned H = static_cast<unsigned>(model::hidden);
	for (unsigned pass = 0U; pass < 2U; ++pass) {
		unsigned const rt = warp * 2U + pass;
		prims::Accumulator const g_acc = qwen4::matvec_m16_tile<Decoder, H>(gw, gs, gs2, x_smem, rt, ln);
		prims::Accumulator const u_acc = qwen4::matvec_m16_tile<Decoder, H>(uw, us, us2, x_smem, rt, ln);
		if ((ln & 3U) == 0U) {
			unsigned const g = ln >> 2U;
			dst[rt * 16U + g] = prims::round_to_bf16(prims::sfu::fast_silu(g_acc.reg[0]) * u_acc.reg[0]);
			dst[rt * 16U + g + 8U] = prims::round_to_bf16(prims::sfu::fast_silu(g_acc.reg[2]) * u_acc.reg[2]);
		}
	}
}

/** Projects and writes K, V, or Indexer K to paged pools (shared between KV catch-up and draft step). */
template<prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void mtp_project_kv_and_idx_k(MtpParams const& params, prims::Bf16 const* x_smem,
                                                                            float* head_buf, unsigned pos, MtpKvRole role, unsigned warp,
                                                                            unsigned ln, qwen4::BlockSync& sync) {
	MtpWeights const* const w = params.weights;
	if (role == MtpKvRole::IdxKey) {
		matvec_store_f32<prims::Bf16Tile, static_cast<unsigned>(model::hidden)>(
		    w->idx_qk_proj, nullptr, 1.0F, x_smem, 32U + warp, ln, head_buf + static_cast<Count>(warp) * 16U);
		sync.sync();
		mtp_update_indexer_k_paged(params, head_buf, pos, warp, ln);
		return;
	}
	bool const is_k = role == MtpKvRole::Key;
	for (unsigned pass = 0U; pass < 2U; ++pass) {
		unsigned const rt = warp * 2U + pass;
		matvec_store_f32<DenseDecoder, static_cast<unsigned>(model::hidden)>(
		    is_k ? w->k_proj : w->v_proj, is_k ? w->k_scales : w->v_scales, 1.0F, x_smem, rt, ln, head_buf + static_cast<Count>(rt) * 16U);
	}
	sync.sync();
	if (warp == 0U) {
		float vals[8];
#pragma unroll
		for (unsigned i = 0U; i < 8U; ++i) { vals[i] = head_buf[ln * 8U + i]; }
		if (is_k) {
			qwen4::head_rmsnorm_rope_warp<static_cast<unsigned>(model::qsa_head_dim), 32U, model::NormScale::OnePlusWeight,
			                              qwen4::RopeLayout::ChunkedShuffle>(vals, w->k_norm, pos, ln);
		}
		qwen4::KvAddress const addr = MtpKvPool::resolve_address(params.block_tables, params.slot, pos);
		unsigned const is_v = is_k ? 0U : 1U;
		if (params.kv_format == model::KvFormat::Bf16) {
			MtpKvPool::store_kv_vector_warp<model::KvFormat::Bf16>(params.kv_pool, addr.phys_block, 0U, is_v, addr.in_block, vals, ln);
		} else {
			MtpKvPool::store_kv_vector_warp<model::KvFormat::Fp8E4m3>(params.kv_pool, addr.phys_block, 0U, is_v, addr.in_block, vals, ln);
		}
	}
}

/** Replicated 4-lane MTP input fusion (`fc_embedding` + `fc_hidden`, zero NVLink all-reduce). */
template<prims::WeightTileDecoder DenseDecoder, unsigned GridBlocks>
__attribute__((device, always_inline)) inline void
mtp_fuse_4lane_hc(MtpWeights const* w, unsigned tok_id, prims::Bf16 const* prev_hc_stream, prims::Bf16* e_proj, prims::Bf16* hc_stream,
                  prims::Bf16* x_smem, float* warp_partials, unsigned long long* cta_epochs, unsigned cta, unsigned long long& epoch,
                  qwen4::BlockSync& sync) {
	unsigned const warp = prims::warp_in_block(), ln = prims::lane();
	qwen4::rmsnorm_block256<static_cast<unsigned>(model::hidden), model::NormScale::OnePlusWeight, qwen4::NormDst::Shared>(
	    w->embed_tokens + static_cast<Count>(tok_id) * model::hidden, w->pre_fc_norm_embedding, x_smem, warp_partials, sync);
	if (cta < 64U && warp < 2U) {
		unsigned const rt = cta * 2U + warp;
		matvec_store_bf16<DenseDecoder, static_cast<unsigned>(model::hidden)>(w->fc_embedding, w->fc_embedding_scales, x_smem, rt, ln,
		                                                                      e_proj + static_cast<Count>(rt) * 16U);
	}
	qwen4::cluster_handoff<GridBlocks>(cta_epochs, cta, epoch);

	for (unsigned lane_c = 0U; lane_c < static_cast<unsigned>(model::hc_count); ++lane_c) {
		Count const lo = static_cast<Count>(lane_c) * model::hidden;
		qwen4::rmsnorm_block256<static_cast<unsigned>(model::hidden), model::NormScale::OnePlusWeight, qwen4::NormDst::Shared>(
		    prev_hc_stream + lo, w->pre_fc_norm_hidden + lo, x_smem, warp_partials, sync);
		if (cta < 64U && warp < 2U) {
			unsigned const rt = cta * 2U + warp;
			qwen4::emit_m16_vec(
			    qwen4::matvec_m16_tile<DenseDecoder, static_cast<unsigned>(model::hidden)>(w->fc_hidden, w->fc_hidden_scales, 1.0F, x_smem, rt, ln),
			    ln, [&] __attribute__((always_inline)) (unsigned r, float v) {
				    unsigned const idx = rt * 16U + r;
				    hc_stream[lo + idx] = prims::round_to_bf16(v + prims::widen(e_proj[idx]));
			    });
		}
		qwen4::cluster_handoff<GridBlocks>(cta_epochs, cta, epoch);
	}
}

/** Full 4-lane Hyper-Connection mixer on `hc_stream [8192]` with `HcInjectMode`. */
template<prims::WeightTileDecoder DenseDecoder, unsigned GridBlocks>
__attribute__((device, always_inline)) inline void
mtp_run_hc_mix(MtpHcWeights const& hc, prims::Bf16 const* hc_stream, prims::Bf16* hc_norm, prims::Bf16* hc_z, float* hc_inj,
               prims::Bf16* sub_in_out, prims::Bf16* x_hc_smem, float* warp_partials, unsigned long long* cta_epochs, unsigned cta,
               unsigned long long& epoch, qwen4::HcInjectMode inject_mode, qwen4::BlockSync& sync) {
	unsigned const tid = prims::thread_in_block(), warp = tid >> 5U, ln = tid & 31U;
	if (cta < static_cast<unsigned>(model::hc_count)) {
		Count const lo = static_cast<Count>(cta) * model::hidden;
		qwen4::rmsnorm_block256<static_cast<unsigned>(model::hidden), model::NormScale::OnePlusWeight, qwen4::NormDst::Global>(
		    hc_stream + lo, hc.norm_weight + lo, hc_norm + lo, warp_partials, sync);
	}
	qwen4::cluster_handoff<GridBlocks>(cta_epochs, cta, epoch);

	if (cta < 8U) {
		load_bf16_vec_256(x_hc_smem, hc_norm, static_cast<unsigned>(model::hc_hidden), tid);
		if (warp < 2U) {
			unsigned const rt = cta * 2U + warp;
			qwen4::emit_m16_vec(
			    qwen4::matvec_m16_tile<DenseDecoder, static_cast<unsigned>(model::hc_hidden)>(hc.w_down, hc.w_down_scales, 1.0F, x_hc_smem, rt, ln),
			    ln, [&] __attribute__((always_inline)) (unsigned r, float v) { hc_z[rt * 16U + r] = prims::round_to_bf16(prims::sfu::fast_silu(v * 0.25F)); });
		}
	} else if (inject_mode == qwen4::HcInjectMode::Enabled && cta < 12U) {
		unsigned const lane_c = cta - 8U;
		prims::Bf16 const* const w_row = hc.w_inj + static_cast<Count>(lane_c) * model::hc_hidden;
		float dot = 0.0F;
		for (unsigned idx = tid; idx < static_cast<unsigned>(model::hc_hidden); idx += 256U) {
			dot = __builtin_fmaf(prims::widen(w_row[idx]), prims::widen(hc_norm[idx]), dot);
		}
		float const total = prims::block_sum_f32<8U>(dot, warp_partials, sync);
		if (tid == 0U) {
			hc_inj[lane_c] = 2.0F * prims::sfu::fast_sigmoid(total * 0.25F);
		}
	}
	qwen4::cluster_handoff<GridBlocks>(cta_epochs, cta, epoch);

	if (cta < 64U) {
		if (tid < static_cast<unsigned>(model::hc_lowrank)) {
			x_hc_smem[tid] = hc_z[tid];
		}
		sync.sync();
		if (warp < 2U) {
			unsigned const col_rt = cta * 2U + warp, d_top = col_rt * 16U + (ln >> 2U), d_bot = d_top + 8U;
			float sum_top = 0.0F, sum_bot = 0.0F;
#pragma unroll
			for (unsigned lc = 0U; lc < static_cast<unsigned>(model::hc_count); ++lc) {
				prims::Accumulator const acc = qwen4::matvec_m16_tile<DenseDecoder, static_cast<unsigned>(model::hc_lowrank)>(
				    hc.w_up, hc.w_up_scales, 1.0F, x_hc_smem, lc * 128U + col_rt, ln);
				if ((ln & 3U) == 0U) {
					Count const lo = static_cast<Count>(lc) * model::hidden;
					sum_top = __builtin_fmaf(0.25F * prims::sfu::fast_sigmoid(acc.reg[0]), prims::widen(hc_norm[lo + d_top]), sum_top);
					sum_bot = __builtin_fmaf(0.25F * prims::sfu::fast_sigmoid(acc.reg[2]), prims::widen(hc_norm[lo + d_bot]), sum_bot);
				}
			}
			if ((ln & 3U) == 0U) {
				sub_in_out[d_top] = prims::round_to_bf16(sum_top);
				sub_in_out[d_bot] = prims::round_to_bf16(sum_bot);
			}
		}
	}
	qwen4::cluster_handoff<GridBlocks>(cta_epochs, cta, epoch);
}

/** Inline one-sided NVLink4 peer-only push into `remote_peer_inbox` + 4-lane HC injection + spare-CTA L2 prefetch. */
__attribute__((device, always_inline)) inline void
mtp_nvlink_allreduce_hc_inject(prims::Bf16 const* local_vec, prims::Bf16 const* local_peer_inbox, prims::Chunk* remote_peer_inbox,
                               float const* hc_inj, prims::Bf16* hc_stream, unsigned* peer_tile_flags, unsigned const* local_tile_flags,
                               void const* prefetch_target, Count prefetch_bytes, unsigned generation, unsigned cta, qwen4::BlockSync& sync) {
	unsigned const tid = prims::thread_in_block() & 255U;
	if (cta < static_cast<unsigned>(nvlink_tiles)) {
		bool const has_peer = remote_peer_inbox != nullptr && peer_tile_flags != nullptr && local_tile_flags != nullptr;
		if (has_peer) {
			auto const* const loc_chunks = aligned_ptr<prims::Chunk>(local_vec + static_cast<Count>(cta) * nvlink_tile_elems);
			prims::nvlink::PeerTilePush<nvlink_tile_bytes_m1> const pusher = {
			    .local_tile = nullptr, .peer_tile = remote_peer_inbox + static_cast<Count>(cta) * 32U, .peer_flag = peer_tile_flags + cta};
			if (tid < prims::nvlink::PeerTilePush<nvlink_tile_bytes_m1>::chunks) {
				pusher.store_peer_only_chunk(tid, prims::load(loc_chunks + tid, prims::policy<prims::Eviction::Last>()));
				prims::sync_warp();
				if (tid == 0U) { [[maybe_unused]] prims::PeerDrained const drained = pusher.publish(generation); }
			}
			[[maybe_unused]] prims::PeerArrived const arrived = prims::nvlink::await_peer_cta(local_tile_flags + cta, generation, tid, sync);
		}
		unsigned const idx = cta * static_cast<unsigned>(nvlink_tile_elems) + tid;
		float const y = prims::widen(local_vec[idx]) + (has_peer && local_peer_inbox != nullptr ? prims::widen(local_peer_inbox[idx]) : 0.0F);
#pragma unroll
		for (unsigned lc = 0U; lc < static_cast<unsigned>(model::hc_count); ++lc) {
			Count const off = static_cast<Count>(lc) * model::hidden + idx;
			hc_stream[off] = prims::round_to_bf16(__builtin_fmaf(hc_inj[lc], y, prims::widen(hc_stream[off])));
		}
	} else if (cta >= 64U && cta < 80U && tid == 0U && prefetch_target != nullptr && prefetch_bytes > 0U) {
		Count const slice_bytes = (prefetch_bytes / 16U) & ~Count{127U};
		if (slice_bytes > 0U) {
			prims::nvlink::staggered_l2_prefetch(
			    static_cast<unsigned char const*>(prefetch_target) + static_cast<Count>(cta - 64U) * slice_bytes, slice_bytes);
		}
	}
}

/** KV-only catch-up on accepted tokens: replicated 4-lane HC fusion + `attn_hc` pre-mix + paged K/V & Indexer K writes. */
template<prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void hadal_mtp_kv_catchup_impl(MtpParams const& params) {
	unsigned const tid = prims::thread_in_block();
	if (tid >= static_cast<unsigned>(mtp_catchup_budget.threads) || params.catchup_count == 0U) {
		return;
	}
	auto& smem = prims::shared_layout<mtp_catchup_budget, MtpCatchupShared>();
	unsigned const cta = prims::block(), warp = tid >> 5U, ln = tid & 31U;
	unsigned long long epoch = params.epoch_base;
	qwen4::BlockSync sync{};
	auto ws = [&] __attribute__((always_inline)) <class T>(Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto* const hc_stream = ws.template operator()<prims::Bf16>(mtp_workspace.hc_stream);
	auto* const sub_in = ws.template operator()<prims::Bf16>(mtp_workspace.sub_in);
	auto* const cta_epochs = ws.template operator()<unsigned long long>(mtp_workspace.cta_epochs);

	for (unsigned step = 0U; step < params.catchup_count; ++step) {
		unsigned const pos = params.start_pos + step;
		mtp_fuse_4lane_hc<DenseDecoder, mtp_catchup_grid_blocks>(
		    params.weights, params.catchup_tokens[step], params.catchup_hc_streams + static_cast<Count>(step) * model::hc_hidden,
		    ws.template operator()<prims::Bf16>(mtp_workspace.e_proj), hc_stream, smem.x_vec, smem.warp_partials, cta_epochs, cta, epoch, sync);
		mtp_run_hc_mix<DenseDecoder, mtp_catchup_grid_blocks>(
		    params.weights->attn_hc, hc_stream, ws.template operator()<prims::Bf16>(mtp_workspace.hc_norm),
		    ws.template operator()<prims::Bf16>(mtp_workspace.hc_z), ws.template operator()<float>(mtp_workspace.hc_inj), sub_in, smem.x_vec,
		    smem.warp_partials, cta_epochs, cta, epoch, qwen4::HcInjectMode::Disabled, sync);
		if (cta < 3U) {
			load_bf16_vec_256(smem.x_vec, sub_in, static_cast<unsigned>(model::hidden), tid);
			mtp_project_kv_and_idx_k<DenseDecoder>(params, smem.x_vec, smem.head_buf, pos, static_cast<MtpKvRole>(cta), warp, ln, sync);
		}
		qwen4::cluster_handoff<mtp_catchup_grid_blocks>(cta_epochs, cta, epoch);
	}
}

/** Native MTP (`blk.40`) adaptive `k = 1..6` draft step over compile-time `ExpertDecoder` and `DenseDecoder`. */
template<prims::WeightTileDecoder ExpertDecoder, prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void hadal_mtp_draft_step_impl(MtpParams const& params) {
	unsigned const tid = prims::thread_in_block();
	if (tid >= static_cast<unsigned>(mtp_draft_budget.threads)) {
		return;
	}
	auto& smem = prims::shared_layout<mtp_draft_budget, MtpDraftShared>();
	unsigned const cta = prims::block(), warp = tid >> 5U, ln = tid & 31U;
	unsigned long long epoch = params.epoch_base;
	qwen4::BlockSync sync{};
	unsigned const draft_k =
	    params.draft_k == 0U ? 1U : (params.draft_k > static_cast<unsigned>(mtp_max_k) ? static_cast<unsigned>(mtp_max_k) : params.draft_k);

	MtpWeights const* const w = params.weights;
	auto ws = [&] __attribute__((always_inline)) <class T>(Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto pws = [&] __attribute__((always_inline)) (Count off) -> prims::Chunk* {
		return params.peer_workspace != nullptr ? ws_ptr<prims::Chunk>(params.peer_workspace, off) : nullptr;
	};
	auto* const hc_stream = ws.template operator()<prims::Bf16>(mtp_workspace.hc_stream);
	auto* const hc_norm = ws.template operator()<prims::Bf16>(mtp_workspace.hc_norm);
	auto* const hc_z = ws.template operator()<prims::Bf16>(mtp_workspace.hc_z);
	auto* const hc_inj = ws.template operator()<float>(mtp_workspace.hc_inj);
	auto* const sub_in = ws.template operator()<prims::Bf16>(mtp_workspace.sub_in);
	auto* const q_vec = ws.template operator()<prims::Bf16>(mtp_workspace.q_vec);
	auto* const q_gate = ws.template operator()<prims::Bf16>(mtp_workspace.q_gate);
	auto* const idx_q = ws.template operator()<prims::Bf16>(mtp_workspace.idx_q);
	auto* const idx_scores = ws.template operator()<unsigned>(mtp_workspace.idx_scores);
	auto* const idx_top512 = ws.template operator()<unsigned>(mtp_workspace.idx_top512);
	auto* const split_out = ws.template operator()<float>(mtp_workspace.attn_split_out);
	auto* const split_lse = ws.template operator()<float>(mtp_workspace.attn_split_lse);
	auto* const top8_ids = ws.template operator()<unsigned>(mtp_workspace.top8_ids);
	auto* const top8_weights = ws.template operator()<float>(mtp_workspace.top8_weights);
	auto* const expert_inter = ws.template operator()<prims::Bf16>(mtp_workspace.expert_inter);
	auto* const routed_partials = ws.template operator()<float>(mtp_workspace.routed_partials);
	auto* const shared_partial = ws.template operator()<float>(mtp_workspace.shared_partial);
	auto* const proposed_tokens = ws.template operator()<unsigned>(mtp_workspace.proposed_tokens);
	auto* const cta_epochs = ws.template operator()<unsigned long long>(mtp_workspace.cta_epochs);

	constexpr unsigned H = static_cast<unsigned>(model::hidden), QH = static_cast<unsigned>(model::qsa_q_heads_per_card),
	                   HD = static_cast<unsigned>(model::qsa_head_dim), IdxD = static_cast<unsigned>(model::idx_head_dim),
	                   IdxBudget = static_cast<unsigned>(model::idx_budget_blocks), Splits = static_cast<unsigned>(mtp_split_k_splits),
	                   TopKExp = static_cast<unsigned>(model::top_k_experts), Inter = static_cast<unsigned>(model::moe_inter_per_card),
	                   Top64 = static_cast<unsigned>(mtp_top_k_merge);
	auto handoff = [&] __attribute__((always_inline)) () { qwen4::cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch); };
	qwen4::LmHeadPlanes const planes = make_lm_head_planes(w->screened_head);
	unsigned cur_tok = params.start_token;
	prims::Bf16 const* cur_hc = params.prev_hc_stream;

	for (unsigned step = 0U; step < draft_k; ++step) {
		unsigned const cur_pos = params.start_pos + step, gen_base = params.nvlink_generation + step * 3U;

		mtp_fuse_4lane_hc<DenseDecoder, mtp_draft_grid_blocks>(
		    w, cur_tok, cur_hc, ws.template operator()<prims::Bf16>(mtp_workspace.e_proj), hc_stream, smem.x_hc, smem.warp_partials, cta_epochs,
		    cta, epoch, sync);
		mtp_run_hc_mix<DenseDecoder, mtp_draft_grid_blocks>(
		    w->attn_hc, hc_stream, hc_norm, hc_z, hc_inj, sub_in, smem.x_hc, smem.warp_partials, cta_epochs, cta, epoch,
		    qwen4::HcInjectMode::Enabled, sync);
		load_bf16_vec_256(smem.x_hc, sub_in, H, tid);

		// Interleaved HF `[8 heads, 2 (Q, gate), 256]` Q+gate (CTAs 0..15), K (16), V (17), IdxQ (18..21), IdxK (22).
		if (cta < 16U) {
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const loc_rt = warp * 2U + pass;
				matvec_store_f32<DenseDecoder, H>(w->q_proj, w->q_scales, 1.0F, smem.x_hc, cta * 16U + loc_rt, ln, smem.head_buf + static_cast<Count>(loc_rt) * 16U);
			}
			sync.sync();
			if (warp == 0U) {
				float qv[8];
#pragma unroll
				for (unsigned i = 0U; i < 8U; ++i) { qv[i] = smem.head_buf[ln * 8U + i]; }
				if ((cta & 1U) == 0U) {
					qwen4::head_rmsnorm_rope_warp<HD, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(
					    qv, w->q_norm, cur_pos, ln);
				}
				prims::store(aligned_ptr<prims::Chunk>(((cta & 1U) == 0U ? q_vec : q_gate) + static_cast<Count>(cta >> 1U) * HD) + ln,
				             qwen4::pack_chunk_bf16(qv), prims::policy<prims::Eviction::Last>());
			}
		} else if (cta < 18U || cta == 22U) {
			MtpKvRole const role = cta == 16U ? MtpKvRole::Key : (cta == 17U ? MtpKvRole::Value : MtpKvRole::IdxKey);
			mtp_project_kv_and_idx_k<DenseDecoder>(params, smem.x_hc, smem.head_buf, cur_pos, role, warp, ln, sync);
		} else if (cta < 22U) {
			unsigned const ih = cta - 18U;
			matvec_store_f32<prims::Bf16Tile, H>(w->idx_qk_proj, nullptr, 1.0F, smem.x_hc, ih * 8U + warp, ln, smem.head_buf + static_cast<Count>(warp) * 16U);
			sync.sync();
			if (warp == 0U) {
				float iq[4];
#pragma unroll
				for (unsigned i = 0U; i < 4U; ++i) { iq[i] = smem.head_buf[ln * 4U + i]; }
				qwen4::head_rmsnorm_rope_warp<IdxD, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(
				    iq, w->idx_q_norm, cur_pos, ln);
				qwen4::store_bf16_quad(idx_q + static_cast<Count>(ih) * IdxD, ln, iq, prims::policy<prims::Eviction::Last>());
			}
		}
		handoff();

		unsigned const total_tokens = cur_pos + 1U, num_complete_blocks = total_tokens >> 2U, tail_tokens = total_tokens & 3U;
		unsigned const selected_blocks = num_complete_blocks > IdxBudget ? IdxBudget : num_complete_blocks;
		if (num_complete_blocks > IdxBudget) {
			for (unsigned i = tid; i < static_cast<unsigned>(model::idx_q_heads) * IdxD; i += 256U) {
				smem.phase.idx.q_smem[i / IdxD][i % IdxD] = prims::widen(idx_q[i]);
			}
			sync.sync();
			for (unsigned blk = cta * 8U + warp; blk < num_complete_blocks; blk += mtp_draft_grid_blocks * 8U) {
				unsigned const phys_blk = params.block_tables[static_cast<Count>(params.slot) * model::kv_table_blocks + (blk >> 4U)];
				unsigned const sb = qwen4::score_indexer_block_warp(
				    smem.phase.idx.q_smem, params.idx_k_pool + MtpKvPool::idx_k_elem_offset(phys_blk, 0U, blk & 15U), ln);
				if (ln == 0U) { idx_scores[blk] = sb; }
			}
			handoff();
		}
		if (cta == 0U) {
			[[maybe_unused]] unsigned const emitted = qwen4::select_top512_radix(
			    smem.phase.idx.radix, idx_scores, num_complete_blocks, tid, warp, ln, sync,
			    [&] __attribute__((always_inline)) (unsigned out_i, unsigned blk_id) { idx_top512[out_i] = blk_id; });
		}
		handoff();

		unsigned const total_sel = selected_blocks * 4U + tail_tokens;
		if (cta < Splits) {
			for (unsigned idx = tid; idx < QH * HD; idx += 256U) { smem.phase.kv.q_smem[idx] = prims::widen(q_vec[idx]); }
			sync.sync();
			unsigned const tps = (total_sel + Splits - 1U) / Splits, k_start = cta * tps, k_end = (k_start + tps) < total_sel ? (k_start + tps) : total_sel;
			float m_run = neg_inf_score, l_run = 0.0F, o_reg[8]{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
			for (unsigned tb = k_start; tb < k_end; tb += 8U) {
				unsigned const tn = (k_end - tb) < 8U ? (k_end - tb) : 8U;
				for (unsigned j = 0U; j < tn; ++j) {
					unsigned const si = tb + j, abs_tok = si < selected_blocks * 4U ? (idx_top512[si >> 2U] * 4U + (si & 3U)) : (num_complete_blocks * 4U + (si - selected_blocks * 4U));
					mtp_load_kv_paged(params, smem.phase.kv.k_tile + static_cast<Count>(j) * HD, abs_tok, 0U, tid, 256U);
					mtp_load_kv_paged(params, smem.phase.kv.v_tile + static_cast<Count>(j) * HD, abs_tok, 1U, tid, 256U);
				}
				sync.sync();
				float const* const qh = smem.phase.kv.q_smem + static_cast<Count>(warp) * HD;
				for (unsigned j = 0U; j < tn; ++j) {
					prims::Bf16 const* const kj = smem.phase.kv.k_tile + static_cast<Count>(j) * HD;
					prims::Bf16 const* const vj = smem.phase.kv.v_tile + static_cast<Count>(j) * HD;
					float pd = 0.0F;
#pragma unroll
					for (unsigned r = 0U; r < 8U; ++r) { pd = __builtin_fmaf(qh[ln + r * 32U], prims::widen(kj[ln + r * 32U]), pd); }
					constexpr float qk_scale_log2 = 0.0625F * prims::sfu::log2_e;
					float const sc = prims::warp_sum(pd) * qk_scale_log2, m_new = __builtin_fmaxf(sc, m_run);
					float const alpha = m_run > neg_inf_score * 0.5F ? prims::sfu::ex2_approx(m_run - m_new) : 0.0F, wj = prims::sfu::ex2_approx(sc - m_new);
#pragma unroll
					for (unsigned r = 0U; r < 8U; ++r) { o_reg[r] = __builtin_fmaf(wj, prims::widen(vj[ln + r * 32U]), o_reg[r] * alpha); }
					l_run = l_run * alpha + wj; m_run = m_new;
				}
				sync.sync();
			}
			Count const oi = static_cast<Count>(cta) * QH + warp;
			if (ln == 0U) { split_lse[oi * 2U] = m_run; split_lse[oi * 2U + 1U] = l_run; }
#pragma unroll
			for (Count r = 0U; r < 8U; ++r) { split_out[oi * HD + ln + r * 32U] = o_reg[r]; }
		}
		handoff();

		if (cta < QH) {
			Count const qh = cta;
			float const merged = qwen4::split_kv_online_merge<Splits>(
			    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_lse[(static_cast<Count>(s) * QH + qh) * 2U]; },
			    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_lse[(static_cast<Count>(s) * QH + qh) * 2U + 1U]; },
			    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_out[(static_cast<Count>(s) * QH + qh) * HD + tid]; });
			q_vec[qh * HD + tid] = prims::round_to_bf16(merged * prims::sfu::fast_sigmoid(prims::widen(q_gate[qh * HD + tid])));
		}
		handoff();

		auto* const o_local = ws.template operator()<prims::Bf16>(mtp_workspace.o_local);
		load_bf16_vec_256(smem.x_hc, q_vec, H, tid);
		if (cta < 64U && warp < 2U) {
			unsigned const rt = cta * 2U + warp;
			matvec_store_bf16<DenseDecoder, H>(w->o_proj, w->o_scales, smem.x_hc, rt, ln, o_local + rt * 16U);
		}
		handoff();
		mtp_nvlink_allreduce_hc_inject(o_local, ws.template operator()<prims::Bf16>(mtp_workspace.o_peer), pws(mtp_workspace.o_peer), hc_inj,
		                               hc_stream, params.peer_tile_flags, params.local_tile_flags, w->router_proj, 4096U, gen_base + 0U, cta, sync);
		handoff();

		mtp_run_hc_mix<DenseDecoder, mtp_draft_grid_blocks>(
		    w->mlp_hc, hc_stream, hc_norm, hc_z, hc_inj, sub_in, smem.x_hc, smem.warp_partials, cta_epochs, cta, epoch,
		    qwen4::HcInjectMode::Enabled, sync);
		load_bf16_vec_256(smem.x_hc, sub_in, H, tid);
		auto* const router_logits = ws.template operator()<float>(mtp_workspace.router_logits);
		if (cta < 16U && warp == 0U) {
			matvec_store_f32<prims::Bf16Tile, H>(w->router_proj, nullptr, 1.0F, smem.x_hc, cta, ln, router_logits + cta * 16U);
		}
		handoff();
		if (cta == 0U && warp == 0U) {
			qwen4::moe_router_top8_softmax_warp(router_logits, ln, [&] __attribute__((always_inline)) (unsigned k, unsigned eid, float wt) {
				top8_ids[k] = eid; top8_weights[k] = wt;
			});
		}
		handoff();

		auto* const shared_gate_scalar = ws.template operator()<float>(mtp_workspace.shared_gate_scalar);
		if (cta < TopKExp) {
			unsigned const eid = top8_ids[cta];
			qwen4::ExpertWeightSlice const gs = qwen4::select_expert_weights<ExpertDecoder, Inter, H>(w->expert_gate_w, w->expert_gate_scales, w->expert_gate_scale2, eid);
			qwen4::ExpertWeightSlice const us = qwen4::select_expert_weights<ExpertDecoder, Inter, H>(w->expert_up_w, w->expert_up_scales, w->expert_up_scale2, eid);
			mtp_swiglu_proj<ExpertDecoder>(gs.w, gs.scales, gs.scale2, us.w, us.scales, us.scale2, smem.x_hc, expert_inter + static_cast<Count>(cta) * Inter, warp, ln);
		} else if (cta == TopKExp) {
			float gp = 0.0F;
			for (unsigned idx = tid; idx < H; idx += 256U) { gp = __builtin_fmaf(prims::widen(w->shared_gate_vec[idx]), prims::widen(smem.x_hc[idx]), gp); }
			float const gd = prims::block_sum_f32<8U>(gp, smem.warp_partials, sync);
			if (tid == 0U) { *shared_gate_scalar = prims::sfu::fast_sigmoid(gd); }
			mtp_swiglu_proj<DenseDecoder>(w->shared_gate_proj, w->shared_gate_scales, 1.0F, w->shared_up_proj, w->shared_up_scales, 1.0F,
			                              smem.x_hc, expert_inter + static_cast<Count>(TopKExp) * Inter, warp, ln);
		}
		handoff();

		if (cta < 64U) {
			unsigned const slot_k = cta >> 3U, slice = cta & 7U;
			smem.x_hc[tid] = expert_inter[static_cast<Count>(slot_k) * Inter + tid];
			sync.sync();
			qwen4::ExpertWeightSlice const ds = qwen4::select_expert_weights<ExpertDecoder, H, Inter>(w->expert_down_w, w->expert_down_scales, w->expert_down_scale2, top8_ids[slot_k]);
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const rt = slice * 16U + warp * 2U + pass;
				matvec_store_f32<ExpertDecoder, Inter>(ds.w, ds.scales, ds.scale2, smem.x_hc, rt, ln, routed_partials + static_cast<Count>(slot_k) * H + rt * 16U);
			}
		} else {
			smem.x_hc[tid] = expert_inter[static_cast<Count>(TopKExp) * Inter + tid];
			sync.sync();
			float const g_s = *shared_gate_scalar;
			unsigned const rt = (cta - 64U) * 8U + warp;
			qwen4::emit_m16_vec(qwen4::matvec_m16_tile<DenseDecoder, Inter>(w->shared_down_proj, w->shared_down_scales, 1.0F, smem.x_hc, rt, ln),
			                    ln, [&] __attribute__((always_inline)) (unsigned r, float v) { shared_partial[rt * 16U + r] = v * g_s; });
		}
		handoff();

		if (cta < static_cast<unsigned>(nvlink_tiles)) {
			unsigned const idx = cta * static_cast<unsigned>(nvlink_tile_elems) + tid;
			float acc_sum = shared_partial[idx];
#pragma unroll
			for (unsigned k = 0U; k < TopKExp; ++k) { acc_sum = __builtin_fmaf(top8_weights[k], routed_partials[static_cast<Count>(k) * H + idx], acc_sum); }
			prims::Bf16 const local_bf16 = prims::round_to_bf16(acc_sum);
			float const y_local = prims::widen(local_bf16);
			prims::Chunk* const remote_moe_peer = pws(mtp_workspace.moe_peer);
			bool const has_peer = remote_moe_peer != nullptr && params.peer_tile_flags != nullptr && params.local_tile_flags != nullptr;
			if (has_peer) {
				smem.x_hc[tid] = local_bf16;
				sync.sync();
				prims::nvlink::PeerTilePush<nvlink_tile_bytes_m1> const pusher = {
				    .local_tile = nullptr, .peer_tile = remote_moe_peer + static_cast<Count>(cta) * 32U, .peer_flag = params.peer_tile_flags + cta};
				if (tid < prims::nvlink::PeerTilePush<nvlink_tile_bytes_m1>::chunks) {
					pusher.store_peer_only_chunk(tid, prims::load_shared(prims::shared_address(smem.x_hc).plus(tid * 16U)));
					prims::sync_warp();
					if (tid == 0U) { [[maybe_unused]] prims::PeerDrained const drained = pusher.publish(gen_base + 1U); }
				}
				[[maybe_unused]] prims::PeerArrived const arrived = prims::nvlink::await_peer_cta(params.local_tile_flags + cta, gen_base + 1U, tid, sync);
			}
			auto const* const moe_peer = ws.template operator()<prims::Bf16>(mtp_workspace.moe_peer);
			float const y = y_local + (has_peer ? prims::widen(moe_peer[idx]) : 0.0F);
#pragma unroll
			for (unsigned lc = 0U; lc < static_cast<unsigned>(model::hc_count); ++lc) {
				Count const off = static_cast<Count>(lc) * model::hidden + idx;
				hc_stream[off] = prims::round_to_bf16(__builtin_fmaf(hc_inj[lc], y, prims::widen(hc_stream[off])));
			}
		} else if (cta >= 64U && cta < 80U && tid == 0U && w->screened_head.hi4 != nullptr) {
			constexpr Count slice_bytes = (4096U / 16U) & ~Count{127U};
			prims::nvlink::staggered_l2_prefetch(
			    w->screened_head.hi4 + static_cast<Count>(cta - 64U) * (slice_bytes / sizeof(prims::Chunk)), slice_bytes);
		}
		handoff();

		auto* const h_out = ws.template operator()<prims::Bf16>(mtp_workspace.h_out);
		mtp_run_hc_mix<DenseDecoder, mtp_draft_grid_blocks>(
		    w->final_hc, hc_stream, hc_norm, hc_z, hc_inj, h_out, smem.x_hc, smem.warp_partials, cta_epochs, cta, epoch,
		    qwen4::HcInjectMode::Disabled, sync);
		load_bf16_vec_256(smem.x_hc, h_out, H, tid);

		auto* const cta_top64 = ws.template operator()<DraftCandidate>(mtp_workspace.cta_top64);
		if (cta < 64U) {
			unsigned const* const step_mask = params.grammar_mask == nullptr ? nullptr : (params.grammar_mask + static_cast<Count>(step) * vocab_mask_words_32);
			screen_draft_slot<Top64>(planes, smem.x_hc, cta, step_mask, ws.template operator()<float>(mtp_workspace.screen_approx),
			                         ws.template operator()<float>(mtp_workspace.screen_upper), smem.phase.lm.top64_buf,
			                         cta_top64 + static_cast<Count>(cta) * Top64, smem.phase.lm.norm_l1_warp, smem.phase.lm.norm_l2_warp,
			                         smem.warp_partials, tid, warp, ln, sync);
		}
		handoff();

		if (cta == 0U) {
			auto* const local_top64 = ws.template operator()<DraftCandidate>(mtp_workspace.local_top64);
			auto* const global_top64 = ws.template operator()<DraftCandidate>(mtp_workspace.global_top64);
			if (tid == 0U) {
				qwen4::reduce_cta_topk<Top64>(local_top64, smem.phase.lm.tmp_buf, cta_top64, 64U,
				                              [] __attribute__((always_inline)) (DraftCandidate a, DraftCandidate b) -> bool { return ranks_before(a, b); });
			}
			sync.sync();
			qwen4::nvlink_exchange_and_merge_topk_coop<Top64, 512U>(
			    local_top64, ws.template operator()<DraftCandidate>(mtp_workspace.peer_top64), global_top64, pws(mtp_workspace.peer_top64),
			    params.peer_top64_sentinel, params.local_top64_sentinel, gen_base + 2U, 1U, tid);
			if (tid == 0U) {
				MtpStepDistribution& dist = ws.template operator()<MtpStepDistribution>(mtp_workspace.distributions)[step];
				for (unsigned i = 0U; i < Top64; ++i) {
					dist.candidates[i] = global_top64[i];
					smem.phase.lm.scores[i] = global_top64[i].score;
					if (params.draft_candidates_out != nullptr) {
						params.draft_candidates_out[static_cast<Count>(step) * Top64 + i] = {.logit = global_top64[i].score, .id = static_cast<int>(global_top64[i].token_id)};
					}
				}
				sample_draft_topk<Top64>(smem.phase.lm.scores, global_top64, params.sampling_mode, params.temperature, params.seed, params.request_id,
				                         cur_pos + 1U, step, smem.phase.lm.top64_weights, dist.prob_q, dist.chosen_index, dist.chosen_token,
				                         dist.chosen_prob_q, dist.total_mass);
				proposed_tokens[step] = dist.chosen_token;
				if (params.draft_tokens_out != nullptr) { params.draft_tokens_out[step] = static_cast<int>(dist.chosen_token); }
			}
		}
		handoff();
		cur_tok = proposed_tokens[step];
		cur_hc = hc_stream;
	}
	if (cta == 0U && tid == 0U) { proposed_tokens[mtp_max_k] = draft_k; }
}

#endif

}
