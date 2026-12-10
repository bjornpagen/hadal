// SPDX-License-Identifier: AGPL-3.0-only
//
// Native Qwen4 Multi-Token Prediction (`blk.40` — 1 QSA + 256 routed experts + shared expert, TP2 sharded) sm_86
// PTX 9.3 implementation:
// - `hadal_mtp_kv_catchup`: KV-only catch-up on accepted tokens (computes ONLY QSA K/V + Indexer K, skipping FFN/head);
// - `hadal_mtp_draft_step_impl<ExpertDecoder, DenseDecoder>`: adaptive `k = 1..6` autoregressive loop parameterized at
//   compile time over Tier A (`NvFp4Tile`) and Tier B (`Fp8E4m3Tile`), with inline `NVLinkOneSided` tile push,
//   1.5us-staggered spare-CTA L2 prefetch, deterministic top-512 QSA indexer, full-248K screened `lm_head`, and
//   optional 32-bit warp-broadcast grammar draft-masking.
#pragma once

#include "prims/fp8_e4m3.h"
#include "prims/int8_tile.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/numeric.h"
#include "prims/nvfp4.h"
#include "prims/nvlink.h"
#include "prims/reduce.h"
#include "prims/rope.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/sync.h"
#include "prims/thread.h"
#include "prims/tile_decode.h"
#include "qwen4_draft/common.h"
#include "qwen4_draft/layout.h"
#include "sampling/exp.h"
#include "sampling/philox.h"

namespace engine::device::qwen4_draft {

/** Shared-memory layout for `hadal_mtp_kv_catchup` (fits strictly within 24 KiB, zero internal padding). */
struct alignas(128) MtpCatchupShared {
	prims::Bf16 x_vec[df2_hidden];
	float k_buf[mtp_head_dim];
	float v_buf[mtp_head_dim];
	float idx_k_buf[mtp_idx_head_dim];
	float warp_partials[32];
};

static_assert(sizeof(MtpCatchupShared) <= static_cast<Count>(mtp_catchup_budget.shared_bytes),
              "MtpCatchupShared must fit within mtp_catchup_budget");

/** Shared-memory layout for `hadal_mtp_draft_step_tier_{a,b}` (fits strictly within 48 KiB, zero unions, zero padding). */
struct alignas(128) MtpDraftShared {
	float kv_q_smem[mtp_q_heads_per_card * mtp_head_dim];
	prims::Bf16 x_vec[df2_hidden];
	prims::Bf16 kv_k_tile[8 * mtp_head_dim];
	prims::Bf16 kv_v_tile[8 * mtp_head_dim];
	float idx_top_scores[mtp_idx_budget_blocks];
	unsigned idx_top_ids[mtp_idx_budget_blocks];
	float router_smem[mtp_num_experts];
	DraftCandidate top64_buf[mtp_top_k_merge * 2U];
	float expert_inter[mtp_moe_inter_per_card];
	float head_buf[mtp_head_dim];
	double top64_weights[mtp_top_k_merge];
	float warp_partials[64];
};

static_assert(sizeof(MtpDraftShared) <= static_cast<Count>(mtp_draft_budget.shared_bytes),
              "MtpDraftShared must fit within mtp_draft_budget");

/** Builds a column-0 `BFragment` for `M = 1` tensor-core matvec from `x_smem[k_base .. k_base + 15]`. */
[[nodiscard]] __attribute__((device, always_inline)) inline auto load_vec_b_fragment(prims::Bf16 const* x_smem, unsigned k_base,
                                                                                     unsigned ln) -> prims::BFragment {
	prims::BFragment b = {.reg = {0U, 0U}};
	if (ln < 4U) {
		unsigned const k0 = k_base + 2U * ln;
		unsigned const k8 = k0 + 8U;
		b.reg[0] = prims::pack(x_smem[k0], x_smem[k0 + 1U]).bits;
		b.reg[1] = prims::pack(x_smem[k8], x_smem[k8 + 1U]).bits;
	}
	return b;
}

/**
 * Compile-time-dispatched tensor-core matvec (`16` output rows x `KDim` cols) over any `WeightTileDecoder`:
 * - `Bf16Tile`: 1 k16 step per 16-byte chunk;
 * - `Int8PerChanTile`: 2 k16 steps per chunk + per-output-channel FP32 epilogue scales;
 * - `Fp8E4m3Tile`: 2 k16 steps per chunk + 128x128 FP32 block-scale accumulation;
 * - `NvFp4Tile`: 4 k16 steps per chunk + group-16 E4M3 step scales + per-tensor `scale_2` epilogue.
 */
template<prims::WeightTileDecoder Decoder, unsigned KDim>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
mtp_matvec_m16_tile(prims::Chunk const* w_base, void const* scales_ptr, float scale_2, prims::Bf16 const* x_smem, unsigned rt,
                    unsigned ln) -> prims::Accumulator {
	static_assert(KDim % 128U == 0U, "matvec K dimension is a multiple of 128 for all tile decoders");
	constexpr unsigned chunks_per_row_tile = KDim / static_cast<unsigned>(Decoder::tile_k_per_chunk);
	auto const once = prims::policy<prims::Eviction::First>();
	unsigned const g = ln >> 2U;

	if constexpr (Decoder::bits_per_element == 4) {
		// Tier A NVFP4: 4 k16 steps per chunk (`K = 64`), 16 E4M3 group scales per k16 tile, per-tensor `scale_2`.
		auto const* const g_scales = static_cast<prims::E4m3 const*>(scales_ptr);
		constexpr unsigned k16_tiles = KDim / 16U;
		prims::Accumulator total = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		for (unsigned c = 0U; c < chunks_per_row_tile; ++c) {
			prims::Chunk const wc = prims::load_constant(w_base + (static_cast<Count>(rt) * chunks_per_row_tile + c) * 32U + ln, once);
			typename Decoder::Decoded const dec = Decoder::decode(wc);
#pragma unroll
			for (int s = 0; s < Decoder::k_steps_per_chunk; ++s) {
				unsigned const ct = c * static_cast<unsigned>(Decoder::k_steps_per_chunk) + static_cast<unsigned>(s);
				Count const scale_base = (static_cast<Count>(rt) * k16_tiles + ct) * 16U;
				typename Decoder::StepScale const ss = {
				    .row_top = g_scales[scale_base + g],
				    .row_bottom = g_scales[scale_base + g + 8U],
				};
				prims::AFragment const a = Decoder::apply_step_scale(dec.step[s], ss);
				prims::BFragment const b = load_vec_b_fragment(x_smem, ct * 16U, ln);
				prims::mma(total, a, b);
			}
		}
		return Decoder::apply_epilogue(total, {.scale_2 = scale_2});
	} else if constexpr (Decoder::bits_per_element == 8 && requires(typename Decoder::EpilogueScale s) { s.block_scale; }) {
		// Tier B Official FP8 E4M3: 2 k16 steps per chunk (`K = 32`), 128x128 FP32 block scale per 4 chunks.
		auto const* const b_scales = static_cast<float const*>(scales_ptr);
		constexpr unsigned k_blocks_128 = KDim / 128U;
		unsigned const scale_row = (rt * 16U) / 128U;
		prims::Accumulator total = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		for (unsigned kb = 0U; kb < k_blocks_128; ++kb) {
			prims::Accumulator blk = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
			for (unsigned sub = 0U; sub < 4U; ++sub) {
				unsigned const c = kb * 4U + sub;
				prims::Chunk const wc = prims::load_constant(w_base + (static_cast<Count>(rt) * chunks_per_row_tile + c) * 32U + ln, once);
				typename Decoder::Decoded const dec = Decoder::decode(wc);
#pragma unroll
				for (int s = 0; s < Decoder::k_steps_per_chunk; ++s) {
					unsigned const ct = c * static_cast<unsigned>(Decoder::k_steps_per_chunk) + static_cast<unsigned>(s);
					prims::BFragment const b = load_vec_b_fragment(x_smem, ct * 16U, ln);
					prims::mma(blk, dec.step[s], b);
				}
			}
			float const bs = b_scales[scale_row * k_blocks_128 + kb];
			prims::Accumulator const scaled = Decoder::apply_epilogue(blk, {.block_scale = bs});
			total.reg[0] += scaled.reg[0];
			total.reg[1] += scaled.reg[1];
			total.reg[2] += scaled.reg[2];
			total.reg[3] += scaled.reg[3];
		}
		return total;
	} else if constexpr (Decoder::bits_per_element == 8) {
		// Per-channel INT8 dense: 2 k16 steps per chunk (`K = 32`), per-row FP32 scales at epilogue.
		auto const* const row_scales = static_cast<float const*>(scales_ptr);
		prims::Accumulator total = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		for (unsigned c = 0U; c < chunks_per_row_tile; ++c) {
			prims::Chunk const wc = prims::load_constant(w_base + (static_cast<Count>(rt) * chunks_per_row_tile + c) * 32U + ln, once);
			typename Decoder::Decoded const dec = Decoder::decode(wc);
#pragma unroll
			for (int s = 0; s < Decoder::k_steps_per_chunk; ++s) {
				unsigned const ct = c * static_cast<unsigned>(Decoder::k_steps_per_chunk) + static_cast<unsigned>(s);
				prims::BFragment const b = load_vec_b_fragment(x_smem, ct * 16U, ln);
				prims::mma(total, dec.step[s], b);
			}
		}
		return Decoder::apply_epilogue(total, {.row_top = row_scales[rt * 16U + g], .row_bottom = row_scales[rt * 16U + g + 8U]});
	} else {
		// Lossless BF16: 1 k16 step per chunk (`K = 16`).
		prims::Accumulator total = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		for (unsigned c = 0U; c < chunks_per_row_tile; ++c) {
			prims::Chunk const wc = prims::load_constant(w_base + (static_cast<Count>(rt) * chunks_per_row_tile + c) * 32U + ln, once);
			typename Decoder::Decoded const dec = Decoder::decode(wc);
			prims::BFragment const b = load_vec_b_fragment(x_smem, c * 16U, ln);
			prims::mma(total, dec.step[0], b);
		}
		return total;
	}
}

/**
 * Inline one-sided NVLink4 all-reduce of one `[2048]` BF16 vector split into 8 tiles of 512 B (`PeerTilePush<512U>`):
 * - CTAs `0..7` push tiles `0..7` over NVLink4 and poll local sentinels, then sum `local + peer` (plus optional residual);
 * - Spare CTAs `64..79` (when present) sleep 1,500 ns and run `staggered_l2_prefetch` on `prefetch_target`!
 */
__attribute__((device, always_inline)) inline void
mtp_nvlink_allreduce_2048(prims::Bf16* local_vec, prims::Bf16 const* peer_recv_vec, prims::Bf16* out_vec,
                          prims::Bf16 const* residual_vec, prims::Chunk* peer_tile_inbox, unsigned* peer_tile_flags,
                          unsigned const* local_tile_flags, void const* prefetch_target, Count prefetch_bytes, unsigned generation,
                          unsigned cta) {
	unsigned const tid = prims::thread_in_block() & 255U;
	if (cta < static_cast<unsigned>(nvlink_tiles)) {
		unsigned const tile = cta;
		if (peer_tile_inbox != nullptr && peer_tile_flags != nullptr && local_tile_flags != nullptr) {
			/* SAFETY: each tile is 256 BF16 = 512 bytes = 32 16-byte chunks, 128-byte aligned. */
			auto* const local_chunks = reinterpret_cast<prims::Chunk*>(local_vec + static_cast<Count>(tile) * nvlink_tile_elems);
			prims::nvlink::PeerTilePush<nvlink_tile_bytes_m1> const pusher = {
			    .local_tile = local_chunks,
			    .peer_tile = peer_tile_inbox + static_cast<Count>(tile) * 32U,
			    .peer_flag = peer_tile_flags + tile,
			};
			if (tid < prims::nvlink::PeerTilePush<nvlink_tile_bytes_m1>::chunks) {
				auto const reused = prims::policy<prims::Eviction::Last>();
				pusher.store_chunk(tid, local_chunks[tid], reused);
			}
			prims::sync_block();
			if (tid == 0U) {
				pusher.publish(generation);
				prims::nvlink::poll_local_sentinel(local_tile_flags + tile, generation);
			}
		}
		prims::sync_block();

		// 256 threads sum the 256 BF16 elements of tile `tile` in FP32 with optional residual add.
		unsigned const idx = tile * static_cast<unsigned>(nvlink_tile_elems) + tid;
		float sum = prims::widen(local_vec[idx]);
		if (peer_tile_inbox != nullptr && peer_recv_vec != nullptr) {
			sum += prims::widen(peer_recv_vec[idx]);
		}
		if (residual_vec != nullptr) {
			sum += prims::widen(residual_vec[idx]);
		}
		out_vec[idx] = prims::round_to_bf16(sum);
	} else if (cta >= 64U && cta < 80U && tid == 0U && prefetch_target != nullptr && prefetch_bytes > 0U) {
		// 16 spare CTAs sleep 1,500 ns (avoiding NVLink memory-controller contention) then warm L2 for the next phase.
		Count const slice_bytes = (prefetch_bytes / 16U) & ~Count{127U};
		auto const* const base = static_cast<unsigned char const*>(prefetch_target);
		if (slice_bytes > 0U) {
			prims::nvlink::staggered_l2_prefetch(base + static_cast<Count>(cta - 64U) * slice_bytes, slice_bytes);
		}
	}
	prims::sync_block();
}

/** Writes one 256-dim MTP KV vector at `pos` into lossless BF16 or 5-op software E4M3 FP8 KV cache. */
__attribute__((device, always_inline)) inline void mtp_store_kv_token(void* kv_cache, float const* vec_smem, unsigned pos,
                                                                      model::KvFormat format) {
	unsigned const tid = prims::thread_in_block();
	if (format == model::KvFormat::Bf16) {
		auto* const dst = static_cast<prims::Bf16*>(kv_cache) + static_cast<Count>(pos) * mtp_head_dim;
		dst[tid] = prims::round_to_bf16(vec_smem[tid]);
	} else {
		// 5-op software E4M3 FP8 KV: 64 threads pack 4 FP32 values -> 4 standard E4M3FN bytes each (`256` B/tok).
		if (tid < 64U) {
			auto* const dst = static_cast<unsigned*>(kv_cache) + static_cast<Count>(pos) * 64U;
			unsigned const base = tid * 4U;
			dst[tid] = prims::pack_e4m3_x4(vec_smem[base + 0U], vec_smem[base + 1U], vec_smem[base + 2U], vec_smem[base + 3U]);
		}
	}
	prims::sync_block();
}

/** Loads one 256-dim MTP KV vector at `pos` from BF16 or 5-op software E4M3 FP8 KV cache into SMEM (`Eviction::First`). */
__attribute__((device, always_inline)) inline void mtp_load_kv_token(void const* kv_cache, prims::Bf16* dst_smem, unsigned pos,
                                                                     model::KvFormat format, unsigned tid_base, unsigned stride) {
	auto const once = prims::policy<prims::Eviction::First>();
	if (format == model::KvFormat::Bf16) {
		auto const* const src =
		    static_cast<prims::Chunk const*>(kv_cache) + static_cast<Count>(pos) * (mtp_head_dim / 8U);
		for (unsigned c = tid_base; c < 32U; c += stride) {
			prims::Chunk const ch = prims::load_constant(src + c, once);
			/* SAFETY: `dst_smem` is 128-byte aligned and holds 256 BF16 = 32 chunks. */
			auto* const dst_c = reinterpret_cast<prims::Chunk*>(dst_smem);
			dst_c[c] = ch;
		}
	} else {
		// 5-op bit-exact software E4M3FP8 -> BF16x2 register decode (`256` bytes = `16` chunks).
		auto const* const src = static_cast<prims::Chunk const*>(kv_cache) + static_cast<Count>(pos) * 16U;
		for (unsigned c = tid_base; c < 16U; c += stride) {
			prims::Chunk const ch = prims::load_constant(src + c, once);
#pragma unroll
			for (unsigned w = 0U; w < 4U; ++w) {
				prims::E4m3DecodedPairs const p = prims::decode_e4m3_x4(ch.word[w]);
				unsigned const out_base = (c * 4U + w) * 4U;
				dst_smem[out_base + 0U] = prims::first(p.lo);
				dst_smem[out_base + 1U] = prims::second(p.lo);
				dst_smem[out_base + 2U] = prims::first(p.hi);
				dst_smem[out_base + 3U] = prims::second(p.hi);
			}
		}
	}
}

/** Updates the 4-token Indexer K tail and appends a compressed block key on every 4th token (`(pos & 3) == 3`). */
__attribute__((device, always_inline)) inline void mtp_update_indexer_k(MtpWeights const* w, float* norm_buf,
                                                                        prims::Bf16* idx_k_tail, prims::Bf16* idx_k_cache,
                                                                        float* smem_partials, unsigned pos) {
	unsigned const tid = prims::thread_in_block() & 255U;
	unsigned const slot = pos & 3U;
	if (tid < static_cast<unsigned>(mtp_idx_head_dim)) {
		idx_k_tail[static_cast<Count>(slot) * mtp_idx_head_dim + tid] = prims::round_to_bf16(norm_buf[tid]);
	}
	prims::sync_block();

	if (slot != 3U) {
		return;
	}

	// Complete 4-token block: average the 4 tail vectors, apply `idx_k_norm`, and rotate at group-start `pos - 3`.
	float avg = 0.0F;
	if (tid < static_cast<unsigned>(mtp_idx_head_dim)) {
		avg = 0.25F * (prims::widen(idx_k_tail[0U * mtp_idx_head_dim + tid]) + prims::widen(idx_k_tail[1U * mtp_idx_head_dim + tid]) +
		               prims::widen(idx_k_tail[2U * mtp_idx_head_dim + tid]) + prims::widen(idx_k_tail[3U * mtp_idx_head_dim + tid]));
	}
	float const w_sq = prims::warp_sum(avg * avg);
	if (prims::lane() == 0U && prims::warp_in_block() < 4U) {
		smem_partials[prims::warp_in_block()] = w_sq;
	}
	prims::sync_block();

	float const total_sq = smem_partials[0] + smem_partials[1] + smem_partials[2] + smem_partials[3];
	float const inv_rms = prims::sfu::rsqrt_approx(total_sq * (1.0F / static_cast<float>(mtp_idx_head_dim)) + model::rms_eps);
	if (tid < static_cast<unsigned>(mtp_idx_head_dim)) {
		norm_buf[tid] = avg * inv_rms * (1.0F + prims::widen(w->idx_k_norm[tid]));
	}
	prims::sync_block();

	prims::Bf16* const blk_dst = idx_k_cache + static_cast<Count>(pos >> 2U) * mtp_idx_head_dim;
	unsigned const group_start = pos - 3U;
	if (tid < prims::rope::pairs) {
		prims::rope::Rotation const rot = prims::rope::rotation(group_start, tid);
		prims::rope::RotatedPair const turned = prims::rope::apply_pair(norm_buf[tid], norm_buf[tid + 32U], rot);
		blk_dst[tid] = prims::round_to_bf16(turned.lo);
		blk_dst[tid + 32U] = prims::round_to_bf16(turned.hi);
	} else if (tid >= 64U && tid < static_cast<unsigned>(mtp_idx_head_dim)) {
		blk_dst[tid] = prims::round_to_bf16(norm_buf[tid]);
	}
	prims::sync_block();
}

/**
 * KV-Only Catch-Up (`hadal_mtp_kv_catchup`): on accepted tokens from the previous verify step, computes ONLY
 * `mtp.fc` input fusion + QSA K/V cache writes + QSA Indexer K compressed-block updates, skipping Q, attention,
 * `o_proj`, MoE router/experts, and `lm_head` completely.
 */
__attribute__((device, always_inline)) inline void hadal_mtp_kv_catchup_impl(MtpParams const& params) {
	auto& smem = prims::shared_layout<mtp_catchup_budget, MtpCatchupShared>();
	unsigned const cta = prims::block();
	unsigned const tid = prims::thread_in_block();
	if (tid >= static_cast<unsigned>(mtp_catchup_budget.threads)) {
		return;
	}
	unsigned const warp = tid >> 5U;
	unsigned const ln = tid & 31U;
	unsigned const g = ln >> 2U;
	unsigned const t = ln & 3U;
	unsigned long long epoch = params.epoch_base;

	if (params.catchup_count == 0U) {
		return;
	}
	MtpWeights const* const w = params.weights;
	auto* const fc_local = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.fc_local);
	auto* const fc_peer = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.fc_peer);
	auto* const h_in = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.h_in);
	auto* const cta_epochs = workspace_ptr<unsigned long long>(params.workspace, mtp_workspace.cta_epochs);

	for (unsigned step = 0U; step < params.catchup_count; ++step) {
		unsigned const pos = params.start_pos + step;
		unsigned const tok_id = params.catchup_tokens[step];
		unsigned const gen = params.nvlink_generation + step;

		// 1. Card 0 norms `embed_tokens[tok_id]`, Card 1 norms `catchup_hiddens[step]`, then projects TP2 `mtp.fc` half.
		prims::Bf16 const* const fc_in_src = params.card == model::Card::Zero
		                                         ? (w->embed_tokens + static_cast<Count>(tok_id) * df2_hidden)
		                                         : (params.catchup_hiddens + static_cast<Count>(step) * df2_hidden);
		prims::Bf16 const* const fc_norm_w =
		    params.card == model::Card::Zero ? w->pre_fc_norm_embedding : w->pre_fc_norm_hidden;
		rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(fc_in_src, fc_norm_w, smem.x_vec, smem.warp_partials);

		// 64 CTAs compute 32 rows/CTA (2 m16 row tiles) of `mtp.fc` (`Int8PerChanTile`).
		if (warp < 2U) {
			unsigned const rt = cta * 2U + warp;
			prims::Accumulator const acc =
			    mtp_matvec_m16_tile<prims::Int8PerChanTile, static_cast<unsigned>(df2_hidden)>(w->fc_proj, w->fc_scales, 1.0F,
			                                                                                  smem.x_vec, rt, ln);
			if (t == 0U) {
				fc_local[rt * 16U + g] = prims::round_to_bf16(acc.reg[0]);
				fc_local[rt * 16U + g + 8U] = prims::round_to_bf16(acc.reg[2]);
			}
		}
		cluster_handoff<mtp_catchup_grid_blocks>(cta_epochs, cta, epoch);

		// Inline NVLink4 all-reduce of `h_in [2048]`.
		mtp_nvlink_allreduce_2048(fc_local, fc_peer, h_in, nullptr, params.peer_tile_inbox, params.peer_tile_flags,
		                          params.local_tile_flags, nullptr, 0U, gen, cta);
		cluster_handoff<mtp_catchup_grid_blocks>(cta_epochs, cta, epoch);

		// 2. Compute ONLY QSA K (`cta == 0`), QSA V (`cta == 1`), and Indexer K (`cta == 2`); skip Q/attn/FFN/head!
		if (cta < 3U) {
			for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
				smem.x_vec[idx] = h_in[idx];
			}
			prims::sync_block();

			if (cta == 0U) {
				// QSA K (`256` rows = 16 m16 tiles -> 2 tiles per warp) + `k_norm` + partial mRoPE (`rotary_dim = 64`).
				for (unsigned pass = 0U; pass < 2U; ++pass) {
					unsigned const rt = warp * 2U + pass;
					prims::Accumulator const acc =
					    mtp_matvec_m16_tile<prims::Int8PerChanTile, static_cast<unsigned>(df2_hidden)>(
					        w->k_proj, w->k_scales, 1.0F, smem.x_vec, rt, ln);
					if (t == 0U) {
						smem.k_buf[rt * 16U + g] = acc.reg[0];
						smem.k_buf[rt * 16U + g + 8U] = acc.reg[2];
					}
				}
				prims::sync_block();

				float const val = smem.k_buf[tid];
				float const w_sq = prims::warp_sum(val * val);
				if (ln == 0U) {
					smem.warp_partials[warp] = w_sq;
				}
				prims::sync_block();
				float total_sq = 0.0F;
#pragma unroll
				for (unsigned i = 0U; i < 8U; ++i) {
					total_sq += smem.warp_partials[i];
				}
				float const inv_rms = prims::sfu::rsqrt_approx(total_sq * (1.0F / static_cast<float>(mtp_head_dim)) + model::rms_eps);
				smem.k_buf[tid] = val * inv_rms * (1.0F + prims::widen(w->k_norm[tid]));
				prims::sync_block();

				if (tid < prims::rope::pairs) {
					prims::rope::Rotation const rot = prims::rope::rotation(pos, tid);
					prims::rope::RotatedPair const turned = prims::rope::apply_pair(smem.k_buf[tid], smem.k_buf[tid + 32U], rot);
					smem.k_buf[tid] = turned.lo;
					smem.k_buf[tid + 32U] = turned.hi;
				}
				prims::sync_block();
				mtp_store_kv_token(params.kv_cache_k, smem.k_buf, pos, params.kv_format);
			} else if (cta == 1U) {
				// QSA V (`256` rows = 16 m16 tiles -> 2 tiles per warp).
				for (unsigned pass = 0U; pass < 2U; ++pass) {
					unsigned const rt = warp * 2U + pass;
					prims::Accumulator const acc =
					    mtp_matvec_m16_tile<prims::Int8PerChanTile, static_cast<unsigned>(df2_hidden)>(
					        w->v_proj, w->v_scales, 1.0F, smem.x_vec, rt, ln);
					if (t == 0U) {
						smem.v_buf[rt * 16U + g] = acc.reg[0];
						smem.v_buf[rt * 16U + g + 8U] = acc.reg[2];
					}
				}
				prims::sync_block();
				mtp_store_kv_token(params.kv_cache_v, smem.v_buf, pos, params.kv_format);
			} else {
				// Indexer K (`128` rows = 8 m16 tiles starting at row 512 of `idx_qk_proj`, strictly BF16).
				unsigned const rt = 32U + warp;
				prims::Accumulator const acc =
				    mtp_matvec_m16_tile<prims::Bf16Tile, static_cast<unsigned>(df2_hidden)>(w->idx_qk_proj, nullptr, 1.0F, smem.x_vec, rt,
				                                                                            ln);
				if (t == 0U) {
					smem.idx_k_buf[warp * 16U + g] = acc.reg[0];
					smem.idx_k_buf[warp * 16U + g + 8U] = acc.reg[2];
				}
				prims::sync_block();
				mtp_update_indexer_k(w, smem.idx_k_buf, params.idx_k_tail, params.idx_k_cache, smem.warp_partials, pos);
			}
		}
		cluster_handoff<mtp_catchup_grid_blocks>(cta_epochs, cta, epoch);
	}
}

/**
 * Native MTP (`blk.40`) adaptive `k = 1..6` draft step parameterized at compile time over `ExpertDecoder`
 * (`NvFp4Tile` for Tier A, `Fp8E4m3Tile` for Tier B) and `DenseDecoder` (`Int8PerChanTile`).
 */
template<prims::WeightTileDecoder ExpertDecoder, prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void hadal_mtp_draft_step_impl(MtpParams const& params) {
	auto& smem = prims::shared_layout<mtp_draft_budget, MtpDraftShared>();
	unsigned const cta = prims::block();
	unsigned const tid = prims::thread_in_block();
	if (tid >= static_cast<unsigned>(mtp_draft_budget.threads)) {
		return;
	}
	unsigned const warp = tid >> 5U;
	unsigned const ln = tid & 31U;
	unsigned const g = ln >> 2U;
	unsigned const t = ln & 3U;
	unsigned long long epoch = params.epoch_base;

	unsigned const draft_k =
	    params.draft_k == 0U ? 1U : (params.draft_k > static_cast<unsigned>(mtp_max_k) ? static_cast<unsigned>(mtp_max_k) : params.draft_k);

	MtpWeights const* const w = params.weights;
	auto* const fc_local = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.fc_local);
	auto* const fc_peer = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.fc_peer);
	auto* const h_in = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.h_in);
	auto* const q_vec = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.q_vec);
	auto* const q_gate = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.q_gate);
	auto* const idx_q = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.idx_q);
	auto* const idx_scores = workspace_ptr<float>(params.workspace, mtp_workspace.idx_scores);
	auto* const idx_top512 = workspace_ptr<unsigned>(params.workspace, mtp_workspace.idx_top512);
	auto* const split_out = workspace_ptr<float>(params.workspace, mtp_workspace.attn_split_out);
	auto* const split_lse = workspace_ptr<float>(params.workspace, mtp_workspace.attn_split_lse);
	auto* const o_local = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.o_local);
	auto* const o_peer = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.o_peer);
	auto* const post_attn_h = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.post_attn_h);
	auto* const moe_norm_x = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.moe_norm_x);
	auto* const router_logits = workspace_ptr<float>(params.workspace, mtp_workspace.router_logits);
	auto* const top8_ids = workspace_ptr<unsigned>(params.workspace, mtp_workspace.top8_ids);
	auto* const top8_weights = workspace_ptr<float>(params.workspace, mtp_workspace.top8_weights);
	auto* const routed_partials = workspace_ptr<float>(params.workspace, mtp_workspace.routed_partials);
	auto* const shared_partial = workspace_ptr<float>(params.workspace, mtp_workspace.shared_partial);
	auto* const moe_local = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.moe_local);
	auto* const moe_peer = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.moe_peer);
	auto* const h_out = workspace_ptr<prims::Bf16>(params.workspace, mtp_workspace.h_out);
	auto* const screen_approx = workspace_ptr<float>(params.workspace, mtp_workspace.screen_approx);
	auto* const screen_upper = workspace_ptr<float>(params.workspace, mtp_workspace.screen_upper);
	auto* const cta_top64 = workspace_ptr<DraftCandidate>(params.workspace, mtp_workspace.cta_top64);
	auto* const local_top64 = workspace_ptr<DraftCandidate>(params.workspace, mtp_workspace.local_top64);
	auto* const peer_top64 = workspace_ptr<DraftCandidate>(params.workspace, mtp_workspace.peer_top64);
	auto* const global_top64 = workspace_ptr<DraftCandidate>(params.workspace, mtp_workspace.global_top64);
	auto* const distributions = workspace_ptr<MtpStepDistribution>(params.workspace, mtp_workspace.distributions);
	auto* const proposed_tokens = workspace_ptr<unsigned>(params.workspace, mtp_workspace.proposed_tokens);
	auto* const cta_epochs = workspace_ptr<unsigned long long>(params.workspace, mtp_workspace.cta_epochs);

	unsigned cur_tok = params.start_token;
	prims::Bf16 const* cur_hidden = params.prev_hidden;

	for (unsigned step = 0U; step < draft_k; ++step) {
		unsigned const cur_pos = params.start_pos + step;
		unsigned const gen_base = params.nvlink_generation + step * 4U;

		// Phase 1: Input fusion `mtp.fc([norm(embed), norm(hidden)])` + inline NVLink4 all-reduce.
		prims::Bf16 const* const fc_in =
		    params.card == model::Card::Zero ? (w->embed_tokens + static_cast<Count>(cur_tok) * df2_hidden) : cur_hidden;
		prims::Bf16 const* const fc_norm =
		    params.card == model::Card::Zero ? w->pre_fc_norm_embedding : w->pre_fc_norm_hidden;
		rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(fc_in, fc_norm, smem.x_vec, smem.warp_partials);

		if (cta < 64U && warp < 2U) {
			unsigned const rt = cta * 2U + warp;
			prims::Accumulator const acc =
			    mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(df2_hidden)>(w->fc_proj, w->fc_scales, 1.0F, smem.x_vec, rt, ln);
			if (t == 0U) {
				fc_local[rt * 16U + g] = prims::round_to_bf16(acc.reg[0]);
				fc_local[rt * 16U + g + 8U] = prims::round_to_bf16(acc.reg[2]);
			}
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		mtp_nvlink_allreduce_2048(fc_local, fc_peer, h_in, nullptr, params.peer_tile_inbox, params.peer_tile_flags,
		                          params.local_tile_flags, w->q_proj, 4096U, gen_base + 0U, cta);
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Load `h_in` into SMEM across every CTA for QSA Q/K/V and Indexer Q/K projections.
		for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
			smem.x_vec[idx] = h_in[idx];
		}
		prims::sync_block();

		// Phase 2: QSA Q+gate (CTAs 0..15), QSA K (CTA 16), QSA V (CTA 17), Indexer Q (CTAs 18..21), Indexer K (CTA 22).
		if (cta < 16U) {
			// CTAs 0..7 compute Q (8 heads x 256 = 2048), CTAs 8..15 compute Q_gate (2048).
			unsigned const head_idx = cta & 7U;
			bool const is_gate = cta >= 8U;
			unsigned const rt_base = cta * 16U;
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const rt = rt_base + warp * 2U + pass;
				prims::Accumulator const acc =
				    mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(df2_hidden)>(w->q_proj, w->q_scales, 1.0F, smem.x_vec, rt, ln);
				if (t == 0U) {
					smem.head_buf[(warp * 2U + pass) * 16U + g] = acc.reg[0];
					smem.head_buf[(warp * 2U + pass) * 16U + g + 8U] = acc.reg[2];
				}
			}
			prims::sync_block();

			if (!is_gate) {
				float const val = smem.head_buf[tid];
				float const w_sq = prims::warp_sum(val * val);
				if (ln == 0U) {
					smem.warp_partials[warp] = w_sq;
				}
				prims::sync_block();
				float total_sq = 0.0F;
#pragma unroll
				for (unsigned i = 0U; i < 8U; ++i) {
					total_sq += smem.warp_partials[i];
				}
				float const inv_rms = prims::sfu::rsqrt_approx(total_sq * (1.0F / static_cast<float>(mtp_head_dim)) + model::rms_eps);
				smem.head_buf[tid] = val * inv_rms * (1.0F + prims::widen(w->q_norm[tid]));
				prims::sync_block();

				if (tid < prims::rope::pairs) {
					prims::rope::Rotation const rot = prims::rope::rotation(cur_pos, tid);
					prims::rope::RotatedPair const turned = prims::rope::apply_pair(smem.head_buf[tid], smem.head_buf[tid + 32U], rot);
					smem.head_buf[tid] = turned.lo;
					smem.head_buf[tid + 32U] = turned.hi;
				}
				prims::sync_block();
				q_vec[head_idx * static_cast<unsigned>(mtp_head_dim) + tid] = prims::round_to_bf16(smem.head_buf[tid]);
			} else {
				q_gate[head_idx * static_cast<unsigned>(mtp_head_dim) + tid] = prims::round_to_bf16(smem.head_buf[tid]);
			}
		} else if (cta == 16U) {
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const rt = warp * 2U + pass;
				prims::Accumulator const acc =
				    mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(df2_hidden)>(w->k_proj, w->k_scales, 1.0F, smem.x_vec, rt, ln);
				if (t == 0U) {
					smem.head_buf[rt * 16U + g] = acc.reg[0];
					smem.head_buf[rt * 16U + g + 8U] = acc.reg[2];
				}
			}
			prims::sync_block();
			float const val = smem.head_buf[tid];
			float const w_sq = prims::warp_sum(val * val);
			if (ln == 0U) {
				smem.warp_partials[warp] = w_sq;
			}
			prims::sync_block();
			float total_sq = 0.0F;
#pragma unroll
			for (unsigned i = 0U; i < 8U; ++i) {
				total_sq += smem.warp_partials[i];
			}
			float const inv_rms = prims::sfu::rsqrt_approx(total_sq * (1.0F / static_cast<float>(mtp_head_dim)) + model::rms_eps);
			smem.head_buf[tid] = val * inv_rms * (1.0F + prims::widen(w->k_norm[tid]));
			prims::sync_block();
			if (tid < prims::rope::pairs) {
				prims::rope::Rotation const rot = prims::rope::rotation(cur_pos, tid);
				prims::rope::RotatedPair const turned = prims::rope::apply_pair(smem.head_buf[tid], smem.head_buf[tid + 32U], rot);
				smem.head_buf[tid] = turned.lo;
				smem.head_buf[tid + 32U] = turned.hi;
			}
			prims::sync_block();
			mtp_store_kv_token(params.kv_cache_k, smem.head_buf, cur_pos, params.kv_format);
		} else if (cta == 17U) {
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const rt = warp * 2U + pass;
				prims::Accumulator const acc =
				    mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(df2_hidden)>(w->v_proj, w->v_scales, 1.0F, smem.x_vec, rt, ln);
				if (t == 0U) {
					smem.head_buf[rt * 16U + g] = acc.reg[0];
					smem.head_buf[rt * 16U + g + 8U] = acc.reg[2];
				}
			}
			prims::sync_block();
			mtp_store_kv_token(params.kv_cache_v, smem.head_buf, cur_pos, params.kv_format);
		} else if (cta >= 18U && cta < 22U) {
			// Indexer Q (4 heads x 128, strictly BF16) + `idx_q_norm` + `rope64`.
			unsigned const ih = cta - 18U;
			unsigned const rt = ih * 8U + warp;
			prims::Accumulator const acc =
			    mtp_matvec_m16_tile<prims::Bf16Tile, static_cast<unsigned>(df2_hidden)>(w->idx_qk_proj, nullptr, 1.0F, smem.x_vec, rt, ln);
			if (t == 0U) {
				smem.head_buf[warp * 16U + g] = acc.reg[0];
				smem.head_buf[warp * 16U + g + 8U] = acc.reg[2];
			}
			prims::sync_block();
			float const v = tid < static_cast<unsigned>(mtp_idx_head_dim) ? smem.head_buf[tid] : 0.0F;
			float const w_sq = prims::warp_sum(v * v);
			if (ln == 0U && warp < 4U) {
				smem.warp_partials[warp] = w_sq;
			}
			prims::sync_block();
			float const total_sq = smem.warp_partials[0] + smem.warp_partials[1] + smem.warp_partials[2] + smem.warp_partials[3];
			float const inv_rms = prims::sfu::rsqrt_approx(total_sq * (1.0F / static_cast<float>(mtp_idx_head_dim)) + model::rms_eps);
			if (tid < static_cast<unsigned>(mtp_idx_head_dim)) {
				smem.head_buf[tid] = v * inv_rms * (1.0F + prims::widen(w->idx_q_norm[tid]));
			}
			prims::sync_block();
			prims::Bf16* const dst = idx_q + static_cast<Count>(ih) * mtp_idx_head_dim;
			if (tid < prims::rope::pairs) {
				prims::rope::Rotation const rot = prims::rope::rotation(cur_pos, tid);
				prims::rope::RotatedPair const turned = prims::rope::apply_pair(smem.head_buf[tid], smem.head_buf[tid + 32U], rot);
				dst[tid] = prims::round_to_bf16(turned.lo);
				dst[tid + 32U] = prims::round_to_bf16(turned.hi);
			} else if (tid >= 64U && tid < static_cast<unsigned>(mtp_idx_head_dim)) {
				dst[tid] = prims::round_to_bf16(smem.head_buf[tid]);
			}
		} else if (cta == 22U) {
			unsigned const rt = 32U + warp;
			prims::Accumulator const acc =
			    mtp_matvec_m16_tile<prims::Bf16Tile, static_cast<unsigned>(df2_hidden)>(w->idx_qk_proj, nullptr, 1.0F, smem.x_vec, rt, ln);
			if (t == 0U) {
				smem.head_buf[warp * 16U + g] = acc.reg[0];
				smem.head_buf[warp * 16U + g + 8U] = acc.reg[2];
			}
			prims::sync_block();
			mtp_update_indexer_k(w, smem.head_buf, params.idx_k_tail, params.idx_k_cache, smem.warp_partials, cur_pos);
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Phase 3: Replicated QSA Indexer scoring + deterministic top-512 block selection sorted ascending (`DET=1`).
		unsigned const total_tokens = cur_pos + 1U;
		unsigned const num_complete_blocks = total_tokens >> 2U;
		unsigned const tail_tokens = total_tokens & 3U;
		unsigned const selected_blocks =
		    num_complete_blocks > static_cast<unsigned>(mtp_idx_budget_blocks) ? static_cast<unsigned>(mtp_idx_budget_blocks)
		                                                                       : num_complete_blocks;

		if (num_complete_blocks > static_cast<unsigned>(mtp_idx_budget_blocks)) {
			// Score every completed 4-token block in parallel across 80 CTAs x 8 warps = 640 warps.
			constexpr float inv_sqrt_128 = 0.0883883476F;
			auto const once = prims::policy<prims::Eviction::First>();
			for (unsigned blk = cta * 8U + warp; blk < num_complete_blocks; blk += mtp_draft_grid_blocks * 8U) {
				prims::Bf16 const* const kb = params.idx_k_cache + static_cast<Count>(blk) * mtp_idx_head_dim;
				/* SAFETY: each 128-BF16 block key is 16 chunks, loaded 2 elements/lane x 2 passes with evict-first. */
				auto const* const kb_c = reinterpret_cast<prims::Chunk const*>(kb);
				prims::Chunk const c = prims::load_constant(kb_c + (ln >> 1U), once);
				unsigned const half_w = ln & 1U;
				unsigned const k_w0 = half_w == 0U ? c.word[0] : c.word[2];
				unsigned const k_w1 = half_w == 0U ? c.word[1] : c.word[3];
				float const k0 = prims::widen_first(prims::Bf16x2{.bits = k_w0});
				float const k1 = prims::widen_second(prims::Bf16x2{.bits = k_w0});
				float const k2 = prims::widen_first(prims::Bf16x2{.bits = k_w1});
				float const k3 = prims::widen_second(prims::Bf16x2{.bits = k_w1});
				unsigned const d_base = ln * 4U;

				float blk_score = 0.0F;
#pragma unroll
				for (unsigned ih = 0U; ih < static_cast<unsigned>(mtp_idx_q_heads); ++ih) {
					prims::Bf16 const* const qh = idx_q + static_cast<Count>(ih) * mtp_idx_head_dim + d_base;
					float dot = prims::widen(qh[0]) * k0 + prims::widen(qh[1]) * k1 + prims::widen(qh[2]) * k2 + prims::widen(qh[3]) * k3;
					float const head_dot = prims::warp_sum(dot);
					blk_score += head_dot > 0.0F ? head_dot : 0.0F;
				}
				if (ln == 0U) {
					idx_scores[blk] = blk_score * inv_sqrt_128;
				}
			}
			cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

			// CTA 0 deterministically selects top-512 blocks (ties -> lower block ID) and sorts IDs ascending.
			if (cta == 0U) {
				if (tid == 0U) {
					for (unsigned i = 0U; i < static_cast<unsigned>(mtp_idx_budget_blocks); ++i) {
						smem.idx_top_scores[i] = idx_scores[i];
						smem.idx_top_ids[i] = i;
					}
					// Find current minimum inside top-512 and replace whenever a higher-scoring block appears.
					unsigned min_pos = 0U;
					for (unsigned i = 1U; i < static_cast<unsigned>(mtp_idx_budget_blocks); ++i) {
						if (smem.idx_top_scores[i] < smem.idx_top_scores[min_pos] ||
						    (smem.idx_top_scores[i] == smem.idx_top_scores[min_pos] && smem.idx_top_ids[i] > smem.idx_top_ids[min_pos])) {
							min_pos = i;
						}
					}
					for (unsigned blk = static_cast<unsigned>(mtp_idx_budget_blocks); blk < num_complete_blocks; ++blk) {
						float const sc = idx_scores[blk];
						if (sc > smem.idx_top_scores[min_pos]) {
							smem.idx_top_scores[min_pos] = sc;
							smem.idx_top_ids[min_pos] = blk;
							min_pos = 0U;
							for (unsigned i = 1U; i < static_cast<unsigned>(mtp_idx_budget_blocks); ++i) {
								if (smem.idx_top_scores[i] < smem.idx_top_scores[min_pos] ||
								    (smem.idx_top_scores[i] == smem.idx_top_scores[min_pos] &&
								     smem.idx_top_ids[i] > smem.idx_top_ids[min_pos])) {
									min_pos = i;
								}
							}
						}
					}
				}
				prims::sync_block();

				// Parallel bitonic sort of 512 selected block IDs in strictly ascending order (`DET=1`).
				for (unsigned size = 2U; size <= 512U; size <<= 1U) {
					for (unsigned stride = size >> 1U; stride > 0U; stride >>= 1U) {
						unsigned const pair_lo = (tid & ~(stride - 1U)) * 2U + (tid & (stride - 1U));
						unsigned const pair_hi = pair_lo ^ stride;
						bool const ascending = (pair_lo & size) == 0U;
						unsigned const a = smem.idx_top_ids[pair_lo];
						unsigned const b = smem.idx_top_ids[pair_hi];
						if (ascending ? (a > b) : (a < b)) {
							smem.idx_top_ids[pair_lo] = b;
							smem.idx_top_ids[pair_hi] = a;
						}
						prims::sync_block();
					}
				}
				idx_top512[tid] = smem.idx_top_ids[tid];
				idx_top512[tid + 256U] = smem.idx_top_ids[tid + 256U];
			}
			cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);
		} else if (cta == 0U) {
			// Context <= 2,048 tokens: every completed block is included in ascending order.
			if (tid < selected_blocks) {
				idx_top512[tid] = tid;
			}
			if (tid + 256U < selected_blocks) {
				idx_top512[tid + 256U] = tid + 256U;
			}
			cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);
		} else {
			cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);
		}

		// Phase 4: Split-KV GQA-8 Attention (`8 Q / 1 KV x 256`) over `<= 2,051` selected tokens on CTAs `0..31`.
		unsigned const total_selected_tokens = selected_blocks * static_cast<unsigned>(mtp_idx_compress_ratio) + tail_tokens;
		if (cta < static_cast<unsigned>(mtp_split_k_splits)) {
			unsigned const split = cta;
			// Load all 8 Q heads x 256 dim into SMEM.
			for (unsigned idx = tid; idx < static_cast<unsigned>(mtp_q_heads_per_card * mtp_head_dim); idx += 256U) {
				smem.kv_q_smem[idx] = prims::widen(q_vec[idx]);
			}
			prims::sync_block();

			unsigned const toks_per_split = (total_selected_tokens + static_cast<unsigned>(mtp_split_k_splits) - 1U) /
			                                static_cast<unsigned>(mtp_split_k_splits);
			unsigned const k_start = split * toks_per_split;
			unsigned const k_end =
			    (k_start + toks_per_split) < total_selected_tokens ? (k_start + toks_per_split) : total_selected_tokens;
			constexpr float qsa_scale = 0.0625F; // 1 / sqrt(256)

			// 8 warps own 1 Q head each (`qh = warp`), 32 lanes own 8 head dims each (`d = ln + 32 * r`).
			float m_run = neg_inf_score;
			float l_run = 0.0F;
			float o_reg[8]{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

			for (unsigned tile_base = k_start; tile_base < k_end; tile_base += 8U) {
				unsigned const tile_n = (k_end - tile_base) < 8U ? (k_end - tile_base) : 8U;
				for (unsigned j = 0U; j < tile_n; ++j) {
					unsigned const sel_idx = tile_base + j;
					unsigned const abs_tok =
					    sel_idx < selected_blocks * 4U ? (idx_top512[sel_idx >> 2U] * 4U + (sel_idx & 3U))
					                                   : (num_complete_blocks * 4U + (sel_idx - selected_blocks * 4U));
					mtp_load_kv_token(params.kv_cache_k, smem.kv_k_tile + j * mtp_head_dim, abs_tok, params.kv_format, tid, 256U);
					mtp_load_kv_token(params.kv_cache_v, smem.kv_v_tile + j * mtp_head_dim, abs_tok, params.kv_format, tid, 256U);
				}
				prims::sync_block();

				float const* const qh = smem.kv_q_smem + static_cast<Count>(warp) * mtp_head_dim;
				for (unsigned j = 0U; j < tile_n; ++j) {
					prims::Bf16 const* const kj = smem.kv_k_tile + j * mtp_head_dim;
					prims::Bf16 const* const vj = smem.kv_v_tile + j * mtp_head_dim;
					float partial_dot = 0.0F;
#pragma unroll
					for (unsigned r = 0U; r < 8U; ++r) {
						unsigned const d = ln + r * 32U;
						partial_dot += qh[d] * prims::widen(kj[d]);
					}
					float const score = prims::warp_sum(partial_dot) * qsa_scale;
					float const m_new = score > m_run ? score : m_run;
					float const alpha = m_run > neg_inf_score * 0.5F ? prims::sfu::fast_exp(m_run - m_new) : 0.0F;
					float const w_j = prims::sfu::fast_exp(score - m_new);
#pragma unroll
					for (unsigned r = 0U; r < 8U; ++r) {
						unsigned const d = ln + r * 32U;
						o_reg[r] = o_reg[r] * alpha + w_j * prims::widen(vj[d]);
					}
					l_run = l_run * alpha + w_j;
					m_run = m_new;
				}
				prims::sync_block();
			}

			Count const out_idx = static_cast<Count>(split) * mtp_q_heads_per_card + warp;
			if (ln == 0U) {
				split_lse[out_idx * 2U] = m_run;
				split_lse[out_idx * 2U + 1U] = l_run;
			}
#pragma unroll
			for (Count r = 0U; r < 8U; ++r) {
				split_out[out_idx * mtp_head_dim + ln + r * 32U] = o_reg[r];
			}
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Deterministic fixed-order Split-KV reduction across splits 0..31 + fused sigmoid output gate -> `q_vec`.
		if (cta < static_cast<unsigned>(mtp_q_heads_per_card)) {
			Count const qh = cta;
			float global_max = neg_inf_score;
			for (Count s = 0U; s < mtp_split_k_splits; ++s) {
				float const m = split_lse[(s * mtp_q_heads_per_card + qh) * 2U];
				global_max = m > global_max ? m : global_max;
			}
			float total_l = 0.0F;
			float total_o = 0.0F;
			for (Count s = 0U; s < mtp_split_k_splits; ++s) {
				Count const idx = s * mtp_q_heads_per_card + qh;
				float const m = split_lse[idx * 2U];
				float const l = split_lse[idx * 2U + 1U];
				if (l > 0.0F) {
					float const sc = prims::sfu::fast_exp(m - global_max);
					total_l += l * sc;
					total_o += split_out[idx * mtp_head_dim + tid] * sc;
				}
			}
			float const inv_l = total_l > 0.0F ? prims::sfu::rcp_approx(total_l) : 0.0F;
			float const gate_val = prims::sfu::fast_sigmoid(prims::widen(q_gate[qh * static_cast<unsigned>(mtp_head_dim) + tid]));
			q_vec[qh * static_cast<unsigned>(mtp_head_dim) + tid] = prims::round_to_bf16(total_o * inv_l * gate_val);
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Phase 5: Row-parallel `o_proj` + inline NVLink4 push + 16 spare CTAs L2-prefetch router + residual add.
		for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
			smem.x_vec[idx] = q_vec[idx];
		}
		prims::sync_block();

		if (cta < 64U && warp < 2U) {
			unsigned const rt = cta * 2U + warp;
			prims::Accumulator const acc =
			    mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(df2_hidden)>(w->o_proj, w->o_scales, 1.0F, smem.x_vec, rt, ln);
			if (t == 0U) {
				o_local[rt * 16U + g] = prims::round_to_bf16(acc.reg[0]);
				o_local[rt * 16U + g + 8U] = prims::round_to_bf16(acc.reg[2]);
			}
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		mtp_nvlink_allreduce_2048(o_local, o_peer, post_attn_h, h_in, params.peer_tile_inbox, params.peer_tile_flags,
		                          params.local_tile_flags, w->router_proj, 4096U, gen_base + 1U, cta);
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Phase 6: Pre-MoE RMSNorm + Replicated BF16 Router (`256` experts) + Deterministic Top-8.
		rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(post_attn_h, w->post_attn_norm, smem.x_vec, smem.warp_partials);
		if (cta == 0U) {
			for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
				moe_norm_x[idx] = smem.x_vec[idx];
			}
		}
		if (cta < 16U && warp == 0U) {
			prims::Accumulator const acc =
			    mtp_matvec_m16_tile<prims::Bf16Tile, static_cast<unsigned>(df2_hidden)>(w->router_proj, nullptr, 1.0F, smem.x_vec, cta, ln);
			if (t == 0U) {
				router_logits[cta * 16U + g] = acc.reg[0];
				router_logits[cta * 16U + g + 8U] = acc.reg[2];
			}
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		if (cta == 0U) {
			float const logit = router_logits[tid];
			smem.router_smem[tid] = logit;
			float const w_max = prims::warp_max(logit);
			if (ln == 0U) {
				smem.warp_partials[warp] = w_max;
			}
			prims::sync_block();
			float max_r = smem.warp_partials[0];
#pragma unroll
			for (unsigned i = 1U; i < 8U; ++i) {
				max_r = smem.warp_partials[i] > max_r ? smem.warp_partials[i] : max_r;
			}
			float const prob_unnorm = prims::sfu::fast_exp(logit - max_r);
			smem.router_smem[tid] = prob_unnorm;
			float const w_sum = prims::warp_sum(prob_unnorm);
			if (ln == 0U) {
				smem.warp_partials[warp] = w_sum;
			}
			prims::sync_block();
			float sum_p = 0.0F;
#pragma unroll
			for (unsigned i = 0U; i < 8U; ++i) {
				sum_p += smem.warp_partials[i];
			}
			smem.router_smem[tid] = prob_unnorm * prims::sfu::rcp_approx(sum_p);
			prims::sync_block();

			// Deterministic Top-8 selection (ties broken strictly to lower expert ID) + renormalization.
			if (tid == 0U) {
				float top_sum = 0.0F;
				for (unsigned k = 0U; k < static_cast<unsigned>(mtp_top_k_experts); ++k) {
					unsigned best_e = 0U;
					float best_p = -1.0F;
					for (unsigned e = 0U; e < static_cast<unsigned>(mtp_num_experts); ++e) {
						float const pe = smem.router_smem[e];
						if (pe > best_p) {
							best_p = pe;
							best_e = e;
						}
					}
					top8_ids[k] = best_e;
					top8_weights[k] = best_p;
					smem.router_smem[best_e] = -2.0F;
					top_sum += best_p;
				}
				float const inv_top = top_sum > 0.0F ? prims::sfu::rcp_approx(top_sum) : 1.0F;
				for (unsigned k = 0U; k < static_cast<unsigned>(mtp_top_k_experts); ++k) {
					top8_weights[k] *= inv_top;
				}
			}
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Phase 7: Concurrent Routed Experts (CTAs 0..63: 8 CTAs/expert, `ExpertDecoder`) + Shared Expert (CTAs 64..79).
		for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
			smem.x_vec[idx] = moe_norm_x[idx];
		}
		prims::sync_block();

		if (cta < 64U) {
			unsigned const active_slot = cta >> 3U;
			unsigned const slice = cta & 7U;
			unsigned const expert_id = top8_ids[active_slot];
			MtpExpertWeights const& ew = w->routed_experts[expert_id];

			// Gate & Up (`256` cols/card = 16 m16 tiles -> 2 tiles/warp) fused with SiLU into `smem.expert_inter[256]`.
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const rt = warp * 2U + pass;
				prims::Accumulator const g_acc = mtp_matvec_m16_tile<ExpertDecoder, static_cast<unsigned>(df2_hidden)>(
				    ew.gate_w, ew.gate_scales, ew.gate_scale_2, smem.x_vec, rt, ln);
				prims::Accumulator const u_acc = mtp_matvec_m16_tile<ExpertDecoder, static_cast<unsigned>(df2_hidden)>(
				    ew.up_w, ew.up_scales, ew.up_scale_2, smem.x_vec, rt, ln);
				if (t == 0U) {
					smem.expert_inter[rt * 16U + g] = prims::sfu::fast_silu(g_acc.reg[0]) * u_acc.reg[0];
					smem.expert_inter[rt * 16U + g + 8U] = prims::sfu::fast_silu(g_acc.reg[2]) * u_acc.reg[2];
				}
			}
			prims::sync_block();
			smem.x_vec[tid] = prims::round_to_bf16(smem.expert_inter[tid]);
			prims::sync_block();

			// Down projection (`2048` rows / 8 CTAs = `256` rows/CTA = 16 m16 tiles -> 2 tiles/warp).
			unsigned const rt_base = slice * 16U;
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const rt = rt_base + warp * 2U + pass;
				prims::Accumulator const d_acc = mtp_matvec_m16_tile<ExpertDecoder, static_cast<unsigned>(mtp_moe_inter_per_card)>(
				    ew.down_w, ew.down_scales, ew.down_scale_2, smem.x_vec, rt, ln);
				if (t == 0U) {
					Count const base_row = static_cast<Count>(active_slot) * df2_hidden + static_cast<Count>(rt) * 16U;
					routed_partials[base_row + g] = d_acc.reg[0];
					routed_partials[base_row + g + 8U] = d_acc.reg[2];
				}
			}
		} else {
			// Spare CTAs 64..79 run the Shared Expert concurrently (`128` down rows per CTA = 8 m16 tiles = 1/warp).
			unsigned const s_slice = cta - 64U;
			float gate_partial = 0.0F;
			for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
				gate_partial += prims::widen(w->shared_gate_vec[idx]) * prims::widen(smem.x_vec[idx]);
			}
			float const wg = prims::warp_sum(gate_partial);
			if (ln == 0U) {
				smem.warp_partials[warp] = wg;
			}
			prims::sync_block();
			float g_dot = 0.0F;
#pragma unroll
			for (unsigned i = 0U; i < 8U; ++i) {
				g_dot += smem.warp_partials[i];
			}
			float const g_s = prims::sfu::fast_sigmoid(g_dot);

			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const rt = warp * 2U + pass;
				prims::Accumulator const g_acc = mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(df2_hidden)>(
				    w->shared_gate_proj, w->shared_gate_scales, 1.0F, smem.x_vec, rt, ln);
				prims::Accumulator const u_acc = mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(df2_hidden)>(
				    w->shared_up_proj, w->shared_up_scales, 1.0F, smem.x_vec, rt, ln);
				if (t == 0U) {
					smem.expert_inter[rt * 16U + g] = prims::sfu::fast_silu(g_acc.reg[0]) * u_acc.reg[0];
					smem.expert_inter[rt * 16U + g + 8U] = prims::sfu::fast_silu(g_acc.reg[2]) * u_acc.reg[2];
				}
			}
			prims::sync_block();
			smem.x_vec[tid] = prims::round_to_bf16(smem.expert_inter[tid]);
			prims::sync_block();

			unsigned const rt = s_slice * 8U + warp;
			prims::Accumulator const d_acc = mtp_matvec_m16_tile<DenseDecoder, static_cast<unsigned>(mtp_shared_inter_per_card)>(
			    w->shared_down_proj, w->shared_down_scales, 1.0F, smem.x_vec, rt, ln);
			if (t == 0U) {
				shared_partial[rt * 16U + g] = d_acc.reg[0] * g_s;
				shared_partial[rt * 16U + g + 8U] = d_acc.reg[2] * g_s;
			}
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Fixed-order deterministic MoE combination (`shared + sum_{k=0..7} w_k * routed[k]`, zero atomics!).
		if (cta < static_cast<unsigned>(nvlink_tiles)) {
			unsigned const idx = cta * static_cast<unsigned>(nvlink_tile_elems) + tid;
			float acc_sum = shared_partial[idx];
#pragma unroll
			for (unsigned k = 0U; k < static_cast<unsigned>(mtp_top_k_experts); ++k) {
				acc_sum += top8_weights[k] * routed_partials[static_cast<Count>(k) * df2_hidden + idx];
			}
			moe_local[idx] = prims::round_to_bf16(acc_sum);
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Inline NVLink4 push for MoE output + residual add -> `h_out [2048]`.
		mtp_nvlink_allreduce_2048(moe_local, moe_peer, h_out, post_attn_h, params.peer_tile_inbox, params.peer_tile_flags,
		                          params.local_tile_flags, w->screened_head.hi4, 4096U, gen_base + 2U, cta);
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Phase 8: Full-248K Screened Exact `lm_head` + Optional 32-bit Warp-Broadcast Grammar Draft-Masking.
		rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(h_out, w->norm_weight, smem.x_vec, smem.warp_partials);

		if (cta < 64U) {
			unsigned const* const step_mask =
			    params.grammar_mask == nullptr ? nullptr : (params.grammar_mask + static_cast<Count>(step) * vocab_mask_words_32);
			screened_lm_head_cta<static_cast<unsigned>(mtp_top_k_merge)>(
			    w->screened_head, smem.x_vec, step_mask, screen_approx, screen_upper, cta_top64, smem.top64_buf, smem.warp_partials, cta);
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// CTA 0 merges 64 CTA top-64 lists, exchanges 512 B over NVLink4 (`PeerTilePush<512U>`), and picks next token.
		if (cta == 0U) {
			if (tid == 0U) {
				for (unsigned i = 0U; i < static_cast<unsigned>(mtp_top_k_merge); ++i) {
					local_top64[i] = {.score = neg_inf_score, .token_id = 0xffffffffU};
				}
				for (unsigned c = 0U; c < 64U; ++c) {
					for (unsigned i = 0U; i < static_cast<unsigned>(mtp_top_k_merge); ++i) {
						insert_topk_sorted<static_cast<unsigned>(mtp_top_k_merge)>(
						    local_top64, cta_top64[c * static_cast<unsigned>(mtp_top_k_merge) + i]);
					}
				}
			}
			prims::sync_block();

			if (params.peer_top64_inbox != nullptr && params.peer_top64_sentinel != nullptr &&
			    params.local_top64_sentinel != nullptr) {
				/* SAFETY: `local_top64` holds `64 * 8 = 512` bytes = 32 chunks, 128-byte aligned. */
				auto* const local_chunks = reinterpret_cast<prims::Chunk*>(local_top64);
				prims::nvlink::PeerTilePush<512U> const pusher = {
				    .local_tile = local_chunks,
				    .peer_tile = params.peer_top64_inbox,
				    .peer_flag = params.peer_top64_sentinel,
				};
				if (tid < prims::nvlink::PeerTilePush<512U>::chunks) {
					auto const reused = prims::policy<prims::Eviction::Last>();
					pusher.store_chunk(tid, local_chunks[tid], reused);
				}
				prims::sync_block();
				if (tid == 0U) {
					pusher.publish(gen_base + 3U);
					prims::nvlink::poll_local_sentinel(params.local_top64_sentinel, gen_base + 3U);
					merge_sorted_topk<static_cast<unsigned>(mtp_top_k_merge)>(global_top64, local_top64, peer_top64);
				}
			} else if (tid == 0U) {
				for (unsigned i = 0U; i < static_cast<unsigned>(mtp_top_k_merge); ++i) {
					global_top64[i] = local_top64[i];
				}
			}
			prims::sync_block();

			if (tid == 0U) {

				MtpStepDistribution& dist = distributions[step];
				for (unsigned i = 0U; i < static_cast<unsigned>(mtp_top_k_merge); ++i) {
					dist.candidates[i] = global_top64[i];
				}
				if (params.sampling_mode == DraftSamplingMode::Greedy) {
					for (unsigned i = 0U; i < static_cast<unsigned>(mtp_top_k_merge); ++i) {
						dist.prob_q[i] = i == 0U ? 1.0F : 0.0F;
					}
					dist.chosen_index = 0U;
					dist.chosen_token = global_top64[0].token_id;
					dist.chosen_prob_q = 1.0F;
					dist.total_mass = 1.0F;
				} else {
					float const max_l = global_top64[0].score;
					double const inv_t = 1.0 / static_cast<double>(params.temperature);
					double total_z = 0.0;
					for (unsigned i = 0U; i < static_cast<unsigned>(mtp_top_k_merge); ++i) {
						double const wi = global_top64[i].token_id < static_cast<unsigned>(sampled_vocab)
						                      ? sampling::exp_nonpositive(static_cast<double>(global_top64[i].score - max_l) * inv_t)
						                      : 0.0;
						smem.top64_weights[i] = wi;
						total_z += wi;
					}
					double const u_draw = sampling::uniform(sampling::Key{
					    .seed = params.seed,
					    .request = params.request_id,
					    .position = cur_pos + 1U,
					    .step = step,
					    .purpose = sampling::Purpose::Draft,
					});
					double const target = u_draw * total_z;
					double cumulative = smem.top64_weights[0];
					unsigned chosen_idx = 0U;
					while (chosen_idx + 1U < static_cast<unsigned>(mtp_top_k_merge) && !(target < cumulative)) {
						++chosen_idx;
						cumulative += smem.top64_weights[chosen_idx];
					}
					for (unsigned i = 0U; i < static_cast<unsigned>(mtp_top_k_merge); ++i) {
						dist.prob_q[i] = static_cast<float>(smem.top64_weights[i] / total_z);
					}
					dist.chosen_index = chosen_idx;
					dist.chosen_token = global_top64[chosen_idx].token_id;
					dist.chosen_prob_q = dist.prob_q[chosen_idx];
					dist.total_mass = static_cast<float>(total_z);
				}
				proposed_tokens[step] = dist.chosen_token;
			}
		}
		cluster_handoff<mtp_draft_grid_blocks>(cta_epochs, cta, epoch);

		// Chain proposed token + `h_out` into step `s + 1` of the adaptive `k = 1..6` loop.
		cur_tok = proposed_tokens[step];
		cur_hidden = h_out;
	}

	if (cta == 0U && tid == 0U) {
		proposed_tokens[mtp_max_k] = draft_k;
	}
}

}
