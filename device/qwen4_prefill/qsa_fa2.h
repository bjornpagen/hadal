// SPDX-License-Identifier: AGPL-3.0-only
//
// 64-row FlashAttention-2 QSA prefill (`8` Q / `1` KV head per card, `head_dim = 256`, online FP32 softmax via
// hardware SFU `ex2.approx`, single BF16 `P`, no 3-way `P` split):
// - Dense causal 64-row FA2 when `kv_len <= 2048` (`model::idx_budget_tokens`).
// - Sparse per-row top-512 (NOT multi-row union) radix-selected causal GQA-8 attention when `kv_len > 2048`,
//   tie-breaking to lowest block ID and sorted strictly ascending with zero atomics.
// - Fused 4-token mean-pool compressed Indexer K writer (group-start FP32/FP64 mRoPE), fused `fast_sigmoid(gate)`,
//   compile-time `KvFormat::{Bf16, Fp8E4m3}` KV cache writer/reader, and last-2,048-only DFlash2 prompt `mix` tap capture.
#pragma once

#include "prims/budget.h"
#include "prims/fp8_e4m3.h"
#include "prims/fragment.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/numeric.h"
#include "prims/order.h"
#include "prims/reduce.h"
#include "prims/rope.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/sync.h"
#include "prims/thread.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

namespace qsa_detail {

inline constexpr int q_rows = fa2_q_rows;
inline constexpr int kv_tile = fa2_kv_tile;
inline constexpr int head_dim = static_cast<int>(model::qsa_head_dim);
inline constexpr int q_heads = static_cast<int>(model::qsa_q_heads_per_card);
inline constexpr int idx_q_heads = static_cast<int>(model::idx_q_heads);
inline constexpr int idx_dim = static_cast<int>(model::idx_head_dim);
inline constexpr int idx_compress = static_cast<int>(model::idx_compress_ratio);
inline constexpr int idx_budget_blocks = static_cast<int>(model::idx_budget_blocks);
inline constexpr int sparse_batch = fa2_sparse_row_batch;
inline constexpr int total_warps = 8;
inline constexpr float qsa_scale = 0.0625F;
inline constexpr float qsa_scale_log2 = qsa_scale * prims::sfu::log2_e;
inline constexpr float inv_head_dim = 1.0F / static_cast<float>(head_dim);
inline constexpr float inv_idx_dim = 1.0F / static_cast<float>(idx_dim);
inline constexpr float inv_sqrt_idx_dim = 0.08838834764831844F;
inline constexpr float neg_inf_score = -1.0e30F;

static_assert(q_rows == 64 && kv_tile == 32 && head_dim == 256 && q_heads == 8 && sparse_batch == 8,
              "QSA FA2 geometry must match model.h TP2 head split");
static_assert(idx_q_heads == 4 && idx_dim == 128 && idx_compress == 4 && idx_budget_blocks == 512,
              "QSA Indexer geometry must match model.h");

using QSwizzle = prims::fragment::XorSwizzle<head_dim * 2, q_rows>;
using KvSwizzle = prims::fragment::XorSwizzle<head_dim * 2, kv_tile>;
static_assert(prims::fragment::conflict_free<QSwizzle>(), "QSA Q tile swizzle must be conflict-free");
static_assert(prims::fragment::conflict_free<KvSwizzle>(), "QSA KV tile swizzle must be conflict-free");

// Stride 40 BF16 = 80 B (16B aligned, bank-conflict-free) for single-BF16 P matrix.
inline constexpr int p_stride = kv_tile + 8;

struct alignas(128) QTileBuf {
	unsigned char bytes[QSwizzle::bytes];
};

struct alignas(128) KvTileBuf {
	unsigned char bytes[KvSwizzle::bytes];
};

struct DenseShared {
	alignas(128) QTileBuf q_tile;
	alignas(128) KvTileBuf k_stage[2];
	alignas(128) KvTileBuf v_tile;
	alignas(128) float s_scores[q_rows][kv_tile];
	alignas(128) prims::Bf16 p_bf16[q_rows][p_stride];
};

struct SparseRadixScratch {
	alignas(128) uint32_t radix_hist[sparse_batch][256];
	alignas(128) prims::Bf16 q_idx[sparse_batch][idx_q_heads][idx_dim];
};

struct SparseAttnScratch {
	alignas(128) KvTileBuf v_tile;
};

struct SparseShared {
	alignas(128) QTileBuf q_rows_buf;
	alignas(128) KvTileBuf k_tile;
	alignas(128) uint32_t selected_blocks[sparse_batch][idx_budget_blocks];
	union {
		SparseRadixScratch radix;
		SparseAttnScratch attn;
	};
	alignas(128) float s_partials[total_warps][q_heads][kv_tile];
	alignas(128) prims::Bf16 p_row[16][p_stride];
	alignas(16) float row_m[q_heads];
	alignas(16) float row_l[q_heads];
	alignas(16) float row_rescale[q_heads];
	alignas(16) uint32_t num_selected[sparse_batch];
};

struct QsaFa2Shared {
	alignas(128) unsigned long long k_barriers[2];
	alignas(8) unsigned long long v_barrier;
	union {
		DenseShared dense;
		SparseShared sparse;
		alignas(128) prims::Bf16 prep_scratch[total_warps][head_dim];
	};
};

inline constexpr prims::Budget qsa_fa2_budget = {
    .threads = total_warps * 32,
    .registers_per_thread = 192,
    .shared_bytes = static_cast<int>(sizeof(QsaFa2Shared)),
    .blocks_per_sm = 1,
};

static_assert(prims::fits(qsa_fa2_budget), "QSA FA2 prefill budget must fit one sm_86 SM within 99 KiB SMEM");

using AllWarpsSync = prims::NamedBarrier<5, total_warps>;

/** Returns the DFlash2 tap index `0..4` if `layer_idx` is in `model::df2_tap_layers`, else `model::df2_layers`. */
[[nodiscard]] constexpr auto df2_tap_slot(uint32_t layer_idx) -> uint32_t {
	for (model::Count i = 0; i < model::df2_layers; ++i) {
		if (static_cast<model::Count>(layer_idx) == model::df2_tap_layers[i]) {
			return static_cast<uint32_t>(i);
		}
	}
	return static_cast<uint32_t>(model::df2_layers);
}

/** Ungated special register read for 1D grid block count. */
[[nodiscard]] __attribute__((device)) inline auto grid_blocks() -> uint32_t {
	return static_cast<uint32_t>(__nvvm_read_ptx_sreg_nctaid_x());
}

/** Synchronizes the 2 warps sharing Q-row strip `q_grp` (`0..3`) in dense FA2. */
__attribute__((device)) inline void sync_q_pair(uint32_t q_grp) {
	switch (q_grp) {
	case 0U:
		prims::NamedBarrier<1, 2>::sync();
		return;
	case 1U:
		prims::NamedBarrier<2, 2>::sync();
		return;
	case 2U:
		prims::NamedBarrier<3, 2>::sync();
		return;
	default:
		prims::NamedBarrier<4, 2>::sync();
		return;
	}
}

[[nodiscard]] constexpr auto q_bf16_off(int row, int col) -> unsigned {
	return static_cast<unsigned>(QSwizzle::offset(row, col / 8) + (col % 8) * 2);
}

[[nodiscard]] constexpr auto kv_bf16_off(int row, int col) -> unsigned {
	return static_cast<unsigned>(KvSwizzle::offset(row, col / 8) + (col % 8) * 2);
}

__attribute__((device)) inline void write_q_bf16(QTileBuf& tile, int row, int col, prims::Bf16 val) {
	/* SAFETY: `row < 64` and `col < 256` stay within `QSwizzle::bytes` on a 2-byte boundary. */
	*reinterpret_cast<prims::Bf16*>(tile.bytes + q_bf16_off(row, col)) = val;
}

__attribute__((device)) inline void write_kv_bf16(KvTileBuf& tile, int row, int col, prims::Bf16 val) {
	/* SAFETY: `row < 32` and `col < 256` stay within `KvSwizzle::bytes` on a 2-byte boundary. */
	*reinterpret_cast<prims::Bf16*>(tile.bytes + kv_bf16_off(row, col)) = val;
}

/** Loads a 16x16 AFragment (row = q_row, col = d) from `QTileBuf`. */
[[nodiscard]] __attribute__((device)) inline auto load_q_a(prims::SharedAddress base, int row_base, int d_base,
                                                           uint32_t lane_id) -> prims::AFragment {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = row_base + 8 * (matrix % 2) + (static_cast<int>(lane_id) % 8);
	int const chunk_col = (d_base / 8) + (matrix / 2);
	prims::Matrices4 const m = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(
	    base.plus(static_cast<unsigned>(QSwizzle::offset(row, chunk_col))));
	return {.reg = {m.reg[0], m.reg[1], m.reg[2], m.reg[3]}};
}

/** Loads two 16x8 BFragments (row = d, col = kv_row) from `KvTileBuf`. */
[[nodiscard]] __attribute__((device)) inline auto load_k_b2(prims::SharedAddress base, int kv_base, int d_base,
                                                            uint32_t lane_id) -> prims::Matrices4 {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = kv_base + 8 * (matrix / 2) + (static_cast<int>(lane_id) % 8);
	int const chunk_col = (d_base / 8) + (matrix % 2);
	return prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(
	    base.plus(static_cast<unsigned>(KvSwizzle::offset(row, chunk_col))));
}

/** Loads two 16x8 BFragments (row = kv_row, col = d) from `KvTileBuf` via `.trans` for `P @ V`. */
[[nodiscard]] __attribute__((device)) inline auto load_v_b2_trans(prims::SharedAddress base, int kv_base, int d_base,
                                                                  uint32_t lane_id) -> prims::Matrices4 {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = kv_base + 8 * (matrix % 2) + (static_cast<int>(lane_id) % 8);
	int const chunk_col = (d_base / 8) + (matrix / 2);
	return prims::ldmatrix_x4<prims::fragment::Transpose::Transposed>(
	    base.plus(static_cast<unsigned>(KvSwizzle::offset(row, chunk_col))));
}

/** Loads a 16x16 AFragment (row = q_row, col = kv_tok) from `p_bf16[rows][p_stride]`. */
template<int PRows>
[[nodiscard]] __attribute__((device)) inline auto load_p_a(prims::Bf16 const (&p_buf)[PRows][p_stride], int row_base, int kv_base,
                                                           uint32_t lane_id) -> prims::AFragment {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = row_base + 8 * (matrix % 2) + (static_cast<int>(lane_id) % 8);
	int const col = kv_base + 8 * (matrix / 2);
	prims::Matrices4 const m = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(&p_buf[row][col]));
	return {.reg = {m.reg[0], m.reg[1], m.reg[2], m.reg[3]}};
}

/**
 * Issues async load of one 32-token contiguous KV slice `[kv_start, kv_start + 32)` into `dst` under `Eviction::First`:
 * `cp.async.cg` + `mbarrier.arrive_on_copies` for BF16 KV (overlapping with MMA), or 5-op E4M3FN decode for FP8 KV.
 */
template<model::KvFormat KvFmt>
__attribute__((device)) inline void issue_dense_kv_tile(void const* kv_cache, KvTileBuf& dst, unsigned long long& barrier,
                                                        uint32_t kv_start, uint32_t kv_len,
                                                        prims::Policy<prims::Eviction::First> once) {
	uint32_t const tid = prims::thread_in_block();
	prims::SharedAddress const dst_addr = prims::shared_address(dst.bytes);
	constexpr uint32_t chunks_per_row = static_cast<uint32_t>((head_dim * 2) / 16);

	if constexpr (KvFmt == model::KvFormat::Bf16) {
		/* SAFETY: BF16 KV cache has 256 BF16 = 512 B per token (16-byte aligned). */
		auto const* const src_chunks = reinterpret_cast<prims::Chunk const*>(kv_cache);
#pragma unroll
		for (uint32_t iter = 0U; iter < 4U; ++iter) {
			uint32_t const linear = tid + iter * 256U;
			uint32_t const r = linear / chunks_per_row;
			uint32_t const c = linear % chunks_per_row;
			uint32_t const pos = kv_start + r;
			uint32_t const safe_pos = pos < kv_len ? pos : (kv_len - 1U);
			uint64_t const g_off = static_cast<uint64_t>(safe_pos) * chunks_per_row + c;
			unsigned const s_off = static_cast<unsigned>(KvSwizzle::offset(static_cast<int>(r), static_cast<int>(c)));
			prims::copy_async<prims::Prefetch::None>(dst_addr.plus(s_off), src_chunks + g_off, once);
		}
		prims::Mbarrier{.address = prims::shared_address(&barrier)}.arrive_on_copies();
	} else {
		/* SAFETY: FP8 E4M3FN KV cache has 256 bytes per token (64 x 32-bit words, 4-byte aligned). */
		auto const* const src_words = reinterpret_cast<unsigned const*>(kv_cache);
		constexpr uint32_t words_per_row = static_cast<uint32_t>(head_dim / 4);
#pragma unroll
		for (uint32_t iter = 0U; iter < 8U; ++iter) {
			uint32_t const linear = tid + iter * 256U;
			uint32_t const r = linear / words_per_row;
			uint32_t const w = linear % words_per_row;
			uint32_t const pos = kv_start + r;
			uint32_t const safe_pos = pos < kv_len ? pos : (kv_len - 1U);
			unsigned const packed = prims::load_word(src_words + static_cast<uint64_t>(safe_pos) * words_per_row + w, once);
			prims::E4m3DecodedPairs const dec = prims::decode_e4m3_x4(packed);
			int const col_base = static_cast<int>(w) * 4;
			write_kv_bf16(dst, static_cast<int>(r), col_base + 0, prims::first(dec.lo));
			write_kv_bf16(dst, static_cast<int>(r), col_base + 1, prims::second(dec.lo));
			write_kv_bf16(dst, static_cast<int>(r), col_base + 2, prims::first(dec.hi));
			write_kv_bf16(dst, static_cast<int>(r), col_base + 3, prims::second(dec.hi));
		}
		prims::Mbarrier{.address = prims::shared_address(&barrier)}.arrive();
	}
}

/**
 * Gathers up to 32 selected KV tokens (from sorted compressed blocks or the 1..4 tail tokens) into `dst` (`KvTileBuf`)
 * under `Eviction::First`, decoding 5-op software E4M3FN when `KvFmt == Fp8E4m3`.
 */
template<model::KvFormat KvFmt>
__attribute__((device)) inline void gather_sparse_kv_tile(void const* kv_cache, KvTileBuf& dst, uint32_t const* block_ids,
                                                          uint32_t blk_offset, uint32_t num_blks_total, uint32_t tail_start,
                                                          uint32_t tail_count, prims::Policy<prims::Eviction::First> once) {
	uint32_t const tid = prims::thread_in_block();
	uint32_t const blk_tokens = num_blks_total * static_cast<uint32_t>(idx_compress);
	uint32_t const total_sel_tokens = blk_tokens + tail_count;
	uint32_t const tile_base_tok = blk_offset * static_cast<uint32_t>(idx_compress);

	auto resolve_pos = [&](uint32_t slot_in_tile) -> uint32_t {
		uint32_t const sel_idx = tile_base_tok + slot_in_tile;
		if (sel_idx < blk_tokens) {
			uint32_t const b = block_ids[sel_idx / static_cast<uint32_t>(idx_compress)];
			return b * static_cast<uint32_t>(idx_compress) + (sel_idx % static_cast<uint32_t>(idx_compress));
		}
		if (sel_idx < total_sel_tokens) {
			return tail_start + (sel_idx - blk_tokens);
		}
		return tail_start;
	};

	if constexpr (KvFmt == model::KvFormat::Bf16) {
		prims::SharedAddress const dst_addr = prims::shared_address(dst.bytes);
		constexpr uint32_t chunks_per_row = static_cast<uint32_t>((head_dim * 2) / 16);
		/* SAFETY: BF16 KV cache has 512 B per token (16-byte aligned). */
		auto const* const src_chunks = reinterpret_cast<prims::Chunk const*>(kv_cache);
#pragma unroll
		for (uint32_t iter = 0U; iter < 4U; ++iter) {
			uint32_t const linear = tid + iter * 256U;
			uint32_t const r = linear / chunks_per_row;
			uint32_t const c = linear % chunks_per_row;
			uint32_t const pos = resolve_pos(r);
			uint64_t const g_off = static_cast<uint64_t>(pos) * chunks_per_row + c;
			unsigned const s_off = static_cast<unsigned>(KvSwizzle::offset(static_cast<int>(r), static_cast<int>(c)));
			prims::copy_async<prims::Prefetch::None>(dst_addr.plus(s_off), src_chunks + g_off, once);
		}
		prims::commit_copies();
		prims::wait_copies<0>();
	} else {
		constexpr uint32_t words_per_row = static_cast<uint32_t>(head_dim / 4);
		/* SAFETY: FP8 KV cache has 256 B per token (4-byte aligned). */
		auto const* const src_words = reinterpret_cast<unsigned const*>(kv_cache);
#pragma unroll
		for (uint32_t iter = 0U; iter < 8U; ++iter) {
			uint32_t const linear = tid + iter * 256U;
			uint32_t const r = linear / words_per_row;
			uint32_t const w = linear % words_per_row;
			uint32_t const pos = resolve_pos(r);
			unsigned const packed = prims::load_word(src_words + static_cast<uint64_t>(pos) * words_per_row + w, once);
			prims::E4m3DecodedPairs const dec = prims::decode_e4m3_x4(packed);
			int const col_base = static_cast<int>(w) * 4;
			write_kv_bf16(dst, static_cast<int>(r), col_base + 0, prims::first(dec.lo));
			write_kv_bf16(dst, static_cast<int>(r), col_base + 1, prims::second(dec.lo));
			write_kv_bf16(dst, static_cast<int>(r), col_base + 2, prims::first(dec.hi));
			write_kv_bf16(dst, static_cast<int>(r), col_base + 3, prims::second(dec.hi));
		}
	}
}

/**
 * Phase 1: Fused KV cache writer (`KvFormat`), 4-token mean-pool compressed Indexer K writer (group-start FP32/FP64
 * mRoPE), and last-2,048-only DFlash2 prompt `mix` tap capture (`layers [19, 23, 27, 31, 35]`).
 */
template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_phase1_kv_idx_taps(QsaFa2Params const& params, QsaFa2Shared& smem) {
	uint32_t const cta = prims::block();
	uint32_t const n_ctas = grid_blocks();
	uint32_t const warp = prims::warp_in_block();
	uint32_t const lane_id = prims::lane();
	uint32_t const tid = prims::thread_in_block();

	auto const once = prims::policy<prims::Eviction::First>();
	uint32_t const num_tiles = (params.chunk_tokens + static_cast<uint32_t>(q_rows) - 1U) / static_cast<uint32_t>(q_rows);
	uint32_t const tap_slot = df2_tap_slot(params.layer_idx);
	uint32_t const tap_start =
	    params.prompt_len > static_cast<uint32_t>(model::df2_window) ? params.prompt_len - static_cast<uint32_t>(model::df2_window) : 0U;

	for (uint32_t tile = cta; tile < num_tiles; tile += n_ctas) {
		uint32_t const tok_base = tile * static_cast<uint32_t>(q_rows);
		uint32_t const tile_end_tok =
		    tok_base + static_cast<uint32_t>(q_rows) < params.chunk_tokens ? tok_base + static_cast<uint32_t>(q_rows) : params.chunk_tokens;

		// 1a. Last-2,048-only DFlash2 prompt `mix` tap capture (skip completely for tokens before prompt_len - 2048).
		if (tap_slot < static_cast<uint32_t>(model::df2_layers) && params.df2_mix_in != nullptr && params.df2_tap_out != nullptr &&
		    params.pos0 + tile_end_tok > tap_start) {
			constexpr uint32_t hidden_chunks = static_cast<uint32_t>((model::hidden * 2) / 16);
			/* SAFETY: `df2_mix_in` and `df2_tap_out` rows have 2,048 BF16 = 4,096 B (16-byte aligned). */
			auto const* const mix_chunks = reinterpret_cast<prims::Chunk const*>(params.df2_mix_in);
			auto* const tap_chunks = reinterpret_cast<prims::Chunk*>(params.df2_tap_out);
			uint64_t const slot_base = static_cast<uint64_t>(tap_slot) * model::df2_window * hidden_chunks;

			for (uint32_t tok = tok_base; tok < tile_end_tok; ++tok) {
				uint32_t const pos = params.pos0 + tok;
				// Essential branch: only the final <= 2,048 prompt positions populate DFlash2's sliding window.
				if (pos >= tap_start && pos < params.prompt_len) {
					uint64_t const src_row = static_cast<uint64_t>(tok) * hidden_chunks;
					uint64_t const dst_row = slot_base + static_cast<uint64_t>(pos - tap_start) * hidden_chunks;
					if (tid < hidden_chunks) {
						prims::store(tap_chunks + dst_row + tid, prims::load(mix_chunks + src_row + tid, once), once);
					}
				}
			}
		}

		// 1b. K RMSNorm (`OnePlusWeight`) + partial mRoPE (first 64 dims, FP32 < 262,144 / FP64 >= 262,144) + KV cache write.
		for (uint32_t tok = tok_base + warp; tok < tile_end_tok; tok += static_cast<uint32_t>(total_warps)) {
			uint32_t const pos = params.pos0 + tok;
			uint64_t const k_in_base = static_cast<uint64_t>(tok) * 2U * static_cast<uint64_t>(head_dim);
			uint64_t const v_in_base = k_in_base + static_cast<uint64_t>(head_dim);

			// Strided lane layout: lane l owns dims l + 32*e (e = 0..7) so (l, l+32) sit in the same thread for RoPE.
			float k_vals[8];
			float sq = 0.0F;
#pragma unroll
			for (int e = 0; e < 8; ++e) {
				uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
				k_vals[e] = prims::widen(params.kv_in[k_in_base + d]);
				sq += k_vals[e] * k_vals[e];
			}
			float const inv_rms = prims::sfu::rsqrt_approx(prims::warp_sum(sq) * inv_head_dim + model::rms_eps);
#pragma unroll
			for (int e = 0; e < 8; ++e) {
				uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
				float const scale = 1.0F + prims::widen(params.k_norm_weight[d]);
				k_vals[e] = k_vals[e] * inv_rms * scale;
			}
			prims::rope::Rotation const rot = prims::rope::rotation(pos, lane_id);
			prims::rope::RotatedPair const turned = prims::rope::apply_pair(k_vals[0], k_vals[1], rot);
			k_vals[0] = turned.lo;
			k_vals[1] = turned.hi;

#pragma unroll
			for (int e = 0; e < 8; ++e) {
				uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
				smem.prep_scratch[warp][d] = prims::round_to_bf16(k_vals[e]);
			}
			prims::sync_warp();

			if constexpr (KvFmt == model::KvFormat::Bf16) {
				/* SAFETY: BF16 KV cache rows have 256 BF16 = 512 B (4-byte aligned for Bf16x2 stores). */
				auto* const k_dst_words = reinterpret_cast<unsigned*>(params.kv_cache_k);
				auto* const v_dst_words = reinterpret_cast<unsigned*>(params.kv_cache_v);
				auto const* const v_src_words = reinterpret_cast<unsigned const*>(params.kv_in + v_in_base);
				uint64_t const row_words = static_cast<uint64_t>(pos) * static_cast<uint64_t>(head_dim / 2);
#pragma unroll
				for (model::Count iter = 0; iter < 4; ++iter) {
					model::Count const w = static_cast<model::Count>(lane_id) + iter * 32;
					prims::Bf16x2 const k_pair = prims::pack(smem.prep_scratch[warp][2 * w], smem.prep_scratch[warp][2 * w + 1]);
					prims::store_word(k_dst_words + row_words + w, k_pair.bits, once);
					prims::store_word(v_dst_words + row_words + w, prims::load_word(v_src_words + w, once), once);
				}
			} else {
				/* SAFETY: FP8 KV cache rows have 256 bytes = 64 x 32-bit words (4-byte aligned). */
				auto* const k_dst_words = reinterpret_cast<unsigned*>(params.kv_cache_k);
				auto* const v_dst_words = reinterpret_cast<unsigned*>(params.kv_cache_v);
				uint64_t const row_words = static_cast<uint64_t>(pos) * static_cast<uint64_t>(head_dim / 4);
#pragma unroll
				for (uint32_t iter = 0U; iter < 2U; ++iter) {
					uint32_t const w = lane_id + iter * 32U;
					uint32_t const d0 = w * 4U;
					unsigned const k_packed = prims::pack_e4m3_x4(
					    prims::pack(smem.prep_scratch[warp][d0 + 0U], smem.prep_scratch[warp][d0 + 1U]),
					    prims::pack(smem.prep_scratch[warp][d0 + 2U], smem.prep_scratch[warp][d0 + 3U]));
					unsigned const v_packed = prims::pack_e4m3_x4(
					    prims::widen(params.kv_in[v_in_base + d0 + 0U]), prims::widen(params.kv_in[v_in_base + d0 + 1U]),
					    prims::widen(params.kv_in[v_in_base + d0 + 2U]), prims::widen(params.kv_in[v_in_base + d0 + 3U]));
					prims::store_word(k_dst_words + row_words + w, k_packed, once);
					prims::store_word(v_dst_words + row_words + w, v_packed, once);
				}
			}
			prims::sync_warp();
		}

		// 1c. Fused 4-token mean-pool compressed Indexer K writer (`k_blk = rope64_group_start(k_ln(mean_4(k_raw)))`).
		uint32_t const num_groups = (tile_end_tok - tok_base) / static_cast<uint32_t>(idx_compress);
		for (uint32_t g = warp; g < num_groups; g += static_cast<uint32_t>(total_warps)) {
			uint32_t const local_start = tok_base + g * static_cast<uint32_t>(idx_compress);
			uint32_t const group_pos = params.pos0 + local_start;
			if ((group_pos & 3U) != 0U) {
				continue;
			}
			float k_mean[4];
			float sq = 0.0F;
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
				float acc = 0.0F;
#pragma unroll
				for (uint32_t t = 0U; t < 4U; ++t) {
					uint64_t const idx_off =
					    (static_cast<uint64_t>(local_start + t) * 5U + 4U) * static_cast<uint64_t>(idx_dim) + d;
					acc += prims::widen(params.idx_qk_in[idx_off]);
				}
				k_mean[e] = acc * 0.25F;
				sq += k_mean[e] * k_mean[e];
			}
			float const inv_rms = prims::sfu::rsqrt_approx(prims::warp_sum(sq) * inv_idx_dim + model::rms_eps);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
				float const scale = 1.0F + prims::widen(params.idx_k_norm_weight[d]);
				k_mean[e] = k_mean[e] * inv_rms * scale;
			}
			// Group-start FP32/FP64 partial mRoPE on dims 0..63.
			prims::rope::Rotation const rot = prims::rope::rotation(group_pos, lane_id);
			prims::rope::RotatedPair const turned = prims::rope::apply_pair(k_mean[0], k_mean[1], rot);
			k_mean[0] = turned.lo;
			k_mean[1] = turned.hi;

			uint64_t const blk_base = static_cast<uint64_t>(group_pos / 4U) * static_cast<uint64_t>(idx_dim);
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
				params.idx_k_cache[blk_base + d] = prims::round_to_bf16(k_mean[e]);
			}
		}
	}

	// Publish all KV + Indexer K writes across the <= 82 co-resident persistent CTAs before attention reads them.
	prims::sync_block();
	if (tid == 0U) {
		prims::release_add(params.phase_sync_counter, 1U);
		prims::await_count(params.phase_sync_counter, n_ctas, prims::remote_backoff);
	}
	prims::sync_block();
}

/** Phase 2 (Dense path, `kv_len <= 2048`): 64-row FlashAttention-2 with `mma.sync.m16n8k16`, SFU `ex2_approx`, single BF16 P. */
template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_dense_fa2(QsaFa2Params const& params, QsaFa2Shared& smem) {
	uint32_t const cta = prims::block();
	uint32_t const n_ctas = grid_blocks();
	uint32_t const warp = prims::warp_in_block();
	uint32_t const lane_id = prims::lane();
	uint32_t const q_grp = warp / 2U;
	uint32_t const d_half = warp % 2U;
	uint32_t const lane_g = lane_id / 4U;
	uint32_t const lane_t = lane_id % 4U;

	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	uint32_t const num_q_tiles = (params.chunk_tokens + static_cast<uint32_t>(q_rows) - 1U) / static_cast<uint32_t>(q_rows);
	uint32_t const total_items = num_q_tiles * static_cast<uint32_t>(q_heads);

	for (uint32_t item = cta; item < total_items; item += n_ctas) {
		uint32_t const q_tile = item / static_cast<uint32_t>(q_heads);
		uint32_t const qh = item % static_cast<uint32_t>(q_heads);
		uint32_t const tok_base = q_tile * static_cast<uint32_t>(q_rows);
		uint32_t const tile_valid =
		    tok_base + static_cast<uint32_t>(q_rows) <= params.chunk_tokens ? static_cast<uint32_t>(q_rows) : (params.chunk_tokens - tok_base);
		uint32_t const max_q_pos = params.pos0 + tok_base + tile_valid - 1U;
		uint32_t const active_kv_len = (max_q_pos + 1U) < params.kv_len ? (max_q_pos + 1U) : params.kv_len;
		uint32_t const num_kv_blocks = (active_kv_len + static_cast<uint32_t>(kv_tile) - 1U) / static_cast<uint32_t>(kv_tile);

		// Load 64 Q rows for head `qh`, apply Q RMSNorm (`OnePlusWeight`) + partial mRoPE, write into QSwizzle SMEM.
		for (uint32_t r = warp; r < static_cast<uint32_t>(q_rows); r += static_cast<uint32_t>(total_warps)) {
			if (r < tile_valid) {
				uint32_t const tok = tok_base + r;
				uint32_t const pos = params.pos0 + tok;
				uint64_t const q_in_base =
				    (static_cast<uint64_t>(tok) * static_cast<uint64_t>(q_heads) + qh) * 2U * static_cast<uint64_t>(head_dim);
				float q_vals[8];
				float sq = 0.0F;
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
					q_vals[e] = prims::widen(params.q_gate[q_in_base + d]);
					sq += q_vals[e] * q_vals[e];
				}
				float const inv_rms = prims::sfu::rsqrt_approx(prims::warp_sum(sq) * inv_head_dim + model::rms_eps);
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
					float const scale = 1.0F + prims::widen(params.q_norm_weight[d]);
					q_vals[e] = q_vals[e] * inv_rms * scale;
				}
				prims::rope::Rotation const rot = prims::rope::rotation(pos, lane_id);
				prims::rope::RotatedPair const turned = prims::rope::apply_pair(q_vals[0], q_vals[1], rot);
				q_vals[0] = turned.lo;
				q_vals[1] = turned.hi;
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					int const d = static_cast<int>(lane_id + static_cast<uint32_t>(e) * 32U);
					write_q_bf16(smem.dense.q_tile, static_cast<int>(r), d, prims::round_to_bf16(q_vals[e]));
				}
			} else {
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					int const d = static_cast<int>(lane_id + static_cast<uint32_t>(e) * 32U);
					write_q_bf16(smem.dense.q_tile, static_cast<int>(r), d, {.bits = 0U});
				}
			}
		}

		prims::Accumulator o_acc[16];
#pragma unroll
		for (int db = 0; db < 16; ++db) {
			o_acc[db] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		}
		float m_row[2] = {neg_inf_score, neg_inf_score};
		float l_row[2] = {0.0F, 0.0F};

		if (prims::thread_in_block() == 0U) {
			prims::Mbarrier{.address = prims::shared_address(&smem.k_barriers[0])}.init(static_cast<unsigned>(qsa_fa2_budget.threads));
			prims::Mbarrier{.address = prims::shared_address(&smem.k_barriers[1])}.init(static_cast<unsigned>(qsa_fa2_budget.threads));
			prims::Mbarrier{.address = prims::shared_address(&smem.v_barrier)}.init(static_cast<unsigned>(qsa_fa2_budget.threads));
		}
		AllWarpsSync::sync();

		prims::SharedAddress const q_addr = prims::shared_address(smem.dense.q_tile.bytes);
		prims::SharedAddress const v_addr = prims::shared_address(smem.dense.v_tile.bytes);
		int const d_warp_base = static_cast<int>(d_half) * 128;
		int const q_row_base = static_cast<int>(q_grp) * 16;

		uint32_t k_par0 = 0U;
		uint32_t k_par1 = 0U;
		uint32_t v_par = 0U;

		// Prime K[0] asynchronously via mbarrier before entering the KV loop.
		if (num_kv_blocks > 0U) {
			issue_dense_kv_tile<KvFmt>(params.kv_cache_k, smem.dense.k_stage[0], smem.k_barriers[0], 0U, params.kv_len, once);
		}

		for (uint32_t kb = 0U; kb < num_kv_blocks; ++kb) {
			uint32_t const cur = kb & 1U;
			uint32_t const nxt = cur ^ 1U;
			uint32_t const kv_start = kb * static_cast<uint32_t>(kv_tile);

			uint32_t const cur_k_par = cur == 0U ? k_par0 : k_par1;
			prims::Mbarrier{.address = prims::shared_address(&smem.k_barriers[cur])}.wait(cur_k_par, prims::block_backoff);
			if (cur == 0U) {
				k_par0 ^= 1U;
			} else {
				k_par1 ^= 1U;
			}

			// Overlap V[kb] async load behind Q @ K^T and online FP32 softmax.
			issue_dense_kv_tile<KvFmt>(params.kv_cache_v, smem.dense.v_tile, smem.v_barrier, kv_start, params.kv_len, once);
			prims::SharedAddress const k_addr = prims::shared_address(smem.dense.k_stage[cur].bytes);

			// Q_half [16 x 128] @ K_half^T [128 x 32] -> 4 m16n8 tiles per warp.
			prims::Accumulator s_part[4];
#pragma unroll
			for (int tb = 0; tb < 4; ++tb) {
				s_part[tb] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			}
#pragma unroll
			for (int k_step = 0; k_step < 8; ++k_step) {
				prims::AFragment const aq = load_q_a(q_addr, q_row_base, d_warp_base + k_step * 16, lane_id);
				prims::Matrices4 const bk0 = load_k_b2(k_addr, 0, d_warp_base + k_step * 16, lane_id);
				prims::Matrices4 const bk1 = load_k_b2(k_addr, 16, d_warp_base + k_step * 16, lane_id);
				prims::mma(s_part[0], aq, {.reg = {bk0.reg[0], bk0.reg[1]}});
				prims::mma(s_part[1], aq, {.reg = {bk0.reg[2], bk0.reg[3]}});
				prims::mma(s_part[2], aq, {.reg = {bk1.reg[0], bk1.reg[1]}});
				prims::mma(s_part[3], aq, {.reg = {bk1.reg[2], bk1.reg[3]}});
			}

			// Combine D=0..127 and D=128..255 partial scores in fixed order (d_half 0 then d_half 1).
			int const r0 = q_row_base + static_cast<int>(lane_g);
			int const r1 = r0 + 8;
			if (d_half == 0U) {
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					int const c0 = tb * 8 + static_cast<int>(lane_t) * 2;
					smem.dense.s_scores[r0][c0] = s_part[tb].reg[0];
					smem.dense.s_scores[r0][c0 + 1] = s_part[tb].reg[1];
					smem.dense.s_scores[r1][c0] = s_part[tb].reg[2];
					smem.dense.s_scores[r1][c0 + 1] = s_part[tb].reg[3];
				}
			}
			sync_q_pair(q_grp);
			if (d_half == 1U) {
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					int const c0 = tb * 8 + static_cast<int>(lane_t) * 2;
					smem.dense.s_scores[r0][c0] += s_part[tb].reg[0];
					smem.dense.s_scores[r0][c0 + 1] += s_part[tb].reg[1];
					smem.dense.s_scores[r1][c0] += s_part[tb].reg[2];
					smem.dense.s_scores[r1][c0 + 1] += s_part[tb].reg[3];
				}
			}
			sync_q_pair(q_grp);

			// Online FP32 softmax using hardware SFU `ex2_approx`, writing single BF16 `P`.
#pragma unroll
			for (int ri = 0; ri < 2; ++ri) {
				int const row = ri == 0 ? r0 : r1;
				uint32_t const q_pos = params.pos0 + tok_base + static_cast<uint32_t>(row);
				float vals[8];
				float local_max = neg_inf_score;
#pragma unroll
				for (model::Count tb = 0; tb < 4; ++tb) {
					int const c0 = static_cast<int>(tb) * 8 + static_cast<int>(lane_t) * 2;
					uint32_t const kp0 = kv_start + static_cast<uint32_t>(c0);
					uint32_t const kp1 = kp0 + 1U;
					float const s0 =
					    (kp0 <= q_pos && kp0 < params.kv_len) ? smem.dense.s_scores[row][c0] * qsa_scale_log2 : neg_inf_score;
					float const s1 =
					    (kp1 <= q_pos && kp1 < params.kv_len) ? smem.dense.s_scores[row][c0 + 1] * qsa_scale_log2 : neg_inf_score;
					vals[2 * tb] = s0;
					vals[2 * tb + 1] = s1;
					local_max = __builtin_fmaxf(local_max, __builtin_fmaxf(s0, s1));
				}
				// Fixed-order 4-lane quad max reduction.
				local_max = __builtin_fmaxf(local_max,
				                            __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, local_max), 1U)));
				local_max = __builtin_fmaxf(local_max,
				                            __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, local_max), 2U)));

				float const m_new = __builtin_fmaxf(m_row[ri], local_max);
				float const rescale = prims::sfu::ex2_approx(m_row[ri] - m_new);
				l_row[ri] *= rescale;
#pragma unroll
				for (int db = 0; db < 16; ++db) {
					if (ri == 0) {
						o_acc[db].reg[0] *= rescale;
						o_acc[db].reg[1] *= rescale;
					} else {
						o_acc[db].reg[2] *= rescale;
						o_acc[db].reg[3] *= rescale;
					}
				}

				float local_sum = 0.0F;
#pragma unroll
				for (model::Count tb = 0; tb < 4; ++tb) {
					int const c0 = static_cast<int>(tb) * 8 + static_cast<int>(lane_t) * 2;
					float const p0 = vals[2 * tb] > (neg_inf_score * 0.5F) ? prims::sfu::ex2_approx(vals[2 * tb] - m_new) : 0.0F;
					float const p1 = vals[2 * tb + 1] > (neg_inf_score * 0.5F) ? prims::sfu::ex2_approx(vals[2 * tb + 1] - m_new) : 0.0F;
					local_sum += p0 + p1;
					if (d_half == 0U) {
						smem.dense.p_bf16[row][c0] = prims::round_to_bf16(p0);
						smem.dense.p_bf16[row][c0 + 1] = prims::round_to_bf16(p1);
					}
				}
				// Fixed-order 4-lane quad sum reduction.
				local_sum += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, local_sum), 1U));
				local_sum += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, local_sum), 2U));
				l_row[ri] += local_sum;
				m_row[ri] = m_new;
			}

			// Await V[kb] arrival and immediately overlap K[kb + 1] prefetch behind P @ V MMA.
			prims::Mbarrier{.address = prims::shared_address(&smem.v_barrier)}.wait(v_par, prims::block_backoff);
			v_par ^= 1U;
			AllWarpsSync::sync();
			if (kb + 1U < num_kv_blocks) {
				issue_dense_kv_tile<KvFmt>(params.kv_cache_k, smem.dense.k_stage[nxt], smem.k_barriers[nxt],
				                           (kb + 1U) * static_cast<uint32_t>(kv_tile), params.kv_len, once);
			}

#pragma unroll
			for (int pv_k = 0; pv_k < 2; ++pv_k) {
				prims::AFragment const ap = load_p_a(smem.dense.p_bf16, q_row_base, pv_k * 16, lane_id);
#pragma unroll
				for (model::Count db_pair = 0; db_pair < 8; ++db_pair) {
					prims::Matrices4 const bv =
					    load_v_b2_trans(v_addr, pv_k * 16, d_warp_base + static_cast<int>(db_pair) * 16, lane_id);
					prims::mma(o_acc[2 * db_pair], ap, {.reg = {bv.reg[0], bv.reg[1]}});
					prims::mma(o_acc[2 * db_pair + 1], ap, {.reg = {bv.reg[2], bv.reg[3]}});
				}
			}
			AllWarpsSync::sync();
		}

		// Epilogue: normalize O by 1 / l_row, apply fused `attn_out *= fast_sigmoid(gate)`, and store BF16 output.
		float const inv_l0 = prims::sfu::rcp_approx(l_row[0] + 1.0e-30F);
		float const inv_l1 = prims::sfu::rcp_approx(l_row[1] + 1.0e-30F);
		int const r0 = q_row_base + static_cast<int>(lane_g);
		int const r1 = r0 + 8;

		/* SAFETY: `out` rows have 8 * 256 BF16 = 4,096 B (4-byte aligned for Bf16x2 stores). */
		auto* const out_words = reinterpret_cast<unsigned*>(params.out);
		if (static_cast<uint32_t>(r0) < tile_valid) {
			uint32_t const tok0 = tok_base + static_cast<uint32_t>(r0);
			uint64_t const gate0_base =
			    ((static_cast<uint64_t>(tok0) * static_cast<uint64_t>(q_heads) + qh) * 2U + 1U) * static_cast<uint64_t>(head_dim);
			uint64_t const out0_base =
			    (static_cast<uint64_t>(tok0) * static_cast<uint64_t>(q_heads) + qh) * static_cast<uint64_t>(head_dim);
#pragma unroll
			for (int db = 0; db < 16; ++db) {
				uint32_t const d0 = static_cast<uint32_t>(d_warp_base + db * 8) + lane_t * 2U;
				float const g0 = prims::sfu::fast_sigmoid(prims::widen(params.q_gate[gate0_base + d0]));
				float const g1 = prims::sfu::fast_sigmoid(prims::widen(params.q_gate[gate0_base + d0 + 1U]));
				prims::Bf16x2 const packed = prims::pack_bf16x2(o_acc[db].reg[0] * inv_l0 * g0, o_acc[db].reg[1] * inv_l0 * g1);
				prims::store_word(out_words + (out0_base + d0) / 2U, packed.bits, reused);
			}
		}
		if (static_cast<uint32_t>(r1) < tile_valid) {
			uint32_t const tok1 = tok_base + static_cast<uint32_t>(r1);
			uint64_t const gate1_base =
			    ((static_cast<uint64_t>(tok1) * static_cast<uint64_t>(q_heads) + qh) * 2U + 1U) * static_cast<uint64_t>(head_dim);
			uint64_t const out1_base =
			    (static_cast<uint64_t>(tok1) * static_cast<uint64_t>(q_heads) + qh) * static_cast<uint64_t>(head_dim);
#pragma unroll
			for (int db = 0; db < 16; ++db) {
				uint32_t const d0 = static_cast<uint32_t>(d_warp_base + db * 8) + lane_t * 2U;
				float const g0 = prims::sfu::fast_sigmoid(prims::widen(params.q_gate[gate1_base + d0]));
				float const g1 = prims::sfu::fast_sigmoid(prims::widen(params.q_gate[gate1_base + d0 + 1U]));
				prims::Bf16x2 const packed = prims::pack_bf16x2(o_acc[db].reg[2] * inv_l1 * g0, o_acc[db].reg[3] * inv_l1 * g1);
				prims::store_word(out_words + (out1_base + d0) / 2U, packed.bits, reused);
			}
		}
		AllWarpsSync::sync();
	}
}

/**
 * Evaluates one compressed Indexer K block `blk` against row `row_slot`'s 4 indexer Q heads:
 * `score = sum_{h=0..3} max(0, dot(q_idx[h], idx_k_cache[blk])) / sqrt(128)`.
 * Returns order-preserving IEEE FP32 non-negative bits (`score >= 0.0F`).
 */
[[nodiscard]] __attribute__((device)) inline auto score_indexer_block(prims::Bf16 const (&q_idx)[idx_q_heads][idx_dim],
                                                                      prims::Bf16 const* idx_k_cache, uint32_t blk) -> uint32_t {
	uint64_t const k_base = static_cast<uint64_t>(blk) * static_cast<uint64_t>(idx_dim);
	float d0 = 0.0F;
	float d1 = 0.0F;
	float d2 = 0.0F;
	float d3 = 0.0F;
	for (int d = 0; d < idx_dim; ++d) {
		float const kv = prims::widen(idx_k_cache[k_base + static_cast<uint64_t>(d)]);
		d0 = __builtin_fmaf(prims::widen(q_idx[0][d]), kv, d0);
		d1 = __builtin_fmaf(prims::widen(q_idx[1][d]), kv, d1);
		d2 = __builtin_fmaf(prims::widen(q_idx[2][d]), kv, d2);
		d3 = __builtin_fmaf(prims::widen(q_idx[3][d]), kv, d3);
	}
	float const sum = (__builtin_fmaxf(d0, 0.0F) + __builtin_fmaxf(d1, 0.0F)) + (__builtin_fmaxf(d2, 0.0F) + __builtin_fmaxf(d3, 0.0F));
	float const scaled = sum * inv_sqrt_idx_dim;
	// Scores are non-negative, so masking the sign bit maps -0.0F -> 0U and keeps unsigned bit order strictly monotonic.
	return __builtin_bit_cast(uint32_t, scaled) & 0x7fffffffU;
}

/**
 * Deterministic warp-level per-row top-512 radix selection (NOT multi-row union):
 * finds the exact 512th largest score across `0 .. num_complete - 1` via 4 passes of 8-bit MSB radix histogramming
 * with zero atomics (warp-ballot aggregation), then gathers in strict ascending block-ID order so ties break to the
 * lowest block ID and `out_blocks[0..511]` is emitted already sorted ascending.
 */
__attribute__((device)) inline void select_top512_per_row(prims::Bf16 const (&q_idx)[idx_q_heads][idx_dim],
                                                          prims::Bf16 const* idx_k_cache, uint32_t num_complete, uint32_t (&hist)[256],
                                                          uint32_t (&out_blocks)[idx_budget_blocks], uint32_t& out_count) {
	uint32_t const lane_id = prims::lane();

	if (num_complete <= static_cast<uint32_t>(idx_budget_blocks)) {
		for (uint32_t g = lane_id; g < num_complete; g += 32U) {
			out_blocks[g] = g;
		}
		prims::sync_warp();
		if (lane_id == 0U) {
			out_count = num_complete;
		}
		return;
	}

	uint32_t prefix = 0U;
	uint32_t prefix_mask = 0U;
	uint32_t remaining = static_cast<uint32_t>(idx_budget_blocks);

	for (uint32_t pass = 0U; pass < 4U; ++pass) {
		uint32_t const shift = 24U - pass * 8U;
		for (uint32_t b = lane_id; b < 256U; b += 32U) {
			hist[b] = 0U;
		}
		prims::sync_warp();

		for (uint32_t base = 0U; base < num_complete; base += 32U) {
			uint32_t const g = base + lane_id;
			bool const in_range = g < num_complete;
			uint32_t const key = in_range ? score_indexer_block(q_idx, idx_k_cache, g) : 0U;
			bool const match = in_range && ((key & prefix_mask) == prefix);
			uint32_t const bucket = (key >> shift) & 0xffU;

			// Warp-ballot aggregation: updates SMEM histogram with zero atomics and deterministic counts.
			uint32_t active = prims::ballot(match);
			while (active != 0U) {
				uint32_t const leader = static_cast<uint32_t>(__builtin_ctz(active));
				uint32_t const target = prims::broadcast(bucket, leader);
				uint32_t const same = prims::ballot(match && (bucket == target));
				if (lane_id == leader) {
					hist[target] += static_cast<uint32_t>(__builtin_popcount(same));
				}
				active &= ~same;
			}
			prims::sync_warp();
		}

		// Lane 0 walks the 256-bin histogram descending to find the exact pivot bucket containing rank `remaining`.
		uint32_t pivot_bucket = 0U;
		uint32_t above_count = 0U;
		if (lane_id == 0U) {
			uint32_t acc = 0U;
			for (int b = 255; b >= 0; --b) {
				uint32_t const cnt = hist[b];
				if (acc + cnt >= remaining) {
					pivot_bucket = static_cast<uint32_t>(b);
					above_count = acc;
					break;
				}
				acc += cnt;
			}
		}
		pivot_bucket = prims::broadcast(pivot_bucket, 0U);
		above_count = prims::broadcast(above_count, 0U);
		remaining -= above_count;
		prefix |= (pivot_bucket << shift);
		prefix_mask |= (0xffU << shift);
	}

	uint32_t const threshold = prefix;
	uint32_t const ties_allowed = remaining;

	// Single ascending scan: admits key > threshold plus the first `ties_allowed` ties -> sorted ascending, lowest ID wins.
	uint32_t written = 0U;
	uint32_t ties_taken = 0U;
	for (uint32_t base = 0U; base < num_complete; base += 32U) {
		uint32_t const g = base + lane_id;
		bool const in_range = g < num_complete;
		uint32_t const key = in_range ? score_indexer_block(q_idx, idx_k_cache, g) : 0U;
		bool const strictly_above = in_range && (key > threshold);
		bool const is_tie = in_range && (key == threshold);

		uint32_t const tie_mask = prims::ballot(is_tie);
		uint32_t const tie_rank = static_cast<uint32_t>(__builtin_popcount(tie_mask & prims::lanes_below()));
		bool const take = strictly_above || (is_tie && (ties_taken + tie_rank < ties_allowed));

		uint32_t const take_mask = prims::ballot(take);
		uint32_t const out_idx = written + static_cast<uint32_t>(__builtin_popcount(take_mask & prims::lanes_below()));
		if (take) {
			out_blocks[out_idx] = g;
		}
		ties_taken += static_cast<uint32_t>(__builtin_popcount(tie_mask));
		written += static_cast<uint32_t>(__builtin_popcount(take_mask));
	}
	prims::sync_warp();
	if (lane_id == 0U) {
		out_count = written;
	}
}

/**
 * Phase 2 (Sparse path, `kv_len > 2048`): independent per-row top-512 radix selection (NOT multi-row union!) followed
 * by GQA-8 `mma.sync.m16n8k16` Tensor-Core attention with online FP32 softmax (`ex2_approx`), single BF16 `P`, and
 * fused `fast_sigmoid(gate)`.
 */
template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_sparse_fa2(QsaFa2Params const& params, QsaFa2Shared& smem) {
	uint32_t const cta = prims::block();
	uint32_t const n_ctas = grid_blocks();
	uint32_t const warp = prims::warp_in_block();
	uint32_t const lane_id = prims::lane();
	uint32_t const lane_g = lane_id / 4U;
	uint32_t const lane_t = lane_id % 4U;

	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	uint32_t const num_batches = (params.chunk_tokens + static_cast<uint32_t>(sparse_batch) - 1U) / static_cast<uint32_t>(sparse_batch);
	/* SAFETY: `out` rows have 8 * 256 BF16 = 4,096 B (4-byte aligned). */
	auto* const out_words = reinterpret_cast<unsigned*>(params.out);

	for (uint32_t batch = cta; batch < num_batches; batch += n_ctas) {
		uint32_t const tok_base = batch * static_cast<uint32_t>(sparse_batch);
		uint32_t const valid_rows = tok_base + static_cast<uint32_t>(sparse_batch) <= params.chunk_tokens
		                                ? static_cast<uint32_t>(sparse_batch)
		                                : (params.chunk_tokens - tok_base);

		// Step A: Each warp `w` independently selects exact top-512 sorted blocks for row `tok_base + w`.
		if (warp < valid_rows) {
			uint32_t const tok = tok_base + warp;
			uint32_t const q_pos = params.pos0 + tok;

			// Normalize and partial-mRoPE the 4 indexer Q heads for this row.
			for (int ih = 0; ih < idx_q_heads; ++ih) {
				uint64_t const q_idx_base =
				    (static_cast<uint64_t>(tok) * 5U + static_cast<uint64_t>(ih)) * static_cast<uint64_t>(idx_dim);
				float qv[4];
				float sq = 0.0F;
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
					qv[e] = prims::widen(params.idx_qk_in[q_idx_base + d]);
					sq += qv[e] * qv[e];
				}
				float const inv_rms = prims::sfu::rsqrt_approx(prims::warp_sum(sq) * inv_idx_dim + model::rms_eps);
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
					float const scale = 1.0F + prims::widen(params.idx_q_norm_weight[d]);
					qv[e] = qv[e] * inv_rms * scale;
				}
				prims::rope::Rotation const rot = prims::rope::rotation(q_pos, lane_id);
				prims::rope::RotatedPair const turned = prims::rope::apply_pair(qv[0], qv[1], rot);
				qv[0] = turned.lo;
				qv[1] = turned.hi;
#pragma unroll
				for (int e = 0; e < 4; ++e) {
					uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
					smem.sparse.radix.q_idx[warp][ih][d] = prims::round_to_bf16(qv[e]);
				}
			}
			prims::sync_warp();

			uint32_t const num_complete = q_pos / static_cast<uint32_t>(idx_compress);
			select_top512_per_row(smem.sparse.radix.q_idx[warp], params.idx_k_cache, num_complete, smem.sparse.radix.radix_hist[warp],
			                      smem.sparse.selected_blocks[warp], smem.sparse.num_selected[warp]);
		}
		AllWarpsSync::sync();

		// Step B: For each valid row `r`, all 8 warps execute GQA-8 Tensor-Core attention over row `r`'s exact selected blocks + tail.
		prims::SharedAddress const q_addr = prims::shared_address(smem.sparse.q_rows_buf.bytes);
		prims::SharedAddress const k_addr = prims::shared_address(smem.sparse.k_tile.bytes);
		prims::SharedAddress const v_addr = prims::shared_address(smem.sparse.attn.v_tile.bytes);

		for (uint32_t r = 0U; r < valid_rows; ++r) {
			uint32_t const tok = tok_base + r;
			uint32_t const q_pos = params.pos0 + tok;
			uint32_t const n_blks = smem.sparse.num_selected[r];
			uint32_t const tail_start = (q_pos / static_cast<uint32_t>(idx_compress)) * static_cast<uint32_t>(idx_compress);
			uint32_t const tail_count = (q_pos - tail_start) + 1U;
			uint32_t const total_sel_tokens = n_blks * static_cast<uint32_t>(idx_compress) + tail_count;
			uint32_t const num_tiles = (total_sel_tokens + static_cast<uint32_t>(kv_tile) - 1U) / static_cast<uint32_t>(kv_tile);

			// Load all 8 Q heads for row `r` (warp `h` loads Q head `h`), RMSNorm + partial mRoPE, pad rows 8..15 to 0.
			{
				uint64_t const q_in_base =
				    (static_cast<uint64_t>(tok) * static_cast<uint64_t>(q_heads) + warp) * 2U * static_cast<uint64_t>(head_dim);
				float q_vals[8];
				float sq = 0.0F;
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
					q_vals[e] = prims::widen(params.q_gate[q_in_base + d]);
					sq += q_vals[e] * q_vals[e];
				}
				float const inv_rms = prims::sfu::rsqrt_approx(prims::warp_sum(sq) * inv_head_dim + model::rms_eps);
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
					float const scale = 1.0F + prims::widen(params.q_norm_weight[d]);
					q_vals[e] = q_vals[e] * inv_rms * scale;
				}
				prims::rope::Rotation const rot = prims::rope::rotation(q_pos, lane_id);
				prims::rope::RotatedPair const turned = prims::rope::apply_pair(q_vals[0], q_vals[1], rot);
				q_vals[0] = turned.lo;
				q_vals[1] = turned.hi;
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					int const d = static_cast<int>(lane_id + static_cast<uint32_t>(e) * 32U);
					write_q_bf16(smem.sparse.q_rows_buf, static_cast<int>(warp), d, prims::round_to_bf16(q_vals[e]));
					write_q_bf16(smem.sparse.q_rows_buf, static_cast<int>(warp) + 8, d, {.bits = 0U});
				}
			}

			if (lane_id == 0U) {
				smem.sparse.row_m[warp] = neg_inf_score;
				smem.sparse.row_l[warp] = 0.0F;
			}

			// Each warp `w` owns 32 output V-dims (`4` n8 tiles) across all 8 Q heads -> 16 FP32 regs/thread.
			prims::Accumulator o_acc[4];
#pragma unroll
			for (int db = 0; db < 4; ++db) {
				o_acc[db] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			}

			AllWarpsSync::sync();

			int const d_warp_base = static_cast<int>(warp) * 32;

			for (uint32_t t_idx = 0U; t_idx < num_tiles; ++t_idx) {
				uint32_t const blk_off = t_idx * static_cast<uint32_t>(kv_tile / idx_compress);
				uint32_t const tile_tok_base = t_idx * static_cast<uint32_t>(kv_tile);

				gather_sparse_kv_tile<KvFmt>(params.kv_cache_k, smem.sparse.k_tile, smem.sparse.selected_blocks[r], blk_off, n_blks,
				                             tail_start, tail_count, once);
				AllWarpsSync::sync();

				// Warp `w` computes partial S [8 Q-heads x 32 tokens] over its 32 D-dims (`2` k16 steps) via mma.sync.
				prims::Accumulator s_part[4];
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					s_part[tb] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
				}
#pragma unroll
				for (int ks = 0; ks < 2; ++ks) {
					prims::AFragment const aq = load_q_a(q_addr, 0, d_warp_base + ks * 16, lane_id);
					prims::Matrices4 const bk0 = load_k_b2(k_addr, 0, d_warp_base + ks * 16, lane_id);
					prims::Matrices4 const bk1 = load_k_b2(k_addr, 16, d_warp_base + ks * 16, lane_id);
					prims::mma(s_part[0], aq, {.reg = {bk0.reg[0], bk0.reg[1]}});
					prims::mma(s_part[1], aq, {.reg = {bk0.reg[2], bk0.reg[3]}});
					prims::mma(s_part[2], aq, {.reg = {bk1.reg[0], bk1.reg[1]}});
					prims::mma(s_part[3], aq, {.reg = {bk1.reg[2], bk1.reg[3]}});
				}

				// Rows 0..7 live in reg[0] & reg[1] of fragment::c (lane_g = 0..7).
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					int const c0 = tb * 8 + static_cast<int>(lane_t) * 2;
					smem.sparse.s_partials[warp][lane_g][c0] = s_part[tb].reg[0];
					smem.sparse.s_partials[warp][lane_g][c0 + 1] = s_part[tb].reg[1];
				}
				AllWarpsSync::sync();

				// Warp `h` reduces Q-head `h`'s 32 token scores across p=0..7 in fixed deterministic order, updates online softmax.
				float score_sum = 0.0F;
#pragma unroll
				for (int p = 0; p < total_warps; ++p) {
					score_sum += smem.sparse.s_partials[p][warp][lane_id];
				}
				bool const tok_valid = (tile_tok_base + lane_id) < total_sel_tokens;
				float const s_scaled = tok_valid ? (score_sum * qsa_scale_log2) : neg_inf_score;
				float const tile_max = prims::warp_max(s_scaled);
				float const m_old = smem.sparse.row_m[warp];
				float const m_new = __builtin_fmaxf(m_old, tile_max);
				float const rescale = prims::sfu::ex2_approx(m_old - m_new);
				float const p_val = tok_valid ? prims::sfu::ex2_approx(s_scaled - m_new) : 0.0F;
				float const tile_sum = prims::warp_sum(p_val);

				smem.sparse.p_row[warp][lane_id] = prims::round_to_bf16(p_val);
				smem.sparse.p_row[warp + 8U][lane_id] = {.bits = 0U};
				if (lane_id == 0U) {
					smem.sparse.row_m[warp] = m_new;
					smem.sparse.row_l[warp] = smem.sparse.row_l[warp] * rescale + tile_sum;
					smem.sparse.row_rescale[warp] = rescale;
				}

				gather_sparse_kv_tile<KvFmt>(params.kv_cache_v, smem.sparse.attn.v_tile, smem.sparse.selected_blocks[r], blk_off, n_blks,
				                             tail_start, tail_count, once);
				AllWarpsSync::sync();

				// Rescale warp `w`'s 32-dim O slice per Q-head `lane_g` and accumulate P [16 x 32] @ V [32 x 32] via mma.sync.
				float const head_rescale = smem.sparse.row_rescale[lane_g];
#pragma unroll
				for (int db = 0; db < 4; ++db) {
					o_acc[db].reg[0] *= head_rescale;
					o_acc[db].reg[1] *= head_rescale;
				}
#pragma unroll
				for (int pv_k = 0; pv_k < 2; ++pv_k) {
					prims::AFragment const ap = load_p_a(smem.sparse.p_row, 0, pv_k * 16, lane_id);
					prims::Matrices4 const bv0 = load_v_b2_trans(v_addr, pv_k * 16, d_warp_base, lane_id);
					prims::Matrices4 const bv1 = load_v_b2_trans(v_addr, pv_k * 16, d_warp_base + 16, lane_id);
					prims::mma(o_acc[0], ap, {.reg = {bv0.reg[0], bv0.reg[1]}});
					prims::mma(o_acc[1], ap, {.reg = {bv0.reg[2], bv0.reg[3]}});
					prims::mma(o_acc[2], ap, {.reg = {bv1.reg[0], bv1.reg[1]}});
					prims::mma(o_acc[3], ap, {.reg = {bv1.reg[2], bv1.reg[3]}});
				}
				AllWarpsSync::sync();
			}

			// Normalize O by 1/l, apply fused `attn_out *= fast_sigmoid(gate)`, and write all 8 Q heads for row `tok`.
			float const inv_l = prims::sfu::rcp_approx(smem.sparse.row_l[lane_g] + 1.0e-30F);
			uint64_t const gate_base =
			    ((static_cast<uint64_t>(tok) * static_cast<uint64_t>(q_heads) + lane_g) * 2U + 1U) * static_cast<uint64_t>(head_dim);
			uint64_t const out_base =
			    (static_cast<uint64_t>(tok) * static_cast<uint64_t>(q_heads) + lane_g) * static_cast<uint64_t>(head_dim);
#pragma unroll
			for (int db = 0; db < 4; ++db) {
				uint32_t const d0 = static_cast<uint32_t>(d_warp_base + db * 8) + lane_t * 2U;
				float const g0 = prims::sfu::fast_sigmoid(prims::widen(params.q_gate[gate_base + d0]));
				float const g1 = prims::sfu::fast_sigmoid(prims::widen(params.q_gate[gate_base + d0 + 1U]));
				prims::Bf16x2 const packed = prims::pack_bf16x2(o_acc[db].reg[0] * inv_l * g0, o_acc[db].reg[1] * inv_l * g1);
				prims::store_word(out_words + (out_base + d0) / 2U, packed.bits, reused);
			}
			AllWarpsSync::sync();
		}
	}
}

}

inline constexpr prims::Budget qsa_fa2_budget = qsa_detail::qsa_fa2_budget;

/**
 * Full 64-row FlashAttention-2 QSA prefill kernel body, specialized at compile time on `KvFormat::{Bf16, Fp8E4m3}`.
 * Runs Phase 1 (KV + 4-token Indexer K + last-2,048 DFlash2 taps) then dispatches dense (`kv_len <= 2048`) or
 * sparse per-row top-512 (`kv_len > 2048`) causal attention.
 */
template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_qsa_fa2_prefill(QsaFa2Params const& params) {
	if (params.chunk_tokens == 0U || params.kv_len == 0U) {
		return;
	}
	auto& smem = prims::shared_layout<qsa_fa2_budget, qsa_detail::QsaFa2Shared>();

	qsa_detail::run_phase1_kv_idx_taps<KvFmt>(params, smem);

	// Essential branch: dense causal FA2 when kv_len <= 2048 (idx_budget_tokens); per-row sparse top-512 beyond 2048.
	if (params.kv_len <= static_cast<uint32_t>(model::idx_budget_tokens)) {
		qsa_detail::run_dense_fa2<KvFmt>(params, smem);
	} else {
		qsa_detail::run_sparse_fa2<KvFmt>(params, smem);
	}
}

}
