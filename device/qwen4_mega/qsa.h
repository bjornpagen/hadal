// SPDX-License-Identifier: AGPL-3.0-only
//
// 10-layer QSA Sparse Attention organ (TP2 split: 8 Q / 1 KV head x 256 per card; replicated 4Q/1K x 128 Indexer):
// - Q+gate, KV, and Indexer QK projections saturating all 82 SMs (64 + 8 + 10 CTAs)
// - Per-head (1+w) q_norm/k_norm + FP32/FP64 interleaved partial mRoPE (switches to 53-bit FP64 at pos >= 262,144)
// - 4-token mean-pooled compressed Indexer K maintenance (RoPE applied at group-start position!)
// - Representation-first 4-pass 8-bit MSB radix-threshold top-512 selection in SMEM (zero global sorting, zero atomics,
//   ascending emission through `AscendingBlockWriter` into `SelectedBlocks`, ties broken strictly to lowest block ID)
// - `mma.sync.m16n8k16` Split-KV FlashDecoding over <= 2,052 selected tokens, templated over `KvFormat::{Bf16, Fp8E4m3}`
//   using 5-op bit-exact `decode_e4m3_x4` / `pack_e4m3_x4`, fused with `attn_out *= fast_sigmoid(gate)`, and row-parallel
//   `o_proj` feeding inline NVLink4 tile-push.
#pragma once

#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/fp8_e4m3.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/reduce.h"
#include "prims/rope.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/sync.h"
#endif

namespace engine::device::qwen4_mega::qsa {

static_assert(model::qsa_q_heads_per_card == 8 && model::qsa_kv_heads_per_card == 1 && model::qsa_head_dim == 256);
static_assert(model::qsa_rope_dim == 64 && model::qsa_output_gate == model::Gate::Sigmoid);
static_assert(model::idx_q_heads == 4 && model::idx_kv_heads == 1 && model::idx_head_dim == 128);
static_assert(model::idx_compress_ratio == 4 && model::idx_budget_blocks == 512);
static_assert(model::kv_block_tokens == 64 && model::kv_block_tokens % model::idx_compress_ratio == 0);

// Swizzled SMEM layouts for Split-KV Tensor-Core FlashDecoding (16 rows x 64 bf16 = 2 KiB, conflict-free).
using QsaTile16x64 = prims::fragment::XorSwizzle<128, 16>;
static_assert(prims::fragment::conflict_free<QsaTile16x64>(), "QSA 16x64 SMEM tile must be bank-conflict-free");

#if defined(__CUDA_ARCH__)

/** Maps logical token position `pos` of `slot` to its physical `(block_id, offset_in_block)` in the paged KV pool. */
struct KvAddress {
	unsigned phys_block;
	unsigned in_block;
};

[[nodiscard]] __attribute__((device)) inline auto resolve_kv_address(unsigned const* block_tables, unsigned slot, unsigned pos)
    -> KvAddress {
	unsigned const logical_blk = pos / static_cast<unsigned>(model::kv_block_tokens);
	unsigned const in_blk = pos % static_cast<unsigned>(model::kv_block_tokens);
	unsigned const phys_blk = block_tables[static_cast<model::Count>(slot) * model::kv_table_blocks + logical_blk];
	return {.phys_block = phys_blk, .in_block = in_blk};
}

/** Byte offset of one `(phys_block, qsa_layer, is_v, in_block)` vector inside `kv_pool` for `KvFmt`. */
template<model::KvFormat KvFmt>
[[nodiscard]] __attribute__((device)) inline auto kv_vec_byte_offset(unsigned phys_block, unsigned qsa_layer, unsigned is_v,
                                                                     unsigned in_block) -> model::Count {
	constexpr model::Count elem_bytes = KvFmt == model::KvFormat::Bf16 ? sizeof(prims::Bf16) : 1;
	constexpr model::Count vec_bytes = model::qsa_head_dim * elem_bytes;
	constexpr model::Count layer_block_bytes = 2 * model::kv_block_tokens * vec_bytes;
	constexpr model::Count full_block_bytes = model::qsa_layers * layer_block_bytes;
	return static_cast<model::Count>(phys_block) * full_block_bytes + static_cast<model::Count>(qsa_layer) * layer_block_bytes +
	       (static_cast<model::Count>(is_v) * model::kv_block_tokens + in_block) * vec_bytes;
}

/** Element offset of one compressed 4-token Indexer K vector inside `idx_k_pool`. */
[[nodiscard]] __attribute__((device)) inline auto idx_k_elem_offset(unsigned phys_block, unsigned qsa_layer, unsigned sub_blk)
    -> model::Count {
	constexpr model::Count sub_blocks_per_kv_block = model::kv_block_tokens / model::idx_compress_ratio;
	constexpr model::Count layer_elems = sub_blocks_per_kv_block * model::idx_head_dim;
	constexpr model::Count full_block_elems = model::qsa_layers * layer_elems;
	return static_cast<model::Count>(phys_block) * full_block_elems + static_cast<model::Count>(qsa_layer) * layer_elems +
	       static_cast<model::Count>(sub_blk) * model::idx_head_dim;
}

/** Stores one 256-dim K or V vector (8 floats/lane across 1 warp) into `kv_pool` in BF16 or 5-op E4M3 FP8. */
template<model::KvFormat KvFmt>
__attribute__((device)) inline void store_kv_vector_warp(void* kv_pool, unsigned phys_block, unsigned qsa_layer, unsigned is_v,
                                                         unsigned in_block, float const (&vals)[8], unsigned lane) {
	auto const once = prims::policy<prims::Eviction::First>();
	model::Count const byte_off = kv_vec_byte_offset<KvFmt>(phys_block, qsa_layer, is_v, in_block);
	auto* const dst_bytes = static_cast<unsigned char*>(kv_pool) + byte_off;
	if constexpr (KvFmt == model::KvFormat::Bf16) {
		auto* const dst_chunks = aligned_ptr<prims::Chunk>(dst_bytes);
		prims::Chunk packed{};
		packed.word[0] = prims::pack_bf16x2(vals[0], vals[1]).bits;
		packed.word[1] = prims::pack_bf16x2(vals[2], vals[3]).bits;
		packed.word[2] = prims::pack_bf16x2(vals[4], vals[5]).bits;
		packed.word[3] = prims::pack_bf16x2(vals[6], vals[7]).bits;
		prims::store(dst_chunks + lane, packed, once);
	} else {
		auto* const dst_words = aligned_ptr<unsigned>(dst_bytes);
		unsigned const w0 = prims::pack_e4m3_x4(vals[0], vals[1], vals[2], vals[3]);
		unsigned const w1 = prims::pack_e4m3_x4(vals[4], vals[5], vals[6], vals[7]);
		prims::store_word(dst_words + model::Count{2} * lane, w0, once);
		prims::store_word(dst_words + model::Count{2} * lane + 1, w1, once);
	}
}

/** Loads one 64-dim slice (`slice_idx in 0..3`) of a K or V vector into 8 `Bf16x2` chunks in XOR-swizzled SMEM. */
template<model::KvFormat KvFmt>
__attribute__((device)) inline void load_kv_slice_to_swizzled_smem(void const* kv_pool, unsigned phys_block, unsigned qsa_layer,
                                                                   unsigned is_v, unsigned in_block, unsigned slice_idx,
                                                                   unsigned char* swiz_tile, unsigned row_in_tile, unsigned chunk_idx) {
	auto const once = prims::policy<prims::Eviction::First>();
	model::Count const byte_off = kv_vec_byte_offset<KvFmt>(phys_block, qsa_layer, is_v, in_block);
	auto const* const src_bytes = static_cast<unsigned char const*>(kv_pool) + byte_off;
	int const swiz_off = QsaTile16x64::offset(static_cast<int>(row_in_tile), static_cast<int>(chunk_idx));
	if constexpr (KvFmt == model::KvFormat::Bf16) {
		auto const* const src_chunks = aligned_ptr<prims::Chunk>(src_bytes);
		prims::Chunk const loaded = prims::load(src_chunks + model::Count{8} * slice_idx + chunk_idx, once);
		prims::store_shared(prims::shared_address(swiz_tile + swiz_off), loaded);
	} else {
		// 1 Chunk = 8 BF16 elements = 8 E4M3FN bytes = 2 u32 words decoded via 5-op bit-exact `decode_e4m3_x4`.
		auto const* const src_words = aligned_ptr<unsigned>(src_bytes);
		model::Count const word_base = (model::Count{8} * slice_idx + chunk_idx) * 2;
		prims::E4m3DecodedPairs const p0 = prims::decode_e4m3_x4(prims::load_word(src_words + word_base, once));
		prims::E4m3DecodedPairs const p1 = prims::decode_e4m3_x4(prims::load_word(src_words + word_base + 1, once));
		prims::Chunk const decoded = {.word = {p0.lo.bits, p0.hi.bits, p1.lo.bits, p1.hi.bits}};
		prims::store_shared(prims::shared_address(swiz_tile + swiz_off), decoded);
	}
}

/**
 * Representation-first 4-pass 8-bit MSB radix-threshold top-512 selector in SMEM:
 * - Zero global memory sorting, zero atomics (warp ballot coalescing into per-warp SMEM histograms!)
 * - Finds exact 512th threshold `tau` and exact tie quota in 4 passes over `score_u32[0..total_blocks-1]`
 * - Single deterministic ascending scan emits `SelectedBlocks` strictly ascending with ties broken to lowest ID.
 */
__attribute__((device, always_inline)) inline void select_top512_radix_smem(MegaExec& exec, unsigned const* score_u32, unsigned total_blocks,
                                                             SelectedBlocks& out_blocks) {
	struct RadixShared {
		unsigned warp_hist[8][radix_bins];
		unsigned hist[radix_bins];
		unsigned warp_gt[8];
		unsigned warp_eq[8];
		unsigned warp_sel[8];
		unsigned prefix;
		unsigned remaining;
		unsigned strict_above;
		unsigned eq_seen;
		unsigned emitted;
	};
	static_assert(sizeof(RadixShared) <= sizeof(MegaShared::arena));

	RadixShared& sh = arena_as<RadixShared>(*exec.smem);
	auto const once = prims::policy<prims::Eviction::First>();
	AscendingBlockWriter writer{out_blocks};

	// Fast path when total completed blocks <= 512: all blocks fit in strictly ascending order.
	if (total_blocks <= SelectedBlocks::capacity) {
		for (unsigned g = exec.tid; g < total_blocks; g += static_cast<unsigned>(mega_threads)) {
			writer.write_verified_ascending(g, g);
		}
		exec.sync_cta();
		if (exec.tid == 0U) {
			writer.finish(total_blocks);
		}
		exec.sync_cta();
		return;
	}

	if (exec.tid == 0U) {
		sh.prefix = 0U;
		sh.remaining = SelectedBlocks::capacity;
		sh.strict_above = 0U;
		sh.eq_seen = 0U;
		sh.emitted = 0U;
	}
	exec.sync_cta();

	// 4 passes of 8-bit MSB radix selection (shifts 24, 16, 8, 0) resolve the exact 32-bit threshold `tau`.
	for (unsigned pass = 0U; pass < 4U; ++pass) {
		unsigned const shift = 24U - pass * 8U;
		unsigned const prefix_mask = pass == 0U ? 0U : (~0U << (shift + 8U));
		unsigned const cur_prefix = sh.prefix;

		// Zero per-warp 256-bin histograms (8 warps x 256 bins / 256 threads = 8 bins per thread).
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) {
			sh.warp_hist[w][exec.tid] = 0U;
		}
		exec.sync_cta();

		// Atomic-free warp-coalesced histogram accumulation (collapses duplicate ReLU-zero bins in 1 step!).
		unsigned const aligned_end = ((total_blocks + static_cast<unsigned>(mega_threads) - 1U) / static_cast<unsigned>(mega_threads)) *
		                             static_cast<unsigned>(mega_threads);
		for (unsigned base = 0U; base < aligned_end; base += static_cast<unsigned>(mega_threads)) {
			unsigned const g = base + exec.tid;
			bool valid = false;
			unsigned bin = 0U;
			if (g < total_blocks) {
				unsigned const s = prims::load_word(score_u32 + g, once);
				if ((s & prefix_mask) == cur_prefix) {
					valid = true;
					bin = (s >> shift) & 0xffU;
				}
			}
			unsigned pending = prims::ballot(valid);
			while (pending != 0U) {
				unsigned const leader = static_cast<unsigned>(__builtin_ctz(pending));
				unsigned const leader_bin = prims::broadcast(bin, leader);
				unsigned const same = prims::ballot(valid && bin == leader_bin);
				if (exec.lane == leader) {
					sh.warp_hist[exec.warp][leader_bin] += static_cast<unsigned>(__builtin_popcount(same));
				}
				if (valid && bin == leader_bin) {
					valid = false;
				}
				pending = prims::ballot(valid);
			}
		}
		exec.sync_cta();

		// Merge the 8 per-warp histograms in fixed order 0..7 (1 thread per bin).
		unsigned bin_total = 0U;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) {
			bin_total += sh.warp_hist[w][exec.tid];
		}
		sh.hist[exec.tid] = bin_total;
		exec.sync_cta();

		// Thread 0 scans bins 255 down to 0 to find the exact threshold bin for this byte.
		if (exec.tid == 0U) {
			unsigned acc_above = 0U;
			unsigned chosen_bin = 0U;
			unsigned const rem = sh.remaining;
			for (int b = static_cast<int>(radix_bins) - 1; b >= 0; --b) {
				unsigned const c = sh.hist[static_cast<unsigned>(b)];
				if (acc_above + c >= rem) {
					chosen_bin = static_cast<unsigned>(b);
					break;
				}
				acc_above += c;
			}
			sh.strict_above += acc_above;
			sh.remaining = rem - acc_above;
			sh.prefix = cur_prefix | (chosen_bin << shift);
		}
		exec.sync_cta();
	}

	unsigned const tau = sh.prefix;
	unsigned const tie_quota = SelectedBlocks::capacity - sh.strict_above;

	// Single deterministic ascending scan emitting exact top-512 block IDs (ties broken strictly to lowest block ID).
	unsigned const aligned_end = ((total_blocks + static_cast<unsigned>(mega_threads) - 1U) / static_cast<unsigned>(mega_threads)) *
	                             static_cast<unsigned>(mega_threads);
	for (unsigned base = 0U; base < aligned_end; base += static_cast<unsigned>(mega_threads)) {
		if (sh.emitted >= SelectedBlocks::capacity) {
			break;
		}
		unsigned const g = base + exec.tid;
		bool is_gt = false;
		bool is_eq = false;
		if (g < total_blocks) {
			unsigned const s = prims::load_word(score_u32 + g, once);
			is_gt = s > tau;
			is_eq = s == tau;
		}

		unsigned const eq_mask = prims::ballot(is_eq);
		unsigned const eq_in_warp = static_cast<unsigned>(__builtin_popcount(eq_mask & prims::lanes_below()));
		if (exec.lane == 0U) {
			sh.warp_eq[exec.warp] = static_cast<unsigned>(__builtin_popcount(eq_mask));
		}
		exec.sync_cta();

		unsigned eq_before_warp = sh.eq_seen;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) {
			if (w < exec.warp) {
				eq_before_warp += sh.warp_eq[w];
			}
		}
		unsigned const global_eq_rank = eq_before_warp + eq_in_warp;
		bool const take = is_gt || (is_eq && global_eq_rank < tie_quota);

		unsigned const sel_mask = prims::ballot(take);
		unsigned const sel_in_warp = static_cast<unsigned>(__builtin_popcount(sel_mask & prims::lanes_below()));
		if (exec.lane == 0U) {
			sh.warp_sel[exec.warp] = static_cast<unsigned>(__builtin_popcount(sel_mask));
		}
		exec.sync_cta();

		unsigned sel_before_warp = sh.emitted;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) {
			if (w < exec.warp) {
				sel_before_warp += sh.warp_sel[w];
			}
		}
		if (take) {
			writer.write_verified_ascending(sel_before_warp + sel_in_warp, g);
		}
		exec.sync_cta();

		if (exec.tid == 0U) {
			unsigned chunk_eq = 0U;
			unsigned chunk_sel = 0U;
#pragma unroll
			for (unsigned w = 0U; w < 8U; ++w) {
				chunk_eq += sh.warp_eq[w];
				chunk_sel += sh.warp_sel[w];
			}
			sh.eq_seen += chunk_eq;
			sh.emitted += chunk_sel;
		}
		exec.sync_cta();
	}

	if (exec.tid == 0U) {
		writer.finish(sh.emitted);
	}
	exec.sync_cta();
}

/** Runs one QSA Sparse Attention layer (`qsa_layer in [0..9]`) + inline NVLink4 output tile-push. */
template<prims::WeightTileDecoder DenseDecoder, model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_qsa_layer(MegaExec& exec, MegaParams const& params, unsigned qsa_layer, unsigned nvlink_slot,
                                                  unsigned nvlink_gen) {
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	QsaLayerWeights const& w = params.weights->qsa[qsa_layer];
	auto const* const sub_in = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_sub_in);
	auto* const q_gate_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.qsa_q_gate_buf);
	auto* const kv_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.qsa_kv_buf);
	auto* const idx_q_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.qsa_idx_q_buf);
	auto* const idx_scores = ws_ptr<unsigned>(params.workspace, mega_workspace.qsa_idx_scores);
	auto* const selected_blocks = ws_ptr<SelectedBlocks>(params.workspace, mega_workspace.qsa_selected_blocks);
	auto* const split_partials = ws_ptr<QsaSplitPartial>(params.workspace, mega_workspace.qsa_split_kv);
	auto* const attn_out_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.qsa_attn_out);
	auto* const local_part = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.sublayer_local_partial) +
	                         static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;

	// Step 1: Saturate all 82 SMs concurrently: CTAs 0..63 q_gate [4096x2048], 64..71 kv [512x2048], 72..81 idx_qk [640x2048].
	constexpr unsigned q_gate_tiles = static_cast<unsigned>(2 * model::qsa_q_heads_per_card * model::qsa_head_dim / 64);
	constexpr unsigned kv_tiles = static_cast<unsigned>(2 * model::qsa_kv_heads_per_card * model::qsa_head_dim / 64);
	constexpr unsigned idx_qk_dim = static_cast<unsigned>((model::idx_q_heads + model::idx_kv_heads) * model::idx_head_dim);
	constexpr unsigned idx_tiles = idx_qk_dim / 64U;
	static_assert(q_gate_tiles == 64U && kv_tiles == 8U && idx_tiles == 10U && q_gate_tiles + kv_tiles + idx_tiles == persistent_ctas);

	if (exec.cta < q_gate_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(2 * model::qsa_q_heads_per_card * model::qsa_head_dim),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, w.q_gate_proj, w.q_gate_scales, q_gate_buf,
		                                                                  params.active_rows, exec.cta, exec.cta + 1U);
	} else if (exec.cta < q_gate_tiles + kv_tiles) {
		unsigned const tile = exec.cta - q_gate_tiles;
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(2 * model::qsa_kv_heads_per_card * model::qsa_head_dim),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, w.kv_proj, w.kv_scales, kv_buf, params.active_rows,
		                                                                  tile, tile + 1U);
	} else {
		// Sensitive BF16 Indexer QK projection (`640 x 2048`): 10 CTAs x 64 rows each (4 Q heads into idx_q_buf, 1 K into idx_k_tail).
		unsigned const tile = exec.cta - (q_gate_tiles + kv_tiles);
		unsigned const out_base = tile * 64U;
		constexpr unsigned chunks_per_h = static_cast<unsigned>(model::hidden / 8);
		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) {
				continue;
			}
			auto const* const x_chunks = aligned_ptr<prims::Chunk>(sub_in + static_cast<model::Count>(row) * model::hidden);
			// 8 warps compute 8 rows each (8 * 8 = 64 rows per CTA).
			for (unsigned r_loc = 0U; r_loc < 8U; ++r_loc) {
				unsigned const out_ch = out_base + exec.warp * 8U + r_loc;
				auto const* const w_chunks =
				    aligned_ptr<prims::Chunk>(w.idx_qk_proj + static_cast<model::Count>(out_ch) * model::hidden);
				float dot = 0.0F;
				for (unsigned c = exec.lane; c < chunks_per_h; c += 32U) {
					prims::Chunk const xc = prims::load(x_chunks + c, reused);
					prims::Chunk const wc = prims::load_constant(w_chunks + c, once);
#pragma unroll
					for (unsigned p = 0U; p < 4U; ++p) {
						prims::Bf16x2 const xp = {.bits = xc.word[p]};
						prims::Bf16x2 const wp = {.bits = wc.word[p]};
						dot = __builtin_fmaf(prims::widen_first(xp), prims::widen_first(wp), dot);
						dot = __builtin_fmaf(prims::widen_second(xp), prims::widen_second(wp), dot);
					}
				}
				float const val = prims::warp_sum(dot);
				if (exec.lane == 0U) {
					if (out_ch < static_cast<unsigned>(model::idx_q_heads * model::idx_head_dim)) {
						idx_q_buf[static_cast<model::Count>(row) * (model::idx_q_heads * model::idx_head_dim) + out_ch] =
						    prims::round_to_bf16(val);
					} else {
						unsigned const slot = params.row_slots[row];
						unsigned const pos = params.row_positions[row];
						unsigned const k_d = out_ch - static_cast<unsigned>(model::idx_q_heads * model::idx_head_dim);
						model::Count const tail_off =
						    ((static_cast<model::Count>(slot) * model::qsa_layers + qsa_layer) * model::idx_compress_ratio +
						     (pos % static_cast<unsigned>(model::idx_compress_ratio))) *
						        model::idx_head_dim +
						    k_d;
						params.idx_k_tail[tail_off] = prims::round_to_bf16(val);
					}
				}
			}
		}
	}
	exec.sync_grid(params.workspace);

	// Step 2: q_norm, k_norm, interleaved partial mRoPE (FP64 >= 262,144), KV pool append, & Indexer Q norm+RoPE.
	constexpr float inv_qsa_dim = 1.0F / static_cast<float>(model::qsa_head_dim);
	constexpr float inv_idx_dim = 1.0F / static_cast<float>(model::idx_head_dim);

	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (!row_is_active(params.active_row_mask, row)) {
			continue;
		}
		unsigned const slot = params.row_slots[row];
		unsigned const pos = params.row_positions[row];
		KvAddress const kv_addr = resolve_kv_address(params.block_tables, slot, pos);

		// 8 warps normalize + RoPE64 all 8 Q heads (1 warp per Q head, 8 dims/lane).
		{
			model::Count const q_head_off = static_cast<model::Count>(row) * (2 * model::qsa_q_heads_per_card * model::qsa_head_dim) +
			                                static_cast<model::Count>(exec.warp) * model::qsa_head_dim;
			auto* const q_chunks = aligned_ptr<prims::Chunk>(q_gate_buf + q_head_off);
			auto const* const wn_chunks = aligned_ptr<prims::Chunk>(w.q_norm);

			// Read 8 dims per lane with rotary partner pairing for dims 0..63 (lane l holds d = l, l+32, and 64..255).
			float qv[8];
			float sq = 0.0F;
			prims::Chunk const qc = prims::load(q_chunks + exec.lane, reused);
			prims::Chunk const wnc = prims::load_constant(wn_chunks + exec.lane, once);
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const qp = {.bits = qc.word[p]};
				qv[2 * p] = prims::widen_first(qp);
				qv[2 * p + 1] = prims::widen_second(qp);
				sq = __builtin_fmaf(qv[2 * p], qv[2 * p], sq);
				sq = __builtin_fmaf(qv[2 * p + 1], qv[2 * p + 1], sq);
			}
			float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(prims::warp_sum(sq), inv_qsa_dim, model::rms_eps));
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const wnp = {.bits = wnc.word[p]};
				qv[2 * p] = qv[2 * p] * inv_rms * (1.0F + prims::widen_first(wnp));
				qv[2 * p + 1] = qv[2 * p + 1] * inv_rms * (1.0F + prims::widen_second(wnp));
			}
			// Partial mRoPE on dims 0..63 (lanes 0..3 hold dims 0..31, lanes 4..7 hold dims 32..63 -> exchange across distance 4!).
			// All 32 lanes participate unconditionally in `prims::exchange` (`0xffffffff` warp mask).
			unsigned const q_is_hi = exec.lane / 4U;
			unsigned const q_pair_base = (exec.lane % 4U) * 8U;
#pragma unroll
			for (unsigned j = 0U; j < 8U; ++j) {
				float const partner = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, qv[j]), 4U));
				if (exec.lane < 8U) {
					float const lo = q_is_hi == 0U ? qv[j] : partner;
					float const hi = q_is_hi == 0U ? partner : qv[j];
					prims::rope::Rotation const rot = prims::rope::rotation(pos, q_pair_base + j);
					prims::rope::RotatedPair const turned = prims::rope::apply_pair(lo, hi, rot);
					qv[j] = q_is_hi == 0U ? turned.lo : turned.hi;
				}
			}
			prims::Chunk out_q{};
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				out_q.word[p] = prims::pack_bf16x2(qv[2 * p], qv[2 * p + 1]).bits;
			}
			prims::store(q_chunks + exec.lane, out_q, reused);
		}

		// Warp 0 normalizes + RoPE64 K and appends K & V to paged `kv_pool`.
		if (exec.warp == 0U) {
			model::Count const k_off = static_cast<model::Count>(row) * (2 * model::qsa_head_dim);
			model::Count const v_off = k_off + model::qsa_head_dim;
			auto const* const k_chunks = aligned_ptr<prims::Chunk>(kv_buf + k_off);
			auto const* const v_chunks = aligned_ptr<prims::Chunk>(kv_buf + v_off);
			auto const* const wk_chunks = aligned_ptr<prims::Chunk>(w.k_norm);

			prims::Chunk const kc = prims::load(k_chunks + exec.lane, reused);
			prims::Chunk const vc = prims::load(v_chunks + exec.lane, reused);
			prims::Chunk const wkc = prims::load_constant(wk_chunks + exec.lane, once);
			float kv[8];
			float vv[8];
			float k_sq = 0.0F;
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const kp = {.bits = kc.word[p]};
				prims::Bf16x2 const vp = {.bits = vc.word[p]};
				kv[2 * p] = prims::widen_first(kp);
				kv[2 * p + 1] = prims::widen_second(kp);
				vv[2 * p] = prims::widen_first(vp);
				vv[2 * p + 1] = prims::widen_second(vp);
				k_sq = __builtin_fmaf(kv[2 * p], kv[2 * p], k_sq);
				k_sq = __builtin_fmaf(kv[2 * p + 1], kv[2 * p + 1], k_sq);
			}
			float const k_inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(prims::warp_sum(k_sq), inv_qsa_dim, model::rms_eps));
#pragma unroll
			for (model::Count p = 0; p < 4; ++p) {
				prims::Bf16x2 const wkp = {.bits = wkc.word[p]};
				kv[2 * p] = kv[2 * p] * k_inv_rms * (1.0F + prims::widen_first(wkp));
				kv[2 * p + 1] = kv[2 * p + 1] * k_inv_rms * (1.0F + prims::widen_second(wkp));
			}
			unsigned const k_is_hi = exec.lane / 4U;
			unsigned const k_pair_base = (exec.lane % 4U) * 8U;
#pragma unroll
			for (unsigned j = 0U; j < 8U; ++j) {
				float const partner = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, kv[j]), 4U));
				if (exec.lane < 8U) {
					float const lo = k_is_hi == 0U ? kv[j] : partner;
					float const hi = k_is_hi == 0U ? partner : kv[j];
					prims::rope::Rotation const rot = prims::rope::rotation(pos, k_pair_base + j);
					prims::rope::RotatedPair const turned = prims::rope::apply_pair(lo, hi, rot);
					kv[j] = k_is_hi == 0U ? turned.lo : turned.hi;
				}
			}
			store_kv_vector_warp<KvFmt>(params.kv_pool, kv_addr.phys_block, qsa_layer, 0U, kv_addr.in_block, kv, exec.lane);
			store_kv_vector_warp<KvFmt>(params.kv_pool, kv_addr.phys_block, qsa_layer, 1U, kv_addr.in_block, vv, exec.lane);
		}

		// Warps 1..4 normalize + RoPE64 the 4 Indexer Q heads (dim 128 = 4 dims/lane).
		if (exec.warp >= 1U && exec.warp <= static_cast<unsigned>(model::idx_q_heads)) {
			unsigned const ih = exec.warp - 1U;
			model::Count const iq_off =
			    (static_cast<model::Count>(row) * model::idx_q_heads + ih) * model::idx_head_dim;
			prims::Bf16x2 const p0 = load_bf16x2_at(idx_q_buf + iq_off, model::Count{2} * exec.lane, reused);
			prims::Bf16x2 const p1 = load_bf16x2_at(idx_q_buf + iq_off, model::Count{2} * exec.lane + 1, reused);
			prims::Bf16x2 const w0 = load_bf16x2_at(w.idx_q_norm, model::Count{2} * exec.lane, once);
			prims::Bf16x2 const w1 = load_bf16x2_at(w.idx_q_norm, model::Count{2} * exec.lane + 1, once);
			float iv[4] = {prims::widen_first(p0), prims::widen_second(p0), prims::widen_first(p1), prims::widen_second(p1)};
			float const sq = __builtin_fmaf(iv[3], iv[3], __builtin_fmaf(iv[2], iv[2], __builtin_fmaf(iv[1], iv[1], iv[0] * iv[0])));
			float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(prims::warp_sum(sq), inv_idx_dim, model::rms_eps));
			iv[0] *= inv_rms * (1.0F + prims::widen_first(w0));
			iv[1] *= inv_rms * (1.0F + prims::widen_second(w0));
			iv[2] *= inv_rms * (1.0F + prims::widen_first(w1));
			iv[3] *= inv_rms * (1.0F + prims::widen_second(w1));
			unsigned const iq_is_hi = exec.lane / 8U;
			unsigned const iq_pair_base = (exec.lane % 8U) * 4U;
#pragma unroll
			for (unsigned j = 0U; j < 4U; ++j) {
				float const partner = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, iv[j]), 8U));
				if (exec.lane < 16U) {
					float const lo = iq_is_hi == 0U ? iv[j] : partner;
					float const hi = iq_is_hi == 0U ? partner : iv[j];
					prims::rope::Rotation const rot = prims::rope::rotation(pos, iq_pair_base + j);
					prims::rope::RotatedPair const turned = prims::rope::apply_pair(lo, hi, rot);
					iv[j] = iq_is_hi == 0U ? turned.lo : turned.hi;
				}
			}
			store_bf16x2_at(idx_q_buf + iq_off, model::Count{2} * exec.lane, prims::pack_bf16x2(iv[0], iv[1]), reused);
			store_bf16x2_at(idx_q_buf + iq_off, model::Count{2} * exec.lane + 1, prims::pack_bf16x2(iv[2], iv[3]), reused);
		}
	}
	exec.sync_grid(params.workspace);

	// Step 3: 4-token mean-pooled compressed Indexer K maintenance (RoPE at group-start position!).
	if (exec.cta == 0U && exec.warp == 0U) {
		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) {
				continue;
			}
			unsigned const pos = params.row_positions[row];
			if ((pos % static_cast<unsigned>(model::idx_compress_ratio)) != static_cast<unsigned>(model::idx_compress_ratio - 1)) {
				continue;
			}
			unsigned const slot = params.row_slots[row];
			unsigned const g_start = pos - static_cast<unsigned>(model::idx_compress_ratio - 1);
			model::Count const tail_base =
			    (static_cast<model::Count>(slot) * model::qsa_layers + qsa_layer) * model::idx_compress_ratio * model::idx_head_dim;

			float km[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
			for (unsigned t = 0U; t < static_cast<unsigned>(model::idx_compress_ratio); ++t) {
				model::Count const t_off = tail_base + static_cast<model::Count>(t) * model::idx_head_dim;
				prims::Bf16x2 const p0 = load_bf16x2_at(params.idx_k_tail + t_off, model::Count{2} * exec.lane, reused);
				prims::Bf16x2 const p1 = load_bf16x2_at(params.idx_k_tail + t_off, model::Count{2} * exec.lane + 1, reused);
				km[0] += 0.25F * prims::widen_first(p0);
				km[1] += 0.25F * prims::widen_second(p0);
				km[2] += 0.25F * prims::widen_first(p1);
				km[3] += 0.25F * prims::widen_second(p1);
			}
			prims::Bf16x2 const wk0 = load_bf16x2_at(w.idx_k_norm, model::Count{2} * exec.lane, once);
			prims::Bf16x2 const wk1 = load_bf16x2_at(w.idx_k_norm, model::Count{2} * exec.lane + 1, once);
			float const sq = __builtin_fmaf(km[3], km[3], __builtin_fmaf(km[2], km[2], __builtin_fmaf(km[1], km[1], km[0] * km[0])));
			float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(prims::warp_sum(sq), inv_idx_dim, model::rms_eps));
			km[0] *= inv_rms * (1.0F + prims::widen_first(wk0));
			km[1] *= inv_rms * (1.0F + prims::widen_second(wk0));
			km[2] *= inv_rms * (1.0F + prims::widen_first(wk1));
			km[3] *= inv_rms * (1.0F + prims::widen_second(wk1));

			// Apply RoPE64 strictly at group-start position `g_start` (all 32 lanes participate in warp exchange).
			unsigned const ik_is_hi = exec.lane / 8U;
			unsigned const ik_pair_base = (exec.lane % 8U) * 4U;
#pragma unroll
			for (unsigned j = 0U; j < 4U; ++j) {
				float const partner = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, km[j]), 8U));
				if (exec.lane < 16U) {
					float const lo = ik_is_hi == 0U ? km[j] : partner;
					float const hi = ik_is_hi == 0U ? partner : km[j];
					prims::rope::Rotation const rot = prims::rope::rotation(g_start, ik_pair_base + j);
					prims::rope::RotatedPair const turned = prims::rope::apply_pair(lo, hi, rot);
					km[j] = ik_is_hi == 0U ? turned.lo : turned.hi;
				}
			}

			KvAddress const blk_addr = resolve_kv_address(params.block_tables, slot, g_start);
			unsigned const sub_blk = blk_addr.in_block / static_cast<unsigned>(model::idx_compress_ratio);
			model::Count const dst_off = idx_k_elem_offset(blk_addr.phys_block, qsa_layer, sub_blk);
			store_bf16x2_at(params.idx_k_pool + dst_off, model::Count{2} * exec.lane, prims::pack_bf16x2(km[0], km[1]), once);
			store_bf16x2_at(params.idx_k_pool + dst_off, model::Count{2} * exec.lane + 1, prims::pack_bf16x2(km[2], km[3]),
			                once);
		}
	}
	exec.sync_grid(params.workspace);

	// Step 4: Persistent grid-stride Indexer scoring of all completed 4-token blocks -> monotonic uint32_t scores.
	{
		struct IdxScoreShared {
			float q_idx[model::idx_q_heads][model::idx_head_dim];
		};
		static_assert(sizeof(IdxScoreShared) <= sizeof(MegaShared::arena));
		IdxScoreShared& sh = arena_as<IdxScoreShared>(*exec.smem);
		constexpr float inv_sqrt_idx_dim = 0.08838834764831845F;

		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) {
				continue;
			}
			unsigned const slot = params.row_slots[row];
			unsigned const pos = params.row_positions[row];
			unsigned const total_blocks = pos / static_cast<unsigned>(model::idx_compress_ratio);
			if (total_blocks <= SelectedBlocks::capacity) {
				continue;
			}
			model::Count const iq_row = static_cast<model::Count>(row) * (model::idx_q_heads * model::idx_head_dim);
			for (unsigned idx = exec.tid; idx < static_cast<unsigned>(model::idx_q_heads * model::idx_head_dim / 2);
			     idx += static_cast<unsigned>(mega_threads)) {
				prims::Bf16x2 const qp = load_bf16x2_at(idx_q_buf + iq_row, idx, reused);
				unsigned const h = (2U * idx) / static_cast<unsigned>(model::idx_head_dim);
				unsigned const d = (2U * idx) % static_cast<unsigned>(model::idx_head_dim);
				sh.q_idx[h][d] = prims::widen_first(qp);
				sh.q_idx[h][d + 1U] = prims::widen_second(qp);
			}
			exec.sync_cta();

			unsigned* const row_scores = idx_scores + static_cast<model::Count>(row) * qsa_max_compressed_blocks;
			unsigned const global_warp = exec.cta * 8U + exec.warp;
			unsigned const total_warps = static_cast<unsigned>(persistent_ctas) * 8U;
			for (unsigned g = global_warp; g < total_blocks; g += total_warps) {
				unsigned const tok_start = g * static_cast<unsigned>(model::idx_compress_ratio);
				KvAddress const addr = resolve_kv_address(params.block_tables, slot, tok_start);
				unsigned const sub_blk = addr.in_block / static_cast<unsigned>(model::idx_compress_ratio);
				model::Count const k_off = idx_k_elem_offset(addr.phys_block, qsa_layer, sub_blk);

				prims::Bf16x2 const kp0 = load_bf16x2_at(params.idx_k_pool + k_off, model::Count{2} * exec.lane, once);
				prims::Bf16x2 const kp1 = load_bf16x2_at(params.idx_k_pool + k_off, model::Count{2} * exec.lane + 1, once);
				float const k0 = prims::widen_first(kp0);
				float const k1 = prims::widen_second(kp0);
				float const k2 = prims::widen_first(kp1);
				float const k3 = prims::widen_second(kp1);

				float score_sum = 0.0F;
#pragma unroll
				for (unsigned h = 0U; h < static_cast<unsigned>(model::idx_q_heads); ++h) {
					float d_part = __builtin_fmaf(sh.q_idx[h][4U * exec.lane + 0U], k0, 0.0F);
					d_part = __builtin_fmaf(sh.q_idx[h][4U * exec.lane + 1U], k1, d_part);
					d_part = __builtin_fmaf(sh.q_idx[h][4U * exec.lane + 2U], k2, d_part);
					d_part = __builtin_fmaf(sh.q_idx[h][4U * exec.lane + 3U], k3, d_part);
					float const head_dot = prims::warp_sum(d_part);
					score_sum += __builtin_fmaxf(head_dot, 0.0F);
				}
				if (exec.lane == 0U) {
					// ReLU-clamped non-negative FP32 (canonical +0.0f) bit-casts monotonically to uint32_t.
					float const total = score_sum * inv_sqrt_idx_dim;
					float const canonical = total > 0.0F ? total : 0.0F;
					prims::store_word(row_scores + g, __builtin_bit_cast(unsigned, canonical), once);
				}
			}
			exec.sync_cta();
		}
	}
	exec.sync_grid(params.workspace);

	// Step 5: 4-Pass 8-Bit MSB Radix-Threshold Top-512 in SMEM -> strictly ascending `SelectedBlocks` (1 CTA per row!).
	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (!row_is_active(params.active_row_mask, row)) {
			continue;
		}
		unsigned const total_blocks = params.row_positions[row] / static_cast<unsigned>(model::idx_compress_ratio);
		unsigned const* const row_scores = idx_scores + static_cast<model::Count>(row) * qsa_max_compressed_blocks;
		select_top512_radix_smem(exec, row_scores, total_blocks, selected_blocks[row]);
	}
	exec.sync_grid(params.workspace);

	// Step 6: `mma.sync.m16n8k16` Split-KV FlashDecoding over <= 2,052 selected tokens (512 blocks + 1..4 tail tokens).
	{
		struct FlashDecodeShared {
			alignas(128) unsigned char q_tile[4][QsaTile16x64::bytes];
			alignas(128) unsigned char k_tile[4][QsaTile16x64::bytes];
			alignas(128) unsigned char v_tile[4][QsaTile16x64::bytes];
			alignas(128) unsigned char p_tile[QsaTile16x64::bytes];
			float s_logits[8][16];
			float m_state[8];
			float l_state[8];
			float alpha[8];
			float o_acc[8][model::qsa_head_dim];
			unsigned token_pos[16];
		};
		static_assert(sizeof(FlashDecodeShared) <= sizeof(MegaShared::arena), "FlashDecodeShared fits inside 76 KiB arena");

		FlashDecodeShared& sh = arena_as<FlashDecodeShared>(*exec.smem);
		constexpr float qk_scale = 0.0625F; // 1 / sqrt(256)
		unsigned const total_splits = params.active_rows * static_cast<unsigned>(qsa_kv_splits);

		for (unsigned work = exec.cta; work < total_splits; work += static_cast<unsigned>(persistent_ctas)) {
			unsigned const row = work / static_cast<unsigned>(qsa_kv_splits);
			unsigned const split = work % static_cast<unsigned>(qsa_kv_splits);
			if (!row_is_active(params.active_row_mask, row)) {
				continue;
			}
			unsigned const slot = params.row_slots[row];
			unsigned const pos = params.row_positions[row];
			SelectedBlocks const& sel = selected_blocks[row];
			unsigned const completed_tokens = sel.size() * static_cast<unsigned>(model::idx_compress_ratio);
			unsigned const tail_base = (pos / static_cast<unsigned>(model::idx_compress_ratio)) * static_cast<unsigned>(model::idx_compress_ratio);
			unsigned const tail_tokens = pos - tail_base + 1U;
			unsigned const total_sel_tokens = completed_tokens + tail_tokens;

			unsigned const split_chunk =
			    (total_sel_tokens + static_cast<unsigned>(qsa_kv_splits) - 1U) / static_cast<unsigned>(qsa_kv_splits);
			unsigned const tok_begin = split * split_chunk;
			unsigned const tok_end =
			    tok_begin + split_chunk < total_sel_tokens ? tok_begin + split_chunk : total_sel_tokens;

			// Initialize online softmax state and O accumulator in SMEM.
			if (exec.tid < static_cast<unsigned>(model::qsa_q_heads_per_card)) {
				sh.m_state[exec.tid] = -__builtin_inff();
				sh.l_state[exec.tid] = 0.0F;
			}
			for (unsigned idx = exec.tid; idx < static_cast<unsigned>(model::qsa_q_heads_per_card * model::qsa_head_dim);
			     idx += static_cast<unsigned>(mega_threads)) {
				sh.o_acc[idx / static_cast<unsigned>(model::qsa_head_dim)][idx % static_cast<unsigned>(model::qsa_head_dim)] = 0.0F;
			}

			// Stage all 8 Q heads (padded to 16 MMA rows) into 4 x XOR-swizzled 16x64 tiles.
			model::Count const q_row_base = static_cast<model::Count>(row) * (2 * model::qsa_q_heads_per_card * model::qsa_head_dim);
			for (unsigned idx = exec.tid; idx < 4U * 16U * 8U; idx += static_cast<unsigned>(mega_threads)) {
				unsigned const slice = idx / (16U * 8U);
				unsigned const rem = idx % (16U * 8U);
				unsigned const r_loc = rem / 8U;
				unsigned const c_chunk = rem % 8U;
				prims::Chunk val = {.word = {0U, 0U, 0U, 0U}};
				if (r_loc < static_cast<unsigned>(model::qsa_q_heads_per_card)) {
					auto const* const src =
					    aligned_ptr<prims::Chunk>(q_gate_buf + q_row_base + static_cast<model::Count>(r_loc) * model::qsa_head_dim);
					val = prims::load(src + model::Count{8} * slice + c_chunk, reused);
				}
				int const swiz_off = QsaTile16x64::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk));
				prims::store_shared(prims::shared_address(sh.q_tile[slice] + swiz_off), val);
			}
			exec.sync_cta();

			// Loop over selected KV tokens in tiles of 16 tokens using `mma.sync.m16n8k16` (FP32 accumulation).
			for (unsigned t0 = tok_begin; t0 < tok_end; t0 += 16U) {
				unsigned const tile_len = t0 + 16U <= tok_end ? 16U : (tok_end - t0);
				if (exec.tid < 16U) {
					unsigned const sel_idx = t0 + exec.tid;
					unsigned kv_pos = 0U;
					if (exec.tid < tile_len) {
						if (sel_idx < completed_tokens) {
							unsigned const blk_i = sel_idx / static_cast<unsigned>(model::idx_compress_ratio);
							unsigned const in_g = sel_idx % static_cast<unsigned>(model::idx_compress_ratio);
							kv_pos = sel[blk_i] * static_cast<unsigned>(model::idx_compress_ratio) + in_g;
						} else {
							kv_pos = tail_base + (sel_idx - completed_tokens);
						}
					}
					sh.token_pos[exec.tid] = kv_pos;
				}
				exec.sync_cta();

				// Stream 16 K and 16 V vectors (`Eviction::First`, 5-op E4M3 decode if FP8 KV) into swizzled SMEM.
				for (unsigned idx = exec.tid; idx < 4U * 16U * 8U; idx += static_cast<unsigned>(mega_threads)) {
					unsigned const slice = idx / (16U * 8U);
					unsigned const rem = idx % (16U * 8U);
					unsigned const r_loc = rem / 8U;
					unsigned const c_chunk = rem % 8U;
					if (r_loc < tile_len) {
						KvAddress const addr = resolve_kv_address(params.block_tables, slot, sh.token_pos[r_loc]);
						load_kv_slice_to_swizzled_smem<KvFmt>(params.kv_pool, addr.phys_block, qsa_layer, 0U, addr.in_block, slice,
						                                      sh.k_tile[slice], r_loc, c_chunk);
						load_kv_slice_to_swizzled_smem<KvFmt>(params.kv_pool, addr.phys_block, qsa_layer, 1U, addr.in_block, slice,
						                                      sh.v_tile[slice], r_loc, c_chunk);
					} else {
						prims::Chunk const zero = {.word = {0U, 0U, 0U, 0U}};
						int const swiz_off = QsaTile16x64::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk));
						prims::store_shared(prims::shared_address(sh.k_tile[slice] + swiz_off), zero);
						prims::store_shared(prims::shared_address(sh.v_tile[slice] + swiz_off), zero);
					}
				}
				exec.sync_cta();

				// S = Q @ K^T * (1/16): warps 0..1 compute N-tiles 0 (tokens 0..7) and 1 (tokens 8..15) via mma.m16n8k16.
				if (exec.warp < 2U) {
					unsigned const n_tile = exec.warp;
					prims::Accumulator s_acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
					for (unsigned slice = 0U; slice < 4U; ++slice) {
#pragma unroll
						for (unsigned k_step = 0U; k_step < 4U; ++k_step) {
							unsigned const a_row = exec.lane % 16U;
							unsigned const a_chunk = k_step * 2U + (exec.lane / 16U);
							int const a_off = QsaTile16x64::offset(static_cast<int>(a_row), static_cast<int>(a_chunk));
							prims::Matrices4 const qa =
							    prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(sh.q_tile[slice] + a_off));
							prims::AFragment const a_frag = {.reg = {qa.reg[0], qa.reg[1], qa.reg[2], qa.reg[3]}};

							unsigned const b_row = n_tile * 8U + (exec.lane % 8U);
							unsigned const b_chunk = k_step * 2U + ((exec.lane / 8U) % 2U);
							int const b_off = QsaTile16x64::offset(static_cast<int>(b_row), static_cast<int>(b_chunk));
							prims::Matrices4 const kb =
							    prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(sh.k_tile[slice] + b_off));
							prims::BFragment const b_frag = {.reg = {kb.reg[0], kb.reg[1]}};

							prims::mma(s_acc, a_frag, b_frag);
						}
					}
					unsigned const g = exec.lane / 4U;
					unsigned const t = exec.lane % 4U;
					// Only Q heads 0..7 live in top half (row g in 0..7).
					unsigned const col0 = n_tile * 8U + 2U * t;
					unsigned const col1 = col0 + 1U;
					sh.s_logits[g][col0] = col0 < tile_len ? s_acc.reg[0] * qk_scale : -__builtin_inff();
					sh.s_logits[g][col1] = col1 < tile_len ? s_acc.reg[1] * qk_scale : -__builtin_inff();
				}
				exec.sync_cta();

				// Online softmax per Q head (8 warps, 1 warp per Q head) -> single BF16 P in swizzled `sh.p_tile`.
				{
					unsigned const qh = exec.warp;
					float const s_val = exec.lane < 16U ? sh.s_logits[qh][exec.lane] : -__builtin_inff();
					float const tile_max = prims::warp_max(s_val);
					float const m_old = sh.m_state[qh];
					float const m_new = __builtin_fmaxf(m_old, tile_max);
					float const alpha =
					    m_old == -__builtin_inff() ? 0.0F : prims::sfu::ex2_approx((m_old - m_new) * prims::sfu::log2_e);
					float const p_val =
					    exec.lane < tile_len ? prims::sfu::ex2_approx((s_val - m_new) * prims::sfu::log2_e) : 0.0F;
					float const tile_sum = prims::warp_sum(p_val);

					if (exec.lane == 0U) {
						sh.alpha[qh] = alpha;
						sh.m_state[qh] = m_new;
						sh.l_state[qh] = __builtin_fmaf(sh.l_state[qh], alpha, tile_sum);
					}
					// Pack 16 single-BF16 P weights for row `qh` into 2 x 16-byte chunks in `sh.p_tile`.
					unsigned const p_even = __builtin_bit_cast(unsigned, p_val);
					unsigned const p_odd = prims::exchange(p_even, 1U);
					if (exec.lane < 16U && (exec.lane & 1U) == 0U) {
						prims::Bf16x2 const pp = prims::pack_bf16x2(p_val, __builtin_bit_cast(float, p_odd));
						sh.s_logits[qh][exec.lane / 2U] = __builtin_bit_cast(float, pp.bits);
					}
					prims::sync_warp();
					if (exec.lane < 2U) {
						prims::Chunk p_chunk{};
#pragma unroll
						for (unsigned w_i = 0U; w_i < 4U; ++w_i) {
							p_chunk.word[w_i] = __builtin_bit_cast(unsigned, sh.s_logits[qh][exec.lane * 4U + w_i]);
						}
						int const swiz_off = QsaTile16x64::offset(static_cast<int>(qh), static_cast<int>(exec.lane));
						prims::store_shared(prims::shared_address(sh.p_tile + swiz_off), p_chunk);
						// Zero padding rows 8..15 of P tile.
						prims::Chunk const zero = {.word = {0U, 0U, 0U, 0U}};
						int const zero_off = QsaTile16x64::offset(static_cast<int>(qh + 8U), static_cast<int>(exec.lane));
						prims::store_shared(prims::shared_address(sh.p_tile + zero_off), zero);
					}
				}
				exec.sync_cta();

				// O_acc = alpha * O_acc + P @ V via `mma.sync.m16n8k16` across all 256 head dims (8 warps x 4 N-tiles of 8 dims).
				{
					// Load P A-fragment (16 x 16) once per warp via ldmatrix.x4.
					unsigned const a_row = exec.lane % 16U;
					unsigned const a_chunk = exec.lane / 16U;
					int const a_off = QsaTile16x64::offset(static_cast<int>(a_row), static_cast<int>(a_chunk));
					prims::Matrices4 const pa =
					    prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(sh.p_tile + a_off));
					prims::AFragment const p_frag = {.reg = {pa.reg[0], pa.reg[1], pa.reg[2], pa.reg[3]}};

					unsigned const g = exec.lane / 4U;
					unsigned const t = exec.lane % 4U;
					float const alpha_g = sh.alpha[g];

					// 8 warps partition the 32 N-tiles (256 dims / 8 = 32): 4 N-tiles per warp!
#pragma unroll
					for (unsigned local_nt = 0U; local_nt < 4U; ++local_nt) {
						unsigned const nt = exec.warp * 4U + local_nt;
						unsigned const slice = nt / 8U;
						unsigned const chunk_in_slice = nt % 8U;

						// Load transposed V B-fragment (16 KV tokens x 8 dims) via `ldmatrix.x4.trans`.
						unsigned const v_row = exec.lane % 16U;
						int const v_off = QsaTile16x64::offset(static_cast<int>(v_row), static_cast<int>(chunk_in_slice));
						prims::Matrices4 const vb =
						    prims::ldmatrix_x4<prims::fragment::Transpose::Transposed>(prims::shared_address(sh.v_tile[slice] + v_off));
						prims::BFragment const v_frag = {.reg = {vb.reg[0], vb.reg[1]}};

						unsigned const d0 = nt * 8U + 2U * t;
						unsigned const d1 = d0 + 1U;
						prims::Accumulator o_frag = {
						    .reg = {sh.o_acc[g][d0] * alpha_g, sh.o_acc[g][d1] * alpha_g, 0.0F, 0.0F},
						};
						prims::mma(o_frag, p_frag, v_frag);
						sh.o_acc[g][d0] = o_frag.reg[0];
						sh.o_acc[g][d1] = o_frag.reg[1];
					}
				}
				exec.sync_cta();
			}

			// Write disjoint split partial `(m_state, l_state, o_acc[256])` (zero atomics!).
			for (unsigned qh = 0U; qh < static_cast<unsigned>(model::qsa_q_heads_per_card); ++qh) {
				model::Count const part_idx =
				    (static_cast<model::Count>(row) * model::qsa_q_heads_per_card + qh) * qsa_kv_splits + split;
				QsaSplitPartial& dst = split_partials[part_idx];
				if (exec.tid == 0U) {
					dst.max_logit = sh.m_state[qh];
					dst.sum_exp = sh.l_state[qh];
				}
				dst.acc[exec.tid] = sh.o_acc[qh][exec.tid];
			}
			exec.sync_cta();
		}
	}
	exec.sync_grid(params.workspace);

	// Step 7: Deterministic ascending split merge (`split = 0..7`) + fused `attn_out *= fast_sigmoid(gate)`.
	{
		unsigned const total_heads = params.active_rows * static_cast<unsigned>(model::qsa_q_heads_per_card);
		for (unsigned work = exec.cta; work < total_heads; work += static_cast<unsigned>(persistent_ctas)) {
			unsigned const row = work / static_cast<unsigned>(model::qsa_q_heads_per_card);
			unsigned const qh = work % static_cast<unsigned>(model::qsa_q_heads_per_card);
			if (!row_is_active(params.active_row_mask, row)) {
				continue;
			}
			model::Count const split_base = (static_cast<model::Count>(row) * model::qsa_q_heads_per_card + qh) * qsa_kv_splits;

			float m_global = -__builtin_inff();
#pragma unroll
			for (unsigned s = 0U; s < static_cast<unsigned>(qsa_kv_splits); ++s) {
				m_global = __builtin_fmaxf(m_global, split_partials[split_base + s].max_logit);
			}

			float l_global = 0.0F;
			float o_merged = 0.0F;
#pragma unroll
			for (unsigned s = 0U; s < static_cast<unsigned>(qsa_kv_splits); ++s) {
				QsaSplitPartial const& sp = split_partials[split_base + s];
				float const w_s =
				    sp.sum_exp > 0.0F ? prims::sfu::ex2_approx((sp.max_logit - m_global) * prims::sfu::log2_e) : 0.0F;
				l_global = __builtin_fmaf(sp.sum_exp, w_s, l_global);
				o_merged = __builtin_fmaf(sp.acc[exec.tid], w_s, o_merged);
			}
			float const inv_l = l_global > 0.0F ? prims::sfu::rcp_approx(l_global) : 0.0F;

			model::Count const gate_off = static_cast<model::Count>(row) * (2 * model::qsa_q_heads_per_card * model::qsa_head_dim) +
			                              (model::qsa_q_heads_per_card + qh) * model::qsa_head_dim;
			float const gate_val = load_bf16_at(q_gate_buf + gate_off, exec.tid, reused);
			float const gated_out = (o_merged * inv_l) * prims::sfu::fast_sigmoid(gate_val);

			// Pair adjacent dims (2*k, 2*k+1) within the warp via shuffle for aligned BF16x2 store.
			unsigned const partner_bits = prims::exchange(__builtin_bit_cast(unsigned, gated_out), 1U);
			if ((exec.tid & 1U) == 0U) {
				model::Count const out_off = (static_cast<model::Count>(row) * model::qsa_q_heads_per_card + qh) * model::qsa_head_dim;
				store_bf16x2_at(attn_out_buf + out_off, exec.tid / 2U,
				                prims::pack_bf16x2(gated_out, __builtin_bit_cast(float, partner_bits)), reused);
			}
		}
	}
	exec.sync_grid(params.workspace);

	// Step 8: Row-parallel `o_proj` [2048 x 2048] -> inline NVLink4 tile-push.
	constexpr unsigned o_row_tiles = static_cast<unsigned>(model::hidden / 64);
	static_assert(o_row_tiles == 32U);
	if (exec.cta < o_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::hidden),
		                            static_cast<unsigned>(model::qsa_q_heads_per_card * model::qsa_head_dim)>(
		    exec, attn_out_buf, w.o_proj, w.o_scales, local_part, params.active_rows, exec.cta, exec.cta + 1U);
	}
	exec.sync_grid(params.workspace);
	nvlink_push_output_tiles(exec, params.workspace, params.peer_workspace, nvlink_slot, params.active_rows, nvlink_gen);
}

#endif

}
