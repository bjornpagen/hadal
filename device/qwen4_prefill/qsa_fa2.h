// SPDX-License-Identifier: AGPL-3.0-only
//
// 64-row FlashAttention-2 QSA prefill (`8` Q / `1` KV head per card, `head_dim = 256`, online FP32 softmax via
// hardware SFU `ex2.approx`, single BF16 `P`), unified with `qwen4_mega`'s 64-token paged KV pool and compressed
// 4-token Indexer K pool/tail.
#pragma once

#include "prims/budget.h"
#include "qwen4/norm_rope.h"
#include "qwen4/paged_kv.h"
#include "qwen4/radix_top512.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

namespace qsa_detail {

inline constexpr int q_rows = fa2_q_rows, kv_tile = fa2_kv_tile, head_dim = static_cast<int>(model::qsa_head_dim);
inline constexpr int q_heads = static_cast<int>(model::qsa_q_heads_per_card), idx_q_heads = static_cast<int>(model::idx_q_heads);
inline constexpr int idx_dim = static_cast<int>(model::idx_head_dim), idx_compress = static_cast<int>(model::idx_compress_ratio);
inline constexpr int idx_budget_blocks = static_cast<int>(model::idx_budget_blocks), total_warps = 8, p_stride = kv_tile + 8;
inline constexpr uint32_t u_qr = static_cast<uint32_t>(q_rows), u_kvt = static_cast<uint32_t>(kv_tile), u_qh = static_cast<uint32_t>(q_heads),
                          u_tw = static_cast<uint32_t>(total_warps), u_ic = static_cast<uint32_t>(idx_compress),
                          u_ib = static_cast<uint32_t>(idx_budget_blocks), u_hd = static_cast<uint32_t>(head_dim), u_id = static_cast<uint32_t>(idx_dim);
inline constexpr float qsa_scale_log2 = 0.0625F * prims::sfu::log2_e, neg_inf_score = -1.0e30F;

static_assert(q_rows == 64 && kv_tile == 32 && head_dim == 256 && q_heads == 8 && idx_q_heads == 4 && idx_dim == 128 &&
              idx_compress == 4 && idx_budget_blocks == 512);

using QSwizzle = prims::fragment::XorSwizzle<head_dim * 2, q_rows>;
using KvSwizzle = prims::fragment::XorSwizzle<head_dim * 2, kv_tile>;
using TrunkPool = qwen4::PagedKvPool<model::qsa_layers>;
static_assert(prims::fragment::conflict_free<QSwizzle>() && prims::fragment::conflict_free<KvSwizzle>());

struct alignas(128) QTileBuf { unsigned char bytes[QSwizzle::bytes]; };
struct alignas(128) KvTileBuf { unsigned char bytes[KvSwizzle::bytes]; };

struct DenseShared {
	alignas(128) QTileBuf q_tile;
	alignas(128) KvTileBuf k_stage[2], v_tile;
	alignas(128) float s_scores[q_rows][kv_tile];
	alignas(128) prims::Bf16 p_bf16[q_rows][p_stride];
};

struct SparseShared {
	struct RadixBranch {
		alignas(128) qwen4::RadixTop512Shared radix;
		alignas(128) float q_idx[model::idx_q_heads][model::idx_head_dim];
	};
	struct AttnBranch {
		alignas(128) KvTileBuf v_tile;
	};
	alignas(128) QTileBuf q_rows_buf;
	alignas(128) KvTileBuf k_tile;
	alignas(128) uint32_t selected_blocks[idx_budget_blocks];
	union {
		RadixBranch radix;
		AttnBranch attn;
	};
	alignas(128) float s_partials[total_warps][q_heads][kv_tile];
	alignas(128) prims::Bf16 p_row[16][p_stride];
	alignas(16) float row_m[q_heads], row_l[q_heads], row_rescale[q_heads];
	alignas(16) uint32_t num_selected;
};

struct QsaFa2Shared {
	alignas(128) unsigned long long k_barriers[2];
	alignas(8) unsigned long long v_barrier;
	union {
		DenseShared dense;
		SparseShared sparse;
	};
};

inline constexpr prims::Budget qsa_fa2_budget = {
    .threads = total_warps * 32, .registers_per_thread = 192, .shared_bytes = static_cast<int>(sizeof(QsaFa2Shared)), .blocks_per_sm = 1};
struct QsaFa2Schedule {
	static constexpr prims::Budget budget = qsa_fa2_budget;
	static constexpr int smem_bytes = static_cast<int>(sizeof(QsaFa2Shared));
	static constexpr int named_barriers_used = 5;
};
static_assert(prims::ValidKernelSchedule<QsaFa2Schedule>);

#if defined(__CUDA_ARCH__)

using AllWarpsSync = qwen4::NamedBarSync<5, total_warps>;
enum class QRowPad : uint8_t { Single, ZeroPlus8 };
enum class ScoreWrite : uint8_t { Store, Add };

__attribute__((device, always_inline)) inline void sync_q_pair(uint32_t q_grp) {
	if (q_grp == 0U) { prims::NamedBarrier<1, 2>::sync(); }
	else if (q_grp == 1U) { prims::NamedBarrier<2, 2>::sync(); }
	else if (q_grp == 2U) { prims::NamedBarrier<3, 2>::sync(); }
	else { prims::NamedBarrier<4, 2>::sync(); }
}

template<class Swizzle>
__attribute__((device, always_inline)) inline void write_swiz_bf16(unsigned char* bytes, int row, int col, prims::Bf16 val) {
	/* SAFETY: caller guarantees `(row, col)` stays inside `Swizzle::bytes` on a 2-byte boundary. */
	*reinterpret_cast<prims::Bf16*>(bytes + static_cast<unsigned>(Swizzle::offset(row, col / 8) + (col % 8) * 2)) = val;
}

template<int PRows>
[[nodiscard]] __attribute__((device, always_inline)) inline auto load_p_a(prims::Bf16 const (&p_buf)[PRows][p_stride], int row_base,
                                                                          int kv_base, uint32_t lane_id) -> prims::AFragment {
	int const m = static_cast<int>(lane_id) / 8;
	prims::Matrices4 const mat = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(
	    prims::shared_address(&p_buf[row_base + 8 * (m % 2) + (static_cast<int>(lane_id) % 8)][kv_base + 8 * (m / 2)]));
	return {.reg = {mat.reg[0], mat.reg[1], mat.reg[2], mat.reg[3]}};
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto mbar(unsigned long long& b) -> prims::Mbarrier {
	return {.address = prims::shared_address(&b)};
}

template<int KSteps>
__attribute__((device, always_inline)) inline void mma_qk_32(prims::Accumulator (&s_part)[4], prims::SharedAddress q_addr,
                                                             prims::SharedAddress k_addr, int q_row_base, int d_base, uint32_t lane_id) {
	qwen4::zero_accs(s_part);
#pragma unroll
	for (int ks = 0; ks < KSteps; ++ks) {
		prims::AFragment const aq = prims::ldmatrix_a<QSwizzle, prims::fragment::Transpose::Plain>(q_addr, q_row_base, d_base + ks * 16, lane_id);
		prims::Matrices4 const bk0 = prims::ldmatrix_b2<KvSwizzle, prims::fragment::Transpose::Plain>(k_addr, 0, d_base + ks * 16, lane_id);
		prims::Matrices4 const bk1 = prims::ldmatrix_b2<KvSwizzle, prims::fragment::Transpose::Plain>(k_addr, 16, d_base + ks * 16, lane_id);
		prims::mma(s_part[0], aq, {.reg = {bk0.reg[0], bk0.reg[1]}}); prims::mma(s_part[1], aq, {.reg = {bk0.reg[2], bk0.reg[3]}});
		prims::mma(s_part[2], aq, {.reg = {bk1.reg[0], bk1.reg[1]}}); prims::mma(s_part[3], aq, {.reg = {bk1.reg[2], bk1.reg[3]}});
	}
}

/** Shared `P[16, 32] @ V[32, 16*DPairs]` MMA step shared by Dense (`DPairs=8`) and Sparse (`DPairs=2`) FA2. */
template<int PRows, int DPairs>
__attribute__((device, always_inline)) inline void mma_pv_32(prims::Accumulator (&o_acc)[2 * DPairs],
                                                             prims::Bf16 const (&p_buf)[PRows][p_stride], int p_row_base,
                                                             prims::SharedAddress v_addr, int d_warp_base, uint32_t lane_id) {
#pragma unroll
	for (int pv_k = 0; pv_k < 2; ++pv_k) {
		prims::AFragment const ap = load_p_a(p_buf, p_row_base, pv_k * 16, lane_id);
#pragma unroll
		for (int dp = 0; dp < DPairs; ++dp) {
			prims::Matrices4 const bv = prims::ldmatrix_b2<KvSwizzle, prims::fragment::Transpose::Transposed>(
			    v_addr, pv_k * 16, d_warp_base + dp * 16, lane_id);
			prims::mma(o_acc[2 * dp], ap, {.reg = {bv.reg[0], bv.reg[1]}});
			prims::mma(o_acc[2 * dp + 1], ap, {.reg = {bv.reg[2], bv.reg[3]}});
		}
	}
}

/** Shared gated FA2 output row epilogue (`o * inv_l * fast_sigmoid(gate)`) for both Dense and Sparse paths. */
template<int DBlocks, int RegLo>
__attribute__((device, always_inline)) inline void write_gated_fa2_row(unsigned* out_words, prims::Bf16 const* q_gate, uint64_t h_idx,
                                                                       int d_warp_base, uint32_t lane_t, float inv_l,
                                                                       prims::Accumulator const (&o_acc)[DBlocks],
                                                                       prims::Policy<prims::Eviction::Last> reused) {
	uint64_t const gate_base = (h_idx * 2U + 1U) * static_cast<uint64_t>(head_dim), out_base = h_idx * static_cast<uint64_t>(head_dim);
#pragma unroll
	for (int db = 0; db < DBlocks; ++db) {
		uint32_t const d0 = static_cast<uint32_t>(d_warp_base + db * 8) + lane_t * 2U;
		float const g0 = prims::sfu::fast_sigmoid(prims::widen(q_gate[gate_base + d0]));
		float const g1 = prims::sfu::fast_sigmoid(prims::widen(q_gate[gate_base + d0 + 1U]));
		prims::store_word(out_words + (out_base + d0) / 2U,
		                  prims::pack_bf16x2(o_acc[db].reg[RegLo] * inv_l * g0, o_acc[db].reg[RegLo + 1] * inv_l * g1).bits, reused);
	}
}

template<QRowPad Pad>
__attribute__((device, always_inline)) inline void load_norm_rope_q_to_swiz(QsaFa2Params const& params, QTileBuf& q_buf, uint32_t tok,
                                                                            uint32_t qh, int dst_row, uint32_t lane_id) {
	uint64_t const q_in_base = (static_cast<uint64_t>(tok) * static_cast<uint64_t>(q_heads) + qh) * 2U * static_cast<uint64_t>(head_dim);
	float q_vals[8];
#pragma unroll
	for (int e = 0; e < 8; ++e) {
		q_vals[e] = prims::widen(params.q_gate[q_in_base + lane_id + static_cast<uint64_t>(e) * 32ULL]);
	}
	qwen4::head_rmsnorm_rope_warp<256U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::StridedInReg>(
	    q_vals, params.q_norm_weight, params.pos0 + tok, lane_id);
#pragma unroll
	for (int e = 0; e < 8; ++e) {
		int const d = static_cast<int>(lane_id + static_cast<uint32_t>(e) * 32U);
		write_swiz_bf16<QSwizzle>(q_buf.bytes, dst_row, d, prims::round_to_bf16(q_vals[e]));
		if constexpr (Pad == QRowPad::ZeroPlus8) {
			write_swiz_bf16<QSwizzle>(q_buf.bytes, dst_row + 8, d, {.bits = 0U});
		}
	}
}

template<model::KvFormat KvFmt, class PosFn>
__attribute__((device, always_inline)) inline void load_kv_tile_32(QsaFa2Params const& params, uint32_t is_v, KvTileBuf& dst,
                                                                   unsigned long long* mbarrier_or_null,
                                                                   prims::Policy<prims::Eviction::First> once, PosFn&& pos_for_row) {
	uint32_t const tid = prims::thread_in_block();
	prims::SharedAddress const dst_addr = prims::shared_address(dst.bytes);
	auto const* const pool_bytes = static_cast<unsigned char const*>(params.kv_pool);
	if constexpr (KvFmt == model::KvFormat::Bf16) {
		constexpr uint32_t cpr = static_cast<uint32_t>((head_dim * 2) / 16);
#pragma unroll
		for (uint32_t iter = 0U; iter < 4U; ++iter) {
			uint32_t const lin = tid + iter * 256U, r = lin / cpr, c = lin % cpr;
			qwen4::KvAddress const addr = TrunkPool::resolve_address(params.block_tables, params.slot, pos_for_row(r));
			prims::copy_async<prims::Prefetch::None>(
			    dst_addr.plus(static_cast<unsigned>(KvSwizzle::offset(static_cast<int>(r), static_cast<int>(c)))),
			    qwen4::aligned_ptr<prims::Chunk>(pool_bytes + TrunkPool::kv_vec_byte_offset<KvFmt>(addr.phys_block, params.qsa_layer, is_v, addr.in_block)) + c,
			    once);
		}
		if (mbarrier_or_null != nullptr) { mbar(*mbarrier_or_null).arrive_on_copies(); }
		else { prims::commit_copies(); prims::wait_copies<0>(); }
	} else {
		constexpr uint32_t fp8_cpr = u_hd / 16U;
#pragma unroll
		for (uint32_t iter = 0U; iter < 2U; ++iter) {
			uint32_t const lin = tid + iter * 256U, r = lin / fp8_cpr, c_fp8 = lin % fp8_cpr;
			qwen4::KvAddress const addr = TrunkPool::resolve_address(params.block_tables, params.slot, pos_for_row(r));
			prims::Chunk const raw = prims::load(
			    qwen4::aligned_ptr<prims::Chunk>(pool_bytes + TrunkPool::kv_vec_byte_offset<KvFmt>(addr.phys_block, params.qsa_layer, is_v, addr.in_block)) + c_fp8,
			    once);
			prims::E4m3DecodedPairs const d0 = prims::decode_e4m3_x4(raw.word[0]);
			prims::E4m3DecodedPairs const d1 = prims::decode_e4m3_x4(raw.word[1]);
			prims::E4m3DecodedPairs const d2 = prims::decode_e4m3_x4(raw.word[2]);
			prims::E4m3DecodedPairs const d3 = prims::decode_e4m3_x4(raw.word[3]);
			int const c_lo = static_cast<int>(c_fp8 * 2U);
			prims::store_shared(dst_addr.plus(static_cast<unsigned>(KvSwizzle::offset(static_cast<int>(r), c_lo))),
			                    {.word = {d0.lo.bits, d0.hi.bits, d1.lo.bits, d1.hi.bits}});
			prims::store_shared(dst_addr.plus(static_cast<unsigned>(KvSwizzle::offset(static_cast<int>(r), c_lo + 1))),
			                    {.word = {d2.lo.bits, d2.hi.bits, d3.lo.bits, d3.hi.bits}});
		}
		if (mbarrier_or_null != nullptr) { mbar(*mbarrier_or_null).arrive(); }
	}
}

__attribute__((device, always_inline)) inline void write_compressed_indexer_group(QsaFa2Params const& params, uint32_t grp, uint32_t lane_id) {
	uint32_t const group_pos = grp * u_ic;
	float k_mean[4];
#pragma unroll
	for (int e = 0; e < 4; ++e) {
		uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U;
		float acc = 0.0F;
#pragma unroll
		for (uint32_t t = 0U; t < 4U; ++t) {
			uint32_t const p = group_pos + t;
			acc += prims::widen(p < params.pos0 ? params.idx_k_tail[TrunkPool::idx_k_tail_offset(params.slot, params.qsa_layer, t) + d]
			                                    : params.idx_qk_in[(static_cast<uint64_t>(p - params.pos0) * 5U + 4U) * u_id + d]);
		}
		k_mean[e] = acc * 0.25F;
	}
	qwen4::head_rmsnorm_rope_warp<128U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::StridedInReg>(k_mean, params.idx_k_norm_weight, group_pos, lane_id);
	qwen4::KvAddress const addr = TrunkPool::resolve_address(params.block_tables, params.slot, group_pos);
	model::Count const dst_base = TrunkPool::idx_k_elem_offset(addr.phys_block, params.qsa_layer, addr.in_block / u_ic);
#pragma unroll
	for (int e = 0; e < 4; ++e) { params.idx_k_pool[dst_base + lane_id + static_cast<model::Count>(e) * 32U] = prims::round_to_bf16(k_mean[e]); }
}

/** Phase 1: Fused paged KV cache writer (direct chunked warp store, zero SMEM bounce), compressed Indexer K, and DFlash2 taps. */
template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_phase1_kv_idx_taps(QsaFa2Params const& params) {
	uint32_t const cta = prims::block(), n_ctas = prims::grid_blocks(), warp = prims::warp_in_block(), lane_id = prims::lane(), tid = prims::thread_in_block();
	auto const once = prims::policy<prims::Eviction::First>();
	uint32_t const num_tiles = (params.chunk_tokens + u_qr - 1U) / u_qr;
	int const tap_slot = model::df2_tap_slot(params.layer_idx);
	uint32_t const tap_start = params.prompt_len > static_cast<uint32_t>(model::df2_window) ? params.prompt_len - static_cast<uint32_t>(model::df2_window) : 0U;

	for (uint32_t tile = cta; tile < num_tiles; tile += n_ctas) {
		uint32_t const tok_base = tile * u_qr, tile_end = tok_base + u_qr < params.chunk_tokens ? tok_base + u_qr : params.chunk_tokens;
		if (tap_slot >= 0 && params.df2_mix_in != nullptr && params.df2_tap_out != nullptr && params.pos0 + tile_end > tap_start) {
			constexpr uint32_t hc = static_cast<uint32_t>((model::hidden * 2) / 16);
			auto const* const mix_c = qwen4::aligned_ptr<prims::Chunk>(params.df2_mix_in);
			auto* const tap_c = qwen4::aligned_ptr<prims::Chunk>(params.df2_tap_out) + static_cast<uint64_t>(tap_slot) * model::df2_window * hc;
			for (uint32_t tok = tok_base; tok < tile_end; ++tok) {
				uint32_t const pos = params.pos0 + tok;
				if (pos >= tap_start && pos < params.prompt_len && tid < hc) {
					prims::store(tap_c + static_cast<uint64_t>(pos - tap_start) * hc + tid, prims::load(mix_c + static_cast<uint64_t>(tok) * hc + tid, once), once);
				}
			}
		}
		for (uint32_t tok = tok_base + warp; tok < tile_end; tok += u_tw) {
			uint32_t const pos = params.pos0 + tok;
			uint64_t const kv_in = static_cast<uint64_t>(tok) * u_hd;
			float kv[8], vv[8];
			qwen4::unpack_chunk_only(prims::load(qwen4::aligned_ptr<prims::Chunk>(params.k_in + kv_in) + lane_id, once), kv);
			qwen4::unpack_chunk_only(prims::load(qwen4::aligned_ptr<prims::Chunk>(params.v_in + kv_in) + lane_id, once), vv);
			qwen4::head_rmsnorm_rope_warp<256U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(kv, params.k_norm_weight, pos, lane_id);
			qwen4::KvAddress const addr = TrunkPool::resolve_address(params.block_tables, params.slot, pos);
			TrunkPool::store_kv_vector_warp<KvFmt>(params.kv_pool, addr.phys_block, params.qsa_layer, 0U, addr.in_block, kv, lane_id);
			TrunkPool::store_kv_vector_warp<KvFmt>(params.kv_pool, addr.phys_block, params.qsa_layer, 1U, addr.in_block, vv, lane_id);
		}
	}

	auto copy_tail_tok = [&] __attribute__((always_inline)) (uint32_t tok, uint32_t tail_slot) {
		uint64_t const sb = (static_cast<uint64_t>(tok) * 5U + 4U) * u_id;
		model::Count const db = TrunkPool::idx_k_tail_offset(params.slot, params.qsa_layer, tail_slot);
#pragma unroll
		for (int e = 0; e < 4; ++e) { uint32_t const d = lane_id + static_cast<uint32_t>(e) * 32U; params.idx_k_tail[db + d] = params.idx_qk_in[sb + d]; }
	};
	uint32_t const first_grp = params.pos0 / u_ic, total_end = params.pos0 + params.chunk_tokens, complete_end_grp = total_end / u_ic;
	if (complete_end_grp > first_grp) {
		if (cta == 0U && warp == 0U) {
			write_compressed_indexer_group(params, first_grp, lane_id);
			prims::sync_warp();
			uint32_t const tail_start = complete_end_grp * u_ic;
			for (uint32_t t = 0U; t < total_end - tail_start; ++t) { copy_tail_tok((tail_start + t) - params.pos0, t); }
		}
		for (uint32_t g = cta * u_tw + warp; g < (complete_end_grp - first_grp) - 1U; g += n_ctas * u_tw) {
			write_compressed_indexer_group(params, first_grp + 1U + g, lane_id);
		}
	} else if (cta == 0U && warp == 0U) {
		for (uint32_t tok = 0U; tok < params.chunk_tokens; ++tok) { copy_tail_tok(tok, (params.pos0 + tok) & 3U); }
	}
	prims::sync_block();
	if (tid == 0U) { prims::release_add(params.phase_sync_counter, 1U); prims::await_count(params.phase_sync_counter, n_ctas, prims::remote_backoff); }
	prims::sync_block();
}

/** Phase 2 (Dense path, `kv_len <= 2048`): 64-row FlashAttention-2 with `mma.sync.m16n8k16`, SFU `ex2_approx`. */
template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_dense_fa2(QsaFa2Params const& params, QsaFa2Shared& smem) {
	uint32_t const cta = prims::block(), n_ctas = prims::grid_blocks(), warp = prims::warp_in_block(), lane_id = prims::lane();
	uint32_t const q_grp = warp / 2U, d_half = warp % 2U, lane_g = lane_id / 4U, lane_t = lane_id % 4U;
	AllWarpsSync all_sync{};
	auto const [once, reused] = qwen4::policies();
	uint32_t const total_items = ((params.chunk_tokens + u_qr - 1U) / u_qr) * u_qh;

	for (uint32_t item = cta; item < total_items; item += n_ctas) {
		uint32_t const tok_base = (item / u_qh) * u_qr, qh = item % u_qh;
		uint32_t const tile_valid = tok_base + u_qr <= params.chunk_tokens ? u_qr : (params.chunk_tokens - tok_base);
		uint32_t const active_kv_len = (params.pos0 + tok_base + tile_valid) < params.kv_len ? (params.pos0 + tok_base + tile_valid) : params.kv_len;
		uint32_t const num_kv_blocks = (active_kv_len + u_kvt - 1U) / u_kvt;

		for (uint32_t r = warp; r < u_qr; r += u_tw) {
			if (r < tile_valid) { load_norm_rope_q_to_swiz<QRowPad::Single>(params, smem.dense.q_tile, tok_base + r, qh, static_cast<int>(r), lane_id); }
			else {
#pragma unroll
				for (int e = 0; e < 8; ++e) {
					write_swiz_bf16<QSwizzle>(smem.dense.q_tile.bytes, static_cast<int>(r), static_cast<int>(lane_id + static_cast<uint32_t>(e) * 32U), {.bits = 0U});
				}
			}
		}

		prims::Accumulator o_acc[16];
		qwen4::zero_accs(o_acc);
		float m_row[2] = {neg_inf_score, neg_inf_score}, l_row[2] = {0.0F, 0.0F};
		if (prims::thread_in_block() == 0U) {
			unsigned const nt = static_cast<unsigned>(qsa_fa2_budget.threads);
			mbar(smem.k_barriers[0]).init(nt); mbar(smem.k_barriers[1]).init(nt); mbar(smem.v_barrier).init(nt);
		}
		all_sync.sync();

		prims::SharedAddress const q_addr = prims::shared_address(smem.dense.q_tile.bytes), v_addr = prims::shared_address(smem.dense.v_tile.bytes);
		int const d_warp_base = static_cast<int>(d_half) * 128, q_row_base = static_cast<int>(q_grp) * 16;
		auto issue_dense_kv = [&] __attribute__((always_inline)) (uint32_t is_v, KvTileBuf& dst, unsigned long long& bar, uint32_t kv_start) {
			load_kv_tile_32<KvFmt>(params, is_v, dst, &bar, once, [&] __attribute__((always_inline)) (uint32_t r) -> uint32_t {
				return (kv_start + r) < params.kv_len ? (kv_start + r) : (params.kv_len - 1U);
			});
		};
		if (num_kv_blocks > 0U) { issue_dense_kv(0U, smem.dense.k_stage[0], smem.k_barriers[0], 0U); }

		for (uint32_t kb = 0U; kb < num_kv_blocks; ++kb) {
			uint32_t const cur = kb & 1U, kv_start = kb * u_kvt;
			mbar(smem.k_barriers[cur]).wait((kb >> 1U) & 1U, prims::block_backoff);
			issue_dense_kv(1U, smem.dense.v_tile, smem.v_barrier, kv_start);

			prims::Accumulator s_part[4];
			mma_qk_32<8>(s_part, q_addr, prims::shared_address(smem.dense.k_stage[cur].bytes), q_row_base, d_warp_base, lane_id);
			int const r0 = q_row_base + static_cast<int>(lane_g);
			auto scatter_s = [&] __attribute__((always_inline)) <ScoreWrite Op>() {
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					int const c0 = tb * 8 + static_cast<int>(lane_t) * 2;
					if constexpr (Op == ScoreWrite::Add) {
						smem.dense.s_scores[r0][c0] += s_part[tb].reg[0];     smem.dense.s_scores[r0][c0 + 1] += s_part[tb].reg[1];
						smem.dense.s_scores[r0 + 8][c0] += s_part[tb].reg[2]; smem.dense.s_scores[r0 + 8][c0 + 1] += s_part[tb].reg[3];
					} else {
						smem.dense.s_scores[r0][c0] = s_part[tb].reg[0];      smem.dense.s_scores[r0][c0 + 1] = s_part[tb].reg[1];
						smem.dense.s_scores[r0 + 8][c0] = s_part[tb].reg[2];  smem.dense.s_scores[r0 + 8][c0 + 1] = s_part[tb].reg[3];
					}
				}
			};
			if (d_half == 0U) { scatter_s.template operator()<ScoreWrite::Store>(); }
			sync_q_pair(q_grp);
			if (d_half == 1U) { scatter_s.template operator()<ScoreWrite::Add>(); }
			sync_q_pair(q_grp);

#pragma unroll
			for (int ri = 0; ri < 2; ++ri) {
				int const row = ri == 0 ? r0 : (r0 + 8);
				uint32_t const q_pos = params.pos0 + tok_base + static_cast<uint32_t>(row);
				float vals[8], local_max = neg_inf_score, local_sum = 0.0F;
#pragma unroll
				for (model::Count tb = 0; tb < 4; ++tb) {
					int const c0 = static_cast<int>(tb) * 8 + static_cast<int>(lane_t) * 2;
					uint32_t const kp0 = kv_start + static_cast<uint32_t>(c0);
					vals[2 * tb] = (kp0 <= q_pos && kp0 < params.kv_len) ? smem.dense.s_scores[row][c0] * qsa_scale_log2 : neg_inf_score;
					vals[2 * tb + 1] = (kp0 + 1U <= q_pos && kp0 + 1U < params.kv_len) ? smem.dense.s_scores[row][c0 + 1] * qsa_scale_log2 : neg_inf_score;
					local_max = __builtin_fmaxf(local_max, __builtin_fmaxf(vals[2 * tb], vals[2 * tb + 1]));
				}
				float const m_new = __builtin_fmaxf(m_row[ri], qwen4::quad_max(local_max)), rescale = prims::sfu::ex2_approx(m_row[ri] - m_new);
				l_row[ri] *= rescale;
#pragma unroll
				for (int db = 0; db < 16; ++db) { o_acc[db].reg[ri == 0 ? 0 : 2] *= rescale; o_acc[db].reg[ri == 0 ? 1 : 3] *= rescale; }
#pragma unroll
				for (model::Count tb = 0; tb < 4; ++tb) {
					int const c0 = static_cast<int>(tb) * 8 + static_cast<int>(lane_t) * 2;
					float const p0 = vals[2 * tb] > (neg_inf_score * 0.5F) ? prims::sfu::ex2_approx(vals[2 * tb] - m_new) : 0.0F;
					float const p1 = vals[2 * tb + 1] > (neg_inf_score * 0.5F) ? prims::sfu::ex2_approx(vals[2 * tb + 1] - m_new) : 0.0F;
					local_sum += p0 + p1;
					if (d_half == 0U) { smem.dense.p_bf16[row][c0] = prims::round_to_bf16(p0); smem.dense.p_bf16[row][c0 + 1] = prims::round_to_bf16(p1); }
				}
				l_row[ri] += qwen4::quad_sum(local_sum);
				m_row[ri] = m_new;
			}
			mbar(smem.v_barrier).wait(cur, prims::block_backoff);
			all_sync.sync();
			if (kb + 1U < num_kv_blocks) { issue_dense_kv(0U, smem.dense.k_stage[cur ^ 1U], smem.k_barriers[cur ^ 1U], (kb + 1U) * u_kvt); }
			mma_pv_32<q_rows, 8>(o_acc, smem.dense.p_bf16, q_row_base, v_addr, d_warp_base, lane_id);
			all_sync.sync();
		}

		if (prims::thread_in_block() == 0U) {
			mbar(smem.k_barriers[0]).invalidate(); mbar(smem.k_barriers[1]).invalidate(); mbar(smem.v_barrier).invalidate();
		}
		auto* const out_words = qwen4::aligned_ptr<unsigned>(params.out);
		uint32_t const r0 = static_cast<uint32_t>(q_row_base) + lane_g;
		if (r0 < tile_valid) {
			write_gated_fa2_row<16, 0>(out_words, params.q_gate, static_cast<uint64_t>(tok_base + r0) * u_qh + qh,
			                           d_warp_base, lane_t, prims::sfu::rcp_approx(l_row[0] + 1.0e-30F), o_acc, reused);
		}
		if (r0 + 8U < tile_valid) {
			write_gated_fa2_row<16, 2>(out_words, params.q_gate, static_cast<uint64_t>(tok_base + r0 + 8U) * u_qh + qh,
			                           d_warp_base, lane_t, prims::sfu::rcp_approx(l_row[1] + 1.0e-30F), o_acc, reused);
		}
		all_sync.sync();
	}
}

/** Phase 2 (Sparse path, `kv_len > 2048`): per-row top-512 radix selection + GQA-8 Tensor-Core attention. */
template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_sparse_fa2(QsaFa2Params const& params, QsaFa2Shared& smem) {
	uint32_t const cta = prims::block(), n_ctas = prims::grid_blocks(), tid = prims::thread_in_block(), warp = prims::warp_in_block(),
	               lane_id = prims::lane(), lane_g = lane_id / 4U, lane_t = lane_id % 4U;
	AllWarpsSync all_sync{};
	auto const [once, reused] = qwen4::policies();
	auto* const out_words = qwen4::aligned_ptr<unsigned>(params.out);
	uint32_t* const cta_scores = params.idx_scores_ws + static_cast<model::Count>(cta) * qsa_max_compressed_blocks;
	prims::SharedAddress const q_addr = prims::shared_address(smem.sparse.q_rows_buf.bytes), k_addr = prims::shared_address(smem.sparse.k_tile.bytes),
	                           v_addr = prims::shared_address(smem.sparse.attn.v_tile.bytes);

	for (uint32_t tok = cta; tok < params.chunk_tokens; tok += n_ctas) {
		uint32_t const q_pos = params.pos0 + tok;
		if (warp < static_cast<uint32_t>(idx_q_heads)) {
			uint64_t const q_idx_base = (static_cast<uint64_t>(tok) * 5U + warp) * u_id;
			float qv[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) { qv[e] = prims::widen(params.idx_qk_in[q_idx_base + lane_id + static_cast<uint64_t>(e) * 32ULL]); }
			qwen4::head_rmsnorm_rope_warp<128U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::StridedInReg>(qv, params.idx_q_norm_weight, q_pos, lane_id);
#pragma unroll
			for (int e = 0; e < 4; ++e) { smem.sparse.radix.q_idx[warp][lane_id + static_cast<uint32_t>(e) * 32U] = qv[e]; }
		}
		all_sync.sync();

		uint32_t const num_complete = q_pos / u_ic;
		if (num_complete > u_ib) {
			for (uint32_t blk = warp; blk < num_complete; blk += u_tw) {
				uint32_t const phys_blk = params.block_tables[static_cast<model::Count>(params.slot) * model::kv_table_blocks + (blk >> 4U)];
				uint32_t const sb = qwen4::score_indexer_block_warp(
				    smem.sparse.radix.q_idx, params.idx_k_pool + TrunkPool::idx_k_elem_offset(phys_blk, params.qsa_layer, blk & 15U), lane_id);
				if (lane_id == 0U) { cta_scores[blk] = sb; }
			}
			all_sync.sync();
		}
		uint32_t const n_blks = qwen4::select_top512_radix(
		    smem.sparse.radix.radix, cta_scores, num_complete, tid, warp, lane_id, all_sync,
		    [&] __attribute__((always_inline)) (unsigned out_idx, unsigned blk_id) { smem.sparse.selected_blocks[out_idx] = blk_id; });
		if (tid == 0U) { smem.sparse.num_selected = n_blks; }
		all_sync.sync();

		uint32_t const tail_start = num_complete * u_ic, blk_tokens = n_blks * u_ic, total_sel = blk_tokens + (q_pos - tail_start) + 1U;
		uint32_t const num_tiles = (total_sel + u_kvt - 1U) / u_kvt;
		load_norm_rope_q_to_swiz<QRowPad::ZeroPlus8>(params, smem.sparse.q_rows_buf, tok, warp, static_cast<int>(warp), lane_id);
		if (lane_id == 0U) { smem.sparse.row_m[warp] = neg_inf_score; smem.sparse.row_l[warp] = 0.0F; }
		prims::Accumulator o_acc[4];
		qwen4::zero_accs(o_acc);
		all_sync.sync();

		int const d_warp_base = static_cast<int>(warp) * 32;
		for (uint32_t t_idx = 0U; t_idx < num_tiles; ++t_idx) {
			uint32_t const tile_tok_base = t_idx * u_kvt;
			auto sparse_pos = [&] __attribute__((always_inline)) (uint32_t r) -> uint32_t {
				uint32_t const si = tile_tok_base + r;
				return si < blk_tokens ? (smem.sparse.selected_blocks[si >> 2U] * 4U + (si & 3U))
				                       : (si < total_sel ? (tail_start + (si - blk_tokens)) : tail_start);
			};
			load_kv_tile_32<KvFmt>(params, 0U, smem.sparse.k_tile, nullptr, once, sparse_pos);
			all_sync.sync();

			prims::Accumulator s_part[4];
			mma_qk_32<2>(s_part, q_addr, k_addr, 0, d_warp_base, lane_id);
#pragma unroll
			for (int tb = 0; tb < 4; ++tb) {
				int const c0 = tb * 8 + static_cast<int>(lane_t) * 2;
				smem.sparse.s_partials[warp][lane_g][c0] = s_part[tb].reg[0];
				smem.sparse.s_partials[warp][lane_g][c0 + 1] = s_part[tb].reg[1];
			}
			all_sync.sync();

			float score_sum = 0.0F;
#pragma unroll
			for (int p = 0; p < total_warps; ++p) { score_sum += smem.sparse.s_partials[p][warp][lane_id]; }
			bool const tok_valid = (tile_tok_base + lane_id) < total_sel;
			float const s_scaled = tok_valid ? (score_sum * qsa_scale_log2) : neg_inf_score;
			float const m_old = smem.sparse.row_m[warp], m_new = __builtin_fmaxf(m_old, prims::warp_max(s_scaled));
			float const rescale = prims::sfu::ex2_approx(m_old - m_new), p_val = tok_valid ? prims::sfu::ex2_approx(s_scaled - m_new) : 0.0F;
			float const tile_sum = prims::warp_sum(p_val);
			smem.sparse.p_row[warp][lane_id] = prims::round_to_bf16(p_val);
			smem.sparse.p_row[warp + 8U][lane_id] = {.bits = 0U};
			if (lane_id == 0U) { smem.sparse.row_m[warp] = m_new; smem.sparse.row_l[warp] = smem.sparse.row_l[warp] * rescale + tile_sum; smem.sparse.row_rescale[warp] = rescale; }
			load_kv_tile_32<KvFmt>(params, 1U, smem.sparse.attn.v_tile, nullptr, once, sparse_pos);
			all_sync.sync();

			float const hr = smem.sparse.row_rescale[lane_g];
#pragma unroll
			for (int db = 0; db < 4; ++db) { o_acc[db].reg[0] *= hr; o_acc[db].reg[1] *= hr; }
			mma_pv_32<16, 2>(o_acc, smem.sparse.p_row, 0, v_addr, d_warp_base, lane_id);
			all_sync.sync();
		}
		write_gated_fa2_row<4, 0>(out_words, params.q_gate, static_cast<uint64_t>(tok) * u_qh + lane_g,
		                          d_warp_base, lane_t, prims::sfu::rcp_approx(smem.sparse.row_l[lane_g] + 1.0e-30F), o_acc, reused);
		all_sync.sync();
	}
}

#endif

}

inline constexpr prims::Budget qsa_fa2_budget = qsa_detail::qsa_fa2_budget;

#if defined(__CUDA_ARCH__)

template<model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_qsa_fa2_prefill(QsaFa2Params const& params) {
	if (params.chunk_tokens == 0U || params.kv_len == 0U) {
		return;
	}
	auto& smem = prims::shared_layout<qsa_fa2_budget, qsa_detail::QsaFa2Shared>();
	qsa_detail::run_phase1_kv_idx_taps<KvFmt>(params);
	if (params.kv_len <= static_cast<uint32_t>(model::idx_budget_tokens)) {
		qsa_detail::run_dense_fa2<KvFmt>(params, smem);
	} else {
		qsa_detail::run_sparse_fa2<KvFmt>(params, smem);
	}
}

#endif

}
