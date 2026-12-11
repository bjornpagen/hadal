// SPDX-License-Identifier: AGPL-3.0-only
//
// Chunked Tensor-Core WY Gated DeltaNet prefill (`CHUNK = 32`, `gdn_keyhead` CTA schedule: 2 V-heads per CTA sharing
// 1 K-head, 2-stage `cp.async.cg` double-buffering). Performs causal `conv1d(k=4)` + `fast_silu`, L2-normalized Q/K,
// FP32 cumulative decay `g_cum`, STRICT FP32 lower-triangular solve `T = (I + strictly_lower(A))^{-1}`, register-resident
// FP32 state propagation `S_{c+1}` and intra-chunk attention `O_c` via `mma.sync.m16n8k16`, and sigmoid-gated RMSNorm.
#pragma once

#include "prims/budget.h"
#include "prims/fragment.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/numeric.h"
#include "prims/reduce.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/sync.h"
#include "prims/thread.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

namespace gdn_detail {

inline constexpr int chunk = wy_chunk_size, head_dim = static_cast<int>(model::gdn_head_dim), conv_k = static_cast<int>(model::gdn_conv_k);
inline constexpr int conv_hist_len = conv_k - 1, v_heads_per_cta = static_cast<int>(model::gdn_v_heads_per_card / model::gdn_k_heads_per_card);
inline constexpr int warps_per_v_head = 4, total_warps = v_heads_per_cta * warps_per_v_head, p_stride = chunk + 8;
inline constexpr uint32_t u_chunk = static_cast<uint32_t>(chunk), u_hd = static_cast<uint32_t>(head_dim), u_wpv = static_cast<uint32_t>(warps_per_v_head);
inline constexpr float inv_sqrt_head_dim = 0.08838834764831844F, inv_head_dim = 1.0F / static_cast<float>(head_dim);
static_assert(chunk == 32 && head_dim == 128 && v_heads_per_cta == 2 && total_warps == 8);

using ChunkSwizzle = prims::fragment::XorSwizzle<head_dim * 2, chunk>;
static_assert(prims::fragment::conflict_free<ChunkSwizzle>());

struct alignas(128) SwizzledTile { unsigned char bytes[ChunkSwizzle::bytes]; };

struct GdnWyShared {
	alignas(8) unsigned long long stage_full[2];
	alignas(128) SwizzledTile q_stage[2], k_stage[2], v_stage[2][v_heads_per_cta], w_tile[v_heads_per_cta];
	alignas(128) float t_fp32[v_heads_per_cta][chunk][chunk];
	alignas(128) prims::Bf16 p_tile[v_heads_per_cta][chunk][p_stride];
	alignas(16) float g_cum[v_heads_per_cta][chunk], beta[v_heads_per_cta][chunk];
	alignas(16) prims::Bf16 conv_hist_q[conv_hist_len][head_dim], conv_hist_k[conv_hist_len][head_dim];
	alignas(16) prims::Bf16 conv_hist_v[v_heads_per_cta][conv_hist_len][head_dim];
};

inline constexpr prims::Budget gdn_wy_budget = {
    .threads = total_warps * 32, .registers_per_thread = 248, .shared_bytes = static_cast<int>(sizeof(GdnWyShared)), .blocks_per_sm = 1};

using VHead0Warps = prims::Warps<0, warps_per_v_head>;
using VHead1Warps = prims::Warps<warps_per_v_head, warps_per_v_head>;
using VHead0Barrier = prims::NamedBarrier<1, warps_per_v_head>;
using VHead1Barrier = prims::NamedBarrier<2, warps_per_v_head>;
using AllWarpsBarrier = prims::NamedBarrier<3, total_warps>;
struct GdnWySchedule {
	static constexpr prims::Budget budget = gdn_wy_budget;
	static constexpr int smem_bytes = static_cast<int>(sizeof(GdnWyShared));
	static constexpr int named_barriers_used = 3;
};
static_assert(prims::ValidKernelSchedule<GdnWySchedule> && prims::tiles<VHead0Warps, VHead1Warps>(gdn_wy_budget));

#if defined(__CUDA_ARCH__)

[[nodiscard]] constexpr auto swiz_off(int row, int col) -> unsigned {
	return static_cast<unsigned>(ChunkSwizzle::offset(row, col / 8) + (col % 8) * 2);
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto read_swiz(SwizzledTile const& tile, int row, int col) -> prims::Bf16 {
	/* SAFETY: `row < 32` and `col < 128` keep the byte offset within `ChunkSwizzle::bytes` on a 2-byte boundary. */
	return *reinterpret_cast<prims::Bf16 const*>(tile.bytes + swiz_off(row, col));
}

__attribute__((device, always_inline)) inline void write_swiz(SwizzledTile& tile, int row, int col, prims::Bf16 val) {
	/* SAFETY: `row < 32` and `col < 128` keep the byte offset within `ChunkSwizzle::bytes` on a 2-byte boundary. */
	*reinterpret_cast<prims::Bf16*>(tile.bytes + swiz_off(row, col)) = val;
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto mbar(unsigned long long& b) -> prims::Mbarrier {
	return {.address = prims::shared_address(&b)};
}

__attribute__((device, always_inline)) inline void sync_vhead(uint32_t vh_local) {
	if (vh_local == 0U) { VHead0Barrier::sync(); } else { VHead1Barrier::sync(); }
}

__attribute__((device, always_inline)) inline void zero_2x4(prims::Accumulator (&acc)[2][4]) {
	qwen4::zero_accs(acc[0]); qwen4::zero_accs(acc[1]);
}

__attribute__((device, always_inline)) inline void mma_2x4(prims::Accumulator (&acc)[2][4], prims::AFragment a0, prims::AFragment a1,
                                                           prims::Matrices4 b0, prims::Matrices4 b1) {
	prims::BFragment const f0 = {.reg = {b0.reg[0], b0.reg[1]}}, f1 = {.reg = {b0.reg[2], b0.reg[3]}};
	prims::BFragment const f2 = {.reg = {b1.reg[0], b1.reg[1]}}, f3 = {.reg = {b1.reg[2], b1.reg[3]}};
	prims::mma(acc[0][0], a0, f0); prims::mma(acc[1][0], a1, f0);
	prims::mma(acc[0][1], a0, f1); prims::mma(acc[1][1], a1, f1);
	prims::mma(acc[0][2], a0, f2); prims::mma(acc[1][2], a1, f2);
	prims::mma(acc[0][3], a0, f3); prims::mma(acc[1][3], a1, f3);
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto load_p_b2(prims::Bf16 const (&p_tile)[chunk][p_stride], int i_base,
                                                                           int j_base, uint32_t lane_id) -> prims::Matrices4 {
	int const matrix = static_cast<int>(lane_id) / 8;
	return prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(
	    prims::shared_address(&p_tile[i_base + 8 * (matrix / 2) + (static_cast<int>(lane_id) % 8)][j_base + 8 * (matrix % 2)]));
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto state_to_a_fragment(prims::Accumulator const& left,
                                                                                     prims::Accumulator const& right) -> prims::AFragment {
	return {.reg = {prims::pack_bf16x2(left.reg[0], left.reg[1]).bits, prims::pack_bf16x2(left.reg[2], left.reg[3]).bits,
	                prims::pack_bf16x2(right.reg[0], right.reg[1]).bits, prims::pack_bf16x2(right.reg[2], right.reg[3]).bits}};
}

/** Accumulates `acc[2][4] += src^T[d_base..+31, 0..31] @ p_tile^T[0..31, 0..31]` via `mma.sync.m16n8k16`. */
__attribute__((device, always_inline)) inline void mma_trans_p_2x4(prims::Accumulator (&acc)[2][4], prims::SharedAddress src_addr,
                                                                   int d_base, prims::Bf16 const (&p_tile)[chunk][p_stride],
                                                                   uint32_t lane_id) {
#pragma unroll
	for (int j_step = 0; j_step < 2; ++j_step) {
		prims::AFragment const a0 = prims::ldmatrix_a<ChunkSwizzle, prims::fragment::Transpose::Transposed>(src_addr, j_step * 16, d_base, lane_id);
		prims::AFragment const a1 = prims::ldmatrix_a<ChunkSwizzle, prims::fragment::Transpose::Transposed>(src_addr, j_step * 16, d_base + 16, lane_id);
		mma_2x4(acc, a0, a1, load_p_b2(p_tile, 0, j_step * 16, lane_id), load_p_b2(p_tile, 16, j_step * 16, lane_id));
	}
}

/** Accumulates `acc[2][4] += s_state[32_v x 128_k] @ tile^T[128_k x 32_t]` via `mma.sync.m16n8k16`. */
__attribute__((device, always_inline)) inline void mma_state_tile_2x4(prims::Accumulator (&acc)[2][4],
                                                                      prims::Accumulator const (&s_state)[2][16],
                                                                      prims::SharedAddress tile_addr, uint32_t lane_id) {
#pragma unroll
	for (model::Count kb = 0; kb < 8; ++kb) {
		mma_2x4(acc, state_to_a_fragment(s_state[0][2 * kb], s_state[0][2 * kb + 1]),
		        state_to_a_fragment(s_state[1][2 * kb], s_state[1][2 * kb + 1]),
		        prims::ldmatrix_b2<ChunkSwizzle, prims::fragment::Transpose::Plain>(tile_addr, 0, static_cast<int>(kb) * 16, lane_id),
		        prims::ldmatrix_b2<ChunkSwizzle, prims::fragment::Transpose::Plain>(tile_addr, 16, static_cast<int>(kb) * 16, lane_id));
	}
}

/** Computes 32x32 chunk dot `a_addr @ b_addr^T` across 4 warps and invokes `emit(row, col, dot_val)` for each output. */
template<class EmitFn>
__attribute__((device, always_inline)) inline void mma_chunk_dot_32x32(prims::SharedAddress a_addr, prims::SharedAddress b_addr,
                                                                       uint32_t w_in_vh, uint32_t lane_id, uint32_t lane_g,
                                                                       uint32_t lane_t, EmitFn&& emit) {
	int const row_blk = static_cast<int>(w_in_vh / 2U), col_pair = static_cast<int>(w_in_vh % 2U);
	prims::Accumulator d0 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}}, d1 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
	for (int kb = 0; kb < head_dim / 16; ++kb) {
		prims::AFragment const af = prims::ldmatrix_a<ChunkSwizzle, prims::fragment::Transpose::Plain>(a_addr, row_blk * 16, kb * 16, lane_id);
		prims::Matrices4 const bf = prims::ldmatrix_b2<ChunkSwizzle, prims::fragment::Transpose::Plain>(b_addr, col_pair * 16, kb * 16, lane_id);
		prims::mma(d0, af, {.reg = {bf.reg[0], bf.reg[1]}});
		prims::mma(d1, af, {.reg = {bf.reg[2], bf.reg[3]}});
	}
	int const r0 = row_blk * 16 + static_cast<int>(lane_g), c0 = col_pair * 16 + static_cast<int>(lane_t);
	emit(r0, c0, d0.reg[0]);     emit(r0, c0 + 1, d0.reg[1]);
	emit(r0 + 8, c0, d0.reg[2]); emit(r0 + 8, c0 + 1, d0.reg[3]);
	emit(r0, c0 + 8, d1.reg[0]); emit(r0, c0 + 9, d1.reg[1]);
	emit(r0 + 8, c0 + 8, d1.reg[2]); emit(r0 + 8, c0 + 9, d1.reg[3]);
}

enum class ScatterOp : uint8_t { Direct, Diff };
enum class StateIo : uint8_t { Load, Store };

/** Scatters `[2][4]` MMA accumulators (or `a - b` for `ScatterOp::Diff`) into swizzled BF16 `tile[t][d]`. */
template<ScatterOp Op>
__attribute__((device, always_inline)) inline void scatter_2x4_swiz(SwizzledTile& tile, int d_base, uint32_t lane_g, uint32_t lane_t,
                                                                    prims::Accumulator const (&a)[2][4],
                                                                    prims::Accumulator const (&b)[2][4]) {
#pragma unroll
	for (int vb = 0; vb < 2; ++vb) {
		int const d0 = d_base + vb * 16 + static_cast<int>(lane_g);
#pragma unroll
		for (int tb = 0; tb < 4; ++tb) {
			int const t0 = tb * 8 + static_cast<int>(lane_t);
			auto pick = [&] __attribute__((always_inline)) (int r) -> prims::Bf16 {
				return prims::round_to_bf16(Op == ScatterOp::Diff ? (a[vb][tb].reg[r] - b[vb][tb].reg[r]) : a[vb][tb].reg[r]);
			};
			write_swiz(tile, t0, d0, pick(0));     write_swiz(tile, t0 + 1, d0, pick(1));
			write_swiz(tile, t0, d0 + 8, pick(2)); write_swiz(tile, t0 + 1, d0 + 8, pick(3));
		}
	}
}

template<StateIo Dir>
__attribute__((device, always_inline)) inline void transfer_state_2x16(prims::Accumulator (&s_state)[2][16], prims::Word2* state_pairs,
                                                                       uint64_t state_vh_pair_base, uint32_t w_in_vh, uint32_t lane_g,
                                                                       uint32_t lane_pair, prims::Policy<prims::Eviction::First> once) {
	constexpr uint64_t row_pairs = static_cast<uint64_t>(head_dim) / 2ULL;
#pragma unroll
	for (int vb = 0; vb < 2; ++vb) {
		uint32_t const v_row0 = w_in_vh * 32U + static_cast<uint32_t>(vb) * 16U + lane_g;
#pragma unroll
		for (int kb = 0; kb < 16; ++kb) {
			uint64_t const off0 = state_vh_pair_base + static_cast<uint64_t>(v_row0) * row_pairs + static_cast<uint64_t>(kb) * 4ULL + lane_pair;
			uint64_t const off1 = off0 + 8ULL * row_pairs;
			if constexpr (Dir == StateIo::Load) {
				prims::Word2 const p0 = prims::load_v2(state_pairs + off0, once);
				prims::Word2 const p1 = prims::load_v2(state_pairs + off1, once);
				s_state[vb][kb].reg[0] = __builtin_bit_cast(float, p0.word[0]);
				s_state[vb][kb].reg[1] = __builtin_bit_cast(float, p0.word[1]);
				s_state[vb][kb].reg[2] = __builtin_bit_cast(float, p1.word[0]);
				s_state[vb][kb].reg[3] = __builtin_bit_cast(float, p1.word[1]);
			} else {
				prims::store_v2(state_pairs + off0,
				                {.word = {__builtin_bit_cast(unsigned, s_state[vb][kb].reg[0]), __builtin_bit_cast(unsigned, s_state[vb][kb].reg[1])}},
				                once);
				prims::store_v2(state_pairs + off1,
				                {.word = {__builtin_bit_cast(unsigned, s_state[vb][kb].reg[2]), __builtin_bit_cast(unsigned, s_state[vb][kb].reg[3])}},
				                once);
			}
		}
	}
}

__attribute__((device, always_inline)) inline void prefetch_chunk_async(GdnWyParams const& params, GdnWyShared& smem, uint32_t kh,
                                                                        uint32_t chunk_idx, uint32_t stage,
                                                                        prims::Policy<prims::Eviction::First> once) {
	uint32_t const tid = prims::thread_in_block(), tok_base = chunk_idx * static_cast<uint32_t>(chunk);
	constexpr uint32_t cph = static_cast<uint32_t>((head_dim * 2) / 16), qkv_cpr = static_cast<uint32_t>((model::gdn_conv_channels_per_card * 2) / 16);
	constexpr uint32_t kc = static_cast<uint32_t>((model::gdn_k_heads_per_card * model::gdn_head_dim * 2) / 16), vc = kc * 2U;
	auto const* const qkv_chunks = qwen4::aligned_ptr<prims::Chunk>(params.qkv);
	prims::SharedAddress const q_dst = prims::shared_address(smem.q_stage[stage].bytes), k_dst = prims::shared_address(smem.k_stage[stage].bytes);
	prims::SharedAddress const v0_dst = prims::shared_address(smem.v_stage[stage][0].bytes), v1_dst = prims::shared_address(smem.v_stage[stage][1].bytes);

#pragma unroll
	for (uint32_t iter = 0U; iter < 2U; ++iter) {
		uint32_t const lin = tid + iter * 256U, r = lin / cph, c = lin % cph;
		uint32_t const safe_tok = (tok_base + r) < params.chunk_tokens ? (tok_base + r) : (params.chunk_tokens - 1U);
		uint64_t const row_off = static_cast<uint64_t>(safe_tok) * qkv_cpr + c;
		unsigned const s_off = static_cast<unsigned>(ChunkSwizzle::offset(static_cast<int>(r), static_cast<int>(c)));
		uint64_t const kh_c = static_cast<uint64_t>(kh) * cph;
		prims::copy_async<prims::Prefetch::None>(q_dst.plus(s_off), qkv_chunks + row_off + kh_c, once);
		prims::copy_async<prims::Prefetch::None>(k_dst.plus(s_off), qkv_chunks + row_off + kc + kh_c, once);
		prims::copy_async<prims::Prefetch::None>(v0_dst.plus(s_off), qkv_chunks + row_off + vc + 2ULL * kh_c, once);
		prims::copy_async<prims::Prefetch::None>(v1_dst.plus(s_off), qkv_chunks + row_off + vc + (2ULL * kh_c + cph), once);
	}
	prims::Mbarrier{.address = prims::shared_address(&smem.stage_full[stage])}.arrive_on_copies();
}

__attribute__((device, always_inline)) inline void run_causal_conv1d_stream(SwizzledTile& tile, prims::Bf16 (&hist)[conv_hist_len][head_dim],
                                                                            prims::Bf16 const* conv_weight, uint32_t chan_offset,
                                                                            uint32_t valid_len, uint32_t sub_tid) {
#pragma unroll
	for (uint32_t pass = 0U; pass < 2U; ++pass) {
		int const d = static_cast<int>(sub_tid + pass * 64U);
		uint64_t const wb = static_cast<uint64_t>(chan_offset + static_cast<uint32_t>(d)) * static_cast<uint64_t>(conv_k);
		float const w0 = prims::widen(conv_weight[wb]), w1 = prims::widen(conv_weight[wb + 1U]), w2 = prims::widen(conv_weight[wb + 2U]),
		            w3 = prims::widen(conv_weight[wb + 3U]);
		float h0 = prims::widen(hist[0][d]), h1 = prims::widen(hist[1][d]), h2 = prims::widen(hist[2][d]);
		for (int t = 0; t < chunk; ++t) {
			float const x_t = prims::widen(read_swiz(tile, t, d));
			if (static_cast<uint32_t>(t) < valid_len) {
				write_swiz(tile, t, d, prims::round_to_bf16(prims::sfu::fast_silu(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_t)));
				h0 = h1; h1 = h2; h2 = x_t;
			} else {
				write_swiz(tile, t, d, {.bits = 0U});
			}
		}
		hist[0][d] = prims::round_to_bf16(h0);
		hist[1][d] = prims::round_to_bf16(h1);
		hist[2][d] = prims::round_to_bf16(h2);
	}
}

__attribute__((device, always_inline)) inline void l2_normalize_tile(SwizzledTile& tile, uint32_t valid_len, float scale_factor) {
	uint32_t const warp = prims::warp_in_block(), lane_id = prims::lane();
	for (uint32_t r = warp; r < static_cast<uint32_t>(chunk); r += static_cast<uint32_t>(total_warps)) {
		if (r >= valid_len) {
			continue;
		}
		float vals[4], sq = 0.0F;
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			vals[e] = prims::widen(read_swiz(tile, static_cast<int>(r), static_cast<int>(lane_id) * 4 + e));
			sq = __builtin_fmaf(vals[e], vals[e], sq);
		}
		float const factor = prims::sfu::rsqrt_approx(prims::warp_sum(sq) + model::rms_eps) * scale_factor;
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			write_swiz(tile, static_cast<int>(r), static_cast<int>(lane_id) * 4 + e, prims::round_to_bf16(vals[e] * factor));
		}
	}
}

template<StateIo Dir>
__attribute__((device, always_inline)) inline void transfer_conv_hist(GdnWyShared& smem, prims::Bf16* conv_state, uint32_t q_chan,
                                                                      uint32_t k_chan, uint32_t v0_chan, uint32_t v1_chan, uint32_t tid) {
	if (tid < static_cast<uint32_t>(head_dim)) {
		for (int h = 0; h < conv_hist_len; ++h) {
			uint64_t const ro = static_cast<uint64_t>(h) * model::gdn_conv_channels_per_card;
			if constexpr (Dir == StateIo::Load) {
				smem.conv_hist_q[h][tid] = conv_state[ro + q_chan + tid];
				smem.conv_hist_k[h][tid] = conv_state[ro + k_chan + tid];
				smem.conv_hist_v[0][h][tid] = conv_state[ro + v0_chan + tid];
				smem.conv_hist_v[1][h][tid] = conv_state[ro + v1_chan + tid];
			} else {
				conv_state[ro + q_chan + tid] = smem.conv_hist_q[h][tid];
				conv_state[ro + k_chan + tid] = smem.conv_hist_k[h][tid];
				conv_state[ro + v0_chan + tid] = smem.conv_hist_v[0][h][tid];
				conv_state[ro + v1_chan + tid] = smem.conv_hist_v[1][h][tid];
			}
		}
	}
}

template<class ScaleFn>
__attribute__((device, always_inline)) inline void fill_p_from_t(GdnWyShared& smem, uint32_t vh_local, uint32_t w_in_vh, uint32_t lane_id,
                                                                 ScaleFn&& col_scale) {
	for (uint32_t idx = w_in_vh * 32U + lane_id; idx < static_cast<uint32_t>(chunk * chunk); idx += 128U) {
		int const i = static_cast<int>(idx / static_cast<uint32_t>(chunk)), j = static_cast<int>(idx % static_cast<uint32_t>(chunk));
		smem.p_tile[vh_local][i][j] = prims::round_to_bf16(smem.t_fp32[vh_local][i][j] * col_scale(j));
	}
	sync_vhead(vh_local);
}

#endif

}

inline constexpr prims::Budget gdn_wy_budget = gdn_detail::gdn_wy_budget;

#if defined(__CUDA_ARCH__)

/** Chunked Tensor-Core WY Gated DeltaNet prefill kernel body (`CHUNK = 32`, `gdn_keyhead` CTA schedule). */
__attribute__((device, always_inline)) inline void run_gdn_wy_prefill(GdnWyParams const& params) {
	using namespace gdn_detail;
	uint32_t const kh = prims::block();
	if (kh >= static_cast<uint32_t>(model::gdn_k_heads_per_card) || params.chunk_tokens == 0U) {
		return;
	}

	auto& smem = prims::shared_layout<gdn_detail::gdn_wy_budget, GdnWyShared>();
	uint32_t const tid = prims::thread_in_block(), warp = prims::warp_in_block(), lane_id = prims::lane();
	uint32_t const vh_local = warp / u_wpv, w_in_vh = warp % u_wpv, vh_global = 2U * kh + vh_local;
	uint32_t const lane_g = lane_id / 4U, lane_t = (lane_id % 4U) * 2U;
	int const d_warp_base = static_cast<int>(w_in_vh) * 32;
	auto const [once, reused] = qwen4::policies();

	if (tid == 0U) {
		mbar(smem.stage_full[0]).init(static_cast<unsigned>(total_warps * 32));
		mbar(smem.stage_full[1]).init(static_cast<unsigned>(total_warps * 32));
	}
	uint32_t const q_chan = kh * u_hd, k_chan = static_cast<uint32_t>(model::gdn_k_heads_per_card * model::gdn_head_dim) + q_chan;
	uint32_t const v0_chan = static_cast<uint32_t>(2 * model::gdn_k_heads_per_card * model::gdn_head_dim) + 2U * q_chan, v1_chan = v0_chan + u_hd;
	transfer_conv_hist<StateIo::Load>(smem, params.conv_state, q_chan, k_chan, v0_chan, v1_chan, tid);

	prims::Accumulator s_state[2][16];
	uint64_t const state_vh_pair_base = static_cast<uint64_t>(vh_global) * static_cast<uint64_t>((head_dim * head_dim) / 2);
	auto* const state_pairs = qwen4::aligned_ptr<prims::Word2>(params.recurrent_state);
	transfer_state_2x16<StateIo::Load>(s_state, state_pairs, state_vh_pair_base, w_in_vh, lane_g, lane_id % 4U, once);
	float const neg_exp_a_log = -prims::sfu::fast_exp(params.a_log[vh_global]), dt_bias_val = params.dt_bias[vh_global];
	prims::sync_block();

	uint32_t const num_chunks = (params.chunk_tokens + u_chunk - 1U) / u_chunk;
	prefetch_chunk_async(params, smem, kh, 0U, 0U, once);

	for (uint32_t c = 0U; c < num_chunks; ++c) {
		uint32_t const cur = c & 1U, tok_base = c * u_chunk;
		uint32_t const valid_len = (params.chunk_tokens - tok_base) < u_chunk ? (params.chunk_tokens - tok_base) : u_chunk;
		if (c + 1U < num_chunks) { prefetch_chunk_async(params, smem, kh, c + 1U, cur ^ 1U, once); }
		mbar(smem.stage_full[cur]).wait((c >> 1U) & 1U, prims::block_backoff);

		if (tid < 64U) { run_causal_conv1d_stream(smem.q_stage[cur], smem.conv_hist_q, params.conv_weight, q_chan, valid_len, tid); }
		else if (tid < 128U) { run_causal_conv1d_stream(smem.k_stage[cur], smem.conv_hist_k, params.conv_weight, k_chan, valid_len, tid - 64U); }
		else if (tid < 192U) { run_causal_conv1d_stream(smem.v_stage[cur][0], smem.conv_hist_v[0], params.conv_weight, v0_chan, valid_len, tid - 128U); }
		else { run_causal_conv1d_stream(smem.v_stage[cur][1], smem.conv_hist_v[1], params.conv_weight, v1_chan, valid_len, tid - 192U); }
		AllWarpsBarrier::sync();

		l2_normalize_tile(smem.q_stage[cur], valid_len, inv_sqrt_head_dim);
		l2_normalize_tile(smem.k_stage[cur], valid_len, 1.0F);
		if (w_in_vh == 0U) {
			float g_val = 0.0F, beta_val = 0.0F;
			if (lane_id < valid_len) {
				uint64_t const ab_off = static_cast<uint64_t>(tok_base + lane_id) * model::gdn_v_heads_per_card + vh_global;
				g_val = neg_exp_a_log * prims::sfu::fast_softplus(prims::widen(params.a[ab_off]) + dt_bias_val);
				beta_val = prims::sfu::fast_sigmoid(prims::widen(params.b[ab_off]));
			}
#pragma unroll
			for (unsigned delta = 1U; delta < static_cast<unsigned>(chunk); delta <<= 1U) {
				float const up = __builtin_bit_cast(float, prims::shuffle_up(__builtin_bit_cast(unsigned, g_val), delta));
				if (lane_id >= delta) { g_val += up; }
			}
			smem.g_cum[vh_local][lane_id] = g_val; smem.beta[vh_local][lane_id] = beta_val;
		}
		AllWarpsBarrier::sync();

		prims::SharedAddress const q_addr = prims::shared_address(smem.q_stage[cur].bytes), k_addr = prims::shared_address(smem.k_stage[cur].bytes);
		prims::SharedAddress const v_addr = prims::shared_address(smem.v_stage[cur][vh_local].bytes), w_addr = prims::shared_address(smem.w_tile[vh_local].bytes);

		mma_chunk_dot_32x32(k_addr, k_addr, w_in_vh, lane_id, lane_g, lane_t, [&] __attribute__((always_inline)) (int ri, int cj, float dot_val) {
			smem.t_fp32[vh_local][ri][cj] = (ri > cj && static_cast<uint32_t>(ri) < valid_len)
			    ? (smem.beta[vh_local][ri] * prims::sfu::fast_exp(smem.g_cum[vh_local][ri] - smem.g_cum[vh_local][cj]) * dot_val) : 0.0F;
		});
		sync_vhead(vh_local);

		if (w_in_vh == 0U) {
			int const j = static_cast<int>(lane_id);
			smem.t_fp32[vh_local][0][j] = (j == 0) ? 1.0F : 0.0F;
			prims::sync_warp();
			for (int i = 1; i < chunk; ++i) {
				float sum = 0.0F;
				if (j < i) {
					for (int m = j; m < i; ++m) { sum = __builtin_fmaf(-smem.t_fp32[vh_local][i][m], smem.t_fp32[vh_local][m][j], sum); }
				}
				prims::sync_warp();
				smem.t_fp32[vh_local][i][j] = (j < i) ? sum : ((j == i) ? 1.0F : 0.0F);
				prims::sync_warp();
			}
		}
		sync_vhead(vh_local);

		if (params.wy_t_workspace != nullptr) {
			uint64_t const t_base = (static_cast<uint64_t>(vh_global) * num_chunks + c) * static_cast<uint64_t>(chunk * chunk);
			for (uint32_t idx = w_in_vh * 32U + lane_id; idx < static_cast<uint32_t>(chunk * chunk); idx += 128U) {
				params.wy_t_workspace[t_base + idx] = smem.t_fp32[vh_local][idx / u_chunk][idx % u_chunk];
			}
		}

		fill_p_from_t(smem, vh_local, w_in_vh, lane_id, [&] __attribute__((always_inline)) (int j) -> float {
			return smem.beta[vh_local][j] * prims::sfu::fast_exp(smem.g_cum[vh_local][j]);
		});
		{
			prims::Accumulator w_acc[2][4]; zero_2x4(w_acc);
			mma_trans_p_2x4(w_acc, k_addr, d_warp_base, smem.p_tile[vh_local], lane_id);
			scatter_2x4_swiz<ScatterOp::Direct>(smem.w_tile[vh_local], d_warp_base, lane_g, lane_t, w_acc, w_acc);
		}
		sync_vhead(vh_local);

		fill_p_from_t(smem, vh_local, w_in_vh, lane_id, [&] __attribute__((always_inline)) (int j) -> float { return smem.beta[vh_local][j]; });
		{
			prims::Accumulator u_acc[2][4], ws_acc[2][4]; zero_2x4(u_acc); zero_2x4(ws_acc);
			mma_trans_p_2x4(u_acc, v_addr, d_warp_base, smem.p_tile[vh_local], lane_id);
			mma_state_tile_2x4(ws_acc, s_state, w_addr, lane_id);
			sync_vhead(vh_local);
			scatter_2x4_swiz<ScatterOp::Diff>(smem.v_stage[cur][vh_local], d_warp_base, lane_g, lane_t, u_acc, ws_acc);
		}
		sync_vhead(vh_local);

		mma_chunk_dot_32x32(q_addr, k_addr, w_in_vh, lane_id, lane_g, lane_t, [&] __attribute__((always_inline)) (int ri, int cj, float dot_val) {
			smem.p_tile[vh_local][ri][cj] = prims::round_to_bf16((ri >= cj && static_cast<uint32_t>(ri) < valid_len)
			    ? (dot_val * prims::sfu::fast_exp(smem.g_cum[vh_local][ri] - smem.g_cum[vh_local][cj])) : 0.0F);
		});
		sync_vhead(vh_local);
		{
			prims::Accumulator o_acc[2][4]; zero_2x4(o_acc);
			mma_state_tile_2x4(o_acc, s_state, q_addr, lane_id);
#pragma unroll
			for (int tb = 0; tb < 4; ++tb) {
				int const t0 = tb * 8 + static_cast<int>(lane_t);
				float const dec0 = prims::sfu::fast_exp(smem.g_cum[vh_local][t0]), dec1 = prims::sfu::fast_exp(smem.g_cum[vh_local][t0 + 1]);
#pragma unroll
				for (int vb = 0; vb < 2; ++vb) {
					o_acc[vb][tb].reg[0] *= dec0; o_acc[vb][tb].reg[1] *= dec1;
					o_acc[vb][tb].reg[2] *= dec0; o_acc[vb][tb].reg[3] *= dec1;
				}
			}
			mma_trans_p_2x4(o_acc, v_addr, d_warp_base, smem.p_tile[vh_local], lane_id);
			scatter_2x4_swiz<ScatterOp::Direct>(smem.w_tile[vh_local], d_warp_base, lane_g, lane_t, o_acc, o_acc);
		}
		sync_vhead(vh_local);

		float const g_end = smem.g_cum[vh_local][valid_len - 1U], decay_end = prims::sfu::fast_exp(g_end);
		for (uint32_t t = w_in_vh; t < u_chunk; t += u_wpv) {
			float const row_decay = t < valid_len ? prims::sfu::fast_exp(g_end - smem.g_cum[vh_local][t]) : 0.0F;
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				int const d = static_cast<int>(lane_id) * 4 + e;
				write_swiz(smem.v_stage[cur][vh_local], static_cast<int>(t), d,
				           prims::round_to_bf16(prims::widen(read_swiz(smem.v_stage[cur][vh_local], static_cast<int>(t), d)) * row_decay));
			}
		}
		sync_vhead(vh_local);

#pragma unroll
		for (int vb = 0; vb < 2; ++vb) {
#pragma unroll
			for (int kb = 0; kb < 16; ++kb) { qwen4::scale_acc(s_state[vb][kb], decay_end); }
		}
#pragma unroll
		for (int j_step = 0; j_step < 2; ++j_step) {
			prims::AFragment const au0 = prims::ldmatrix_a<ChunkSwizzle, prims::fragment::Transpose::Transposed>(v_addr, j_step * 16, d_warp_base, lane_id);
			prims::AFragment const au1 = prims::ldmatrix_a<ChunkSwizzle, prims::fragment::Transpose::Transposed>(v_addr, j_step * 16, d_warp_base + 16, lane_id);
#pragma unroll
			for (model::Count kb_pair = 0; kb_pair < 8; ++kb_pair) {
				prims::Matrices4 const bk = prims::ldmatrix_b2<ChunkSwizzle, prims::fragment::Transpose::Transposed>(
				    k_addr, j_step * 16, static_cast<int>(kb_pair) * 16, lane_id);
				prims::BFragment const b0 = {.reg = {bk.reg[0], bk.reg[1]}}, b1 = {.reg = {bk.reg[2], bk.reg[3]}};
				prims::mma(s_state[0][2 * kb_pair], au0, b0); prims::mma(s_state[0][2 * kb_pair + 1], au0, b1);
				prims::mma(s_state[1][2 * kb_pair], au1, b0); prims::mma(s_state[1][2 * kb_pair + 1], au1, b1);
			}
		}

		for (uint32_t t = w_in_vh; t < valid_len; t += u_wpv) {
			float o_vals[4], gated[4], sq = 0.0F;
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				o_vals[e] = prims::widen(read_swiz(smem.w_tile[vh_local], static_cast<int>(t), static_cast<int>(lane_id) * 4 + e));
				sq = __builtin_fmaf(o_vals[e], o_vals[e], sq);
			}
			float const inv_rms = prims::sfu::rsqrt_approx(prims::warp_sum(sq) * inv_head_dim + model::rms_eps);
			uint64_t const tok_vh_base = (static_cast<uint64_t>(tok_base + t) * model::gdn_v_heads_per_card + vh_global) * u_hd;
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				int const d = static_cast<int>(lane_id) * 4 + e;
				gated[e] = (o_vals[e] * inv_rms * prims::widen(params.norm_weight[d])) * prims::sfu::fast_sigmoid(prims::widen(params.z[tok_vh_base + static_cast<uint64_t>(d)]));
			}
			qwen4::store_bf16_quad(params.out + tok_vh_base, lane_id, gated, reused);
		}
		AllWarpsBarrier::sync();
	}

	transfer_state_2x16<StateIo::Store>(s_state, state_pairs, state_vh_pair_base, w_in_vh, lane_g, lane_id % 4U, once);
	transfer_conv_hist<StateIo::Store>(smem, params.conv_state, q_chan, k_chan, v0_chan, v1_chan, tid);
	prims::wait_all_copies();
	AllWarpsBarrier::sync();
	if (tid == 0U) { mbar(smem.stage_full[0]).invalidate(); mbar(smem.stage_full[1]).invalidate(); }
}

#endif

}
