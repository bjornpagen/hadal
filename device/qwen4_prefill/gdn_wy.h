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
#include "prims/transcendental.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

namespace gdn_detail {

inline constexpr int chunk = wy_chunk_size;
inline constexpr int head_dim = static_cast<int>(model::gdn_head_dim);
inline constexpr int conv_k = static_cast<int>(model::gdn_conv_k);
inline constexpr int conv_hist_len = conv_k - 1;
inline constexpr int v_heads_per_cta = static_cast<int>(model::gdn_v_heads_per_card / model::gdn_k_heads_per_card);
inline constexpr int warps_per_v_head = 4;
inline constexpr int total_warps = v_heads_per_cta * warps_per_v_head;
inline constexpr float inv_sqrt_head_dim = 0.08838834764831844F;
inline constexpr float inv_head_dim = 1.0F / static_cast<float>(head_dim);

static_assert(chunk == 32 && head_dim == 128 && v_heads_per_cta == 2 && total_warps == 8,
              "gdn_keyhead CTA schedule assigns 2 V-heads (4 warps each) per K-head");

// 32 rows x 128 BF16 (256 B/row) XOR-swizzled tile: 8 KiB, conflict-free for both row writes and ldmatrix.
using ChunkSwizzle = prims::fragment::XorSwizzle<head_dim * 2, chunk>;
static_assert(prims::fragment::conflict_free<ChunkSwizzle>(), "GDN WY chunk tile swizzle must be conflict-free");

// 32 x 32 BF16 tile for T_bf16 and causal P_c: stride 40 BF16 = 80 B (16B aligned, bank-conflict-free).
inline constexpr int p_stride = chunk + 8;

struct alignas(128) SwizzledTile {
	unsigned char bytes[ChunkSwizzle::bytes];
};

struct GdnWyShared {
	alignas(8) unsigned long long stage_full[2];
	alignas(128) SwizzledTile q_stage[2];
	alignas(128) SwizzledTile k_stage[2];
	alignas(128) SwizzledTile v_stage[2][v_heads_per_cta];
	alignas(128) SwizzledTile w_tile[v_heads_per_cta];
	alignas(128) float t_fp32[v_heads_per_cta][chunk][chunk];
	alignas(128) prims::Bf16 p_tile[v_heads_per_cta][chunk][p_stride];
	alignas(16) float g_cum[v_heads_per_cta][chunk];
	alignas(16) float beta[v_heads_per_cta][chunk];
	alignas(16) prims::Bf16 conv_hist_q[conv_hist_len][head_dim];
	alignas(16) prims::Bf16 conv_hist_k[conv_hist_len][head_dim];
	alignas(16) prims::Bf16 conv_hist_v[v_heads_per_cta][conv_hist_len][head_dim];
};

inline constexpr prims::Budget gdn_wy_budget = {
    .threads = total_warps * 32,
    .registers_per_thread = 248,
    .shared_bytes = static_cast<int>(sizeof(GdnWyShared)),
    .blocks_per_sm = 1,
};

using VHead0Warps = prims::Warps<0, warps_per_v_head>;
using VHead1Warps = prims::Warps<warps_per_v_head, warps_per_v_head>;
using VHead0Barrier = prims::NamedBarrier<1, warps_per_v_head>;
using VHead1Barrier = prims::NamedBarrier<2, warps_per_v_head>;
using AllWarpsBarrier = prims::NamedBarrier<3, total_warps>;

static_assert(prims::fits(gdn_wy_budget), "GDN WY prefill budget must fit sm_86 within 99 KiB SMEM and 255 regs/thread");
static_assert(prims::tiles<VHead0Warps, VHead1Warps>(gdn_wy_budget), "V-head warp groups must tile the CTA exactly");

[[nodiscard]] constexpr auto swizzled_bf16_byte_offset(int row, int col) -> unsigned {
	return static_cast<unsigned>(ChunkSwizzle::offset(row, col / 8) + (col % 8) * 2);
}

[[nodiscard]] __attribute__((device)) inline auto read_swizzled_bf16(SwizzledTile const& tile, int row, int col) -> prims::Bf16 {
	/* SAFETY: `row < 32` and `col < 128` keep the byte offset within `ChunkSwizzle::bytes` on a 2-byte boundary. */
	auto const* const ptr = reinterpret_cast<prims::Bf16 const*>(tile.bytes + swizzled_bf16_byte_offset(row, col));
	return *ptr;
}

__attribute__((device)) inline void write_swizzled_bf16(SwizzledTile& tile, int row, int col, prims::Bf16 val) {
	/* SAFETY: `row < 32` and `col < 128` keep the byte offset within `ChunkSwizzle::bytes` on a 2-byte boundary. */
	auto* const ptr = reinterpret_cast<prims::Bf16*>(tile.bytes + swizzled_bf16_byte_offset(row, col));
	*ptr = val;
}

/** Synchronizes the 4 warps belonging to V-head `vh_local` (0 or 1). */
__attribute__((device)) inline void sync_vhead(uint32_t vh_local) {
	if (vh_local == 0U) {
		VHead0Barrier::sync();
	} else {
		VHead1Barrier::sync();
	}
}

/** Issues 256-thread cooperative `cp.async.cg` loads of chunk `chunk_idx` (Q, K, V0, V1) into `stage`. */
__attribute__((device)) inline void prefetch_chunk_async(GdnWyParams const& params, GdnWyShared& smem, uint32_t kh, uint32_t chunk_idx,
                                                         uint32_t stage, prims::Policy<prims::Eviction::First> once) {
	uint32_t const tid = prims::thread_in_block();
	uint32_t const tok_base = chunk_idx * static_cast<uint32_t>(chunk);
	constexpr uint32_t chunks_per_head_row = static_cast<uint32_t>((head_dim * 2) / 16);
	constexpr uint32_t qkv_chunks_per_row = static_cast<uint32_t>((model::gdn_conv_channels_per_card * 2) / 16);
	constexpr uint32_t k_base_chunk = static_cast<uint32_t>((model::gdn_k_heads_per_card * model::gdn_head_dim * 2) / 16);
	constexpr uint32_t v_base_chunk = static_cast<uint32_t>((2 * model::gdn_k_heads_per_card * model::gdn_head_dim * 2) / 16);

	/* SAFETY: `qkv` has 4,096 BF16 elements (8,192 B) per token, 16-byte aligned. */
	auto const* const qkv_chunks = reinterpret_cast<prims::Chunk const*>(params.qkv);

	prims::SharedAddress const q_dst = prims::shared_address(smem.q_stage[stage].bytes);
	prims::SharedAddress const k_dst = prims::shared_address(smem.k_stage[stage].bytes);
	prims::SharedAddress const v0_dst = prims::shared_address(smem.v_stage[stage][0].bytes);
	prims::SharedAddress const v1_dst = prims::shared_address(smem.v_stage[stage][1].bytes);

	uint32_t const q_head_chunk = kh * chunks_per_head_row;
	uint32_t const k_head_chunk = k_base_chunk + kh * chunks_per_head_row;
	uint32_t const v0_head_chunk = v_base_chunk + (2U * kh) * chunks_per_head_row;
	uint32_t const v1_head_chunk = v_base_chunk + (2U * kh + 1U) * chunks_per_head_row;

	// 32 rows x 16 chunks = 512 chunks per stream -> 2 chunks per thread across 256 threads.
#pragma unroll
	for (uint32_t iter = 0U; iter < 2U; ++iter) {
		uint32_t const linear = tid + iter * 256U;
		uint32_t const r = linear / chunks_per_head_row;
		uint32_t const c = linear % chunks_per_head_row;
		uint32_t const tok = tok_base + r;
		uint32_t const safe_tok = tok < params.chunk_tokens ? tok : (params.chunk_tokens - 1U);
		uint64_t const row_off = static_cast<uint64_t>(safe_tok) * qkv_chunks_per_row;
		unsigned const s_off = static_cast<unsigned>(ChunkSwizzle::offset(static_cast<int>(r), static_cast<int>(c)));

		prims::copy_async<prims::Prefetch::None>(q_dst.plus(s_off), qkv_chunks + row_off + q_head_chunk + c, once);
		prims::copy_async<prims::Prefetch::None>(k_dst.plus(s_off), qkv_chunks + row_off + k_head_chunk + c, once);
		prims::copy_async<prims::Prefetch::None>(v0_dst.plus(s_off), qkv_chunks + row_off + v0_head_chunk + c, once);
		prims::copy_async<prims::Prefetch::None>(v1_dst.plus(s_off), qkv_chunks + row_off + v1_head_chunk + c, once);
	}

	prims::Mbarrier{.address = prims::shared_address(&smem.stage_full[stage])}.arrive_on_copies();
}

/** Runs causal depthwise `conv1d(k=4)` + `fast_silu` in-place on `tile`, updating `hist` only for valid tokens. */
__attribute__((device)) inline void run_causal_conv1d_stream(SwizzledTile& tile, prims::Bf16 (&hist)[conv_hist_len][head_dim],
                                                             prims::Bf16 const* conv_weight, uint32_t chan_offset, uint32_t valid_len,
                                                             uint32_t sub_tid) {
	// 64 threads handle 128 channels -> 2 channels per thread.
#pragma unroll
	for (uint32_t pass = 0U; pass < 2U; ++pass) {
		int const d = static_cast<int>(sub_tid + pass * 64U);
		uint64_t const w_base = static_cast<uint64_t>(chan_offset + static_cast<uint32_t>(d)) * static_cast<uint64_t>(conv_k);
		float const w0 = prims::widen(conv_weight[w_base + 0U]);
		float const w1 = prims::widen(conv_weight[w_base + 1U]);
		float const w2 = prims::widen(conv_weight[w_base + 2U]);
		float const w3 = prims::widen(conv_weight[w_base + 3U]);

		float h0 = prims::widen(hist[0][d]);
		float h1 = prims::widen(hist[1][d]);
		float h2 = prims::widen(hist[2][d]);

		for (int t = 0; t < chunk; ++t) {
			float const x_t = prims::widen(read_swizzled_bf16(tile, t, d));
			// Essential branch: masked padded rows emit zero and never advance conv1d state.
			if (static_cast<uint32_t>(t) < valid_len) {
				float const conv_out = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x_t;
				write_swizzled_bf16(tile, t, d, prims::round_to_bf16(prims::sfu::fast_silu(conv_out)));
				h0 = h1;
				h1 = h2;
				h2 = x_t;
			} else {
				write_swizzled_bf16(tile, t, d, {.bits = 0U});
			}
		}

		hist[0][d] = prims::round_to_bf16(h0);
		hist[1][d] = prims::round_to_bf16(h1);
		hist[2][d] = prims::round_to_bf16(h2);
	}
}

/** Per-head L2 normalization on `tile` (`32 x 128`), scaled by `scale_factor` (1/sqrt(128) for Q, 1.0 for K). */
__attribute__((device)) inline void l2_normalize_tile(SwizzledTile& tile, uint32_t valid_len, float scale_factor) {
	uint32_t const warp = prims::warp_in_block();
	uint32_t const lane_id = prims::lane();
	// 8 warps normalize 32 rows -> 4 rows per warp; 32 lanes cover 128 dims -> 4 elements per lane.
	for (uint32_t r = warp; r < static_cast<uint32_t>(chunk); r += static_cast<uint32_t>(total_warps)) {
		if (r >= valid_len) {
			continue;
		}
		float vals[4];
		float sq = 0.0F;
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			int const d = static_cast<int>(lane_id) * 4 + e;
			vals[e] = prims::widen(read_swizzled_bf16(tile, static_cast<int>(r), d));
			sq += vals[e] * vals[e];
		}
		float const total_sq = prims::warp_sum(sq);
		float const factor = prims::sfu::rsqrt_approx(total_sq + model::rms_eps) * scale_factor;
#pragma unroll
		for (int e = 0; e < 4; ++e) {
			int const d = static_cast<int>(lane_id) * 4 + e;
			write_swizzled_bf16(tile, static_cast<int>(r), d, prims::round_to_bf16(vals[e] * factor));
		}
	}
}

/** Loads a 16x16 AFragment (row = t, col = d) from a swizzled [32_t x 128_d] tile at `(t_base, d_base)`. */
[[nodiscard]] __attribute__((device)) inline auto load_a_plain(prims::SharedAddress tile_base, int t_base, int d_base,
                                                               uint32_t lane_id) -> prims::AFragment {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = t_base + 8 * (matrix % 2) + (static_cast<int>(lane_id) % 8);
	int const chunk_col = (d_base / 8) + (matrix / 2);
	prims::Matrices4 const m = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(
	    tile_base.plus(static_cast<unsigned>(ChunkSwizzle::offset(row, chunk_col))));
	return {.reg = {m.reg[0], m.reg[1], m.reg[2], m.reg[3]}};
}

/** Loads two 16x8 BFragments (row = d, col = t) from a swizzled [32_t x 128_d] tile at `(t_base, d_base)`. */
[[nodiscard]] __attribute__((device)) inline auto load_b2_plain(prims::SharedAddress tile_base, int t_base, int d_base,
                                                                uint32_t lane_id) -> prims::Matrices4 {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = t_base + 8 * (matrix / 2) + (static_cast<int>(lane_id) % 8);
	int const chunk_col = (d_base / 8) + (matrix % 2);
	return prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(
	    tile_base.plus(static_cast<unsigned>(ChunkSwizzle::offset(row, chunk_col))));
}

/** Loads a 16x16 AFragment (row = d, col = t) from a swizzled [32_t x 128_d] tile via `ldmatrix.x4.trans`. */
[[nodiscard]] __attribute__((device)) inline auto load_a_trans(prims::SharedAddress tile_base, int t_base, int d_base,
                                                               uint32_t lane_id) -> prims::AFragment {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = t_base + 8 * (matrix / 2) + (static_cast<int>(lane_id) % 8);
	int const chunk_col = (d_base / 8) + (matrix % 2);
	prims::Matrices4 const m = prims::ldmatrix_x4<prims::fragment::Transpose::Transposed>(
	    tile_base.plus(static_cast<unsigned>(ChunkSwizzle::offset(row, chunk_col))));
	return {.reg = {m.reg[0], m.reg[1], m.reg[2], m.reg[3]}};
}

/** Loads two 16x8 BFragments (row = t, col = d) from a swizzled [32_t x 128_d] tile via `ldmatrix.x4.trans`. */
[[nodiscard]] __attribute__((device)) inline auto load_b2_trans(prims::SharedAddress tile_base, int t_base, int d_base,
                                                                uint32_t lane_id) -> prims::Matrices4 {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = t_base + 8 * (matrix % 2) + (static_cast<int>(lane_id) % 8);
	int const chunk_col = (d_base / 8) + (matrix / 2);
	return prims::ldmatrix_x4<prims::fragment::Transpose::Transposed>(
	    tile_base.plus(static_cast<unsigned>(ChunkSwizzle::offset(row, chunk_col))));
}

/** Loads two 16x8 BFragments (row = j, col = i) from `p_tile[32][p_stride]` at `(i_base, j_base)`. */
[[nodiscard]] __attribute__((device)) inline auto load_p_b2(prims::Bf16 const (&p_tile)[chunk][p_stride], int i_base, int j_base,
                                                            uint32_t lane_id) -> prims::Matrices4 {
	int const matrix = static_cast<int>(lane_id) / 8;
	int const row = i_base + 8 * (matrix / 2) + (static_cast<int>(lane_id) % 8);
	int const col = j_base + 8 * (matrix % 2);
	return prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(&p_tile[row][col]));
}

/** Packs two adjacent `fragment::c` FP32 state accumulators (16_v x 8_k each) directly into one `fragment::a` (16_v x 16_k). */
[[nodiscard]] __attribute__((device)) inline auto state_to_a_fragment(prims::Accumulator const& left,
                                                                      prims::Accumulator const& right) -> prims::AFragment {
	return {
	    .reg = {
	        prims::pack_bf16x2(left.reg[0], left.reg[1]).bits,
	        prims::pack_bf16x2(left.reg[2], left.reg[3]).bits,
	        prims::pack_bf16x2(right.reg[0], right.reg[1]).bits,
	        prims::pack_bf16x2(right.reg[2], right.reg[3]).bits,
	    },
	};
}

}

inline constexpr prims::Budget gdn_wy_budget = gdn_detail::gdn_wy_budget;

/**
 * Chunked Tensor-Core WY Gated DeltaNet prefill kernel body (`CHUNK = 32`, `gdn_keyhead` CTA schedule).
 * Launches 8 CTAs per layer (1 per K-head on this TP2 card); each CTA owns 2 V-heads sharing Q/K in SMEM.
 */
__attribute__((device, always_inline)) inline void run_gdn_wy_prefill(GdnWyParams const& params) {
	using namespace gdn_detail;
	uint32_t const kh = prims::block();
	if (kh >= static_cast<uint32_t>(model::gdn_k_heads_per_card) || params.chunk_tokens == 0U) {
		return;
	}

	auto& smem = prims::shared_layout<gdn_detail::gdn_wy_budget, GdnWyShared>();
	uint32_t const tid = prims::thread_in_block();
	uint32_t const warp = prims::warp_in_block();
	uint32_t const lane_id = prims::lane();
	uint32_t const vh_local = warp / static_cast<uint32_t>(warps_per_v_head);
	uint32_t const w_in_vh = warp % static_cast<uint32_t>(warps_per_v_head);
	uint32_t const vh_global = 2U * kh + vh_local;

	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	// Initialize 2-stage copy mbarriers and load persistent causal conv1d history into SMEM.
	if (tid == 0U) {
		prims::Mbarrier{.address = prims::shared_address(&smem.stage_full[0])}.init(
		    static_cast<unsigned>(gdn_detail::gdn_wy_budget.threads));
		prims::Mbarrier{.address = prims::shared_address(&smem.stage_full[1])}.init(
		    static_cast<unsigned>(gdn_detail::gdn_wy_budget.threads));
	}
	uint32_t const q_chan_base = kh * static_cast<uint32_t>(head_dim);
	uint32_t const k_chan_base =
	    static_cast<uint32_t>(model::gdn_k_heads_per_card * model::gdn_head_dim) + kh * static_cast<uint32_t>(head_dim);
	uint32_t const v0_chan_base =
	    static_cast<uint32_t>(2 * model::gdn_k_heads_per_card * model::gdn_head_dim) + (2U * kh) * static_cast<uint32_t>(head_dim);
	uint32_t const v1_chan_base = v0_chan_base + static_cast<uint32_t>(head_dim);

	if (tid < static_cast<uint32_t>(head_dim)) {
		for (int h = 0; h < conv_hist_len; ++h) {
			uint64_t const row_off = static_cast<uint64_t>(h) * model::gdn_conv_channels_per_card;
			smem.conv_hist_q[h][tid] = params.conv_state[row_off + q_chan_base + tid];
			smem.conv_hist_k[h][tid] = params.conv_state[row_off + k_chan_base + tid];
			smem.conv_hist_v[0][h][tid] = params.conv_state[row_off + v0_chan_base + tid];
			smem.conv_hist_v[1][h][tid] = params.conv_state[row_off + v1_chan_base + tid];
		}
	}

	// Load this warp's [32_v x 128_k] slice of the persistent FP32 recurrent state (single-use stream: Eviction::First).
	prims::Accumulator s_state[2][16];
	uint64_t const state_vh_base =
	    static_cast<uint64_t>(vh_global) * static_cast<uint64_t>(head_dim) * static_cast<uint64_t>(head_dim);
	/* SAFETY: `recurrent_state` is FP32 (4-byte aligned), bit-cast cleanly to/from 32-bit words for policy loads/stores. */
	auto const* const state_words_in = reinterpret_cast<unsigned const*>(params.recurrent_state);
	auto* const state_words_out = reinterpret_cast<unsigned*>(params.recurrent_state);
	uint32_t const lane_g = lane_id / 4U;
	uint32_t const lane_t = (lane_id % 4U) * 2U;
#pragma unroll
	for (int vb = 0; vb < 2; ++vb) {
		uint32_t const v_row0 = w_in_vh * 32U + static_cast<uint32_t>(vb) * 16U + lane_g;
		uint32_t const v_row1 = v_row0 + 8U;
#pragma unroll
		for (int kb = 0; kb < 16; ++kb) {
			uint32_t const k_col0 = static_cast<uint32_t>(kb) * 8U + lane_t;
			uint64_t const off0 = state_vh_base + static_cast<uint64_t>(v_row0) * static_cast<uint64_t>(head_dim) + k_col0;
			uint64_t const off1 = state_vh_base + static_cast<uint64_t>(v_row1) * static_cast<uint64_t>(head_dim) + k_col0;
			s_state[vb][kb].reg[0] = __builtin_bit_cast(float, prims::load_word(state_words_in + off0, once));
			s_state[vb][kb].reg[1] = __builtin_bit_cast(float, prims::load_word(state_words_in + off0 + 1U, once));
			s_state[vb][kb].reg[2] = __builtin_bit_cast(float, prims::load_word(state_words_in + off1, once));
			s_state[vb][kb].reg[3] = __builtin_bit_cast(float, prims::load_word(state_words_in + off1 + 1U, once));
		}
	}

	float const neg_exp_a_log = -prims::math::exp(params.a_log[vh_global]);
	float const dt_bias_val = params.dt_bias[vh_global];

	prims::sync_block();

	uint32_t const num_chunks = (params.chunk_tokens + static_cast<uint32_t>(chunk) - 1U) / static_cast<uint32_t>(chunk);
	uint32_t parity0 = 0U;
	uint32_t parity1 = 0U;

	// Prime stage 0 with chunk 0 via cp.async.cg.
	prefetch_chunk_async(params, smem, kh, 0U, 0U, once);

	for (uint32_t c = 0U; c < num_chunks; ++c) {
		uint32_t const cur = c & 1U;
		uint32_t const nxt = cur ^ 1U;
		uint32_t const tok_base = c * static_cast<uint32_t>(chunk);
		uint32_t const rem = params.chunk_tokens - tok_base;
		uint32_t const valid_len = rem < static_cast<uint32_t>(chunk) ? rem : static_cast<uint32_t>(chunk);

		// Double-buffer: launch next chunk's cp.async.cg before waiting on current chunk.
		if (c + 1U < num_chunks) {
			prefetch_chunk_async(params, smem, kh, c + 1U, nxt, once);
		}

		uint32_t const cur_parity = cur == 0U ? parity0 : parity1;
		prims::Mbarrier{.address = prims::shared_address(&smem.stage_full[cur])}.wait(cur_parity, prims::block_backoff);
		if (cur == 0U) {
			parity0 ^= 1U;
		} else {
			parity1 ^= 1U;
		}

		// Step 1: Causal depthwise conv1d(k=4) + fast_silu across Q, K, V0, V1 (2 warps = 64 threads per stream).
		if (tid < 64U) {
			run_causal_conv1d_stream(smem.q_stage[cur], smem.conv_hist_q, params.conv_weight, q_chan_base, valid_len, tid);
		} else if (tid < 128U) {
			run_causal_conv1d_stream(smem.k_stage[cur], smem.conv_hist_k, params.conv_weight, k_chan_base, valid_len, tid - 64U);
		} else if (tid < 192U) {
			run_causal_conv1d_stream(smem.v_stage[cur][0], smem.conv_hist_v[0], params.conv_weight, v0_chan_base, valid_len,
			                         tid - 128U);
		} else {
			run_causal_conv1d_stream(smem.v_stage[cur][1], smem.conv_hist_v[1], params.conv_weight, v1_chan_base, valid_len,
			                         tid - 192U);
		}
		AllWarpsBarrier::sync();

		// Step 2: L2-normalize Q (scaled by 1/sqrt(128)) and K, and compute FP32 decay prefix sum g_cum & beta.
		l2_normalize_tile(smem.q_stage[cur], valid_len, inv_sqrt_head_dim);
		l2_normalize_tile(smem.k_stage[cur], valid_len, 1.0F);

		if (w_in_vh == 0U) {
			uint32_t const tok = tok_base + lane_id;
			float g_val = 0.0F;
			float beta_val = 0.0F;
			if (lane_id < valid_len) {
				uint64_t const ab_off = static_cast<uint64_t>(tok) * model::gdn_v_heads_per_card + vh_global;
				float const a_val = prims::widen(params.a[ab_off]);
				float const b_val = prims::widen(params.b[ab_off]);
				g_val = neg_exp_a_log * prims::sfu::fast_softplus(a_val + dt_bias_val);
				beta_val = prims::sfu::fast_sigmoid(b_val);
			}
			smem.g_cum[vh_local][lane_id] = g_val;
			smem.beta[vh_local][lane_id] = beta_val;
			prims::sync_warp();
			// Fixed left-to-right sequential prefix sum in strict FP32 (32 steps, 100% deterministic).
			if (lane_id == 0U) {
				float running = 0.0F;
				for (int i = 0; i < chunk; ++i) {
					running += smem.g_cum[vh_local][i];
					smem.g_cum[vh_local][i] = running;
				}
			}
		}
		AllWarpsBarrier::sync();

		prims::SharedAddress const q_addr = prims::shared_address(smem.q_stage[cur].bytes);
		prims::SharedAddress const k_addr = prims::shared_address(smem.k_stage[cur].bytes);
		prims::SharedAddress const v_addr = prims::shared_address(smem.v_stage[cur][vh_local].bytes);
		prims::SharedAddress const w_addr = prims::shared_address(smem.w_tile[vh_local].bytes);

		// Step 3: Build strictly lower-triangular A[i, j] = beta[i] * exp(g_cum[i] - g_cum[j]) * (k_i . k_j) via mma.sync.
		{
			int const row_blk = static_cast<int>(w_in_vh / 2U);
			int const col_pair = static_cast<int>(w_in_vh % 2U);
			prims::Accumulator kk0 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			prims::Accumulator kk1 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
			for (int kb = 0; kb < head_dim / 16; ++kb) {
				prims::AFragment const ak = load_a_plain(k_addr, row_blk * 16, kb * 16, lane_id);
				prims::Matrices4 const bk = load_b2_plain(k_addr, col_pair * 16, kb * 16, lane_id);
				prims::mma(kk0, ak, {.reg = {bk.reg[0], bk.reg[1]}});
				prims::mma(kk1, ak, {.reg = {bk.reg[2], bk.reg[3]}});
			}
			int const r0 = row_blk * 16 + static_cast<int>(lane_g);
			int const r1 = r0 + 8;
			int const c0 = col_pair * 16 + static_cast<int>(lane_t);
			int const c1 = c0 + 8;

			auto write_a = [&](int ri, int cj, float dot_val) {
				float val = 0.0F;
				if (ri > cj && static_cast<uint32_t>(ri) < valid_len) {
					float const decay = prims::sfu::fast_exp(smem.g_cum[vh_local][ri] - smem.g_cum[vh_local][cj]);
					val = smem.beta[vh_local][ri] * decay * dot_val;
				}
				smem.t_fp32[vh_local][ri][cj] = val;
			};
			write_a(r0, c0, kk0.reg[0]);
			write_a(r0, c0 + 1, kk0.reg[1]);
			write_a(r1, c0, kk0.reg[2]);
			write_a(r1, c0 + 1, kk0.reg[3]);
			write_a(r0, c1, kk1.reg[0]);
			write_a(r0, c1 + 1, kk1.reg[1]);
			write_a(r1, c1, kk1.reg[2]);
			write_a(r1, c1 + 1, kk1.reg[3]);
		}
		sync_vhead(vh_local);

		// Strict FP32 lower-triangular inverse solve T = (I + strictly_lower(A))^{-1} in SMEM (zero FP16 drift).
		if (w_in_vh == 0U) {
			int const j = static_cast<int>(lane_id);
			smem.t_fp32[vh_local][0][j] = (j == 0) ? 1.0F : 0.0F;
			prims::sync_warp();
			for (int i = 1; i < chunk; ++i) {
				float sum = 0.0F;
				if (j < i) {
					for (int m = j; m < i; ++m) {
						sum = __builtin_fmaf(-smem.t_fp32[vh_local][i][m], smem.t_fp32[vh_local][m][j], sum);
					}
				}
				prims::sync_warp();
				smem.t_fp32[vh_local][i][j] = (j < i) ? sum : ((j == i) ? 1.0F : 0.0F);
				prims::sync_warp();
			}
		}
		sync_vhead(vh_local);

		if (params.wy_t_workspace != nullptr) {
			uint64_t const t_base =
			    (static_cast<uint64_t>(vh_global) * static_cast<uint64_t>(num_chunks) + static_cast<uint64_t>(c)) *
			    static_cast<uint64_t>(chunk * chunk);
			for (uint32_t idx = w_in_vh * 32U + lane_id; idx < static_cast<uint32_t>(chunk * chunk); idx += 128U) {
				params.wy_t_workspace[t_base + idx] = smem.t_fp32[vh_local][idx / static_cast<uint32_t>(chunk)][idx % static_cast<uint32_t>(chunk)];
			}
		}

		// Step 4a: Compute W_c = (T @ diag(beta * exp(g_cum))) @ K_c via mma.sync into `w_tile[vh_local]`.
		for (uint32_t idx = w_in_vh * 32U + lane_id; idx < static_cast<uint32_t>(chunk * chunk); idx += 128U) {
			int const i = static_cast<int>(idx / static_cast<uint32_t>(chunk));
			int const j = static_cast<int>(idx % static_cast<uint32_t>(chunk));
			float const scaled_t = smem.t_fp32[vh_local][i][j] * smem.beta[vh_local][j] * prims::sfu::fast_exp(smem.g_cum[vh_local][j]);
			smem.p_tile[vh_local][i][j] = prims::round_to_bf16(scaled_t);
		}
		sync_vhead(vh_local);

		// Compute W_c^T [32_k x 32_t] = K_c^T @ (T * beta * exp(g_cum))^T for this warp's 32 k-dims, store to w_tile.
		{
			prims::Accumulator w_acc[2][4];
#pragma unroll
			for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					w_acc[kb][tb] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
				}
			}
			int const d_warp_base = static_cast<int>(w_in_vh) * 32;
#pragma unroll
			for (int j_step = 0; j_step < 2; ++j_step) {
				prims::AFragment const ak0 = load_a_trans(k_addr, j_step * 16, d_warp_base, lane_id);
				prims::AFragment const ak1 = load_a_trans(k_addr, j_step * 16, d_warp_base + 16, lane_id);
				prims::Matrices4 const bt0 = load_p_b2(smem.p_tile[vh_local], 0, j_step * 16, lane_id);
				prims::Matrices4 const bt1 = load_p_b2(smem.p_tile[vh_local], 16, j_step * 16, lane_id);
				prims::mma(w_acc[0][0], ak0, {.reg = {bt0.reg[0], bt0.reg[1]}});
				prims::mma(w_acc[0][1], ak0, {.reg = {bt0.reg[2], bt0.reg[3]}});
				prims::mma(w_acc[0][2], ak0, {.reg = {bt1.reg[0], bt1.reg[1]}});
				prims::mma(w_acc[0][3], ak0, {.reg = {bt1.reg[2], bt1.reg[3]}});
				prims::mma(w_acc[1][0], ak1, {.reg = {bt0.reg[0], bt0.reg[1]}});
				prims::mma(w_acc[1][1], ak1, {.reg = {bt0.reg[2], bt0.reg[3]}});
				prims::mma(w_acc[1][2], ak1, {.reg = {bt1.reg[0], bt1.reg[1]}});
				prims::mma(w_acc[1][3], ak1, {.reg = {bt1.reg[2], bt1.reg[3]}});
			}
#pragma unroll
			for (int kb = 0; kb < 2; ++kb) {
				int const d0 = d_warp_base + kb * 16 + static_cast<int>(lane_g);
				int const d1 = d0 + 8;
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					int const t0 = tb * 8 + static_cast<int>(lane_t);
					write_swizzled_bf16(smem.w_tile[vh_local], t0, d0, prims::round_to_bf16(w_acc[kb][tb].reg[0]));
					write_swizzled_bf16(smem.w_tile[vh_local], t0 + 1, d0, prims::round_to_bf16(w_acc[kb][tb].reg[1]));
					write_swizzled_bf16(smem.w_tile[vh_local], t0, d1, prims::round_to_bf16(w_acc[kb][tb].reg[2]));
					write_swizzled_bf16(smem.w_tile[vh_local], t0 + 1, d1, prims::round_to_bf16(w_acc[kb][tb].reg[3]));
				}
			}
		}
		sync_vhead(vh_local);

		// Step 4b: Compute U_c = (T @ diag(beta)) @ V_c and u_new = U_c - W_c @ S_c via mma.sync.
		for (uint32_t idx = w_in_vh * 32U + lane_id; idx < static_cast<uint32_t>(chunk * chunk); idx += 128U) {
			int const i = static_cast<int>(idx / static_cast<uint32_t>(chunk));
			int const j = static_cast<int>(idx % static_cast<uint32_t>(chunk));
			smem.p_tile[vh_local][i][j] = prims::round_to_bf16(smem.t_fp32[vh_local][i][j] * smem.beta[vh_local][j]);
		}
		sync_vhead(vh_local);

		{
			prims::Accumulator u_acc[2][4];
			prims::Accumulator ws_acc[2][4];
#pragma unroll
			for (int vb = 0; vb < 2; ++vb) {
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					u_acc[vb][tb] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
					ws_acc[vb][tb] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
				}
			}
			int const v_warp_base = static_cast<int>(w_in_vh) * 32;
#pragma unroll
			for (int j_step = 0; j_step < 2; ++j_step) {
				prims::AFragment const av0 = load_a_trans(v_addr, j_step * 16, v_warp_base, lane_id);
				prims::AFragment const av1 = load_a_trans(v_addr, j_step * 16, v_warp_base + 16, lane_id);
				prims::Matrices4 const bt0 = load_p_b2(smem.p_tile[vh_local], 0, j_step * 16, lane_id);
				prims::Matrices4 const bt1 = load_p_b2(smem.p_tile[vh_local], 16, j_step * 16, lane_id);
				prims::mma(u_acc[0][0], av0, {.reg = {bt0.reg[0], bt0.reg[1]}});
				prims::mma(u_acc[0][1], av0, {.reg = {bt0.reg[2], bt0.reg[3]}});
				prims::mma(u_acc[0][2], av0, {.reg = {bt1.reg[0], bt1.reg[1]}});
				prims::mma(u_acc[0][3], av0, {.reg = {bt1.reg[2], bt1.reg[3]}});
				prims::mma(u_acc[1][0], av1, {.reg = {bt0.reg[0], bt0.reg[1]}});
				prims::mma(u_acc[1][1], av1, {.reg = {bt0.reg[2], bt0.reg[3]}});
				prims::mma(u_acc[1][2], av1, {.reg = {bt1.reg[0], bt1.reg[1]}});
				prims::mma(u_acc[1][3], av1, {.reg = {bt1.reg[2], bt1.reg[3]}});
			}
#pragma unroll
			for (model::Count kb = 0; kb < 8; ++kb) {
				prims::AFragment const as0 = state_to_a_fragment(s_state[0][2 * kb], s_state[0][2 * kb + 1]);
				prims::AFragment const as1 = state_to_a_fragment(s_state[1][2 * kb], s_state[1][2 * kb + 1]);
				prims::Matrices4 const bw0 = load_b2_plain(w_addr, 0, static_cast<int>(kb) * 16, lane_id);
				prims::Matrices4 const bw1 = load_b2_plain(w_addr, 16, static_cast<int>(kb) * 16, lane_id);
				prims::mma(ws_acc[0][0], as0, {.reg = {bw0.reg[0], bw0.reg[1]}});
				prims::mma(ws_acc[0][1], as0, {.reg = {bw0.reg[2], bw0.reg[3]}});
				prims::mma(ws_acc[0][2], as0, {.reg = {bw1.reg[0], bw1.reg[1]}});
				prims::mma(ws_acc[0][3], as0, {.reg = {bw1.reg[2], bw1.reg[3]}});
				prims::mma(ws_acc[1][0], as1, {.reg = {bw0.reg[0], bw0.reg[1]}});
				prims::mma(ws_acc[1][1], as1, {.reg = {bw0.reg[2], bw0.reg[3]}});
				prims::mma(ws_acc[1][2], as1, {.reg = {bw1.reg[0], bw1.reg[1]}});
				prims::mma(ws_acc[1][3], as1, {.reg = {bw1.reg[2], bw1.reg[3]}});
			}
			// Wait until all 4 warps have finished reading V_c from v_stage[cur][vh_local] before storing u_new in-place.
			sync_vhead(vh_local);
#pragma unroll
			for (int vb = 0; vb < 2; ++vb) {
				int const v0 = v_warp_base + vb * 16 + static_cast<int>(lane_g);
				int const v1 = v0 + 8;
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					int const t0 = tb * 8 + static_cast<int>(lane_t);
					write_swizzled_bf16(smem.v_stage[cur][vh_local], t0, v0, prims::round_to_bf16(u_acc[vb][tb].reg[0] - ws_acc[vb][tb].reg[0]));
					write_swizzled_bf16(smem.v_stage[cur][vh_local], t0 + 1, v0, prims::round_to_bf16(u_acc[vb][tb].reg[1] - ws_acc[vb][tb].reg[1]));
					write_swizzled_bf16(smem.v_stage[cur][vh_local], t0, v1, prims::round_to_bf16(u_acc[vb][tb].reg[2] - ws_acc[vb][tb].reg[2]));
					write_swizzled_bf16(smem.v_stage[cur][vh_local], t0 + 1, v1, prims::round_to_bf16(u_acc[vb][tb].reg[3] - ws_acc[vb][tb].reg[3]));
				}
			}
		}
		sync_vhead(vh_local);

		// Step 5: Compute causal Q_c @ K_c^T * exp(g_cum[i] - g_cum[j]) into `p_tile[vh_local]` via mma.sync.
		{
			int const row_blk = static_cast<int>(w_in_vh / 2U);
			int const col_pair = static_cast<int>(w_in_vh % 2U);
			prims::Accumulator qk0 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			prims::Accumulator qk1 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
			for (int kb = 0; kb < head_dim / 16; ++kb) {
				prims::AFragment const aq = load_a_plain(q_addr, row_blk * 16, kb * 16, lane_id);
				prims::Matrices4 const bk = load_b2_plain(k_addr, col_pair * 16, kb * 16, lane_id);
				prims::mma(qk0, aq, {.reg = {bk.reg[0], bk.reg[1]}});
				prims::mma(qk1, aq, {.reg = {bk.reg[2], bk.reg[3]}});
			}
			int const r0 = row_blk * 16 + static_cast<int>(lane_g);
			int const r1 = r0 + 8;
			int const c0 = col_pair * 16 + static_cast<int>(lane_t);
			int const c1 = c0 + 8;

			auto write_causal_qk = [&](int ri, int cj, float dot_val) {
				float val = 0.0F;
				if (ri >= cj && static_cast<uint32_t>(ri) < valid_len) {
					val = dot_val * prims::sfu::fast_exp(smem.g_cum[vh_local][ri] - smem.g_cum[vh_local][cj]);
				}
				smem.p_tile[vh_local][ri][cj] = prims::round_to_bf16(val);
			};
			write_causal_qk(r0, c0, qk0.reg[0]);
			write_causal_qk(r0, c0 + 1, qk0.reg[1]);
			write_causal_qk(r1, c0, qk0.reg[2]);
			write_causal_qk(r1, c0 + 1, qk0.reg[3]);
			write_causal_qk(r0, c1, qk1.reg[0]);
			write_causal_qk(r0, c1 + 1, qk1.reg[1]);
			write_causal_qk(r1, c1, qk1.reg[2]);
			write_causal_qk(r1, c1 + 1, qk1.reg[3]);
		}
		sync_vhead(vh_local);

		// Step 6: Compute O_c = (Q_c * exp(g_cum)) @ S_c + causal(Q_c @ K_c^T * exp(g_i - g_j)) @ u_new via mma.sync.
		{
			prims::Accumulator o_acc[2][4];
#pragma unroll
			for (int vb = 0; vb < 2; ++vb) {
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					o_acc[vb][tb] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
				}
			}
#pragma unroll
			for (model::Count kb = 0; kb < 8; ++kb) {
				prims::AFragment const as0 = state_to_a_fragment(s_state[0][2 * kb], s_state[0][2 * kb + 1]);
				prims::AFragment const as1 = state_to_a_fragment(s_state[1][2 * kb], s_state[1][2 * kb + 1]);
				prims::Matrices4 const bq0 = load_b2_plain(q_addr, 0, static_cast<int>(kb) * 16, lane_id);
				prims::Matrices4 const bq1 = load_b2_plain(q_addr, 16, static_cast<int>(kb) * 16, lane_id);
				prims::mma(o_acc[0][0], as0, {.reg = {bq0.reg[0], bq0.reg[1]}});
				prims::mma(o_acc[0][1], as0, {.reg = {bq0.reg[2], bq0.reg[3]}});
				prims::mma(o_acc[0][2], as0, {.reg = {bq1.reg[0], bq1.reg[1]}});
				prims::mma(o_acc[0][3], as0, {.reg = {bq1.reg[2], bq1.reg[3]}});
				prims::mma(o_acc[1][0], as1, {.reg = {bq0.reg[0], bq0.reg[1]}});
				prims::mma(o_acc[1][1], as1, {.reg = {bq0.reg[2], bq0.reg[3]}});
				prims::mma(o_acc[1][2], as1, {.reg = {bq1.reg[0], bq1.reg[1]}});
				prims::mma(o_acc[1][3], as1, {.reg = {bq1.reg[2], bq1.reg[3]}});
			}
			// Apply inter-chunk query decay exp(g_cum[t]) before accumulating intra-chunk attention.
#pragma unroll
			for (int tb = 0; tb < 4; ++tb) {
				int const t0 = tb * 8 + static_cast<int>(lane_t);
				float const dec0 = prims::sfu::fast_exp(smem.g_cum[vh_local][t0]);
				float const dec1 = prims::sfu::fast_exp(smem.g_cum[vh_local][t0 + 1]);
#pragma unroll
				for (int vb = 0; vb < 2; ++vb) {
					o_acc[vb][tb].reg[0] *= dec0;
					o_acc[vb][tb].reg[1] *= dec1;
					o_acc[vb][tb].reg[2] *= dec0;
					o_acc[vb][tb].reg[3] *= dec1;
				}
			}

			int const v_warp_base = static_cast<int>(w_in_vh) * 32;
#pragma unroll
			for (int j_step = 0; j_step < 2; ++j_step) {
				prims::AFragment const au0 = load_a_trans(v_addr, j_step * 16, v_warp_base, lane_id);
				prims::AFragment const au1 = load_a_trans(v_addr, j_step * 16, v_warp_base + 16, lane_id);
				prims::Matrices4 const bp0 = load_p_b2(smem.p_tile[vh_local], 0, j_step * 16, lane_id);
				prims::Matrices4 const bp1 = load_p_b2(smem.p_tile[vh_local], 16, j_step * 16, lane_id);
				prims::mma(o_acc[0][0], au0, {.reg = {bp0.reg[0], bp0.reg[1]}});
				prims::mma(o_acc[0][1], au0, {.reg = {bp0.reg[2], bp0.reg[3]}});
				prims::mma(o_acc[0][2], au0, {.reg = {bp1.reg[0], bp1.reg[1]}});
				prims::mma(o_acc[0][3], au0, {.reg = {bp1.reg[2], bp1.reg[3]}});
				prims::mma(o_acc[1][0], au1, {.reg = {bp0.reg[0], bp0.reg[1]}});
				prims::mma(o_acc[1][1], au1, {.reg = {bp0.reg[2], bp0.reg[3]}});
				prims::mma(o_acc[1][2], au1, {.reg = {bp1.reg[0], bp1.reg[1]}});
				prims::mma(o_acc[1][3], au1, {.reg = {bp1.reg[2], bp1.reg[3]}});
			}

			// Stage O_c into w_tile[vh_local] (W_c is no longer needed) for sigmoid-gated RMSNorm.
#pragma unroll
			for (int vb = 0; vb < 2; ++vb) {
				int const v0 = v_warp_base + vb * 16 + static_cast<int>(lane_g);
				int const v1 = v0 + 8;
#pragma unroll
				for (int tb = 0; tb < 4; ++tb) {
					int const t0 = tb * 8 + static_cast<int>(lane_t);
					write_swizzled_bf16(smem.w_tile[vh_local], t0, v0, prims::round_to_bf16(o_acc[vb][tb].reg[0]));
					write_swizzled_bf16(smem.w_tile[vh_local], t0 + 1, v0, prims::round_to_bf16(o_acc[vb][tb].reg[1]));
					write_swizzled_bf16(smem.w_tile[vh_local], t0, v1, prims::round_to_bf16(o_acc[vb][tb].reg[2]));
					write_swizzled_bf16(smem.w_tile[vh_local], t0 + 1, v1, prims::round_to_bf16(o_acc[vb][tb].reg[3]));
				}
			}
		}
		sync_vhead(vh_local);

		// Step 7: Update recurrent state S_{c+1} = exp(g_end) * S_c + K_c^T @ (diag(exp(g_end - g_cum)) @ u_new) via mma.sync.
		float const g_end = smem.g_cum[vh_local][valid_len - 1U];
		float const decay_end = prims::sfu::fast_exp(g_end);
		for (uint32_t t = w_in_vh; t < static_cast<uint32_t>(chunk); t += static_cast<uint32_t>(warps_per_v_head)) {
			float const row_decay = t < valid_len ? prims::sfu::fast_exp(g_end - smem.g_cum[vh_local][t]) : 0.0F;
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				int const d = static_cast<int>(lane_id) * 4 + e;
				float const u_val = prims::widen(read_swizzled_bf16(smem.v_stage[cur][vh_local], static_cast<int>(t), d));
				write_swizzled_bf16(smem.v_stage[cur][vh_local], static_cast<int>(t), d, prims::round_to_bf16(u_val * row_decay));
			}
		}
		sync_vhead(vh_local);

#pragma unroll
		for (int vb = 0; vb < 2; ++vb) {
#pragma unroll
			for (int kb = 0; kb < 16; ++kb) {
				s_state[vb][kb].reg[0] *= decay_end;
				s_state[vb][kb].reg[1] *= decay_end;
				s_state[vb][kb].reg[2] *= decay_end;
				s_state[vb][kb].reg[3] *= decay_end;
			}
		}

		{
			int const v_warp_base = static_cast<int>(w_in_vh) * 32;
#pragma unroll
			for (int j_step = 0; j_step < 2; ++j_step) {
				prims::AFragment const au0 = load_a_trans(v_addr, j_step * 16, v_warp_base, lane_id);
				prims::AFragment const au1 = load_a_trans(v_addr, j_step * 16, v_warp_base + 16, lane_id);
#pragma unroll
				for (model::Count kb_pair = 0; kb_pair < 8; ++kb_pair) {
					prims::Matrices4 const bk = load_b2_trans(k_addr, j_step * 16, static_cast<int>(kb_pair) * 16, lane_id);
					prims::BFragment const b0 = {.reg = {bk.reg[0], bk.reg[1]}};
					prims::BFragment const b1 = {.reg = {bk.reg[2], bk.reg[3]}};
					prims::mma(s_state[0][2 * kb_pair], au0, b0);
					prims::mma(s_state[0][2 * kb_pair + 1], au0, b1);
					prims::mma(s_state[1][2 * kb_pair], au1, b0);
					prims::mma(s_state[1][2 * kb_pair + 1], au1, b1);
				}
			}
		}

		// Step 8: Sigmoid-gated RMSNorm epilogue (`NormScale::Weight` * `fast_sigmoid(z)`), write BF16 output (Eviction::Last).
		/* SAFETY: `out` rows have 128 BF16 = 256 B per V-head (4-byte aligned for Bf16x2 stores). */
		auto* const out_words = reinterpret_cast<unsigned*>(params.out);
		for (uint32_t t = w_in_vh; t < valid_len; t += static_cast<uint32_t>(warps_per_v_head)) {
			float o_vals[4];
			float sq = 0.0F;
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				int const d = static_cast<int>(lane_id) * 4 + e;
				o_vals[e] = prims::widen(read_swizzled_bf16(smem.w_tile[vh_local], static_cast<int>(t), d));
				sq += o_vals[e] * o_vals[e];
			}
			float const inv_rms = prims::sfu::rsqrt_approx(prims::warp_sum(sq) * inv_head_dim + model::rms_eps);
			uint64_t const tok_vh_base =
			    (static_cast<uint64_t>(tok_base + t) * model::gdn_v_heads_per_card + vh_global) * static_cast<uint64_t>(head_dim);
			float gated[4];
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				int const d = static_cast<int>(lane_id) * 4 + e;
				float const nw = prims::widen(params.norm_weight[d]);
				float const z_val = prims::widen(params.z[tok_vh_base + static_cast<uint64_t>(d)]);
				gated[e] = (o_vals[e] * inv_rms * nw) * prims::sfu::fast_sigmoid(z_val);
			}
			uint64_t const word_base = (tok_vh_base + static_cast<uint64_t>(lane_id) * 4U) / 2U;
			prims::store_word(out_words + word_base, prims::pack_bf16x2(gated[0], gated[1]).bits, reused);
			prims::store_word(out_words + word_base + 1U, prims::pack_bf16x2(gated[2], gated[3]).bits, reused);
		}

		// Synchronize before the next iteration's `cur` stage can be overwritten by a subsequent prefetch.
		AllWarpsBarrier::sync();
	}

	// Persist final FP32 recurrent state (Eviction::First) and updated conv1d history back to slot memory.
#pragma unroll
	for (int vb = 0; vb < 2; ++vb) {
		uint32_t const v_row0 = w_in_vh * 32U + static_cast<uint32_t>(vb) * 16U + lane_g;
		uint32_t const v_row1 = v_row0 + 8U;
#pragma unroll
		for (int kb = 0; kb < 16; ++kb) {
			uint32_t const k_col0 = static_cast<uint32_t>(kb) * 8U + lane_t;
			uint64_t const off0 = state_vh_base + static_cast<uint64_t>(v_row0) * static_cast<uint64_t>(head_dim) + k_col0;
			uint64_t const off1 = state_vh_base + static_cast<uint64_t>(v_row1) * static_cast<uint64_t>(head_dim) + k_col0;
			prims::store_word(state_words_out + off0, __builtin_bit_cast(unsigned, s_state[vb][kb].reg[0]), once);
			prims::store_word(state_words_out + off0 + 1U, __builtin_bit_cast(unsigned, s_state[vb][kb].reg[1]), once);
			prims::store_word(state_words_out + off1, __builtin_bit_cast(unsigned, s_state[vb][kb].reg[2]), once);
			prims::store_word(state_words_out + off1 + 1U, __builtin_bit_cast(unsigned, s_state[vb][kb].reg[3]), once);
		}
	}

	if (tid < static_cast<uint32_t>(head_dim)) {
		for (int h = 0; h < conv_hist_len; ++h) {
			uint64_t const row_off = static_cast<uint64_t>(h) * model::gdn_conv_channels_per_card;
			params.conv_state[row_off + q_chan_base + tid] = smem.conv_hist_q[h][tid];
			params.conv_state[row_off + k_chan_base + tid] = smem.conv_hist_k[h][tid];
			params.conv_state[row_off + v0_chan_base + tid] = smem.conv_hist_v[0][h][tid];
			params.conv_state[row_off + v1_chan_base + tid] = smem.conv_hist_v[1][h][tid];
		}
	}

	// Ensure every issued async copy has drained cleanly before CTA exit.
	prims::wait_all_copies();
}

}
