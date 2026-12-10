// SPDX-License-Identifier: AGPL-3.0-only
//
// RadixArk/Qwen4-35B-A3B-Dflash2 sm_86 PTX 9.3 device implementation:
// - Target `mix` (`block_input`) tap fusion from layers {19, 23, 27, 31, 35} into W=2,048 sliding-window KV ring;
// - Strictly BF16 5-layer body (`Dflash2BodyDecoder` rejects INT8/FP8/NVFP4 at compile time);
// - Fused 2-tap dynamic grouped causal convolution (`k=2, group=16`, zero cross-block history) reusing `delta`;
// - SM86 Tensor-Core Split-K Block Attention (`16 Q / 2 KV x 128`, full 128-dim RoPE theta=1e7, W=2,048 window);
// - Full-248K 3-plane screened exact / FP8 draft `lm_head` + optional 32-bit warp-broadcast grammar draft-masking;
// - Rank-256 Conditional Markov Selector Walk with Philox sampling and exact `q_i` storage for lossless rejection.
#pragma once

#include "prims/fragment.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/numeric.h"
#include "prims/nvlink.h"
#include "prims/reduce.h"
#include "prims/rope.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/stage_ring.h"
#include "prims/sync.h"
#include "prims/thread.h"
#include "prims/tile_decode.h"
#include "qwen4_draft/common.h"
#include "qwen4_draft/layout.h"
#include "sampling/exp.h"
#include "sampling/philox.h"

namespace engine::device::qwen4_draft {

/** Structural contract: DFlash2 5-layer body accepts ONLY 16-bit lossless BF16 weight tiles. */
template<class Decoder>
concept Dflash2BodyDecoder = prims::WeightTileDecoder<Decoder> && (Decoder::bits_per_element == 16);

static_assert(Dflash2BodyDecoder<prims::Bf16Tile>, "Bf16Tile satisfies Dflash2BodyDecoder");
static_assert(!Dflash2BodyDecoder<prims::Int8PerChanTile>, "INT8 body quantization is unrepresentable for DFlash2");
static_assert(!Dflash2BodyDecoder<prims::NvFp4Tile>, "NVFP4 body quantization is unrepresentable for DFlash2");
static_assert(!Dflash2BodyDecoder<prims::Fp8E4m3Tile>, "FP8 body quantization is unrepresentable for DFlash2");

/** Compile-time full-128-dim RoPE (64 rotary pairs, theta = 1e7) derived once from `prims::rope::inverse_frequency_f64`. */
namespace df2_rope {

inline constexpr unsigned rotary_dim = static_cast<unsigned>(df2_head_dim);
inline constexpr unsigned pairs = rotary_dim / 2U;

[[nodiscard]] consteval auto sqrt_f64(double x) -> double {
	double y = x > 0.0 ? 0.5 * (x + 1.0) : 0.0;
	for (int iter = 0; iter < 64; ++iter) {
		y = 0.5 * (y + x / y);
	}
	return y;
}

[[nodiscard]] consteval auto step_ratio_f64() -> double {
	// Six repeated square roots of `1 / 1e7` yield `1e7^(-1/64)` to full 53-bit IEEE double precision.
	double r = 1.0 / model::rope_theta;
	for (int s = 0; s < 6; ++s) {
		r = sqrt_f64(r);
	}
	return r;
}

inline constexpr double odd_pair_ratio = step_ratio_f64();

static_assert((odd_pair_ratio * odd_pair_ratio - prims::rope::inverse_frequency_f64[1]) < 1e-15 &&
                  (prims::rope::inverse_frequency_f64[1] - odd_pair_ratio * odd_pair_ratio) < 1e-15,
              "DFlash2 odd-pair frequency ratio matches 1e7^(-1/64) to double precision");

[[nodiscard]] consteval auto build_inv_freq_f64() -> model::Array<double, pairs> {
	model::Array<double, pairs> table{};
	for (Count m = 0U; m < prims::rope::pairs; ++m) {
		table[2U * m] = prims::rope::inverse_frequency_f64[m];
		table[2U * m + 1U] = prims::rope::inverse_frequency_f64[m] * odd_pair_ratio;
	}
	return table;
}

[[nodiscard]] consteval auto build_inv_freq_f32() -> model::Array<float, pairs> {
	model::Array<double, pairs> const f64 = build_inv_freq_f64();
	model::Array<float, pairs> table{};
	for (Count j = 0U; j < pairs; ++j) {
		table[j] = static_cast<float>(f64[j]);
	}
	return table;
}

inline constexpr model::Array<double, pairs> inv_freq_f64 = build_inv_freq_f64();
inline constexpr model::Array<float, pairs> inv_freq_f32 = build_inv_freq_f32();

[[nodiscard]] __attribute__((device, always_inline)) inline auto rotation(unsigned pos, unsigned pair) -> prims::rope::Rotation {
	// Essential branch: FP32 trig drifts past 262,144 while FP64 has 1/64 throughput on sm_86 below it.
	if (pos >= prims::rope::fp64_threshold) {
		double const x = static_cast<double>(pos) * inv_freq_f64[pair];
		double const k = (x * prims::rope::detail::two_over_pi_f64 + prims::rope::detail::round_shifter_f64) -
		                 prims::rope::detail::round_shifter_f64;
		double const r = ((x - k * prims::rope::detail::half_pi_hi_f64) - k * prims::rope::detail::half_pi_mid_f64) -
		                 k * prims::rope::detail::half_pi_lo_f64;
		double const s = prims::rope::detail::sine_series_f64(r);
		double const c = prims::rope::detail::cosine_series_f64(r);
		switch (static_cast<unsigned long long>(k) & 3ULL) {
		case 0ULL:
			return {.cos = static_cast<float>(c), .sin = static_cast<float>(s)};
		case 1ULL:
			return {.cos = static_cast<float>(-s), .sin = static_cast<float>(c)};
		case 2ULL:
			return {.cos = static_cast<float>(-c), .sin = static_cast<float>(-s)};
		default:
			return {.cos = static_cast<float>(s), .sin = static_cast<float>(-c)};
		}
	}
	float const x = static_cast<float>(pos) * inv_freq_f32[pair];
	float const k = __builtin_fmaf(x, prims::rope::detail::two_over_pi_f32, prims::rope::detail::round_shifter_f32) -
	                prims::rope::detail::round_shifter_f32;
	float r = __builtin_fmaf(-k, prims::rope::detail::half_pi_0_f32, x);
	r = __builtin_fmaf(-k, prims::rope::detail::half_pi_1_f32, r);
	r = __builtin_fmaf(-k, prims::rope::detail::half_pi_2_f32, r);
	r = __builtin_fmaf(-k, prims::rope::detail::half_pi_3_f32, r);
	float const s = prims::rope::detail::sine_series_f32(r);
	float const c = prims::rope::detail::cosine_series_f32(r);
	switch (static_cast<unsigned>(k) & 3U) {
	case 0U:
		return {.cos = c, .sin = s};
	case 1U:
		return {.cos = -s, .sin = c};
	case 2U:
		return {.cos = -c, .sin = -s};
	default:
		return {.cos = s, .sin = -c};
	}
}

}

/** Which half of the 2-tap dynamic grouped causal convolution is executing (reuses the same `delta` tensor). */
enum class ConvSide : unsigned char {
	Input = 0,
	Output = 1,
};

using Df2ActSwizzle = prims::fragment::XorSwizzle<128, 8>;
using Df2QSwizzle = prims::fragment::XorSwizzle<256, 64>;
using Df2KvSwizzle = prims::fragment::XorSwizzle<256, 8>;

static_assert(prims::fragment::conflict_free<Df2ActSwizzle>(), "block-8 activation SMEM tile must be bank-conflict-free");
static_assert(prims::fragment::conflict_free<Df2QSwizzle>(), "DFlash2 Q attention SMEM tile must be bank-conflict-free");
static_assert(prims::fragment::conflict_free<Df2KvSwizzle>(), "DFlash2 KV attention SMEM tile must be bank-conflict-free");

using Df2Producers = prims::Warps<0, 4>;
using Df2Consumers = prims::Warps<4, 4>;
static_assert(prims::tiles<Df2Producers, Df2Consumers>(df2_draft_budget), "producer and consumer warps tile DFlash2 CTA");
static_assert(prims::tiles<Df2Producers, Df2Consumers>(df2_inject_budget), "producer and consumer warps tile DFlash2 inject CTA");

using Df2GemmRing = prims::StageRing<3, 128U, 128U>;
using Df2AttnRing = prims::StageRing<2, 128U, 128U>;
using Df2ConsumerBarrier = prims::NamedBarrier<1, 4>;

/** Shared-memory layout for `hadal_dflash2_inject_taps` (fits strictly within 32 KiB, optimal zero-hole packing). */
struct alignas(128) Dflash2InjectShared {
	unsigned char weight_stage[3][4096];
	unsigned char act_stage[3][Df2ActSwizzle::bytes];
	prims::Bf16 tap_smem[df2_hidden];
	float acc_merge[32 * 8];
	float rms_partials[16];
	Df2GemmRing::Storage gemm_barriers;
};

static_assert(sizeof(Dflash2InjectShared) <= static_cast<Count>(df2_inject_budget.shared_bytes),
              "Dflash2InjectShared must fit within df2_inject_budget");

/** Shared-memory layout for `hadal_dflash2_draft_block8` (fits strictly within 48 KiB, zero unions, optimal packing). */
struct alignas(128) Dflash2DraftShared {
	unsigned char q_tile[Df2QSwizzle::bytes];
	unsigned char weight_stage[3][4096];
	unsigned char k_stage[2][Df2KvSwizzle::bytes];
	unsigned char v_stage[2][Df2KvSwizzle::bytes];
	prims::Bf16 act_vec[df2_hidden];
	unsigned char act_stage[3][Df2ActSwizzle::bytes];
	float p_tile[4 * 16 * 8];
	float acc_merge[32 * 8];
	DraftCandidate top_buf[64];
	double markov_w[df2_sel_topk];
	float markov_E[df2_sel_topk];
	float rms_partials[16];
	Df2GemmRing::Storage gemm_barriers;
	Df2AttnRing::Storage attn_barriers;
};

static_assert(sizeof(Dflash2DraftShared) <= static_cast<Count>(df2_draft_budget.shared_bytes),
              "Dflash2DraftShared must fit within df2_draft_budget");

/**
 * Warp-specialized strictly-BF16 block-8 GEMM (`[32 rows, K] @ [K, 8] -> [32, 8]`) for one CTA:
 * - Warps 0..3 (Producers) stream pre-permuted `Bf16Tile` weight chunks (`Eviction::First`) and block-8 activations
 *   (`Eviction::Last` into XOR-swizzled `Df2ActSwizzle`) via 3-stage `cp.async` + `StageRing` mbarriers;
 * - Warps 4..7 (Consumers) issue conflict-free `ldmatrix_x4`, `Bf16Tile::decode`, and `mma.sync.m16n8k16` with
 *   register double buffering (`double_buffered<2>`), zero `__syncthreads` in steady state!
 */
template<Dflash2BodyDecoder Decoder, unsigned KDim, unsigned OutStride>
__attribute__((device, always_inline)) inline void
df2_bf16_gemm_block8_32rows(prims::Chunk const* weight_base, prims::Bf16 const* act_in, unsigned row_base, prims::Bf16* out_bf16,
                            unsigned valid_tokens, unsigned char (&act_stage)[3][Df2ActSwizzle::bytes],
                            unsigned char (&weight_stage)[3][4096], float* acc_merge, Df2GemmRing::Storage& barriers) {
	static_assert(KDim % 64U == 0U, "GEMM K dimension divides 64-element pipeline stages evenly");
	constexpr unsigned k_stages = KDim / 64U;
	constexpr unsigned k_tiles_16 = KDim / 16U;
	unsigned const tid = prims::thread_in_block();
	unsigned const warp = prims::warp_in_block();
	unsigned const ln = prims::lane();

	Df2GemmRing const ring = Df2GemmRing::at(barriers);
	if (tid == 0U) {
		ring.init();
	}
	prims::sync_block();

	if (Df2Producers::holds(warp)) {
		unsigned const ptid = Df2Producers::rank(warp) * 32U + ln;
		auto const once = prims::policy<prims::Eviction::First>();
		auto const reused = prims::policy<prims::Eviction::Last>();
		auto cursor = Df2GemmRing::Cursor::start();

		for (unsigned ks = 0U; ks < k_stages; ++ks) {
			ring.await_free(cursor, prims::block_backoff);
			prims::SharedAddress const w_dst_base = prims::shared_address(weight_stage[cursor.stage]);
			prims::SharedAddress const a_dst_base = prims::shared_address(act_stage[cursor.stage]);

			// 128 producer threads copy 256 weight chunks (2 m16 row tiles x 4 k16 steps x 32 lanes = 4,096 B).
#pragma unroll
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const chunk_id = ptid + pass * 128U;
				unsigned const rt_local = chunk_id >> 7U;
				unsigned const k_step = (chunk_id >> 5U) & 3U;
				unsigned const lane_in_tile = chunk_id & 31U;
				unsigned const rt_global = (row_base >> 4U) + rt_local;
				unsigned const ct_global = ks * 4U + k_step;
				prims::Chunk const* const src = weight_base + (static_cast<Count>(rt_global) * k_tiles_16 + ct_global) * 32U + lane_in_tile;
				prims::copy_async<prims::Prefetch::Chunk256>(w_dst_base.plus(chunk_id * 16U), src, once);
			}

			// First 64 producer threads copy 8 tokens x 8 chunks (64 BF16/token) into XOR-swizzled SMEM.
			if (ptid < 64U) {
				unsigned const tok = ptid >> 3U;
				unsigned const k_chunk = ptid & 7U;
				unsigned const dst_off = static_cast<unsigned>(Df2ActSwizzle::offset(static_cast<int>(tok), static_cast<int>(k_chunk)));
				if (tok < valid_tokens) {
					Count const a_idx = static_cast<Count>(tok) * KDim + static_cast<Count>(ks) * 64U + static_cast<Count>(k_chunk) * 8U;
					/* SAFETY: `act_in` holds `>= valid_tokens * KDim` 16-byte-aligned BF16 elements. */
					auto const* const a_src = reinterpret_cast<prims::Chunk const*>(act_in + a_idx);
					prims::copy_async<prims::Prefetch::None>(a_dst_base.plus(dst_off), a_src, reused);
				} else {
					prims::store_shared(a_dst_base.plus(dst_off), prims::Chunk{.word = {0U, 0U, 0U, 0U}});
				}
			}

			ring.filled_on_copies(cursor);
			cursor = cursor.next();
		}
		prims::wait_all_copies();
	} else {
		unsigned const crank = Df2Consumers::rank(warp);
		unsigned const rt_local = crank >> 1U;
		unsigned const k_half = crank & 1U;
		prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		auto cursor = Df2GemmRing::Cursor::start();

		for (unsigned ks = 0U; ks < k_stages; ++ks) {
			ring.await_filled(cursor, prims::block_backoff);
			prims::SharedAddress const w_base = prims::shared_address(weight_stage[cursor.stage]);
			prims::SharedAddress const a_base = prims::shared_address(act_stage[cursor.stage]);

			// Load BFragments for 2 k16 steps (32 K-elements x 8 tokens) via one conflict-free `ldmatrix.x4`.
			unsigned const m_idx = ln >> 3U;
			unsigned const tok_row = ln & 7U;
			unsigned const k_chunk = k_half * 4U + m_idx;
			unsigned const a_off = static_cast<unsigned>(Df2ActSwizzle::offset(static_cast<int>(tok_row), static_cast<int>(k_chunk)));
			prims::Matrices4 const b_mats = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(a_base.plus(a_off));

			auto const load_step = [&](int step) -> prims::AFragment {
				unsigned const k_step = k_half * 2U + static_cast<unsigned>(step);
				unsigned const w_off = ((rt_local * 4U + k_step) * 32U + ln) * 16U;
				typename Decoder::Decoded const dec = Decoder::decode(prims::load_shared(w_base.plus(w_off)));
				return dec.step[0];
			};
			auto const compute_step = [&](int step, prims::AFragment const& a_frag) {
				prims::BFragment const b_frag =
				    step == 0 ? prims::BFragment{.reg = {b_mats.reg[0], b_mats.reg[1]}}
				              : prims::BFragment{.reg = {b_mats.reg[2], b_mats.reg[3]}};
				prims::mma(acc, a_frag, b_frag);
			};
			prims::double_buffered<2>(load_step, compute_step);

			ring.drained(cursor);
			cursor = cursor.next();
		}

		// Merge the 2 K-half consumer warps per m16 tile in SMEM and write BF16 output `[valid_tokens, OutStride]`.
		unsigned const g = ln >> 2U;
		unsigned const t = ln & 3U;
		if (k_half == 0U) {
			acc_merge[(rt_local * 16U + g) * 8U + 2U * t] = acc.reg[0];
			acc_merge[(rt_local * 16U + g) * 8U + 2U * t + 1U] = acc.reg[1];
			acc_merge[(rt_local * 16U + g + 8U) * 8U + 2U * t] = acc.reg[2];
			acc_merge[(rt_local * 16U + g + 8U) * 8U + 2U * t + 1U] = acc.reg[3];
		}
		Df2ConsumerBarrier::sync();
		if (k_half == 1U) {
			float const v0 = acc_merge[(rt_local * 16U + g) * 8U + 2U * t] + acc.reg[0];
			float const v1 = acc_merge[(rt_local * 16U + g) * 8U + 2U * t + 1U] + acc.reg[1];
			float const v2 = acc_merge[(rt_local * 16U + g + 8U) * 8U + 2U * t] + acc.reg[2];
			float const v3 = acc_merge[(rt_local * 16U + g + 8U) * 8U + 2U * t + 1U] + acc.reg[3];
			unsigned const r_top = row_base + rt_local * 16U + g;
			unsigned const r_bot = r_top + 8U;
			if (2U * t < valid_tokens) {
				out_bf16[static_cast<Count>(2U * t) * OutStride + r_top] = prims::round_to_bf16(v0);
				out_bf16[static_cast<Count>(2U * t) * OutStride + r_bot] = prims::round_to_bf16(v2);
			}
			if (2U * t + 1U < valid_tokens) {
				out_bf16[static_cast<Count>(2U * t + 1U) * OutStride + r_top] = prims::round_to_bf16(v1);
				out_bf16[static_cast<Count>(2U * t + 1U) * OutStride + r_bot] = prims::round_to_bf16(v3);
			}
		}
	}
	prims::sync_block();
}

/**
 * 2-Tap Dynamic Grouped Causal Convolution (`conv_kernel_size = 2, conv_group_size = 16`) with zero cross-block
 * history: reuses `delta = W_delta @ X_norm` across BOTH `ConvSide::Input` (pre-sublayer) and `ConvSide::Output`
 * (post-sublayer + residual add). Each of 64 CTAs processes 2 channel groups (`32` channels) across all 8 tokens.
 */
template<ConvSide Side>
__attribute__((device, always_inline)) inline void df2_grouped_conv2_cta(prims::Bf16 const* src, prims::Bf16 const* delta,
                                                                         prims::Bf16* dst, prims::Bf16 const* residual, unsigned cta) {
	unsigned const tid = prims::thread_in_block();
	// 256 threads map cleanly to 8 tokens x 32 channels (2 groups of 16 channels) owned by this CTA.
	unsigned const tok = tid >> 5U;
	unsigned const local_c = tid & 31U;
	unsigned const chan_in_group = local_c & 15U;
	unsigned const chan = cta * 32U + local_c;
	unsigned const half_idx = Side == ConvSide::Input ? 0U : 1U;

	// Reduce the 8 channels of `delta` assigned to this side within each 16-channel group via fixed-order shuffles.
	float const d_val = prims::widen(delta[static_cast<Count>(tok) * df2_hidden + chan]);
	float group_sum = (chan_in_group >= half_idx * 8U && chan_in_group < (half_idx + 1U) * 8U) ? d_val : 0.0F;
	group_sum += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, group_sum), 8U));
	group_sum += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, group_sum), 4U));
	group_sum += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, group_sum), 2U));
	group_sum += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, group_sum), 1U));
	float const gate = prims::sfu::fast_sigmoid(group_sum * 0.125F);

	float const cur = prims::widen(src[static_cast<Count>(tok) * df2_hidden + chan]);
	// Zero cross-block history: token 0 never reads across block boundaries.
	float const prev = tok > 0U ? prims::widen(src[static_cast<Count>(tok - 1U) * df2_hidden + chan]) : 0.0F;
	float out_val = 0.0F;
	if constexpr (Side == ConvSide::Input) {
		out_val = tok == 0U ? cur : (cur + gate * (prev - cur));
	} else {
		float const res = prims::widen(residual[static_cast<Count>(tok) * df2_hidden + chan]);
		out_val = res + (tok == 0U ? cur : (cur + gate * prev));
	}
	dst[static_cast<Count>(tok) * df2_hidden + chan] = prims::round_to_bf16(out_val);
	prims::sync_block();
}

/**
 * SM86 Tensor-Core Split-K Block Attention (`16 Q / 2 KV x 128`, `W = 2,048` sliding-window ring):
 * 64 CTAs = `2 KV heads x 32 K-splits` (`64` ring keys per split; split 0 also processes the `8` within-block keys
 * under `Mask`). Every key index `>= valid_ring` is strictly masked before any memory load so null-block scatter past
 * 2,048 tokens is unrepresentable. Uses `mma.sync.m16n8k16`, single BF16 `P`, and `sfu::ex2_approx`.
 */
template<BlockMask Mask>
__attribute__((device, always_inline)) inline void
df2_splitk_block_attention(Dflash2DraftShared& smem, prims::Bf16 const* q_global, prims::Bf16 const* k_blk_global,
                           prims::Bf16 const* v_blk_global, prims::Bf16 const* kv_ring_k_layer, prims::Bf16 const* kv_ring_v_layer,
                           float* split_out, float* split_lse, unsigned valid_ring, unsigned ring_base, unsigned cta) {
	unsigned const kv_h = cta >> 5U;
	unsigned const split = cta & 31U;
	unsigned const tid = prims::thread_in_block();
	unsigned const warp = prims::warp_in_block();
	unsigned const ln = prims::lane();
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	// Load all 64 query rows (8 GQA heads for `kv_h` x 8 block tokens) x 128 BF16 into XOR-swizzled `smem.q_tile`.
	prims::SharedAddress const q_base_addr = prims::shared_address(smem.q_tile);
	for (unsigned idx = tid; idx < 64U * 16U; idx += 256U) {
		unsigned const q_row = idx >> 4U;
		unsigned const q_chunk = idx & 15U;
		unsigned const q_head_local = q_row >> 3U;
		unsigned const tok = q_row & 7U;
		unsigned const q_head = kv_h * static_cast<unsigned>(df2_gqa_group) + q_head_local;
		Count const src_elem =
		    (static_cast<Count>(tok) * df2_q_heads + q_head) * df2_head_dim + static_cast<Count>(q_chunk) * 8U;
		/* SAFETY: `q_global` is 128-byte aligned and holds `8 * 16 * 128` BF16 elements. */
		auto const* const src = reinterpret_cast<prims::Chunk const*>(q_global + src_elem);
		unsigned const dst_off = static_cast<unsigned>(Df2QSwizzle::offset(static_cast<int>(q_row), static_cast<int>(q_chunk)));
		prims::copy_async<prims::Prefetch::None>(q_base_addr.plus(dst_off), src, reused);
	}
	prims::commit_copies();
	prims::wait_copies<0>();
	prims::sync_block();

	// Split 0 processes 8 ring tiles (64 keys) + 1 within-block tile (8 keys); splits 1..31 process 8 ring tiles.
	unsigned const num_tiles = split == 0U ? 9U : 8U;
	unsigned const split_key_start = split * static_cast<unsigned>(df2_keys_per_split);
	constexpr float attn_scale = 0.0883883476F; // 1 / sqrt(128)

	Df2AttnRing const ring = Df2AttnRing::at(smem.attn_barriers);
	if (tid == 0U) {
		ring.init();
	}
	prims::sync_block();

	if (Df2Producers::holds(warp)) {
		unsigned const ptid = Df2Producers::rank(warp) * 32U + ln;
		auto cursor = Df2AttnRing::Cursor::start();

		for (unsigned tile = 0U; tile < num_tiles; ++tile) {
			ring.await_free(cursor, prims::block_backoff);
			prims::SharedAddress const k_dst = prims::shared_address(smem.k_stage[cursor.stage]);
			prims::SharedAddress const v_dst = prims::shared_address(smem.v_stage[cursor.stage]);
			bool const is_block_tile = (split == 0U && tile == 8U);

			// 128 producer threads copy 8 rows x 16 chunks = 128 chunks of K and 128 chunks of V.
			unsigned const row = ptid >> 4U;
			unsigned const chunk = ptid & 15U;
			unsigned const dst_off = static_cast<unsigned>(Df2KvSwizzle::offset(static_cast<int>(row), static_cast<int>(chunk)));

			if (is_block_tile) {
				Count const elem = (static_cast<Count>(row) * df2_kv_heads + kv_h) * df2_head_dim + static_cast<Count>(chunk) * 8U;
				auto const* const k_src = reinterpret_cast<prims::Chunk const*>(k_blk_global + elem);
				auto const* const v_src = reinterpret_cast<prims::Chunk const*>(v_blk_global + elem);
				prims::copy_async<prims::Prefetch::None>(k_dst.plus(dst_off), k_src, reused);
				prims::copy_async<prims::Prefetch::None>(v_dst.plus(dst_off), v_src, reused);
			} else {
				unsigned const logical_k = split_key_start + tile * 8U + row;
				// Hard window guard: out-of-window ring rows NEVER dereference global memory.
				if (logical_k < valid_ring) {
					unsigned const phys_slot = SlidingWindowRing::slot_of(ring_base + logical_k);
					Count const elem =
					    (static_cast<Count>(phys_slot) * df2_kv_heads + kv_h) * df2_head_dim + static_cast<Count>(chunk) * 8U;
					auto const* const k_src = reinterpret_cast<prims::Chunk const*>(kv_ring_k_layer + elem);
					auto const* const v_src = reinterpret_cast<prims::Chunk const*>(kv_ring_v_layer + elem);
					prims::copy_async<prims::Prefetch::Chunk256>(k_dst.plus(dst_off), k_src, once);
					prims::copy_async<prims::Prefetch::Chunk256>(v_dst.plus(dst_off), v_src, once);
				} else {
					prims::Chunk const zeros = {.word = {0U, 0U, 0U, 0U}};
					prims::store_shared(k_dst.plus(dst_off), zeros);
					prims::store_shared(v_dst.plus(dst_off), zeros);
				}
			}
			ring.filled_on_copies(cursor);
			cursor = cursor.next();
		}
		prims::wait_all_copies();
	} else {
		// 4 consumer warps own 16 query rows each (`crank * 16 .. crank * 16 + 15`), accumulating O in registers.
		unsigned const crank = Df2Consumers::rank(warp);
		unsigned const q_row_base = crank * 16U;
		unsigned const g = ln >> 2U;
		unsigned const t = ln & 3U;

		// 16 m16n8 output tiles cover `16 queries x 128 head_dim` (64 FP32 regs/lane, strictly unrolled by constant).
		prims::Accumulator o_acc[16]{};
#pragma unroll
		for (int d = 0; d < 16; ++d) {
			o_acc[d] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		}
		float row_max_top = neg_inf_score;
		float row_max_bot = neg_inf_score;
		float row_sum_top = 0.0F;
		float row_sum_bot = 0.0F;

		auto cursor = Df2AttnRing::Cursor::start();
		for (unsigned tile = 0U; tile < num_tiles; ++tile) {
			ring.await_filled(cursor, prims::block_backoff);
			prims::SharedAddress const k_base = prims::shared_address(smem.k_stage[cursor.stage]);
			prims::SharedAddress const v_base = prims::shared_address(smem.v_stage[cursor.stage]);
			bool const is_block_tile = (split == 0U && tile == 8U);

			// Compute S = Q[16, 128] @ K[8, 128]^T using 8 `mma.sync.m16n8k16` instructions (`ldmatrix_x4`).
			prims::Accumulator s_acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			for (unsigned d_step = 0U; d_step < 8U; ++d_step) {
				unsigned const m_q = ln >> 3U;
				unsigned const r_q = ln & 7U;
				unsigned const q_r = q_row_base + (m_q & 1U) * 8U + r_q;
				unsigned const q_c = d_step * 2U + (m_q >> 1U);
				unsigned const q_off = static_cast<unsigned>(Df2QSwizzle::offset(static_cast<int>(q_r), static_cast<int>(q_c)));
				prims::Matrices4 const q_m = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(q_base_addr.plus(q_off));
				prims::AFragment const q_frag = {.reg = {q_m.reg[0], q_m.reg[1], q_m.reg[2], q_m.reg[3]}};

				unsigned const k_r = ln & 7U;
				unsigned const k_c = d_step * 2U + ((ln >> 3U) & 1U);
				unsigned const k_off = static_cast<unsigned>(Df2KvSwizzle::offset(static_cast<int>(k_r), static_cast<int>(k_c)));
				prims::Matrices4 const k_m = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(k_base.plus(k_off));
				prims::BFragment const k_frag = {.reg = {k_m.reg[0], k_m.reg[1]}};

				prims::mma(s_acc, q_frag, k_frag);
			}

			// Apply attention scale + strict sliding-window and causal block masks.
			unsigned const tok_top = (q_row_base + g) & 7U;
			unsigned const tok_bot = (q_row_base + g + 8U) & 7U;
			unsigned const k_col0 = 2U * t;
			unsigned const k_col1 = 2U * t + 1U;

			auto const mask_score = [&](float raw, unsigned q_tok, unsigned k_col) -> float {
				if (is_block_tile) {
					if constexpr (Mask == BlockMask::Causal) {
						return k_col <= q_tok ? (raw * attn_scale) : neg_inf_score;
					} else {
						return raw * attn_scale;
					}
				}
				unsigned const logical_k = split_key_start + tile * 8U + k_col;
				return logical_k < valid_ring ? (raw * attn_scale) : neg_inf_score;
			};

			float const s0 = mask_score(s_acc.reg[0], tok_top, k_col0);
			float const s1 = mask_score(s_acc.reg[1], tok_top, k_col1);
			float const s2 = mask_score(s_acc.reg[2], tok_bot, k_col0);
			float const s3 = mask_score(s_acc.reg[3], tok_bot, k_col1);

			// Quad-group max across the 4 threads owning each query row's 8 keys.
			float m_top = s0 > s1 ? s0 : s1;
			float m_bot = s2 > s3 ? s2 : s3;
			float const m_top_p1 = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, m_top), 1U));
			float const m_bot_p1 = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, m_bot), 1U));
			m_top = m_top > m_top_p1 ? m_top : m_top_p1;
			m_bot = m_bot > m_bot_p1 ? m_bot : m_bot_p1;
			float const m_top_p2 = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, m_top), 2U));
			float const m_bot_p2 = __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, m_bot), 2U));
			m_top = m_top > m_top_p2 ? m_top : m_top_p2;
			m_bot = m_bot > m_bot_p2 ? m_bot : m_bot_p2;

			float const new_max_top = row_max_top > m_top ? row_max_top : m_top;
			float const new_max_bot = row_max_bot > m_bot ? row_max_bot : m_bot;
			float const alpha_top =
			    (row_max_top > neg_inf_score * 0.5F) ? prims::sfu::fast_exp(row_max_top - new_max_top) : 0.0F;
			float const alpha_bot =
			    (row_max_bot > neg_inf_score * 0.5F) ? prims::sfu::fast_exp(row_max_bot - new_max_bot) : 0.0F;

			// Rescale running O accumulators before adding P @ V.
#pragma unroll
			for (int d = 0; d < 16; ++d) {
				o_acc[d].reg[0] *= alpha_top;
				o_acc[d].reg[1] *= alpha_top;
				o_acc[d].reg[2] *= alpha_bot;
				o_acc[d].reg[3] *= alpha_bot;
			}

			float const p0 = (s0 > neg_inf_score * 0.5F) ? prims::sfu::fast_exp(s0 - new_max_top) : 0.0F;
			float const p1 = (s1 > neg_inf_score * 0.5F) ? prims::sfu::fast_exp(s1 - new_max_top) : 0.0F;
			float const p2 = (s2 > neg_inf_score * 0.5F) ? prims::sfu::fast_exp(s2 - new_max_bot) : 0.0F;
			float const p3 = (s3 > neg_inf_score * 0.5F) ? prims::sfu::fast_exp(s3 - new_max_bot) : 0.0F;

			float l_top = p0 + p1;
			float l_bot = p2 + p3;
			l_top += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, l_top), 1U));
			l_bot += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, l_bot), 1U));
			l_top += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, l_top), 2U));
			l_bot += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, l_bot), 2U));

			row_sum_top = row_sum_top * alpha_top + l_top;
			row_sum_bot = row_sum_bot * alpha_bot + l_bot;
			row_max_top = new_max_top;
			row_max_bot = new_max_bot;

			// Single BF16 `P` AFragment (8 valid keys in k 0..7, zeros in k 8..15) x transposed `V` via `mma.sync.m16n8k16`.
			prims::AFragment const p_frag = {
			    .reg = {prims::pack_bf16x2(p0, p1).bits, prims::pack_bf16x2(p2, p3).bits, 0U, 0U},
			};
#pragma unroll
			for (int d = 0; d < 16; ++d) {
				unsigned const v_r = ln & 7U;
				unsigned const v_off = static_cast<unsigned>(Df2KvSwizzle::offset(static_cast<int>(v_r), d));
				prims::Matrices4 const v_m = prims::ldmatrix_x4<prims::fragment::Transpose::Transposed>(v_base.plus(v_off));
				prims::BFragment const v_frag = {.reg = {v_m.reg[0], 0U}};
				prims::mma(o_acc[d], p_frag, v_frag);
			}

			ring.drained(cursor);
			cursor = cursor.next();
		}

		// Store this split's partial `O[16, 128]` and `(m, l)` into global Split-K workspace (`Eviction::Last`).
		unsigned const q_head_top = kv_h * static_cast<unsigned>(df2_gqa_group) + ((q_row_base + g) >> 3U);
		unsigned const tok_top = (q_row_base + g) & 7U;
		unsigned const q_head_bot = kv_h * static_cast<unsigned>(df2_gqa_group) + ((q_row_base + g + 8U) >> 3U);
		unsigned const tok_bot = (q_row_base + g + 8U) & 7U;
		Count const out_idx_top = (static_cast<Count>(split) * df2_block_size + tok_top) * df2_q_heads + q_head_top;
		Count const out_idx_bot = (static_cast<Count>(split) * df2_block_size + tok_bot) * df2_q_heads + q_head_bot;

		if (t == 0U) {
			split_lse[out_idx_top * 2U] = row_max_top;
			split_lse[out_idx_top * 2U + 1U] = row_sum_top;
			split_lse[out_idx_bot * 2U] = row_max_bot;
			split_lse[out_idx_bot * 2U + 1U] = row_sum_bot;
		}
#pragma unroll
		for (int d = 0; d < 16; ++d) {
			unsigned const col0 = static_cast<unsigned>(d) * 8U + 2U * t;
			split_out[out_idx_top * df2_head_dim + col0] = o_acc[d].reg[0];
			split_out[out_idx_top * df2_head_dim + col0 + 1U] = o_acc[d].reg[1];
			split_out[out_idx_bot * df2_head_dim + col0] = o_acc[d].reg[2];
			split_out[out_idx_bot * df2_head_dim + col0 + 1U] = o_acc[d].reg[3];
		}
	}
	prims::sync_block();
}

/** Deterministic fixed-order reduction of the 32 Split-K attention splits (`DET=1`, zero atomics). */
__attribute__((device, always_inline)) inline void df2_splitk_reduce_cta(float const* split_out, float const* split_lse,
                                                                         prims::Bf16* out_bf16, unsigned cta) {
	// 64 CTAs reduce all `8 tokens x 16 Q heads = 128` pairs (2 pairs per CTA, 128 threads/pair = 1 thread per head_dim).
	unsigned const tid = prims::thread_in_block();
	unsigned const pair_local = tid >> 7U;
	unsigned const dim = tid & 127U;
	unsigned const pair_global = cta * 2U + pair_local;
	unsigned const tok = pair_global >> 4U;
	unsigned const q_head = pair_global & 15U;

	float global_max = neg_inf_score;
	for (Count s = 0U; s < df2_split_k_splits; ++s) {
		Count const idx = (s * df2_block_size + tok) * df2_q_heads + q_head;
		float const m = split_lse[idx * 2U];
		global_max = m > global_max ? m : global_max;
	}

	float total_l = 0.0F;
	float total_o = 0.0F;
	for (Count s = 0U; s < df2_split_k_splits; ++s) {
		Count const idx = (s * df2_block_size + tok) * df2_q_heads + q_head;
		float const m = split_lse[idx * 2U];
		float const l = split_lse[idx * 2U + 1U];
		if (l > 0.0F) {
			float const scale = prims::sfu::fast_exp(m - global_max);
			total_l += l * scale;
			total_o += split_out[idx * df2_head_dim + dim] * scale;
		}
	}

	float const inv_l = total_l > 0.0F ? prims::sfu::rcp_approx(total_l) : 0.0F;
	out_bf16[(static_cast<Count>(tok) * df2_q_heads + q_head) * df2_head_dim + dim] = prims::round_to_bf16(total_o * inv_l);
	prims::sync_block();
}

/**
 * Target `mix` (`block_input`) tap fusion and W=2,048 sliding-window KV ring injection:
 * strictly enforces `TargetMixTap::source == AttnHyperConnectionMix`, BF16-only projections, and sliding-window
 * clamping so padded or out-of-window rows past 2,048 tokens never touch the ring.
 */
__attribute__((device, always_inline)) inline void hadal_dflash2_inject_taps_impl(Dflash2Params const& params) {
	static_assert(TargetMixTap::source == TapSource::AttnHyperConnectionMix, "DFlash2 taps are strictly attn_hyper_connection mix");
	static_assert(Dflash2Weights::body_format == Dflash2BodyFormat::Bf16Only, "DFlash2 tap and KV projections are strictly BF16");

	auto& smem = prims::shared_layout<df2_inject_budget, Dflash2InjectShared>();
	unsigned const cta = prims::block();
	unsigned const tid = prims::thread_in_block();
	unsigned long long epoch = params.epoch_base;

	unsigned const effective_count = SlidingWindowRing::inject_window_count(params.inject_count);
	if (effective_count == 0U) {
		return;
	}
	unsigned const src_offset = SlidingWindowRing::inject_window_start(params.inject_count);
	Dflash2Weights const* const w = params.weights;
	auto* const tap_proj = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.tap_proj_scratch);
	auto* const kv_ring_k = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.kv_ring_k);
	auto* const kv_ring_v = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.kv_ring_v);
	auto* const kv_ring_pos = workspace_ptr<unsigned>(params.workspace, df2_workspace.kv_ring_pos);
	auto* const cta_epochs = workspace_ptr<unsigned long long>(params.workspace, df2_workspace.cta_epochs);

	// Phase 1: Project concatenated [5 x 2048 = 10,240] target `mix` taps -> [2048] in blocks of 8 tokens.
	for (unsigned tok_base = 0U; tok_base < effective_count; tok_base += static_cast<unsigned>(df2_block_size)) {
		unsigned const remain = effective_count - tok_base;
		unsigned const valid_toks = remain < static_cast<unsigned>(df2_block_size) ? remain : static_cast<unsigned>(df2_block_size);
		prims::Bf16 const* const tap_src = params.target_taps.mix_hidden + static_cast<Count>(src_offset + tok_base) * df2_tap_dim;
		prims::Bf16* const tap_dst = tap_proj + static_cast<Count>(tok_base) * df2_hidden;
		df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_tap_dim), static_cast<unsigned>(df2_hidden)>(
		    w->tap_fc, tap_src, cta * 32U, tap_dst, valid_toks, smem.act_stage, smem.weight_stage, smem.acc_merge, smem.gemm_barriers);
	}
	cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	// Phase 2: RMSNorm each projected tap vector (`dflash.norm.weight`) distributed across the 64 CTAs.
	for (unsigned tok = cta; tok < effective_count; tok += df2_grid_blocks) {
		prims::Bf16* const row = tap_proj + static_cast<Count>(tok) * df2_hidden;
		rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(row, w->final_norm, row, smem.rms_partials);
	}
	cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	// Phase 3: Inject K and V into all 5 layers of the W=2,048 ring, strictly masking indices >= effective_count.
	// 64 CTAs handle 8 output rows each per KV projection (CTAs 0..7 cover K[256], CTAs 8..15 cover V[256], replicated per token).
	for (unsigned tok = cta; tok < effective_count; tok += df2_grid_blocks) {
		unsigned const abs_pos = params.inject_start_pos + src_offset + tok;
		unsigned const ring_slot = SlidingWindowRing::slot_of(params.ring_write_pos + src_offset + tok);
		prims::Bf16 const* const x_row = tap_proj + static_cast<Count>(tok) * df2_hidden;

		for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
			smem.tap_smem[idx] = x_row[idx];
		}
		prims::sync_block();

		if (tid == 0U) {
			kv_ring_pos[ring_slot] = abs_pos;
		}

		auto const once = prims::policy<prims::Eviction::First>();
		unsigned const warp = prims::warp_in_block();
		unsigned const ln = prims::lane();
		unsigned const g = ln >> 2U;
		unsigned const t = ln & 3U;

		for (unsigned layer = 0U; layer < static_cast<unsigned>(df2_layers); ++layer) {
			Dflash2LayerWeights const& lw = w->layers[layer];
			Count const layer_ring_offset =
			    (static_cast<Count>(layer) * df2_window + ring_slot) * df2_kv_heads * df2_head_dim;

			// 8 warps compute all 16 m16 row tiles (256 dims) of K and V via `Bf16Tile` + `mma.sync.m16n8k16`.
			for (unsigned proj = 0U; proj < 2U; ++proj) {
				prims::Chunk const* const w_mat = proj == 0U ? lw.k_proj : lw.v_proj;
				prims::Bf16* const dst = (proj == 0U ? kv_ring_k : kv_ring_v) + layer_ring_offset;

				for (unsigned rt_pass = 0U; rt_pass < 2U; ++rt_pass) {
					unsigned const rt = warp * 2U + rt_pass;
					prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
					for (unsigned ct = 0U; ct < static_cast<unsigned>(df2_hidden / 16U); ++ct) {
						prims::Chunk const wc = prims::load_constant(w_mat + (static_cast<Count>(rt) * 128U + ct) * 32U + ln, once);
						prims::AFragment const a_frag = prims::Bf16Tile::decode(wc).step[0];
						prims::BFragment b_frag = {.reg = {0U, 0U}};
						if (ln < 4U) {
							unsigned const k0 = ct * 16U + 2U * t;
							unsigned const k8 = k0 + 8U;
							b_frag.reg[0] = prims::pack(smem.tap_smem[k0], smem.tap_smem[k0 + 1U]).bits;
							b_frag.reg[1] = prims::pack(smem.tap_smem[k8], smem.tap_smem[k8 + 1U]).bits;
						}
						prims::mma(acc, a_frag, b_frag);
					}
					if (t == 0U) {
						smem.acc_merge[rt * 16U + g] = acc.reg[0];
						smem.acc_merge[rt * 16U + g + 8U] = acc.reg[2];
					}
				}
				prims::sync_block();

				// Apply full 128-dim RoPE to K before storing into the ring; V stores directly.
				if (proj == 0U) {
					if (tid < 128U) {
						unsigned const kv_h = tid >> 6U;
						unsigned const pair = tid & 63U;
						unsigned const base = kv_h * static_cast<unsigned>(df2_head_dim);
						prims::rope::Rotation const rot = df2_rope::rotation(abs_pos, pair);
						prims::rope::RotatedPair const turned =
						    prims::rope::apply_pair(smem.acc_merge[base + pair], smem.acc_merge[base + pair + 64U], rot);
						dst[base + pair] = prims::round_to_bf16(turned.lo);
						dst[base + pair + 64U] = prims::round_to_bf16(turned.hi);
					}
				} else {
					dst[tid] = prims::round_to_bf16(smem.acc_merge[tid]);
				}
				prims::sync_block();
			}
		}
	}
}

/**
 * RadixArk/Qwen4-35B-A3B-Dflash2 5-layer BF16 forward pass for block_size = 8 (`[anchor + 7 <|MASK|>]`),
 * full-248K screened/FP8 draft `lm_head` with optional grammar draft-masking, NVLink4 top-16 merge, and
 * Rank-256 Conditional Markov Selector Walk storing exact `q_i` distributions for lossless rejection sampling.
 */
__attribute__((device, always_inline)) inline void hadal_dflash2_draft_block8_impl(Dflash2Params const& params) {
	static_assert(Dflash2Weights::body_format == Dflash2BodyFormat::Bf16Only, "DFlash2 5-layer body is strictly BF16");

	auto& smem = prims::shared_layout<df2_draft_budget, Dflash2DraftShared>();
	unsigned const cta = prims::block();
	unsigned const tid = prims::thread_in_block();
	unsigned const warp = prims::warp_in_block();
	unsigned const ln = prims::lane();
	unsigned long long epoch = params.epoch_base;

	Dflash2Weights const* const w = params.weights;
	auto* const kv_ring_k = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.kv_ring_k);
	auto* const kv_ring_v = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.kv_ring_v);
	auto* const block_hidden = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.block_hidden);
	auto* const block_norm = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.block_norm);
	auto* const block_delta = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.block_delta);
	auto* const block_q = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.block_q);
	auto* const block_k = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.block_k);
	auto* const block_v = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.block_v);
	auto* const split_out = workspace_ptr<float>(params.workspace, df2_workspace.attn_split_out);
	auto* const split_lse = workspace_ptr<float>(params.workspace, df2_workspace.attn_split_lse);
	auto* const block_sub_out = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.block_sub_out);
	auto* const mlp_gate_up = workspace_ptr<prims::Bf16>(params.workspace, df2_workspace.mlp_gate_up);
	auto* const screen_approx = workspace_ptr<float>(params.workspace, df2_workspace.screen_approx);
	auto* const screen_upper = workspace_ptr<float>(params.workspace, df2_workspace.screen_upper);
	auto* const cta_top16 = workspace_ptr<DraftCandidate>(params.workspace, df2_workspace.cta_top16);
	auto* const local_top16 = workspace_ptr<DraftCandidate>(params.workspace, df2_workspace.local_top16);
	auto* const peer_top16 = workspace_ptr<DraftCandidate>(params.workspace, df2_workspace.peer_top16);
	auto* const global_top16 = workspace_ptr<DraftCandidate>(params.workspace, df2_workspace.global_top16);
	auto* const selector_g = workspace_ptr<float>(params.workspace, df2_workspace.selector_g);
	auto* const distributions = workspace_ptr<DraftSlotDistribution>(params.workspace, df2_workspace.distributions);
	auto* const proposed_tokens = workspace_ptr<unsigned>(params.workspace, df2_workspace.proposed_tokens);
	auto* const cta_epochs = workspace_ptr<unsigned long long>(params.workspace, df2_workspace.cta_epochs);

	unsigned const draft_k =
	    params.draft_k == 0U ? 1U : (params.draft_k > static_cast<unsigned>(df2_mask_slots) ? static_cast<unsigned>(df2_mask_slots) : params.draft_k);
	unsigned const valid_ring = SlidingWindowRing::valid_len(params.ring_len);
	unsigned const ring_base = SlidingWindowRing::slot_of(params.ring_write_pos - valid_ring);

	// Step 1: Assemble block_size = 8 embeddings (`[anchor, <|MASK|> x 7]`).
	if (cta < static_cast<unsigned>(df2_block_size)) {
		unsigned const tok_id = cta == 0U ? params.anchor_token : df2_mask_token;
		prims::Bf16 const* const emb = w->embed_tokens + static_cast<Count>(tok_id) * df2_hidden;
		prims::Bf16* const dst = block_hidden + static_cast<Count>(cta) * df2_hidden;
		auto const once = prims::policy<prims::Eviction::First>();
		auto const reused = prims::policy<prims::Eviction::Last>();
		/* SAFETY: each 2,048-BF16 row is 256 16-byte chunks, aligned to 128 bytes. */
		auto const* const src_c = reinterpret_cast<prims::Chunk const*>(emb);
		auto* const dst_c = reinterpret_cast<prims::Chunk*>(dst);
		prims::store(dst_c + tid, prims::load_constant(src_c + tid, once), reused);
	}
	cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	// Step 2: 5-layer strictly-BF16 DFlash2 trunk.
	for (unsigned layer = 0U; layer < static_cast<unsigned>(df2_layers); ++layer) {
		Dflash2LayerWeights const& lw = w->layers[layer];

		// 2A. Input RMSNorm (CTAs 0..7 each norm one block token).
		if (cta < static_cast<unsigned>(df2_block_size)) {
			rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(
			    block_hidden + static_cast<Count>(cta) * df2_hidden, lw.input_layernorm,
			    block_norm + static_cast<Count>(cta) * df2_hidden, smem.rms_partials);
		}
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2B. Dynamic conv gate `delta = W_delta_attn @ X_norm` (reused on both input & output sides).
		df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_hidden)>(
		    lw.attn_delta_proj, block_norm, cta * 32U, block_delta, static_cast<unsigned>(df2_block_size), smem.act_stage,
		    smem.weight_stage, smem.acc_merge, smem.gemm_barriers);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2C. Input-side 2-tap dynamic grouped causal conv -> `block_sub_out` (staging for QKV).
		df2_grouped_conv2_cta<ConvSide::Input>(block_norm, block_delta, block_sub_out, block_hidden, cta);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2D. Q, K_blk, V_blk projections (strictly BF16 `Bf16Tile`).
		df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_hidden)>(
		    lw.q_proj, block_sub_out, cta * 32U, block_q, static_cast<unsigned>(df2_block_size), smem.act_stage, smem.weight_stage,
		    smem.acc_merge, smem.gemm_barriers);
		if (cta < 8U) {
			df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_kv_dim)>(
			    lw.k_proj, block_sub_out, cta * 32U, block_k, static_cast<unsigned>(df2_block_size), smem.act_stage, smem.weight_stage,
			    smem.acc_merge, smem.gemm_barriers);
		} else if (cta < 16U) {
			df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_kv_dim)>(
			    lw.v_proj, block_sub_out, (cta - 8U) * 32U, block_v, static_cast<unsigned>(df2_block_size), smem.act_stage,
			    smem.weight_stage, smem.acc_merge, smem.gemm_barriers);
		}
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2E. Apply full 128-dim RoPE (`theta = 1e7`) at positions `anchor_pos + 0..7` to Q and K_blk.
		if (cta < static_cast<unsigned>(df2_block_size)) {
			unsigned const tok = cta;
			unsigned const abs_pos = params.anchor_pos + tok;
			// 16 Q heads x 64 pairs = 1,024 pairs -> 4 pairs per thread.
			for (unsigned idx = tid; idx < static_cast<unsigned>(df2_q_heads) * df2_rope::pairs; idx += 256U) {
				unsigned const h = idx >> 6U;
				unsigned const pair = idx & 63U;
				Count const base = (static_cast<Count>(tok) * df2_q_heads + h) * df2_head_dim;
				prims::rope::Rotation const rot = df2_rope::rotation(abs_pos, pair);
				prims::rope::RotatedPair const turned =
				    prims::rope::apply_pair(prims::widen(block_q[base + pair]), prims::widen(block_q[base + pair + 64U]), rot);
				block_q[base + pair] = prims::round_to_bf16(turned.lo);
				block_q[base + pair + 64U] = prims::round_to_bf16(turned.hi);
			}
			// 2 KV heads x 64 pairs = 128 pairs.
			if (tid < static_cast<unsigned>(df2_kv_heads) * df2_rope::pairs) {
				unsigned const kv_h = tid >> 6U;
				unsigned const pair = tid & 63U;
				Count const base = (static_cast<Count>(tok) * df2_kv_heads + kv_h) * df2_head_dim;
				prims::rope::Rotation const rot = df2_rope::rotation(abs_pos, pair);
				prims::rope::RotatedPair const turned =
				    prims::rope::apply_pair(prims::widen(block_k[base + pair]), prims::widen(block_k[base + pair + 64U]), rot);
				block_k[base + pair] = prims::round_to_bf16(turned.lo);
				block_k[base + pair + 64U] = prims::round_to_bf16(turned.hi);
			}
		}
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2F. SM86 Tensor-Core Split-K Block Attention across W=2,048 sliding-window ring + 8 block keys.
		Count const ring_layer_off = static_cast<Count>(layer) * df2_window * df2_kv_heads * df2_head_dim;
		df2_splitk_block_attention<BlockMask::Causal>(smem, block_q, block_k, block_v, kv_ring_k + ring_layer_off,
		                                              kv_ring_v + ring_layer_off, split_out, split_lse, valid_ring, ring_base, cta);
		++epoch;
		cluster_publish(cta_epochs, cta, epoch);
		// Point-to-point cluster wait: each CTA waits only for the 32 splits of its KV head.
		cluster_await<32U>(cta_epochs, (cta & 32U), epoch);
		df2_splitk_reduce_cta(split_out, split_lse, block_sub_out, cta);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2G. Attention O-projection -> output-side 2-tap grouped conv (reusing `block_delta`) + residual add.
		df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_hidden)>(
		    lw.o_proj, block_sub_out, cta * 32U, block_norm, static_cast<unsigned>(df2_block_size), smem.act_stage, smem.weight_stage,
		    smem.acc_merge, smem.gemm_barriers);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		df2_grouped_conv2_cta<ConvSide::Output>(block_norm, block_delta, block_hidden, block_hidden, cta);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2H. Post-attention RMSNorm + MLP dynamic conv gate `delta = W_delta_mlp @ X_norm`.
		if (cta < static_cast<unsigned>(df2_block_size)) {
			rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(
			    block_hidden + static_cast<Count>(cta) * df2_hidden, lw.post_attention_layernorm,
			    block_norm + static_cast<Count>(cta) * df2_hidden, smem.rms_partials);
		}
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_hidden)>(
		    lw.mlp_delta_proj, block_norm, cta * 32U, block_delta, static_cast<unsigned>(df2_block_size), smem.act_stage,
		    smem.weight_stage, smem.acc_merge, smem.gemm_barriers);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		df2_grouped_conv2_cta<ConvSide::Input>(block_norm, block_delta, block_sub_out, block_hidden, cta);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2I. Strictly-BF16 SwiGLU MLP (`inter = 6,144` = 64 CTAs x 96 rows = 3 passes of 32 rows/CTA).
		for (unsigned slice = 0U; slice < 3U; ++slice) {
			unsigned const row_base = (cta * 3U + slice) * 32U;
			// Gate projection -> temporarily stored in `mlp_gate_up[tok, row_base..+32]`.
			df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_inter)>(
			    lw.mlp_gate_proj, block_sub_out, row_base, mlp_gate_up, static_cast<unsigned>(df2_block_size), smem.act_stage,
			    smem.weight_stage, smem.acc_merge, smem.gemm_barriers);
			// Save gate tile into `smem.p_tile` (`8 * 32 = 256` floats) so Up projection can fuse SwiGLU in place.
			unsigned const g_tok = tid >> 5U;
			unsigned const g_col = tid & 31U;
			smem.p_tile[tid] = prims::widen(mlp_gate_up[static_cast<Count>(g_tok) * df2_inter + row_base + g_col]);
			prims::sync_block();

			df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_hidden), static_cast<unsigned>(df2_inter)>(
			    lw.mlp_up_proj, block_sub_out, row_base, mlp_gate_up, static_cast<unsigned>(df2_block_size), smem.act_stage,
			    smem.weight_stage, smem.acc_merge, smem.gemm_barriers);
			float const gate_v = smem.p_tile[tid];
			float const up_v = prims::widen(mlp_gate_up[static_cast<Count>(g_tok) * df2_inter + row_base + g_col]);
			mlp_gate_up[static_cast<Count>(g_tok) * df2_inter + row_base + g_col] =
			    prims::round_to_bf16(prims::sfu::fast_silu(gate_v) * up_v);
			prims::sync_block();
		}
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		// 2J. MLP Down projection (`2048 x 6144`, strictly BF16) + output-side 2-tap conv (reusing `block_delta`) + residual.
		df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_inter), static_cast<unsigned>(df2_hidden)>(
		    lw.mlp_down_proj, mlp_gate_up, cta * 32U, block_norm, static_cast<unsigned>(df2_block_size), smem.act_stage,
		    smem.weight_stage, smem.acc_merge, smem.gemm_barriers);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

		df2_grouped_conv2_cta<ConvSide::Output>(block_norm, block_delta, block_hidden, block_hidden, cta);
		cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);
	}

	// Step 3: Final DFlash2 RMSNorm on mask slots 0..draft_k-1 (block positions 1..draft_k).
	if (cta < draft_k) {
		unsigned const blk_pos = cta + 1U;
		rmsnorm_one_plus_w_256<static_cast<unsigned>(df2_hidden)>(
		    block_hidden + static_cast<Count>(blk_pos) * df2_hidden, w->final_norm,
		    block_norm + static_cast<Count>(blk_pos) * df2_hidden, smem.rms_partials);
	}
	cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	// Step 4: Full-248K Screened Exact / FP8 Draft `lm_head` + Optional Grammar Draft-Masking across all mask slots.
	for (unsigned slot = 0U; slot < draft_k; ++slot) {
		prims::Bf16 const* const h_slot = block_norm + static_cast<Count>(slot + 1U) * df2_hidden;
		for (unsigned idx = tid; idx < static_cast<unsigned>(df2_hidden); idx += 256U) {
			smem.act_vec[idx] = h_slot[idx];
		}
		prims::sync_block();

		unsigned const* const slot_mask =
		    params.grammar_mask == nullptr ? nullptr : (params.grammar_mask + static_cast<Count>(slot) * vocab_mask_words_32);
		DraftCandidate* const slot_cta_top = cta_top16 + static_cast<Count>(slot) * 64U * df2_sel_topk;

		if (params.head_format == DraftHeadFormat::ScreenedExactBf16) {
			screened_lm_head_cta<static_cast<unsigned>(df2_sel_topk)>(
			    w->screened_head, smem.act_vec, slot_mask, screen_approx + static_cast<Count>(slot) * vocab_per_card,
			    screen_upper + static_cast<Count>(slot) * vocab_per_card, slot_cta_top, smem.top_buf, smem.rms_partials, cta);
		} else {
			fp8_lm_head_cta<static_cast<unsigned>(df2_sel_topk)>(
			    w->fp8_head, smem.act_vec, slot_mask, slot_cta_top, smem.top_buf, smem.rms_partials, cta);
		}
	}
	cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	// Step 5: Compute selector hidden projections `g_i = W_hidden @ h_i` (`[7, 256]`) concurrently with top-16 merge.
	if (cta < 16U) {
		// 16 CTAs x 16 rows = 256 rank dims across all 7 mask slots using `Bf16Tile` + `mma.sync.m16n8k16`.
		auto const once = prims::policy<prims::Eviction::First>();
		unsigned const rt = cta;
		if (warp == 0U) {
			prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			unsigned const g = ln >> 2U;
			unsigned const t = ln & 3U;
			for (unsigned ct = 0U; ct < static_cast<unsigned>(df2_hidden / 16U); ++ct) {
				prims::Chunk const wc = prims::load_constant(w->selector_hidden_proj + (static_cast<Count>(rt) * 128U + ct) * 32U + ln, once);
				prims::AFragment const a_frag = prims::Bf16Tile::decode(wc).step[0];
				unsigned const slot_n = g;
				prims::BFragment b_frag = {.reg = {0U, 0U}};
				if (slot_n < draft_k) {
					prims::Bf16 const* const h_n = block_norm + static_cast<Count>(slot_n + 1U) * df2_hidden;
					unsigned const k0 = ct * 16U + 2U * t;
					unsigned const k8 = k0 + 8U;
					b_frag.reg[0] = prims::pack(h_n[k0], h_n[k0 + 1U]).bits;
					b_frag.reg[1] = prims::pack(h_n[k8], h_n[k8 + 1U]).bits;
				}
				prims::mma(acc, a_frag, b_frag);
			}
			unsigned const r_top = rt * 16U + g;
			unsigned const r_bot = r_top + 8U;
			if (2U * t < draft_k) {
				selector_g[static_cast<Count>(2U * t) * df2_sel_rank + r_top] = acc.reg[0];
				selector_g[static_cast<Count>(2U * t) * df2_sel_rank + r_bot] = acc.reg[2];
			}
			if (2U * t + 1U < draft_k) {
				selector_g[static_cast<Count>(2U * t + 1U) * df2_sel_rank + r_top] = acc.reg[1];
				selector_g[static_cast<Count>(2U * t + 1U) * df2_sel_rank + r_bot] = acc.reg[3];
			}
		}
	}
	cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	// Step 6: CTA 0 reduces card-local top-16 across 64 CTAs, exchanges 896 B over NVLink4, and runs the
	// Rank-256 Conditional Markov Selector Walk (`i = 0..draft_k-1` left-to-right).
	if (cta == 0U) {
		// 6A. Merge 64 CTA top-16 lists into `local_top16[7][16]` (warps 0..6 each merge one slot).
		if (warp < draft_k && ln == 0U) {
			unsigned const slot = warp;
			DraftCandidate* const dst = local_top16 + static_cast<Count>(slot) * df2_sel_topk;
			for (unsigned i = 0U; i < static_cast<unsigned>(df2_sel_topk); ++i) {
				dst[i] = {.score = neg_inf_score, .token_id = 0xffffffffU};
			}
			DraftCandidate const* const src_base = cta_top16 + static_cast<Count>(slot) * 64U * df2_sel_topk;
			for (unsigned c = 0U; c < 64U; ++c) {
				for (unsigned i = 0U; i < static_cast<unsigned>(df2_sel_topk); ++i) {
					insert_topk_sorted<static_cast<unsigned>(df2_sel_topk)>(dst, src_base[c * static_cast<unsigned>(df2_sel_topk) + i]);
				}
			}
		}
		prims::sync_block();

		// 6B. Parallel 56-thread one-sided NVLink4 push of `7 * 16 * 8 = 896` bytes (`PeerTilePush<896U>`) and global top-16 merge.
		if (params.peer_top16_inbox != nullptr && params.peer_sentinel != nullptr && params.local_sentinel != nullptr) {
			/* SAFETY: `local_top16` and `peer_top16` are 128-byte aligned and hold 896 bytes (56 chunks). */
			auto* const local_chunks = reinterpret_cast<prims::Chunk*>(local_top16);
			prims::nvlink::PeerTilePush<896U> const pusher = {
			    .local_tile = local_chunks,
			    .peer_tile = params.peer_top16_inbox,
			    .peer_flag = params.peer_sentinel,
			};
			if (tid < prims::nvlink::PeerTilePush<896U>::chunks) {
				auto const reused = prims::policy<prims::Eviction::Last>();
				pusher.store_chunk(tid, local_chunks[tid], reused);
			}
			prims::sync_block();
			if (tid == 0U) {
				pusher.publish(params.nvlink_generation);
				prims::nvlink::poll_local_sentinel(params.local_sentinel, params.nvlink_generation);
				for (unsigned slot = 0U; slot < draft_k; ++slot) {
					merge_sorted_topk<static_cast<unsigned>(df2_sel_topk)>(
					    global_top16 + static_cast<Count>(slot) * df2_sel_topk,
					    local_top16 + static_cast<Count>(slot) * df2_sel_topk,
					    peer_top16 + static_cast<Count>(slot) * df2_sel_topk);
				}
			}
		} else if (tid == 0U) {
			for (unsigned i = 0U; i < draft_k * static_cast<unsigned>(df2_sel_topk); ++i) {
				global_top16[i] = local_top16[i];
			}
		}
		prims::sync_block();

		// 6C. Rank-256 Conditional Markov Selector Walk (`i = 0 .. draft_k - 1` left-to-right):
		//     E_i[c] = u_i[c] + sum_{r=0..255} W_pred[prev_tok, r] * g_i[r] * W_succ[C_i[c], r].
		unsigned prev_tok = params.anchor_token;
		for (unsigned slot = 0U; slot < draft_k; ++slot) {
			DraftCandidate const* const cands = global_top16 + static_cast<Count>(slot) * df2_sel_topk;
			float const* const g_vec = selector_g + static_cast<Count>(slot) * df2_sel_rank;
			prims::Bf16 const* const pred_row = w->selector_pred_embed + static_cast<Count>(prev_tok) * df2_sel_rank;

			// 8 warps compute 2 candidates each (`c = warp` and `c = warp + 8`) in parallel across all 256 rank dims.
#pragma unroll
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const c_idx = warp + pass * 8U;
				DraftCandidate const cand = cands[c_idx];
				float energy = neg_inf_score;
				if (cand.token_id < static_cast<unsigned>(sampled_vocab)) {
					prims::Bf16 const* const succ_row = w->selector_succ_embed + static_cast<Count>(cand.token_id) * df2_sel_rank;
					float partial = 0.0F;
#pragma unroll
					for (unsigned step = 0U; step < 8U; ++step) {
						unsigned const r = ln + step * 32U;
						partial += prims::widen(pred_row[r]) * g_vec[r] * prims::widen(succ_row[r]);
					}
					energy = cand.score + prims::warp_sum(partial);
				}
				if (ln == 0U) {
					smem.markov_E[c_idx] = energy;
				}
			}
			prims::sync_block();

			// Thread 0 executes exact Greedy argmax or Philox stochastic sampling and records exact `q_i`.
			if (tid == 0U) {
				DraftSlotDistribution& dist = distributions[slot];
				for (unsigned c = 0U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
					dist.unary[c] = cands[c];
					dist.markov_energy[c] = smem.markov_E[c];
				}

				unsigned chosen_idx = 0U;
				if (params.sampling_mode == DraftSamplingMode::Greedy) {
					float best_e = smem.markov_E[0];
					unsigned best_tok = cands[0].token_id;
					for (unsigned c = 1U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
						float const ec = smem.markov_E[c];
						unsigned const tc = cands[c].token_id;
						if (ec > best_e || (ec == best_e && tc < best_tok)) {
							best_e = ec;
							best_tok = tc;
							chosen_idx = c;
						}
					}
					for (unsigned c = 0U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
						dist.prob_q[c] = c == chosen_idx ? 1.0F : 0.0F;
					}
					dist.chosen_index = chosen_idx;
					dist.chosen_token = best_tok;
					dist.chosen_prob_q = 1.0F;
					dist.total_mass = 1.0F;
				} else {
					float max_e = smem.markov_E[0];
					for (unsigned c = 1U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
						max_e = smem.markov_E[c] > max_e ? smem.markov_E[c] : max_e;
					}
					double const inv_t = 1.0 / static_cast<double>(params.temperature);
					double total_z = 0.0;
					for (unsigned c = 0U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
						double const wc = cands[c].token_id < static_cast<unsigned>(sampled_vocab)
						                      ? sampling::exp_nonpositive(static_cast<double>(smem.markov_E[c] - max_e) * inv_t)
						                      : 0.0;
						smem.markov_w[c] = wc;
						total_z += wc;
					}
					double const u_draw = sampling::uniform(sampling::Key{
					    .seed = params.seed,
					    .request = params.request_id,
					    .position = params.anchor_pos + 1U + slot,
					    .step = slot,
					    .purpose = sampling::Purpose::Draft,
					});
					double const target = u_draw * total_z;
					double cumulative = smem.markov_w[0];
					chosen_idx = 0U;
					while (chosen_idx + 1U < static_cast<unsigned>(df2_sel_topk) && !(target < cumulative)) {
						++chosen_idx;
						cumulative += smem.markov_w[chosen_idx];
					}
					for (unsigned c = 0U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
						dist.prob_q[c] = static_cast<float>(smem.markov_w[c] / total_z);
					}
					dist.chosen_index = chosen_idx;
					dist.chosen_token = cands[chosen_idx].token_id;
					dist.chosen_prob_q = dist.prob_q[chosen_idx];
					dist.total_mass = static_cast<float>(total_z);
				}

				proposed_tokens[slot] = dist.chosen_token;
				smem.rms_partials[0] = __builtin_bit_cast(float, dist.chosen_token);
			}
			prims::sync_block();
			prev_tok = __builtin_bit_cast(unsigned, smem.rms_partials[0]);
		}

		if (tid == 0U) {
			proposed_tokens[df2_mask_slots] = draft_k;
		}
	}
}

}
