// SPDX-License-Identifier: AGPL-3.0-only
//
// RadixArk/Qwen4-35B-A3B-Dflash2 sm_86 PTX 9.3 device implementation:
// Target `mix` tap fusion -> W=2,048 sliding-window KV ring, strictly BF16 5-layer body (`Dflash2BodyDecoder`),
// exact 2-tap `GroupedDynamicCausalConv`, Split-K Block Attention, screened exact 248K `lm_head`, and Rank-256 Markov walk.
#pragma once

#include "prims/nvlink.h"
#include "prims/sfu.h"
#include "prims/stage_ring.h"
#include "qwen4/common.h"
#include "qwen4/lm_head.h"
#include "qwen4/mma_gemm.h"
#include "qwen4/moe_ops.h"
#include "qwen4/norm_rope.h"
#include "qwen4_draft/layout.h"

namespace engine::device::qwen4_draft {

template<class Decoder>
concept Dflash2BodyDecoder = prims::WeightTileDecoder<Decoder> && (Decoder::bits_per_element == 16);
static_assert(Dflash2BodyDecoder<prims::Bf16Tile> && !Dflash2BodyDecoder<prims::Int8PerChanTile> &&
              !Dflash2BodyDecoder<prims::NvFp4Tile> && !Dflash2BodyDecoder<prims::Fp8E4m3Tile>);

enum class ConvSide : unsigned char { Input = 0, Output = 1 };
enum class TapInputMode : unsigned char { Contiguous = 0, SplitTap = 1 };
enum class Df2Epilogue : unsigned char { StoreGlobal = 0, StoreSmemGate = 1, FusedSwigluToGlobal = 2 };

struct TapSlice {
	unsigned stride_rows, tok_offset;
};

using Df2ActSwizzle = prims::fragment::XorSwizzle<128, 8>;
using Df2QSwizzle = prims::fragment::XorSwizzle<256, 64>;
using Df2KvSwizzle = prims::fragment::XorSwizzle<256, 8>;
static_assert(prims::fragment::conflict_free<Df2ActSwizzle>() && prims::fragment::conflict_free<Df2QSwizzle>() &&
              prims::fragment::conflict_free<Df2KvSwizzle>());

using Df2Producers = prims::Warps<0, 4>;
using Df2Consumers = prims::Warps<4, 4>;
static_assert(prims::tiles<Df2Producers, Df2Consumers>(df2_draft_budget) && prims::tiles<Df2Producers, Df2Consumers>(df2_inject_budget));

using Df2GemmRing = prims::StageRing<3, static_cast<unsigned>(Df2Producers::threads), static_cast<unsigned>(Df2Consumers::count)>;
using Df2AttnRing = prims::StageRing<2, static_cast<unsigned>(Df2Producers::threads), static_cast<unsigned>(Df2Consumers::count)>;
using Df2ConsumerBarrier = prims::NamedBarrier<1, 4>;

struct alignas(128) Dflash2InjectShared {
	unsigned char weight_stage[3][4096];
	unsigned char act_stage[3][Df2ActSwizzle::bytes];
	prims::Bf16 tap_smem[model::hidden];
	float acc_merge[32 * 8], rms_partials[16];
	Df2GemmRing::Storage gemm_barriers;
};

struct alignas(128) Dflash2DraftShared {
	unsigned char q_tile[Df2QSwizzle::bytes];
	unsigned char weight_stage[3][4096];
	unsigned char k_stage[2][Df2KvSwizzle::bytes], v_stage[2][Df2KvSwizzle::bytes];
	prims::Bf16 act_vec[model::hidden];
	unsigned char act_stage[3][Df2ActSwizzle::bytes];
	float acc_merge[32 * 8], markov_E[df2_sel_topk], rms_partials[16];
	DraftCandidate top_buf[64];
	double markov_w[df2_sel_topk];
	Df2GemmRing::Storage gemm_barriers;
	Df2AttnRing::Storage attn_barriers;
};

struct Dflash2InjectSchedule {
	static constexpr prims::Budget budget = df2_inject_budget;
	static constexpr int smem_bytes = static_cast<int>(sizeof(Dflash2InjectShared));
	static constexpr int named_barriers_used = 1;
	static constexpr int stages = 3;
	using Producers = Df2Producers;
	using Consumers = Df2Consumers;
	using ActSwizzle = Df2ActSwizzle;
};
struct Dflash2DraftSchedule {
	static constexpr prims::Budget budget = df2_draft_budget;
	static constexpr int smem_bytes = static_cast<int>(sizeof(Dflash2DraftShared));
	static constexpr int named_barriers_used = 1;
	static constexpr int stages = 3;
	using Producers = Df2Producers;
	using Consumers = Df2Consumers;
	using ActSwizzle = Df2ActSwizzle;
};
static_assert(prims::WarpSpecializedSchedule<Dflash2InjectSchedule> && prims::WarpSpecializedSchedule<Dflash2DraftSchedule>);

#if defined(__CUDA_ARCH__)

/** Warp-specialized strictly-BF16 block-8 GEMM (`[32 rows, K] @ [K, 8] -> [32, 8]`) over hoisted linear `Df2GemmRing` cursors. */
template<Dflash2BodyDecoder Decoder, unsigned KDim, unsigned OutStride, TapInputMode InputMode, Df2Epilogue Epilogue>
__attribute__((device, always_inline)) inline void
df2_bf16_gemm_block8_32rows(prims::Chunk const* weight_base, prims::Bf16 const* act_in, unsigned row_base, prims::Bf16* out_bf16,
                            prims::Bf16* gate_smem, unsigned valid_tokens, unsigned char (&act_stage)[3][Df2ActSwizzle::bytes],
                            unsigned char (&weight_stage)[3][4096], float* acc_merge, Df2GemmRing ring, Df2GemmRing::Producer& pcur,
                            Df2GemmRing::Consumer& ccur, TapSlice tap_slice) {
	static_assert(KDim % 64U == 0U);
	constexpr unsigned k_stages = KDim / 64U;
	unsigned const warp = prims::warp_in_block(), ln = prims::lane();
	if (Df2Producers::holds(warp)) {
		unsigned const ptid = Df2Producers::rank(warp) * 32U + ln;
		auto const [once, reused] = qwen4::policies();
		for (unsigned ks = 0U; ks < k_stages; ++ks) {
			auto wt = ring.acquire_write(prims::move(pcur), prims::block_backoff);
			prims::SharedAddress const w_dst = prims::shared_address(weight_stage[wt.stage()]);
			prims::SharedAddress const a_dst = prims::shared_address(act_stage[wt.stage()]);
#pragma unroll
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const cid = ptid + pass * 128U;
				prims::copy_async<prims::Prefetch::Chunk256>(
				    w_dst.plus(cid * 16U),
				    weight_base + prims::tile::chunk_index<Decoder>((row_base >> 4U) + (cid >> 7U), ks * 4U + ((cid >> 5U) & 3U), cid & 31U, KDim),
				    once);
			}
			if (ptid < 64U) {
				unsigned const tok = ptid >> 3U, kc = ptid & 7U;
				unsigned const dst_off = static_cast<unsigned>(Df2ActSwizzle::offset(static_cast<int>(tok), static_cast<int>(kc)));
				if (tok < valid_tokens) {
					Count const a_idx = InputMode == TapInputMode::SplitTap
					                        ? ((static_cast<Count>(ks >> 5U) * tap_slice.stride_rows + (tap_slice.tok_offset + tok)) *
					                               model::hidden +
					                           static_cast<Count>(ks & 31U) * 64U + static_cast<Count>(kc) * 8U)
					                        : (static_cast<Count>(tok) * KDim + static_cast<Count>(ks) * 64U + static_cast<Count>(kc) * 8U);
					prims::copy_async<prims::Prefetch::None>(a_dst.plus(dst_off), aligned_ptr<prims::Chunk>(act_in + a_idx), reused);
				} else {
					prims::store_shared(a_dst.plus(dst_off), prims::Chunk{.word = {0U, 0U, 0U, 0U}});
				}
			}
			pcur = ring.commit_filled(prims::move(wt));
		}
	} else {
		unsigned const crank = Df2Consumers::rank(warp), rt_local = crank >> 1U, k_half = crank & 1U;
		prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		for (unsigned ks = 0U; ks < k_stages; ++ks) {
			auto rt = ring.acquire_read(prims::move(ccur), prims::block_backoff);
			prims::SharedAddress const w_base = prims::shared_address(weight_stage[rt.stage()]);
			prims::SharedAddress const a_base = prims::shared_address(act_stage[rt.stage()]);
			unsigned const a_off =
			    static_cast<unsigned>(Df2ActSwizzle::offset(static_cast<int>(ln & 7U), static_cast<int>(k_half * 4U + (ln >> 3U))));
			prims::Matrices4 const b_mats = prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(a_base.plus(a_off));
			prims::double_buffered<2>(
			    [&] __attribute__((always_inline)) (int step) -> prims::AFragment {
				    return Decoder::decode(
				               prims::load_shared(w_base.plus(((rt_local * 4U + k_half * 2U + static_cast<unsigned>(step)) * 32U + ln) * 16U)))
				        .step[0];
			    },
			    [&] __attribute__((always_inline)) (int step, prims::AFragment const& af) {
				    prims::mma(acc, af,
				               step == 0 ? prims::BFragment{.reg = {b_mats.reg[0], b_mats.reg[1]}}
				                         : prims::BFragment{.reg = {b_mats.reg[2], b_mats.reg[3]}});
			    });
			ccur = ring.release_drained_warp(prims::move(rt), ln);
		}
		unsigned const g = ln >> 2U, t = ln & 3U, m_top = (rt_local * 16U + g) * 8U + 2U * t, m_bot = m_top + 64U;
		if (k_half == 0U) {
			acc_merge[m_top] = acc.reg[0]; acc_merge[m_top + 1U] = acc.reg[1];
			acc_merge[m_bot] = acc.reg[2]; acc_merge[m_bot + 1U] = acc.reg[3];
		}
		Df2ConsumerBarrier::sync();
		if (k_half == 1U) {
			unsigned const loc_top = rt_local * 16U + g, loc_bot = loc_top + 8U;
			unsigned const r_top = row_base + loc_top, r_bot = row_base + loc_bot;
#pragma unroll
			for (unsigned sub = 0U; sub < 2U; ++sub) {
				unsigned const tok = 2U * t + sub;
				if (tok < valid_tokens) {
					prims::Bf16 const val_top = prims::round_to_bf16(acc_merge[m_top + sub] + acc.reg[sub]);
					prims::Bf16 const val_bot = prims::round_to_bf16(acc_merge[m_bot + sub] + acc.reg[2U + sub]);
					if constexpr (Epilogue == Df2Epilogue::StoreSmemGate) {
						gate_smem[tok * 32U + loc_top] = val_top;
						gate_smem[tok * 32U + loc_bot] = val_bot;
					} else if constexpr (Epilogue == Df2Epilogue::FusedSwigluToGlobal) {
						Count const row_off = static_cast<Count>(tok) * OutStride;
						out_bf16[row_off + r_top] =
						    prims::round_to_bf16(prims::sfu::fast_silu(prims::widen(gate_smem[tok * 32U + loc_top])) * prims::widen(val_top));
						out_bf16[row_off + r_bot] =
						    prims::round_to_bf16(prims::sfu::fast_silu(prims::widen(gate_smem[tok * 32U + loc_bot])) * prims::widen(val_bot));
					} else {
						Count const row_off = static_cast<Count>(tok) * OutStride;
						out_bf16[row_off + r_top] = val_top;
						out_bf16[row_off + r_bot] = val_bot;
					}
				}
			}
		}
		Df2ConsumerBarrier::sync();
	}
}

/** Exact 2-tap `GroupedDynamicCausalConv` (group_size = 16, zero cross-block history, residual add on `ConvSide::Output`). */
template<ConvSide Side>
__attribute__((device, always_inline)) inline void df2_grouped_conv2_cta(prims::Bf16 const* src, prims::Bf16 const* base_kernel,
                                                                         prims::Bf16 const* delta, prims::Bf16* dst,
                                                                         prims::Bf16 const* residual, unsigned cta) {
	unsigned const tid = prims::thread_in_block(), tok = tid >> 5U, chan = cta * 32U + (tid & 31U), group = chan >> 4U;
	unsigned const side_idx = Side == ConvSide::Input ? 0U : 1U;
	Count const bk0 = (static_cast<Count>(side_idx) * 2U) * model::hidden + chan;
	Count const d_base = static_cast<Count>(tok) * model::df2_conv_proj_rows + static_cast<Count>(side_idx) * 2U * model::df2_conv_groups;
	float const w0 = prims::widen(base_kernel[bk0]) + prims::widen(delta[d_base + group]);
	float const w1 = prims::widen(base_kernel[bk0 + model::hidden]) + prims::widen(delta[d_base + model::df2_conv_groups + group]);
	float const prev = tok > 0U ? prims::widen(src[static_cast<Count>(tok - 1U) * model::hidden + chan]) : 0.0F;
	float val = __builtin_fmaf(w0, prims::widen(src[static_cast<Count>(tok) * model::hidden + chan]), tok > 0U ? (w1 * prev) : 0.0F);
	if constexpr (Side == ConvSide::Output) {
		val += prims::widen(residual[static_cast<Count>(tok) * model::hidden + chan]);
	}
	dst[static_cast<Count>(tok) * model::hidden + chan] = prims::round_to_bf16(val);
}

/** SM86 Tensor-Core Split-K Block Attention (`16 Q / 2 KV x 128`, `W = 2,048` sliding-window ring), 64 CTAs. */
template<BlockMask Mask>
__attribute__((device, always_inline)) inline void
df2_splitk_block_attention(Dflash2DraftShared& smem, prims::Bf16 const* q_global, prims::Bf16 const* k_blk_global,
                           prims::Bf16 const* v_blk_global, prims::Bf16 const* kv_ring_k_layer, prims::Bf16 const* kv_ring_v_layer,
                           float* split_out, float* split_lse, unsigned valid_ring, unsigned ring_base, unsigned cta, Df2AttnRing ring,
                           Df2AttnRing::Producer& ap_cur, Df2AttnRing::Consumer& ac_cur) {
	unsigned const kv_h = cta >> 5U, split = cta & 31U;
	unsigned const tid = prims::thread_in_block(), warp = prims::warp_in_block(), ln = prims::lane();
	auto const [once, reused] = qwen4::policies();

	prims::SharedAddress const q_base_addr = prims::shared_address(smem.q_tile);
	for (unsigned idx = tid; idx < 64U * 16U; idx += 256U) {
		unsigned const qr = idx >> 4U, qc = idx & 15U;
		Count const src_elem =
		    (static_cast<Count>(qr & 7U) * model::df2_q_heads + static_cast<Count>(kv_h) * df2_gqa_group + (qr >> 3U)) *
		        model::df2_head_dim +
		    static_cast<Count>(qc) * 8U;
		prims::copy_async<prims::Prefetch::None>(
		    q_base_addr.plus(static_cast<unsigned>(Df2QSwizzle::offset(static_cast<int>(qr), static_cast<int>(qc)))),
		    aligned_ptr<prims::Chunk>(q_global + src_elem), reused);
	}
	prims::commit_copies();
	prims::wait_copies<0>();
	prims::sync_block();

	unsigned const num_tiles = split == 0U ? 9U : 8U, split_key_start = split * static_cast<unsigned>(df2_keys_per_split);
	constexpr float attn_scale_log2 = 0.0883883476F * prims::sfu::log2_e;
	if (Df2Producers::holds(warp)) {
		unsigned const ptid = Df2Producers::rank(warp) * 32U + ln, row = ptid >> 4U, chunk = ptid & 15U;
		unsigned const dst_off = static_cast<unsigned>(Df2KvSwizzle::offset(static_cast<int>(row), static_cast<int>(chunk)));
		for (unsigned tile = 0U; tile < num_tiles; ++tile) {
			auto wt = ring.acquire_write(prims::move(ap_cur), prims::block_backoff);
			prims::SharedAddress const k_dst = prims::shared_address(smem.k_stage[wt.stage()]);
			prims::SharedAddress const v_dst = prims::shared_address(smem.v_stage[wt.stage()]);
			if (split == 0U && tile == 8U) {
				Count const elem = (static_cast<Count>(row) * model::df2_kv_heads + kv_h) * model::df2_head_dim + static_cast<Count>(chunk) * 8U;
				prims::copy_async<prims::Prefetch::None>(k_dst.plus(dst_off), aligned_ptr<prims::Chunk>(k_blk_global + elem), reused);
				prims::copy_async<prims::Prefetch::None>(v_dst.plus(dst_off), aligned_ptr<prims::Chunk>(v_blk_global + elem), reused);
			} else if (unsigned const lk = split_key_start + tile * 8U + row; lk < valid_ring) {
				Count const elem = (static_cast<Count>(SlidingWindowRing::slot_of(ring_base + lk)) * model::df2_kv_heads + kv_h) *
				                       model::df2_head_dim +
				                   static_cast<Count>(chunk) * 8U;
				prims::copy_async<prims::Prefetch::Chunk256>(k_dst.plus(dst_off), aligned_ptr<prims::Chunk>(kv_ring_k_layer + elem), once);
				prims::copy_async<prims::Prefetch::Chunk256>(v_dst.plus(dst_off), aligned_ptr<prims::Chunk>(kv_ring_v_layer + elem), once);
			} else {
				prims::Chunk const zeros = {.word = {0U, 0U, 0U, 0U}};
				prims::store_shared(k_dst.plus(dst_off), zeros);
				prims::store_shared(v_dst.plus(dst_off), zeros);
			}
			ap_cur = ring.commit_filled(prims::move(wt));
		}
	} else {
		unsigned const q_row_base = Df2Consumers::rank(warp) * 16U, g = ln >> 2U, t = ln & 3U;
		prims::Accumulator o_acc[16];
		qwen4::zero_accs(o_acc);
		float row_max_top = neg_inf_score, row_max_bot = neg_inf_score, row_sum_top = 0.0F, row_sum_bot = 0.0F;
		for (unsigned tile = 0U; tile < num_tiles; ++tile) {
			auto rt = ring.acquire_read(prims::move(ac_cur), prims::block_backoff);
			prims::SharedAddress const k_base = prims::shared_address(smem.k_stage[rt.stage()]), v_base = prims::shared_address(smem.v_stage[rt.stage()]);
			bool const is_block_tile = (split == 0U && tile == 8U);

			prims::Accumulator s_acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			for (unsigned ds = 0U; ds < 8U; ++ds) {
				prims::AFragment const qf = prims::ldmatrix_a<Df2QSwizzle, prims::fragment::Transpose::Plain>(
				    q_base_addr, static_cast<int>(q_row_base), static_cast<int>(ds * 16U), ln);
				prims::BFragment const km = prims::ldmatrix_b1<Df2KvSwizzle, prims::fragment::Transpose::Plain>(
				    k_base, 0, static_cast<int>(ds * 16U), ln);
				prims::mma(s_acc, qf, km);
			}
			auto mask_score = [&] __attribute__((always_inline)) (float raw, unsigned q_tok, unsigned k_col) -> float {
				if (is_block_tile) { return (Mask == BlockMask::Bidirectional || k_col <= q_tok) ? (raw * attn_scale_log2) : neg_inf_score; }
				return (split_key_start + tile * 8U + k_col) < valid_ring ? (raw * attn_scale_log2) : neg_inf_score;
			};
			unsigned const tok_top = (q_row_base + g) & 7U, tok_bot = (q_row_base + g + 8U) & 7U;
			float const s0 = mask_score(s_acc.reg[0], tok_top, 2U * t), s1 = mask_score(s_acc.reg[1], tok_top, 2U * t + 1U);
			float const s2 = mask_score(s_acc.reg[2], tok_bot, 2U * t), s3 = mask_score(s_acc.reg[3], tok_bot, 2U * t + 1U);
			float const new_max_top = __builtin_fmaxf(row_max_top, qwen4::quad_max(__builtin_fmaxf(s0, s1)));
			float const new_max_bot = __builtin_fmaxf(row_max_bot, qwen4::quad_max(__builtin_fmaxf(s2, s3)));
			float const alpha_top = row_max_top > neg_inf_score * 0.5F ? prims::sfu::ex2_approx(row_max_top - new_max_top) : 0.0F;
			float const alpha_bot = row_max_bot > neg_inf_score * 0.5F ? prims::sfu::ex2_approx(row_max_bot - new_max_bot) : 0.0F;
#pragma unroll
			for (int d = 0; d < 16; ++d) {
				o_acc[d].reg[0] *= alpha_top; o_acc[d].reg[1] *= alpha_top;
				o_acc[d].reg[2] *= alpha_bot; o_acc[d].reg[3] *= alpha_bot;
			}
			auto exp_if = [&] __attribute__((always_inline)) (float s, float m) -> float {
				return s > neg_inf_score * 0.5F ? prims::sfu::ex2_approx(s - m) : 0.0F;
			};
			float const p0 = exp_if(s0, new_max_top), p1 = exp_if(s1, new_max_top), p2 = exp_if(s2, new_max_bot), p3 = exp_if(s3, new_max_bot);
			row_sum_top = row_sum_top * alpha_top + qwen4::quad_sum(p0 + p1); row_max_top = new_max_top;
			row_sum_bot = row_sum_bot * alpha_bot + qwen4::quad_sum(p2 + p3); row_max_bot = new_max_bot;

			prims::AFragment const p_frag = {.reg = {prims::pack_bf16x2(p0, p1).bits, prims::pack_bf16x2(p2, p3).bits, 0U, 0U}};
#pragma unroll
			for (int d = 0; d < 16; ++d) {
				prims::BFragment const vm = prims::ldmatrix_x2<prims::fragment::Transpose::Transposed>(
				    v_base.plus(static_cast<unsigned>(Df2KvSwizzle::offset(static_cast<int>(ln & 7U), d))));
				prims::mma(o_acc[d], p_frag, {.reg = {vm.reg[0], 0U}});
			}
			ac_cur = ring.release_drained_warp(prims::move(rt), ln);
		}

		Count const out_top = (static_cast<Count>(split) * model::df2_block_size + ((q_row_base + g) & 7U)) * model::df2_q_heads +
		                      static_cast<Count>(kv_h) * df2_gqa_group + ((q_row_base + g) >> 3U);
		Count const out_bot = (static_cast<Count>(split) * model::df2_block_size + ((q_row_base + g + 8U) & 7U)) * model::df2_q_heads +
		                      static_cast<Count>(kv_h) * df2_gqa_group + ((q_row_base + g + 8U) >> 3U);
		if (t == 0U) {
			split_lse[out_top * 2U] = row_max_top; split_lse[out_top * 2U + 1U] = row_sum_top;
			split_lse[out_bot * 2U] = row_max_bot; split_lse[out_bot * 2U + 1U] = row_sum_bot;
		}
#pragma unroll
		for (int d = 0; d < 16; ++d) {
			unsigned const c0 = static_cast<unsigned>(d) * 8U + 2U * t;
			split_out[out_top * model::df2_head_dim + c0] = o_acc[d].reg[0]; split_out[out_top * model::df2_head_dim + c0 + 1U] = o_acc[d].reg[1];
			split_out[out_bot * model::df2_head_dim + c0] = o_acc[d].reg[2]; split_out[out_bot * model::df2_head_dim + c0 + 1U] = o_acc[d].reg[3];
		}
	}
}

/** Deterministic KV-head-aligned reduction of the 32 Split-K attention splits (`DET=1`). */
__attribute__((device, always_inline)) inline void df2_splitk_reduce_cta(float const* split_out, float const* split_lse,
                                                                         prims::Bf16* out_bf16, unsigned cta) {
	unsigned const tid = prims::thread_in_block(), dim = tid & 127U, pair = (cta & 31U) * 2U + (tid >> 7U);
	unsigned const tok = pair >> 3U, q_head = (cta >> 5U) * static_cast<unsigned>(df2_gqa_group) + (pair & 7U);
	auto slot_idx = [&] __attribute__((always_inline)) (unsigned s) -> Count {
		return (static_cast<Count>(s) * model::df2_block_size + tok) * model::df2_q_heads + q_head;
	};
	float const merged = qwen4::split_kv_online_merge<static_cast<unsigned>(df2_split_k_splits)>(
	    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_lse[slot_idx(s) * 2U]; },
	    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_lse[slot_idx(s) * 2U + 1U]; },
	    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_out[slot_idx(s) * model::df2_head_dim + dim]; });
	out_bf16[(static_cast<Count>(tok) * model::df2_q_heads + q_head) * model::df2_head_dim + dim] = prims::round_to_bf16(merged);
}

/** Target `mix` tap fusion and W=2,048 sliding-window KV ring injection across all 5 DFlash2 layers. */
__attribute__((device, always_inline)) inline void hadal_dflash2_inject_taps_impl(Dflash2Params const& params) {
	static_assert(TargetMixTap::source == TapSource::AttnHyperConnectionMix && Dflash2Weights::body_format == Dflash2BodyFormat::Bf16Only);
	unsigned const effective_count = SlidingWindowRing::inject_window_count(params.inject_count);
	if (effective_count == 0U) {
		return;
	}
	auto& smem = prims::shared_layout<df2_inject_budget, Dflash2InjectShared>();
	unsigned const cta = prims::block(), tid = prims::thread_in_block(), warp = prims::warp_in_block(), ln = prims::lane();
	unsigned long long epoch = params.epoch_base;
	qwen4::BlockSync sync{};
	unsigned const src_offset = SlidingWindowRing::inject_window_start(params.inject_count);
	Dflash2Weights const* const w = params.weights;
	auto* const tap_proj = ws_ptr<prims::Bf16>(params.workspace, df2_workspace.tap_proj_scratch);
	auto* const kv_ring_k = ws_ptr<prims::Bf16>(params.workspace, df2_workspace.kv_ring_k);
	auto* const kv_ring_v = ws_ptr<prims::Bf16>(params.workspace, df2_workspace.kv_ring_v);
	auto* const kv_ring_pos = ws_ptr<unsigned>(params.workspace, df2_workspace.kv_ring_pos);
	auto* const cta_epochs = ws_ptr<unsigned long long>(params.workspace, df2_workspace.cta_epochs);

	unsigned const tap_stride = params.target_taps.tap_stride_rows > 0U ? params.target_taps.tap_stride_rows : effective_count;
	Df2GemmRing const gemm_ring = Df2GemmRing::at(smem.gemm_barriers);
	qwen4::scoped_ring(gemm_ring, [&] __attribute__((always_inline)) () {
		auto gp_cur = Df2GemmRing::Producer::start();
		auto gc_cur = Df2GemmRing::Consumer::start();
		for (unsigned tok_base = 0U; tok_base < effective_count; tok_base += static_cast<unsigned>(model::df2_block_size)) {
			unsigned const rem = effective_count - tok_base;
			df2_bf16_gemm_block8_32rows<prims::Bf16Tile, static_cast<unsigned>(df2_tap_dim), static_cast<unsigned>(model::hidden),
			                            TapInputMode::SplitTap, Df2Epilogue::StoreGlobal>(
			    w->tap_fc, params.target_taps.mix_hidden, cta * 32U, tap_proj + static_cast<Count>(tok_base) * model::hidden, nullptr,
			    rem < static_cast<unsigned>(model::df2_block_size) ? rem : static_cast<unsigned>(model::df2_block_size), smem.act_stage,
			    smem.weight_stage, smem.acc_merge, gemm_ring, gp_cur, gc_cur, {.stride_rows = tap_stride, .tok_offset = src_offset + tok_base});
		}
		if (Df2Producers::holds(warp)) { prims::wait_all_copies(); }
	});
	qwen4::cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	for (unsigned tok = cta; tok < effective_count; tok += df2_grid_blocks) {
		prims::Bf16* const row = tap_proj + static_cast<Count>(tok) * model::hidden;
		qwen4::rmsnorm_block256<static_cast<unsigned>(model::hidden), model::NormScale::Weight, qwen4::NormDst::Global>(
		    row, w->hidden_norm, row, smem.rms_partials, sync);
	}
	qwen4::cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch);

	for (unsigned tok = cta; tok < effective_count; tok += df2_grid_blocks) {
		unsigned const abs_pos = params.inject_start_pos + src_offset + tok;
		unsigned const ring_slot = SlidingWindowRing::slot_of(params.ring_write_pos + src_offset + tok);
		load_bf16_vec_256(smem.tap_smem, tap_proj + static_cast<Count>(tok) * model::hidden, static_cast<unsigned>(model::hidden), tid);
		if (tid == 0U) {
			kv_ring_pos[ring_slot] = abs_pos;
		}
		for (unsigned layer = 0U; layer < static_cast<unsigned>(model::df2_layers); ++layer) {
			Dflash2LayerWeights const& lw = w->layers[layer];
			Count const ring_off = (static_cast<Count>(layer) * model::df2_window + ring_slot) * df2_kv_dim;
			for (unsigned proj = 0U; proj < 2U; ++proj) {
				prims::Chunk const* const wm = proj == 0U ? lw.k_proj : lw.v_proj;
				prims::Bf16* const dst = (proj == 0U ? kv_ring_k : kv_ring_v) + ring_off;
				for (unsigned pass = 0U; pass < 2U; ++pass) {
					unsigned const rt = warp * 2U + pass;
					qwen4::emit_m16_vec(
					    qwen4::matvec_m16_tile<prims::Bf16Tile, static_cast<unsigned>(model::hidden)>(wm, nullptr, 1.0F, smem.tap_smem, rt, ln), ln,
					    [&] __attribute__((always_inline)) (unsigned r, float v) { smem.acc_merge[rt * 16U + r] = v; });
				}
				prims::sync_block();
				dst[tid] = prims::round_to_bf16(smem.acc_merge[tid]);
				prims::sync_block();
				if (proj == 0U && warp < static_cast<unsigned>(model::df2_kv_heads)) {
					qwen4::head_rmsnorm_rope_in_place<128U, 64U, model::NormScale::Weight, qwen4::RopeLayout::StridedInReg>(
					    dst + static_cast<Count>(warp) * model::df2_head_dim, lw.k_norm, abs_pos, ln);
				}
				prims::sync_block();
			}
		}
	}
}

/** RadixArk/Qwen4-35B-A3B-Dflash2 5-layer BF16 block-8 draft forward, screened exact 248K `lm_head`, and Rank-256 Markov walk. */
__attribute__((device, always_inline)) inline void hadal_dflash2_draft_block8_impl(Dflash2Params const& params) {
	static_assert(Dflash2Weights::body_format == Dflash2BodyFormat::Bf16Only);
	auto& smem = prims::shared_layout<df2_draft_budget, Dflash2DraftShared>();
	unsigned const cta = prims::block(), tid = prims::thread_in_block(), warp = prims::warp_in_block(), ln = prims::lane();
	unsigned long long epoch = params.epoch_base;
	qwen4::BlockSync sync{};
	constexpr TapSlice no_tap = {.stride_rows = 0U, .tok_offset = 0U};

	Dflash2Weights const* const w = params.weights;
	auto ws = [&] __attribute__((always_inline)) <class T>(Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto* const block_hidden = ws.template operator()<prims::Bf16>(df2_workspace.block_hidden);
	auto* const block_norm = ws.template operator()<prims::Bf16>(df2_workspace.block_norm);
	auto* const block_delta = ws.template operator()<prims::Bf16>(df2_workspace.block_delta);
	auto* const block_sub_out = ws.template operator()<prims::Bf16>(df2_workspace.block_sub_out);
	auto* const block_q = ws.template operator()<prims::Bf16>(df2_workspace.block_q);
	auto* const block_k = ws.template operator()<prims::Bf16>(df2_workspace.block_k);
	auto* const block_v = ws.template operator()<prims::Bf16>(df2_workspace.block_v);
	auto* const mlp_gate_up = ws.template operator()<prims::Bf16>(df2_workspace.mlp_gate_up);
	auto* const cta_epochs = ws.template operator()<unsigned long long>(df2_workspace.cta_epochs);

	Df2GemmRing const gemm_ring = Df2GemmRing::at(smem.gemm_barriers);
	Df2AttnRing const attn_ring = Df2AttnRing::at(smem.attn_barriers);
	auto gp_cur = Df2GemmRing::Producer::start();
	auto gc_cur = Df2GemmRing::Consumer::start();
	auto ap_cur = Df2AttnRing::Producer::start();
	auto ac_cur = Df2AttnRing::Consumer::start();

	constexpr unsigned H = static_cast<unsigned>(model::hidden), KvD = static_cast<unsigned>(df2_kv_dim);
	constexpr unsigned CpR = static_cast<unsigned>(model::df2_conv_proj_rows), Inter = static_cast<unsigned>(model::df2_inter);
	auto handoff = [&] __attribute__((always_inline)) () { qwen4::cluster_handoff<df2_grid_blocks>(cta_epochs, cta, epoch); };
	auto run_gemm = [&] __attribute__((always_inline)) <unsigned KDim, unsigned OutStride, Df2Epilogue Epilogue>(
	                    prims::Chunk const* wt, prims::Bf16 const* in, unsigned row_base, prims::Bf16* out) {
		df2_bf16_gemm_block8_32rows<prims::Bf16Tile, KDim, OutStride, TapInputMode::Contiguous, Epilogue>(
		    wt, in, row_base, out, smem.act_vec, static_cast<unsigned>(model::df2_block_size), smem.act_stage, smem.weight_stage,
		    smem.acc_merge, gemm_ring, gp_cur, gc_cur, no_tap);
	};
	auto run_norm_rows = [&] __attribute__((always_inline)) (prims::Bf16 const* nw, unsigned row_off, unsigned count) {
		if (cta < count) {
			Count const off = static_cast<Count>(cta + row_off) * model::hidden;
			qwen4::rmsnorm_block256<H, model::NormScale::Weight, qwen4::NormDst::Global>(block_hidden + off, nw, block_norm + off, smem.rms_partials, sync);
		}
		handoff();
	};
	auto run_conv_in = [&] __attribute__((always_inline)) (prims::Bf16 const* nw, prims::Chunk const* kproj, prims::Bf16 const* bkern) {
		run_norm_rows(nw, 0U, static_cast<unsigned>(model::df2_block_size));
		if (cta < CpR / 32U) {
			run_gemm.template operator()<H, CpR, Df2Epilogue::StoreGlobal>(kproj, block_norm, cta * 32U, block_delta);
		}
		handoff();
		df2_grouped_conv2_cta<ConvSide::Input>(block_norm, bkern, block_delta, block_sub_out, block_hidden, cta);
		handoff();
	};

	unsigned const draft_k =
	    params.draft_k == 0U ? 1U : (params.draft_k > static_cast<unsigned>(df2_mask_slots) ? static_cast<unsigned>(df2_mask_slots) : params.draft_k);
	unsigned const valid_ring = SlidingWindowRing::valid_len(params.ring_len);
	unsigned const ring_base = SlidingWindowRing::slot_of(params.ring_write_pos - valid_ring);

	if (tid == 0U) {
		gemm_ring.init();
		attn_ring.init();
	}
	if (cta < static_cast<unsigned>(model::df2_block_size)) {
		unsigned const tok_id = cta == 0U ? params.anchor_token : df2_mask_token;
		prims::store(aligned_ptr<prims::Chunk>(block_hidden + static_cast<Count>(cta) * model::hidden) + tid,
		             prims::load_constant(aligned_ptr<prims::Chunk>(w->embed_tokens + static_cast<Count>(tok_id) * model::hidden) + tid,
		                                  prims::policy<prims::Eviction::First>()),
		             prims::policy<prims::Eviction::Last>());
	}
	handoff();

	for (unsigned layer = 0U; layer < static_cast<unsigned>(model::df2_layers); ++layer) {
		Dflash2LayerWeights const& lw = w->layers[layer];
		run_conv_in(lw.input_layernorm, lw.attn_kernel_proj, lw.attn_base_kernel);

		run_gemm.template operator()<H, H, Df2Epilogue::StoreGlobal>(lw.q_proj, block_sub_out, cta * 32U, block_q);
		if (cta < 16U) {
			bool const is_v = cta >= 8U;
			run_gemm.template operator()<H, KvD, Df2Epilogue::StoreGlobal>(is_v ? lw.v_proj : lw.k_proj, block_sub_out, (cta & 7U) * 32U, is_v ? block_v : block_k);
		}
		handoff();

		if (cta < static_cast<unsigned>(model::df2_block_size)) {
			unsigned const abs_pos = params.anchor_pos + cta;
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				qwen4::head_rmsnorm_rope_in_place<128U, 64U, model::NormScale::Weight, qwen4::RopeLayout::StridedInReg>(
				    block_q + (static_cast<Count>(cta) * model::df2_q_heads + warp + static_cast<Count>(pass) * 8U) * model::df2_head_dim, lw.q_norm, abs_pos, ln);
			}
			if (warp < static_cast<unsigned>(model::df2_kv_heads)) {
				qwen4::head_rmsnorm_rope_in_place<128U, 64U, model::NormScale::Weight, qwen4::RopeLayout::StridedInReg>(
				    block_k + (static_cast<Count>(cta) * model::df2_kv_heads + warp) * model::df2_head_dim, lw.k_norm, abs_pos, ln);
			}
		}
		handoff();

		Count const ring_off = static_cast<Count>(layer) * model::df2_window * df2_kv_dim;
		auto* const split_out = ws.template operator()<float>(df2_workspace.attn_split_out);
		auto* const split_lse = ws.template operator()<float>(df2_workspace.attn_split_lse);
		df2_splitk_block_attention<BlockMask::Causal>(
		    smem, block_q, block_k, block_v, ws.template operator()<prims::Bf16>(df2_workspace.kv_ring_k) + ring_off,
		    ws.template operator()<prims::Bf16>(df2_workspace.kv_ring_v) + ring_off, split_out, split_lse, valid_ring, ring_base, cta,
		    attn_ring, ap_cur, ac_cur);
		++epoch;
		qwen4::cluster_publish(cta_epochs, cta, epoch);
		qwen4::cluster_await<32U>(cta_epochs, cta & 32U, epoch);
		df2_splitk_reduce_cta(split_out, split_lse, block_sub_out, cta);
		handoff();

		run_gemm.template operator()<H, H, Df2Epilogue::StoreGlobal>(lw.o_proj, block_sub_out, cta * 32U, block_norm);
		handoff();
		df2_grouped_conv2_cta<ConvSide::Output>(block_norm, lw.attn_base_kernel, block_delta, block_hidden, block_hidden, cta);
		handoff();

		run_conv_in(lw.post_attention_layernorm, lw.mlp_kernel_proj, lw.mlp_base_kernel);
		for (unsigned slice = 0U; slice < 3U; ++slice) {
			unsigned const rb = (cta * 3U + slice) * 32U;
			run_gemm.template operator()<H, Inter, Df2Epilogue::StoreSmemGate>(lw.mlp_gate_proj, block_sub_out, rb, mlp_gate_up);
			run_gemm.template operator()<H, Inter, Df2Epilogue::FusedSwigluToGlobal>(lw.mlp_up_proj, block_sub_out, rb, mlp_gate_up);
		}
		handoff();
		run_gemm.template operator()<Inter, H, Df2Epilogue::StoreGlobal>(lw.mlp_down_proj, mlp_gate_up, cta * 32U, block_norm);
		handoff();
		df2_grouped_conv2_cta<ConvSide::Output>(block_norm, lw.mlp_base_kernel, block_delta, block_hidden, block_hidden, cta);
		handoff();
	}
	if (Df2Producers::holds(warp)) { prims::wait_all_copies(); }
	prims::sync_block();
	if (tid == 0U) {
		gemm_ring.invalidate();
		attn_ring.invalidate();
	}
	prims::sync_block();

	run_norm_rows(w->final_norm, 1U, draft_k);

	auto* const cta_top16 = ws.template operator()<DraftCandidate>(df2_workspace.cta_top16);
	qwen4::LmHeadPlanes const planes = make_lm_head_planes(w->screened_head);
	for (unsigned slot = 0U; slot < draft_k; ++slot) {
		load_bf16_vec_256(smem.act_vec, block_norm + static_cast<Count>(slot + 1U) * model::hidden, H, tid);
		unsigned const* const slot_mask =
		    params.grammar_mask == nullptr ? nullptr : (params.grammar_mask + static_cast<Count>(slot) * vocab_mask_words_32);
		screen_draft_slot<static_cast<unsigned>(df2_sel_topk)>(
		    planes, smem.act_vec, cta, slot_mask,
		    ws.template operator()<float>(df2_workspace.screen_approx) + static_cast<Count>(slot) * model::vocab_per_card,
		    ws.template operator()<float>(df2_workspace.screen_upper) + static_cast<Count>(slot) * model::vocab_per_card, smem.top_buf,
		    cta_top16 + (static_cast<Count>(slot) * 64U + cta) * df2_sel_topk, smem.markov_w, smem.markov_w + 8U, smem.rms_partials, tid, warp,
		    ln, sync);
	}
	handoff();

	auto* const selector_g = ws.template operator()<float>(df2_workspace.selector_g);
	if (cta < 16U && warp == 0U) {
		auto const once = prims::policy<prims::Eviction::First>();
		prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		unsigned const g = ln >> 2U, t = ln & 3U;
		for (unsigned ct = 0U; ct < H / 16U; ++ct) {
			prims::AFragment const af =
			    prims::Bf16Tile::decode(prims::load_constant(w->selector_hidden_proj + (static_cast<Count>(cta) * 128U + ct) * 32U + ln, once))
			        .step[0];
			prims::BFragment bf = {.reg = {0U, 0U}};
			if (g < draft_k) {
				prims::Bf16 const* const hn = block_norm + static_cast<Count>(g + 1U) * model::hidden + static_cast<Count>(ct) * 16U;
				Count const t2 = Count{2} * t;
				bf.reg[0] = prims::pack_bf16x2(prims::widen(hn[t2]), prims::widen(hn[t2 + 1])).bits;
				bf.reg[1] = prims::pack_bf16x2(prims::widen(hn[8 + t2]), prims::widen(hn[9 + t2])).bits;
			}
			prims::mma(acc, af, bf);
		}
		unsigned const rt = cta * 16U + g, rb = rt + 8U;
#pragma unroll
		for (unsigned sub = 0U; sub < 2U; ++sub) {
			if (2U * t + sub < draft_k) {
				Count const row_off = static_cast<Count>(2U * t + sub) * model::df2_sel_rank;
				selector_g[row_off + rt] = acc.reg[sub];
				selector_g[row_off + rb] = acc.reg[2U + sub];
			}
		}
	}
	handoff();

	if (cta == 0U) {
		auto* const local_top16 = ws.template operator()<DraftCandidate>(df2_workspace.local_top16);
		auto* const global_top16 = ws.template operator()<DraftCandidate>(df2_workspace.global_top16);
		auto* const local_bilinear = ws.template operator()<float>(df2_workspace.local_bilinear);
		auto* const peer_bilinear = ws.template operator()<float>(df2_workspace.peer_bilinear);
		auto* const proposed_tokens = ws.template operator()<unsigned>(df2_workspace.proposed_tokens);
		if (tid == 0U) {
			auto cmp = [] __attribute__((always_inline)) (DraftCandidate a, DraftCandidate b) -> bool { return ranks_before(a, b); };
			for (unsigned slot = 0U; slot < draft_k; ++slot) {
				qwen4::reduce_cta_topk<static_cast<unsigned>(df2_sel_topk)>(
				    local_top16 + static_cast<Count>(slot) * df2_sel_topk, smem.top_buf,
				    cta_top16 + static_cast<Count>(slot) * 64U * df2_sel_topk, 64U, cmp);
			}
		}
		prims::sync_block();
		prims::Chunk* const remote_top16 =
		    params.peer_workspace != nullptr ? ws_ptr<prims::Chunk>(params.peer_workspace, df2_workspace.peer_top16) : nullptr;
		qwen4::nvlink_exchange_and_merge_topk_coop<static_cast<unsigned>(df2_sel_topk), 896U>(
		    local_top16, ws.template operator()<DraftCandidate>(df2_workspace.peer_top16), global_top16, remote_top16, params.peer_sentinel,
		    params.local_sentinel, params.nvlink_generation, draft_k, tid);

		bool const has_peer = remote_top16 != nullptr && params.peer_sentinel != nullptr && params.local_sentinel != nullptr;
		unsigned const succ_begin = w->selector_succ_row_offset, succ_end = succ_begin + static_cast<unsigned>(model::vocab_per_card);
		unsigned prev_tok = params.anchor_token;
		for (unsigned slot = 0U; slot < draft_k; ++slot) {
			DraftCandidate const* const cands = global_top16 + static_cast<Count>(slot) * df2_sel_topk;
			float const* const g_vec = selector_g + static_cast<Count>(slot) * model::df2_sel_rank;
			prims::Bf16 const* const pred_row = w->selector_pred_embed + static_cast<Count>(prev_tok) * model::df2_sel_rank;
#pragma unroll
			for (unsigned pass = 0U; pass < 2U; ++pass) {
				unsigned const c_idx = warp + pass * 8U;
				DraftCandidate const cand = cands[c_idx];
				float bilinear = 0.0F;
				if (cand.token_id < static_cast<unsigned>(model::sampled_vocabulary) && cand.token_id >= succ_begin && cand.token_id < succ_end) {
					prims::Bf16 const* const succ_row = w->selector_succ_embed + static_cast<Count>(cand.token_id - succ_begin) * model::df2_sel_rank;
					float partial = 0.0F;
#pragma unroll
					for (unsigned step = 0U; step < 8U; ++step) {
						unsigned const r = ln + step * 32U;
						partial = __builtin_fmaf(prims::widen(pred_row[r]) * g_vec[r], prims::widen(succ_row[r]), partial);
					}
					bilinear = prims::warp_sum(partial);
				}
				if (ln == 0U) {
					local_bilinear[c_idx] = bilinear;
				}
			}
			prims::sync_block();

			if (has_peer && tid == 0U) {
				prims::nvlink::PeerTilePush<64U> const bi_push = {.local_tile = nullptr,
				                                                  .peer_tile = ws_ptr<prims::Chunk>(params.peer_workspace, df2_workspace.peer_bilinear),
				                                                  .peer_flag = params.peer_sentinel};
				unsigned const bi_gen = params.nvlink_generation + 1U + slot;
				[[maybe_unused]] prims::PeerDrained const drained = bi_push.push_peer_only(aligned_ptr<prims::Chunk>(local_bilinear), bi_gen);
				[[maybe_unused]] prims::PeerArrived const arrived = prims::nvlink::poll_local_sentinel(params.local_sentinel, bi_gen);
			}
			prims::sync_block();

			if (tid == 0U) {
				DraftSlotDistribution& dist = ws.template operator()<DraftSlotDistribution>(df2_workspace.distributions)[slot];
				for (unsigned c = 0U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
					bool const legal = cands[c].token_id < static_cast<unsigned>(model::sampled_vocabulary);
					smem.markov_E[c] = legal ? (cands[c].score + local_bilinear[c] + (has_peer ? peer_bilinear[c] : 0.0F)) : neg_inf_score;
					dist.unary[c] = cands[c];
					dist.markov_energy[c] = smem.markov_E[c];
				}
				sample_draft_topk<static_cast<unsigned>(df2_sel_topk)>(
				    smem.markov_E, cands, params.sampling_mode, params.temperature, params.seed, params.request_id,
				    params.anchor_pos + 1U + slot, slot, smem.markov_w, dist.prob_q, dist.chosen_index, dist.chosen_token, dist.chosen_prob_q,
				    dist.total_mass);
				proposed_tokens[slot] = dist.chosen_token;
				if (params.draft_tokens_out != nullptr) {
					params.draft_tokens_out[slot] = static_cast<int>(dist.chosen_token);
				}
				if (params.draft_candidates_out != nullptr) {
					sampling::Candidate* const out_c = params.draft_candidates_out + static_cast<Count>(slot) * df2_sel_topk;
					for (unsigned c = 0U; c < static_cast<unsigned>(df2_sel_topk); ++c) {
						out_c[c] = {.logit = smem.markov_E[c], .id = static_cast<int>(cands[c].token_id)};
					}
					qwen4::sort_topk_in_place<static_cast<unsigned>(df2_sel_topk)>(
					    out_c, [] __attribute__((always_inline)) (sampling::Candidate a, sampling::Candidate b) -> bool {
						    return sampling::ranks_before(a, b);
					    });
				}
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

#endif

}
