// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "model.h"
#include "prims/budget.h"
#include "prims/chunk.h"
#include "prims/numeric.h"
#include "prims/stage_ring.h"
#include "qwen4/common.h"
#include "qwen4/lm_head.h"

namespace engine::device::qwen4_draft {

using Count = model::Count;
using qwen4::LmHeadPlanes;
#if defined(__CUDA_ARCH__)
using qwen4::aligned_ptr;
using qwen4::ws_ptr;
#endif

inline constexpr unsigned df2_grid_blocks = 64U;
inline constexpr Count df2_mask_slots = model::df2_block_size - 1U;
inline constexpr unsigned df2_mask_token = static_cast<unsigned>(model::df2_mask_token);
inline constexpr Count df2_gqa_group = model::df2_q_heads / model::df2_kv_heads;
inline constexpr Count df2_kv_dim = model::df2_kv_heads * model::df2_head_dim;
inline constexpr Count df2_sel_topk = model::df2_sel_topk;
inline constexpr Count df2_tap_dim = model::df2_layers * model::hidden;
inline constexpr Count df2_split_k_splits = 32U;
inline constexpr Count df2_keys_per_split = model::df2_window / df2_split_k_splits;
inline constexpr float neg_inf_score = -1.0e30F;

static_assert(model::df2_layers == 5U && model::df2_block_size == 8U && df2_mask_slots == 7U && model::df2_taps_are_valid());
static_assert((model::df2_window & (model::df2_window - 1U)) == 0U && model::df2_window == 2048U && df2_keys_per_split == 64U);
static_assert(model::df2_conv_k == 2U && model::df2_conv_group == 16U && model::df2_conv_groups * model::df2_conv_group == model::hidden &&
              model::df2_conv_proj_rows == 512U && model::df2_kv_heads * df2_split_k_splits == df2_grid_blocks);
static_assert(model::vocab_per_card % df2_grid_blocks == 0U);

struct TargetMixTap {
	prims::Bf16 const* mix_hidden;
	unsigned tap_stride_rows, pad;
};

struct Dflash2LayerWeights {
	prims::Bf16 const *input_layernorm, *post_attention_layernorm, *q_norm, *k_norm;
	prims::Chunk const *q_proj, *k_proj, *v_proj, *o_proj;
	prims::Bf16 const* attn_base_kernel;
	prims::Chunk const *attn_kernel_proj, *mlp_gate_proj, *mlp_up_proj, *mlp_down_proj;
	prims::Bf16 const* mlp_base_kernel;
	prims::Chunk const* mlp_kernel_proj;
};

struct Dflash2Weights {
	prims::Bf16 const* embed_tokens;
	prims::Chunk const* tap_fc;
	prims::Bf16 const *hidden_norm, *final_norm;
	Dflash2LayerWeights layers[model::df2_layers];
	LmHeadPlanes screened_head;
	prims::Chunk const* selector_hidden_proj;
	prims::Bf16 const *selector_pred_embed, *selector_succ_embed;
};

struct alignas(model::l2_line_bytes) SlidingWindowRing {
	static constexpr unsigned capacity = static_cast<unsigned>(model::df2_window);
	static constexpr unsigned mask = capacity - 1U;
	static constexpr Count elements = model::df2_layers * model::df2_window * df2_kv_dim;
	prims::Bf16 k[elements], v[elements];

	[[nodiscard]] static constexpr auto valid_len(unsigned anchor) -> unsigned { return anchor < capacity ? anchor : capacity; }
	[[nodiscard]] static constexpr auto slot_of(unsigned pos) -> unsigned { return pos & mask; }
};
static_assert(sizeof(SlidingWindowRing) == model::df2_ring_bytes_per_slot() && model::max_verify_rows <= model::df2_window);

struct Dflash2InjectParams {
	Dflash2Weights const* weights;
	unsigned char* workspace;
	SlidingWindowRing* ring;
	TargetMixTap target_taps;
	unsigned inject_count, inject_start_pos;
};

struct Dflash2DraftParams {
	Dflash2Weights const* weights;
	unsigned char *workspace, *peer_workspace;
	SlidingWindowRing const* ring;
	unsigned const* grammar_mask;
	qwen4::StepResults* results;
	unsigned anchor_token, anchor_pos, draft_k, nvlink_generation;
};
static_assert(__is_trivially_copyable(Dflash2InjectParams) && __is_standard_layout(Dflash2InjectParams) && sizeof(Dflash2InjectParams) <= 256U &&
              __is_trivially_copyable(Dflash2DraftParams) && __is_standard_layout(Dflash2DraftParams) && sizeof(Dflash2DraftParams) <= 256U);

struct Dflash2WorkspaceLayout {
	// Injection follows the final MoE combine on the same stream. The peer writes only to its own inbox.
	static constexpr auto scratch = model::prefill_workspace.moe_slot_out;
	Count hidden_rows, block_norm, block_delta, block_q, block_k, block_v;
	Count attn_split_out, attn_split_lse, block_sub_out, mlp_gate_up;
	Count screen_approx, screen_upper, cta_top16, peer_top16;
	Count selector_g, draft_bytes, peer_bilinear, peer_flag, cta_epochs, total_bytes;
};

[[nodiscard]] consteval auto make_dflash2_workspace_layout() -> Dflash2WorkspaceLayout {
	model::BumpCursor b{};
	constexpr Count bf = sizeof(prims::Bf16), f32 = sizeof(float), blk = model::df2_block_size, H = model::hidden;
	constexpr Count top16_b = df2_mask_slots * df2_sel_topk * sizeof(sampling::Candidate);
	Dflash2WorkspaceLayout l{};
	l.hidden_rows = b.reserve(blk * H * bf);                                      l.block_norm = b.reserve(blk * H * bf);
	l.block_delta = b.reserve(blk * model::df2_conv_proj_rows * bf);              l.block_q = b.reserve(blk * model::df2_q_heads * model::df2_head_dim * bf);
	l.block_k = b.reserve(blk * df2_kv_dim * bf);                                 l.block_v = b.reserve(blk * df2_kv_dim * bf);
	l.attn_split_out = b.reserve(df2_split_k_splits * blk * model::df2_q_heads * model::df2_head_dim * f32);
	l.attn_split_lse = b.reserve(df2_split_k_splits * blk * model::df2_q_heads * 2U * f32);
	l.block_sub_out = b.reserve(blk * H * bf);                                    l.mlp_gate_up = b.reserve(blk * model::df2_inter * bf);
	// Each CTA owns its vocabulary rows for all draft positions and finishes its screen before the next position.
	l.screen_approx = b.reserve(model::vocab_per_card * f32);
	l.screen_upper = b.reserve(model::vocab_per_card * f32);
	l.cta_top16 = b.reserve(df2_grid_blocks * top16_b);
	l.selector_g = b.reserve(df2_mask_slots * model::df2_sel_rank * f32);

	l.draft_bytes = b.total_bytes();
	// The peer and CTA generations survive all three schedules.
	b.offset = model::decode_flags.end - Dflash2WorkspaceLayout::scratch.offset;
	l.peer_top16 = b.reserve(top16_b);
	// The next slot can arrive while this card is still reading the current slot.
	l.peer_bilinear = b.reserve(df2_mask_slots * df2_sel_topk * f32);
	l.peer_flag = b.reserve(model::l2_line_bytes);
	l.cta_epochs = b.reserve(df2_grid_blocks * sizeof(unsigned long long));
	l.total_bytes = b.total_bytes();
	return l;
}

inline constexpr Dflash2WorkspaceLayout df2_workspace = make_dflash2_workspace_layout();
static_assert(df2_workspace.hidden_rows + model::df2_window * model::hidden * sizeof(prims::Bf16) <= Dflash2WorkspaceLayout::scratch.bytes &&
              df2_workspace.draft_bytes <= Dflash2WorkspaceLayout::scratch.bytes && Dflash2WorkspaceLayout::scratch.bytes <= df2_workspace.peer_top16 &&
              Dflash2WorkspaceLayout::scratch.offset % model::l2_line_bytes == 0U && df2_workspace.total_bytes % model::l2_line_bytes == 0U &&
              Dflash2WorkspaceLayout::scratch.offset + df2_workspace.total_bytes <= model::workspace_bytes);

using Df2ActSwizzle = prims::fragment::XorSwizzle<128, 8>;
using Df2QSwizzle = prims::fragment::XorSwizzle<256, 64>;
using Df2KvSwizzle = prims::fragment::XorSwizzle<256, 8>;
inline constexpr int df2_gemm_stages = 3, df2_attn_stages = 2;
using Df2WeightStages = unsigned char[df2_gemm_stages][32UZ * 64 * sizeof(prims::Bf16)];
using Df2ActivationStages = unsigned char[df2_gemm_stages][Df2ActSwizzle::bytes];

struct alignas(128) Dflash2InjectShared {
	alignas(prims::Chunk) Df2WeightStages weight_stage;
	alignas(prims::Chunk) Df2ActivationStages act_stage;
	alignas(prims::Chunk) prims::Bf16 tap_smem[model::hidden];
	prims::Bf16 kv_row[df2_kv_dim];
	float acc_merge[32 * 8], rms_partials[16];
	prims::StageBarriers<df2_gemm_stages> gemm_barriers;
};

struct alignas(128) Dflash2DraftShared {
	unsigned char q_tile[Df2QSwizzle::bytes];
	alignas(prims::Chunk) Df2WeightStages weight_stage;
	alignas(prims::Chunk) unsigned char k_stage[df2_attn_stages][Df2KvSwizzle::bytes], v_stage[df2_attn_stages][Df2KvSwizzle::bytes];
	alignas(prims::Chunk) prims::Bf16 act_vec[model::hidden];
	alignas(prims::Chunk) Df2ActivationStages act_stage;
	float acc_merge[32 * 8], rms_partials[16];
	unsigned chosen_token;
	alignas(prims::Chunk) sampling::Candidate local[df2_mask_slots][df2_sel_topk], merged[df2_mask_slots][df2_sel_topk];
	alignas(prims::Chunk) float bilinear[df2_sel_topk];
	double warp_l1[8], warp_l2[8];
	prims::StageBarriers<df2_gemm_stages> gemm_barriers;
	prims::StageBarriers<df2_attn_stages> attn_barriers;
};

inline constexpr prims::Budget df2_inject_budget = {.threads = 256, .registers_per_thread = 128, .shared_bytes = sizeof(Dflash2InjectShared), .blocks_per_sm = 1};
inline constexpr prims::Budget df2_draft_budget = {.threads = 256, .registers_per_thread = 168, .shared_bytes = sizeof(Dflash2DraftShared), .blocks_per_sm = 1};
static_assert(alignof(Dflash2InjectShared) == 128 && alignof(Dflash2DraftShared) == 128 && df2_sel_topk == 16U);
static_assert(prims::fits(df2_inject_budget) && prims::fits(df2_draft_budget) && df2_grid_blocks <= static_cast<unsigned>(prims::sm86.sms));

}
