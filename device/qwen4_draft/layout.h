// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time ABI, workspace geometry, and kernel resource budgets for Qwen4-35B-A3B speculative drafters:
// RadixArk DFlash2 (BF16 5-layer body, target `mix` taps, W=2,048 sliding-window KV ring, full-248K head,
// Rank-256 conditional Markov walk) and Native MTP (`blk.40` QSA + 256-expert MoE, TP2 sharded). Uses no standard
// headers so host modules and device translation units share one byte-identical layout.
#pragma once

#include "model.h"
#include "prims/budget.h"
#include "prims/chunk.h"
#include "prims/numeric.h"

namespace engine::device::qwen4_draft {

using Count = model::Count;

/** Compile-time DFlash2 dimensions derived once from `device/model.h`. */
inline constexpr Count df2_layers = model::df2_layers;
inline constexpr Count df2_block_size = model::df2_block_size;
inline constexpr Count df2_mask_slots = df2_block_size - 1U;
inline constexpr unsigned df2_mask_token = static_cast<unsigned>(model::df2_mask_token);
inline constexpr Count df2_hidden = model::hidden;
inline constexpr Count df2_q_heads = model::df2_q_heads;
inline constexpr Count df2_kv_heads = model::df2_kv_heads;
inline constexpr Count df2_gqa_group = df2_q_heads / df2_kv_heads;
inline constexpr Count df2_head_dim = model::df2_head_dim;
inline constexpr Count df2_kv_dim = df2_kv_heads * df2_head_dim;
inline constexpr Count df2_inter = model::df2_inter;
inline constexpr Count df2_window = model::df2_window;
inline constexpr Count df2_conv_k = model::df2_conv_k;
inline constexpr Count df2_conv_group = model::df2_conv_group;
inline constexpr Count df2_conv_groups = df2_hidden / df2_conv_group;
inline constexpr Count df2_sel_rank = model::df2_sel_rank;
inline constexpr Count df2_sel_topk = model::df2_sel_topk;
inline constexpr Count df2_tap_dim = df2_layers * df2_hidden;
inline constexpr Count df2_split_k_splits = 32U;
inline constexpr Count df2_keys_per_split = df2_window / df2_split_k_splits;
inline constexpr unsigned df2_invalid_pos = 0xffffffffU;

/** Full-vocabulary TP2 shard constants: truncation below 248,320 is unrepresentable. */
inline constexpr Count vocab_total = model::vocab;
inline constexpr Count vocab_per_card = model::vocab_per_card;
inline constexpr Count sampled_vocab = model::sampled_vocabulary;
inline constexpr Count vocab_mask_words_32 = (vocab_per_card + 31U) / 32U;

/** Compile-time Native MTP (`blk.40`) dimensions derived once from `device/model.h`. */
inline constexpr Count mtp_max_k = 6U;
inline constexpr Count mtp_top_k_merge = 64U;
inline constexpr Count mtp_q_heads_per_card = model::qsa_q_heads_per_card;
inline constexpr Count mtp_kv_heads_per_card = model::qsa_kv_heads_per_card;
inline constexpr Count mtp_head_dim = model::qsa_head_dim;
inline constexpr Count mtp_idx_q_heads = model::idx_q_heads;
inline constexpr Count mtp_idx_head_dim = model::idx_head_dim;
inline constexpr Count mtp_idx_compress_ratio = model::idx_compress_ratio;
inline constexpr Count mtp_idx_budget_blocks = model::idx_budget_blocks;
inline constexpr Count mtp_max_idx_blocks = model::max_positions / mtp_idx_compress_ratio;
inline constexpr Count mtp_num_experts = model::num_experts;
inline constexpr Count mtp_top_k_experts = model::top_k_experts;
inline constexpr Count mtp_moe_inter_per_card = model::moe_inter_per_card;
inline constexpr Count mtp_shared_inter_per_card = model::shared_inter_per_card;
inline constexpr Count mtp_split_k_splits = 32U;
inline constexpr Count nvlink_tiles = 8U;
inline constexpr Count nvlink_tile_elems = df2_hidden / nvlink_tiles;
inline constexpr unsigned nvlink_tile_bytes_m1 = static_cast<unsigned>(nvlink_tile_elems * 2U);

static_assert(df2_layers == 5U && df2_block_size == 8U && df2_mask_slots == 7U);
static_assert(model::df2_tap_layers[0] == 19U && model::df2_tap_layers[1] == 23U && model::df2_tap_layers[2] == 27U &&
                  model::df2_tap_layers[3] == 31U && model::df2_tap_layers[4] == 35U,
              "DFlash2 target taps are strictly layers {19, 23, 27, 31, 35}");
static_assert(model::df2_taps_are_valid(), "DFlash2 tap layers must be ascending QSA layers");
static_assert((df2_window & (df2_window - 1U)) == 0U && df2_window == 2048U, "sliding window ring capacity is power-of-two 2,048");
static_assert(df2_split_k_splits * df2_keys_per_split == df2_window && df2_keys_per_split == 64U);
static_assert(df2_conv_k == 2U && df2_conv_group == 16U && df2_conv_groups * df2_conv_group == df2_hidden);
static_assert(df2_kv_heads * df2_split_k_splits == 64U, "DFlash2 Split-K attention maps 1:1 onto 64 CTAs");
static_assert(vocab_total == 248'320U && vocab_per_card == 124'160U && vocab_per_card % 64U == 0U);
static_assert(nvlink_tile_elems == 256U && nvlink_tile_bytes_m1 == 512U);

/**
 * Target hidden-state tap origin for DFlash2. Only `AttnHyperConnectionMix` (`block_input`) exists so tapping
 * `streams_mean` cannot be represented.
 */
enum class TapSource : unsigned char {
	AttnHyperConnectionMix = 0,
};

/**
 * DFlash2 5-layer body weight format. Only `Bf16Only` exists so quantizing the DFlash2 body to INT8 or NVFP4
 * cannot be represented.
 */
enum class Dflash2BodyFormat : unsigned char {
	Bf16Only = 0,
};

/** Full-248K draft `lm_head` representation: 3-plane bit-split exact BF16 or FP8 E4M3 across all 248,320 tokens. */
enum class DraftHeadFormat : unsigned char {
	ScreenedExactBf16 = 0,
	Fp8E4m3Full248k = 1,
};

/** Draft proposal selection mode: greedy argmax or exact temperature sampling with stored `q_i`. */
enum class DraftSamplingMode : unsigned char {
	Greedy = 0,
	Stochastic = 1,
};

/** Within-block causal attention policy for DFlash2 block-8 queries. */
enum class BlockMask : unsigned char {
	Causal = 0,
	Bidirectional = 1,
};

/** Typed handle carrying target `mix` (`block_input`) taps from layers {19, 23, 27, 31, 35}. */
struct TargetMixTap {
	static constexpr TapSource source = TapSource::AttnHyperConnectionMix;
	static constexpr auto tap_layers = model::df2_tap_layers;

	prims::Bf16 const* mix_hidden;
};

/** One candidate vocabulary entry `(score, token_id)`. */
struct DraftCandidate {
	float score;
	unsigned token_id;
};

static_assert(sizeof(DraftCandidate) == 8U && alignof(DraftCandidate) == 4U);

/** Exact per-slot draft distribution (`q_i`) preserved for lossless target rejection sampling. */
struct DraftSlotDistribution {
	DraftCandidate unary[df2_sel_topk];
	float markov_energy[df2_sel_topk];
	float prob_q[df2_sel_topk];
	unsigned chosen_index;
	unsigned chosen_token;
	float chosen_prob_q;
	float total_mass;
};

static_assert(sizeof(DraftSlotDistribution) == 272U);

/** Exact per-step MTP draft distribution over the top-64 merged survivors for lossless rejection sampling. */
struct MtpStepDistribution {
	DraftCandidate candidates[mtp_top_k_merge];
	float prob_q[mtp_top_k_merge];
	unsigned chosen_index;
	unsigned chosen_token;
	float chosen_prob_q;
	float total_mass;
};

/** Per-row screening metadata matching `engine::bake::LmHeadRowMeta` byte-for-byte. */
struct LmHeadRowMetaDevice {
	float scale;
	float l2_err;
	float max_err;
	float row_l2;
	unsigned exception_begin;
	unsigned short exception_count;
	unsigned char max_exp;
	unsigned char pad;
};

/** Exact BF16 escape entry matching `engine::bake::LmHeadException` byte-for-byte. */
struct LmHeadExceptionDevice {
	unsigned short col;
	unsigned short bf16_bits;
};

static_assert(sizeof(LmHeadRowMetaDevice) == 24U && sizeof(LmHeadExceptionDevice) == 4U);

/** One card's 124,160-row 3-plane bit-split exact BF16 `lm_head` shard (128-byte aligned chunk planes). */
struct ScreenedLmHeadShard {
	prims::Chunk const* hi4;
	prims::Chunk const* mid4;
	prims::Chunk const* lo8;
	LmHeadRowMetaDevice const* row_meta;
	LmHeadExceptionDevice const* exceptions;
	unsigned row_offset;
	unsigned pad;
};

/** One card's 124,160-row FP8 E4M3 full-248K draft `lm_head` shard with 128x128 FP32 block scales. */
struct Fp8DraftHeadShard {
	prims::Chunk const* packed_e4m3;
	float const* block_scales;
	unsigned row_offset;
	unsigned pad;
};

/** Strictly BF16 per-layer weights for one of the 5 RadixArk DFlash2 layers (pre-permuted MMA A-fragment tiles). */
struct Dflash2LayerWeights {
	static constexpr Dflash2BodyFormat body_format = Dflash2BodyFormat::Bf16Only;

	prims::Bf16 const* input_layernorm;
	prims::Bf16 const* post_attention_layernorm;
	prims::Chunk const* q_proj;
	prims::Chunk const* k_proj;
	prims::Chunk const* v_proj;
	prims::Chunk const* o_proj;
	prims::Chunk const* attn_delta_proj;
	prims::Chunk const* mlp_gate_proj;
	prims::Chunk const* mlp_up_proj;
	prims::Chunk const* mlp_down_proj;
	prims::Chunk const* mlp_delta_proj;
};

/** Device-resident weight table for RadixArk DFlash2 (`Dflash2Params` carries one pointer to this table). */
struct Dflash2Weights {
	static constexpr Dflash2BodyFormat body_format = Dflash2BodyFormat::Bf16Only;

	prims::Bf16 const* embed_tokens;
	prims::Chunk const* tap_fc;
	prims::Bf16 const* final_norm;
	Dflash2LayerWeights layers[df2_layers];
	ScreenedLmHeadShard screened_head;
	Fp8DraftHeadShard fp8_head;
	prims::Chunk const* selector_hidden_proj;
	prims::Bf16 const* selector_pred_embed;
	prims::Bf16 const* selector_succ_embed;
};

/** Per-expert weight descriptor supporting both Tier A (NVFP4 g16) and Tier B (Official FP8 E4M3 block-128). */
struct MtpExpertWeights {
	prims::Chunk const* gate_w;
	void const* gate_scales;
	float gate_scale_2;
	float pad0;
	prims::Chunk const* up_w;
	void const* up_scales;
	float up_scale_2;
	float pad1;
	prims::Chunk const* down_w;
	void const* down_scales;
	float down_scale_2;
	float pad2;
};

/** Device-resident weight table for Native MTP (`blk.40`: 1 QSA + 256 routed experts + shared expert, TP2 sharded). */
struct MtpWeights {
	prims::Bf16 const* embed_tokens;
	prims::Bf16 const* pre_fc_norm_embedding;
	prims::Bf16 const* pre_fc_norm_hidden;
	prims::Chunk const* fc_proj;
	float const* fc_scales;
	prims::Bf16 const* norm_weight;
	prims::Bf16 const* post_attn_norm;

	prims::Chunk const* q_proj;
	float const* q_scales;
	prims::Chunk const* k_proj;
	float const* k_scales;
	prims::Chunk const* v_proj;
	float const* v_scales;
	prims::Bf16 const* q_norm;
	prims::Bf16 const* k_norm;
	prims::Chunk const* o_proj;
	float const* o_scales;

	prims::Chunk const* idx_qk_proj;
	prims::Bf16 const* idx_q_norm;
	prims::Bf16 const* idx_k_norm;

	prims::Chunk const* router_proj;
	prims::Bf16 const* shared_gate_vec;
	prims::Chunk const* shared_gate_proj;
	float const* shared_gate_scales;
	prims::Chunk const* shared_up_proj;
	float const* shared_up_scales;
	prims::Chunk const* shared_down_proj;
	float const* shared_down_scales;
	MtpExpertWeights const* routed_experts;

	ScreenedLmHeadShard screened_head;
};

/** Trivially copyable device ABI parameter block for `hadal_dflash2_inject_taps` and `hadal_dflash2_draft_block8`. */
struct Dflash2Params {
	Dflash2Weights const* weights;
	prims::Line* workspace;
	TargetMixTap target_taps;
	unsigned const* grammar_mask;
	prims::Chunk* peer_top16_inbox;
	unsigned* peer_sentinel;
	unsigned const* local_sentinel;
	unsigned long long epoch_base;
	unsigned long long seed;
	unsigned request_id;
	unsigned anchor_token;
	unsigned anchor_pos;
	unsigned ring_write_pos;
	unsigned ring_len;
	unsigned inject_count;
	unsigned inject_start_pos;
	unsigned draft_k;
	unsigned nvlink_generation;
	float temperature;
	model::Card card;
	DraftHeadFormat head_format;
	DraftSamplingMode sampling_mode;
	unsigned char pad;
};

/** Trivially copyable device ABI parameter block for `hadal_mtp_kv_catchup` and `hadal_mtp_draft_step_tier_{a,b}`. */
struct MtpParams {
	MtpWeights const* weights;
	prims::Line* workspace;
	prims::Bf16 const* prev_hidden;
	unsigned const* catchup_tokens;
	prims::Bf16 const* catchup_hiddens;
	void* kv_cache_k;
	void* kv_cache_v;
	prims::Bf16* idx_k_cache;
	prims::Bf16* idx_k_tail;
	unsigned const* grammar_mask;
	prims::Chunk* peer_tile_inbox;
	unsigned* peer_tile_flags;
	unsigned const* local_tile_flags;
	prims::Chunk* peer_top64_inbox;
	unsigned* peer_top64_sentinel;
	unsigned const* local_top64_sentinel;
	unsigned long long epoch_base;
	unsigned long long seed;
	unsigned request_id;
	unsigned start_token;
	unsigned start_pos;
	unsigned catchup_count;
	unsigned draft_k;
	unsigned nvlink_generation;
	float temperature;
	model::Card card;
	model::KvFormat kv_format;
	DraftSamplingMode sampling_mode;
	unsigned char pad;
};

static_assert(__is_trivially_copyable(Dflash2Params) && __is_standard_layout(Dflash2Params),
              "Dflash2Params must cross the host/device ABI as plain bytes");
static_assert(__is_trivially_copyable(MtpParams) && __is_standard_layout(MtpParams),
              "MtpParams must cross the host/device ABI as plain bytes");
static_assert(sizeof(Dflash2Params) <= 256U && sizeof(MtpParams) <= 256U, "kernel parameter blocks stay well below the 4 KiB bank");

/** Rounds `value` up to a 128-byte L2 cache line boundary. */
[[nodiscard]] constexpr auto align_line(Count value) -> Count {
	return ((value + 127U) / 128U) * 128U;
}

/** Compile-time sliding-window helper: enforces `W = 2,048` clamping and modulo wrap so out-of-window scatter cannot happen. */
struct SlidingWindowRing {
	static constexpr unsigned capacity = static_cast<unsigned>(df2_window);
	static constexpr unsigned mask = capacity - 1U;

	[[nodiscard]] static constexpr auto valid_len(unsigned ring_len) -> unsigned {
		return ring_len < capacity ? ring_len : capacity;
	}

	[[nodiscard]] static constexpr auto slot_of(unsigned absolute_write_index) -> unsigned {
		return absolute_write_index & mask;
	}

	[[nodiscard]] static constexpr auto inject_window_start(unsigned inject_count) -> unsigned {
		return inject_count > capacity ? (inject_count - capacity) : 0U;
	}

	[[nodiscard]] static constexpr auto inject_window_count(unsigned inject_count) -> unsigned {
		return inject_count > capacity ? capacity : inject_count;
	}
};

static_assert(SlidingWindowRing::valid_len(0U) == 0U && SlidingWindowRing::valid_len(4096U) == 2048U);
static_assert(SlidingWindowRing::inject_window_start(5000U) == 2952U && SlidingWindowRing::inject_window_count(5000U) == 2048U);

/** Compile-time 128-byte-aligned workspace geometry for RadixArk DFlash2 (`W = 2,048` ring + block-8 + top-16 + `q_i`). */
struct Dflash2WorkspaceLayout {
	Count kv_ring_k;
	Count kv_ring_v;
	Count kv_ring_pos;
	Count tap_proj_scratch;
	Count block_hidden;
	Count block_norm;
	Count block_delta;
	Count block_q;
	Count block_k;
	Count block_v;
	Count attn_split_out;
	Count attn_split_lse;
	Count block_sub_out;
	Count mlp_gate_up;
	Count screen_approx;
	Count screen_upper;
	Count cta_top16;
	Count local_top16;
	Count peer_top16;
	Count global_top16;
	Count selector_g;
	Count distributions;
	Count proposed_tokens;
	Count cta_epochs;
	Count total_bytes;
};

struct DraftBumpCursor {
	Count pos = 0U;

	[[nodiscard]] consteval auto alloc(Count bytes) -> Count {
		Count const offset = align_line(pos);
		pos = offset + bytes;
		return offset;
	}
};

[[nodiscard]] consteval auto make_dflash2_workspace_layout() -> Dflash2WorkspaceLayout {
	DraftBumpCursor bump{};

	Count const kv_ring_bytes = df2_layers * df2_window * df2_kv_heads * df2_head_dim * sizeof(prims::Bf16);
	Count const kv_ring_k = bump.alloc(kv_ring_bytes);
	Count const kv_ring_v = bump.alloc(kv_ring_bytes);
	Count const kv_ring_pos = bump.alloc(df2_window * sizeof(unsigned));
	Count const tap_proj_scratch = bump.alloc(df2_window * df2_hidden * sizeof(prims::Bf16));
	Count const block_hidden = bump.alloc(df2_block_size * df2_hidden * sizeof(prims::Bf16));
	Count const block_norm = bump.alloc(df2_block_size * df2_hidden * sizeof(prims::Bf16));
	Count const block_delta = bump.alloc(df2_block_size * df2_hidden * sizeof(prims::Bf16));
	Count const block_q = bump.alloc(df2_block_size * df2_q_heads * df2_head_dim * sizeof(prims::Bf16));
	Count const block_k = bump.alloc(df2_block_size * df2_kv_heads * df2_head_dim * sizeof(prims::Bf16));
	Count const block_v = bump.alloc(df2_block_size * df2_kv_heads * df2_head_dim * sizeof(prims::Bf16));
	Count const attn_split_out = bump.alloc(df2_split_k_splits * df2_block_size * df2_q_heads * df2_head_dim * sizeof(float));
	Count const attn_split_lse = bump.alloc(df2_split_k_splits * df2_block_size * df2_q_heads * 2U * sizeof(float));
	Count const block_sub_out = bump.alloc(df2_block_size * df2_hidden * sizeof(prims::Bf16));
	Count const mlp_gate_up = bump.alloc(df2_block_size * df2_inter * sizeof(prims::Bf16));
	Count const screen_approx = bump.alloc(df2_mask_slots * vocab_per_card * sizeof(float));
	Count const screen_upper = bump.alloc(df2_mask_slots * vocab_per_card * sizeof(float));
	Count const cta_top16 = bump.alloc(64U * df2_mask_slots * df2_sel_topk * sizeof(DraftCandidate));
	Count const local_top16 = bump.alloc(df2_mask_slots * df2_sel_topk * sizeof(DraftCandidate));
	Count const peer_top16 = bump.alloc(df2_mask_slots * df2_sel_topk * sizeof(DraftCandidate));
	Count const global_top16 = bump.alloc(df2_mask_slots * df2_sel_topk * sizeof(DraftCandidate));
	Count const selector_g = bump.alloc(df2_mask_slots * df2_sel_rank * sizeof(float));
	Count const distributions = bump.alloc(df2_mask_slots * sizeof(DraftSlotDistribution));
	Count const proposed_tokens = bump.alloc((df2_mask_slots + 1U) * sizeof(unsigned));
	Count const cta_epochs = bump.alloc(80U * sizeof(unsigned long long));

	return {
	    .kv_ring_k = kv_ring_k,
	    .kv_ring_v = kv_ring_v,
	    .kv_ring_pos = kv_ring_pos,
	    .tap_proj_scratch = tap_proj_scratch,
	    .block_hidden = block_hidden,
	    .block_norm = block_norm,
	    .block_delta = block_delta,
	    .block_q = block_q,
	    .block_k = block_k,
	    .block_v = block_v,
	    .attn_split_out = attn_split_out,
	    .attn_split_lse = attn_split_lse,
	    .block_sub_out = block_sub_out,
	    .mlp_gate_up = mlp_gate_up,
	    .screen_approx = screen_approx,
	    .screen_upper = screen_upper,
	    .cta_top16 = cta_top16,
	    .local_top16 = local_top16,
	    .peer_top16 = peer_top16,
	    .global_top16 = global_top16,
	    .selector_g = selector_g,
	    .distributions = distributions,
	    .proposed_tokens = proposed_tokens,
	    .cta_epochs = cta_epochs,
	    .total_bytes = align_line(bump.pos),
	};
}

inline constexpr Dflash2WorkspaceLayout df2_workspace = make_dflash2_workspace_layout();

static_assert(df2_workspace.kv_ring_v - df2_workspace.kv_ring_k == Count{5} * 1024U * 1024U, "compact W=2048 BF16 K ring is 5 MiB");
static_assert(df2_workspace.total_bytes < model::workspace_bytes / 4U, "DFlash2 workspace fits comfortably in per-card scratch");
static_assert((df2_workspace.total_bytes % 128U) == 0U && (df2_workspace.distributions % 128U) == 0U);

/** Compile-time 128-byte-aligned workspace geometry for Native MTP (`blk.40` catch-up and adaptive k=1..6 loop). */
struct MtpWorkspaceLayout {
	Count fc_local;
	Count fc_peer;
	Count h_in;
	Count q_vec;
	Count q_gate;
	Count idx_q;
	Count idx_scores;
	Count idx_top512;
	Count attn_split_out;
	Count attn_split_lse;
	Count o_local;
	Count o_peer;
	Count post_attn_h;
	Count moe_norm_x;
	Count router_logits;
	Count top8_ids;
	Count top8_weights;
	Count routed_partials;
	Count shared_partial;
	Count moe_local;
	Count moe_peer;
	Count h_out;
	Count screen_approx;
	Count screen_upper;
	Count cta_top64;
	Count local_top64;
	Count peer_top64;
	Count global_top64;
	Count distributions;
	Count proposed_tokens;
	Count cta_epochs;
	Count total_bytes;
};

[[nodiscard]] consteval auto make_mtp_workspace_layout() -> MtpWorkspaceLayout {
	DraftBumpCursor bump{};

	Count const fc_local = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const fc_peer = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const h_in = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const q_vec = bump.alloc(mtp_q_heads_per_card * mtp_head_dim * sizeof(prims::Bf16));
	Count const q_gate = bump.alloc(mtp_q_heads_per_card * mtp_head_dim * sizeof(prims::Bf16));
	Count const idx_q = bump.alloc(mtp_idx_q_heads * mtp_idx_head_dim * sizeof(prims::Bf16));
	Count const idx_scores = bump.alloc(mtp_max_idx_blocks * sizeof(float));
	Count const idx_top512 = bump.alloc(mtp_idx_budget_blocks * sizeof(unsigned));
	Count const attn_split_out = bump.alloc(mtp_split_k_splits * mtp_q_heads_per_card * mtp_head_dim * sizeof(float));
	Count const attn_split_lse = bump.alloc(mtp_split_k_splits * mtp_q_heads_per_card * 2U * sizeof(float));
	Count const o_local = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const o_peer = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const post_attn_h = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const moe_norm_x = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const router_logits = bump.alloc(mtp_num_experts * sizeof(float));
	Count const top8_ids = bump.alloc(mtp_top_k_experts * sizeof(unsigned));
	Count const top8_weights = bump.alloc(mtp_top_k_experts * sizeof(float));
	Count const routed_partials = bump.alloc(mtp_top_k_experts * df2_hidden * sizeof(float));
	Count const shared_partial = bump.alloc(df2_hidden * sizeof(float));
	Count const moe_local = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const moe_peer = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const h_out = bump.alloc(df2_hidden * sizeof(prims::Bf16));
	Count const screen_approx = bump.alloc(vocab_per_card * sizeof(float));
	Count const screen_upper = bump.alloc(vocab_per_card * sizeof(float));
	Count const cta_top64 = bump.alloc(64U * mtp_top_k_merge * sizeof(DraftCandidate));
	Count const local_top64 = bump.alloc(mtp_top_k_merge * sizeof(DraftCandidate));
	Count const peer_top64 = bump.alloc(mtp_top_k_merge * sizeof(DraftCandidate));
	Count const global_top64 = bump.alloc(mtp_top_k_merge * sizeof(DraftCandidate));
	Count const distributions = bump.alloc(mtp_max_k * sizeof(MtpStepDistribution));
	Count const proposed_tokens = bump.alloc((mtp_max_k + 1U) * sizeof(unsigned));
	Count const cta_epochs = bump.alloc(80U * sizeof(unsigned long long));

	return {
	    .fc_local = fc_local,
	    .fc_peer = fc_peer,
	    .h_in = h_in,
	    .q_vec = q_vec,
	    .q_gate = q_gate,
	    .idx_q = idx_q,
	    .idx_scores = idx_scores,
	    .idx_top512 = idx_top512,
	    .attn_split_out = attn_split_out,
	    .attn_split_lse = attn_split_lse,
	    .o_local = o_local,
	    .o_peer = o_peer,
	    .post_attn_h = post_attn_h,
	    .moe_norm_x = moe_norm_x,
	    .router_logits = router_logits,
	    .top8_ids = top8_ids,
	    .top8_weights = top8_weights,
	    .routed_partials = routed_partials,
	    .shared_partial = shared_partial,
	    .moe_local = moe_local,
	    .moe_peer = moe_peer,
	    .h_out = h_out,
	    .screen_approx = screen_approx,
	    .screen_upper = screen_upper,
	    .cta_top64 = cta_top64,
	    .local_top64 = local_top64,
	    .peer_top64 = peer_top64,
	    .global_top64 = global_top64,
	    .distributions = distributions,
	    .proposed_tokens = proposed_tokens,
	    .cta_epochs = cta_epochs,
	    .total_bytes = align_line(bump.pos),
	};
}

inline constexpr MtpWorkspaceLayout mtp_workspace = make_mtp_workspace_layout();

static_assert(mtp_workspace.total_bytes < model::workspace_bytes / 8U, "MTP workspace fits comfortably in per-card scratch");
static_assert((mtp_workspace.total_bytes % 128U) == 0U);

/** Compile-time grid and sm_86 SM resource budgets for all 5 drafter entry kernels. */
inline constexpr unsigned df2_grid_blocks = 64U;
inline constexpr unsigned mtp_catchup_grid_blocks = 64U;
inline constexpr unsigned mtp_draft_grid_blocks = 80U;

inline constexpr prims::Budget df2_inject_budget = {
    .threads = 256,
    .registers_per_thread = 128,
    .shared_bytes = 32 * 1024,
    .blocks_per_sm = 1,
};

inline constexpr prims::Budget df2_draft_budget = {
    .threads = 256,
    .registers_per_thread = 168,
    .shared_bytes = 48 * 1024,
    .blocks_per_sm = 1,
};

inline constexpr prims::Budget mtp_catchup_budget = {
    .threads = 256,
    .registers_per_thread = 128,
    .shared_bytes = 24 * 1024,
    .blocks_per_sm = 1,
};

inline constexpr prims::Budget mtp_draft_budget = {
    .threads = 256,
    .registers_per_thread = 168,
    .shared_bytes = 48 * 1024,
    .blocks_per_sm = 1,
};

static_assert(prims::fits(df2_inject_budget), "DFlash2 inject budget must fit sm_86");
static_assert(prims::fits(df2_draft_budget), "DFlash2 draft budget must fit sm_86");
static_assert(prims::fits(mtp_catchup_budget), "MTP catch-up budget must fit sm_86");
static_assert(prims::fits(mtp_draft_budget), "MTP draft budget must fit sm_86");
static_assert(df2_grid_blocks <= static_cast<unsigned>(prims::sm86.sms * df2_draft_budget.blocks_per_sm),
              "DFlash2 grid must be co-resident on 82 SMs");
static_assert(mtp_draft_grid_blocks <= static_cast<unsigned>(prims::sm86.sms * mtp_draft_budget.blocks_per_sm),
              "MTP draft grid must be co-resident on 82 SMs");

/** Helper for typed workspace slicing from a base byte pointer on host or device. */
#if defined(__CUDA_ARCH__)
#define ENGINE_DRAFT_HD __attribute__((device)) inline
#else
#define ENGINE_DRAFT_HD inline
#endif

template<class T>
[[nodiscard]] ENGINE_DRAFT_HD auto workspace_ptr(prims::Line* base, Count byte_offset) -> T* {
	static_assert(alignof(T) <= alignof(prims::Line), "workspace entries fit within 128-byte line alignment");
	/* SAFETY: every offset in `Dflash2WorkspaceLayout` and `MtpWorkspaceLayout` is 128-byte aligned and non-overlapping. */
	return reinterpret_cast<T*>(base + (byte_offset / sizeof(prims::Line)));
}

template<class T>
[[nodiscard]] ENGINE_DRAFT_HD auto workspace_ptr(prims::Line const* base, Count byte_offset) -> T const* {
	static_assert(alignof(T) <= alignof(prims::Line), "workspace entries fit within 128-byte line alignment");
	/* SAFETY: every offset in `Dflash2WorkspaceLayout` and `MtpWorkspaceLayout` is 128-byte aligned and non-overlapping. */
	return reinterpret_cast<T const*>(base + (byte_offset / sizeof(prims::Line)));
}

#undef ENGINE_DRAFT_HD

}
