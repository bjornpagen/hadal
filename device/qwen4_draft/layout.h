// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time ABI, workspace geometry, resource budgets, and shared draft-head helpers for Qwen4-35B-A3B
// speculative drafters (RadixArk DFlash2 + Native MTP `blk.40`). Uses no standard headers so host modules and
// device translation units share one byte-identical layout.
#pragma once

#include "model.h"
#include "prims/budget.h"
#include "prims/chunk.h"
#include "prims/numeric.h"
#include "qwen4/common.h"
#include "sampling/draw.h"

#if defined(__CUDA_ARCH__)
#include "prims/nvlink.h"
#include "qwen4/lm_head.h"
#endif

namespace engine::device::qwen4_draft {

using Count = model::Count;
using LmHeadRowMetaDevice = qwen4::LmHeadRowMeta;
using LmHeadExceptionDevice = qwen4::LmHeadException;
#if defined(__CUDA_ARCH__)
using qwen4::aligned_ptr;
using qwen4::ws_ptr;
#endif

inline constexpr Count df2_mask_slots = model::df2_block_size - 1U;
inline constexpr unsigned df2_mask_token = static_cast<unsigned>(model::df2_mask_token);
inline constexpr Count df2_gqa_group = model::df2_q_heads / model::df2_kv_heads;
inline constexpr Count df2_kv_dim = model::df2_kv_heads * model::df2_head_dim;
inline constexpr Count df2_sel_topk = model::df2_sel_topk;
inline constexpr Count df2_tap_dim = model::df2_layers * model::hidden;
inline constexpr Count df2_split_k_splits = 32U;
inline constexpr Count df2_keys_per_split = model::df2_window / df2_split_k_splits;
inline constexpr float neg_inf_score = -1.0e30F;
inline constexpr Count vocab_mask_words_32 = (model::vocab_per_card + 31U) / 32U;

inline constexpr Count mtp_max_k = 6U;
inline constexpr Count mtp_top_k_merge = 64U;
inline constexpr Count mtp_max_idx_blocks = model::max_positions / model::idx_compress_ratio;
inline constexpr Count mtp_split_k_splits = 32U;
inline constexpr Count nvlink_tiles = 8U;
inline constexpr Count nvlink_tile_elems = model::hidden / nvlink_tiles;
inline constexpr unsigned nvlink_tile_bytes_m1 = static_cast<unsigned>(nvlink_tile_elems * 2U);

static_assert(model::df2_layers == 5U && model::df2_block_size == 8U && df2_mask_slots == 7U && model::df2_taps_are_valid());
static_assert((model::df2_window & (model::df2_window - 1U)) == 0U && model::df2_window == 2048U && df2_keys_per_split == 64U);
static_assert(model::df2_conv_k == 2U && model::df2_conv_group == 16U && model::df2_conv_groups * model::df2_conv_group == model::hidden &&
              model::df2_conv_proj_rows == 512U && model::df2_kv_heads * df2_split_k_splits == 64U);
static_assert(model::vocab == 248'320U && model::vocab_per_card == 124'160U && model::vocab_per_card % 64U == 0U &&
              nvlink_tile_elems == 256U && nvlink_tile_bytes_m1 == 512U);

enum class TapSource : unsigned char { AttnHyperConnectionMix = 0 };
enum class Dflash2BodyFormat : unsigned char { Bf16Only = 0 };
enum class DraftSamplingMode : unsigned char { Greedy = 0, Stochastic = 1 };
enum class BlockMask : unsigned char { Causal = 0, Bidirectional = 1 };

struct TargetMixTap {
	static constexpr TapSource source = TapSource::AttnHyperConnectionMix;
	static constexpr auto tap_layers = model::df2_tap_layers;
	prims::Bf16 const* mix_hidden;
	unsigned tap_stride_rows, pad;
};

struct DraftCandidate {
	float score;
	unsigned token_id;
};
static_assert(sizeof(DraftCandidate) == 8U && alignof(DraftCandidate) == 4U);

[[nodiscard]] constexpr auto ranks_before(DraftCandidate a, DraftCandidate b) -> bool {
	return a.score > b.score || (a.score == b.score && a.token_id < b.token_id);
}

struct DraftSlotDistribution {
	DraftCandidate unary[df2_sel_topk];
	float markov_energy[df2_sel_topk], prob_q[df2_sel_topk];
	unsigned chosen_index, chosen_token;
	float chosen_prob_q, total_mass;
};
static_assert(sizeof(DraftSlotDistribution) == 272U);

struct MtpStepDistribution {
	DraftCandidate candidates[mtp_top_k_merge];
	float prob_q[mtp_top_k_merge];
	unsigned chosen_index, chosen_token;
	float chosen_prob_q, total_mass;
};

struct ScreenedLmHeadShard {
	prims::Chunk const *hi4, *mid4, *lo8;
	LmHeadRowMetaDevice const* row_meta;
	LmHeadExceptionDevice const* exceptions;
	unsigned row_offset, pad;
};

struct Dflash2LayerWeights {
	static constexpr Dflash2BodyFormat body_format = Dflash2BodyFormat::Bf16Only;
	prims::Bf16 const *input_layernorm, *post_attention_layernorm, *q_norm, *k_norm;
	prims::Chunk const *q_proj, *k_proj, *v_proj, *o_proj;
	prims::Bf16 const* attn_base_kernel;
	prims::Chunk const *attn_kernel_proj, *mlp_gate_proj, *mlp_up_proj, *mlp_down_proj;
	prims::Bf16 const* mlp_base_kernel;
	prims::Chunk const* mlp_kernel_proj;
};

struct Dflash2Weights {
	static constexpr Dflash2BodyFormat body_format = Dflash2BodyFormat::Bf16Only;
	prims::Bf16 const* embed_tokens;
	prims::Chunk const* tap_fc;
	prims::Bf16 const *hidden_norm, *final_norm;
	Dflash2LayerWeights layers[model::df2_layers];
	ScreenedLmHeadShard screened_head;
	prims::Chunk const* selector_hidden_proj;
	prims::Bf16 const *selector_pred_embed, *selector_succ_embed;
	unsigned selector_succ_row_offset, pad;
};

struct MtpHcWeights {
	prims::Bf16 const* norm_weight;
	prims::Chunk const* w_down;
	float const* w_down_scales;
	prims::Chunk const* w_up;
	float const* w_up_scales;
	prims::Bf16 const* w_inj;
};

struct MtpWeights {
	prims::Bf16 const *embed_tokens, *pre_fc_norm_embedding, *pre_fc_norm_hidden;
	prims::Chunk const* fc_embedding;
	float const* fc_embedding_scales;
	prims::Chunk const* fc_hidden;
	float const* fc_hidden_scales;
	MtpHcWeights attn_hc, mlp_hc, final_hc;
	prims::Chunk const* q_proj;
	float const* q_scales;
	prims::Chunk const* k_proj;
	float const* k_scales;
	prims::Chunk const* v_proj;
	float const* v_scales;
	prims::Bf16 const *q_norm, *k_norm;
	prims::Chunk const* o_proj;
	float const* o_scales;
	prims::Chunk const* idx_qk_proj;
	prims::Bf16 const *idx_q_norm, *idx_k_norm;
	prims::Chunk const* router_proj;
	prims::Bf16 const* shared_gate_vec;
	prims::Chunk const* shared_gate_proj;
	float const* shared_gate_scales;
	prims::Chunk const* shared_up_proj;
	float const* shared_up_scales;
	prims::Chunk const* shared_down_proj;
	float const* shared_down_scales;
	prims::Chunk const* expert_gate_w;
	void const* expert_gate_scales;
	float const* expert_gate_scale2;
	prims::Chunk const* expert_up_w;
	void const* expert_up_scales;
	float const* expert_up_scale2;
	prims::Chunk const* expert_down_w;
	void const* expert_down_scales;
	float const* expert_down_scale2;
	ScreenedLmHeadShard screened_head;
};

struct Dflash2Params {
	Dflash2Weights const* weights;
	prims::Line *workspace, *peer_workspace;
	TargetMixTap target_taps;
	unsigned const* grammar_mask;
	int* draft_tokens_out;
	sampling::Candidate* draft_candidates_out;
	unsigned* peer_sentinel;
	unsigned const* local_sentinel;
	unsigned long long epoch_base, seed;
	unsigned request_id, anchor_token, anchor_pos, ring_write_pos, ring_len, inject_count, inject_start_pos, draft_k, nvlink_generation;
	float temperature;
	model::Card card;
	DraftSamplingMode sampling_mode;
	unsigned char pad[2];
};

struct MtpParams {
	MtpWeights const* weights;
	prims::Line *workspace, *peer_workspace;
	prims::Bf16 const* prev_hc_stream;
	unsigned const* catchup_tokens;
	prims::Bf16 const* catchup_hc_streams;
	void* kv_pool;
	prims::Bf16 *idx_k_pool, *idx_k_tail;
	unsigned const *block_tables, *grammar_mask;
	int* draft_tokens_out;
	sampling::Candidate* draft_candidates_out;
	unsigned* peer_tile_flags;
	unsigned const* local_tile_flags;
	unsigned* peer_top64_sentinel;
	unsigned const* local_top64_sentinel;
	unsigned long long epoch_base, seed;
	unsigned request_id, slot, start_token, start_pos, catchup_count, draft_k, nvlink_generation;
	float temperature;
	model::Card card;
	model::KvFormat kv_format;
	DraftSamplingMode sampling_mode;
	unsigned char pad;
};

static_assert(__is_trivially_copyable(Dflash2Params) && __is_standard_layout(Dflash2Params) && sizeof(Dflash2Params) <= 256U &&
              __is_trivially_copyable(MtpParams) && __is_standard_layout(MtpParams) && sizeof(MtpParams) <= 256U);

struct SlidingWindowRing {
	static constexpr unsigned capacity = static_cast<unsigned>(model::df2_window);
	static constexpr unsigned mask = capacity - 1U;
	[[nodiscard]] static constexpr auto valid_len(unsigned ring_len) -> unsigned { return ring_len < capacity ? ring_len : capacity; }
	[[nodiscard]] static constexpr auto slot_of(unsigned abs_idx) -> unsigned { return abs_idx & mask; }
	[[nodiscard]] static constexpr auto inject_window_start(unsigned n) -> unsigned { return n > capacity ? (n - capacity) : 0U; }
	[[nodiscard]] static constexpr auto inject_window_count(unsigned n) -> unsigned { return n > capacity ? capacity : n; }
};
static_assert(SlidingWindowRing::valid_len(4096U) == 2048U && SlidingWindowRing::inject_window_start(5000U) == 2952U);

struct Dflash2WorkspaceLayout {
	Count kv_ring_k, kv_ring_v, kv_ring_pos, tap_proj_scratch;
	Count block_hidden, block_norm, block_delta, block_q, block_k, block_v;
	Count attn_split_out, attn_split_lse, block_sub_out, mlp_gate_up;
	Count screen_approx, screen_upper, cta_top16, local_top16, peer_top16, global_top16;
	Count selector_g, local_bilinear, peer_bilinear, distributions, proposed_tokens, cta_epochs, total_bytes;
};

[[nodiscard]] consteval auto make_dflash2_workspace_layout() -> Dflash2WorkspaceLayout {
	qwen4::BumpCursor b{};
	constexpr Count bf = sizeof(prims::Bf16), f32 = sizeof(float), blk = model::df2_block_size, H = model::hidden;
	constexpr Count kv_bytes = model::df2_layers * model::df2_window * df2_kv_dim * bf, top16_b = df2_mask_slots * df2_sel_topk * sizeof(DraftCandidate);
	Dflash2WorkspaceLayout l{};
	l.kv_ring_k = b.reserve(kv_bytes);                                            l.kv_ring_v = b.reserve(kv_bytes);
	l.kv_ring_pos = b.reserve(model::df2_window * sizeof(unsigned));              l.tap_proj_scratch = b.reserve(model::df2_window * H * bf);
	l.block_hidden = b.reserve(blk * H * bf);                                     l.block_norm = b.reserve(blk * H * bf);
	l.block_delta = b.reserve(blk * model::df2_conv_proj_rows * bf);              l.block_q = b.reserve(blk * model::df2_q_heads * model::df2_head_dim * bf);
	l.block_k = b.reserve(blk * df2_kv_dim * bf);                                 l.block_v = b.reserve(blk * df2_kv_dim * bf);
	l.attn_split_out = b.reserve(df2_split_k_splits * blk * model::df2_q_heads * model::df2_head_dim * f32);
	l.attn_split_lse = b.reserve(df2_split_k_splits * blk * model::df2_q_heads * 2U * f32);
	l.block_sub_out = b.reserve(blk * H * bf);                                    l.mlp_gate_up = b.reserve(blk * model::df2_inter * bf);
	l.screen_approx = b.reserve(df2_mask_slots * model::vocab_per_card * f32);    l.screen_upper = b.reserve(df2_mask_slots * model::vocab_per_card * f32);
	l.cta_top16 = b.reserve(64U * top16_b);                                       l.local_top16 = b.reserve(top16_b);
	l.peer_top16 = b.reserve(top16_b);                                            l.global_top16 = b.reserve(top16_b);
	l.selector_g = b.reserve(df2_mask_slots * model::df2_sel_rank * f32);         l.local_bilinear = b.reserve(df2_sel_topk * f32);
	l.peer_bilinear = b.reserve(df2_sel_topk * f32);                              l.distributions = b.reserve(df2_mask_slots * sizeof(DraftSlotDistribution));
	l.proposed_tokens = b.reserve((df2_mask_slots + 1U) * sizeof(unsigned));      l.cta_epochs = b.reserve(80U * sizeof(unsigned long long));
	l.total_bytes = b.total_bytes();
	return l;
}

inline constexpr Dflash2WorkspaceLayout df2_workspace = make_dflash2_workspace_layout();
static_assert(df2_workspace.kv_ring_v - df2_workspace.kv_ring_k == Count{5} * 1024U * 1024U &&
              df2_workspace.total_bytes < model::workspace_bytes / 4U && (df2_workspace.total_bytes % 128U) == 0U);

struct MtpWorkspaceLayout {
	Count e_proj, hc_stream, hc_norm, hc_z, hc_inj, sub_in, q_vec, q_gate, idx_q, idx_scores, idx_top512;
	Count attn_split_out, attn_split_lse, o_local, o_peer, router_logits, top8_ids, top8_weights;
	Count expert_inter, shared_gate_scalar, routed_partials, shared_partial, moe_local, moe_peer, h_out;
	Count screen_approx, screen_upper, cta_top64, local_top64, peer_top64, global_top64;
	Count distributions, proposed_tokens, cta_epochs, total_bytes;
};

[[nodiscard]] consteval auto make_mtp_workspace_layout() -> MtpWorkspaceLayout {
	qwen4::BumpCursor b{};
	constexpr Count bf = sizeof(prims::Bf16), f32 = sizeof(float), H = model::hidden, top64_b = mtp_top_k_merge * sizeof(DraftCandidate);
	MtpWorkspaceLayout l{};
	l.e_proj = b.reserve(H * bf);                                                         l.hc_stream = b.reserve(model::hc_hidden * bf);
	l.hc_norm = b.reserve(model::hc_hidden * bf);                                         l.hc_z = b.reserve(model::hc_lowrank * bf);
	l.hc_inj = b.reserve(model::hc_count * f32);                                          l.sub_in = b.reserve(H * bf);
	l.q_vec = b.reserve(model::qsa_q_heads_per_card * model::qsa_head_dim * bf);          l.q_gate = b.reserve(model::qsa_q_heads_per_card * model::qsa_head_dim * bf);
	l.idx_q = b.reserve(model::idx_q_heads * model::idx_head_dim * bf);                   l.idx_scores = b.reserve(mtp_max_idx_blocks * sizeof(unsigned));
	l.idx_top512 = b.reserve(model::idx_budget_blocks * sizeof(unsigned));
	l.attn_split_out = b.reserve(mtp_split_k_splits * model::qsa_q_heads_per_card * model::qsa_head_dim * f32);
	l.attn_split_lse = b.reserve(mtp_split_k_splits * model::qsa_q_heads_per_card * 2U * f32);
	l.o_local = b.reserve(H * bf);                                                        l.o_peer = b.reserve(H * bf);
	l.router_logits = b.reserve(model::num_experts * f32);                                l.top8_ids = b.reserve(model::top_k_experts * sizeof(unsigned));
	l.top8_weights = b.reserve(model::top_k_experts * f32);                               l.expert_inter = b.reserve((model::top_k_experts + 1U) * model::moe_inter_per_card * bf);
	l.shared_gate_scalar = b.reserve(f32);                                                l.routed_partials = b.reserve(model::top_k_experts * H * f32);
	l.shared_partial = b.reserve(H * f32);                                                l.moe_local = b.reserve(H * bf);
	l.moe_peer = b.reserve(H * bf);                                                       l.h_out = b.reserve(H * bf);
	l.screen_approx = b.reserve(model::vocab_per_card * f32);                             l.screen_upper = b.reserve(model::vocab_per_card * f32);
	l.cta_top64 = b.reserve(64U * top64_b);                                               l.local_top64 = b.reserve(top64_b);
	l.peer_top64 = b.reserve(top64_b);                                                    l.global_top64 = b.reserve(top64_b);
	l.distributions = b.reserve(mtp_max_k * sizeof(MtpStepDistribution));                 l.proposed_tokens = b.reserve((mtp_max_k + 1U) * sizeof(unsigned));
	l.cta_epochs = b.reserve(80U * sizeof(unsigned long long));                           l.total_bytes = b.total_bytes();
	return l;
}

inline constexpr MtpWorkspaceLayout mtp_workspace = make_mtp_workspace_layout();
static_assert(mtp_workspace.total_bytes < model::workspace_bytes / 8U && (mtp_workspace.total_bytes % 128U) == 0U);

inline constexpr unsigned df2_grid_blocks = 64U, mtp_catchup_grid_blocks = 64U, mtp_draft_grid_blocks = 80U;

inline constexpr prims::Budget df2_inject_budget = {.threads = 256, .registers_per_thread = 128, .shared_bytes = 32 * 1024, .blocks_per_sm = 1};
inline constexpr prims::Budget df2_draft_budget = {.threads = 256, .registers_per_thread = 168, .shared_bytes = 48 * 1024, .blocks_per_sm = 1};
inline constexpr prims::Budget mtp_catchup_budget = {.threads = 256, .registers_per_thread = 128, .shared_bytes = 24 * 1024, .blocks_per_sm = 1};
inline constexpr prims::Budget mtp_draft_budget = {.threads = 256, .registers_per_thread = 168, .shared_bytes = 48 * 1024, .blocks_per_sm = 1};

static_assert(prims::fits(df2_inject_budget) && prims::fits(df2_draft_budget) && prims::fits(mtp_catchup_budget) &&
              prims::fits(mtp_draft_budget) && df2_grid_blocks <= static_cast<unsigned>(prims::sm86.sms) &&
              mtp_draft_grid_blocks <= static_cast<unsigned>(prims::sm86.sms));

#if defined(__CUDA_ARCH__)

__attribute__((device, always_inline)) inline void load_bf16_vec_256(prims::Bf16* dst, prims::Bf16 const* src, unsigned n, unsigned tid) {
	unsigned const chunks = n >> 3U;
	prims::SharedAddress const dst_addr = prims::shared_address(dst);
	auto const* const src_chunks = aligned_ptr<prims::Chunk>(src);
	auto const reused = prims::policy<prims::Eviction::Last>();
	for (unsigned c = tid; c < chunks; c += 256U) {
		prims::store_shared(dst_addr.plus(c * 16U), prims::load(src_chunks + c, reused));
	}
	prims::sync_block();
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto make_lm_head_planes(ScreenedLmHeadShard const& s) -> qwen4::LmHeadPlanes {
	return {.hi4 = s.hi4, .mid4 = s.mid4, .lo8 = s.lo8, .row_meta = s.row_meta, .exceptions = s.exceptions, .row_offset = s.row_offset};
}

/** Shared screened exact 248K `lm_head` CTA pass for both DFlash2 (`TopK=16`) and Native MTP (`TopK=64`). */
template<unsigned TopK>
__attribute__((device, always_inline)) inline void
screen_draft_slot(qwen4::LmHeadPlanes const& planes, prims::Bf16 const* act_vec, unsigned cta, unsigned const* mask, float* approx,
                  float* upper, DraftCandidate* top_buf, DraftCandidate* cta_out, double* l1_warp, double* l2_warp, float* rms_partials,
                  unsigned tid, unsigned warp, unsigned ln, qwen4::BlockSync& sync) {
	constexpr unsigned rows_per_cta = static_cast<unsigned>(model::vocab_per_card / 64U);
	constexpr DraftCandidate sentinel = {.score = neg_inf_score, .token_id = 0xffffffffU};
	qwen4::screen_and_rescore_cta<TopK>(
	    planes, act_vec, cta * rows_per_cta, (cta + 1U) * rows_per_cta, approx, upper, top_buf, cta_out, l1_warp, l2_warp, rms_partials,
	    tid, warp, ln, sync, sentinel, neg_inf_score,
	    [&] __attribute__((always_inline)) (unsigned lr, unsigned gr) -> bool { return qwen4::warp_token_allowed(mask, lr, gr, ln); },
	    [] __attribute__((always_inline)) (unsigned, unsigned) -> float { return 0.0F; });
}

/** Shared deterministic Greedy / Philox-CDF Stochastic sampler over `TopK` candidates (zero `.local` spills). */
template<unsigned TopK>
__attribute__((device, always_inline)) inline void
sample_draft_topk(float const* scores, DraftCandidate const* cands, DraftSamplingMode mode, float temperature, unsigned long long seed,
                  unsigned request_id, unsigned position, unsigned step, double* weights_smem, float* prob_q_out, unsigned& chosen_idx_out,
                  unsigned& chosen_tok_out, float& chosen_prob_out, float& total_mass_out) {
	unsigned chosen = 0U;
	if (mode == DraftSamplingMode::Greedy) {
		float best_s = scores[0];
		unsigned best_tok = cands[0].token_id;
		for (unsigned c = 1U; c < TopK; ++c) {
			if (scores[c] > best_s || (scores[c] == best_s && cands[c].token_id < best_tok)) { best_s = scores[c]; best_tok = cands[c].token_id; chosen = c; }
		}
		for (unsigned c = 0U; c < TopK; ++c) { prob_q_out[c] = c == chosen ? 1.0F : 0.0F; }
		chosen_idx_out = chosen; chosen_tok_out = best_tok; chosen_prob_out = 1.0F; total_mass_out = 1.0F;
		return;
	}
	float max_s = scores[0];
	for (unsigned c = 1U; c < TopK; ++c) { max_s = __builtin_fmaxf(max_s, scores[c]); }
	double const inv_t = 1.0 / static_cast<double>(temperature);
	double total_z = 0.0;
	for (unsigned c = 0U; c < TopK; ++c) {
		double const wc = cands[c].token_id < static_cast<unsigned>(model::sampled_vocabulary)
		                      ? sampling::exp_nonpositive(static_cast<double>(scores[c] - max_s) * inv_t) : 0.0;
		weights_smem[c] = wc; total_z += wc;
	}
	double const target = sampling::uniform(sampling::Key{
	    .seed = seed, .request = request_id, .position = position, .step = step, .purpose = sampling::Purpose::Draft}) * total_z;
	double cum = weights_smem[0];
	while (chosen + 1U < TopK && !(target < cum)) { cum += weights_smem[++chosen]; }
	for (unsigned c = 0U; c < TopK; ++c) { prob_q_out[c] = static_cast<float>(weights_smem[c] / total_z); }
	chosen_idx_out = chosen; chosen_tok_out = cands[chosen].token_id; chosen_prob_out = prob_q_out[chosen]; total_mass_out = static_cast<float>(total_z);
}

#endif

}
