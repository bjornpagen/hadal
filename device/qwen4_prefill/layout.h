// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time workspace geometry, closed execution mode vocabularies, and POD ABI descriptors for the Qwen4-35B-A3B
// 10K-1M prefill engine on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3). All model shapes derive solely from `device/model.h`.
#pragma once

#include "model.h"
#include "prims/budget.h"
#include "prims/chunk.h"
#include "prims/numeric.h"
#include "qwen4/common.h"
#include "qwen4/lm_head.h"
#include "sampling/draw.h"

namespace engine::device::qwen4_prefill {

using uint8_t = unsigned char;
using uint16_t = unsigned short;
using uint32_t = unsigned;
using uint64_t = unsigned long long;
static_assert(sizeof(uint8_t) == 1 && sizeof(uint16_t) == 2 && sizeof(uint32_t) == 4 && sizeof(uint64_t) == 8);

using model::prefill_workspace;
inline constexpr model::Count lm_head_top_k = model::prefill_top_k;
static_assert(sizeof(sampling::Candidate) == model::prefill_candidate_bytes && lm_head_top_k == sampling::top_k_bound);
static_assert(sizeof(prims::Bf16) == 2 && sizeof(float) == 4);
static_assert(prefill_workspace.local_out.bytes == model::prefill_max_chunk_tokens * model::hidden * sizeof(prims::Bf16) &&
              prefill_workspace.moe_gate_buf.bytes == prefill_workspace.local_out.bytes &&
              prefill_workspace.moe_peer_rx.bytes == prefill_workspace.local_out.bytes &&
              prefill_workspace.hc_z_scratch.offset + prefill_workspace.hc_z_scratch.bytes <= prefill_workspace.moe_peer_rx.offset);

struct NormShared { alignas(128) float warp_scratch[32]; };
struct GdnAbShared { alignas(128) float warp_acc[8][16][8]; };
struct LmHeadShared {
	alignas(128) prims::Bf16 x_smem[model::hidden];
	alignas(128) sampling::Candidate cta_top64[lm_head_top_k], tmp_top64[lm_head_top_k];
	alignas(128) sampling::Survivors surv;
	alignas(16) double warp_l1[8], warp_l2[8];
	qwen4::ScreenScore scores[model::divide_up(model::vocab_per_card, model::sm86_sms)];
};

inline constexpr prims::Budget organ_norm_budget{.threads = 256, .registers_per_thread = 64, .shared_bytes = sizeof(NormShared), .blocks_per_sm = 2},
    organ_ab_budget{.threads = 256, .registers_per_thread = 96, .shared_bytes = sizeof(GdnAbShared), .blocks_per_sm = 2},
    organ_lm_head_budget{.threads = 256, .registers_per_thread = 128, .shared_bytes = sizeof(LmHeadShared), .blocks_per_sm = 1};
static_assert(alignof(NormShared) == 128 && alignof(GdnAbShared) == 128 && alignof(LmHeadShared) == 128);
static_assert(model::hidden == 2048 && sizeof(LmHeadShared::x_smem) == organ_lm_head_budget.threads * sizeof(prims::Chunk));

inline constexpr int gemm_m_tile = 128, gemm_n_tile = 128, gemm_k_tile = 64, gemm_stages = 3, moe_grouped_m_tile = 64;
inline constexpr int wy_chunk_size = 32, fa2_q_rows = 64, fa2_kv_tile = 32;
inline constexpr model::Count qsa_max_compressed_blocks = model::max_positions / model::idx_compress_ratio;

static_assert(model::prefill_max_chunk_tokens % static_cast<model::Count>(gemm_m_tile) == 0 &&
              model::prefill_max_chunk_tokens % static_cast<model::Count>(fa2_q_rows) == 0 &&
              model::prefill_max_chunk_tokens % static_cast<model::Count>(wy_chunk_size) == 0 &&
              fa2_kv_tile % static_cast<int>(model::idx_compress_ratio) == 0);

enum class GemmOp : uint8_t {
	GdnQkv, GdnZ, QsaQGate, QsaK, QsaV, QsaIdxQk, AttnOut, SharedGate, SharedUp, SharedDown, HcDown, HcUpLane, PleKey, PleVal, Router,
};
enum class MoeProjKind : uint8_t { Gate, Up, Down };
enum class HcInjectMode : uint8_t { ComputeInject, SkipInject };

using PrefillLmHeadRowMeta = engine::device::qwen4::LmHeadRowMeta;
using PrefillLmHeadException = engine::device::qwen4::LmHeadException;

struct alignas(2) GemmSchedule {
	uint8_t n_tiles, k_tiles;
	GemmOp op;
	model::DenseFormat format;
};

template<model::Count N, model::Count K>
[[nodiscard]] consteval auto dense_schedule(GemmOp op, model::DenseFormat format) -> GemmSchedule {
	static_assert(N > 0 && K > 0 && N % gemm_n_tile == 0 && K % gemm_k_tile == 0);
	static_assert(N / gemm_n_tile < 256 && K / gemm_k_tile < 256);
	return {.n_tiles = N / gemm_n_tile, .k_tiles = K / gemm_k_tile, .op = op, .format = format};
}

namespace detail {
using enum GemmOp;
using enum model::DenseFormat;
inline constexpr GemmSchedule schedules[] = {
    dense_schedule<model::gdn_conv_channels_per_card, model::hidden>(GdnQkv, Int8PerChan),
    dense_schedule<model::gdn_v_heads_per_card * model::gdn_head_dim, model::hidden>(GdnZ, Int8PerChan),
    dense_schedule<2 * model::qsa_q_heads_per_card * model::qsa_head_dim, model::hidden>(QsaQGate, Int8PerChan),
    dense_schedule<model::qsa_kv_heads_per_card * model::qsa_head_dim, model::hidden>(QsaK, Int8PerChan),
    dense_schedule<model::qsa_kv_heads_per_card * model::qsa_head_dim, model::hidden>(QsaV, Int8PerChan),
    dense_schedule<(model::idx_q_heads + model::idx_kv_heads) * model::idx_head_dim, model::hidden>(QsaIdxQk, Bf16),
    dense_schedule<model::hidden, model::qsa_q_heads_per_card * model::qsa_head_dim>(AttnOut, Int8PerChan),
    dense_schedule<model::shared_inter_per_card, model::hidden>(SharedGate, Int8PerChan),
    dense_schedule<model::shared_inter_per_card, model::hidden>(SharedUp, Int8PerChan),
    dense_schedule<model::hidden, model::shared_inter_per_card>(SharedDown, Int8PerChan),
    dense_schedule<model::hc_lowrank, model::hc_hidden>(HcDown, Int8PerChan),
    dense_schedule<model::hidden, model::hc_lowrank>(HcUpLane, Int8PerChan),
    dense_schedule<model::hc_hidden, model::hidden>(PleKey, Bf16),
    dense_schedule<model::hidden, model::hidden>(PleVal, Bf16),
    dense_schedule<model::num_experts, model::hidden>(Router, Bf16),
};
static_assert([] {
	unsigned i = 0;
	for (auto const& entry : schedules) { if (static_cast<unsigned>(entry.op) != i++) { return false; } }
	return true;
}());
}

[[nodiscard]] constexpr auto gemm_schedule(GemmOp op) -> GemmSchedule { return detail::schedules[static_cast<unsigned>(op)]; }

struct PrefillParams {
	uint32_t chunk_tokens;
	GemmOp gemm_op;
	prims::Chunk const* weights;
	prims::Bf16 const* activations;
	prims::Bf16* output;
	float const* epilogue_scales;
};

struct PrefillMoeGroupedParams {
	uint32_t sub_tokens;
	MoeProjKind proj;
	uint8_t reserved[3];
	uint32_t const *csr_offsets, *csr_tile_prefix, *csr_rows;
	prims::Chunk const* all_experts_w;
	prims::E4m3 const* all_experts_scales;
	float const* all_experts_scale2;
	prims::Bf16 const* activations;
	prims::Bf16* output;
};

struct GdnWyParams {
	uint32_t chunk_tokens;
	prims::Bf16 const *qkv, *z, *a, *b, *conv_weight;
	prims::Bf16* conv_state;
	float const *a_log, *dt_bias;
	prims::Bf16 const* norm_weight;
	float* recurrent_state;
	prims::Bf16* out;
};

struct QsaFa2Params {
	uint32_t chunk_tokens, pos0, kv_len, qsa_layer, slot;
	prims::Bf16 const *q_gate, *k_in, *v_in, *q_norm_weight, *k_norm_weight, *idx_qk_in, *idx_q_norm_weight, *idx_k_norm_weight;
	void* kv_pool;
	prims::Bf16 *idx_k_pool, *idx_k_tail;
	uint32_t const* block_tables;
	uint32_t* idx_scores_ws;
	uint32_t* phase_sync_counter;
	prims::Bf16* out;
};

struct PrefillEmbedParams {
	uint32_t chunk_tokens, reserved0;
	prims::Bf16 const* embed_tokens;
	uint32_t const* token_ids;
	prims::Bf16* hc_streams;
};

struct PrefillHcNormParams {
	uint32_t chunk_tokens;
	HcInjectMode inject_mode;
	uint8_t reserved[3];
	prims::Bf16 const *hc_streams, *norm_weights, *w_inj;
	prims::Bf16* hc_norm_out;
	float* hc_inj_out;
};

struct PrefillHcZParams {
	uint32_t chunk_tokens, reserved0;
	prims::Bf16* hc_z;
};

struct PrefillHcLaneParams {
	uint32_t chunk_tokens, lane_c;
	prims::Bf16 const* hc_norm;
	float* sub_in_f32;
	prims::Bf16 *lane, *df2_tap_out;
};

struct PrefillHcInjectParams {
	// The peer cannot send MoE until it acquires our attention publication after the last attention scratch read.
	enum class Inbox : uint32_t { Attention = prefill_workspace.moe_gate_buf.offset, Moe = prefill_workspace.moe_peer_rx.offset };

	uint32_t chunk_tokens, nvlink_generation;
	prims::Bf16 *local_out, *peer_out_dst;
	prims::Bf16 const* local_peer_rx;
	uint32_t* peer_flags;
	uint32_t const* local_flags;
	float const* hc_inj;
	prims::Bf16* hc_streams;
};

struct PrefillPleParams {
	uint32_t chunk_tokens, slot;
	float ple_weight_scale;
	prims::E4m3 const* ple_staging_host;
	prims::Bf16 *ple_staging_bf16, *ple_k_and_conv_in;
	prims::Bf16 const* ple_v;
	float* ple_sig_g;
	prims::Bf16 const *k_norm, *q_norm, *conv_norm, *conv_weight;
	prims::Bf16 *ple_conv_states, *hc_streams;
};

struct PrefillGdnAbParams {
	uint32_t chunk_tokens, reserved0;
	prims::Bf16 const* sub_in;
	prims::Chunk const *a_proj, *b_proj;
	prims::Bf16 *a_out, *b_out;
};

struct PrefillMoeRouteParams {
	uint32_t sub_tokens;
	model::Card card;
	prims::Bf16 const* router_logits;
	qwen4::StepResults* results;
	float* top8_weights;
	uint32_t *csr_offsets, *csr_tile_prefix, *csr_rows;
};

struct PrefillSwigluParams {
	uint64_t total_elems;
	prims::Bf16* gate_in_out;
	prims::Bf16 const* up_in;
};

struct PrefillMoeCombineParams {
	PrefillHcInjectParams inject;
	prims::Bf16 const *sub_in, *shared_gate_vec, *shared_out, *slot_out;
	float const* top8_weights;
};

struct PrefillLmHeadParams {
	prims::Bf16 const* h_final;
	prims::Chunk const *hi4, *mid4, *lo8;
	PrefillLmHeadRowMeta const* row_meta;
	PrefillLmHeadException const* exceptions;
	uint32_t const *grammar_mask, *presence_bitset;
	float presence_penalty;
	model::Card card;
	uint32_t slot, position, nvlink_generation;
	uint32_t* phase_sync_counter;
	sampling::Candidate *cta_top64, *sampler_inbox;
	uint32_t* sampler_flag;
	sampling::Rule rule;
	qwen4::StepResults* results;
	qwen4::ScoreOutput score_output;
	qwen4::LogitWork work;
};

template<class... T>
inline constexpr bool all_pod_abi = ((__is_trivially_copyable(T) && __is_standard_layout(T)) && ...);

static_assert(all_pod_abi<PrefillParams, PrefillMoeGroupedParams, GdnWyParams, QsaFa2Params, PrefillEmbedParams,
                          PrefillHcNormParams, PrefillHcZParams, PrefillHcLaneParams, PrefillHcInjectParams, PrefillPleParams,
                          PrefillGdnAbParams, PrefillMoeRouteParams, PrefillSwigluParams, PrefillMoeCombineParams, PrefillLmHeadParams>);

}
