// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time workspace geometry, closed execution mode vocabularies, and POD ABI descriptors for the Qwen4-35B-A3B
// 10K-1M prefill engine on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3). All model shapes derive solely from `device/model.h`.
#pragma once

#include "model.h"
#include "prims/chunk.h"
#include "prims/numeric.h"
#include "qwen4/common.h"
#include "sampling/draw.h"

namespace engine::device::qwen4_prefill {

using uint8_t = unsigned char;
using uint16_t = unsigned short;
using uint32_t = unsigned;
using uint64_t = unsigned long long;
static_assert(sizeof(uint8_t) == 1 && sizeof(uint16_t) == 2 && sizeof(uint32_t) == 4 && sizeof(uint64_t) == 8);

[[nodiscard]] constexpr auto align_up(model::Count value, model::Count alignment) -> model::Count {
	return model::divide_up(value, alignment) * alignment;
}

inline constexpr model::Count cache_line_bytes = model::l2_line_bytes;

// @limitKind provisional
// @guards entire PrefillWorkspaceLayout fits inside model::workspace_bytes (442 MiB).
// @measure sweep M in {1024, 2048, 4096, 8192} on 2x RTX 3090 for peak cold prefill tok/s.
inline constexpr model::Count default_max_chunk_tokens = 8192;
inline constexpr model::Count moe_max_subchunk_tokens = 2048;

// @limitKind provisional
// @guards must be a multiple of 2 * gemm_m_tile (256) so both halves are whole 128-row GEMM tiles.
// @measure verify Half A sentinel arrival precedes Half B epilogue on 2x RTX 3090 NVLink4 across M in {1024..8192}.
inline constexpr model::Count pov_min_tokens = 1024;

// @limitKind provisional
// @guards must be >= default_max_chunk_tokens so each card executes at least one full-width chunk before handoff.
// @measure compare D3 vs TP2-POV cold prefill tok/s at 8K..256K prompts on 2x RTX 3090 NVLink4.
inline constexpr model::Count d3_min_prompt_tokens = 8192;

inline constexpr int gemm_m_tile = 128, gemm_n_tile = 128, gemm_k_tile = 64, gemm_stages = 3, moe_grouped_m_tile = 64;
inline constexpr int wy_chunk_size = 32, fa2_q_rows = 64, fa2_kv_tile = 32, fa2_sparse_row_batch = 8;
inline constexpr model::Count qsa_max_compressed_blocks = model::max_positions / model::idx_compress_ratio;
inline constexpr model::Count prefill_sms = 82, lm_head_top_k = 64;
inline constexpr model::Count lm_head_mask_words_u32 = model::divide_up(model::vocab_per_card, 32);

static_assert(default_max_chunk_tokens % static_cast<model::Count>(gemm_m_tile) == 0 &&
              default_max_chunk_tokens % moe_max_subchunk_tokens == 0 &&
              default_max_chunk_tokens % static_cast<model::Count>(fa2_q_rows) == 0 &&
              default_max_chunk_tokens % static_cast<model::Count>(wy_chunk_size) == 0 &&
              pov_min_tokens % static_cast<model::Count>(2 * gemm_m_tile) == 0 &&
              fa2_kv_tile % static_cast<int>(model::idx_compress_ratio) == 0);

enum class PrefillMode : uint8_t { Tp2PipelinedPov, D3AlternatingChunk };
enum class ResidualSlot : uint8_t { BufferA, BufferB };
enum class GemmOp : uint8_t {
	GdnQkv, GdnZ, QsaQGate, QsaK, QsaV, QsaIdxQk, AttnOut, SharedGate, SharedUp, SharedDown, HcDown, HcUpLane, HcUp, PleKey, PleVal, Router,
};
enum class MoeProjKind : uint8_t { Gate, Up, Down };
enum class EpilogueKind : uint8_t { Plain, ResidualAdd, ResidualAddPovPush, PovPush };
enum class PovHalf : uint8_t { FullChunk, HalfA, HalfB };
enum class D3Phase : uint8_t { PushToPeer, PullFromPeer, ExchangeBoth };
enum class HcInjectMode : uint8_t { ComputeInject, SkipInject };

using PleStorageFormat = engine::device::qwen4::PleStorageFormat;
using PrefillLmHeadRowMeta = engine::device::qwen4::LmHeadRowMeta;
using PrefillLmHeadException = engine::device::qwen4::LmHeadException;

struct GemmDims {
	int n, k;
};

inline constexpr GemmDims gemm_dims_table[16] = {
    {static_cast<int>(model::gdn_conv_channels_per_card), static_cast<int>(model::hidden)},
    {static_cast<int>(model::gdn_v_heads_per_card * model::gdn_head_dim), static_cast<int>(model::hidden)},
    {static_cast<int>(2 * model::qsa_q_heads_per_card * model::qsa_head_dim), static_cast<int>(model::hidden)},
    {static_cast<int>(model::qsa_kv_heads_per_card * model::qsa_head_dim), static_cast<int>(model::hidden)},
    {static_cast<int>(model::qsa_kv_heads_per_card * model::qsa_head_dim), static_cast<int>(model::hidden)},
    {static_cast<int>((model::idx_q_heads + model::idx_kv_heads) * model::idx_head_dim), static_cast<int>(model::hidden)},
    {static_cast<int>(model::hidden), static_cast<int>(model::qsa_q_heads_per_card * model::qsa_head_dim)},
    {static_cast<int>(model::shared_inter_per_card), static_cast<int>(model::hidden)},
    {static_cast<int>(model::shared_inter_per_card), static_cast<int>(model::hidden)},
    {static_cast<int>(model::hidden), static_cast<int>(model::shared_inter_per_card)},
    {static_cast<int>(model::hc_lowrank), static_cast<int>(model::hc_hidden)},
    {static_cast<int>(model::hidden), static_cast<int>(model::hc_lowrank)},
    {static_cast<int>(model::hc_hidden), static_cast<int>(model::hc_lowrank)},
    {static_cast<int>(model::hc_hidden), static_cast<int>(model::hidden)},
    {static_cast<int>(model::hidden), static_cast<int>(model::hidden)},
    {static_cast<int>(model::num_experts), static_cast<int>(model::hidden)},
};

[[nodiscard]] constexpr auto gemm_dims(GemmOp op) -> GemmDims { return gemm_dims_table[static_cast<unsigned>(op)]; }

[[nodiscard]] consteval auto all_gemm_dims_aligned() -> bool {
	for (unsigned i = 0U; i < 16U; ++i) {
		if (gemm_dims_table[i].n % gemm_n_tile != 0 || gemm_dims_table[i].k % gemm_k_tile != 0) {
			return false;
		}
	}
	return true;
}
static_assert(all_gemm_dims_aligned(), "every prefill dense GEMM shape must divide (128, 64) tiles evenly");

struct BufferSlice {
	model::Count offset, bytes;
};

struct PrefillWorkspaceLayout {
	model::Count max_chunk_tokens;
	BufferSlice hc_streams, df2_prompt_taps, hc_inj, pov_sentinels, d3_epoch_flags, phase_sync_counter;
	BufferSlice residual_a, residual_b, proj_scratch, wy_t_matrices, wy_w_scratch, wy_u_scratch;
	BufferSlice pov_half_a_local, pov_half_b_local, pov_half_a_peer_rx, pov_half_b_peer_rx;
	BufferSlice hc_norm_scratch, hc_z_scratch, hc_up_lane_scratch, hc_sub_in_f32, ple_sig_g;
	BufferSlice gdn_a_buf, gdn_b_buf, qsa_k_buf, qsa_v_buf, qsa_idx_qk_buf, qsa_idx_scores_ws;
	BufferSlice moe_router_logits, moe_top8_ids, moe_top8_weights, moe_csr_offsets, moe_csr_tile_prefix;
	BufferSlice moe_csr_tokens, moe_csr_slots, moe_csr_weights, moe_gate_buf, moe_up_buf;
	BufferSlice moe_shared_gate, moe_shared_up, moe_shared_out, moe_slot_out;
	BufferSlice lm_head_approx, lm_head_upper, lm_head_cta_top64, lm_head_local_top64;
	BufferSlice lm_head_peer_top64, lm_head_peer_flag, lm_head_merged_top64;
	model::Count total_bytes;
};

struct SliceCursor {
	qwen4::BumpCursor inner{};
	[[nodiscard]] consteval auto reserve(model::Count raw_bytes) -> BufferSlice {
		model::Count const aligned_bytes = align_up(raw_bytes, cache_line_bytes);
		return {.offset = inner.reserve(aligned_bytes), .bytes = aligned_bytes};
	}
};

[[nodiscard]] consteval auto make_workspace_layout(model::Count m_max) -> PrefillWorkspaceLayout {
	PrefillWorkspaceLayout l{};
	l.max_chunk_tokens = m_max;
	SliceCursor bump{};
	constexpr model::Count bf16 = sizeof(prims::Bf16), f32 = sizeof(float), u32 = sizeof(uint32_t), H = model::hidden;
	model::Count const half_m = m_max / 2, wy_chunks = m_max / static_cast<model::Count>(wy_chunk_size);
	model::Count const max_pov_tiles = (m_max / static_cast<model::Count>(gemm_m_tile)) * (H / static_cast<model::Count>(gemm_n_tile));

	l.hc_streams = bump.reserve(m_max * model::hc_hidden * bf16);                     l.df2_prompt_taps = bump.reserve(model::df2_layers * model::df2_window * H * bf16);
	l.hc_inj = bump.reserve(m_max * model::hc_count * f32);                           l.pov_sentinels = bump.reserve(max_pov_tiles * u32);
	l.d3_epoch_flags = bump.reserve(prefill_sms * sizeof(uint64_t));                  l.phase_sync_counter = bump.reserve(cache_line_bytes);
	l.residual_a = bump.reserve(m_max * H * bf16);                                    l.residual_b = bump.reserve(m_max * H * bf16);
	l.proj_scratch = bump.reserve(m_max * model::gdn_conv_channels_per_card * bf16);
	l.wy_t_matrices = bump.reserve(model::gdn_v_heads_per_card * wy_chunks * static_cast<model::Count>(wy_chunk_size * wy_chunk_size) * f32);
	l.wy_w_scratch = bump.reserve(m_max * model::gdn_v_heads_per_card * model::gdn_head_dim * bf16);
	l.wy_u_scratch = bump.reserve(m_max * model::gdn_v_heads_per_card * model::gdn_head_dim * bf16);
	l.pov_half_a_local = bump.reserve(half_m * H * bf16);                             l.pov_half_b_local = bump.reserve(half_m * H * bf16);
	l.pov_half_a_peer_rx = bump.reserve(half_m * H * bf16);                           l.pov_half_b_peer_rx = bump.reserve(half_m * H * bf16);
	l.total_bytes = bump.inner.total_bytes();

	SliceCursor hc_cur{{.offset = l.residual_b.offset}};
	l.hc_up_lane_scratch = hc_cur.reserve(m_max * H * bf16);                          l.hc_norm_scratch = hc_cur.reserve(m_max * model::hc_hidden * bf16);
	l.hc_sub_in_f32 = hc_cur.reserve(m_max * H * f32);                                l.hc_z_scratch = hc_cur.reserve(m_max * model::hc_lowrank * bf16);
	l.ple_sig_g = hc_cur.reserve(m_max * model::hc_count * f32);

	SliceCursor gdn_cur{{.offset = l.wy_u_scratch.offset}};
	l.gdn_a_buf = gdn_cur.reserve(m_max * model::gdn_v_heads_per_card * bf16);        l.gdn_b_buf = gdn_cur.reserve(m_max * model::gdn_v_heads_per_card * bf16);

	SliceCursor qsa_kv_cur{{.offset = l.wy_w_scratch.offset}};
	l.qsa_k_buf = qsa_kv_cur.reserve(m_max * model::qsa_kv_heads_per_card * model::qsa_head_dim * bf16);
	l.qsa_v_buf = qsa_kv_cur.reserve(m_max * model::qsa_kv_heads_per_card * model::qsa_head_dim * bf16);
	l.qsa_idx_qk_buf = qsa_kv_cur.reserve(m_max * (model::idx_q_heads + model::idx_kv_heads) * model::idx_head_dim * bf16);

	SliceCursor qsa_idx_cur{{.offset = l.wy_u_scratch.offset}};
	l.qsa_idx_scores_ws = qsa_idx_cur.reserve(prefill_sms * qsa_max_compressed_blocks * u32);

	SliceCursor moe_cur{{.offset = l.residual_b.offset}};
	model::Count const sub_m = moe_max_subchunk_tokens, sub_pairs = sub_m * model::top_k_experts;
	l.moe_router_logits = moe_cur.reserve(sub_m * model::num_experts * bf16);         l.moe_top8_ids = moe_cur.reserve(sub_pairs * u32);
	l.moe_top8_weights = moe_cur.reserve(sub_pairs * f32);                            l.moe_csr_offsets = moe_cur.reserve((model::num_experts + 1) * u32);
	l.moe_csr_tile_prefix = moe_cur.reserve((model::num_experts + 1) * u32);          l.moe_csr_tokens = moe_cur.reserve(sub_pairs * u32);
	l.moe_csr_slots = moe_cur.reserve(sub_pairs * u32);                               l.moe_csr_weights = moe_cur.reserve(sub_pairs * f32);
	l.moe_gate_buf = moe_cur.reserve(sub_pairs * model::moe_inter_per_card * bf16);   l.moe_up_buf = moe_cur.reserve(sub_pairs * model::moe_inter_per_card * bf16);
	l.moe_shared_gate = moe_cur.reserve(sub_m * model::shared_inter_per_card * bf16); l.moe_shared_up = moe_cur.reserve(sub_m * model::shared_inter_per_card * bf16);
	l.moe_shared_out = moe_cur.reserve(sub_m * H * bf16);                             l.moe_slot_out = moe_cur.reserve(sub_pairs * H * bf16);

	SliceCursor lm_cur{{.offset = l.residual_b.offset}};
	l.lm_head_approx = lm_cur.reserve(model::vocab_per_card * f32);                   l.lm_head_upper = lm_cur.reserve(model::vocab_per_card * f32);
	l.lm_head_cta_top64 = lm_cur.reserve(prefill_sms * lm_head_top_k * sizeof(sampling::Candidate));
	l.lm_head_local_top64 = lm_cur.reserve(lm_head_top_k * sizeof(sampling::Candidate));
	l.lm_head_peer_top64 = lm_cur.reserve(lm_head_top_k * sizeof(sampling::Candidate));
	l.lm_head_peer_flag = lm_cur.reserve(cache_line_bytes);                           l.lm_head_merged_top64 = lm_cur.reserve(lm_head_top_k * sizeof(sampling::Candidate));
	return l;
}

inline constexpr PrefillWorkspaceLayout prefill_workspace = make_workspace_layout(default_max_chunk_tokens);
static_assert(prefill_workspace.total_bytes <= model::workspace_bytes &&
              prefill_workspace.ple_sig_g.offset + prefill_workspace.ple_sig_g.bytes <= prefill_workspace.total_bytes &&
              prefill_workspace.qsa_idx_qk_buf.offset + prefill_workspace.qsa_idx_qk_buf.bytes <= prefill_workspace.wy_u_scratch.offset &&
              prefill_workspace.qsa_idx_scores_ws.offset + prefill_workspace.qsa_idx_scores_ws.bytes <= prefill_workspace.total_bytes &&
              prefill_workspace.moe_slot_out.offset + prefill_workspace.moe_slot_out.bytes <= prefill_workspace.pov_half_a_local.offset &&
              prefill_workspace.lm_head_merged_top64.offset + prefill_workspace.lm_head_merged_top64.bytes <= prefill_workspace.total_bytes);

struct D3StateLayout {
	model::Count gdn_state_chunks, conv_and_ple_chunks, kv_and_idx_bytes_per_token_bf16, kv_and_idx_bytes_per_token_fp8;
};

[[nodiscard]] consteval auto make_d3_state_layout() -> D3StateLayout {
	return {
	    .gdn_state_chunks = model::gdn_state_bytes_per_slot(model::GdnStateFormat::Fp32) / sizeof(prims::Chunk),
	    .conv_and_ple_chunks = align_up(model::gdn_conv_bytes_per_slot() + model::ple_conv_bytes_per_slot() + cache_line_bytes, sizeof(prims::Chunk)) /
	                           sizeof(prims::Chunk),
	    .kv_and_idx_bytes_per_token_bf16 = model::kv_bytes_per_token_per_card(model::KvFormat::Bf16) + model::indexer_k_bytes_per_token_per_card(),
	    .kv_and_idx_bytes_per_token_fp8 = model::kv_bytes_per_token_per_card(model::KvFormat::Fp8E4m3) + model::indexer_k_bytes_per_token_per_card(),
	};
}

inline constexpr D3StateLayout d3_state_layout = make_d3_state_layout();
static_assert(d3_state_layout.gdn_state_chunks * sizeof(prims::Chunk) == model::gdn_state_bytes_per_slot(model::GdnStateFormat::Fp32) &&
              d3_state_layout.kv_and_idx_bytes_per_token_bf16 % sizeof(prims::Chunk) == 0 &&
              d3_state_layout.kv_and_idx_bytes_per_token_fp8 % sizeof(prims::Chunk) == 0);

struct PrefillParams {
	uint32_t chunk_tokens, pos0, pov_generation;
	float scale_2;
	uint64_t handoff_epoch;
	model::Card card;
	PrefillMode mode;
	GemmOp gemm_op;
	EpilogueKind epilogue;
	ResidualSlot residual_slot;
	PovHalf pov_half;
	uint8_t reserved0, reserved1;
	prims::Chunk const* weights;
	prims::Bf16 const* activations;
	prims::Bf16 *residual_a, *residual_b, *output;
	prims::E4m3 const* nvfp4_step_scales;
	float const* epilogue_scales;
	prims::Chunk *local_pov_partial, *peer_pov_rx;
	prims::Chunk const* local_pov_peer_rx;
	uint32_t* peer_pov_flags;
	uint32_t const* local_pov_flags;
	void const* next_weights_prefetch;
};

struct PrefillMoeGroupedParams {
	uint32_t sub_tokens;
	MoeProjKind proj;
	uint8_t reserved[3];
	uint32_t const *csr_offsets, *csr_tile_prefix, *csr_tokens, *csr_slots;
	prims::Chunk const* all_experts_w;
	void const* all_experts_scales;
	float const* all_experts_scale2;
	prims::Bf16 const* activations;
	prims::Bf16* output;
};

struct GdnWyParams {
	uint32_t chunk_tokens, pos0, layer_idx, reserved0;
	uint64_t handoff_epoch;
	model::Card card;
	PrefillMode mode;
	uint8_t reserved1[6];
	prims::Bf16 const *qkv, *z, *a, *b, *conv_weight;
	prims::Bf16* conv_state;
	float const *a_log, *dt_bias;
	prims::Bf16 const* norm_weight;
	float *recurrent_state, *wy_t_workspace;
	prims::Bf16* out;
};

struct QsaFa2Params {
	uint32_t chunk_tokens, pos0, prompt_len, kv_len, layer_idx, qsa_layer, slot, reserved0;
	uint64_t handoff_epoch;
	model::Card card;
	PrefillMode mode;
	uint8_t reserved1[6];
	prims::Bf16 const *q_gate, *k_in, *v_in, *q_norm_weight, *k_norm_weight, *idx_qk_in, *idx_q_norm_weight, *idx_k_norm_weight;
	void* kv_pool;
	prims::Bf16 *idx_k_pool, *idx_k_tail;
	uint32_t const* block_tables;
	uint32_t* idx_scores_ws;
	prims::Bf16 const* df2_mix_in;
	prims::Bf16* df2_tap_out;
	uint32_t* phase_sync_counter;
	prims::Bf16* out;
};

struct D3HandoffParams {
	uint32_t chunk_tokens, pos0;
	uint64_t handoff_epoch;
	model::Card card;
	PrefillMode mode;
	D3Phase phase;
	model::KvFormat kv_format;
	uint8_t reserved0[4];
	prims::Chunk const* local_gdn_state_src;
	prims::Chunk* peer_gdn_state_dst;
	prims::Chunk const* local_gdn_state_inbox;
	prims::Chunk* local_gdn_state_dst;
	prims::Chunk const* local_conv_ple_src;
	prims::Chunk* peer_conv_ple_dst;
	prims::Chunk const* local_conv_ple_inbox;
	prims::Chunk* local_conv_ple_dst;
	prims::Chunk const* local_kv_chunk_src;
	prims::Chunk* peer_kv_chunk_dst;
	prims::Chunk const* local_kv_chunk_inbox;
	prims::Chunk* local_kv_chunk_dst;
	uint64_t* peer_epoch_flags;
	uint64_t const* local_epoch_flags;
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
	uint32_t chunk_tokens, pos0, prompt_len, layer_idx, lane_c, reserved0;
	prims::Bf16 const *hc_norm, *hc_up_lane;
	float* sub_in_f32;
	prims::Bf16 *sub_in_bf16, *df2_tap_out;
};

struct PrefillHcInjectParams {
	uint32_t chunk_tokens, tok_offset, nvlink_generation, use_nvlink_reduce;
	prims::Bf16 const* local_sub_out;
	prims::Bf16* peer_sub_out_dst;
	prims::Bf16 const* local_peer_rx;
	uint32_t* peer_flags;
	uint32_t const* local_flags;
	float const* hc_inj;
	prims::Bf16* hc_streams;
};

struct PrefillPleParams {
	uint32_t chunk_tokens, slot;
	float ple_weight_scale;
	PleStorageFormat ple_format;
	uint8_t reserved[3];
	void const* ple_staging_host;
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
	uint32_t sub_tokens, reserved0;
	prims::Bf16 const* router_logits;
	uint32_t* top8_ids;
	float* top8_weights;
	uint32_t *csr_offsets, *csr_tile_prefix, *csr_tokens, *csr_slots;
	float* csr_weights;
};

struct PrefillSwigluParams {
	uint64_t total_elems;
	prims::Bf16* gate_in_out;
	prims::Bf16 const* up_in;
};

struct PrefillMoeCombineParams {
	uint32_t sub_tokens, tok_offset, nvlink_generation, use_nvlink_reduce;
	prims::Bf16 const *sub_in, *shared_gate_vec, *shared_out, *slot_out;
	float const* top8_weights;
	prims::Bf16 *local_out, *peer_out_dst;
	prims::Bf16 const* local_peer_rx;
	uint32_t* peer_flags;
	uint32_t const* local_flags;
	float const* hc_inj;
	prims::Bf16* hc_streams;
};

struct PrefillLmHeadParams {
	prims::Bf16 const* h_final;
	prims::Chunk const *hi4, *mid4, *lo8;
	PrefillLmHeadRowMeta const* row_meta;
	PrefillLmHeadException const* exceptions;
	uint32_t const *grammar_mask, *presence_bitset;
	float presence_penalty;
	uint32_t vocab_row_offset, slot, position, nvlink_generation, use_nvlink_merge;
	uint32_t* phase_sync_counter;
	float *row_approx, *row_upper;
	sampling::Candidate *cta_top64, *local_top64, *peer_top64_dst;
	sampling::Candidate const* local_peer_top64;
	uint32_t* peer_top64_flag;
	uint32_t const* local_top64_flag;
	sampling::Candidate* merged_top64;
	sampling::Rule rule;
	int* settled_out;
	sampling::Candidate* top64_out;
};

template<class... T>
inline constexpr bool all_pod_abi = ((__is_trivially_copyable(T) && __is_standard_layout(T)) && ...);

static_assert(all_pod_abi<PrefillParams, PrefillMoeGroupedParams, GdnWyParams, QsaFa2Params, D3HandoffParams, PrefillEmbedParams,
                          PrefillHcNormParams, PrefillHcZParams, PrefillHcLaneParams, PrefillHcInjectParams, PrefillPleParams,
                          PrefillGdnAbParams, PrefillMoeRouteParams, PrefillSwigluParams, PrefillMoeCombineParams, PrefillLmHeadParams>);

}
