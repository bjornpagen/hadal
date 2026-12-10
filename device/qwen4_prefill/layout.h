// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time workspace geometry, closed execution mode vocabularies, and POD ABI descriptors for the Qwen4-35B-A3B
// 10K-1M prefill engine on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3). All model shapes derive solely from `device/model.h`;
// runtime parameter structs carry only sequence lengths, positions, card identity, mode enums, epochs, and pointers.
#pragma once

#include "model.h"
#include "prims/chunk.h"
#include "prims/numeric.h"

namespace engine::device::qwen4_prefill {

using uint8_t = unsigned char;
using uint32_t = unsigned;
using uint64_t = unsigned long long;

static_assert(sizeof(uint8_t) == 1 && sizeof(uint32_t) == 4 && sizeof(uint64_t) == 8, "fixed-width ABI integer sizes");

/** Round `value` up to a multiple of power-of-two/positive `alignment`. */
[[nodiscard]] constexpr auto align_up(model::Count value, model::Count alignment) -> model::Count {
	return model::divide_up(value, alignment) * alignment;
}

inline constexpr model::Count cache_line_bytes = 128;

// Prefill chunking constants.
// @limitKind provisional: maximum tokens processed in one prefill chunk before recycling scratch buffers.
// @guards: static_assert below guarantees the entire PrefillWorkspaceLayout fits within `model::workspace_bytes` (512 MiB).
// @measure: sweep M in {1024, 2048, 4096, 8192} on 2x RTX 3090 + Zagitta/gpu-unlock for peak cold prefill tok/s.
inline constexpr model::Count default_max_chunk_tokens = 8192;

// Minimum chunk length for 2-part pipelined NVLink4 overlap (`pov`): M/2 >= 512 = 4 * 128 GEMM M-tiles so Half B
// compute fully hides Half A's NVLink4 reduce-scatter wire transit.
// @limitKind provisional
// @guards: must be a multiple of 2 * gemm_m_tile (256) so both halves are whole 128-row GEMM tiles.
// @measure: verify Half A sentinel arrival precedes Half B epilogue on 2x RTX 3090 NVLink4 across M in {1024..8192}.
inline constexpr model::Count pov_min_tokens = 1024;

// Minimum cold prompt length to engage D3 alternating-chunk dual-GPU prefill (eliminating all TP2 all-reduces).
// @limitKind provisional
// @guards: must be >= default_max_chunk_tokens so each card executes at least one full-width chunk before handoff.
// @measure: compare D3 vs TP2-POV cold prefill tok/s at 8K, 16K, 64K, and 256K prompts on 2x RTX 3090 NVLink4.
inline constexpr model::Count d3_min_prompt_tokens = 8192;

// Hardware-derived tile constants for sm_86 (99 KiB SMEM, 65,536 regs/SM, mma.sync.m16n8k16).
inline constexpr int gemm_m_tile = 128;
inline constexpr int gemm_n_tile = 128;
inline constexpr int gemm_k_tile = 64;
inline constexpr int gemm_stages = 3;
inline constexpr int wy_chunk_size = 32;
inline constexpr int fa2_q_rows = 64;
inline constexpr int fa2_kv_tile = 32;
inline constexpr int fa2_sparse_row_batch = 8;

static_assert(default_max_chunk_tokens % static_cast<model::Count>(gemm_m_tile) == 0,
              "M_max must be a whole multiple of GEMM M_TILE");
static_assert(default_max_chunk_tokens % static_cast<model::Count>(fa2_q_rows) == 0,
              "M_max must be a whole multiple of FA2 Q_ROWS");
static_assert(default_max_chunk_tokens % static_cast<model::Count>(wy_chunk_size) == 0,
              "M_max must be a whole multiple of GDN WY CHUNK");
static_assert(pov_min_tokens % static_cast<model::Count>(2 * gemm_m_tile) == 0,
              "POV split threshold must divide evenly into two whole 128-row GEMM half-chunks");
static_assert(fa2_kv_tile % static_cast<int>(model::idx_compress_ratio) == 0,
              "FA2 KV tile must hold whole 4-token compressed indexer blocks");

/** Multi-GPU prefill execution strategy (never a bool). */
enum class PrefillMode : uint8_t {
	Tp2PipelinedPov,
	D3AlternatingChunk,
};

/** Double-buffered BF16 residual stream selector for ping-pong across sublayers (never a bool). */
enum class ResidualSlot : uint8_t {
	BufferA,
	BufferB,
};

/** Closed vocabulary of Qwen4-35B-A3B prefill GEMM projections; all (N, K) shapes are compile-time constants. */
enum class GemmOp : uint8_t {
	ExpertGateUp,
	ExpertDown,
	GdnQkv,
	QsaQGate,
	AttnOut,
	GdnZ,
	QsaKv,
	SharedGateUp,
	SharedDown,
	HcDown,
	HcUp,
	Router,
};

/** Compile-time fused epilogue kind for PrefillGemm (never a bool). */
enum class EpilogueKind : uint8_t {
	Plain,
	SiluMul,
	ResidualAdd,
	ResidualAddPovPush,
};

/** Which portion of the chunk a GEMM launch processes for 2-part NVLink4 `pov` overlap. */
enum class PovHalf : uint8_t {
	FullChunk,
	HalfA,
	HalfB,
};

/** Direction of a D3 alternating-chunk state handoff between Card 0 and Card 1. */
enum class D3Phase : uint8_t {
	PushToPeer,
	PullFromPeer,
	ExchangeBoth,
};

/** Exact compile-time (N, K) output and reduction dimensions for a Qwen4-35B-A3B projection on one TP2 card. */
struct GemmDims {
	int n;
	int k;
};

[[nodiscard]] consteval auto gemm_dims(GemmOp op) -> GemmDims {
	switch (op) {
	case GemmOp::ExpertGateUp:
		return {.n = static_cast<int>(2 * model::moe_inter_per_card), .k = static_cast<int>(model::hidden)};
	case GemmOp::ExpertDown:
		return {.n = static_cast<int>(model::hidden), .k = static_cast<int>(model::moe_inter_per_card)};
	case GemmOp::GdnQkv:
		return {.n = static_cast<int>(model::gdn_conv_channels_per_card), .k = static_cast<int>(model::hidden)};
	case GemmOp::QsaQGate:
		return {.n = static_cast<int>(2 * model::qsa_q_heads_per_card * model::qsa_head_dim), .k = static_cast<int>(model::hidden)};
	case GemmOp::AttnOut:
		return {.n = static_cast<int>(model::hidden), .k = static_cast<int>(model::qsa_q_heads_per_card * model::qsa_head_dim)};
	case GemmOp::GdnZ:
		return {.n = static_cast<int>(model::gdn_v_heads_per_card * model::gdn_head_dim), .k = static_cast<int>(model::hidden)};
	case GemmOp::QsaKv:
		return {.n = static_cast<int>(2 * model::qsa_kv_heads_per_card * model::qsa_head_dim), .k = static_cast<int>(model::hidden)};
	case GemmOp::SharedGateUp:
		return {.n = static_cast<int>(2 * model::shared_inter_per_card), .k = static_cast<int>(model::hidden)};
	case GemmOp::SharedDown:
		return {.n = static_cast<int>(model::hidden), .k = static_cast<int>(model::shared_inter_per_card)};
	case GemmOp::HcDown:
		return {.n = static_cast<int>(model::hc_lowrank), .k = static_cast<int>(model::hc_hidden)};
	case GemmOp::HcUp:
		return {.n = static_cast<int>(model::hc_hidden), .k = static_cast<int>(model::hc_lowrank)};
	case GemmOp::Router:
		return {.n = static_cast<int>(model::num_experts), .k = static_cast<int>(model::hidden)};
	}
	__builtin_unreachable();
}

static_assert(gemm_dims(GemmOp::ExpertGateUp).n % gemm_n_tile == 0 && gemm_dims(GemmOp::ExpertGateUp).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::ExpertDown).n % gemm_n_tile == 0 && gemm_dims(GemmOp::ExpertDown).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::GdnQkv).n % gemm_n_tile == 0 && gemm_dims(GemmOp::GdnQkv).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::QsaQGate).n % gemm_n_tile == 0 && gemm_dims(GemmOp::QsaQGate).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::AttnOut).n % gemm_n_tile == 0 && gemm_dims(GemmOp::AttnOut).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::GdnZ).n % gemm_n_tile == 0 && gemm_dims(GemmOp::GdnZ).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::QsaKv).n % gemm_n_tile == 0 && gemm_dims(GemmOp::QsaKv).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::SharedGateUp).n % gemm_n_tile == 0 && gemm_dims(GemmOp::SharedGateUp).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::SharedDown).n % gemm_n_tile == 0 && gemm_dims(GemmOp::SharedDown).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::HcDown).n % gemm_n_tile == 0 && gemm_dims(GemmOp::HcDown).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::HcUp).n % gemm_n_tile == 0 && gemm_dims(GemmOp::HcUp).k % gemm_k_tile == 0);
static_assert(gemm_dims(GemmOp::Router).n % gemm_n_tile == 0 && gemm_dims(GemmOp::Router).k % gemm_k_tile == 0);

/** Compile-time byte offset and size of one 128B-aligned workspace region. */
struct BufferSlice {
	model::Count offset;
	model::Count bytes;
};

/**
 * Compile-time per-card prefill workspace layout for chunked prefill up to `M_max` tokens:
 * - 4-lane BF16 Hyper-Connection stream `[M_max, hc_hidden]`
 * - Double-buffered BF16 residual stream (`residual_a`, `residual_b`: `[M_max, hidden]` each)
 * - Projection scratch `[M_max, gdn_conv_channels_per_card]`
 * - Chunked WY GDN intermediate FP32 `T` matrices `[gdn_v_heads_per_card, M_max/32, 32, 32]` + BF16 `W`/`U` scratch
 * - 2-part `pov` NVLink4 half-chunk local and peer receive buffers (`Half A` and `Half B`, `[M_max/2, hidden]` BF16 each)
 * - Last-2,048-only DFlash2 prompt `mix` tap staging `[5, 2048, 2048]` BF16
 * - Per-tile POV 32-bit sentinel flags and 82-CTA D3 64-bit epoch flags
 */
struct PrefillWorkspaceLayout {
	model::Count max_chunk_tokens;
	BufferSlice hc_streams;
	BufferSlice residual_a;
	BufferSlice residual_b;
	BufferSlice proj_scratch;
	BufferSlice wy_t_matrices;
	BufferSlice wy_w_scratch;
	BufferSlice wy_u_scratch;
	BufferSlice pov_half_a_local;
	BufferSlice pov_half_b_local;
	BufferSlice pov_half_a_peer_rx;
	BufferSlice pov_half_b_peer_rx;
	BufferSlice df2_prompt_taps;
	BufferSlice pov_sentinels;
	BufferSlice d3_epoch_flags;
	model::Count total_bytes;
};

struct PrefillBumpCursor {
	model::Count pos = 0;

	[[nodiscard]] consteval auto reserve(model::Count raw_bytes) -> BufferSlice {
		model::Count const aligned_bytes = align_up(raw_bytes, cache_line_bytes);
		BufferSlice const slice = {.offset = pos, .bytes = aligned_bytes};
		pos += aligned_bytes;
		return slice;
	}
};

[[nodiscard]] consteval auto make_workspace_layout(model::Count m_max) -> PrefillWorkspaceLayout {
	PrefillBumpCursor bump{};

	model::Count const half_m = m_max / 2;
	model::Count const wy_chunks = m_max / static_cast<model::Count>(wy_chunk_size);
	model::Count const max_pov_tiles =
	    (m_max / static_cast<model::Count>(gemm_m_tile)) * (model::hidden / static_cast<model::Count>(gemm_n_tile));

	BufferSlice const hc_streams = bump.reserve(m_max * model::hc_hidden * sizeof(prims::Bf16));
	BufferSlice const residual_a = bump.reserve(m_max * model::hidden * sizeof(prims::Bf16));
	BufferSlice const residual_b = bump.reserve(m_max * model::hidden * sizeof(prims::Bf16));
	BufferSlice const proj_scratch = bump.reserve(m_max * model::gdn_conv_channels_per_card * sizeof(prims::Bf16));
	BufferSlice const wy_t_matrices = bump.reserve(model::gdn_v_heads_per_card * wy_chunks * static_cast<model::Count>(wy_chunk_size) *
	                                               static_cast<model::Count>(wy_chunk_size) * sizeof(float));
	BufferSlice const wy_w_scratch = bump.reserve(m_max * model::gdn_v_heads_per_card * model::gdn_head_dim * sizeof(prims::Bf16));
	BufferSlice const wy_u_scratch = bump.reserve(m_max * model::gdn_v_heads_per_card * model::gdn_head_dim * sizeof(prims::Bf16));
	BufferSlice const pov_half_a_local = bump.reserve(half_m * model::hidden * sizeof(prims::Bf16));
	BufferSlice const pov_half_b_local = bump.reserve(half_m * model::hidden * sizeof(prims::Bf16));
	BufferSlice const pov_half_a_peer_rx = bump.reserve(half_m * model::hidden * sizeof(prims::Bf16));
	BufferSlice const pov_half_b_peer_rx = bump.reserve(half_m * model::hidden * sizeof(prims::Bf16));
	BufferSlice const df2_prompt_taps = bump.reserve(model::df2_layers * model::df2_window * model::hidden * sizeof(prims::Bf16));
	BufferSlice const pov_sentinels = bump.reserve(max_pov_tiles * sizeof(uint32_t));
	BufferSlice const d3_epoch_flags = bump.reserve(82 * sizeof(uint64_t));

	return {
	    .max_chunk_tokens = m_max,
	    .hc_streams = hc_streams,
	    .residual_a = residual_a,
	    .residual_b = residual_b,
	    .proj_scratch = proj_scratch,
	    .wy_t_matrices = wy_t_matrices,
	    .wy_w_scratch = wy_w_scratch,
	    .wy_u_scratch = wy_u_scratch,
	    .pov_half_a_local = pov_half_a_local,
	    .pov_half_b_local = pov_half_b_local,
	    .pov_half_a_peer_rx = pov_half_a_peer_rx,
	    .pov_half_b_peer_rx = pov_half_b_peer_rx,
	    .df2_prompt_taps = df2_prompt_taps,
	    .pov_sentinels = pov_sentinels,
	    .d3_epoch_flags = d3_epoch_flags,
	    .total_bytes = bump.pos,
	};
}

inline constexpr PrefillWorkspaceLayout prefill_workspace = make_workspace_layout(default_max_chunk_tokens);

static_assert(prefill_workspace.total_bytes <= model::workspace_bytes,
              "8K-chunk prefill workspace (with double-buffered BF16 residuals, WY T/W/U, POV exchange, and DF2 taps) must fit inside "
              "model::workspace_bytes (512 MiB)");

/** Compact state transfer geometry for D3 alternating-chunk dual-GPU prefill handoffs over NVLink4. */
struct D3StateLayout {
	model::Count gdn_state_chunks;
	model::Count conv_and_ple_chunks;
	model::Count kv_and_idx_bytes_per_token_bf16;
	model::Count kv_and_idx_bytes_per_token_fp8;
};

[[nodiscard]] consteval auto make_d3_state_layout() -> D3StateLayout {
	model::Count const gdn_bytes = model::gdn_state_bytes_per_slot(model::GdnStateFormat::Fp32);
	model::Count const conv_ple_bytes = align_up(model::gdn_conv_bytes_per_slot() + model::ple_conv_bytes_per_slot() + cache_line_bytes,
	                                             sizeof(prims::Chunk));
	return {
	    .gdn_state_chunks = gdn_bytes / sizeof(prims::Chunk),
	    .conv_and_ple_chunks = conv_ple_bytes / sizeof(prims::Chunk),
	    .kv_and_idx_bytes_per_token_bf16 =
	        model::kv_bytes_per_token_per_card(model::KvFormat::Bf16) + model::indexer_k_bytes_per_token_per_card(),
	    .kv_and_idx_bytes_per_token_fp8 =
	        model::kv_bytes_per_token_per_card(model::KvFormat::Fp8E4m3) + model::indexer_k_bytes_per_token_per_card(),
	};
}

inline constexpr D3StateLayout d3_state_layout = make_d3_state_layout();

static_assert(d3_state_layout.gdn_state_chunks * sizeof(prims::Chunk) == model::gdn_state_bytes_per_slot(model::GdnStateFormat::Fp32));
static_assert(d3_state_layout.kv_and_idx_bytes_per_token_bf16 % sizeof(prims::Chunk) == 0);
static_assert(d3_state_layout.kv_and_idx_bytes_per_token_fp8 % sizeof(prims::Chunk) == 0);

/**
 * POD ABI parameter struct for prefill 128x128 GEMMs and POV pipelined NVLink4 overlap.
 * Carries zero runtime shape arguments: N and K are determined solely at compile time from `gemm_op` and `device/model.h`.
 */
struct PrefillParams {
	uint32_t chunk_tokens;
	uint32_t pos0;
	uint32_t pov_generation;
	float scale_2;
	uint64_t handoff_epoch;
	model::Card card;
	PrefillMode mode;
	GemmOp gemm_op;
	EpilogueKind epilogue;
	ResidualSlot residual_slot;
	PovHalf pov_half;
	uint8_t reserved0;
	uint8_t reserved1;
	prims::Chunk const* weights;
	prims::Bf16 const* activations;
	prims::Bf16* residual_a;
	prims::Bf16* residual_b;
	prims::Bf16* output;
	prims::E4m3 const* nvfp4_step_scales;
	float const* epilogue_scales;
	prims::Chunk* local_pov_partial;
	prims::Chunk* peer_pov_rx;
	prims::Chunk const* local_pov_peer_rx;
	uint32_t* peer_pov_flags;
	uint32_t const* local_pov_flags;
	void const* next_weights_prefetch;
};

static_assert(__is_trivially_copyable(PrefillParams) && __is_standard_layout(PrefillParams),
              "PrefillParams must cross the CUDA driver ABI as plain bytes");

/**
 * POD ABI parameter struct for Chunked Tensor-Core WY Gated DeltaNet prefill (`CHUNK = 32`, `gdn_keyhead` CTA schedule).
 * All head counts and head_dim = 128 come from `device/model.h`.
 */
struct GdnWyParams {
	uint32_t chunk_tokens;
	uint32_t pos0;
	uint32_t layer_idx;
	uint32_t reserved0;
	uint64_t handoff_epoch;
	model::Card card;
	PrefillMode mode;
	uint8_t reserved1[6];
	// Layout of `qkv`: [chunk_tokens, 4096] BF16 per card = [q (1024) | k (1024) | v (2048)].
	prims::Bf16 const* qkv;
	// Layout of `z`: [chunk_tokens, 16, 128] BF16 per card (sigmoid output gate).
	prims::Bf16 const* z;
	// Layout of `a` and `b`: [chunk_tokens, 16] BF16 per card.
	prims::Bf16 const* a;
	prims::Bf16 const* b;
	// Causal conv1d weights [4096, 4] BF16 and per-slot conv history [3, 4096] BF16.
	prims::Bf16 const* conv_weight;
	prims::Bf16* conv_state;
	// Per-V-head decay parameters [16] FP32 and gated RMSNorm weight [128] BF16.
	float const* a_log;
	float const* dt_bias;
	prims::Bf16 const* norm_weight;
	// Persistent FP32 recurrent state [16, 128, 128] FP32 (row-major [vh, v_dim, k_dim]).
	float* recurrent_state;
	// Optional workspace dump for intermediate FP32 T matrices [16, num_chunks, 32, 32]; nullptr skips global dump.
	float* wy_t_workspace;
	// Output [chunk_tokens, 16, 128] BF16 per card.
	prims::Bf16* out;
};

static_assert(__is_trivially_copyable(GdnWyParams) && __is_standard_layout(GdnWyParams),
              "GdnWyParams must cross the CUDA driver ABI as plain bytes");

/**
 * POD ABI parameter struct for 64-row FlashAttention-2 QSA prefill (dense <= 2048, sparse per-row top-512 > 2048),
 * fused 4-token compressed Indexer K writer, BF16/FP8 KV cache writer, and last-2,048-only DFlash2 prompt tap capture.
 */
struct QsaFa2Params {
	uint32_t chunk_tokens;
	uint32_t pos0;
	uint32_t prompt_len;
	uint32_t kv_len;
	uint32_t layer_idx;
	uint32_t reserved0;
	uint64_t handoff_epoch;
	model::Card card;
	PrefillMode mode;
	uint8_t reserved1[6];
	// Layout of `q_gate`: [chunk_tokens, 8, 2, 256] BF16 (slot 0 = query, slot 1 = sigmoid output gate).
	prims::Bf16 const* q_gate;
	// Layout of `kv_in`: [chunk_tokens, 2, 256] BF16 (slot 0 = K, slot 1 = V for this card's 1 KV head).
	prims::Bf16 const* kv_in;
	// Per-head Q/K RMSNorm weights [256] BF16 (OnePlusWeight).
	prims::Bf16 const* q_norm_weight;
	prims::Bf16 const* k_norm_weight;
	// Indexer Q/K inputs [chunk_tokens, 5, 128] BF16 (heads 0..3 = q_idx, head 4 = k_idx) and norms [128] BF16.
	prims::Bf16 const* idx_qk_in;
	prims::Bf16 const* idx_q_norm_weight;
	prims::Bf16 const* idx_k_norm_weight;
	// KV cache [max_positions, 256] as Bf16 (Bf16 format) or E4m3 bytes (Fp8E4m3 format).
	void* kv_cache_k;
	void* kv_cache_v;
	// Compressed 4-token mean-pooled Indexer K cache [max_positions / 4, 128] BF16.
	prims::Bf16* idx_k_cache;
	// DFlash2 target `mix` (attn_hyper_connection output) input [chunk_tokens, 2048] and tap buffer [5, 2048, 2048] BF16.
	prims::Bf16 const* df2_mix_in;
	prims::Bf16* df2_tap_out;
	// Persistent CTA phase-barrier counter in local VRAM (zeroed by host before launch).
	uint32_t* phase_sync_counter;
	// Attention output [chunk_tokens, 8, 256] BF16 per card.
	prims::Bf16* out;
};

static_assert(__is_trivially_copyable(QsaFa2Params) && __is_standard_layout(QsaFa2Params),
              "QsaFa2Params must cross the CUDA driver ABI as plain bytes");

/**
 * POD ABI parameter struct for D3 alternating-chunk NVLink4 state handoff (`>= 8K` cold prompts, zero TP all-reduces).
 */
struct D3HandoffParams {
	uint32_t chunk_tokens;
	uint32_t pos0;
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

static_assert(__is_trivially_copyable(D3HandoffParams) && __is_standard_layout(D3HandoffParams),
              "D3HandoffParams must cross the CUDA driver ABI as plain bytes");

}
