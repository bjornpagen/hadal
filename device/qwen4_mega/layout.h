// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time workspace geometry, POD device ABI parameters, representation-first sorted QSA block selection,
// shared-memory arena layout, structural WeightTileDecoder epilogue concepts, and atomic-free single-writer GPU
// epoch synchronization for the 82-CTA persistent Qwen4-35B-A3B megakernel on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3).
#pragma once

#include "model.h"
#include "prims/budget.h"
#include "prims/chunk.h"
#include "prims/fragment.h"
#include "prims/numeric.h"
#include "prims/stage_ring.h"
#include "prims/tile_decode.h"
#include "sampling/draw.h"

#if defined(__CUDA_ARCH__)
#include "prims/isa.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/nvlink.h"
#include "prims/order.h"
#include "prims/reduce.h"
#include "prims/shared.h"
#include "prims/sync.h"
#include "prims/thread.h"
#endif

namespace engine::device::qwen4_mega {

namespace model = engine::model;
namespace prims = engine::device::prims;
namespace sampling = engine::device::sampling;

// Hardware-derived persistent grid and NVLink4 tiling constants (sm_86: 82 SMs, 128 B L2 lines).
inline constexpr model::Count persistent_ctas = static_cast<model::Count>(prims::sm86.sms);
inline constexpr model::Count l2_line_bytes = sizeof(prims::Line);
inline constexpr model::Count nvlink_tiles = 8;
inline constexpr model::Count nvlink_tile_cols = model::hidden / nvlink_tiles;
inline constexpr model::Count nvlink_slots = 2;
inline constexpr model::Count nvlink_tile_bytes_m1 = nvlink_tile_cols * sizeof(prims::Bf16);
inline constexpr model::Count nvlink_tile_bytes_max = model::max_verify_rows * nvlink_tile_cols * sizeof(prims::Bf16);

// @limitKind provisional
// @guards L2 prefetch concurrency during NVLink4 transit without saturating the GDDR6X memory controller.
// @measure Profile 8, 12, 16, and 24 spare prefetch CTAs on 2x RTX 3090 NVLink4 under M=1 and M=8 decode.
inline constexpr model::Count nvlink_prefetch_ctas = 16;

// @limitKind provisional
// @guards Split-KV parallelism vs merge overhead for <= 2,051 selected tokens across 82 persistent CTAs.
// @measure Sweep 4, 8, and 16 KV splits at 16K..1M context on 2x RTX 3090.
inline constexpr model::Count qsa_kv_splits = 8;

// @limitKind provisional
// @guards Multi-stage cp.async pipeline depth in 99 KiB SMEM for weight-streaming GEMMs.
// @measure Compare 2-stage vs 3-stage StageRing latency on sm_86 MoE and dense projections.
inline constexpr int mma_ring_stages = 3;

inline constexpr model::Count lm_head_top_k = static_cast<model::Count>(sampling::top_k_bound);
inline constexpr model::Count lm_head_mask_words_u32 = model::vocab_per_card / 32;
inline constexpr model::Count qsa_max_compressed_blocks = model::max_positions / model::idx_compress_ratio;
inline constexpr model::Count radix_bins = 256;
inline constexpr model::Count mma_tile_m = 16;
inline constexpr model::Count mma_tile_n = 8;
inline constexpr model::Count mma_tile_k = 16;

static_assert(persistent_ctas == 82, "RTX 3090 has 82 enabled SMs");
static_assert(model::hidden % nvlink_tiles == 0 && nvlink_tile_cols == 256, "H=2048 splits into 8 exact 256-col NVLink4 tiles");
static_assert(nvlink_tile_bytes_m1 == 512, "each M=1 NVLink4 tile is 512 bytes");
static_assert(nvlink_tiles + nvlink_prefetch_ctas <= persistent_ctas, "NVLink4 tile and spare prefetch CTAs fit within 82 SMs");
static_assert(model::vocab_per_card % 32 == 0 && lm_head_mask_words_u32 == 3'880, "vocab shard aligns to 32-bit grammar mask words");
static_assert(qsa_max_compressed_blocks == 262'144, "1M context compresses to 262,144 4-token indexer blocks");

// Persistent megakernel resource budget: 8 warps (4 producer + 4 consumer warpgroup), 1 CTA/SM across all 82 SMs.
// At 256 threads and 1 block/SM, sm_86 assigns 2 warps/scheduler -> full 255-register cap with zero occupancy loss.
// @limitKind provisional
// @guards Persistent CTA thread geometry (256 vs 512 threads) and 99 KiB SMEM ceiling on sm_86.
// @measure Compare 256-thread (8-warp) vs 512-thread (16-warp) step latency on 2x RTX 3090 under ptxas -v.
inline constexpr int mega_threads = 256;
inline constexpr int mega_blocks_per_sm = 1;
inline constexpr int mega_smem_bytes = 80 * 1024;
inline constexpr prims::Budget mega_budget = {
    .threads = mega_threads,
    .registers_per_thread = prims::sm86.max_registers_per_thread,
    .shared_bytes = mega_smem_bytes,
    .blocks_per_sm = mega_blocks_per_sm,
};
static_assert(prims::fits(mega_budget), "persistent megakernel budget must fit sm_86");
static_assert(mega_budget.shared_bytes <= prims::sm86.max_shared_per_block, "megakernel SMEM must stay within 99 KiB/block");

// GDN ReplaySSM commit kernel budget: 8 warps, 1 block/SM for 64 KiB on-chip FP32 state matrix (128x128).
inline constexpr int gdn_commit_smem_bytes = 68 * 1024;
inline constexpr prims::Budget gdn_commit_budget = {
    .threads = mega_threads,
    .registers_per_thread = 128,
    .shared_bytes = gdn_commit_smem_bytes,
    .blocks_per_sm = 1,
};
static_assert(prims::fits(gdn_commit_budget), "GDN replay commit budget must fit sm_86");
static_assert(gdn_commit_budget.shared_bytes <= prims::sm86.max_shared_per_block, "GDN commit SMEM must stay within 99 KiB/block");

#if defined(__CUDA_ARCH__)
using ProducerRole = prims::Warps<0, 4>;
using ConsumerRole = prims::Warps<4, 4>;
static_assert(prims::tiles<ProducerRole, ConsumerRole>(mega_budget), "Producer and Consumer warpgroups must tile the 256-thread CTA");

using MmaStageRing =
    prims::StageRing<mma_ring_stages, static_cast<unsigned>(ProducerRole::threads), static_cast<unsigned>(ConsumerRole::threads)>;
#endif
using ActTile8x64 = prims::fragment::XorSwizzle<128, 8>;
using ActTile64x64 = prims::fragment::XorSwizzle<128, 64>;
static_assert(prims::fragment::conflict_free<ActTile8x64>(), "8x64 activation SMEM tile must be bank-conflict-free");
static_assert(prims::fragment::conflict_free<ActTile64x64>(), "64x64 activation SMEM tile must be bank-conflict-free");

/** Structural concepts distinguishing decoder scaling modes without exact-type dispatch. */
template<class D>
concept HasPerChannelEpilogue = prims::WeightTileDecoder<D> && requires(typename D::EpilogueScale s) {
	s.row_top;
	s.row_bottom;
};

template<class D>
concept HasGroup16StepScale = prims::WeightTileDecoder<D> && requires(typename D::StepScale s) {
	s.row_top;
	s.row_bottom;
};

template<class D>
concept HasTensorScale2Epilogue = prims::WeightTileDecoder<D> && requires(typename D::EpilogueScale s) { s.scale_2; };

template<class D>
concept HasBlockScaleEpilogue = prims::WeightTileDecoder<D> && requires(typename D::EpilogueScale s) { s.block_scale; };

static_assert(HasPerChannelEpilogue<prims::Int8PerChanTile>);
static_assert(HasGroup16StepScale<prims::NvFp4Tile> && HasTensorScale2Epilogue<prims::NvFp4Tile>);
static_assert(HasBlockScaleEpilogue<prims::Fp8E4m3Tile>);

/** Element storage format of the Layer-2 PLE table prefetched from 1 GiB hugepage host RAM. */
enum class PleStorageFormat : unsigned char {
	Bf16 = 0,
	Fp8E4m3 = 1,
};

/** Execution mode for the TP2 vocab-parallel lm_head organ. */
enum class LmHeadMode : unsigned char {
	ScreenedFast = 0,
	ConstrainedOrLogprobs = 1,
};

/** Whether an HC pre-mix captures its `sub_in` (`mix`) output into the DFlash2 target tap buffer. */
enum class DFlash2Tap : unsigned char {
	None = 0,
	Capture = 1,
};

/** Maps a trunk layer index to its DFlash2 tap slot [0..4], or -1 if that layer is not tapped. */
[[nodiscard]] constexpr auto df2_tap_slot(unsigned layer) -> int {
	for (model::Count idx = 0; idx < model::df2_layers; ++idx) {
		if (static_cast<unsigned>(model::df2_tap_layers[idx]) == layer) {
			return static_cast<int>(idx);
		}
	}
	return -1;
}

static_assert(df2_tap_slot(19U) == 0 && df2_tap_slot(23U) == 1 && df2_tap_slot(27U) == 2 && df2_tap_slot(31U) == 3 &&
              df2_tap_slot(35U) == 4 && df2_tap_slot(15U) == -1 && df2_tap_slot(39U) == -1);

/** Maps a trunk layer index [0..39] to its GDN index [0..29] (valid only when `model::is_gdn_layer(layer)`). */
[[nodiscard]] constexpr auto gdn_layer_index(unsigned layer) -> unsigned {
	return layer - (layer / 4U);
}

/** Maps a trunk layer index [0..39] to its QSA index [0..9] (valid only when `model::is_qsa_layer(layer)`). */
[[nodiscard]] constexpr auto qsa_layer_index(unsigned layer) -> unsigned {
	return layer / 4U;
}

static_assert(gdn_layer_index(0U) == 0U && gdn_layer_index(1U) == 1U && gdn_layer_index(2U) == 2U && gdn_layer_index(4U) == 3U &&
              gdn_layer_index(38U) == 29U);
static_assert(qsa_layer_index(3U) == 0U && qsa_layer_index(19U) == 4U && qsa_layer_index(39U) == 9U);

/**
 * Representation-first container for up to 512 selected QSA compressed block IDs: private storage is populated
 * exclusively through `AscendingBlockWriter`, making unsorted or duplicate block IDs unrepresentable by construction.
 */
class SelectedBlocks {
public:
	static constexpr unsigned capacity = static_cast<unsigned>(model::idx_budget_blocks);

	[[nodiscard]] constexpr auto size() const -> unsigned {
		return count_;
	}

	[[nodiscard]] constexpr auto operator[](unsigned index) const -> unsigned {
		return ids_[index];
	}

	[[nodiscard]] constexpr auto data() const -> unsigned const* {
		return ids_;
	}

	/** Compile-time and test oracle verifying strictly ascending order across all `count_` entries. */
	[[nodiscard]] constexpr auto is_strictly_ascending() const -> bool {
		if (count_ > capacity) {
			return false;
		}
		for (unsigned idx = 1U; idx < count_; ++idx) {
			if (ids_[idx] <= ids_[idx - 1U]) {
				return false;
			}
		}
		return true;
	}

private:
	friend class AscendingBlockWriter;

	unsigned count_;
	unsigned ids_[capacity];
};

static_assert(__is_trivially_copyable(SelectedBlocks), "SelectedBlocks must stay trivially copyable for workspace/SMEM storage");

/** Monotonic single-direction writer into `SelectedBlocks`; rejects out-of-order or duplicate block IDs. */
class AscendingBlockWriter {
public:
	explicit constexpr AscendingBlockWriter(SelectedBlocks& target) : target_{&target}, count_{0U}, min_next_id_{0U} {
		target_->count_ = 0U;
	}

	/** Appends `block_id` only if strictly greater than every previously emitted ID and within the 512-block budget. */
	[[nodiscard]] constexpr auto try_push(unsigned block_id) -> bool {
		if (count_ >= SelectedBlocks::capacity || block_id < min_next_id_) {
			return false;
		}
		target_->ids_[count_] = block_id;
		++count_;
		min_next_id_ = block_id + 1U;
		return true;
	}

	/**
	 * Parallel-chunk emission helper: writes `block_id` at `index` inside a block-stride ascending scan where prefix
	 * sums guarantee strictly ascending indices and `block_id` order across threads.
	 */
	constexpr void write_verified_ascending(unsigned index, unsigned block_id) {
		if (index < SelectedBlocks::capacity) {
			target_->ids_[index] = block_id;
		}
	}

	/** Commits the final emitted count after parallel ascending chunk writes. */
	constexpr void finish(unsigned total_emitted) {
		unsigned const clamped = total_emitted <= SelectedBlocks::capacity ? total_emitted : SelectedBlocks::capacity;
		count_ = clamped;
		target_->count_ = clamped;
	}

	constexpr void commit() {
		target_->count_ = count_;
	}

private:
	SelectedBlocks* target_;
	unsigned count_;
	unsigned min_next_id_;
};

/** Compact per-token entry written into the GDN `ReplaySSM` ring during verify (matches `model::gdn_replay_bytes_per_slot`). */
struct alignas(16) GdnReplayEntry {
	prims::Bf16 k[model::gdn_k_heads_per_card * model::gdn_head_dim];
	prims::Bf16 v[model::gdn_v_heads_per_card * model::gdn_head_dim];
	float decay[model::gdn_v_heads_per_card];
	float beta[model::gdn_v_heads_per_card];
};

static_assert(sizeof(GdnReplayEntry) * model::gdn_layers * model::max_verify_rows == model::gdn_replay_bytes_per_slot(),
              "GdnReplayEntry must match model::gdn_replay_bytes_per_slot byte for byte");

/** Deterministic route-order MoE assignment entry linking one active token row to its top-8 rank and weight. */
struct alignas(8) MoeRoutePair {
	unsigned short row;
	unsigned short top_k_slot;
	float weight;
};

static_assert(sizeof(MoeRoutePair) == 8);

/** One router top-8 choice stored per active verify row. */
struct alignas(8) RouterChoice {
	unsigned expert_id;
	float weight;
};

static_assert(sizeof(RouterChoice) == 8);

/** Binary-compatible mirror of `engine::bake::LmHeadRowMeta` (`src/bake/lm_head_split.cc`). */
struct LmHeadRowMeta {
	float scale;
	float l2_err;
	float max_err;
	float row_l2;
	unsigned exception_begin;
	unsigned short exception_count;
	unsigned char max_exp;
	unsigned char pad;
};

static_assert(sizeof(LmHeadRowMeta) == 24, "LmHeadRowMeta ABI must match engine.bake byte for byte");

/** Binary-compatible mirror of `engine::bake::LmHeadException` (`src/bake/lm_head_split.cc`). */
struct LmHeadException {
	unsigned short col;
	unsigned short bf16_bits;
};

static_assert(sizeof(LmHeadException) == 4, "LmHeadException ABI must match engine.bake byte for byte");

/** Split-KV partial softmax accumulator for one `(row, q_head, split)` slice. */
struct alignas(16) QsaSplitPartial {
	float max_logit;
	float sum_exp;
	float pad[2];
	float acc[model::qsa_head_dim];
};

static_assert(sizeof(QsaSplitPartial) == (4 + model::qsa_head_dim) * sizeof(float));

/** One per-layer Hyper-Connection weight descriptor (replicated on both cards to eliminate all 80 HC all-reduces). */
struct HcWeights {
	prims::Bf16 const* norm;
	prims::Chunk const* w_down;
	float const* w_down_scales;
	prims::Chunk const* w_up;
	float const* w_up_scales;
	prims::Bf16 const* w_inj;
};

/** Layer-2 PLE / N-gram Engram projection and dilated conv weights (lossless BF16). */
struct PleWeights {
	prims::Chunk const* w_key;
	prims::Chunk const* w_val;
	prims::Bf16 const* k_norm;
	prims::Bf16 const* q_norm;
	prims::Bf16 const* conv_norm;
	prims::Bf16 const* conv_weight;
};

/** One GDN layer's per-card weights (TP2 split: 8 K / 16 V heads per card). */
struct GdnLayerWeights {
	prims::Chunk const* qkv_proj;
	float const* qkv_scales;
	prims::Chunk const* z_proj;
	float const* z_scales;
	prims::Bf16 const* a_proj;
	prims::Bf16 const* b_proj;
	prims::Bf16 const* conv_weight;
	float const* a_log;
	float const* dt_bias;
	prims::Bf16 const* out_norm;
	prims::Chunk const* out_proj;
	float const* out_scales;
};

/** One QSA layer's per-card weights (TP2 split: 8 Q / 1 KV head per card; replicated Indexer). */
struct QsaLayerWeights {
	prims::Chunk const* q_gate_proj;
	float const* q_gate_scales;
	prims::Chunk const* kv_proj;
	float const* kv_scales;
	prims::Bf16 const* q_norm;
	prims::Bf16 const* k_norm;
	prims::Bf16 const* idx_qk_proj;
	prims::Bf16 const* idx_q_norm;
	prims::Bf16 const* idx_k_norm;
	prims::Chunk const* o_proj;
	float const* o_scales;
};

/** One MoE layer's per-card weights (256 routed experts + 1 shared expert, TP2 width-split 256 cols/card). */
struct MoeLayerWeights {
	prims::Bf16 const* router_weight;
	prims::Chunk const* expert_gate_w;
	void const* expert_gate_scales;
	float const* expert_gate_scale2;
	prims::Chunk const* expert_up_w;
	void const* expert_up_scales;
	float const* expert_up_scale2;
	prims::Chunk const* expert_down_w;
	void const* expert_down_scales;
	float const* expert_down_scale2;
	prims::Chunk const* shared_gate_w;
	float const* shared_gate_scales;
	prims::Chunk const* shared_up_w;
	float const* shared_up_scales;
	prims::Chunk const* shared_down_w;
	float const* shared_down_scales;
	prims::Bf16 const* shared_gate_vec;
};

/** 3-plane bit-split exact BF16 vocab-parallel `lm_head` shard (`124,160` rows/card). */
struct LmHeadWeights {
	unsigned char const* hi4;
	unsigned char const* mid4;
	unsigned char const* lo8;
	LmHeadRowMeta const* row_meta;
	LmHeadException const* exceptions;
};

/** Device-side table of all Qwen4-35B-A3B layer weights for one card. */
struct MegaWeights {
	HcWeights attn_hc[model::layers];
	HcWeights moe_hc[model::layers];
	HcWeights final_hc;
	PleWeights ple;
	GdnLayerWeights gdn[model::gdn_layers];
	QsaLayerWeights qsa[model::qsa_layers];
	MoeLayerWeights moe[model::layers];
	LmHeadWeights lm_head;
};

/** Exact 128-byte-aligned byte offsets of every scratch buffer inside the per-card 512 MiB workspace. */
struct MegaWorkspaceLayout {
	model::Count hc_stream;
	model::Count hc_norm_scratch;
	model::Count hc_z_scratch;
	model::Count hc_sub_in;
	model::Count hc_inj;
	model::Count hc_final;
	model::Count df2_mix_taps;
	model::Count ple_staging;
	model::Count ple_k_buf;
	model::Count ple_v_buf;
	model::Count ple_gv;
	model::Count sublayer_local_partial;
	model::Count nvlink_peer_inbox;
	model::Count nvlink_tile_flags;
	model::Count cta_phase_epochs;
	model::Count cta_broadcast_epoch;
	model::Count gdn_qkv_raw_ring;
	model::Count gdn_qkv_act;
	model::Count gdn_z_buf;
	model::Count gdn_ab_buf;
	model::Count gdn_out_buf;
	model::Count gdn_replay_ring;
	model::Count qsa_q_gate_buf;
	model::Count qsa_kv_buf;
	model::Count qsa_idx_q_buf;
	model::Count qsa_idx_scores;
	model::Count qsa_selected_blocks;
	model::Count qsa_split_kv;
	model::Count qsa_attn_out;
	model::Count moe_router_topk;
	model::Count moe_csr_offsets;
	model::Count moe_csr_active_experts;
	model::Count moe_csr_active_count;
	model::Count moe_csr_pairs;
	model::Count moe_gate_buf;
	model::Count moe_up_buf;
	model::Count moe_hidden_buf;
	model::Count moe_shared_gate;
	model::Count moe_shared_up;
	model::Count moe_shared_hidden;
	model::Count moe_shared_out;
	model::Count moe_slot_out;
	model::Count moe_work_counter;
	model::Count lm_head_row_approx;
	model::Count lm_head_row_upper;
	model::Count lm_head_survivor_bits;
	model::Count lm_head_cta_top64;
	model::Count lm_head_local_top64;
	model::Count lm_head_peer_top64;
	model::Count lm_head_peer_flag;
	model::Count lm_head_merged_top64;
	model::Count lm_head_threshold;
	model::Count total_bytes;
};

[[nodiscard]] consteval auto align128(model::Count offset) -> model::Count {
	return model::divide_up(offset, l2_line_bytes) * l2_line_bytes;
}

struct MegaBumpCursor {
	model::Count pos = 0;

	[[nodiscard]] consteval auto reserve(model::Count bytes) -> model::Count {
		pos = align128(pos);
		model::Count const at = pos;
		pos += bytes;
		return at;
	}
};

[[nodiscard]] consteval auto compute_workspace_layout() -> MegaWorkspaceLayout {
	MegaWorkspaceLayout layout{};
	MegaBumpCursor bump{};

	constexpr model::Count M = model::max_verify_rows;
	constexpr model::Count H = model::hidden;
	constexpr model::Count bf16 = sizeof(prims::Bf16);
	constexpr model::Count f32 = sizeof(float);
	constexpr model::Count u32 = sizeof(unsigned);
	constexpr model::Count u64 = sizeof(unsigned long long);

	layout.hc_stream = bump.reserve(M * model::hc_hidden * bf16);
	layout.hc_norm_scratch = bump.reserve(M * model::hc_hidden * bf16);
	layout.hc_z_scratch = bump.reserve(M * model::hc_lowrank * bf16);
	layout.hc_sub_in = bump.reserve(M * H * bf16);
	layout.hc_inj = bump.reserve(M * model::hc_count * f32);
	layout.hc_final = bump.reserve(M * H * bf16);
	layout.df2_mix_taps = bump.reserve(model::df2_layers * M * H * bf16);

	layout.ple_staging = bump.reserve(M * H * bf16);
	layout.ple_k_buf = bump.reserve(M * model::hc_hidden * bf16);
	layout.ple_v_buf = bump.reserve(M * H * bf16);
	layout.ple_gv = bump.reserve(M * model::hc_hidden * bf16);

	layout.sublayer_local_partial = bump.reserve(nvlink_slots * M * H * bf16);
	layout.nvlink_peer_inbox = bump.reserve(nvlink_slots * M * H * bf16);
	layout.nvlink_tile_flags = bump.reserve(nvlink_slots * nvlink_tiles * l2_line_bytes);
	layout.cta_phase_epochs = bump.reserve(persistent_ctas * u64);
	layout.cta_broadcast_epoch = bump.reserve(l2_line_bytes);

	layout.gdn_qkv_raw_ring = bump.reserve(model::gdn_layers * M * model::gdn_conv_channels_per_card * bf16);
	layout.gdn_qkv_act = bump.reserve(M * model::gdn_conv_channels_per_card * bf16);
	layout.gdn_z_buf = bump.reserve(M * model::gdn_v_heads_per_card * model::gdn_head_dim * bf16);
	layout.gdn_ab_buf = bump.reserve(M * 2 * model::gdn_v_heads_per_card * f32);
	layout.gdn_out_buf = bump.reserve(M * model::gdn_v_heads_per_card * model::gdn_head_dim * bf16);
	layout.gdn_replay_ring = bump.reserve(model::gdn_replay_bytes_per_slot());

	layout.qsa_q_gate_buf = bump.reserve(M * 2 * model::qsa_q_heads_per_card * model::qsa_head_dim * bf16);
	layout.qsa_kv_buf = bump.reserve(M * 2 * model::qsa_kv_heads_per_card * model::qsa_head_dim * bf16);
	layout.qsa_idx_q_buf = bump.reserve(M * model::idx_q_heads * model::idx_head_dim * bf16);
	layout.qsa_idx_scores = bump.reserve(M * qsa_max_compressed_blocks * u32);
	layout.qsa_selected_blocks = bump.reserve(M * sizeof(SelectedBlocks));
	layout.qsa_split_kv = bump.reserve(M * model::qsa_q_heads_per_card * qsa_kv_splits * sizeof(QsaSplitPartial));
	layout.qsa_attn_out = bump.reserve(M * model::qsa_q_heads_per_card * model::qsa_head_dim * bf16);

	layout.moe_router_topk = bump.reserve(M * model::top_k_experts * sizeof(RouterChoice));
	layout.moe_csr_offsets = bump.reserve((model::num_experts + 1) * u32);
	layout.moe_csr_active_experts = bump.reserve(model::num_experts * u32);
	layout.moe_csr_active_count = bump.reserve(l2_line_bytes);
	layout.moe_csr_pairs = bump.reserve(M * model::top_k_experts * sizeof(MoeRoutePair));
	layout.moe_gate_buf = bump.reserve(M * model::top_k_experts * model::moe_inter_per_card * bf16);
	layout.moe_up_buf = bump.reserve(M * model::top_k_experts * model::moe_inter_per_card * bf16);
	layout.moe_hidden_buf = bump.reserve(M * model::top_k_experts * model::moe_inter_per_card * bf16);
	layout.moe_shared_gate = bump.reserve(M * model::shared_inter_per_card * bf16);
	layout.moe_shared_up = bump.reserve(M * model::shared_inter_per_card * bf16);
	layout.moe_shared_hidden = bump.reserve(M * model::shared_inter_per_card * bf16);
	layout.moe_shared_out = bump.reserve(M * H * bf16);
	layout.moe_slot_out = bump.reserve(M * model::top_k_experts * H * bf16);
	layout.moe_work_counter = bump.reserve(l2_line_bytes);

	layout.lm_head_row_approx = bump.reserve(M * model::vocab_per_card * f32);
	layout.lm_head_row_upper = bump.reserve(M * model::vocab_per_card * f32);
	layout.lm_head_survivor_bits = bump.reserve(M * lm_head_mask_words_u32 * u32);
	layout.lm_head_cta_top64 = bump.reserve(persistent_ctas * M * lm_head_top_k * sizeof(sampling::Candidate));
	layout.lm_head_local_top64 = bump.reserve(M * lm_head_top_k * sizeof(sampling::Candidate));
	layout.lm_head_peer_top64 = bump.reserve(M * lm_head_top_k * sizeof(sampling::Candidate));
	layout.lm_head_peer_flag = bump.reserve(M * l2_line_bytes);
	layout.lm_head_merged_top64 = bump.reserve(M * lm_head_top_k * sizeof(sampling::Candidate));
	layout.lm_head_threshold = bump.reserve(M * l2_line_bytes);

	layout.total_bytes = align128(bump.pos);
	return layout;
}

inline constexpr MegaWorkspaceLayout mega_workspace = compute_workspace_layout();

static_assert(mega_workspace.total_bytes <= model::workspace_bytes,
              "MegaWorkspaceLayout must fit cleanly inside model::workspace_bytes (512 MiB)");
static_assert(mega_workspace.hc_stream % l2_line_bytes == 0 && mega_workspace.gdn_replay_ring % l2_line_bytes == 0 &&
                  mega_workspace.nvlink_peer_inbox % l2_line_bytes == 0 && mega_workspace.lm_head_peer_top64 % l2_line_bytes == 0,
              "every workspace region starts on a 128-byte L2 cache line");

/**
 * Runtime-only POD ABI struct passed by value to every persistent megakernel entry: carries ZERO shape dimensions,
 * only device/pinned pointers, runtime token/slot/position arrays, epoch counter, and mode enums.
 */
struct MegaParams {
	MegaWeights const* weights;
	unsigned char* workspace;
	unsigned char* peer_workspace;
	prims::Bf16 const* embed_tokens;
	void const* ple_staging_host;
	unsigned long long const* ple_ready_flag;
	unsigned long long ple_ready_epoch;
	void* gdn_states;
	prims::Bf16* gdn_conv_states;
	prims::Bf16* ple_conv_states;
	void* kv_pool;
	prims::Bf16* idx_k_pool;
	prims::Bf16* idx_k_tail;
	unsigned const* block_tables;
	unsigned const* token_ids;
	unsigned const* row_slots;
	unsigned const* row_positions;
	unsigned long long active_row_mask;
	unsigned active_rows;
	unsigned step_epoch;
	unsigned const* grammar_mask;
	sampling::Rule const* sampling_rules;
	int const* draft_tokens;
	sampling::Candidate const* draft_candidates;
	unsigned draft_depth;
	unsigned draft_candidate_stride;
	sampling::Settled* settled_out;
	float* logprobs_out;
	unsigned long long* completion_flag;
	model::Card card;
	PleStorageFormat ple_format;
	LmHeadMode lm_head_mode;
	model::GdnStateFormat gdn_state_format;
};

static_assert(__is_trivially_copyable(MegaParams) && __is_standard_layout(MegaParams),
              "MegaParams crosses the CUDA driver launch ABI as plain bytes");
static_assert(sizeof(MegaParams) <= 512, "MegaParams fits comfortably inside CUDA kernel parameter space");

/** Runtime-only POD ABI struct for batched `hadal_gdn_replay_commit` of accepted tokens 0..accepted-1. */
struct GdnCommitParams {
	unsigned char const* workspace;
	void* gdn_states;
	prims::Bf16* gdn_conv_states;
	unsigned const* row_slots;
	unsigned long long active_row_mask;
	unsigned accepted_rows;
	model::GdnStateFormat state_format;
};

static_assert(__is_trivially_copyable(GdnCommitParams) && __is_standard_layout(GdnCommitParams),
              "GdnCommitParams crosses the CUDA driver launch ABI as plain bytes");

/** Casts an aligned pointer to `Dst*` with compile-time alignment annotation (satisfies `-Wcast-align` cleanly). */
template<class Dst, class Src>
[[nodiscard]] constexpr auto aligned_ptr(Src* ptr) -> Dst* {
	/* SAFETY: caller guarantees `ptr` is aligned to at least `alignof(Dst)`. */
	return static_cast<Dst*>(__builtin_assume_aligned(ptr, alignof(Dst)));
}

template<class Dst, class Src>
[[nodiscard]] constexpr auto aligned_ptr(Src const* ptr) -> Dst const* {
	/* SAFETY: caller guarantees `ptr` is aligned to at least `alignof(Dst)`. */
	return static_cast<Dst const*>(__builtin_assume_aligned(ptr, alignof(Dst)));
}

/** Typed pointer view into a 128-byte-aligned region of `base`. */
template<class T>
[[nodiscard]] constexpr auto ws_ptr(unsigned char* base, model::Count offset) -> T* {
	return aligned_ptr<T>(base + offset);
}

template<class T>
[[nodiscard]] constexpr auto ws_ptr(unsigned char const* base, model::Count offset) -> T const* {
	return aligned_ptr<T>(base + offset);
}

/** Whether verify row `row` is active (inactive/padded rows never mutate GDN or PLE recurrent/conv state). */
[[nodiscard]] constexpr auto row_is_active(unsigned long long active_row_mask, unsigned row) -> bool {
	return row < static_cast<unsigned>(model::max_verify_rows) && ((active_row_mask >> row) & 1ULL) != 0ULL;
}

/** Shared-memory layout for every persistent megakernel CTA: persistent mbarriers + 128-byte-aligned phase scratch. */
struct alignas(128) MegaShared {
	alignas(8) unsigned long long phase_bar;
	prims::StageBarriers<mma_ring_stages> mma_barriers;
	alignas(128) unsigned char arena[76 * 1024];
};

static_assert(sizeof(MegaShared) <= static_cast<decltype(sizeof(0))>(mega_budget.shared_bytes),
              "MegaShared must fit within mega_budget.shared_bytes");
static_assert(alignof(MegaShared) == 128, "MegaShared is 128-byte aligned for swizzled tiles and cp.async");

/** Borrows the CTA's phase-specific shared struct from `MegaShared::arena`, proven to fit at compile time. */
template<class Phase>
[[nodiscard]] constexpr auto arena_as(MegaShared& smem) -> Phase& {
	static_assert(sizeof(Phase) <= sizeof(MegaShared::arena), "phase shared layout exceeds MegaShared::arena");
	static_assert(alignof(Phase) <= 128, "phase shared layout exceeds 128-byte alignment");
	/* SAFETY: phases execute sequentially behind mbarrier fences and never overlap in MegaShared::arena. */
	return *aligned_ptr<Phase>(smem.arena);
}

#if defined(__CUDA_ARCH__)

/** Per-CTA persistent execution context carrying the mbarrier parity, StageRing cursor, and monotonic GPU epoch. */
struct MegaExec {
	MegaShared* smem;
	unsigned cta;
	unsigned tid;
	unsigned warp;
	unsigned lane;
	unsigned phase_parity;
	MmaStageRing::Cursor ring_cursor;
	unsigned long long gpu_epoch;
	unsigned nvlink_gen;

	/** Block-wide mbarrier arrival + parity wait: zero `__syncthreads` in steady state. */
	__attribute__((device, always_inline)) void sync_cta() {
		prims::Mbarrier const bar = {.address = prims::shared_address(&smem->phase_bar)};
		bar.arrive();
		bar.wait(phase_parity, prims::block_backoff);
		phase_parity ^= 1U;
	}

	/**
	 * Atomic-free cross-CTA GPU barrier via single-writer L2-resident epoch flags: every CTA publishes `cta_epochs[cta]`
	 * with `st.release.gpu`, CTA 0 warp 0 scans all 82 flags via `ld.acquire.gpu` + `warp_and` and publishes
	 * `broadcast_epoch`, and CTAs 1..81 poll `broadcast_epoch` with `nanosleep` backoff.
	 */
	__attribute__((device, always_inline)) void sync_grid(unsigned char* workspace) {
		sync_cta();
		unsigned long long const ep = ++gpu_epoch;
		auto* const cta_flags = ws_ptr<unsigned long long>(workspace, mega_workspace.cta_phase_epochs);
		auto* const bcast_flag = ws_ptr<unsigned long long>(workspace, mega_workspace.cta_broadcast_epoch);
		if (tid == 0U) {
			prims::store_release<prims::Scope::Gpu>(cta_flags + cta, ep);
		}
		if (cta == 0U) {
			if (warp == 0U) {
				unsigned sleep = prims::remote_backoff.first_ns;
				for (;;) {
					bool ready = true;
#pragma unroll
					for (unsigned base = 0U; base < static_cast<unsigned>(persistent_ctas); base += 32U) {
						unsigned const idx = base + lane;
						if (idx < static_cast<unsigned>(persistent_ctas)) {
							ready = ready && (prims::load_acquire<prims::Scope::Gpu>(cta_flags + idx) >= ep);
						}
					}
					if (prims::warp_and(ready ? 1U : 0U) != 0U) {
						break;
					}
					prims::nanosleep(sleep);
					sleep = sleep * 2U < prims::remote_backoff.ceiling_ns ? sleep * 2U : prims::remote_backoff.ceiling_ns;
				}
				if (lane == 0U) {
					prims::store_release<prims::Scope::Gpu>(bcast_flag, ep);
				}
			}
		} else if (tid == 0U) {
			prims::EpochReader<prims::Scope::Gpu>{.flag = bcast_flag}.await(ep, prims::remote_backoff);
		}
		sync_cta();
	}

	/** Single-hop GPU broadcast from CTA 0 to all 82 CTAs (used after CTA 0 builds CSR or merges top-64). */
	__attribute__((device, always_inline)) void broadcast_from_cta0(unsigned char* workspace) {
		sync_cta();
		unsigned long long const ep = ++gpu_epoch;
		auto* const bcast_flag = ws_ptr<unsigned long long>(workspace, mega_workspace.cta_broadcast_epoch);
		if (cta == 0U) {
			if (tid == 0U) {
				prims::store_release<prims::Scope::Gpu>(bcast_flag, ep);
			}
		} else if (tid == 0U) {
			prims::EpochReader<prims::Scope::Gpu>{.flag = bcast_flag}.await(ep, prims::remote_backoff);
		}
		sync_cta();
	}

	/** Deterministic 8-warp FP32 sum in SMEM (fixed warp order 0..7, identical bits on every run). */
	[[nodiscard]] __attribute__((device, always_inline)) auto block_sum_f32(float value, float* warp_scratch) -> float {
		float const wsum = prims::warp_sum(value);
		if (lane == 0U) {
			warp_scratch[warp] = wsum;
		}
		sync_cta();
		float total = 0.0F;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) {
			total += warp_scratch[w];
		}
		sync_cta();
		return total;
	}
};

/** Loads a 4-byte-aligned BF16 pair from `base` at pair index `pair_idx` under `pol`. */
template<prims::Eviction Ev>
[[nodiscard]] __attribute__((device)) inline auto load_bf16x2_at(prims::Bf16 const* base, model::Count pair_idx, prims::Policy<Ev> pol)
    -> prims::Bf16x2 {
	auto const* const words = aligned_ptr<unsigned>(base);
	return {.bits = prims::load_word(words + pair_idx, pol)};
}

/** Stores a 4-byte-aligned BF16 pair into `base` at pair index `pair_idx` under `pol`. */
template<prims::Eviction Ev>
__attribute__((device)) inline void store_bf16x2_at(prims::Bf16* base, model::Count pair_idx, prims::Bf16x2 pair, prims::Policy<Ev> pol) {
	auto* const words = aligned_ptr<unsigned>(base);
	prims::store_word(words + pair_idx, pair.bits, pol);
}

/** Loads one BF16 scalar from a 4-byte-aligned array `base` at element index `elem_idx` under `pol`. */
template<prims::Eviction Ev>
[[nodiscard]] __attribute__((device)) inline auto load_bf16_at(prims::Bf16 const* base, model::Count elem_idx, prims::Policy<Ev> pol)
    -> float {
	prims::Bf16x2 const pair = load_bf16x2_at(base, elem_idx / 2, pol);
	return (elem_idx & 1U) == 0U ? prims::widen_first(pair) : prims::widen_second(pair);
}

/**
 * Warp-specialized `cp.async` + `StageRing` + `WeightTileDecoder` + `mma.sync.m16n8k16` GEMM building block for
 * dense projections (`OutRows` x `InCols`, multiples of 64/K_chunk): producers asynchronously stream both weights
 * (`Eviction::First`) and XOR-swizzled activations (`Eviction::Last`) through the 3-stage `StageRing` with ZERO
 * block barriers inside the inner K-loop, while the 4-warp consumer warpgroup decodes weights in registers and runs
 * `ldmatrix.x4` + `mma.sync.m16n8k16` with FP32 accumulation.
 */
template<prims::WeightTileDecoder Decoder, unsigned OutRows, unsigned InCols>
__attribute__((device, always_inline)) inline void warp_specialized_dense_gemm(MegaExec& exec, prims::Bf16 const* input_bf16, prims::Chunk const* weights,
                                                                float const* scales, prims::Bf16* output_bf16, unsigned active_rows,
                                                                unsigned row_tile_begin, unsigned row_tile_end) {
	static_assert(OutRows % 64U == 0U, "dense projection rows must tile 4 consumer warps x 16 MMA rows");
	static_assert(InCols % static_cast<unsigned>(Decoder::tile_k_per_chunk) == 0U,
	              "dense projection K must be a multiple of the decoder chunk width");
	constexpr unsigned k_chunk_stride = static_cast<unsigned>(Decoder::tile_k_per_chunk);
	constexpr unsigned act_chunks_per_row = k_chunk_stride / 8U;
	static_assert(act_chunks_per_row <= static_cast<unsigned>(ActTile8x64::chunks_per_row),
	              "activation sub-tile must fit inside XOR-swizzled 8x64 tile");

	struct StageSlot {
		alignas(128) prims::Chunk weights[4U * 32U];
		alignas(128) unsigned char act_tile[ActTile8x64::bytes];
	};
	struct DenseGemmShared {
		StageSlot stages[mma_ring_stages];
		float out_scratch[4][16][8];
	};
	static_assert(sizeof(DenseGemmShared) <= sizeof(MegaShared::arena));

	DenseGemmShared& sh = arena_as<DenseGemmShared>(*exec.smem);
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto const ring = MmaStageRing::at(exec.smem->mma_barriers);

	constexpr unsigned k_iters = InCols / k_chunk_stride;
	constexpr unsigned chunks_per_row_tile = 4U * 32U;
	constexpr unsigned row_tile_chunk_stride = k_iters * chunks_per_row_tile;

	unsigned const n_tiles = (active_rows + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);

	for (unsigned rtile = row_tile_begin; rtile < row_tile_end; ++rtile) {
		unsigned const out_row_base = rtile * 64U;
		for (unsigned nt = 0U; nt < n_tiles; ++nt) {
			unsigned const tok_base = nt * 8U;
			prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			MmaStageRing::Cursor cur = exec.ring_cursor;

			if (ProducerRole::holds(exec.warp)) {
				unsigned const p_tid = ProducerRole::rank(exec.warp) * 32U + exec.lane;
				for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
					ring.await_free(cur, prims::block_backoff);
					StageSlot& slot = sh.stages[cur.stage];
					// Weight stream: single-use Eviction::First with 256B DRAM prefetch.
					prims::Chunk const* const w_src =
					    weights + static_cast<model::Count>(rtile) * row_tile_chunk_stride +
					    static_cast<model::Count>(k_iter) * chunks_per_row_tile + p_tid;
					prims::copy_async<prims::Prefetch::Chunk256>(prims::shared_address(slot.weights + p_tid), w_src, once);
					// Activation sub-tile: reused Eviction::Last into XOR-swizzled SMEM (at most 8 * 8 = 64 chunks < 128 producers).
					if (p_tid < 8U * act_chunks_per_row) {
						unsigned const r_loc = p_tid / act_chunks_per_row;
						unsigned const c_chunk = p_tid % act_chunks_per_row;
						unsigned const tok = tok_base + r_loc < active_rows ? tok_base + r_loc : 0U;
						model::Count const k_base = static_cast<model::Count>(k_iter) * k_chunk_stride;
						auto const* const a_src = aligned_ptr<prims::Chunk>(
						    input_bf16 + static_cast<model::Count>(tok) * InCols + k_base + model::Count{8} * c_chunk);
						int const swiz_off = ActTile8x64::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk));
						prims::copy_async<prims::Prefetch::None>(prims::shared_address(slot.act_tile + swiz_off), a_src, reused);
					}
					ring.filled_on_copies(cur);
					cur = cur.next();
				}
			} else {
				unsigned const c_warp = ConsumerRole::rank(exec.warp);
				for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
					ring.await_filled(cur, prims::block_backoff);
					StageSlot const& slot = sh.stages[cur.stage];
					prims::Chunk const w_chunk = prims::load_shared(prims::shared_address(slot.weights + c_warp * 32U + exec.lane));
					typename Decoder::Decoded const decoded = Decoder::decode(w_chunk);

#pragma unroll
					for (int step = 0; step < Decoder::k_steps_per_chunk; ++step) {
						unsigned const b_row = exec.lane % 8U;
						unsigned const b_chunk = static_cast<unsigned>(step) * 2U + ((exec.lane / 8U) % 2U);
						int const swiz_off = ActTile8x64::offset(static_cast<int>(b_row), static_cast<int>(b_chunk));
						prims::Matrices4 const mats =
						    prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(prims::shared_address(slot.act_tile + swiz_off));
						prims::BFragment const b_frag = {.reg = {mats.reg[0], mats.reg[1]}};
						typename Decoder::StepScale const step_scale{};
						prims::AFragment const a_frag = Decoder::apply_step_scale(decoded.step[step], step_scale);
						prims::mma(acc, a_frag, b_frag);
					}
					ring.drained(cur);
					cur = cur.next();
				}

				unsigned const row_top = out_row_base + c_warp * 16U + (exec.lane / 4U);
				unsigned const row_bot = row_top + 8U;
				if constexpr (HasPerChannelEpilogue<Decoder>) {
					float const s_top = scales != nullptr ? scales[row_top] : 1.0F;
					float const s_bot = scales != nullptr ? scales[row_bot] : 1.0F;
					acc = Decoder::apply_epilogue(acc, {.row_top = s_top, .row_bottom = s_bot});
				} else {
					typename Decoder::EpilogueScale const ep{};
					acc = Decoder::apply_epilogue(acc, ep);
				}

				unsigned const g = exec.lane / 4U;
				unsigned const t = exec.lane % 4U;
				sh.out_scratch[c_warp][g][2U * t] = acc.reg[0];
				sh.out_scratch[c_warp][g][2U * t + 1U] = acc.reg[1];
				sh.out_scratch[c_warp][g + 8U][2U * t] = acc.reg[2];
				sh.out_scratch[c_warp][g + 8U][2U * t + 1U] = acc.reg[3];
				prims::sync_warp();

				for (unsigned col_n = 0U; col_n < 8U; ++col_n) {
					unsigned const tok = tok_base + col_n;
					if (tok < active_rows && exec.lane < 8U) {
						unsigned const r_pair = exec.lane * 2U;
						prims::Bf16x2 const packed =
						    prims::pack_bf16x2(sh.out_scratch[c_warp][r_pair][col_n], sh.out_scratch[c_warp][r_pair + 1U][col_n]);
						store_bf16x2_at(output_bf16 + static_cast<model::Count>(tok) * OutRows + out_row_base +
						                    model::Count{16} * c_warp,
						                static_cast<model::Count>(exec.lane), packed, reused);
					}
				}
			}
			exec.ring_cursor = cur;
			exec.sync_cta();
		}
	}
}

/**
 * Inline one-sided NVLink4 tile push for all 8 x 256-col output tiles of `local_partial`: CTAs 0..7 push their
 * tile's 128-bit chunks via `PeerTilePush<512U>` (`st.global.v4.u32` peer store + `Eviction::Last` local store)
 * and publish one `st.release.sys.global.u32` monotonic generation sentinel into the peer's local VRAM flag.
 */
__attribute__((device, always_inline)) inline void nvlink_push_output_tiles(MegaExec& exec, unsigned char* workspace, unsigned char* peer_workspace,
                                                             unsigned slot_idx, unsigned active_rows, unsigned generation) {
	if (exec.cta >= static_cast<unsigned>(nvlink_tiles)) {
		return;
	}
	unsigned const tile = exec.cta;
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto* const local_base = ws_ptr<prims::Bf16>(workspace, mega_workspace.sublayer_local_partial) +
	                         static_cast<model::Count>(slot_idx) * model::max_verify_rows * model::hidden;
	auto* const peer_base = ws_ptr<prims::Bf16>(peer_workspace, mega_workspace.nvlink_peer_inbox) +
	                        static_cast<model::Count>(slot_idx) * model::max_verify_rows * model::hidden;
	auto* const peer_flag = ws_ptr<unsigned>(peer_workspace, mega_workspace.nvlink_tile_flags) +
	                        (static_cast<model::Count>(slot_idx) * nvlink_tiles + tile) * (l2_line_bytes / sizeof(unsigned));

	constexpr unsigned chunks_per_tile_row = static_cast<unsigned>(nvlink_tile_bytes_m1 / sizeof(prims::Chunk));
	unsigned const total_chunks = active_rows * chunks_per_tile_row;
	for (unsigned idx = exec.tid; idx < total_chunks; idx += static_cast<unsigned>(mega_threads)) {
		unsigned const row = idx / chunks_per_tile_row;
		unsigned const c = idx % chunks_per_tile_row;
		model::Count const row_tile_off = static_cast<model::Count>(row) * model::hidden + tile * nvlink_tile_cols;
		auto* const local_tile_chunks = aligned_ptr<prims::Chunk>(local_base + row_tile_off);
		auto* const peer_tile_chunks = aligned_ptr<prims::Chunk>(peer_base + row_tile_off);
		prims::nvlink::PeerTilePush<static_cast<unsigned>(nvlink_tile_bytes_m1)> const pusher = {
		    .local_tile = local_tile_chunks,
		    .peer_tile = peer_tile_chunks,
		    .peer_flag = peer_flag,
		};
		prims::Chunk const val = prims::load(local_tile_chunks + c, reused);
		pusher.store_chunk(c, val, reused);
	}
	exec.sync_cta();
	if (exec.tid == 0U) {
		prims::nvlink::PeerTilePush<static_cast<unsigned>(nvlink_tile_bytes_m1)> const sentinel = {
		    .local_tile = nullptr,
		    .peer_tile = nullptr,
		    .peer_flag = peer_flag,
		};
		sentinel.publish(generation);
	}
}

#endif

}
