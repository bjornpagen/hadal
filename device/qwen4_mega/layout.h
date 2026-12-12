// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time workspace geometry, POD device ABI parameters, representation-first sorted QSA block selection,
// shared-memory arena, GPU epoch synchronization, and unified StageRing MMA GEMM for the 82-CTA persistent megakernel.
#pragma once

#include "model.h"
#include "prims/budget.h"
#include "prims/chunk.h"
#include "prims/fragment.h"
#include "prims/numeric.h"
#include "prims/stage_ring.h"
#include "prims/tile.h"
#include "prims/tile_decode.h"
#include "qwen4/hc_ple.h"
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
namespace qwen4 = engine::device::qwen4;
namespace sampling = engine::device::sampling;

using qwen4::HcInjectMode;
using qwen4::LmHeadException;
using qwen4::LmHeadRowMeta;
using qwen4::PleStorageFormat;
using qwen4::row_is_active;
#if defined(__CUDA_ARCH__)
using qwen4::aligned_ptr;
using qwen4::load_bf16_at;
using qwen4::load_bf16x2_at;
using qwen4::store_bf16x2_at;
using qwen4::ws_ptr;
#endif

inline constexpr model::Count persistent_ctas = static_cast<model::Count>(prims::sm86.sms);
inline constexpr model::Count l2_line_bytes = qwen4::l2_line_bytes;
using model::nvlink_tiles, model::nvlink_slots;
inline constexpr model::Count nvlink_tile_cols = model::hidden / nvlink_tiles;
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

inline constexpr unsigned lm_head_row_tile = 4;
inline constexpr model::Count lm_head_top_k = static_cast<model::Count>(sampling::top_k_bound);
inline constexpr model::Count lm_head_mask_words_u32 = model::vocab_per_card / 32;
inline constexpr model::Count qsa_max_compressed_blocks = model::max_positions / model::idx_compress_ratio;
inline constexpr model::Count mma_tile_n = 8;

static_assert(persistent_ctas == 82 && nvlink_tile_cols == 256 && nvlink_tile_bytes_m1 == 512 &&
              nvlink_tiles + nvlink_prefetch_ctas <= persistent_ctas &&
              lm_head_mask_words_u32 == 3'880 && qsa_max_compressed_blocks == 262'144);

struct alignas(128) GdnRecurrentShared {
	float state[model::gdn_head_dim][model::gdn_head_dim];
	float q[model::gdn_head_dim], k[model::gdn_head_dim], v[model::gdn_head_dim], out[model::gdn_head_dim];
};

struct MegaShared {
	prims::StageBarriers<mma_ring_stages> mma_barriers;
	alignas(GdnRecurrentShared) unsigned char arena[sizeof(GdnRecurrentShared)];
};

// @limitKind provisional
// @guards Persistent CTA thread geometry (256 vs 512 threads) and 99 KiB SMEM ceiling on sm_86.
// @measure Compare 256-thread (8-warp) vs 512-thread (16-warp) step latency on 2x RTX 3090 under ptxas -v.
inline constexpr int mega_threads = 256, mega_blocks_per_sm = 1;
inline constexpr prims::Budget mega_budget = {
    .threads = mega_threads, .registers_per_thread = prims::sm86.max_registers_per_thread,
    .shared_bytes = sizeof(MegaShared), .blocks_per_sm = mega_blocks_per_sm};
inline constexpr prims::Budget gdn_commit_budget = {
    .threads = mega_threads, .registers_per_thread = 128, .shared_bytes = sizeof(GdnRecurrentShared), .blocks_per_sm = 1};
static_assert(prims::fits(mega_budget) && prims::fits(gdn_commit_budget));
static_assert(sizeof(GdnRecurrentShared) == sizeof(MegaShared::arena) && sizeof(GdnRecurrentShared) == gdn_commit_budget.shared_bytes);

using ProducerRole = prims::Warps<0, 4>;
using ConsumerRole = prims::Warps<4, 4>;
static_assert(prims::tiles<ProducerRole, ConsumerRole>(mega_budget));
#if defined(__CUDA_ARCH__)
using MmaStageRing =
    prims::StageRing<mma_ring_stages, static_cast<unsigned>(ProducerRole::threads), static_cast<unsigned>(ConsumerRole::count)>;
#endif
using ActTile8x64 = prims::fragment::XorSwizzle<128, 8>;
using ActTile16x64 = prims::fragment::XorSwizzle<128, 16>;
static_assert(prims::fragment::conflict_free<ActTile8x64>() && prims::fragment::conflict_free<ActTile16x64>());

enum class DFlash2Tap : unsigned char { None = 0, Capture = 1 };

[[nodiscard]] constexpr auto df2_tap_slot(unsigned layer) -> int { return model::df2_tap_slot(static_cast<model::Count>(layer)); }
[[nodiscard]] constexpr auto gdn_layer_index(unsigned layer) -> unsigned { return static_cast<unsigned>(model::gdn_layer_index(static_cast<model::Count>(layer))); }
[[nodiscard]] constexpr auto qsa_layer_index(unsigned layer) -> unsigned { return static_cast<unsigned>(model::qsa_layer_index(static_cast<model::Count>(layer))); }

/** Representation-first sorted QSA compressed block list; populated only via `AscendingBlockWriter`. */
class SelectedBlocks {
public:
	static constexpr unsigned capacity = static_cast<unsigned>(model::idx_budget_blocks);
	[[nodiscard]] constexpr auto size() const -> unsigned { return count_; }
	[[nodiscard]] constexpr auto operator[](unsigned index) const -> unsigned { return ids_[index]; }
	[[nodiscard]] constexpr auto data() const -> unsigned const* { return ids_; }
	[[nodiscard]] constexpr auto is_strictly_ascending() const -> bool {
		if (count_ > capacity) { return false; }
		for (unsigned idx = 1U; idx < count_; ++idx) {
			if (ids_[idx] <= ids_[idx - 1U]) { return false; }
		}
		return true;
	}
private:
	friend class AscendingBlockWriter;
	unsigned count_;
	unsigned ids_[capacity];
};
static_assert(__is_trivially_copyable(SelectedBlocks));

class AscendingBlockWriter {
public:
	explicit constexpr AscendingBlockWriter(SelectedBlocks& target) : target_{&target}, count_{0U}, min_next_id_{0U} {}
	[[nodiscard]] constexpr auto try_push(unsigned block_id) -> bool {
		if (count_ >= SelectedBlocks::capacity || block_id < min_next_id_) { return false; }
		target_->ids_[count_++] = block_id;
		min_next_id_ = block_id + 1U;
		return true;
	}
	constexpr void write_verified_ascending(unsigned index, unsigned block_id) {
		if (index < SelectedBlocks::capacity) { target_->ids_[index] = block_id; }
	}
	constexpr void finish(unsigned total_emitted) {
		count_ = total_emitted <= SelectedBlocks::capacity ? total_emitted : SelectedBlocks::capacity;
		target_->count_ = count_;
	}
	constexpr void commit() { target_->count_ = count_; }
private:
	SelectedBlocks* target_;
	unsigned count_, min_next_id_;
};

struct alignas(16) GdnReplayEntry {
	prims::Bf16 k[model::gdn_k_heads_per_card * model::gdn_head_dim], v[model::gdn_v_heads_per_card * model::gdn_head_dim];
	float decay[model::gdn_v_heads_per_card], beta[model::gdn_v_heads_per_card];
};
struct alignas(4) MoeRoutePair { unsigned short row, top_k_slot; };
struct alignas(8) RouterChoice { unsigned expert_id; float weight; };
struct alignas(16) QsaSplitPartial { float max_logit, sum_exp, pad[2], acc[model::qsa_head_dim]; };

static_assert(sizeof(GdnReplayEntry) * model::gdn_layers * model::max_verify_rows == model::gdn_replay_bytes() &&
              sizeof(MoeRoutePair) == 4 && sizeof(RouterChoice) == 8 &&
              sizeof(QsaSplitPartial) == (4 + model::qsa_head_dim) * sizeof(float));

struct HcWeights {
	prims::Bf16 const* norm;
	prims::Chunk const* w_down;
	float const* w_down_scales;
	prims::Chunk const* w_up;
	float const* w_up_scales;
	prims::Bf16 const* w_inj;
};
struct PleWeights {
	prims::Chunk const *w_key, *w_val;
	prims::Bf16 const *k_norm, *q_norm, *conv_norm, *conv_weight;
};
struct GdnLayerWeights {
	prims::Chunk const* qkv_proj; float const* qkv_scales;
	prims::Chunk const* z_proj;   float const* z_scales;
	prims::Chunk const *a_proj, *b_proj;
	prims::Bf16 const* conv_weight;
	float const *a_log, *dt_bias;
	prims::Bf16 const* out_norm;
	prims::Chunk const* out_proj; float const* out_scales;
};
struct QsaLayerWeights {
	prims::Chunk const* q_gate_proj; float const* q_gate_scales;
	prims::Chunk const* k_proj;      float const* k_scales;
	prims::Chunk const* v_proj;      float const* v_scales;
	prims::Bf16 const *q_norm, *k_norm;
	prims::Chunk const* idx_qk_proj;
	prims::Bf16 const *idx_q_norm, *idx_k_norm;
	prims::Chunk const* o_proj;      float const* o_scales;
};
struct MoeLayerWeights {
	prims::Chunk const* router_weight;
	prims::Chunk const* expert_gate_w; void const* expert_gate_scales; float const* expert_gate_scale2;
	prims::Chunk const* expert_up_w;   void const* expert_up_scales;   float const* expert_up_scale2;
	prims::Chunk const* expert_down_w; void const* expert_down_scales; float const* expert_down_scale2;
	prims::Chunk const* shared_gate_w; float const* shared_gate_scales;
	prims::Chunk const* shared_up_w;   float const* shared_up_scales;
	prims::Chunk const* shared_down_w; float const* shared_down_scales;
	prims::Bf16 const* shared_gate_vec;
};
struct LmHeadWeights {
	unsigned char const *hi4, *mid4, *lo8;
	LmHeadRowMeta const* row_meta;
	LmHeadException const* exceptions;
};
struct MegaWeights {
	HcWeights attn_hc[model::layers], moe_hc[model::layers], final_hc;
	PleWeights ple;
	GdnLayerWeights gdn[model::gdn_layers];
	QsaLayerWeights qsa[model::qsa_layers];
	MoeLayerWeights moe[model::layers];
	LmHeadWeights lm_head;
};

struct MegaWorkspaceLayout {
	model::Count hc_stream, hc_norm_scratch, hc_z_scratch, hc_sub_in, hc_inj, hc_final, df2_mix_taps;
	model::Count ple_staging, ple_k_buf, ple_v_buf, ple_gv, ple_conv_in_ring;
	model::Count sublayer_local_partial, nvlink_peer_inbox;
	model::Count gdn_qkv_raw_ring, gdn_qkv_act, gdn_z_buf, gdn_ab_buf, gdn_out_buf, gdn_replay_ring;
	model::Count qsa_q_gate_buf, qsa_k_buf, qsa_v_buf, qsa_idx_qk_buf;
	model::Count qsa_idx_k_raw_ring;
	model::Count qsa_idx_scores, qsa_selected_blocks, qsa_split_kv, qsa_attn_out;
	model::Count moe_router_topk, moe_csr_offsets, moe_csr_active_experts, moe_csr_active_count, moe_csr_pairs, moe_shared_scalars;
	model::Count moe_gate_buf, moe_up_buf;
	model::Count moe_shared_gate, moe_shared_up, moe_shared_out, moe_slot_out, moe_work_counter;
	model::Count lm_head_row_upper, lm_head_cta_top64;
	model::Count lm_head_peer_top64, lm_head_merged_top64, lm_head_threshold, total_bytes;
};

[[nodiscard]] consteval auto compute_workspace_layout() -> MegaWorkspaceLayout {
	MegaWorkspaceLayout l{};
	model::BumpCursor b{};
	constexpr model::Count M = model::max_verify_rows, H = model::hidden, bf = sizeof(prims::Bf16), f32 = sizeof(float), u32 = sizeof(unsigned);
	l.hc_stream = b.reserve(M * model::hc_hidden * bf);                           l.hc_norm_scratch = b.reserve(M * model::hc_hidden * bf);
	l.hc_z_scratch = b.reserve(M * model::hc_lowrank * bf);                       l.hc_sub_in = b.reserve(M * H * bf);
	l.hc_inj = b.reserve(M * model::hc_count * f32);                              l.hc_final = b.reserve(M * H * bf);
	l.df2_mix_taps = b.reserve(model::df2_layers * M * H * bf);                   l.ple_staging = b.reserve(M * H * bf);
	l.ple_k_buf = b.reserve(M * model::hc_hidden * bf);                           l.ple_v_buf = b.reserve(M * H * bf);
	l.ple_gv = b.reserve(M * model::hc_hidden * bf);                              l.ple_conv_in_ring = b.reserve(M * model::hc_hidden * bf);
	// HC ends with a local grid barrier. Only the peer can start the other sublayer before this card finishes reading.
	l.sublayer_local_partial = b.reserve(M * H * bf);                             l.nvlink_peer_inbox = b.reserve(nvlink_slots * M * H * bf);
	l.gdn_qkv_raw_ring = b.reserve(model::gdn_layers * M * model::gdn_conv_channels_per_card * bf);
	l.gdn_qkv_act = b.reserve(M * model::gdn_conv_channels_per_card * bf);        l.gdn_z_buf = b.reserve(M * model::gdn_v_heads_per_card * model::gdn_head_dim * bf);
	l.gdn_ab_buf = b.reserve(M * 2 * model::gdn_v_heads_per_card * f32);          l.gdn_out_buf = b.reserve(M * model::gdn_v_heads_per_card * model::gdn_head_dim * bf);
	l.gdn_replay_ring = b.reserve(model::gdn_replay_bytes());            l.qsa_q_gate_buf = b.reserve(M * 2 * model::qsa_q_heads_per_card * model::qsa_head_dim * bf);
	l.qsa_k_buf = b.reserve(M * model::qsa_kv_heads_per_card * model::qsa_head_dim * bf);
	l.qsa_v_buf = b.reserve(M * model::qsa_kv_heads_per_card * model::qsa_head_dim * bf);
	l.qsa_idx_qk_buf = b.reserve(M * (model::idx_q_heads + model::idx_kv_heads) * model::idx_head_dim * bf);
	l.qsa_idx_k_raw_ring = b.reserve(model::qsa_layers * M * model::idx_head_dim * bf);
	l.qsa_idx_scores = b.reserve(M * qsa_max_compressed_blocks * u32);            l.qsa_selected_blocks = b.reserve(M * sizeof(SelectedBlocks));
	l.qsa_split_kv = b.reserve(M * model::qsa_q_heads_per_card * qsa_kv_splits * sizeof(QsaSplitPartial));
	l.qsa_attn_out = b.reserve(M * model::qsa_q_heads_per_card * model::qsa_head_dim * bf);
	l.moe_router_topk = b.reserve(M * model::top_k_experts * sizeof(RouterChoice));
	l.moe_csr_offsets = b.reserve((model::num_experts + 1) * u32);                l.moe_csr_active_experts = b.reserve(model::num_experts * u32);
	l.moe_csr_active_count = b.reserve(l2_line_bytes);                            l.moe_csr_pairs = b.reserve(M * model::top_k_experts * sizeof(MoeRoutePair));
	l.moe_shared_scalars = b.reserve(M * f32);
	l.moe_gate_buf = b.reserve(M * model::top_k_experts * model::moe_inter_per_card * bf);
	l.moe_up_buf = b.reserve(M * model::top_k_experts * model::moe_inter_per_card * bf);
	l.moe_shared_gate = b.reserve(M * model::shared_inter_per_card * bf);         l.moe_shared_up = b.reserve(M * model::shared_inter_per_card * bf);
	l.moe_shared_out = b.reserve(M * H * bf);
	l.moe_slot_out = b.reserve(M * model::top_k_experts * H * bf);                l.moe_work_counter = b.reserve(l2_line_bytes);
	// All warps finish rescoring a tile at its grid publication before the next tile can reuse the bounds.
	l.lm_head_row_upper = b.reserve(lm_head_row_tile * model::vocab_per_card * f32);
	l.lm_head_cta_top64 = b.reserve(persistent_ctas * M * lm_head_top_k * sizeof(sampling::Candidate));
	l.lm_head_peer_top64 = b.reserve(M * lm_head_top_k * sizeof(sampling::Candidate));
	l.lm_head_merged_top64 = b.reserve(M * lm_head_top_k * sizeof(sampling::Candidate));
	l.lm_head_threshold = b.reserve(lm_head_row_tile * f32);                      l.total_bytes = b.total_bytes();
	return l;
}

inline constexpr MegaWorkspaceLayout mega_workspace = compute_workspace_layout();
static_assert(mega_workspace.total_bytes <= model::prefill_workspace.reduction_flags.offset && mega_workspace.hc_stream % l2_line_bytes == 0 &&
              mega_workspace.moe_shared_scalars + model::max_verify_rows * sizeof(float) <= mega_workspace.moe_gate_buf &&
              mega_workspace.gdn_replay_ring % l2_line_bytes == 0 && mega_workspace.nvlink_peer_inbox % l2_line_bytes == 0 &&
              mega_workspace.lm_head_peer_top64 % l2_line_bytes == 0);

struct MegaParams {
	MegaWeights const* weights;
	unsigned char *workspace, *peer_workspace;
	prims::Bf16 const* embed_tokens;
	void const* ple_staging_host;
	void* gdn_states;
	prims::Bf16 *gdn_conv_states, *ple_conv_states;
	void* kv_pool;
	prims::Bf16 *idx_k_pool, *idx_k_tail;
	unsigned const *block_tables, *token_ids, *row_slots, *row_positions;
	unsigned long long active_row_mask;
	unsigned active_rows;
	unsigned const *grammar_mask, *presence_bitsets;
	float const* presence_penalties;
	sampling::Rule const* sampling_rules;
	float ple_weight_scale;
	sampling::Settled* settled_out;
	sampling::Candidate* top64_out;
	model::Card card;
	PleStorageFormat ple_format;
	model::GdnStateFormat gdn_state_format;
};

struct GdnCommitParams {
	unsigned char const* workspace;
	void* gdn_states;
	prims::Bf16 *gdn_conv_states, *ple_conv_states, *idx_k_tail;
	unsigned const *row_slots, *row_positions;
	unsigned long long active_row_mask;
	unsigned accepted_rows;
	model::GdnStateFormat state_format;
};

static_assert(__is_trivially_copyable(MegaParams) && __is_standard_layout(MegaParams) && sizeof(MegaParams) <= 512 &&
              __is_trivially_copyable(GdnCommitParams) && __is_standard_layout(GdnCommitParams));

struct MegaSchedule {
	static constexpr prims::Budget budget = mega_budget;
	static constexpr int smem_bytes = static_cast<int>(sizeof(MegaShared));
	static constexpr int named_barriers_used = 1;
	static constexpr int stages = mma_ring_stages;
	using Producers = ProducerRole;
	using Consumers = ConsumerRole;
	using ActSwizzle = ActTile16x64;
};

static_assert(prims::WarpSpecializedSchedule<MegaSchedule> && alignof(MegaShared) == 128);

#if defined(__CUDA_ARCH__)

template<class Phase>
[[nodiscard]] __attribute__((device, always_inline)) inline auto arena_as(MegaShared& smem) -> Phase& {
	static_assert(sizeof(Phase) <= sizeof(MegaShared::arena) && alignof(Phase) <= 128);
	/* SAFETY: phases execute sequentially behind hardware named barrier fences and never overlap in MegaShared::arena. */
	return *aligned_ptr<Phase>(smem.arena);
}

/** Per-CTA persistent execution context; uses hardware `NamedBarrier<1, 8>` (0 nanosleep spin loops) and linear ring cursors. */
struct MegaExec {
	MegaShared* smem;
	unsigned cta, tid, warp, lane;
	MmaStageRing::Producer prod_cursor;
	MmaStageRing::Consumer cons_cursor;
	unsigned long long gpu_epoch;

	__attribute__((device, always_inline)) void sync_cta() {
		prims::NamedBarrier<1, 8>::sync();
	}
	__attribute__((device, always_inline)) void sync() { sync_cta(); }

	__attribute__((device, always_inline)) void broadcast_from_cta0(unsigned char* workspace) {
		sync_cta();
		unsigned long long const ep = ++gpu_epoch;
		auto* const bcast_flag = ws_ptr<unsigned long long>(workspace, model::decode_flags.cta_broadcast_epoch);
		if (cta == 0U && tid == 0U) { prims::store_release<prims::Scope::Gpu>(bcast_flag, ep); }
		else if (cta != 0U && tid == 0U) { prims::EpochReader<prims::Scope::Gpu>{.flag = bcast_flag}.await(ep, prims::remote_backoff); }
		sync_cta();
	}

	/** Atomic-free cross-CTA GPU barrier via single-writer L2-resident epoch flags. */
	__attribute__((device, always_inline)) void sync_grid(unsigned char* workspace) {
		sync_cta();
		unsigned long long const ep = ++gpu_epoch;
		auto* const cta_flags = ws_ptr<unsigned long long>(workspace, model::decode_flags.cta_phase_epochs);
		auto* const bcast_flag = ws_ptr<unsigned long long>(workspace, model::decode_flags.cta_broadcast_epoch);
		if (tid == 0U) { prims::store_release<prims::Scope::Gpu>(cta_flags + cta, ep); }
		if (cta == 0U) {
			if (warp == 0U) {
				unsigned sleep = prims::remote_backoff.first_ns;
				for (;;) {
					bool ready = true;
#pragma unroll
					for (unsigned base = 0U; base < static_cast<unsigned>(persistent_ctas); base += 32U) {
						if (base + lane < static_cast<unsigned>(persistent_ctas)) {
							ready = ready && (prims::load_acquire<prims::Scope::Gpu>(cta_flags + base + lane) >= ep);
						}
					}
					if (prims::warp_and(ready ? 1U : 0U) != 0U) { break; }
					prims::nanosleep(sleep);
					sleep = sleep * 2U < prims::remote_backoff.ceiling_ns ? sleep * 2U : prims::remote_backoff.ceiling_ns;
				}
				// The vote reports readiness. Lane zero must also inherit every other lane's acquires before publishing.
				prims::sync_warp();
				if (lane == 0U) { prims::store_release<prims::Scope::Gpu>(bcast_flag, ep); }
			}
		} else if (tid == 0U) {
			prims::EpochReader<prims::Scope::Gpu>{.flag = bcast_flag}.await(ep, prims::remote_backoff);
		}
		sync_cta();
	}

	[[nodiscard]] __attribute__((device, always_inline)) auto block_sum_f32(float value, float* warp_scratch) -> float {
		return prims::block_sum_f32<8U>(value, warp_scratch, *this);
	}
};
static_assert(qwen4::SyncPolicy<MegaExec>);

enum class Sublayer : unsigned char { Attention, Moe };

// Each card must consume the opposite inbox before it can publish to this inbox again.
template<Sublayer Layer>
struct Reduction {
	static constexpr model::Count slot = static_cast<model::Count>(Layer);
	static constexpr unsigned producers = Layer == Sublayer::Attention ? model::hidden / 64U : nvlink_tiles;
	static constexpr model::Count inbox = mega_workspace.nvlink_peer_inbox + slot * model::max_verify_rows * model::hidden * sizeof(prims::Bf16);
	static constexpr model::Count flags = slot * nvlink_tiles * l2_line_bytes;
	static constexpr model::Count stride = nvlink_tiles * l2_line_bytes / producers;
	static_assert(slot < nvlink_slots && producers <= 32U && stride % sizeof(unsigned long long) == 0U);

	__attribute__((device, always_inline)) static void publish(MegaExec const& exec, MegaParams const& params) {
		auto const offset = flags + exec.cta * stride;
		auto* const peer = ws_ptr<unsigned>(params.peer_workspace, model::decode_flags.nvlink_tile_flags + offset);
		auto* const local = ws_ptr<unsigned long long>(params.workspace, model::decode_flags.local_tile_ready_flags + offset);
		[[maybe_unused]] auto const sent = prims::nvlink::publish_ready(peer, static_cast<unsigned>(exec.gpu_epoch));
		prims::store_release<prims::Scope::Gpu>(local, exec.gpu_epoch);
	}

	[[nodiscard]] __attribute__((device, always_inline)) static auto await(MegaExec& exec, unsigned char const* workspace) -> prims::PeerArrived {
		if (exec.warp == 0U && exec.lane < producers) {
			auto const* const local = ws_ptr<unsigned long long>(workspace, model::decode_flags.local_tile_ready_flags + flags + exec.lane * stride);
			prims::EpochReader<prims::Scope::Gpu>{.flag = local}.await(exec.gpu_epoch, prims::block_backoff);
		}
		auto const* const peer = ws_ptr<unsigned>(workspace, model::decode_flags.nvlink_tile_flags + flags);
		return prims::nvlink::await_peer_tiles_cta<producers>(peer, stride / sizeof(unsigned), static_cast<unsigned>(exec.gpu_epoch),
		                                                     exec.warp, exec.lane, exec);
	}
};

template<class ActSwizzle, qwen4::StepScaleLayout ScaleLayout = qwen4::StepScaleLayout::Absent>
struct MegaGemmStage {
	alignas(128) prims::Chunk weights[4U * 32U];
	alignas(128) unsigned char act_tile[ActSwizzle::bytes];
};

template<class ActSwizzle>
struct MegaGemmStage<ActSwizzle, qwen4::StepScaleLayout::Present> {
	alignas(128) prims::Chunk weights[4U * 32U];
	alignas(16) prims::E4m3 scales[4U][4U][16U];
	alignas(128) unsigned char act_tile[ActSwizzle::bytes];
};

template<class ActSwizzle, qwen4::StepScaleLayout ScaleLayout = qwen4::StepScaleLayout::Absent>
struct MegaGemmShared {
	MegaGemmStage<ActSwizzle, ScaleLayout> stages[mma_ring_stages];
	// Stride-9 padding eliminates 2-way bank conflicts when 16 lanes scatter rows r and r+8 in parallel.
	float scratch[4][16][9];
};

/** Unified warp-specialized `StageRing` + `WeightTileDecoder` + `mma.sync.m16n8k16` step shared by dense, HC `W_up`, and MoE. */
template<prims::WeightTileDecoder Decoder, unsigned OutRows, unsigned InCols, prims::fragment::SwizzleLayout ActSwizzle,
         unsigned MaxSubTiles, class RowSrcFn, class EmitFn>
__attribute__((device, always_inline)) inline void
mega_tile_gemm_step(MegaExec& exec,
                    MegaGemmShared<ActSwizzle, prims::HasGroup16StepScale<Decoder> ? qwen4::StepScaleLayout::Present
                                                                                   : qwen4::StepScaleLayout::Absent>& sh,
                    unsigned rtile, unsigned nt_group, unsigned nt_active, unsigned n_count, prims::Bf16 const* input_bf16,
                    prims::Chunk const* weights, void const* scales, float scale2, RowSrcFn&& map_row, EmitFn&& emit_consumer) {
	static_assert(OutRows % 64U == 0U && InCols % static_cast<unsigned>(Decoder::tile_k_per_chunk) == 0U && (MaxSubTiles == 1U || MaxSubTiles == 2U));
	constexpr unsigned k_chunk_stride = static_cast<unsigned>(Decoder::tile_k_per_chunk), act_chunks_per_row = k_chunk_stride / 8U,
	                   k_iters = InCols / k_chunk_stride;
	constexpr bool with_step_scales = prims::HasGroup16StepScale<Decoder>;
	static_assert(ActSwizzle::rows == MaxSubTiles * mma_tile_n && act_chunks_per_row <= static_cast<unsigned>(ActSwizzle::chunks_per_row));

	auto const [once, reused] = qwen4::policies();
	auto const ring = MmaStageRing::at(exec.smem->mma_barriers);

	if (ProducerRole::holds(exec.warp)) {
		unsigned const pw = ProducerRole::rank(exec.warp), p_tid = pw * 32U + exec.lane, rt16 = rtile * 4U + pw;
		unsigned const total_act = (MaxSubTiles == 1U ? 1U : nt_active) * 8U * act_chunks_per_row;
		for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
			auto wt = ring.acquire_write(prims::move(exec.prod_cursor), prims::block_backoff);
			auto& stage = sh.stages[wt.stage()];
			prims::copy_async<prims::Prefetch::Chunk256>(
			    prims::shared_address(stage.weights + p_tid),
			    weights + prims::tile::chunk_index<Decoder>(rt16, k_iter, exec.lane, InCols), once);
			if constexpr (with_step_scales) {
				if (exec.lane < static_cast<unsigned>(Decoder::k_steps_per_chunk)) {
					unsigned const k_group = k_iter * static_cast<unsigned>(Decoder::k_steps_per_chunk) + exec.lane;
					model::Count const sb = prims::tile::nvfp4_scale_index(rt16, k_group, 0U, InCols);
					prims::copy_async<prims::Prefetch::None>(
					    prims::shared_address(stage.scales[pw][exec.lane]),
					    aligned_ptr<prims::Chunk>(static_cast<prims::E4m3 const*>(scales) + sb), once);
				}
			}
			unsigned const k_base = k_iter * k_chunk_stride;
			for (unsigned a_idx = p_tid; a_idx < total_act; a_idx += static_cast<unsigned>(ProducerRole::threads)) {
				unsigned const r_loc = a_idx / act_chunks_per_row, c_chunk = a_idx % act_chunks_per_row, local_n = nt_group * 8U + r_loc;
				unsigned const src_row = map_row(local_n < n_count ? local_n : 0U);
				prims::copy_async<prims::Prefetch::None>(
				    prims::shared_address(stage.act_tile + ActSwizzle::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk))),
				    aligned_ptr<prims::Chunk>(input_bf16 + static_cast<model::Count>(src_row) * InCols + k_base + model::Count{8} * c_chunk), reused);
			}
			exec.prod_cursor = ring.commit_filled(prims::move(wt));
		}
	} else {
		unsigned const cw = ConsumerRole::rank(exec.warp), g = exec.lane / 4U, out_row_base = rtile * 64U;
		prims::Accumulator acc0 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}}, acc1 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
		prims::Fp8BlockScaleTracker fp8_tracker{};

		for (unsigned k_iter = 0U; k_iter < k_iters; ++k_iter) {
			auto rt = ring.acquire_read(prims::move(exec.cons_cursor), prims::block_backoff);
			auto const& stage = sh.stages[rt.stage()];
			bool skip_k = false;
			if constexpr (prims::HasBlockScaleEpilogue<Decoder>) {
				constexpr unsigned iters_per_128 = static_cast<unsigned>(model::fp8_scale_block) / k_chunk_stride;
				constexpr model::Count s_cols = model::divide_up(InCols, model::fp8_scale_block);
				float const s_b = prims::load_constant_f32(
				    static_cast<float const*>(scales) +
				        static_cast<model::Count>(out_row_base / static_cast<unsigned>(model::fp8_scale_block)) * s_cols +
				        (k_iter / iters_per_128),
				    once);
				skip_k = (k_iter % iters_per_128) == 0U
				             ? fp8_tracker.begin_block(s_b, [&] __attribute__((always_inline)) (float ratio) {
					               qwen4::scale_acc(acc0, ratio);
					               if constexpr (MaxSubTiles == 2U) {
						               if (nt_active == 2U) { qwen4::scale_acc(acc1, ratio); }
					               }
				               })
				             : (s_b == 0.0F);
			}
			if (!skip_k) {
				typename Decoder::Decoded const decoded = Decoder::decode(prims::load_shared(prims::shared_address(stage.weights + cw * 32U + exec.lane)));
				prims::SharedAddress const act_addr = prims::shared_address(stage.act_tile);
#pragma unroll
				for (int step = 0; step < Decoder::k_steps_per_chunk; ++step) {
					typename Decoder::StepScale step_scale{};
					if constexpr (with_step_scales) {
						step_scale = {.row_top = stage.scales[cw][step][g], .row_bottom = stage.scales[cw][step][g + 8U]};
					}
					prims::AFragment const a_frag = Decoder::apply_step_scale(decoded.step[step], step_scale);
					// A final single subtile has no producer writes to the second eight rows.
					if constexpr (MaxSubTiles == 2U) {
						if (nt_active == 2U) {
							auto const m = prims::ldmatrix_b2<ActSwizzle, prims::fragment::Transpose::Plain>(act_addr, 0, step * 16, exec.lane);
							prims::mma(acc0, a_frag, {.reg = {m.reg[0], m.reg[1]}});
							prims::mma(acc1, a_frag, {.reg = {m.reg[2], m.reg[3]}});
							continue;
						}
					}
					prims::mma(acc0, a_frag, prims::ldmatrix_b1<ActSwizzle, prims::fragment::Transpose::Plain>(act_addr, 0, step * 16, exec.lane));
				}
			}
			exec.cons_cursor = ring.release_drained_warp(prims::move(rt), exec.lane);
		}

		typename Decoder::EpilogueScale ep{};
		if constexpr (prims::HasPerChannelEpilogue<Decoder>) {
			auto const* const sc = static_cast<float const*>(scales);
			unsigned const row_top = out_row_base + cw * 16U + g;
			ep = {.row_top = sc != nullptr ? prims::load_constant_f32(sc + row_top, once) : 1.0F,
			      .row_bottom = sc != nullptr ? prims::load_constant_f32(sc + row_top + 8U, once) : 1.0F};
		} else if constexpr (prims::HasTensorScale2Epilogue<Decoder>) {
			ep = {.scale_2 = scale2};
		} else if constexpr (prims::HasBlockScaleEpilogue<Decoder>) {
			ep = {.block_scale = fp8_tracker.final_scale()};
		}
		acc0 = Decoder::apply_epilogue(acc0, ep);
		if constexpr (MaxSubTiles == 2U) {
			if (nt_active == 2U) { acc1 = Decoder::apply_epilogue(acc1, ep); }
		}
		emit_consumer(cw, acc0, acc1);
	}
	exec.sync_cta();
}

/** Scatters one 16x8 consumer MMA accumulator through SMEM in one 16-lane 128-bit `v4.u32` store transaction. */
template<class StoreChunkFn>
__attribute__((device, always_inline)) inline void
scatter_gemm_tile_chunks(float (&scratch)[4][16][9], unsigned cw, prims::Accumulator acc, unsigned lane, unsigned local_base,
                         unsigned n_count, StoreChunkFn&& store_chunk) {
	unsigned const g = lane / 4U, t = lane % 4U;
	model::Count const t2 = model::Count{2} * t;
	scratch[cw][g][t2] = acc.reg[0];      scratch[cw][g][t2 + 1] = acc.reg[1];
	scratch[cw][g + 8U][t2] = acc.reg[2]; scratch[cw][g + 8U][t2 + 1] = acc.reg[3];
	prims::sync_warp();
	if (lane < 16U) {
		unsigned const col_n = lane >> 1U, half_c = lane & 1U, local_n = local_base + col_n;
		if (local_n < n_count) {
			unsigned const r0 = half_c * 8U;
			prims::Chunk const out_c = {.word = {
			    prims::pack_bf16x2(scratch[cw][r0 + 0U][col_n], scratch[cw][r0 + 1U][col_n]).bits,
			    prims::pack_bf16x2(scratch[cw][r0 + 2U][col_n], scratch[cw][r0 + 3U][col_n]).bits,
			    prims::pack_bf16x2(scratch[cw][r0 + 4U][col_n], scratch[cw][r0 + 5U][col_n]).bits,
			    prims::pack_bf16x2(scratch[cw][r0 + 6U][col_n], scratch[cw][r0 + 7U][col_n]).bits,
			}};
			store_chunk(local_n, half_c, out_c);
		}
	}
	prims::sync_warp();
}

enum class GemmOutput : unsigned char { Linear, HcZ };

template<GemmOutput Output, class DstOffFn>
__attribute__((device, always_inline)) inline void
scatter_gemm_tile(float (&scratch)[4][16][9], unsigned cw, prims::Accumulator acc, unsigned lane, unsigned local_base, unsigned n_count,
                  prims::Bf16* out_buf, DstOffFn&& dst_base_for) {
	auto const reused = prims::policy<prims::Eviction::Last>();
	scatter_gemm_tile_chunks(scratch, cw, acc, lane, local_base, n_count,
	                         [&] __attribute__((always_inline)) (unsigned local_n, unsigned half_c, prims::Chunk out_c) {
		                         // HC rounds the projection to BF16 before applying SiLU.
		                         if constexpr (Output == GemmOutput::HcZ) {
		                             for (auto& word : out_c.word) { word = qwen4::hc_z_silu({.bits = word}).bits; }
		                         }
		                         prims::store(aligned_ptr<prims::Chunk>(out_buf + dst_base_for(local_n)) + half_c, out_c, reused);
	                         });
}

/** Warp-specialized dense GEMM (`[OutRows, InCols] @ [active_rows, InCols]^T`) over `MegaGemmShared<ActTile8x64>`. */
template<GemmOutput Output, prims::WeightTileDecoder Decoder, unsigned OutRows, unsigned InCols>
__attribute__((device, always_inline)) inline void
warp_specialized_dense_gemm(MegaExec& exec, prims::Bf16 const* input_bf16, prims::Chunk const* weights, float const* scales,
                            prims::Bf16* output_bf16, unsigned active_rows, unsigned rtile) {
	auto& sh = arena_as<MegaGemmShared<ActTile8x64>>(*exec.smem);
	unsigned const n_tiles = (active_rows + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);
	unsigned const out_row_base = rtile * 64U;
	for (unsigned nt = 0U; nt < n_tiles; ++nt) {
		mega_tile_gemm_step<Decoder, OutRows, InCols, ActTile8x64, 1U>(
		    exec, sh, rtile, nt, 1U, active_rows, input_bf16, weights, scales, 1.0F,
		    [] __attribute__((always_inline)) (unsigned r) -> unsigned { return r; },
		    [&] __attribute__((always_inline)) (unsigned cw, prims::Accumulator acc0, prims::Accumulator) {
			    scatter_gemm_tile<Output>(sh.scratch, cw, acc0, exec.lane, nt * 8U, active_rows, output_bf16,
			                      [&] __attribute__((always_inline)) (unsigned tok) -> model::Count {
				                      return static_cast<model::Count>(tok) * OutRows + out_row_base + model::Count{16} * cw;
			                      });
		    });
	}
}

/**
 * Fused row-parallel dense GEMM + direct NVLink4 peer tile push from the 16-lane `scatter_gemm_tile` epilogue:
 * eliminates both the post-GEMM 82-CTA `sync_grid` and the global reload/self-overwrite pass for all 40 attention layers.
 */
template<prims::WeightTileDecoder Decoder, unsigned InCols>
__attribute__((device, always_inline)) inline void
warp_specialized_dense_gemm_and_nvlink_push(MegaExec& exec, MegaParams const& params, prims::Bf16 const* input_bf16,
                                            prims::Chunk const* weights, float const* scales) {
	using Tiles = Reduction<Sublayer::Attention>;
	if (exec.cta >= Tiles::producers) {
		return;
	}
	auto& sh = arena_as<MegaGemmShared<ActTile8x64>>(*exec.smem);
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto* const local_base = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.sublayer_local_partial);
	auto* const peer_base = ws_ptr<prims::Bf16>(params.peer_workspace, Tiles::inbox);
	unsigned const active_rows = params.active_rows;
	unsigned const rtile = exec.cta, out_row_base = rtile * 64U;
	unsigned const n_tiles = (active_rows + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);
	for (unsigned nt = 0U; nt < n_tiles; ++nt) {
		mega_tile_gemm_step<Decoder, static_cast<unsigned>(model::hidden), InCols, ActTile8x64, 1U>(
		    exec, sh, rtile, nt, 1U, active_rows, input_bf16, weights, scales, 1.0F,
		    [] __attribute__((always_inline)) (unsigned r) -> unsigned { return r; },
		    [&] __attribute__((always_inline)) (unsigned cw, prims::Accumulator acc0, prims::Accumulator) {
			    scatter_gemm_tile_chunks(sh.scratch, cw, acc0, exec.lane, nt * 8U, active_rows,
			                             [&] __attribute__((always_inline)) (unsigned tok, unsigned half_c, prims::Chunk out_c) {
				                             model::Count const off =
				                                 static_cast<model::Count>(tok) * model::hidden + out_row_base + model::Count{16} * cw;
				                             prims::nvlink::PeerTilePush<32U>{
				                                 .local_tile = aligned_ptr<prims::Chunk>(local_base + off),
				                                 .peer_tile = aligned_ptr<prims::Chunk>(peer_base + off),
				                                 .peer_flag = nullptr}
				                                 .store_local_and_peer_chunk(half_c, out_c, reused);
			                             });
		    });
	}
	if (exec.tid == 0U) { Tiles::publish(exec, params); }
}

#endif

}
