// SPDX-License-Identifier: AGPL-3.0-only
//
// The 82-CTA persistent dual-GPU megakernel for Qwen4-35B-A3B on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3):
// - `hadal_mega_step_tier_a_bf16kv`: Tier A NVFP4/W4A16 g16 routed experts + INT8 dense + lossless BF16 KV
// - `hadal_mega_step_tier_b_bf16kv`: Tier B Official FP8 E4M3 routed experts + INT8 dense + lossless BF16 KV
// - `hadal_mega_step_tier_b_fp8kv`:  Tier B Official FP8 E4M3 routed experts + INT8 dense + 5-op E4M3 FP8 KV
// - `hadal_gdn_replay_commit`:       Zero-Snapshot ReplaySSM batched commit of accepted tokens 0..accepted-1
#include "qwen4_mega/gdn.h"
#include "qwen4_mega/hc.h"
#include "qwen4_mega/layout.h"
#include "qwen4_mega/lm_head.h"
#include "qwen4_mega/moe.h"
#include "qwen4_mega/ple.h"
#include "qwen4_mega/qsa.h"

namespace mega = engine::device::qwen4_mega;
namespace model = engine::model;
namespace prims = engine::device::prims;

namespace {

/** Loads input token embeddings from pinned host RAM and broadcasts across all 4 Hyper-Connection lanes. */
__attribute__((device, always_inline)) void load_embeddings_to_hc(mega::MegaExec& exec, mega::MegaParams const& params) {
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto* const h_stream = mega::ws_ptr<prims::Bf16>(params.workspace, mega::mega_workspace.hc_stream);

	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(mega::persistent_ctas)) {
		unsigned const tok = mega::row_is_active(params.active_row_mask, row) ? params.token_ids[row] : 0U;
		prims::Chunk val = {.word = {0U, 0U, 0U, 0U}};
		if (mega::row_is_active(params.active_row_mask, row)) {
			auto const* const src_chunks =
			    mega::aligned_ptr<prims::Chunk>(params.embed_tokens + static_cast<model::Count>(tok) * model::hidden);
			val = prims::load_constant(src_chunks + exec.tid, once);
		}
#pragma unroll
		for (unsigned c = 0U; c < static_cast<unsigned>(model::hc_count); ++c) {
			model::Count const dst_off =
			    static_cast<model::Count>(row) * model::hc_hidden + static_cast<model::Count>(c) * model::hidden;
			auto* const dst_chunks = mega::aligned_ptr<prims::Chunk>(h_stream + dst_off);
			prims::store(dst_chunks + exec.tid, val, reused);
		}
	}
	exec.sync_grid(params.workspace);
}

/** Persistent 82-CTA decode/verify step over all 40 Qwen4-35B-A3B layers + screened exact TP2 lm_head + sampling. */
template<prims::WeightTileDecoder ExpertDecoder, prims::WeightTileDecoder DenseDecoder, model::KvFormat KvFmt>
__attribute__((device, always_inline)) void run_mega_step(mega::MegaParams const& params) {
	mega::MegaShared& smem = prims::shared_layout<mega::mega_budget, mega::MegaShared>();
	unsigned const tid = prims::thread_in_block();

	// One-time setup: arm persistent phase mbarrier and 3-stage MMA StageRing before entering steady state.
	if (tid == 0U) {
		prims::Mbarrier{.address = prims::shared_address(&smem.phase_bar)}.init(static_cast<unsigned>(mega::mega_threads));
		mega::MmaStageRing::at(smem.mma_barriers).init();
	}
	prims::sync_block();

	mega::MegaExec exec = {
	    .smem = &smem,
	    .cta = prims::block(),
	    .tid = tid,
	    .warp = prims::warp_in_block(),
	    .lane = prims::lane(),
	    .phase_parity = 0U,
	    .ring_cursor = mega::MmaStageRing::Cursor::start(),
	    .gpu_epoch = static_cast<unsigned long long>(params.step_epoch) << 16ULL,
	    .nvlink_gen = params.step_epoch * 256U + 1U,
	};

	auto* const sub_in = mega::ws_ptr<prims::Bf16>(params.workspace, mega::mega_workspace.hc_sub_in);

	// 1. Input embedding lookup -> 4-lane HC broadcast + Layer-0 Attn HC Pre-Mix.
	load_embeddings_to_hc(exec, params);
	mega::hc::pre_mix<DenseDecoder, mega::DFlash2Tap::None>(exec, params.workspace, params.weights->attn_hc[0], params.active_rows, -1);

	// 2. Persistent 40-layer Qwen4-35B-A3B trunk (30 GDN + 10 QSA + Layer-2 PLE + 40 MoE + 80 inline NVLink4 pushes).
	for (unsigned layer = 0U; layer < static_cast<unsigned>(model::layers); ++layer) {
		if (layer == static_cast<unsigned>(model::ple_layer_idx)) {
			mega::ple::run_ple_engram(exec, params);
			mega::hc::pre_mix<DenseDecoder, mega::DFlash2Tap::None>(exec, params.workspace, params.weights->attn_hc[layer],
			                                                        params.active_rows, -1);
		}

		// Sublayer A: GDN (30 layers) or QSA (10 layers) on NVLink4 ping-pong slot 0.
		unsigned const attn_gen = exec.nvlink_gen++;
		if (model::is_qsa_layer(static_cast<int>(layer))) {
			mega::qsa::run_qsa_layer<DenseDecoder, KvFmt>(exec, params, mega::qsa_layer_index(layer), 0U, attn_gen);
		} else {
			mega::gdn::run_gdn_layer<DenseDecoder>(exec, params, mega::gdn_layer_index(layer), 0U, attn_gen);
		}

		// Fused Attn Post-Inject + MoE HC Pre-Mix (overlapped with 1,500 ns staggered L2 prefetch on spare CTAs).
		mega::hc::fused_inject_and_pre_mix<DenseDecoder, mega::DFlash2Tap::None>(
		    exec, params.workspace, params.weights->moe_hc[layer], 0U, attn_gen, params.active_rows, -1, true, sub_in);

		// Sublayer B: Router + Deterministic CSR + Warp-Persistent Unique-Expert MoE + Fused Shared Expert on slot 1.
		unsigned const moe_gen = exec.nvlink_gen++;
		mega::moe::run_moe_layer<ExpertDecoder, DenseDecoder>(exec, params, layer, 1U, moe_gen);

		// Post-MoE transition: Layer-0 post-inject before Layer-1 PLE, fused next Attn HC Pre-Mix (+ DFlash2 mix tap),
		// or final hyper_connection_mixer (use_combine=false, no extra RMSNorm) after Layer 39.
		if (layer == 0U) {
			mega::hc::post_inject_only(exec, params.workspace, 1U, moe_gen, params.active_rows, params.weights->ple.w_key,
			                           model::hc_hidden * model::hidden * sizeof(prims::Bf16));
		} else if (layer + 1U < static_cast<unsigned>(model::layers)) {
			int const next_tap = mega::df2_tap_slot(layer + 1U);
			if (next_tap >= 0) {
				mega::hc::fused_inject_and_pre_mix<DenseDecoder, mega::DFlash2Tap::Capture>(
				    exec, params.workspace, params.weights->attn_hc[layer + 1U], 1U, moe_gen, params.active_rows, next_tap, true, sub_in);
			} else {
				mega::hc::fused_inject_and_pre_mix<DenseDecoder, mega::DFlash2Tap::None>(
				    exec, params.workspace, params.weights->attn_hc[layer + 1U], 1U, moe_gen, params.active_rows, -1, true, sub_in);
			}
		} else {
			mega::hc::fused_inject_and_final_mix<DenseDecoder>(exec, params.workspace, params.weights->final_hc, 1U, moe_gen,
			                                                   params.active_rows);
		}
	}

	// 3. 3-Plane Bit-Split Screened Exact TP2 lm_head (or Constrained Warp-Broadcast Grammar) + 512 B NVLink4 merge + Sampling.
	unsigned const lm_gen = exec.nvlink_gen++;
	mega::lm_head::run_lm_head_and_sample(exec, params, lm_gen);

	// 4. Signal completion to host `stdexec` receiver over pinned write-combined ring.
	if (exec.cta == 0U && exec.tid == 0U && params.completion_flag != nullptr) {
		prims::store_release<prims::Scope::System>(params.completion_flag, static_cast<unsigned long long>(params.step_epoch));
	}

	// Teardown: invalidate mbarriers once every thread of the CTA has finished.
	prims::sync_block();
	if (tid == 0U) {
		prims::Mbarrier{.address = prims::shared_address(&smem.phase_bar)}.invalidate();
		auto const ring = mega::MmaStageRing::at(smem.mma_barriers);
		for (unsigned s = 0U; s < static_cast<unsigned>(mega::mma_ring_stages); ++s) {
			ring.full({.stage = s, .parity = 0U}).invalidate();
			ring.empty({.stage = s, .parity = 0U}).invalidate();
		}
	}
}

}

// --- Budget records matched against `.maxntid` / `.minnctapersm` by `cmake/ptx_gate.cmake` ---

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_a_bf16kv = mega::mega_budget;
extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_b_bf16kv = mega::mega_budget;
extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_b_fp8kv = mega::mega_budget;
extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_gdn_replay_commit = mega::gdn_commit_budget;

extern "C" __attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_a_bf16kv(mega::MegaParams params) {
	run_mega_step<prims::NvFp4Tile, prims::Int8PerChanTile, model::KvFormat::Bf16>(params);
}

extern "C" __attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_b_bf16kv(mega::MegaParams params) {
	run_mega_step<prims::Fp8E4m3Tile, prims::Int8PerChanTile, model::KvFormat::Bf16>(params);
}

extern "C" __attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_b_fp8kv(mega::MegaParams params) {
	run_mega_step<prims::Fp8E4m3Tile, prims::Int8PerChanTile, model::KvFormat::Fp8E4m3>(params);
}

extern "C" __attribute__((global, launch_bounds(mega::gdn_commit_budget.threads, mega::gdn_commit_budget.blocks_per_sm))) void
hadal_gdn_replay_commit(mega::GdnCommitParams params) {
	mega::gdn::run_gdn_replay_commit(params);
}
