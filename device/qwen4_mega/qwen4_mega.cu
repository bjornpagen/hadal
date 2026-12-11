// SPDX-License-Identifier: AGPL-3.0-only
//
// The 82-CTA persistent dual-GPU megakernel for Qwen4-35B-A3B on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3):
// Tier A NVFP4/W4A16 & Tier B FP8 E4M3 routed experts x {INT8, BF16} dense x {BF16, 5-op E4M3 FP8} KV + `ReplaySSM` commit.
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

__attribute__((device, always_inline)) void load_embeddings_to_hc(mega::MegaExec& exec, mega::MegaParams const& params) {
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto* const h_stream = mega::ws_ptr<prims::Bf16>(params.workspace, mega::mega_workspace.hc_stream);
	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(mega::persistent_ctas)) {
		prims::Bf16* const dst_row = h_stream + static_cast<model::Count>(row) * model::hc_hidden;
		if (mega::row_is_active(params.active_row_mask, row)) {
			engine::device::qwen4::embed_hc_broadcast_row(params.embed_tokens, params.token_ids[row], dst_row, exec.tid);
		} else {
			prims::Chunk const zero = {.word = {0U, 0U, 0U, 0U}};
#pragma unroll
			for (unsigned c = 0U; c < static_cast<unsigned>(model::hc_count); ++c) {
				prims::store(mega::aligned_ptr<prims::Chunk>(dst_row + static_cast<model::Count>(c) * model::hidden) + exec.tid, zero, reused);
			}
		}
	}
	exec.sync_grid(params.workspace);
}

template<prims::WeightTileDecoder ExpertDecoder, prims::WeightTileDecoder DenseDecoder, model::KvFormat KvFmt>
__attribute__((device, always_inline)) void run_mega_step(mega::MegaParams const& params) {
	mega::MegaShared& smem = prims::shared_layout<mega::mega_budget, mega::MegaShared>();
	unsigned const tid = prims::thread_in_block();
	if (tid == 0U) {
		mega::MmaStageRing::at(smem.mma_barriers).init();
	}
	prims::sync_block();

	mega::MegaExec exec = {.smem = &smem, .cta = prims::block(), .tid = tid, .warp = prims::warp_in_block(), .lane = prims::lane(),
	                       .prod_cursor = mega::MmaStageRing::Producer::start(), .cons_cursor = mega::MmaStageRing::Consumer::start(),
	                       .gpu_epoch = static_cast<unsigned long long>(params.step_epoch) << 16ULL, .nvlink_gen = params.step_epoch * 256U + 1U};
	auto* const sub_in = mega::ws_ptr<prims::Bf16>(params.workspace, mega::mega_workspace.hc_sub_in);

	load_embeddings_to_hc(exec, params);
	mega::hc::pre_mix<DenseDecoder, mega::DFlash2Tap::None>(exec, params.workspace, params.weights->attn_hc[0], params.active_rows, -1);

	for (unsigned layer = 0U; layer < static_cast<unsigned>(model::layers); ++layer) {
		if (layer == static_cast<unsigned>(model::ple_layer_idx)) {
			mega::ple::run_ple_engram(exec, params);
			mega::hc::pre_mix<DenseDecoder, mega::DFlash2Tap::None>(exec, params.workspace, params.weights->attn_hc[layer], params.active_rows, -1);
		}
		unsigned const attn_gen = exec.nvlink_gen++;
		if (model::is_qsa_layer(static_cast<int>(layer))) {
			mega::qsa::run_qsa_layer<DenseDecoder, KvFmt>(exec, params, mega::qsa_layer_index(layer), 0U, attn_gen);
		} else {
			mega::gdn::run_gdn_layer<DenseDecoder>(exec, params, mega::gdn_layer_index(layer), 0U, attn_gen);
		}
		mega::hc::fused_inject_and_pre_mix<DenseDecoder, mega::DFlash2Tap::None, mega::HcInjectMode::Enabled, 0U>(
		    exec, params.workspace, params.weights->moe_hc[layer], attn_gen, params.active_rows, -1, sub_in);

		unsigned const moe_gen = exec.nvlink_gen++;
		mega::moe::run_moe_layer<ExpertDecoder, DenseDecoder>(exec, params, layer, 1U, moe_gen);

		if (layer == 0U) {
			mega::hc::post_inject_only<1U>(exec, params.workspace, moe_gen, params.active_rows, params.weights->ple.w_key,
			                               model::hc_hidden * model::hidden * sizeof(prims::Bf16));
		} else if (layer + 1U < static_cast<unsigned>(model::layers)) {
			int const next_tap = mega::df2_tap_slot(layer + 1U);
			if (next_tap >= 0) {
				mega::hc::fused_inject_and_pre_mix<DenseDecoder, mega::DFlash2Tap::Capture, mega::HcInjectMode::Enabled, 1U>(
				    exec, params.workspace, params.weights->attn_hc[layer + 1U], moe_gen, params.active_rows, next_tap, sub_in);
			} else {
				mega::hc::fused_inject_and_pre_mix<DenseDecoder, mega::DFlash2Tap::None, mega::HcInjectMode::Enabled, 1U>(
				    exec, params.workspace, params.weights->attn_hc[layer + 1U], moe_gen, params.active_rows, -1, sub_in);
			}
		} else {
			mega::hc::fused_inject_and_final_mix<DenseDecoder, 1U>(exec, params.workspace, params.weights->final_hc, moe_gen, params.active_rows);
		}
	}

	mega::lm_head::run_lm_head_and_sample(exec, params, exec.nvlink_gen++);
	if (exec.cta == 0U && exec.tid == 0U && params.completion_flag != nullptr) {
		prims::store_release<prims::Scope::System>(params.completion_flag, static_cast<unsigned long long>(params.step_epoch));
	}

	prims::sync_block();
	if (tid == 0U) {
		mega::MmaStageRing::at(smem.mma_barriers).invalidate();
	}
}

}

extern "C" {

__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_a_bf16kv = mega::mega_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_b_bf16kv = mega::mega_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_b_fp8kv = mega::mega_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_a_bf16dense_bf16kv = mega::mega_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_b_bf16dense_bf16kv = mega::mega_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mega_step_tier_b_bf16dense_fp8kv = mega::mega_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_gdn_replay_commit = mega::gdn_commit_budget;

__attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_a_bf16kv(mega::MegaParams p) { run_mega_step<prims::NvFp4Tile, prims::Int8PerChanTile, model::KvFormat::Bf16>(p); }

__attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_b_bf16kv(mega::MegaParams p) { run_mega_step<prims::Fp8E4m3Tile, prims::Int8PerChanTile, model::KvFormat::Bf16>(p); }

__attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_b_fp8kv(mega::MegaParams p) { run_mega_step<prims::Fp8E4m3Tile, prims::Int8PerChanTile, model::KvFormat::Fp8E4m3>(p); }

__attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_a_bf16dense_bf16kv(mega::MegaParams p) { run_mega_step<prims::NvFp4Tile, prims::Bf16Tile, model::KvFormat::Bf16>(p); }

__attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_b_bf16dense_bf16kv(mega::MegaParams p) { run_mega_step<prims::Fp8E4m3Tile, prims::Bf16Tile, model::KvFormat::Bf16>(p); }

__attribute__((global, launch_bounds(mega::mega_budget.threads, mega::mega_budget.blocks_per_sm))) void
hadal_mega_step_tier_b_bf16dense_fp8kv(mega::MegaParams p) { run_mega_step<prims::Fp8E4m3Tile, prims::Bf16Tile, model::KvFormat::Fp8E4m3>(p); }

__attribute__((global, launch_bounds(mega::gdn_commit_budget.threads, mega::gdn_commit_budget.blocks_per_sm))) void
hadal_gdn_replay_commit(mega::GdnCommitParams p) { mega::gdn::run_gdn_replay_commit(p); }

}
