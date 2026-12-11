// SPDX-License-Identifier: AGPL-3.0-only
//
// Device translation unit for Qwen4-35B-A3B speculative drafters (RadixArk DFlash2 + Native MTP `blk.40` in both
// INT8-dense and BF16-dense variants), compiled to sm_86 PTX 9.3 with static budgets checked by `cmake/ptx_gate.cmake`.
#include "prims/fp8_e4m3.h"
#include "prims/int8_tile.h"
#include "prims/nvfp4.h"
#include "qwen4_draft/dflash2.h"
#include "qwen4_draft/layout.h"
#include "qwen4_draft/mtp.h"

namespace draft = engine::device::qwen4_draft;
namespace prims = engine::device::prims;

extern "C" {

__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_dflash2_inject_taps = draft::df2_inject_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_dflash2_draft_block8 = draft::df2_draft_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mtp_kv_catchup = draft::mtp_catchup_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mtp_kv_catchup_bf16dense = draft::mtp_catchup_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mtp_draft_step_tier_a = draft::mtp_draft_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mtp_draft_step_tier_b = draft::mtp_draft_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mtp_draft_step_tier_a_bf16dense = draft::mtp_draft_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_mtp_draft_step_tier_b_bf16dense = draft::mtp_draft_budget;

__attribute__((global, launch_bounds(draft::df2_inject_budget.threads, draft::df2_inject_budget.blocks_per_sm))) void
hadal_dflash2_inject_taps(draft::Dflash2Params p) { draft::hadal_dflash2_inject_taps_impl(p); }

__attribute__((global, launch_bounds(draft::df2_draft_budget.threads, draft::df2_draft_budget.blocks_per_sm))) void
hadal_dflash2_draft_block8(draft::Dflash2Params p) { draft::hadal_dflash2_draft_block8_impl(p); }

__attribute__((global, launch_bounds(draft::mtp_catchup_budget.threads, draft::mtp_catchup_budget.blocks_per_sm))) void
hadal_mtp_kv_catchup(draft::MtpParams p) { draft::hadal_mtp_kv_catchup_impl<prims::Int8PerChanTile>(p); }

__attribute__((global, launch_bounds(draft::mtp_catchup_budget.threads, draft::mtp_catchup_budget.blocks_per_sm))) void
hadal_mtp_kv_catchup_bf16dense(draft::MtpParams p) { draft::hadal_mtp_kv_catchup_impl<prims::Bf16Tile>(p); }

__attribute__((global, launch_bounds(draft::mtp_draft_budget.threads, draft::mtp_draft_budget.blocks_per_sm))) void
hadal_mtp_draft_step_tier_a(draft::MtpParams p) { draft::hadal_mtp_draft_step_impl<prims::NvFp4Tile, prims::Int8PerChanTile>(p); }

__attribute__((global, launch_bounds(draft::mtp_draft_budget.threads, draft::mtp_draft_budget.blocks_per_sm))) void
hadal_mtp_draft_step_tier_b(draft::MtpParams p) { draft::hadal_mtp_draft_step_impl<prims::Fp8E4m3Tile, prims::Int8PerChanTile>(p); }

__attribute__((global, launch_bounds(draft::mtp_draft_budget.threads, draft::mtp_draft_budget.blocks_per_sm))) void
hadal_mtp_draft_step_tier_a_bf16dense(draft::MtpParams p) { draft::hadal_mtp_draft_step_impl<prims::NvFp4Tile, prims::Bf16Tile>(p); }

__attribute__((global, launch_bounds(draft::mtp_draft_budget.threads, draft::mtp_draft_budget.blocks_per_sm))) void
hadal_mtp_draft_step_tier_b_bf16dense(draft::MtpParams p) { draft::hadal_mtp_draft_step_impl<prims::Fp8E4m3Tile, prims::Bf16Tile>(p); }

}
