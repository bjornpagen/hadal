// SPDX-License-Identifier: AGPL-3.0-only
#include "qwen4_draft/dflash2.h"
#include "qwen4_draft/layout.h"

namespace draft = engine::device::qwen4_draft;
namespace prims = engine::device::prims;

extern "C" {

__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_dflash2_inject_taps = draft::df2_inject_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_dflash2_draft_block8 = draft::df2_draft_budget;

__attribute__((global, launch_bounds(draft::df2_inject_budget.threads, draft::df2_inject_budget.blocks_per_sm))) void
hadal_dflash2_inject_taps(draft::Dflash2InjectParams p) { draft::hadal_dflash2_inject_taps_impl(p); }

__attribute__((global, launch_bounds(draft::df2_draft_budget.threads, draft::df2_draft_budget.blocks_per_sm))) void
hadal_dflash2_draft_block8(draft::Dflash2DraftParams p) { draft::hadal_dflash2_draft_block8_impl(p); }

}
