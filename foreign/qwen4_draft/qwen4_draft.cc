// SPDX-License-Identifier: AGPL-3.0-only
module;
#include "qwen4_draft/layout.h"
export module engine.qwen4_draft;

import std;
import engine.core;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_draft {

namespace dd = engine::device::qwen4_draft;

export using dd::Dflash2LayerWeights, dd::Dflash2InjectParams, dd::Dflash2DraftParams, dd::Dflash2Weights, dd::Dflash2WorkspaceLayout,
    dd::LmHeadPlanes, dd::SlidingWindowRing, dd::TargetMixTap,
    dd::df2_draft_budget, dd::df2_grid_blocks, dd::df2_inject_budget, dd::df2_sel_topk, dd::df2_workspace;

constexpr char qwen4_draft_text[] = {
#embed "qwen4_draft.ptx" suffix(, '\0')
};

export inline constexpr ptx::Image image = ptx::image(qwen4_draft_text);
static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");
template<driver::Symbol Entry, driver::Wire Params>
using Spec = driver::KernelSpec<&image, Entry, driver::grid_1d(df2_grid_blocks), driver::Residency::CoResident, Params>;
export using Dflash2InjectKernel = Spec<"hadal_dflash2_inject_taps", Dflash2InjectParams>;
export using Dflash2DraftKernel = Spec<"hadal_dflash2_draft_block8", Dflash2DraftParams>;
static_assert(driver::same_budget(Dflash2InjectKernel::budget, df2_inject_budget) &&
              driver::same_budget(Dflash2DraftKernel::budget, df2_draft_budget));
export using DraftProgram = driver::Program<Dflash2InjectKernel, Dflash2DraftKernel>;
export [[nodiscard]] auto load(driver::Context const& ctx) -> core::Result<DraftProgram, driver::DeviceError> { return driver::load_program<DraftProgram>(ctx); }

export inline constexpr auto launch_dflash2_inject = driver::launcher<Dflash2InjectKernel>;
export inline constexpr auto launch_dflash2_draft = driver::launcher<Dflash2DraftKernel>;

}
