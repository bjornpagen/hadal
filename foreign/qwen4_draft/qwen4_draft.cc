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

export using dd::BlockMask, dd::Dflash2BodyFormat, dd::Dflash2LayerWeights, dd::Dflash2Params, dd::Dflash2Weights,
    dd::Dflash2WorkspaceLayout, dd::DraftCandidate, dd::DraftSamplingMode, dd::DraftSlotDistribution, dd::LmHeadExceptionDevice,
    dd::LmHeadRowMetaDevice, dd::MtpHcWeights, dd::MtpParams, dd::MtpStepDistribution, dd::MtpWeights, dd::MtpWorkspaceLayout,
    dd::ScreenedLmHeadShard, dd::SlidingWindowRing, dd::TapSource, dd::TargetMixTap, dd::df2_draft_budget, dd::df2_grid_blocks,
    dd::df2_inject_budget, dd::df2_sel_topk, dd::df2_workspace, dd::mtp_catchup_budget, dd::mtp_catchup_grid_blocks, dd::mtp_draft_budget,
    dd::mtp_draft_grid_blocks, dd::mtp_top_k_merge, dd::mtp_workspace;

constexpr char qwen4_draft_text[] = {
#embed "qwen4_draft.ptx" suffix(, '\0')
};

export inline constexpr ptx::Image image = ptx::image(qwen4_draft_text);
static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");
template<driver::Symbol Entry, std::uint32_t Blocks, driver::Wire Params>
using Spec = driver::KernelSpec<&image, Entry, driver::grid_1d(Blocks), driver::Residency::CoResident, Params>;
export using Dflash2InjectKernel = Spec<"hadal_dflash2_inject_taps", df2_grid_blocks, Dflash2Params>;
export using Dflash2DraftKernel = Spec<"hadal_dflash2_draft_block8", df2_grid_blocks, Dflash2Params>;
export using MtpCatchupKernel = Spec<"hadal_mtp_kv_catchup", mtp_catchup_grid_blocks, MtpParams>;
export using MtpCatchupBf16DenseKernel = Spec<"hadal_mtp_kv_catchup_bf16dense", mtp_catchup_grid_blocks, MtpParams>;
export using MtpDraftTierAKernel = Spec<"hadal_mtp_draft_step_tier_a", mtp_draft_grid_blocks, MtpParams>;
export using MtpDraftTierBKernel = Spec<"hadal_mtp_draft_step_tier_b", mtp_draft_grid_blocks, MtpParams>;
export using MtpDraftTierABf16DenseKernel = Spec<"hadal_mtp_draft_step_tier_a_bf16dense", mtp_draft_grid_blocks, MtpParams>;
export using MtpDraftTierBBf16DenseKernel = Spec<"hadal_mtp_draft_step_tier_b_bf16dense", mtp_draft_grid_blocks, MtpParams>;
static_assert(driver::same_budget(Dflash2InjectKernel::budget, df2_inject_budget) &&
              driver::same_budget(Dflash2DraftKernel::budget, df2_draft_budget) &&
              driver::all_same_budget<mtp_catchup_budget, MtpCatchupKernel, MtpCatchupBf16DenseKernel>() &&
              driver::all_same_budget<mtp_draft_budget, MtpDraftTierAKernel, MtpDraftTierBKernel, MtpDraftTierABf16DenseKernel,
                                      MtpDraftTierBBf16DenseKernel>());
export using DraftProgram =
    driver::Program<Dflash2InjectKernel, Dflash2DraftKernel, MtpCatchupKernel, MtpCatchupBf16DenseKernel, MtpDraftTierAKernel,
                    MtpDraftTierBKernel, MtpDraftTierABf16DenseKernel, MtpDraftTierBBf16DenseKernel>;
export [[nodiscard]] auto load(driver::Context const& ctx) -> core::Result<DraftProgram, driver::DeviceError> { return driver::load_program<DraftProgram>(ctx); }
export template<driver::Kernel K>
[[nodiscard]] auto launch(driver::Context const& ctx, DraftProgram const& prog, driver::Stream const& s, typename K::Params const& p)
    -> core::Result<void, driver::DeviceError> { return ctx.launch<K>(prog, s, p); }

export inline constexpr auto launch_dflash2_inject = driver::launcher<Dflash2InjectKernel>;
export inline constexpr auto launch_dflash2_draft = driver::launcher<Dflash2DraftKernel>;
export inline constexpr auto launch_mtp_catchup = driver::launcher<MtpCatchupKernel>;
export inline constexpr auto launch_mtp_catchup_bf16dense = driver::launcher<MtpCatchupBf16DenseKernel>;
export inline constexpr auto launch_mtp_draft_tier_a = driver::launcher<MtpDraftTierAKernel>;
export inline constexpr auto launch_mtp_draft_tier_b = driver::launcher<MtpDraftTierBKernel>;
export inline constexpr auto launch_mtp_draft_tier_a_bf16dense = driver::launcher<MtpDraftTierABf16DenseKernel>;
export inline constexpr auto launch_mtp_draft_tier_b_bf16dense = driver::launcher<MtpDraftTierBBf16DenseKernel>;

}
