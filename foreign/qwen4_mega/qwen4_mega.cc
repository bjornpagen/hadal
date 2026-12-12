// SPDX-License-Identifier: AGPL-3.0-only
module;
#include "qwen4_mega/layout.h"
export module engine.qwen4_mega;

import std;
import engine.core;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_mega {

namespace dm = engine::device::qwen4_mega;

export using device::qwen4::padding;
export using dm::AscendingBlockWriter, dm::DFlash2Tap, dm::GdnCommitParams, dm::GdnLayerWeights, dm::GdnReplayEntry, dm::HcWeights,
    dm::LmHeadException, dm::LmHeadRowMeta, dm::LmHeadWeights, dm::MegaParams, dm::MegaWeights, dm::MegaWorkspaceLayout,
    dm::MoeLayerWeights, dm::MoeRoutePair, dm::PleStorageFormat, dm::PleWeights, dm::QsaLayerWeights, dm::QsaSplitPartial, dm::RouterChoice,
    dm::SelectedBlocks, dm::df2_tap_slot, dm::gdn_commit_budget, dm::gdn_layer_index, dm::l2_line_bytes, dm::lm_head_mask_words_u32,
    dm::lm_head_top_k, dm::mega_budget, dm::mega_workspace, dm::nvlink_prefetch_ctas, dm::nvlink_slots, dm::nvlink_tile_bytes_m1,
    dm::nvlink_tile_bytes_max, dm::nvlink_tile_cols, dm::nvlink_tiles, dm::persistent_ctas, dm::qsa_kv_splits, dm::qsa_layer_index,
    dm::qsa_max_compressed_blocks, dm::row_is_active;

constexpr char qwen4_mega_text[] = {
#embed "qwen4_mega.ptx" suffix(, '\0')
};

export inline constexpr ptx::Image image = ptx::image(qwen4_mega_text);
export inline constexpr std::uint32_t mega_grid_blocks = static_cast<std::uint32_t>(persistent_ctas);
static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");
template<driver::Symbol Entry, driver::Residency Mode, driver::Wire Params>
using Spec = driver::KernelSpec<&image, Entry, driver::grid_1d(mega_grid_blocks), Mode, Params>;
using enum driver::Residency;
export using MegaStepTierABf16KvKernel = Spec<"hadal_mega_step_tier_a_bf16kv", CoResident, MegaParams>;
export using MegaStepTierBBf16KvKernel = Spec<"hadal_mega_step_tier_b_bf16kv", CoResident, MegaParams>;
export using MegaStepTierBFp8KvKernel = Spec<"hadal_mega_step_tier_b_fp8kv", CoResident, MegaParams>;
export using MegaStepTierABf16DenseBf16KvKernel = Spec<"hadal_mega_step_tier_a_bf16dense_bf16kv", CoResident, MegaParams>;
export using MegaStepTierBBf16DenseBf16KvKernel = Spec<"hadal_mega_step_tier_b_bf16dense_bf16kv", CoResident, MegaParams>;
export using MegaStepTierBBf16DenseFp8KvKernel = Spec<"hadal_mega_step_tier_b_bf16dense_fp8kv", CoResident, MegaParams>;
export using GdnReplayCommitKernel = Spec<"hadal_gdn_replay_commit", Ordinary, GdnCommitParams>;
static_assert(driver::all_same_budget<mega_budget, MegaStepTierABf16KvKernel, MegaStepTierBBf16KvKernel, MegaStepTierBFp8KvKernel,
                                      MegaStepTierABf16DenseBf16KvKernel, MegaStepTierBBf16DenseBf16KvKernel,
                                      MegaStepTierBBf16DenseFp8KvKernel>() &&
              driver::same_budget(GdnReplayCommitKernel::budget, gdn_commit_budget));
export using MegaProgram =
    driver::Program<MegaStepTierABf16KvKernel, MegaStepTierBBf16KvKernel, MegaStepTierBFp8KvKernel, MegaStepTierABf16DenseBf16KvKernel,
                    MegaStepTierBBf16DenseBf16KvKernel, MegaStepTierBBf16DenseFp8KvKernel, GdnReplayCommitKernel>;
export [[nodiscard]] auto load(driver::Context const& ctx) -> core::Result<MegaProgram, driver::DeviceError> { return driver::load_program<MegaProgram>(ctx); }
export template<driver::Kernel K>
[[nodiscard]] auto launch(driver::Context const& ctx, MegaProgram const& prog, driver::Stream const& s, typename K::Params const& p)
    -> core::Result<void, driver::DeviceError> { return ctx.launch<K>(prog, s, p); }

export inline constexpr auto launch_mega_step_tier_a_bf16kv = driver::launcher<MegaStepTierABf16KvKernel>;
export inline constexpr auto launch_mega_step_tier_b_bf16kv = driver::launcher<MegaStepTierBBf16KvKernel>;
export inline constexpr auto launch_mega_step_tier_b_fp8kv = driver::launcher<MegaStepTierBFp8KvKernel>;
export inline constexpr auto launch_mega_step_tier_a_bf16dense_bf16kv = driver::launcher<MegaStepTierABf16DenseBf16KvKernel>;
export inline constexpr auto launch_mega_step_tier_b_bf16dense_bf16kv = driver::launcher<MegaStepTierBBf16DenseBf16KvKernel>;
export inline constexpr auto launch_mega_step_tier_b_bf16dense_fp8kv = driver::launcher<MegaStepTierBBf16DenseFp8KvKernel>;
export inline constexpr auto launch_gdn_replay_commit = driver::launcher<GdnReplayCommitKernel>;

}
