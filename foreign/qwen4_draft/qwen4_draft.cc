// SPDX-License-Identifier: AGPL-3.0-only
//
// Embedded sm_86 PTX 9.3 image, compile-time validated kernel descriptors, and narrow typed launch wrappers for
// RadixArk DFlash2 and Native MTP (`blk.40`) speculative drafters.
module;

#include "qwen4_draft/layout.h"

export module engine.qwen4_draft;

import std;
import engine.core;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_draft {

namespace device_draft = engine::device::qwen4_draft;

export using device_draft::BlockMask;
export using device_draft::Dflash2BodyFormat;
export using device_draft::Dflash2LayerWeights;
export using device_draft::Dflash2Params;
export using device_draft::Dflash2Weights;
export using device_draft::Dflash2WorkspaceLayout;
export using device_draft::DraftCandidate;
export using device_draft::DraftHeadFormat;
export using device_draft::DraftSamplingMode;
export using device_draft::DraftSlotDistribution;
export using device_draft::Fp8DraftHeadShard;
export using device_draft::LmHeadExceptionDevice;
export using device_draft::LmHeadRowMetaDevice;
export using device_draft::MtpExpertWeights;
export using device_draft::MtpParams;
export using device_draft::MtpStepDistribution;
export using device_draft::MtpWeights;
export using device_draft::MtpWorkspaceLayout;
export using device_draft::ScreenedLmHeadShard;
export using device_draft::SlidingWindowRing;
export using device_draft::TapSource;
export using device_draft::TargetMixTap;

export using device_draft::df2_draft_budget;
export using device_draft::df2_grid_blocks;
export using device_draft::df2_inject_budget;
export using device_draft::df2_workspace;
export using device_draft::mtp_catchup_budget;
export using device_draft::mtp_catchup_grid_blocks;
export using device_draft::mtp_draft_budget;
export using device_draft::mtp_draft_grid_blocks;
export using device_draft::mtp_workspace;

constexpr char qwen4_draft_text[] = {
#embed "qwen4_draft.ptx" suffix(, '\0')
};

/** Embedded sm_86 PTX 9.3 drafter image, verified at compile time to match the engine's ABI header. */
export inline constexpr ptx::Image image = ptx::image(qwen4_draft_text);

static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");

[[nodiscard]] consteval auto same_budget(device::prims::Budget left, device::prims::Budget right) -> bool {
	return left.threads == right.threads && left.registers_per_thread == right.registers_per_thread &&
	       left.shared_bytes == right.shared_bytes && left.blocks_per_sm == right.blocks_per_sm;
}

/** Kernel descriptor for `hadal_dflash2_inject_taps`: target `mix` tap fusion into W=2,048 KV ring. */
export struct Dflash2InjectKernel {
	static constexpr ptx::Image image = qwen4_draft::image;
	static constexpr char const entry[] = "hadal_dflash2_inject_taps";
	static constexpr driver::Dim grid = {.x = df2_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = Dflash2Params;
};

/** Kernel descriptor for `hadal_dflash2_draft_block8`: 5-layer BF16 DFlash2 + full-248K head + Rank-256 walk. */
export struct Dflash2DraftKernel {
	static constexpr ptx::Image image = qwen4_draft::image;
	static constexpr char const entry[] = "hadal_dflash2_draft_block8";
	static constexpr driver::Dim grid = {.x = df2_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = Dflash2Params;
};

/** Kernel descriptor for `hadal_mtp_kv_catchup`: KV-only QSA K/V + Indexer K catch-up on accepted tokens. */
export struct MtpCatchupKernel {
	static constexpr ptx::Image image = qwen4_draft::image;
	static constexpr char const entry[] = "hadal_mtp_kv_catchup";
	static constexpr driver::Dim grid = {.x = mtp_catchup_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = MtpParams;
};

/** Kernel descriptor for `hadal_mtp_draft_step_tier_a`: Native MTP (`blk.40`) Tier A NVFP4 routed experts. */
export struct MtpDraftTierAKernel {
	static constexpr ptx::Image image = qwen4_draft::image;
	static constexpr char const entry[] = "hadal_mtp_draft_step_tier_a";
	static constexpr driver::Dim grid = {.x = mtp_draft_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = MtpParams;
};

/** Kernel descriptor for `hadal_mtp_draft_step_tier_b`: Native MTP (`blk.40`) Tier B Official FP8 routed experts. */
export struct MtpDraftTierBKernel {
	static constexpr ptx::Image image = qwen4_draft::image;
	static constexpr char const entry[] = "hadal_mtp_draft_step_tier_b";
	static constexpr driver::Dim grid = {.x = mtp_draft_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = MtpParams;
};

static_assert(driver::Kernel<Dflash2InjectKernel>, "Dflash2InjectKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<Dflash2DraftKernel>, "Dflash2DraftKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<MtpCatchupKernel>, "MtpCatchupKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<MtpDraftTierAKernel>, "MtpDraftTierAKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<MtpDraftTierBKernel>, "MtpDraftTierBKernel must satisfy driver::Kernel");

static_assert(same_budget(Dflash2InjectKernel::budget, df2_inject_budget), "recorded inject budget matches layout.h");
static_assert(same_budget(Dflash2DraftKernel::budget, df2_draft_budget), "recorded draft budget matches layout.h");
static_assert(same_budget(MtpCatchupKernel::budget, mtp_catchup_budget), "recorded catch-up budget matches layout.h");
static_assert(same_budget(MtpDraftTierAKernel::budget, mtp_draft_budget), "recorded Tier A MTP budget matches layout.h");
static_assert(same_budget(MtpDraftTierBKernel::budget, mtp_draft_budget), "recorded Tier B MTP budget matches layout.h");

/** Loaded CUDA module carrying all five Qwen4 speculative drafter kernels under one lifetime. */
export using DraftProgram =
    driver::Program<Dflash2InjectKernel, Dflash2DraftKernel, MtpCatchupKernel, MtpDraftTierAKernel, MtpDraftTierBKernel>;

static_assert(DraftProgram::image.header == ptx::abi.header, "DraftProgram image matches engine ABI header");

/** Loads the embedded Qwen4 drafter PTX image and validates every kernel parameter signature on `context`. */
export [[nodiscard]] auto load(driver::Context const& context) -> core::Result<DraftProgram, driver::DeviceError> {
	return context.load<Dflash2InjectKernel, Dflash2DraftKernel, MtpCatchupKernel, MtpDraftTierAKernel, MtpDraftTierBKernel>();
}

/** Narrow typed launch for `hadal_dflash2_inject_taps`. */
export [[nodiscard]] auto launch_dflash2_inject(driver::Context const& context, DraftProgram const& program, driver::Stream const& stream,
                                                Dflash2Params const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<Dflash2InjectKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_dflash2_draft_block8`. */
export [[nodiscard]] auto launch_dflash2_draft(driver::Context const& context, DraftProgram const& program, driver::Stream const& stream,
                                               Dflash2Params const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<Dflash2DraftKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_mtp_kv_catchup`. */
export [[nodiscard]] auto launch_mtp_catchup(driver::Context const& context, DraftProgram const& program, driver::Stream const& stream,
                                             MtpParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<MtpCatchupKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_mtp_draft_step_tier_a` (Tier A NVFP4 routed experts). */
export [[nodiscard]] auto launch_mtp_draft_tier_a(driver::Context const& context, DraftProgram const& program, driver::Stream const& stream,
                                                  MtpParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<MtpDraftTierAKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_mtp_draft_step_tier_b` (Tier B Official FP8 routed experts). */
export [[nodiscard]] auto launch_mtp_draft_tier_b(driver::Context const& context, DraftProgram const& program, driver::Stream const& stream,
                                                  MtpParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<MtpDraftTierBKernel>(program, stream, params);
}

}
