// SPDX-License-Identifier: AGPL-3.0-only
//
// Embedded sm_86 PTX 9.3 image, compile-time validated kernel descriptors, and narrow typed launch wrappers for the
// 82-CTA persistent Qwen4-35B-A3B dual-GPU megakernel and Zero-Snapshot GDN ReplaySSM commit kernel.
module;

#include "qwen4_mega/layout.h"

export module engine.qwen4_mega;

import std;
import engine.core;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_mega {

namespace device_mega = engine::device::qwen4_mega;

export using device_mega::AscendingBlockWriter;
export using device_mega::DFlash2Tap;
export using device_mega::GdnCommitParams;
export using device_mega::GdnLayerWeights;
export using device_mega::GdnReplayEntry;
export using device_mega::HcWeights;
export using device_mega::LmHeadException;
export using device_mega::LmHeadMode;
export using device_mega::LmHeadRowMeta;
export using device_mega::LmHeadWeights;
export using device_mega::MegaParams;
export using device_mega::MegaWeights;
export using device_mega::MegaWorkspaceLayout;
export using device_mega::MoeLayerWeights;
export using device_mega::MoeRoutePair;
export using device_mega::PleStorageFormat;
export using device_mega::PleWeights;
export using device_mega::QsaLayerWeights;
export using device_mega::QsaSplitPartial;
export using device_mega::RouterChoice;
export using device_mega::SelectedBlocks;

export using device_mega::df2_tap_slot;
export using device_mega::gdn_commit_budget;
export using device_mega::gdn_layer_index;
export using device_mega::l2_line_bytes;
export using device_mega::lm_head_mask_words_u32;
export using device_mega::lm_head_top_k;
export using device_mega::mega_budget;
export using device_mega::mega_workspace;
export using device_mega::nvlink_prefetch_ctas;
export using device_mega::nvlink_slots;
export using device_mega::nvlink_tile_bytes_m1;
export using device_mega::nvlink_tile_bytes_max;
export using device_mega::nvlink_tile_cols;
export using device_mega::nvlink_tiles;
export using device_mega::persistent_ctas;
export using device_mega::qsa_kv_splits;
export using device_mega::qsa_layer_index;
export using device_mega::qsa_max_compressed_blocks;
export using device_mega::row_is_active;

constexpr char qwen4_mega_text[] = {
#embed "qwen4_mega.ptx" suffix(, '\0')
};

/** Embedded sm_86 PTX 9.3 megakernel image, verified at compile time to match the engine's ABI header. */
export inline constexpr ptx::Image image = ptx::image(qwen4_mega_text);

static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");

[[nodiscard]] consteval auto same_budget(device::prims::Budget left, device::prims::Budget right) -> bool {
	return left.threads == right.threads && left.registers_per_thread == right.registers_per_thread &&
	       left.shared_bytes == right.shared_bytes && left.blocks_per_sm == right.blocks_per_sm;
}

/** Fixed 82-CTA launch grid covering every sm_86 SM on one RTX 3090. */
export inline constexpr std::uint32_t mega_grid_blocks = static_cast<std::uint32_t>(persistent_ctas);

/** Kernel descriptor for `hadal_mega_step_tier_a_bf16kv`: Tier A NVFP4 routed experts + INT8 dense + BF16 KV. */
export struct MegaStepTierABf16KvKernel {
	static constexpr ptx::Image image = qwen4_mega::image;
	static constexpr char const entry[] = "hadal_mega_step_tier_a_bf16kv";
	static constexpr driver::Dim grid = {.x = mega_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = MegaParams;
};

/** Kernel descriptor for `hadal_mega_step_tier_b_bf16kv`: Tier B Official FP8 routed experts + INT8 dense + BF16 KV. */
export struct MegaStepTierBBf16KvKernel {
	static constexpr ptx::Image image = qwen4_mega::image;
	static constexpr char const entry[] = "hadal_mega_step_tier_b_bf16kv";
	static constexpr driver::Dim grid = {.x = mega_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = MegaParams;
};

/** Kernel descriptor for `hadal_mega_step_tier_b_fp8kv`: Tier B Official FP8 routed experts + INT8 dense + FP8 KV. */
export struct MegaStepTierBFp8KvKernel {
	static constexpr ptx::Image image = qwen4_mega::image;
	static constexpr char const entry[] = "hadal_mega_step_tier_b_fp8kv";
	static constexpr driver::Dim grid = {.x = mega_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = MegaParams;
};

/** Kernel descriptor for `hadal_gdn_replay_commit`: batched Zero-Snapshot ReplaySSM commit of accepted tokens. */
export struct GdnReplayCommitKernel {
	static constexpr ptx::Image image = qwen4_mega::image;
	static constexpr char const entry[] = "hadal_gdn_replay_commit";
	static constexpr driver::Dim grid = {.x = mega_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::Ordinary;
	using Params = GdnCommitParams;
};

static_assert(driver::Kernel<MegaStepTierABf16KvKernel>, "MegaStepTierABf16KvKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<MegaStepTierBBf16KvKernel>, "MegaStepTierBBf16KvKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<MegaStepTierBFp8KvKernel>, "MegaStepTierBFp8KvKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<GdnReplayCommitKernel>, "GdnReplayCommitKernel must satisfy driver::Kernel");

static_assert(same_budget(ptx::recorded_budget(image, MegaStepTierABf16KvKernel::entry), mega_budget),
              "recorded Tier A BF16 KV budget matches layout.h");
static_assert(same_budget(ptx::recorded_budget(image, MegaStepTierBBf16KvKernel::entry), mega_budget),
              "recorded Tier B BF16 KV budget matches layout.h");
static_assert(same_budget(ptx::recorded_budget(image, MegaStepTierBFp8KvKernel::entry), mega_budget),
              "recorded Tier B FP8 KV budget matches layout.h");
static_assert(same_budget(ptx::recorded_budget(image, GdnReplayCommitKernel::entry), gdn_commit_budget),
              "recorded GDN ReplaySSM commit budget matches layout.h");

/** Loaded CUDA module carrying all four Qwen4 megakernel entries under one lifetime. */
export using MegaProgram =
    driver::Program<MegaStepTierABf16KvKernel, MegaStepTierBBf16KvKernel, MegaStepTierBFp8KvKernel, GdnReplayCommitKernel>;

static_assert(MegaProgram::image.header == ptx::abi.header, "MegaProgram image matches engine ABI header");

/** Loads the embedded Qwen4 megakernel PTX image and validates every kernel parameter signature on `context`. */
export [[nodiscard]] auto load(driver::Context const& context) -> core::Result<MegaProgram, driver::DeviceError> {
	return context.load<MegaStepTierABf16KvKernel, MegaStepTierBBf16KvKernel, MegaStepTierBFp8KvKernel, GdnReplayCommitKernel>();
}

/** Narrow typed launch for `hadal_mega_step_tier_a_bf16kv` (Tier A NVFP4 routed experts + lossless BF16 KV). */
export [[nodiscard]] auto launch_mega_step_tier_a_bf16kv(driver::Context const& context, MegaProgram const& program,
                                                         driver::Stream const& stream, MegaParams const& params)
    -> core::Result<void, driver::DeviceError> {
	return context.launch<MegaStepTierABf16KvKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_mega_step_tier_b_bf16kv` (Tier B Official FP8 routed experts + lossless BF16 KV). */
export [[nodiscard]] auto launch_mega_step_tier_b_bf16kv(driver::Context const& context, MegaProgram const& program,
                                                         driver::Stream const& stream, MegaParams const& params)
    -> core::Result<void, driver::DeviceError> {
	return context.launch<MegaStepTierBBf16KvKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_mega_step_tier_b_fp8kv` (Tier B Official FP8 routed experts + 5-op E4M3 FP8 KV). */
export [[nodiscard]] auto launch_mega_step_tier_b_fp8kv(driver::Context const& context, MegaProgram const& program,
                                                        driver::Stream const& stream, MegaParams const& params)
    -> core::Result<void, driver::DeviceError> {
	return context.launch<MegaStepTierBFp8KvKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_gdn_replay_commit` (batched ReplaySSM state commit of accepted tokens). */
export [[nodiscard]] auto launch_gdn_replay_commit(driver::Context const& context, MegaProgram const& program, driver::Stream const& stream,
                                                   GdnCommitParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<GdnReplayCommitKernel>(program, stream, params);
}

}
