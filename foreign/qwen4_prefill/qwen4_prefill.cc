// SPDX-License-Identifier: AGPL-3.0-only
//
// Embedded sm_86 PTX 9.3 image, compile-time validated kernel descriptors, and narrow typed launch wrappers for the
// Qwen4-35B-A3B 10K-1M prefill engine (128x128 MMA GEMMs, Chunked WY GDN, 64-row FA2 QSA, and D3 NVLink4 handoff).
module;

#include "qwen4_prefill/layout.h"

export module engine.qwen4_prefill;

import std;
import engine.core;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_prefill {

namespace device_prefill = engine::device::qwen4_prefill;

export using device_prefill::BufferSlice;
export using device_prefill::D3HandoffParams;
export using device_prefill::D3Phase;
export using device_prefill::D3StateLayout;
export using device_prefill::EpilogueKind;
export using device_prefill::GdnWyParams;
export using device_prefill::GemmDims;
export using device_prefill::GemmOp;
export using device_prefill::PovHalf;
export using device_prefill::PrefillMode;
export using device_prefill::PrefillParams;
export using device_prefill::PrefillWorkspaceLayout;
export using device_prefill::QsaFa2Params;
export using device_prefill::ResidualSlot;

export using device_prefill::align_up;
export using device_prefill::cache_line_bytes;
export using device_prefill::d3_min_prompt_tokens;
export using device_prefill::d3_state_layout;
export using device_prefill::default_max_chunk_tokens;
export using device_prefill::fa2_kv_tile;
export using device_prefill::fa2_q_rows;
export using device_prefill::fa2_sparse_row_batch;
export using device_prefill::gemm_dims;
export using device_prefill::gemm_k_tile;
export using device_prefill::gemm_m_tile;
export using device_prefill::gemm_n_tile;
export using device_prefill::gemm_stages;
export using device_prefill::make_d3_state_layout;
export using device_prefill::make_workspace_layout;
export using device_prefill::pov_min_tokens;
export using device_prefill::prefill_workspace;
export using device_prefill::wy_chunk_size;

/** Fixed sm_86 launch grids for the prefill kernels: 82 SMs for tile-strided/co-resident work, 8 K-heads for WY GDN. */
export inline constexpr std::uint32_t prefill_gemm_grid_blocks = static_cast<std::uint32_t>(device::prims::sm86.sms);
export inline constexpr std::uint32_t prefill_gdn_wy_grid_blocks = static_cast<std::uint32_t>(model::gdn_k_heads_per_card);
export inline constexpr std::uint32_t prefill_qsa_fa2_grid_blocks = static_cast<std::uint32_t>(device::prims::sm86.sms);
export inline constexpr std::uint32_t prefill_d3_handoff_grid_blocks = static_cast<std::uint32_t>(device::prims::sm86.sms);

constexpr char qwen4_prefill_text[] = {
#embed "qwen4_prefill.ptx" suffix(, '\0')
};

/** Embedded sm_86 PTX 9.3 prefill image, verified at compile time to match the engine's ABI header. */
export inline constexpr ptx::Image image = ptx::image(qwen4_prefill_text);

static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");

[[nodiscard]] consteval auto same_budget(device::prims::Budget left, device::prims::Budget right) -> bool {
	return left.threads == right.threads && left.registers_per_thread == right.registers_per_thread &&
	       left.shared_bytes == right.shared_bytes && left.blocks_per_sm == right.blocks_per_sm;
}

/** Kernel descriptor for `hadal_prefill_gemm_nvfp4`: Tier A NVFP4 routed-expert 128x128 MMA prefill GEMM. */
export struct PrefillGemmNvFp4Kernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_gemm_nvfp4";
	static constexpr driver::Dim grid = {.x = prefill_gemm_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = PrefillParams;
};

/** Kernel descriptor for `hadal_prefill_gemm_fp8`: Tier B Official FP8 routed-expert 128x128 MMA prefill GEMM. */
export struct PrefillGemmFp8Kernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_gemm_fp8";
	static constexpr driver::Dim grid = {.x = prefill_gemm_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = PrefillParams;
};

/** Kernel descriptor for `hadal_prefill_gemm_int8`: per-channel INT8 dense 128x128 MMA prefill GEMM. */
export struct PrefillGemmInt8Kernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_gemm_int8";
	static constexpr driver::Dim grid = {.x = prefill_gemm_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = PrefillParams;
};

/** Kernel descriptor for `hadal_prefill_gemm_bf16`: lossless BF16 dense 128x128 MMA prefill GEMM. */
export struct PrefillGemmBf16Kernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_gemm_bf16";
	static constexpr driver::Dim grid = {.x = prefill_gemm_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = PrefillParams;
};

/** Kernel descriptor for `hadal_prefill_gdn_wy`: Chunked Tensor-Core WY GDN prefill (`CHUNK = 32`, 8 K-head CTAs). */
export struct PrefillGdnWyKernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_gdn_wy";
	static constexpr driver::Dim grid = {.x = prefill_gdn_wy_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::Ordinary;
	using Params = GdnWyParams;
};

/** Kernel descriptor for `hadal_prefill_qsa_fa2_bf16kv`: 64-row FlashAttention-2 QSA prefill with lossless BF16 KV. */
export struct PrefillQsaFa2Bf16KvKernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_qsa_fa2_bf16kv";
	static constexpr driver::Dim grid = {.x = prefill_qsa_fa2_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = QsaFa2Params;
};

/** Kernel descriptor for `hadal_prefill_qsa_fa2_fp8kv`: 64-row FlashAttention-2 QSA prefill with 5-op E4M3 FP8 KV. */
export struct PrefillQsaFa2Fp8KvKernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_qsa_fa2_fp8kv";
	static constexpr driver::Dim grid = {.x = prefill_qsa_fa2_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = QsaFa2Params;
};

/** Kernel descriptor for `hadal_prefill_d3_handoff`: 82-CTA D3 alternating-chunk NVLink4 state handoff. */
export struct PrefillD3HandoffKernel {
	static constexpr ptx::Image image = qwen4_prefill::image;
	static constexpr char const entry[] = "hadal_prefill_d3_handoff";
	static constexpr driver::Dim grid = {.x = prefill_d3_handoff_grid_blocks, .y = 1U, .z = 1U};
	static constexpr device::prims::Budget budget = ptx::recorded_budget(image, entry);
	static constexpr driver::Residency residency = driver::Residency::CoResident;
	using Params = D3HandoffParams;
};

static_assert(driver::Kernel<PrefillGemmNvFp4Kernel>, "PrefillGemmNvFp4Kernel must satisfy driver::Kernel");
static_assert(driver::Kernel<PrefillGemmFp8Kernel>, "PrefillGemmFp8Kernel must satisfy driver::Kernel");
static_assert(driver::Kernel<PrefillGemmInt8Kernel>, "PrefillGemmInt8Kernel must satisfy driver::Kernel");
static_assert(driver::Kernel<PrefillGemmBf16Kernel>, "PrefillGemmBf16Kernel must satisfy driver::Kernel");
static_assert(driver::Kernel<PrefillGdnWyKernel>, "PrefillGdnWyKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<PrefillQsaFa2Bf16KvKernel>, "PrefillQsaFa2Bf16KvKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<PrefillQsaFa2Fp8KvKernel>, "PrefillQsaFa2Fp8KvKernel must satisfy driver::Kernel");
static_assert(driver::Kernel<PrefillD3HandoffKernel>, "PrefillD3HandoffKernel must satisfy driver::Kernel");

static_assert(same_budget(ptx::recorded_budget(image, PrefillGemmNvFp4Kernel::entry),
                          {.threads = 384, .registers_per_thread = 160, .shared_bytes = 63'104, .blocks_per_sm = 1}),
              "recorded NVFP4 GEMM budget matches sm_86 128x128x64 schedule");
static_assert(same_budget(ptx::recorded_budget(image, PrefillGemmFp8Kernel::entry),
                          {.threads = 384, .registers_per_thread = 160, .shared_bytes = 73'856, .blocks_per_sm = 1}),
              "recorded FP8 GEMM budget matches sm_86 128x128x64 schedule");
static_assert(same_budget(ptx::recorded_budget(image, PrefillGemmInt8Kernel::entry),
                          {.threads = 384, .registers_per_thread = 160, .shared_bytes = 73'856, .blocks_per_sm = 1}),
              "recorded INT8 GEMM budget matches sm_86 128x128x64 schedule");
static_assert(same_budget(ptx::recorded_budget(image, PrefillGemmBf16Kernel::entry),
                          {.threads = 384, .registers_per_thread = 160, .shared_bytes = 98'432, .blocks_per_sm = 1}),
              "recorded BF16 GEMM budget matches sm_86 128x128x64 schedule");
static_assert(same_budget(ptx::recorded_budget(image, PrefillGdnWyKernel::entry),
                          {.threads = 256, .registers_per_thread = 248, .shared_bytes = 98'944, .blocks_per_sm = 1}),
              "recorded GDN WY budget matches sm_86 gdn_keyhead schedule");
static_assert(same_budget(ptx::recorded_budget(image, PrefillQsaFa2Bf16KvKernel::entry),
                          {.threads = 256, .registers_per_thread = 192, .shared_bytes = 95'360, .blocks_per_sm = 1}),
              "recorded QSA FA2 BF16 KV budget matches sm_86 64-row FA2 schedule");
static_assert(same_budget(ptx::recorded_budget(image, PrefillQsaFa2Fp8KvKernel::entry),
                          {.threads = 256, .registers_per_thread = 192, .shared_bytes = 95'360, .blocks_per_sm = 1}),
              "recorded QSA FA2 FP8 KV budget matches sm_86 64-row FA2 schedule");
static_assert(same_budget(ptx::recorded_budget(image, PrefillD3HandoffKernel::entry),
                          {.threads = 256, .registers_per_thread = 48, .shared_bytes = 0, .blocks_per_sm = 2}),
              "recorded D3 handoff budget matches sm_86 NVLink4 streaming schedule");

/** Loaded CUDA module carrying all eight Qwen4 prefill kernels under one lifetime. */
export using PrefillProgram =
    driver::Program<PrefillGemmNvFp4Kernel, PrefillGemmFp8Kernel, PrefillGemmInt8Kernel, PrefillGemmBf16Kernel, PrefillGdnWyKernel,
	                PrefillQsaFa2Bf16KvKernel, PrefillQsaFa2Fp8KvKernel, PrefillD3HandoffKernel>;

static_assert(PrefillProgram::image.header == ptx::abi.header, "PrefillProgram image matches engine ABI header");

/** Loads the embedded Qwen4 prefill PTX image and validates every kernel parameter signature on `context`. */
export [[nodiscard]] auto load(driver::Context const& context) -> core::Result<PrefillProgram, driver::DeviceError> {
	return context.load<PrefillGemmNvFp4Kernel, PrefillGemmFp8Kernel, PrefillGemmInt8Kernel, PrefillGemmBf16Kernel, PrefillGdnWyKernel,
	                    PrefillQsaFa2Bf16KvKernel, PrefillQsaFa2Fp8KvKernel, PrefillD3HandoffKernel>();
}

/** Narrow typed launch for `hadal_prefill_gemm_nvfp4` (Tier A NVFP4 routed experts). */
export [[nodiscard]] auto launch_gemm_nvfp4(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                            PrefillParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillGemmNvFp4Kernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_prefill_gemm_fp8` (Tier B Official FP8 routed experts). */
export [[nodiscard]] auto launch_gemm_fp8(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                          PrefillParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillGemmFp8Kernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_prefill_gemm_int8` (per-channel INT8 dense projections). */
export [[nodiscard]] auto launch_gemm_int8(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                           PrefillParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillGemmInt8Kernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_prefill_gemm_bf16` (lossless BF16 dense projections). */
export [[nodiscard]] auto launch_gemm_bf16(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                           PrefillParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillGemmBf16Kernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_prefill_gdn_wy` (Chunked Tensor-Core WY GDN prefill). */
export [[nodiscard]] auto launch_gdn_wy(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                        GdnWyParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillGdnWyKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_prefill_qsa_fa2_bf16kv` (64-row QSA FlashAttention-2 with BF16 KV). */
export [[nodiscard]] auto launch_qsa_fa2_bf16kv(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                                QsaFa2Params const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillQsaFa2Bf16KvKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_prefill_qsa_fa2_fp8kv` (64-row QSA FlashAttention-2 with 5-op E4M3 FP8 KV). */
export [[nodiscard]] auto launch_qsa_fa2_fp8kv(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                               QsaFa2Params const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillQsaFa2Fp8KvKernel>(program, stream, params);
}

/** Narrow typed launch for `hadal_prefill_d3_handoff` (82-CTA D3 alternating-chunk NVLink4 state handoff). */
export [[nodiscard]] auto launch_d3_handoff(driver::Context const& context, PrefillProgram const& program, driver::Stream const& stream,
                                            D3HandoffParams const& params) -> core::Result<void, driver::DeviceError> {
	return context.launch<PrefillD3HandoffKernel>(program, stream, params);
}

}
