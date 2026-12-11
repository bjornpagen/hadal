// SPDX-License-Identifier: AGPL-3.0-only
module;
#include "qwen4_prefill/layout.h"
export module engine.qwen4_prefill;

import std;
import engine.core;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_prefill {

namespace dp = engine::device::qwen4_prefill;

export using dp::BufferSlice, dp::D3HandoffParams, dp::D3Phase, dp::D3StateLayout, dp::EpilogueKind, dp::GdnWyParams, dp::GemmDims,
    dp::GemmOp, dp::HcInjectMode, dp::MoeProjKind, dp::PleStorageFormat, dp::PovHalf, dp::PrefillEmbedParams, dp::PrefillGdnAbParams,
    dp::PrefillHcInjectParams, dp::PrefillHcLaneParams, dp::PrefillHcNormParams, dp::PrefillHcZParams, dp::PrefillLmHeadException,
    dp::PrefillLmHeadParams, dp::PrefillLmHeadRowMeta, dp::PrefillMode, dp::PrefillMoeCombineParams, dp::PrefillMoeGroupedParams,
    dp::PrefillMoeRouteParams, dp::PrefillParams, dp::PrefillPleParams, dp::PrefillSwigluParams, dp::PrefillWorkspaceLayout,
    dp::QsaFa2Params, dp::ResidualSlot, dp::align_up, dp::cache_line_bytes, dp::d3_min_prompt_tokens, dp::d3_state_layout,
    dp::default_max_chunk_tokens, dp::fa2_kv_tile, dp::fa2_q_rows, dp::fa2_sparse_row_batch, dp::gemm_dims, dp::gemm_k_tile,
    dp::gemm_m_tile, dp::gemm_n_tile, dp::gemm_stages, dp::lm_head_top_k, dp::make_d3_state_layout, dp::make_workspace_layout,
    dp::moe_grouped_m_tile, dp::moe_max_subchunk_tokens, dp::pov_min_tokens, dp::prefill_workspace, dp::qsa_max_compressed_blocks,
    dp::wy_chunk_size;

export inline constexpr std::uint32_t prefill_grid_blocks = static_cast<std::uint32_t>(device::prims::sm86.sms),
                                      prefill_gemm_grid_blocks = prefill_grid_blocks, prefill_qsa_fa2_grid_blocks = prefill_grid_blocks,
                                      prefill_d3_handoff_grid_blocks = prefill_grid_blocks,
                                      prefill_gdn_wy_grid_blocks = static_cast<std::uint32_t>(model::gdn_k_heads_per_card),
                                      prefill_ple_conv_grid_blocks = static_cast<std::uint32_t>(model::hc_hidden / 256);
constexpr char qwen4_prefill_text[] = {
#embed "qwen4_prefill.ptx" suffix(, '\0')
};
export inline constexpr ptx::Image image = ptx::image(qwen4_prefill_text);
static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");
template<driver::Symbol Entry, std::uint32_t Blocks, driver::Residency Mode, driver::Wire Params>
using Spec = driver::KernelSpec<&image, Entry, driver::grid_1d(Blocks), Mode, Params>;
using enum driver::Residency;
export using PrefillMoeGroupedNvFp4Kernel = Spec<"hadal_prefill_moe_grouped_nvfp4", prefill_gemm_grid_blocks, Ordinary, PrefillMoeGroupedParams>;
export using PrefillMoeGroupedFp8Kernel = Spec<"hadal_prefill_moe_grouped_fp8", prefill_gemm_grid_blocks, Ordinary, PrefillMoeGroupedParams>;
export using PrefillGemmInt8Kernel = Spec<"hadal_prefill_gemm_int8", prefill_gemm_grid_blocks, CoResident, PrefillParams>;
export using PrefillGemmBf16Kernel = Spec<"hadal_prefill_gemm_bf16", prefill_gemm_grid_blocks, CoResident, PrefillParams>;
export using PrefillGdnWyKernel = Spec<"hadal_prefill_gdn_wy", prefill_gdn_wy_grid_blocks, Ordinary, GdnWyParams>;
export using PrefillQsaFa2Bf16KvKernel = Spec<"hadal_prefill_qsa_fa2_bf16kv", prefill_qsa_fa2_grid_blocks, CoResident, QsaFa2Params>;
export using PrefillQsaFa2Fp8KvKernel = Spec<"hadal_prefill_qsa_fa2_fp8kv", prefill_qsa_fa2_grid_blocks, CoResident, QsaFa2Params>;
export using PrefillD3HandoffKernel = Spec<"hadal_prefill_d3_handoff", prefill_d3_handoff_grid_blocks, CoResident, D3HandoffParams>;
export using PrefillEmbedHcInitKernel = Spec<"hadal_prefill_embed_hc_init", prefill_grid_blocks, Ordinary, PrefillEmbedParams>;
export using PrefillHcPreNormKernel = Spec<"hadal_prefill_hc_pre_norm", prefill_grid_blocks, Ordinary, PrefillHcNormParams>;
export using PrefillHcZSiluKernel = Spec<"hadal_prefill_hc_z_silu", prefill_grid_blocks, Ordinary, PrefillHcZParams>;
export using PrefillHcAccumLaneKernel = Spec<"hadal_prefill_hc_accum_lane", prefill_grid_blocks, Ordinary, PrefillHcLaneParams>;
export using PrefillHcPostInjectKernel = Spec<"hadal_prefill_hc_post_inject", prefill_grid_blocks, CoResident, PrefillHcInjectParams>;
export using PrefillPleUnpackKernel = Spec<"hadal_prefill_ple_unpack", prefill_grid_blocks, Ordinary, PrefillPleParams>;
export using PrefillPleGateNormKernel = Spec<"hadal_prefill_ple_gate_norm", prefill_grid_blocks, Ordinary, PrefillPleParams>;
export using PrefillPleConvKernel = Spec<"hadal_prefill_ple_conv", prefill_ple_conv_grid_blocks, Ordinary, PrefillPleParams>;
export using PrefillGdnAbKernel = Spec<"hadal_prefill_gdn_ab", prefill_grid_blocks, Ordinary, PrefillGdnAbParams>;
export using PrefillMoeRouteCsrKernel = Spec<"hadal_prefill_moe_route_csr", 1U, Ordinary, PrefillMoeRouteParams>;
export using PrefillSwigluKernel = Spec<"hadal_prefill_swiglu", prefill_grid_blocks, Ordinary, PrefillSwigluParams>;
export using PrefillMoeCombineKernel = Spec<"hadal_prefill_moe_combine", prefill_grid_blocks, CoResident, PrefillMoeCombineParams>;
export using PrefillLmHeadLastKernel = Spec<"hadal_prefill_lm_head_last", prefill_grid_blocks, CoResident, PrefillLmHeadParams>;

export using PrefillProgram =
    driver::Program<PrefillMoeGroupedNvFp4Kernel, PrefillMoeGroupedFp8Kernel, PrefillGemmInt8Kernel, PrefillGemmBf16Kernel,
                    PrefillGdnWyKernel, PrefillQsaFa2Bf16KvKernel, PrefillQsaFa2Fp8KvKernel, PrefillD3HandoffKernel,
                    PrefillEmbedHcInitKernel, PrefillHcPreNormKernel, PrefillHcZSiluKernel, PrefillHcAccumLaneKernel,
                    PrefillHcPostInjectKernel, PrefillPleUnpackKernel, PrefillPleGateNormKernel, PrefillPleConvKernel,
                    PrefillGdnAbKernel, PrefillMoeRouteCsrKernel, PrefillSwigluKernel, PrefillMoeCombineKernel,
                    PrefillLmHeadLastKernel>;

export [[nodiscard]] auto load(driver::Context const& ctx) -> core::Result<PrefillProgram, driver::DeviceError> { return driver::load_program<PrefillProgram>(ctx); }
export template<driver::Kernel K>
[[nodiscard]] auto launch(driver::Context const& ctx, PrefillProgram const& prog, driver::Stream const& s, typename K::Params const& p)
    -> core::Result<void, driver::DeviceError> { return ctx.launch<K>(prog, s, p); }

export inline constexpr auto launch_moe_grouped_nvfp4 = driver::launcher<PrefillMoeGroupedNvFp4Kernel>;
export inline constexpr auto launch_moe_grouped_fp8 = driver::launcher<PrefillMoeGroupedFp8Kernel>;
export inline constexpr auto launch_gemm_int8 = driver::launcher<PrefillGemmInt8Kernel>;
export inline constexpr auto launch_gemm_bf16 = driver::launcher<PrefillGemmBf16Kernel>;
export inline constexpr auto launch_gdn_wy = driver::launcher<PrefillGdnWyKernel>;
export inline constexpr auto launch_qsa_fa2_bf16kv = driver::launcher<PrefillQsaFa2Bf16KvKernel>;
export inline constexpr auto launch_qsa_fa2_fp8kv = driver::launcher<PrefillQsaFa2Fp8KvKernel>;
export inline constexpr auto launch_d3_handoff = driver::launcher<PrefillD3HandoffKernel>;
export inline constexpr auto launch_embed_hc_init = driver::launcher<PrefillEmbedHcInitKernel>;
export inline constexpr auto launch_hc_pre_norm = driver::launcher<PrefillHcPreNormKernel>;
export inline constexpr auto launch_hc_z_silu = driver::launcher<PrefillHcZSiluKernel>;
export inline constexpr auto launch_hc_accum_lane = driver::launcher<PrefillHcAccumLaneKernel>;
export inline constexpr auto launch_hc_post_inject = driver::launcher<PrefillHcPostInjectKernel>;
export inline constexpr auto launch_ple_unpack = driver::launcher<PrefillPleUnpackKernel>;
export inline constexpr auto launch_ple_gate_norm = driver::launcher<PrefillPleGateNormKernel>;
export inline constexpr auto launch_ple_conv = driver::launcher<PrefillPleConvKernel>;
export inline constexpr auto launch_gdn_ab = driver::launcher<PrefillGdnAbKernel>;
export inline constexpr auto launch_moe_route_csr = driver::launcher<PrefillMoeRouteCsrKernel>;
export inline constexpr auto launch_swiglu = driver::launcher<PrefillSwigluKernel>;
export inline constexpr auto launch_moe_combine = driver::launcher<PrefillMoeCombineKernel>;
export inline constexpr auto launch_lm_head_last = driver::launcher<PrefillLmHeadLastKernel>;

}
