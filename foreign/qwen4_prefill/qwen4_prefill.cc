// SPDX-License-Identifier: AGPL-3.0-only
module;
#include "qwen4_prefill/layout.h"
export module engine.qwen4_prefill;

import std;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::qwen4_prefill {

namespace dp = engine::device::qwen4_prefill;

export using dp::GdnWyParams, dp::GemmOp, dp::HcInjectMode, dp::MoeProjKind, dp::PrefillEmbedParams,
    dp::PrefillGdnAbParams, dp::PrefillHcInjectParams, dp::PrefillHcLaneParams, dp::PrefillHcNormParams, dp::PrefillHcZParams,
    dp::PrefillLmHeadParams, dp::PrefillMoeCombineParams, dp::PrefillMoeGroupedParams, dp::PrefillMoeRouteParams, dp::PrefillParams,
    dp::PrefillPleParams, dp::PrefillSwigluParams, dp::QsaFa2Params, dp::lm_head_top_k, dp::prefill_workspace;

export inline constexpr std::uint32_t prefill_grid_blocks = static_cast<std::uint32_t>(device::prims::sm86.sms),
                                      prefill_gdn_wy_grid_blocks = static_cast<std::uint32_t>(model::gdn_k_heads_per_card),
                                      prefill_ple_conv_grid_blocks = static_cast<std::uint32_t>(model::hc_hidden / 256);
static_assert(prefill_grid_blocks == model::sm86_sms);
constexpr char qwen4_prefill_text[] = {
#embed "qwen4_prefill.ptx" suffix(, '\0')
};
export inline constexpr ptx::Image image = ptx::image(qwen4_prefill_text);
static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");
template<driver::Symbol Entry, std::uint32_t Blocks, driver::Residency Mode, driver::Wire Params>
using Spec = driver::KernelSpec<&image, Entry, driver::grid_1d(Blocks), Mode, Params>;
using enum driver::Residency;
export using PrefillMoeGroupedNvFp4Kernel = Spec<"hadal_prefill_moe_grouped_nvfp4", prefill_grid_blocks, Ordinary, PrefillMoeGroupedParams>;
export using PrefillGemmInt8Kernel = Spec<"hadal_prefill_gemm_int8", prefill_grid_blocks, Ordinary, PrefillParams>;
export using PrefillGemmBf16Kernel = Spec<"hadal_prefill_gemm_bf16", prefill_grid_blocks, Ordinary, PrefillParams>;
export template<GemmOp Op>
inline constexpr bool scaled_gemm = dp::gemm_schedule(Op).format == model::DenseFormat::Int8PerChan;
export template<GemmOp Op>
using PrefillGemmKernel = std::conditional_t<scaled_gemm<Op>, PrefillGemmInt8Kernel, PrefillGemmBf16Kernel>;
export using PrefillGdnWyKernel = Spec<"hadal_prefill_gdn_wy", prefill_gdn_wy_grid_blocks, Ordinary, GdnWyParams>;
export using PrefillQsaFa2Bf16KvKernel = Spec<"hadal_prefill_qsa_fa2_bf16kv", prefill_grid_blocks, CoResident, QsaFa2Params>;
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
static_assert(driver::same_budget(PrefillHcPreNormKernel::budget, dp::organ_norm_budget) &&
              driver::same_budget(PrefillPleGateNormKernel::budget, dp::organ_norm_budget) &&
              driver::same_budget(PrefillMoeCombineKernel::budget, dp::organ_norm_budget) &&
              driver::same_budget(PrefillGdnAbKernel::budget, dp::organ_ab_budget) &&
              driver::same_budget(PrefillLmHeadLastKernel::budget, dp::organ_lm_head_budget));

export using PrefillProgram =
    driver::Program<PrefillMoeGroupedNvFp4Kernel, PrefillGemmInt8Kernel, PrefillGemmBf16Kernel,
                    PrefillGdnWyKernel, PrefillQsaFa2Bf16KvKernel,
                    PrefillEmbedHcInitKernel, PrefillHcPreNormKernel, PrefillHcZSiluKernel, PrefillHcAccumLaneKernel,
                    PrefillHcPostInjectKernel, PrefillPleUnpackKernel, PrefillPleGateNormKernel, PrefillPleConvKernel,
                    PrefillGdnAbKernel, PrefillMoeRouteCsrKernel, PrefillSwigluKernel, PrefillMoeCombineKernel,
                    PrefillLmHeadLastKernel>;

}
