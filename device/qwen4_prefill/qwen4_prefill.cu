// SPDX-License-Identifier: AGPL-3.0-only
//
// Device translation unit for the Qwen4-35B-A3B 10K-1M prefill engine on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3).
// Exports dense GEMMs, grouped MoE GEMMs, Chunked WY GDN, paged FA2 QSA, D3 handoff, and all prefill organ kernels.
#include "qwen4_prefill/gdn_wy.h"
#include "qwen4_prefill/gemm.h"
#include "qwen4_prefill/layout.h"
#include "qwen4_prefill/organs.h"
#include "qwen4_prefill/qsa_fa2.h"

namespace prefill = engine::device::qwen4_prefill;
namespace prims = engine::device::prims;
namespace model = engine::model;

namespace {
using MoeGroupedNvFp4 = prefill::PrefillMoeGroupedGemm<prims::NvFp4Tile>;
using MoeGroupedFp8 = prefill::PrefillMoeGroupedGemm<prims::Fp8E4m3Tile>;
using GemmInt8 = prefill::PrefillGemm<prims::Int8PerChanTile, prefill::gemm_m_tile, prefill::gemm_n_tile, prefill::gemm_k_tile>;
using GemmBf16 = prefill::PrefillGemm<prims::Bf16Tile, prefill::gemm_m_tile, prefill::gemm_n_tile, prefill::gemm_k_tile>;
static_assert(prims::fits(MoeGroupedNvFp4::budget) && prims::fits(MoeGroupedFp8::budget) && prims::fits(GemmInt8::budget) &&
              prims::fits(GemmBf16::budget) && prims::fits(prefill::gdn_wy_budget) && prims::fits(prefill::qsa_fa2_budget) &&
              prims::fits(prefill::d3_handoff_budget));
}

extern "C" {
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_moe_grouped_nvfp4 = MoeGroupedNvFp4::budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_moe_grouped_fp8 = MoeGroupedFp8::budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gemm_int8 = GemmInt8::budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gemm_bf16 = GemmBf16::budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gdn_wy = prefill::gdn_wy_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_qsa_fa2_bf16kv = prefill::qsa_fa2_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_qsa_fa2_fp8kv = prefill::qsa_fa2_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_d3_handoff = prefill::d3_handoff_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_embed_hc_init = prefill::organ_light_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_hc_pre_norm = prefill::organ_norm_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_hc_z_silu = prefill::organ_light_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_hc_accum_lane = prefill::organ_light_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_hc_post_inject = prefill::organ_light_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_ple_unpack = prefill::organ_light_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_ple_gate_norm = prefill::organ_norm_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_ple_conv = prefill::organ_light_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gdn_ab = prefill::organ_ab_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_moe_route_csr = prefill::organ_moe_route_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_swiglu = prefill::organ_light_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_moe_combine = prefill::organ_norm_budget;
__attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_lm_head_last = prefill::organ_lm_head_budget;

__attribute__((global, launch_bounds(MoeGroupedNvFp4::budget.threads, MoeGroupedNvFp4::budget.blocks_per_sm))) void
hadal_prefill_moe_grouped_nvfp4(prefill::PrefillMoeGroupedParams p) { MoeGroupedNvFp4::run(p); }
__attribute__((global, launch_bounds(MoeGroupedFp8::budget.threads, MoeGroupedFp8::budget.blocks_per_sm))) void
hadal_prefill_moe_grouped_fp8(prefill::PrefillMoeGroupedParams p) { MoeGroupedFp8::run(p); }
__attribute__((global, launch_bounds(GemmInt8::budget.threads, GemmInt8::budget.blocks_per_sm))) void
hadal_prefill_gemm_int8(prefill::PrefillParams p) { GemmInt8::run_dense(p); }
__attribute__((global, launch_bounds(GemmBf16::budget.threads, GemmBf16::budget.blocks_per_sm))) void
hadal_prefill_gemm_bf16(prefill::PrefillParams p) { GemmBf16::run_dense(p); }
__attribute__((global, launch_bounds(prefill::gdn_wy_budget.threads, prefill::gdn_wy_budget.blocks_per_sm))) void
hadal_prefill_gdn_wy(prefill::GdnWyParams p) { prefill::run_gdn_wy_prefill(p); }
__attribute__((global, launch_bounds(prefill::qsa_fa2_budget.threads, prefill::qsa_fa2_budget.blocks_per_sm))) void
hadal_prefill_qsa_fa2_bf16kv(prefill::QsaFa2Params p) { prefill::run_qsa_fa2_prefill<model::KvFormat::Bf16>(p); }
__attribute__((global, launch_bounds(prefill::qsa_fa2_budget.threads, prefill::qsa_fa2_budget.blocks_per_sm))) void
hadal_prefill_qsa_fa2_fp8kv(prefill::QsaFa2Params p) { prefill::run_qsa_fa2_prefill<model::KvFormat::Fp8E4m3>(p); }
__attribute__((global, launch_bounds(prefill::d3_handoff_budget.threads, prefill::d3_handoff_budget.blocks_per_sm))) void
hadal_prefill_d3_handoff(prefill::D3HandoffParams p) { prefill::run_d3_handoff(p); }
__attribute__((global, launch_bounds(prefill::organ_light_budget.threads, prefill::organ_light_budget.blocks_per_sm))) void
hadal_prefill_embed_hc_init(prefill::PrefillEmbedParams p) { prefill::run_embed_hc_init(p); }
__attribute__((global, launch_bounds(prefill::organ_norm_budget.threads, prefill::organ_norm_budget.blocks_per_sm))) void
hadal_prefill_hc_pre_norm(prefill::PrefillHcNormParams p) { prefill::run_hc_pre_norm(p); }
__attribute__((global, launch_bounds(prefill::organ_light_budget.threads, prefill::organ_light_budget.blocks_per_sm))) void
hadal_prefill_hc_z_silu(prefill::PrefillHcZParams p) { prefill::run_hc_z_silu(p); }
__attribute__((global, launch_bounds(prefill::organ_light_budget.threads, prefill::organ_light_budget.blocks_per_sm))) void
hadal_prefill_hc_accum_lane(prefill::PrefillHcLaneParams p) { prefill::run_hc_accum_lane(p); }
__attribute__((global, launch_bounds(prefill::organ_light_budget.threads, prefill::organ_light_budget.blocks_per_sm))) void
hadal_prefill_hc_post_inject(prefill::PrefillHcInjectParams p) { prefill::run_hc_post_inject(p); }
__attribute__((global, launch_bounds(prefill::organ_light_budget.threads, prefill::organ_light_budget.blocks_per_sm))) void
hadal_prefill_ple_unpack(prefill::PrefillPleParams p) { prefill::run_ple_unpack(p); }
__attribute__((global, launch_bounds(prefill::organ_norm_budget.threads, prefill::organ_norm_budget.blocks_per_sm))) void
hadal_prefill_ple_gate_norm(prefill::PrefillPleParams p) { prefill::run_ple_gate_norm(p); }
__attribute__((global, launch_bounds(prefill::organ_light_budget.threads, prefill::organ_light_budget.blocks_per_sm))) void
hadal_prefill_ple_conv(prefill::PrefillPleParams p) { prefill::run_ple_conv(p); }
__attribute__((global, launch_bounds(prefill::organ_ab_budget.threads, prefill::organ_ab_budget.blocks_per_sm))) void
hadal_prefill_gdn_ab(prefill::PrefillGdnAbParams p) { prefill::run_gdn_ab(p); }
__attribute__((global, launch_bounds(prefill::organ_moe_route_budget.threads, prefill::organ_moe_route_budget.blocks_per_sm))) void
hadal_prefill_moe_route_csr(prefill::PrefillMoeRouteParams p) { prefill::run_moe_route_csr(p); }
__attribute__((global, launch_bounds(prefill::organ_light_budget.threads, prefill::organ_light_budget.blocks_per_sm))) void
hadal_prefill_swiglu(prefill::PrefillSwigluParams p) { prefill::run_swiglu(p); }
__attribute__((global, launch_bounds(prefill::organ_norm_budget.threads, prefill::organ_norm_budget.blocks_per_sm))) void
hadal_prefill_moe_combine(prefill::PrefillMoeCombineParams p) { prefill::run_moe_combine(p); }
__attribute__((global, launch_bounds(prefill::organ_lm_head_budget.threads, prefill::organ_lm_head_budget.blocks_per_sm))) void
hadal_prefill_lm_head_last(prefill::PrefillLmHeadParams p) { prefill::run_lm_head_last(p); }
}
