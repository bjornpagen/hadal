// SPDX-License-Identifier: AGPL-3.0-only
//
// Device translation unit for the Qwen4-35B-A3B 10K-1M prefill engine on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3).
// Exports all 8 entry kernels with static_asserted sm_86 resource budgets and matching `engine_budget_*` records
// checked by `cmake/ptx_gate.cmake`.
#include "qwen4_prefill/gdn_wy.h"
#include "qwen4_prefill/gemm.h"
#include "qwen4_prefill/layout.h"
#include "qwen4_prefill/qsa_fa2.h"

namespace prefill = engine::device::qwen4_prefill;
namespace prims = engine::device::prims;
namespace model = engine::model;

namespace {

using GemmNvFp4 = prefill::PrefillGemm<prims::NvFp4Tile, prefill::gemm_m_tile, prefill::gemm_n_tile, prefill::gemm_k_tile>;
using GemmFp8 = prefill::PrefillGemm<prims::Fp8E4m3Tile, prefill::gemm_m_tile, prefill::gemm_n_tile, prefill::gemm_k_tile>;
using GemmInt8 = prefill::PrefillGemm<prims::Int8PerChanTile, prefill::gemm_m_tile, prefill::gemm_n_tile, prefill::gemm_k_tile>;
using GemmBf16 = prefill::PrefillGemm<prims::Bf16Tile, prefill::gemm_m_tile, prefill::gemm_n_tile, prefill::gemm_k_tile>;

static_assert(prims::fits(GemmNvFp4::budget), "hadal_prefill_gemm_nvfp4 budget must fit sm_86");
static_assert(prims::fits(GemmFp8::budget), "hadal_prefill_gemm_fp8 budget must fit sm_86");
static_assert(prims::fits(GemmInt8::budget), "hadal_prefill_gemm_int8 budget must fit sm_86");
static_assert(prims::fits(GemmBf16::budget), "hadal_prefill_gemm_bf16 budget must fit sm_86");
static_assert(prims::fits(prefill::gdn_wy_budget), "hadal_prefill_gdn_wy budget must fit sm_86");
static_assert(prims::fits(prefill::qsa_fa2_budget), "hadal_prefill_qsa_fa2 budget must fit sm_86");
static_assert(prims::fits(prefill::d3_handoff_budget), "hadal_prefill_d3_handoff budget must fit sm_86");

}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gemm_nvfp4 = GemmNvFp4::budget;

extern "C" __attribute__((global, launch_bounds(GemmNvFp4::budget.threads, GemmNvFp4::budget.blocks_per_sm))) void
hadal_prefill_gemm_nvfp4(prefill::PrefillParams params) {
	GemmNvFp4::run_routed_expert(params);
}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gemm_fp8 = GemmFp8::budget;

extern "C" __attribute__((global, launch_bounds(GemmFp8::budget.threads, GemmFp8::budget.blocks_per_sm))) void
hadal_prefill_gemm_fp8(prefill::PrefillParams params) {
	GemmFp8::run_routed_expert(params);
}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gemm_int8 = GemmInt8::budget;

extern "C" __attribute__((global, launch_bounds(GemmInt8::budget.threads, GemmInt8::budget.blocks_per_sm))) void
hadal_prefill_gemm_int8(prefill::PrefillParams params) {
	GemmInt8::run_dense(params);
}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gemm_bf16 = GemmBf16::budget;

extern "C" __attribute__((global, launch_bounds(GemmBf16::budget.threads, GemmBf16::budget.blocks_per_sm))) void
hadal_prefill_gemm_bf16(prefill::PrefillParams params) {
	GemmBf16::run_dense(params);
}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_gdn_wy = prefill::gdn_wy_budget;

extern "C" __attribute__((global, launch_bounds(prefill::gdn_wy_budget.threads, prefill::gdn_wy_budget.blocks_per_sm))) void
hadal_prefill_gdn_wy(prefill::GdnWyParams params) {
	prefill::run_gdn_wy_prefill(params);
}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_qsa_fa2_bf16kv = prefill::qsa_fa2_budget;

extern "C" __attribute__((global, launch_bounds(prefill::qsa_fa2_budget.threads, prefill::qsa_fa2_budget.blocks_per_sm))) void
hadal_prefill_qsa_fa2_bf16kv(prefill::QsaFa2Params params) {
	prefill::run_qsa_fa2_prefill<model::KvFormat::Bf16>(params);
}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_qsa_fa2_fp8kv = prefill::qsa_fa2_budget;

extern "C" __attribute__((global, launch_bounds(prefill::qsa_fa2_budget.threads, prefill::qsa_fa2_budget.blocks_per_sm))) void
hadal_prefill_qsa_fa2_fp8kv(prefill::QsaFa2Params params) {
	prefill::run_qsa_fa2_prefill<model::KvFormat::Fp8E4m3>(params);
}

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_hadal_prefill_d3_handoff = prefill::d3_handoff_budget;

extern "C" __attribute__((global, launch_bounds(prefill::d3_handoff_budget.threads, prefill::d3_handoff_budget.blocks_per_sm))) void
hadal_prefill_d3_handoff(prefill::D3HandoffParams params) {
	prefill::run_d3_handoff(params);
}
