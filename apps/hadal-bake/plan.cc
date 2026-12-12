// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake_app:plan;

import std;
import engine.bake;
import engine.cli;
import engine.core;
import engine.hugepage;
import engine.model;
import :cli;

namespace engine::bake_app {

// @limitKind published; SI decimal GB divisor matching `linux/tune/setup_host.sh` conservative 1 GiB hugepage floors
export inline constexpr std::size_t decimal_gb_bytes = 1'000'000'000;
export inline constexpr std::size_t min_hugepages_1g_bf16 =
    model::divide_up(model::ple_host_bytes_bf16, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);
export inline constexpr std::size_t min_hugepages_1g_fp8 =
    model::divide_up(model::ple_host_bytes_fp8, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);
static_assert(min_hugepages_1g_bf16 == 43 && min_hugepages_1g_fp8 == 23);

export enum class ContextFit : std::uint8_t { Fits1M, Below1M };

export struct PlanReport {
	PlanOptions options;
	bake::DraftInclusion drafts;
	std::size_t checkpoint_tensors;
	std::size_t host_pinned_tensors;
	std::size_t metadata_tensors;
	std::size_t card_source_tensors;
	std::size_t card_baked_entries;
	std::size_t host_baked_entries;
	std::size_t replicated_tensors;
	std::size_t split_rows_tensors;
	std::size_t split_cols_tensors;
	std::size_t split_gdn_qkv_tensors;
	model::VramBudget vram;
	ContextFit context_fit;
	bake::PleFormat ple_format;
	std::size_t ple_host_bytes;
	std::size_t embed_host_bytes;
	std::size_t ple_exact_1gib_pages;
	std::size_t min_1gib_hugepages;
};

[[nodiscard]] consteval auto build_vram_budget_table() -> std::array<model::VramBudget, 16> {
	auto table = std::array<model::VramBudget, 16>{};
	auto idx = std::size_t{0};
	for (auto const tier : {model::WeightTier::TierA_NvFp4, model::WeightTier::TierB_OfficialFp8}) {
		for (auto const dense : {model::DenseFormat::Int8PerChan, model::DenseFormat::Bf16}) {
			for (auto const kv : {model::KvFormat::Bf16, model::KvFormat::Fp8E4m3}) {
				for (auto const mtp : {model::MtpMode::Included, model::MtpMode::Omitted}) {
					table.at(idx++) = model::vram_budget({.weight_tier = tier, .dense_format = dense, .kv_format = kv,
					                                      .gdn_state_format = model::GdnStateFormat::Fp32, .mtp = mtp, .slot_count = model::slots});
				}
			}
		}
	}
	return table;
}

inline constexpr auto compiled_vram_table = build_vram_budget_table();

/** Dispatches runtime CLI precision enums to the exact `consteval` `engine::model::vram_budget` table. */
export [[nodiscard]] constexpr auto lookup_vram_budget(model::WeightTier tier, model::DenseFormat dense, model::KvFormat kv,
                                                       model::MtpMode mtp) -> model::VramBudget {
	auto const idx = (std::size_t{tier == model::WeightTier::TierB_OfficialFp8 ? 1U : 0U} << 3U) |
	                 (std::size_t{dense == model::DenseFormat::Bf16 ? 1U : 0U} << 2U) |
	                 (std::size_t{kv == model::KvFormat::Fp8E4m3 ? 1U : 0U} << 1U) |
	                 std::size_t{mtp == model::MtpMode::Omitted ? 1U : 0U};
	return compiled_vram_table.at(idx);
}

/** Computes the complete offline TP2 shard plan and VRAM/host-RAM report with zero checkpoint I/O. */
export [[nodiscard]] auto build_plan(PlanOptions const& options) -> core::Result<PlanReport, Error> {
	auto const drafts = resolve_draft_inclusion(options.mtp, options.dflash2);
	if (!drafts) { return std::unexpected(drafts.error()); }
	auto const inventory = bake::expected_inventory(options.tier, options.dense, options.ple, *drafts);
	core::invariant(inventory.size() == bake::expected_tensor_count(options.tier, options.ple, *drafts));
	auto counts = std::array<std::size_t, std::to_underlying(bake::Placement::Excluded) + 1>{};
	for (auto const& s : inventory) { ++counts.at(std::to_underlying(s.placement)); }
	auto const count_of = [&](bake::Placement p) { return counts.at(std::to_underlying(p)); };
	auto const host_pinned = count_of(bake::Placement::HostPinned);
	auto const metadata = count_of(bake::Placement::ValidateMetadata);
	auto const budget = lookup_vram_budget(options.tier, options.dense, options.kv, options.mtp);
	auto const bf16_ple = options.ple == bake::PleFormat::Bf16;
	auto const ple_bytes = bf16_ple ? model::ple_host_bytes_bf16 : model::ple_host_bytes_fp8;
	return PlanReport{
	    .options = options, .drafts = *drafts, .checkpoint_tensors = inventory.size(), .host_pinned_tensors = host_pinned,
	    .metadata_tensors = metadata, .card_source_tensors = inventory.size() - host_pinned - metadata,
	    .card_baked_entries = bake::expected_baked_card_entries(options.tier, options.dense, *drafts).size(),
	    .host_baked_entries = bake::expected_baked_host_entries(options.ple, *drafts).size(),
	    .replicated_tensors = count_of(bake::Placement::Replicated), .split_rows_tensors = count_of(bake::Placement::SplitRows),
	    .split_cols_tensors = count_of(bake::Placement::SplitCols), .split_gdn_qkv_tensors = count_of(bake::Placement::SplitGdnQkv),
	    .vram = budget, .context_fit = budget.max_kv_tokens >= model::max_positions ? ContextFit::Fits1M : ContextFit::Below1M,
	    .ple_format = options.ple, .ple_host_bytes = ple_bytes, .embed_host_bytes = model::embed_host_bytes,
	    .ple_exact_1gib_pages = model::divide_up(ple_bytes, hugepage::page_bytes_1gib),
	    .min_1gib_hugepages = bf16_ple ? min_hugepages_1g_bf16 : min_hugepages_1g_fp8,
	};
}

constexpr auto tier_labels = core::EnumMap<model::WeightTier, 2>{{{
    {"Tier A (NVFP4 E2M1 g16 routed experts)", model::WeightTier::TierA_NvFp4},
    {"Tier B (Official FP8 E4M3 128x128 routed experts)", model::WeightTier::TierB_OfficialFp8},
}}};
constexpr auto dense_labels = core::EnumMap<model::DenseFormat, 2>{{{
    {"INT8 per-channel W8A16", model::DenseFormat::Int8PerChan}, {"BF16", model::DenseFormat::Bf16},
}}};
constexpr auto kv_labels = core::EnumMap<model::KvFormat, 2>{{{
    {"Lossless BF16 (10 KiB/tok/card)", model::KvFormat::Bf16}, {"5-op Software FP8 E4M3 (5 KiB/tok/card)", model::KvFormat::Fp8E4m3},
}}};
constexpr auto draft_labels = core::EnumMap<bake::DraftInclusion, 3>{{{
    {"core-only (mtp=omitted, dflash2=omitted)", bake::DraftInclusion::CoreOnly},
    {"with-mtp (mtp=included, dflash2=omitted)", bake::DraftInclusion::WithMtp},
    {"with-mtp+dflash2 (mtp=included, dflash2=included)", bake::DraftInclusion::WithMtpAndDflash2},
}}};
static_assert(tier_labels.valid_unique() && dense_labels.valid_unique() && kv_labels.valid_unique() && draft_labels.valid_unique());

export [[nodiscard]] auto format_plan_report(PlanReport const& r) -> std::string {
	auto const weights = r.vram.routed_experts + r.vram.dense_body + r.vram.lm_head + r.vram.dflash2;
	auto const kv_pool = model::allocated(r.vram.pool_blocks * r.vram.kv_block_bytes);
	return std::format(
	    "hadal-bake TP2 Shard & Memory Plan — Qwen4-35B-A3B (2x RTX 3090 sm_86, NVLink4)\n"
	    "================================================================================\n"
	    "Configuration:\n"
	    "  Weight Tier:        {}\n"
	    "  Dense Projections:  {}\n"
	    "  QSA KV Cache:       {}\n"
	    "  Draft Inclusion:    {}\n\n"
	    "TP2 Checkpoint Inventory (from engine.bake::expected_inventory):\n"
	    "  Total Checkpoint:   {} tensors\n"
	    "  Host-Pinned RAM:    {} tensors (embed_tokens + Layer-2 PLE table)\n"
	    "  Per-Card Source:    {} tensors (replicated={}, split_rows={}, split_cols={}, split_gdn_qkv={})\n"
	    "  Per-Card QW4I:      {} baked entries (128 B aligned, SHA-256 verified)\n\n"
	    "Per-Card VRAM Breakdown (24.00 GiB physical / 2 MiB VMM pages, {} live slots):\n"
	    "  Weights Total:      {:>10}  ({} bytes, experts={}, dense={}, lm_head={}, dflash2={}{})\n"
	    "  Slot State:         {:>10}  (FP32 GDN + conv1d + PLE conv + DFlash2 ring + replay)\n"
	    "  Workspace:          {:>10}  (derived max of qwen4_mega & qwen4_prefill M_max={})\n"
	    "  Driver Reserve:     {:>10}  (cudaLimitStackSize=0)\n"
	    "  Fixed VRAM / Card:  {:>10}\n"
	    "  KV Pool / Card:     {:>10}  ({} blocks x {} tok/blk = {} max tokens; {} B/tok KV + {} B/tok idx)\n"
	    "  Full 1M KV+Idx:     {:>10}  (per card)\n"
	    "  Headroom @ 1M:      {:>10}  (per card)\n"
	    "  1M Context Fit:     {}\n"
	    "  Prefix Snapshots:   {} parked 4-state slots ({} blocks/snapshot)\n\n"
	    "Host NUMA Node-0 RAM & 1 GiB Hugepage Requirements:\n"
	    "  PLE Table ({}):   {:>10}  ({} bytes; {} exact 1 GiB pages)\n"
	    "  embed_tokens (BF16):{:>10}  ({} bytes)\n"
	    "  1 GiB Page Floor:   {} x 1 GiB hugepages (BF16 floor={}, FP8 floor={}; matches setup_host.sh)\n",
	    tier_labels.name(r.options.tier), dense_labels.name(r.options.dense), kv_labels.name(r.options.kv), draft_labels.name(r.drafts),
	    r.checkpoint_tensors, r.host_pinned_tensors, r.card_source_tensors, r.replicated_tensors, r.split_rows_tensors, r.split_cols_tensors,
	    r.split_gdn_qkv_tensors, r.card_baked_entries, model::slots, cli::format_gib(weights), weights, cli::format_gib(r.vram.routed_experts),
	    cli::format_gib(r.vram.dense_body), cli::format_mib(r.vram.lm_head), cli::format_mib(r.vram.dflash2),
	    r.options.dflash2 == Dflash2Mode::Omitted ? " [omitted from image; VRAM slot reserved by model::vram_budget]" : "",
	    cli::format_mib(r.vram.slot_state), cli::format_mib(r.vram.workspace), model::prefill_max_chunk_tokens,
	    cli::format_mib(r.vram.driver_reserve), cli::format_gib(r.vram.fixed_total), cli::format_gib(kv_pool), r.vram.pool_blocks,
	    model::kv_block_tokens, r.vram.max_kv_tokens, r.vram.kv_bytes_per_token, r.vram.indexer_bytes_per_token,
	    cli::format_gib(r.vram.full_context_bytes), cli::format_gib(r.vram.headroom_at_1m),
	    r.context_fit == ContextFit::Fits1M ? "PASS (fits full 1,048,576 tokens)" : "BELOW 1M (partial context window)",
	    r.vram.snapshot_capacity, r.vram.snapshot_blocks, r.ple_format == bake::PleFormat::Bf16 ? "BF16" : "FP8 E4M3",
	    cli::format_gib(r.ple_host_bytes), r.ple_host_bytes, r.ple_exact_1gib_pages, cli::format_gib(r.embed_host_bytes), r.embed_host_bytes,
	    r.min_1gib_hugepages, min_hugepages_1g_bf16, min_hugepages_1g_fp8);
}

}
