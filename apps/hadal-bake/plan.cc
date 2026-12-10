// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake_app:plan;

import std;
import engine.bake;
import engine.core;
import engine.hugepage;
import engine.model;
import :cli;
import :error;

namespace engine::bake_app {

/**
 * SI decimal gigabyte divisor used to compute conservative 1 GiB hugepage floors matching `linux/tune/setup_host.sh`.
 * @limitKind published
 * @owner apps/hadal-bake/plan.cc
 * @unit bytes per GB
 * @scope conservative 1 GiB hugepage ceiling bounds for host PLE + embedding + staging rings
 * @source SI decimal gigabyte definition (10^9 B < 2^30 B, yielding 1-2 GiB alignment headroom)
 */
export inline constexpr std::size_t decimal_gb_bytes = 1'000'000'000;

/** Conservative 1 GiB hugepage floor for lossless BF16 PLE + BF16 embed_tokens + staging rings (`41 + 2 = 43`). */
export inline constexpr std::size_t min_hugepages_1g_bf16 =
    model::divide_up(model::ple_host_bytes_bf16, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);

/** Conservative 1 GiB hugepage floor for Official FP8 PLE + BF16 embed_tokens + staging rings (`21 + 2 = 23`). */
export inline constexpr std::size_t min_hugepages_1g_fp8 =
    model::divide_up(model::ple_host_bytes_fp8, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);

static_assert(min_hugepages_1g_bf16 == 43, "BF16 PLE + embed + staging requires at least 43 x 1 GiB hugepages");
static_assert(min_hugepages_1g_fp8 == 23, "FP8 PLE + embed + staging requires at least 23 x 1 GiB hugepages");

/** Whether the per-card KV pool accommodates the full native 1,048,576-token Qwen4 context window. */
export enum class ContextFit : std::uint8_t {
	Fits1M,
	Below1M,
};

/** Host-RAM PLE table storage precision selected by the weight tier. */
export enum class PleFormat : std::uint8_t {
	Bf16,
	Fp8E4m3,
};

/** One expected baked directory signature inside a single-card `"QW4I"` image. */
export struct ExpectedCardEntry {
	std::uint64_t name_hash;
	bake::TensorKind kind;

	[[nodiscard]] constexpr auto operator==(ExpectedCardEntry const&) const -> bool = default;
};

/** Complete TP2 shard plan, per-card VRAM budget, 1M-context fit verdict, and host PLE sizing. */
export struct PlanReport {
	PlanOptions options;
	bake::DraftInclusion drafts;
	std::size_t checkpoint_tensors;
	std::size_t host_pinned_tensors;
	std::size_t card_source_tensors;
	std::size_t card_baked_entries;
	std::size_t replicated_tensors;
	std::size_t split_rows_tensors;
	std::size_t split_cols_tensors;
	std::size_t split_gdn_qkv_tensors;
	model::VramBudget vram;
	ContextFit context_fit;
	PleFormat ple_format;
	std::size_t ple_host_bytes;
	std::size_t embed_host_bytes;
	std::size_t ple_exact_1gib_pages;
	std::size_t min_1gib_hugepages;
};

[[nodiscard]] constexpr auto to_model_tier(bake::WeightTier tier) -> model::WeightTier {
	switch (tier) {
	case bake::WeightTier::TierA_NvFp4:
		return model::WeightTier::TierA_NvFp4;
	case bake::WeightTier::TierB_OfficialFp8:
		return model::WeightTier::TierB_OfficialFp8;
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto to_model_dense(bake::DenseFormat dense) -> model::DenseFormat {
	switch (dense) {
	case bake::DenseFormat::Int8PerChan:
		return model::DenseFormat::Int8PerChan;
	case bake::DenseFormat::Bf16:
		return model::DenseFormat::Bf16;
	}
	std::unreachable();
}

[[nodiscard]] consteval auto build_vram_budget_table() -> std::array<model::VramBudget, 16> {
	auto constexpr tiers = std::array{model::WeightTier::TierA_NvFp4, model::WeightTier::TierB_OfficialFp8};
	auto constexpr denses = std::array{model::DenseFormat::Int8PerChan, model::DenseFormat::Bf16};
	auto constexpr kvs = std::array{model::KvFormat::Bf16, model::KvFormat::Fp8E4m3};
	auto constexpr mtps = std::array{model::MtpMode::Included, model::MtpMode::Omitted};
	auto table = std::array<model::VramBudget, 16>{};
	auto idx = std::size_t{0};
	for (auto const tier : tiers) {
		for (auto const dense : denses) {
			for (auto const kv : kvs) {
				for (auto const mtp : mtps) {
					table.at(idx++) = model::vram_budget(model::VramConfig{
					    .weight_tier = tier,
					    .dense_format = dense,
					    .kv_format = kv,
					    .gdn_state_format = model::GdnStateFormat::Fp32,
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
				}
			}
		}
	}
	return table;
}

inline constexpr std::array<model::VramBudget, 16> compiled_vram_table = build_vram_budget_table();

/** Dispatches runtime CLI precision enums to the exact `consteval` `engine::model::vram_budget` table. */
export [[nodiscard]] constexpr auto lookup_vram_budget(model::WeightTier tier, model::DenseFormat dense, model::KvFormat kv,
                                                       model::MtpMode mtp) -> model::VramBudget {
	auto const index = (std::size_t{tier == model::WeightTier::TierB_OfficialFp8 ? 1U : 0U} << 3U) |
	                   (std::size_t{dense == model::DenseFormat::Bf16 ? 1U : 0U} << 2U) |
	                   (std::size_t{kv == model::KvFormat::Fp8E4m3 ? 1U : 0U} << 1U) |
	                   std::size_t{mtp == model::MtpMode::Omitted ? 1U : 0U};
	return compiled_vram_table.at(index);
}

/** Computes the canonical list of `(name_hash, TensorKind)` entries written into one card's `"QW4I"` image. */
export [[nodiscard]] auto expected_card_entries(bake::WeightTier tier, bake::DenseFormat dense, bake::DraftInclusion drafts)
    -> std::vector<ExpectedCardEntry> {
	auto const inventory = bake::expected_inventory(tier, dense, drafts);
	auto out = std::vector<ExpectedCardEntry>{};
	out.reserve(inventory.size() + 512);
	for (auto const& spec : inventory) {
		if (spec.placement == bake::Placement::HostPinned || spec.placement == bake::Placement::Excluded) {
			continue;
		}
		if (spec.target_kind == bake::TensorKind::Int8PerChan) {
			out.push_back(ExpectedCardEntry{.name_hash = bake::hash_tensor_name(spec.name), .kind = bake::TensorKind::Int8PerChan});
			out.push_back(ExpectedCardEntry{
			    .name_hash = bake::hash_tensor_name(std::format("{}.row_scales", spec.name)),
			    .kind = bake::TensorKind::Fp32Raw,
			});
		} else if (spec.target_kind == bake::TensorKind::LmHeadPlaneHi4) {
			out.push_back(ExpectedCardEntry{
			    .name_hash = bake::hash_tensor_name(std::format("{}.hi4", spec.name)),
			    .kind = bake::TensorKind::LmHeadPlaneHi4,
			});
			out.push_back(ExpectedCardEntry{
			    .name_hash = bake::hash_tensor_name(std::format("{}.mid4", spec.name)),
			    .kind = bake::TensorKind::LmHeadPlaneMid4,
			});
			out.push_back(ExpectedCardEntry{
			    .name_hash = bake::hash_tensor_name(std::format("{}.lo8", spec.name)),
			    .kind = bake::TensorKind::LmHeadPlaneLo8,
			});
			out.push_back(ExpectedCardEntry{
			    .name_hash = bake::hash_tensor_name(std::format("{}.meta", spec.name)),
			    .kind = bake::TensorKind::LmHeadMeta,
			});
		} else {
			out.push_back(ExpectedCardEntry{.name_hash = bake::hash_tensor_name(spec.name), .kind = spec.target_kind});
		}
	}
	return out;
}

/** Computes the complete offline TP2 shard plan and VRAM/host-RAM report with zero checkpoint I/O. */
export [[nodiscard]] auto build_plan(PlanOptions const& options) -> core::Result<PlanReport, Error> {
	auto const drafts = resolve_draft_inclusion(options.mtp, options.dflash2);
	if (!drafts) {
		return std::unexpected(drafts.error());
	}
	auto const inventory = bake::expected_inventory(options.tier, options.dense, *drafts);
	core::invariant(inventory.size() == bake::expected_tensor_count(options.tier, *drafts));

	auto host_pinned = std::size_t{0};
	auto replicated = std::size_t{0};
	auto split_rows = std::size_t{0};
	auto split_cols = std::size_t{0};
	auto split_gdn_qkv = std::size_t{0};
	auto baked_entries = std::size_t{0};

	for (auto const& spec : inventory) {
		switch (spec.placement) {
		case bake::Placement::HostPinned:
			++host_pinned;
			break;
		case bake::Placement::Replicated:
			++replicated;
			break;
		case bake::Placement::SplitRows:
			++split_rows;
			break;
		case bake::Placement::SplitCols:
			++split_cols;
			break;
		case bake::Placement::SplitGdnQkv:
			++split_gdn_qkv;
			break;
		case bake::Placement::Excluded:
			break;
		}
		if (spec.placement != bake::Placement::HostPinned && spec.placement != bake::Placement::Excluded) {
			if (spec.target_kind == bake::TensorKind::Int8PerChan) {
				baked_entries += 2;
			} else if (spec.target_kind == bake::TensorKind::LmHeadPlaneHi4) {
				baked_entries += 4;
			} else {
				baked_entries += 1;
			}
		}
	}

	auto const budget = lookup_vram_budget(to_model_tier(options.tier), to_model_dense(options.dense), options.kv, options.mtp);
	auto const fit = budget.max_kv_tokens >= model::max_positions ? ContextFit::Fits1M : ContextFit::Below1M;
	auto const ple_fmt = options.tier == bake::WeightTier::TierB_OfficialFp8 ? PleFormat::Fp8E4m3 : PleFormat::Bf16;
	auto const ple_bytes = ple_fmt == PleFormat::Bf16 ? model::ple_host_bytes_bf16 : model::ple_host_bytes_fp8;
	auto const ple_exact_pages = model::divide_up(ple_bytes, hugepage::page_bytes_1gib);
	auto const min_pages = ple_fmt == PleFormat::Bf16 ? min_hugepages_1g_bf16 : min_hugepages_1g_fp8;

	return PlanReport{
	    .options = options,
	    .drafts = *drafts,
	    .checkpoint_tensors = inventory.size(),
	    .host_pinned_tensors = host_pinned,
	    .card_source_tensors = inventory.size() - host_pinned,
	    .card_baked_entries = baked_entries,
	    .replicated_tensors = replicated,
	    .split_rows_tensors = split_rows,
	    .split_cols_tensors = split_cols,
	    .split_gdn_qkv_tensors = split_gdn_qkv,
	    .vram = budget,
	    .context_fit = fit,
	    .ple_format = ple_fmt,
	    .ple_host_bytes = ple_bytes,
	    .embed_host_bytes = model::embed_host_bytes,
	    .ple_exact_1gib_pages = ple_exact_pages,
	    .min_1gib_hugepages = min_pages,
	};
}

[[nodiscard]] constexpr auto tier_label(bake::WeightTier tier) -> std::string_view {
	switch (tier) {
	case bake::WeightTier::TierA_NvFp4:
		return "Tier A (NVFP4 E2M1 g16 routed experts)";
	case bake::WeightTier::TierB_OfficialFp8:
		return "Tier B (Official FP8 E4M3 128x128 routed experts)";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto dense_label(bake::DenseFormat dense) -> std::string_view {
	switch (dense) {
	case bake::DenseFormat::Int8PerChan:
		return "INT8 per-channel W8A16";
	case bake::DenseFormat::Bf16:
		return "BF16";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto kv_label(model::KvFormat kv) -> std::string_view {
	switch (kv) {
	case model::KvFormat::Bf16:
		return "Lossless BF16 (10 KiB/tok/card)";
	case model::KvFormat::Fp8E4m3:
		return "5-op Software FP8 E4M3 (5 KiB/tok/card)";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto draft_label(bake::DraftInclusion drafts) -> std::string_view {
	switch (drafts) {
	case bake::DraftInclusion::CoreOnly:
		return "core-only (mtp=omitted, dflash2=omitted)";
	case bake::DraftInclusion::WithMtp:
		return "with-mtp (mtp=included, dflash2=omitted)";
	case bake::DraftInclusion::WithMtpAndDflash2:
		return "with-mtp+dflash2 (mtp=included, dflash2=included)";
	}
	std::unreachable();
}

[[nodiscard]] auto format_gib(std::size_t bytes) -> std::string {
	auto const gib = static_cast<double>(bytes) / static_cast<double>(hugepage::page_bytes_1gib);
	return std::format("{:.2f} GiB", gib);
}

[[nodiscard]] auto format_mib(std::size_t bytes) -> std::string {
	auto constexpr mib_bytes = std::size_t{1} << 20U;
	auto const mib = static_cast<double>(bytes) / static_cast<double>(mib_bytes);
	return std::format("{:.2f} MiB", mib);
}

/** Formats a `PlanReport` as an operator-facing TP2 shard & memory breakdown table. */
export [[nodiscard]] auto format_plan_report(PlanReport const& report) -> std::string {
	auto const weights_total =
	    report.vram.routed_experts + report.vram.dense_body + report.vram.lm_head + report.vram.dflash2;
	auto const kv_pool_bytes = model::allocated(report.vram.pool_blocks * report.vram.kv_block_bytes);
	auto const fit_text = report.context_fit == ContextFit::Fits1M ? "PASS (fits full 1,048,576 tokens)"
	                                                               : "BELOW 1M (partial context window)";
	auto const ple_kind = report.ple_format == PleFormat::Bf16 ? "BF16" : "FP8 E4M3";
	auto const dflash2_note =
	    report.options.dflash2 == Dflash2Mode::Omitted ? " [omitted from image; VRAM slot reserved by model::vram_budget]" : "";

	return std::format(
	    "hadal-bake TP2 Shard & Memory Plan — Qwen4-35B-A3B (2x RTX 3090 sm_86, NVLink4)\n"
	    "================================================================================\n"
	    "Configuration:\n"
	    "  Weight Tier:        {}\n"
	    "  Dense Projections:  {}\n"
	    "  QSA KV Cache:       {}\n"
	    "  Draft Inclusion:    {}\n"
	    "\n"
	    "TP2 Checkpoint Inventory (from engine.bake::expected_inventory):\n"
	    "  Total Checkpoint:   {} tensors\n"
	    "  Host-Pinned RAM:    {} tensors (embed_tokens + Layer-2 PLE table)\n"
	    "  Per-Card Source:    {} tensors (replicated={}, split_rows={}, split_cols={}, split_gdn_qkv={})\n"
	    "  Per-Card QW4I:      {} baked entries (128 B aligned, SHA-256 verified)\n"
	    "\n"
	    "Per-Card VRAM Breakdown (24.00 GiB physical / 2 MiB VMM pages, {} live slots):\n"
	    "  Weights Total:      {:>10}  (experts={}, dense={}, lm_head={}, dflash2={}{})\n"
	    "  Slot State:         {:>10}  (FP32 GDN + conv1d + PLE conv + DFlash2 ring + replay)\n"
	    "  Workspace:          {:>10}  (derived max of qwen4_mega & qwen4_prefill M_max={})\n"
	    "  Driver Reserve:     {:>10}  (cudaLimitStackSize=0)\n"
	    "  Fixed VRAM / Card:  {:>10}\n"
	    "  KV Pool / Card:     {:>10}  ({} blocks x {} tok/blk = {} max tokens; {} B/tok KV + {} B/tok idx)\n"
	    "  Full 1M KV+Idx:     {:>10}  (per card)\n"
	    "  Headroom @ 1M:      {:>10}  (per card)\n"
	    "  1M Context Fit:     {}\n"
	    "  Prefix Snapshots:   {} parked 4-state slots ({} blocks/snapshot)\n"
	    "\n"
	    "Host NUMA Node-0 RAM & 1 GiB Hugepage Requirements:\n"
	    "  PLE Table ({}):   {:>10}  ({} bytes; {} exact 1 GiB pages)\n"
	    "  embed_tokens (BF16):{:>10}  ({} bytes)\n"
	    "  1 GiB Page Floor:   {} x 1 GiB hugepages (BF16 floor={}, FP8 floor={}; matches setup_host.sh)\n",
	    tier_label(report.options.tier), dense_label(report.options.dense), kv_label(report.options.kv), draft_label(report.drafts),
	    report.checkpoint_tensors, report.host_pinned_tensors, report.card_source_tensors, report.replicated_tensors,
	    report.split_rows_tensors, report.split_cols_tensors, report.split_gdn_qkv_tensors, report.card_baked_entries, model::slots,
	    format_gib(weights_total), format_gib(report.vram.routed_experts), format_gib(report.vram.dense_body),
	    format_mib(report.vram.lm_head), format_mib(report.vram.dflash2), dflash2_note, format_mib(report.vram.slot_state),
	    format_mib(report.vram.workspace), model::prefill_max_chunk_tokens, format_mib(report.vram.driver_reserve),
	    format_gib(report.vram.fixed_total), format_gib(kv_pool_bytes), report.vram.pool_blocks, model::kv_block_tokens,
	    report.vram.max_kv_tokens, report.vram.kv_bytes_per_token, report.vram.indexer_bytes_per_token,
	    format_gib(report.vram.full_context_bytes), format_gib(report.vram.headroom_at_1m), fit_text, report.vram.snapshot_capacity,
	    report.vram.snapshot_blocks, ple_kind, format_gib(report.ple_host_bytes), report.ple_host_bytes, report.ple_exact_1gib_pages,
	    format_gib(report.embed_host_bytes), report.embed_host_bytes, report.min_1gib_hugepages, min_hugepages_1g_bf16,
	    min_hugepages_1g_fp8);
}

}
