// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:budget;

import std;
import engine.hugepage;
import engine.json;
import engine.model;

namespace engine::tune_app {

/**
 * SI decimal gigabyte divisor matching `linux/tune/setup_host.sh` conservative 1 GiB hugepage floors.
 * @limitKind published
 * @owner apps/hadal-tune/budget.cc
 * @unit bytes per GB
 * @scope conservative 1 GiB hugepage reservation sizing for host PLE + embedding + staging rings
 * @source SI decimal gigabyte definition (10^9 B < 2^30 B)
 */
export inline constexpr std::size_t decimal_gb_bytes = 1'000'000'000;

/** Minimum 1 GiB hugepages for lossless BF16 PLE + BF16 embed_tokens + staging rings (`41 + 2 = 43`). */
export inline constexpr std::size_t min_hugepages_1g_bf16 =
    model::divide_up(model::ple_host_bytes_bf16, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);

/** Minimum 1 GiB hugepages for Official FP8 PLE + BF16 embed_tokens + staging rings (`21 + 2 = 23`). */
export inline constexpr std::size_t min_hugepages_1g_fp8 =
    model::divide_up(model::ple_host_bytes_fp8, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);

static_assert(min_hugepages_1g_bf16 == 43, "BF16 PLE hugepage floor is 43 x 1 GiB");
static_assert(min_hugepages_1g_fp8 == 23, "FP8 PLE hugepage floor is 23 x 1 GiB");

/** Whether a compile-time precision tier fits the full native 1,048,576-token context window on 2x 24 GiB. */
export enum class ContextVerdict : std::uint8_t {
	Fits1M,
	Below1M,
};

/** One named compile-time VRAM/host-RAM tier profile derived from `engine.model`. */
export struct TierBudgetProfile {
	std::string_view id;
	std::string_view label;
	model::VramBudget vram;
	ContextVerdict context_1m;
	std::size_t ple_host_bytes;
	std::size_t min_1gib_hugepages;
};

/** Complete compile-time hardware and memory budget snapshot derived solely from `engine.model`. */
export struct BudgetReport {
	std::size_t cards;
	std::size_t sms_per_card;
	std::size_t card_memory_bytes;
	std::size_t vmm_granularity_bytes;
	std::size_t slots;
	std::size_t max_positions;
	std::size_t workspace_bytes;
	std::size_t driver_reserve_bytes;
	std::size_t kv_block_tokens;
	std::size_t kv_table_blocks;
	std::size_t ple_host_bytes_bf16;
	std::size_t ple_host_bytes_fp8;
	std::size_t embed_host_bytes;
	std::size_t min_1gib_hugepages_bf16;
	std::size_t min_1gib_hugepages_fp8;
	std::size_t exact_1gib_pages_ple_bf16;
	std::size_t exact_1gib_pages_ple_fp8;
	std::array<TierBudgetProfile, 5> profiles;
};

[[nodiscard]] consteval auto make_profile(std::string_view id, std::string_view label, model::VramBudget const& vram,
                                          std::size_t ple_bytes, std::size_t min_pages) -> TierBudgetProfile {
	return TierBudgetProfile{
	    .id = id,
	    .label = label,
	    .vram = vram,
	    .context_1m = vram.max_kv_tokens >= model::max_positions ? ContextVerdict::Fits1M : ContextVerdict::Below1M,
	    .ple_host_bytes = ple_bytes,
	    .min_1gib_hugepages = min_pages,
	};
}

/** Exact compile-time Qwen4-35B-A3B hardware and memory budget derived from `engine.model`. */
export [[nodiscard]] consteval auto build_budget_report() -> BudgetReport {
	return BudgetReport{
	    .cards = model::cards,
	    .sms_per_card = model::sm86_sms,
	    .card_memory_bytes = model::card_memory_bytes,
	    .vmm_granularity_bytes = model::allocation_granularity,
	    .slots = model::slots,
	    .max_positions = model::max_positions,
	    .workspace_bytes = model::workspace_bytes,
	    .driver_reserve_bytes = model::driver_reserve_bytes,
	    .kv_block_tokens = model::kv_block_tokens,
	    .kv_table_blocks = model::kv_table_blocks,
	    .ple_host_bytes_bf16 = model::ple_host_bytes_bf16,
	    .ple_host_bytes_fp8 = model::ple_host_bytes_fp8,
	    .embed_host_bytes = model::embed_host_bytes,
	    .min_1gib_hugepages_bf16 = min_hugepages_1g_bf16,
	    .min_1gib_hugepages_fp8 = min_hugepages_1g_fp8,
	    .exact_1gib_pages_ple_bf16 = model::divide_up(model::ple_host_bytes_bf16, hugepage::page_bytes_1gib),
	    .exact_1gib_pages_ple_fp8 = model::divide_up(model::ple_host_bytes_fp8, hugepage::page_bytes_1gib),
	    .profiles =
	        {
	            make_profile("tier_a_bf16_kv", "Tier A (NVFP4 + INT8 dense + BF16 KV + MTP)", model::tier_a_budget,
	                         model::ple_host_bytes_bf16, min_hugepages_1g_bf16),
	            make_profile("tier_a_bf16_dense", "Tier A (NVFP4 + BF16 dense + BF16 KV + MTP)", model::tier_a_bf16_dense_budget,
	                         model::ple_host_bytes_bf16, min_hugepages_1g_bf16),
	            make_profile("tier_b_fp8_kv", "Tier B (Official FP8 + INT8 dense + FP8 KV + MTP)", model::tier_b_fp8_kv_budget,
	                         model::ple_host_bytes_fp8, min_hugepages_1g_fp8),
	            make_profile("tier_b_fp8_kv_no_mtp", "Tier B (Official FP8 + INT8 dense + FP8 KV, no MTP)", model::tier_b_no_mtp_budget,
	                         model::ple_host_bytes_fp8, min_hugepages_1g_fp8),
	            make_profile("tier_b_bf16_kv", "Tier B (Official FP8 + INT8 dense + BF16 KV + MTP)", model::tier_b_bf16_kv_budget,
	                         model::ple_host_bytes_fp8, min_hugepages_1g_fp8),
	        },
	};
}

export inline constexpr BudgetReport compiled_budget = build_budget_report();

static_assert(compiled_budget.workspace_bytes == model::allocated(model::Count{442} * 1024 * 1024),
              "per-card workspace budget is exactly 442 MiB");

[[nodiscard]] auto gib_text(std::size_t bytes) -> std::string {
	return std::format("{:.2f} GiB", static_cast<double>(bytes) / static_cast<double>(hugepage::page_bytes_1gib));
}

[[nodiscard]] auto mib_text(std::size_t bytes) -> std::string {
	auto constexpr mib = std::size_t{1} << 20U;
	return std::format("{:.2f} MiB", static_cast<double>(bytes) / static_cast<double>(mib));
}

/** Formats the compile-time hardware & VRAM budget table as human-readable text. */
export [[nodiscard]] auto format_budget_text(BudgetReport const& report) -> std::string {
	auto out = std::format(
	    "hadal-tune Hardware & Memory Budget — Qwen4-35B-A3B (2x RTX 3090 sm_86, NVLink4)\n"
	    "================================================================================\n"
	    "Target Machine Contract (from engine.model):\n"
	    "  GPUs:                {} x RTX 3090 ({} SMs/card, {} VRAM/card, {} VMM pages)\n"
	    "  Live Slots:          {} concurrent sequences\n"
	    "  Native Context:      {} tokens ({} blocks x {} tok/block)\n"
	    "  Workspace / Card:    {} ({} bytes)\n"
	    "  Driver Reserve:      {} (cudaLimitStackSize=0)\n"
	    "\n"
	    "Host NUMA Node-0 RAM & 1 GiB Hugepage Sizing:\n"
	    "  PLE Table (BF16):    {} ({} bytes; {} exact 1 GiB pages; floor={} x 1 GiB)\n"
	    "  PLE Table (FP8):     {} ({} bytes; {} exact 1 GiB pages; floor={} x 1 GiB)\n"
	    "  embed_tokens (BF16): {} ({} bytes)\n"
	    "  NUMA Node-0 Minimum: {} GiB reserved for BF16 PLE / {} GiB reserved for FP8 PLE\n"
	    "\n"
	    "Per-Card VRAM Tier Comparison:\n"
	    "  {:<52} {:>10} {:>10} {:>10} {:>10} {:>7}\n"
	    "  {:-<52} {:-<10} {:-<10} {:-<10} {:-<10} {:-<7}\n",
	    report.cards, report.sms_per_card, gib_text(report.card_memory_bytes), mib_text(report.vmm_granularity_bytes), report.slots,
	    report.max_positions, report.kv_table_blocks, report.kv_block_tokens, mib_text(report.workspace_bytes), report.workspace_bytes,
	    mib_text(report.driver_reserve_bytes), gib_text(report.ple_host_bytes_bf16), report.ple_host_bytes_bf16,
	    report.exact_1gib_pages_ple_bf16, report.min_1gib_hugepages_bf16, gib_text(report.ple_host_bytes_fp8), report.ple_host_bytes_fp8,
	    report.exact_1gib_pages_ple_fp8, report.min_1gib_hugepages_fp8, gib_text(report.embed_host_bytes), report.embed_host_bytes,
	    report.min_1gib_hugepages_bf16, report.min_1gib_hugepages_fp8, "Tier Profile", "Fixed", "Free KV", "Max KV", "1M Headrm", "1M Fit",
	    "", "", "", "", "", "");

	for (auto const& profile : report.profiles) {
		auto const fit = profile.context_1m == ContextVerdict::Fits1M ? "PASS" : "NO";
		out.append(std::format("  {:<52} {:>10} {:>10} {:>10} {:>10} {:>7}\n", profile.label, gib_text(profile.vram.fixed_total),
		                       gib_text(profile.vram.free_for_kv), profile.vram.max_kv_tokens, gib_text(profile.vram.headroom_at_1m),
		                       fit));
	}
	return out;
}

/** Encodes the compile-time hardware & VRAM budget report as strict JSON via `engine.json`. */
export [[nodiscard]] auto format_budget_json(BudgetReport const& report) -> std::string {
	return json::encode([&](auto& sink) {
		json::write_object(sink, [&](auto& root) {
			root.string("model", "Qwen4-35B-A3B");
			root.integer("cards", report.cards);
			root.integer("sms_per_card", report.sms_per_card);
			root.integer("card_memory_bytes", report.card_memory_bytes);
			root.integer("vmm_granularity_bytes", report.vmm_granularity_bytes);
			root.integer("slots", report.slots);
			root.integer("max_positions", report.max_positions);
			root.integer("workspace_bytes", report.workspace_bytes);
			root.integer("driver_reserve_bytes", report.driver_reserve_bytes);
			root.integer("kv_block_tokens", report.kv_block_tokens);
			root.integer("kv_table_blocks", report.kv_table_blocks);
			root.object("host_numa_node0", [&](auto& host) {
				host.integer("ple_host_bytes_bf16", report.ple_host_bytes_bf16);
				host.integer("ple_host_bytes_fp8", report.ple_host_bytes_fp8);
				host.integer("embed_host_bytes", report.embed_host_bytes);
				host.integer("min_1gib_hugepages_bf16", report.min_1gib_hugepages_bf16);
				host.integer("min_1gib_hugepages_fp8", report.min_1gib_hugepages_fp8);
				host.integer("exact_1gib_pages_ple_bf16", report.exact_1gib_pages_ple_bf16);
				host.integer("exact_1gib_pages_ple_fp8", report.exact_1gib_pages_ple_fp8);
			});
			root.array("tiers", [&](auto& arr) {
				for (auto const& profile : report.profiles) {
					arr.object([&](auto& item) {
						item.string("id", profile.id);
						item.string("label", profile.label);
						item.integer("routed_experts_bytes", profile.vram.routed_experts);
						item.integer("dense_body_bytes", profile.vram.dense_body);
						item.integer("lm_head_bytes", profile.vram.lm_head);
						item.integer("dflash2_bytes", profile.vram.dflash2);
						item.integer("slot_state_bytes", profile.vram.slot_state);
						item.integer("workspace_bytes", profile.vram.workspace);
						item.integer("driver_reserve_bytes", profile.vram.driver_reserve);
						item.integer("fixed_total_bytes", profile.vram.fixed_total);
						item.integer("free_for_kv_bytes", profile.vram.free_for_kv);
						item.integer("kv_bytes_per_token", profile.vram.kv_bytes_per_token);
						item.integer("indexer_bytes_per_token", profile.vram.indexer_bytes_per_token);
						item.integer("pool_blocks", profile.vram.pool_blocks);
						item.integer("max_kv_tokens", profile.vram.max_kv_tokens);
						item.integer("full_context_bytes", profile.vram.full_context_bytes);
						item.integer("headroom_at_1m_bytes", profile.vram.headroom_at_1m);
						item.boolean("fits_1m_context", profile.context_1m == ContextVerdict::Fits1M);
						item.integer("snapshot_capacity", profile.vram.snapshot_capacity);
						item.integer("ple_host_bytes", profile.ple_host_bytes);
						item.integer("min_1gib_hugepages", profile.min_1gib_hugepages);
					});
				}
			});
		});
	});
}

}
