// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:budget;

import std;
import engine.cli;
import engine.hugepage;
import engine.json;
import engine.model;

namespace engine::tune_app {

// @limitKind published; SI decimal GB divisor matching `linux/tune/setup_host.sh` conservative 1 GiB hugepage floors
export inline constexpr std::size_t decimal_gb_bytes = 1'000'000'000;
export inline constexpr std::size_t min_hugepages_1g_bf16 =
    model::divide_up(model::ple_host_bytes_bf16, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);
export inline constexpr std::size_t min_hugepages_1g_fp8 =
    model::divide_up(model::ple_host_bytes_fp8, decimal_gb_bytes) + model::divide_up(model::embed_host_bytes, decimal_gb_bytes);
static_assert(min_hugepages_1g_bf16 == 43 && min_hugepages_1g_fp8 == 23);

export enum class ContextVerdict : std::uint8_t { Fits1M, Below1M };

export struct TierBudgetProfile {
	std::string_view id;
	std::string_view label;
	model::VramBudget vram;
	ContextVerdict context_1m;
	std::size_t ple_host_bytes;
	std::size_t min_1gib_hugepages;
};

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
	return {.id = id, .label = label, .vram = vram,
	        .context_1m = vram.max_kv_tokens >= model::max_positions ? ContextVerdict::Fits1M : ContextVerdict::Below1M,
	        .ple_host_bytes = ple_bytes, .min_1gib_hugepages = min_pages};
}

export [[nodiscard]] consteval auto build_budget_report() -> BudgetReport {
	return {
	    .cards = model::cards, .sms_per_card = model::sm86_sms, .card_memory_bytes = model::card_memory_bytes,
	    .vmm_granularity_bytes = model::allocation_granularity, .slots = model::slots, .max_positions = model::max_positions,
	    .workspace_bytes = model::workspace_bytes, .driver_reserve_bytes = model::driver_reserve_bytes,
	    .kv_block_tokens = model::kv_block_tokens, .kv_table_blocks = model::kv_table_blocks,
	    .ple_host_bytes_bf16 = model::ple_host_bytes_bf16, .ple_host_bytes_fp8 = model::ple_host_bytes_fp8,
	    .embed_host_bytes = model::embed_host_bytes, .min_1gib_hugepages_bf16 = min_hugepages_1g_bf16,
	    .min_1gib_hugepages_fp8 = min_hugepages_1g_fp8,
	    .exact_1gib_pages_ple_bf16 = model::divide_up(model::ple_host_bytes_bf16, hugepage::page_bytes_1gib),
	    .exact_1gib_pages_ple_fp8 = model::divide_up(model::ple_host_bytes_fp8, hugepage::page_bytes_1gib),
	    .profiles = {{
	        make_profile("tier_a_bf16_kv", "Tier A (NVFP4 + INT8 dense + BF16 KV + MTP)", model::tier_a_budget, model::ple_host_bytes_bf16, min_hugepages_1g_bf16),
	        make_profile("tier_a_bf16_dense", "Tier A (NVFP4 + BF16 dense + BF16 KV + MTP)", model::tier_a_bf16_dense_budget, model::ple_host_bytes_bf16, min_hugepages_1g_bf16),
	        make_profile("tier_b_fp8_kv", "Tier B (Official FP8 + INT8 dense + FP8 KV + MTP)", model::tier_b_fp8_kv_budget, model::ple_host_bytes_fp8, min_hugepages_1g_fp8),
	        make_profile("tier_b_fp8_kv_no_mtp", "Tier B (Official FP8 + INT8 dense + FP8 KV, no MTP)", model::tier_b_no_mtp_budget, model::ple_host_bytes_fp8, min_hugepages_1g_fp8),
	        make_profile("tier_b_bf16_kv", "Tier B (Official FP8 + INT8 dense + BF16 KV + MTP)", model::tier_b_bf16_kv_budget, model::ple_host_bytes_fp8, min_hugepages_1g_fp8),
	    }},
	};
}

export inline constexpr BudgetReport compiled_budget = build_budget_report();
static_assert(compiled_budget.workspace_bytes == model::allocated(model::Count{442} * 1024 * 1024));

export [[nodiscard]] auto format_budget_text(BudgetReport const& r) -> std::string {
	auto out = std::format(
	    "hadal-tune Hardware & Memory Budget — Qwen4-35B-A3B (2x RTX 3090 sm_86, NVLink4)\n"
	    "================================================================================\n"
	    "Target Machine Contract (from engine.model):\n"
	    "  GPUs:                {} x RTX 3090 ({} SMs/card, {} VRAM/card, {} VMM pages)\n"
	    "  Live Slots:          {} concurrent sequences\n"
	    "  Native Context:      {} tokens ({} blocks x {} tok/block)\n"
	    "  Workspace / Card:    {} ({} bytes)\n"
	    "  Driver Reserve:      {} (cudaLimitStackSize=0)\n\n"
	    "Host NUMA Node-0 RAM & 1 GiB Hugepage Sizing:\n"
	    "  PLE Table (BF16):    {} ({} bytes; {} exact 1 GiB pages; floor={} x 1 GiB)\n"
	    "  PLE Table (FP8):     {} ({} bytes; {} exact 1 GiB pages; floor={} x 1 GiB)\n"
	    "  embed_tokens (BF16): {} ({} bytes)\n"
	    "  NUMA Node-0 Minimum: {} GiB reserved for BF16 PLE / {} GiB reserved for FP8 PLE\n\n"
	    "Per-Card VRAM Tier Comparison:\n"
	    "  {:<52} {:>10} {:>10} {:>10} {:>10} {:>7}\n"
	    "  {:-<52} {:-<10} {:-<10} {:-<10} {:-<10} {:-<7}\n",
	    r.cards, r.sms_per_card, cli::format_gib(r.card_memory_bytes), cli::format_mib(r.vmm_granularity_bytes), r.slots, r.max_positions,
	    r.kv_table_blocks, r.kv_block_tokens, cli::format_mib(r.workspace_bytes), r.workspace_bytes, cli::format_mib(r.driver_reserve_bytes),
	    cli::format_gib(r.ple_host_bytes_bf16), r.ple_host_bytes_bf16, r.exact_1gib_pages_ple_bf16, r.min_1gib_hugepages_bf16,
	    cli::format_gib(r.ple_host_bytes_fp8), r.ple_host_bytes_fp8, r.exact_1gib_pages_ple_fp8, r.min_1gib_hugepages_fp8,
	    cli::format_gib(r.embed_host_bytes), r.embed_host_bytes, r.min_1gib_hugepages_bf16, r.min_1gib_hugepages_fp8, "Tier Profile",
	    "Fixed", "Free KV", "Max KV", "1M Headrm", "1M Fit", "", "", "", "", "", "");
	for (auto const& p : r.profiles) {
		out.append(std::format("  {:<52} {:>10} {:>10} {:>10} {:>10} {:>7}\n", p.label, cli::format_gib(p.vram.fixed_total),
		                       cli::format_gib(p.vram.free_for_kv), p.vram.max_kv_tokens, cli::format_gib(p.vram.headroom_at_1m),
		                       p.context_1m == ContextVerdict::Fits1M ? "PASS" : "NO"));
	}
	return out;
}

export [[nodiscard]] auto format_budget_json(BudgetReport const& r) -> std::string {
	return json::encode([&](auto& sink) {
		json::write_object(sink, [&](auto& root) {
			root.string("model", "Qwen4-35B-A3B");
			root.integer("cards", r.cards); root.integer("sms_per_card", r.sms_per_card);
			root.integer("card_memory_bytes", r.card_memory_bytes); root.integer("vmm_granularity_bytes", r.vmm_granularity_bytes);
			root.integer("slots", r.slots); root.integer("max_positions", r.max_positions);
			root.integer("workspace_bytes", r.workspace_bytes); root.integer("driver_reserve_bytes", r.driver_reserve_bytes);
			root.integer("kv_block_tokens", r.kv_block_tokens); root.integer("kv_table_blocks", r.kv_table_blocks);
			root.object("host_numa_node0", [&](auto& h) {
				h.integer("ple_host_bytes_bf16", r.ple_host_bytes_bf16); h.integer("ple_host_bytes_fp8", r.ple_host_bytes_fp8);
				h.integer("embed_host_bytes", r.embed_host_bytes); h.integer("min_1gib_hugepages_bf16", r.min_1gib_hugepages_bf16);
				h.integer("min_1gib_hugepages_fp8", r.min_1gib_hugepages_fp8);
				h.integer("exact_1gib_pages_ple_bf16", r.exact_1gib_pages_ple_bf16);
				h.integer("exact_1gib_pages_ple_fp8", r.exact_1gib_pages_ple_fp8);
			});
			root.array("tiers", [&](auto& arr) {
				for (auto const& p : r.profiles) {
					arr.object([&](auto& o) {
						o.string("id", p.id); o.string("label", p.label);
						o.integer("routed_experts_bytes", p.vram.routed_experts); o.integer("dense_body_bytes", p.vram.dense_body);
						o.integer("lm_head_bytes", p.vram.lm_head); o.integer("dflash2_bytes", p.vram.dflash2);
						o.integer("slot_state_bytes", p.vram.slot_state); o.integer("workspace_bytes", p.vram.workspace);
						o.integer("driver_reserve_bytes", p.vram.driver_reserve); o.integer("fixed_total_bytes", p.vram.fixed_total);
						o.integer("free_for_kv_bytes", p.vram.free_for_kv); o.integer("kv_bytes_per_token", p.vram.kv_bytes_per_token);
						o.integer("indexer_bytes_per_token", p.vram.indexer_bytes_per_token); o.integer("pool_blocks", p.vram.pool_blocks);
						o.integer("max_kv_tokens", p.vram.max_kv_tokens); o.integer("full_context_bytes", p.vram.full_context_bytes);
						o.integer("headroom_at_1m_bytes", p.vram.headroom_at_1m); o.boolean("fits_1m_context", p.context_1m == ContextVerdict::Fits1M);
						o.integer("snapshot_capacity", p.vram.snapshot_capacity); o.integer("ple_host_bytes", p.ple_host_bytes);
						o.integer("min_1gib_hugepages", p.min_1gib_hugepages);
					});
				}
			});
		});
	});
}

}
