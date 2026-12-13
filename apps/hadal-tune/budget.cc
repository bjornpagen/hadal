// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:budget;

import std;
import engine.cli;
import engine.json;
import engine.kv;
import engine.model;

namespace engine::tune_app {

struct Tier {
	std::string_view id;
	std::string_view label;
	model::VramBudget vram;
	[[nodiscard]] constexpr auto fits_context() const -> bool { return vram.max_kv_tokens >= model::max_positions; }
};

constexpr auto profiles = std::array<Tier, 4>{{
    {.id = "tier_a_bf16_kv", .label = "Tier A (NVFP4 + INT8 dense + BF16 KV)", .vram = model::tier_a_budget},
    {.id = "tier_a_bf16_dense", .label = "Tier A (NVFP4 + BF16 dense + BF16 KV)", .vram = model::tier_a_bf16_dense_budget},
    {.id = "tier_b_fp8_kv", .label = "Tier B (Official FP8 + INT8 dense + FP8 KV)", .vram = model::tier_b_fp8_kv_budget},
    {.id = "tier_b_bf16_kv", .label = "Tier B (Official FP8 + INT8 dense + BF16 KV)", .vram = model::tier_b_bf16_kv_budget},
}};

export [[nodiscard]] auto format_budget_text() -> std::string {
	auto out = std::format(
	    "hadal-tune Hardware & Memory Budget — Qwen4-35B-A3B (2x RTX 3090 sm_86, NVLink4)\n"
	    "================================================================================\n"
	    "Target Machine Contract (from engine.model):\n"
	    "  GPUs:                {} x RTX 3090 ({} SMs/card, {} VRAM/card, {} VMM pages)\n"
	    "  Live Slots:          {} concurrent sequences\n"
	    "  Native Context:      {} tokens ({} blocks x {} tok/block)\n"
	    "  Workspace / Card:    {} ({} bytes)\n"
	    "  Driver Reserve:      {} (cudaLimitStackSize=0)\n\n"
	    "Serving memory on NUMA node 0\n"
	    "  FP8 PLE table        {} file-backed\n"
	    "  Snapshot cache       {} x 1 GiB pages for both cards ({} usable bytes, {} entries)\n"
	    "  Other pinned memory  {} x 2 MiB pages for embeddings, codebook, staging and control\n\n"
	    "Per-card VRAM comparison\n"
	    "  {:<52} {:>10} {:>10} {:>10} {:>10} {:>7}\n",
	    model::cards, model::sm86_sms, cli::format_gib(model::card_memory_bytes), cli::format_mib(model::allocation_granularity),
	    model::slots, model::max_positions, model::kv_table_blocks, model::kv_block_tokens, cli::format_mib(model::workspace_bytes),
	    model::workspace_bytes, cli::format_mib(model::driver_reserve_bytes), cli::format_gib(model::ple_host_bytes_fp8),
	    kv::host_snapshot_pages_1g, kv::host_dma_bytes, kv::model_geometry.host_slab_capacity, kv::host_aux_pages_2m,
	    "Tier Profile", "Fixed", "Free KV", "Max KV", "1M Headrm", "1M Fit");
	for (auto const& p : profiles) {
		out.append(std::format("  {:<52} {:>10} {:>10} {:>10} {:>10} {:>7}\n", p.label, cli::format_gib(p.vram.fixed_total),
		                       cli::format_gib(p.vram.free_for_kv), p.vram.max_kv_tokens, cli::format_gib(p.vram.headroom_at_1m),
		                       p.fits_context() ? "PASS" : "NO"));
	}
	return out;
}

export [[nodiscard]] auto format_budget_json() -> std::string {
	return json::encode([&](auto& sink) {
		json::write_object(sink, [&](auto& root) {
			root.string("model", "Qwen4-35B-A3B");
			root.integer("cards", model::cards); root.integer("sms_per_card", model::sm86_sms);
			root.integer("card_memory_bytes", model::card_memory_bytes); root.integer("vmm_granularity_bytes", model::allocation_granularity);
			root.integer("slots", model::slots); root.integer("max_positions", model::max_positions);
			root.integer("workspace_bytes", model::workspace_bytes); root.integer("driver_reserve_bytes", model::driver_reserve_bytes);
			root.integer("kv_block_tokens", model::kv_block_tokens); root.integer("kv_table_blocks", model::kv_table_blocks);
			root.object("host_numa_node0", [&](auto& h) {
				h.integer("tier_a_snapshot_bytes", kv::host_dma_bytes);
				h.integer("snapshot_capacity", kv::model_geometry.host_slab_capacity);
				h.integer("required_1gib", kv::host_snapshot_pages_1g);
				h.integer("required_2mib", kv::host_aux_pages_2m);
				h.integer("ple_host_bytes_fp8", model::ple_host_bytes_fp8);
				h.integer("embed_host_bytes", model::embed_host_bytes);
			});
			root.array("tiers", [&](auto& arr) {
				for (auto const& p : profiles) {
					arr.object([&](auto& o) {
						o.string("id", p.id); o.string("label", p.label);
						o.integer("routed_experts_bytes", p.vram.routed_experts); o.integer("dense_body_bytes", p.vram.dense_body);
						o.integer("lm_head_bytes", p.vram.lm_head); o.integer("dflash2_bytes", p.vram.dflash2);
						o.integer("slot_state_bytes", p.vram.slot_state); o.integer("workspace_bytes", p.vram.workspace);
						o.integer("driver_reserve_bytes", p.vram.driver_reserve); o.integer("fixed_total_bytes", p.vram.fixed_total);
						o.integer("free_for_kv_bytes", p.vram.free_for_kv); o.integer("kv_bytes_per_token", p.vram.kv_bytes_per_token);
						o.integer("indexer_bytes_per_token", p.vram.indexer_bytes_per_token); o.integer("pool_blocks", p.vram.pool_blocks);
						o.integer("max_kv_tokens", p.vram.max_kv_tokens); o.integer("full_context_bytes", p.vram.full_context_bytes);
						o.integer("headroom_at_1m_bytes", p.vram.headroom_at_1m); o.boolean("fits_1m_context", p.fits_context());
						o.integer("snapshot_capacity", p.vram.snapshot_capacity);
					});
				}
			});
		});
	});
}

}
