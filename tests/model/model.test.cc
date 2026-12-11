// SPDX-License-Identifier: AGPL-3.0-only
//
// Compile-time verification of Qwen4-35B-A3B geometry, PLE prime table, layer schedule, TP2 splits,
// precision enums, and exhaustive 32-combo Tier A / Tier B per-card VRAM budget laws.
import std;
import engine.model;
import engine.testing;

namespace {

namespace model = engine::model;
namespace t = engine::testing;
using model::Count;

constexpr Count mib = Count{1024} * 1024;
constexpr Count gib = mib * 1024;

static_assert(std::same_as<std::underlying_type_t<model::WeightTier>, std::uint8_t> &&
              std::same_as<std::underlying_type_t<model::DenseFormat>, std::uint8_t> &&
              std::same_as<std::underlying_type_t<model::KvFormat>, std::uint8_t> &&
              std::same_as<std::underlying_type_t<model::GdnStateFormat>, std::uint8_t> &&
              std::same_as<std::underlying_type_t<model::MtpMode>, std::uint8_t>);

static_assert(model::cards == 2 && model::layers == 40 && model::gdn_layers == 30 && model::qsa_layers == 10 &&
              model::hidden == 2048 && model::vocab == 248'320 && model::sampled_vocabulary == 248'078 &&
              model::max_positions == 1'048'576 && model::bos_token == 248'044 && model::eos_token == 248'044 &&
              model::rms_eps == 1e-6F && model::hc_count == 4 && model::hc_hidden == 8192 && model::hc_lowrank == 256 &&
              model::mtp_layers == 1 && model::gdn_k_heads == 16 && model::gdn_k_heads_per_card == 8 && model::gdn_v_heads == 32 &&
              model::gdn_v_heads_per_card == 16 && model::gdn_head_dim == 128 && model::gdn_conv_k == 4 &&
              model::gdn_output_gate == model::Gate::Sigmoid && model::gdn_conv_channels_per_card == 4096);

static_assert(model::qsa_q_heads == 16 && model::qsa_q_heads_per_card == 8 && model::qsa_kv_heads == 2 &&
              model::qsa_kv_heads_per_card == 1 && model::qsa_head_dim == 256 && model::qsa_rope_dim == 64 &&
              model::rope_theta == 10'000'000.0 && model::mrope_section == model::Array<Count, 3>{{11, 11, 10}} &&
              model::rope_fp64_threshold == 262'144 && model::qsa_output_gate == model::Gate::Sigmoid &&
              model::idx_q_heads == 4 && model::idx_kv_heads == 1 && model::idx_head_dim == 128 &&
              model::idx_compress_ratio == 4 && model::idx_budget_tokens == 2048 && model::idx_budget_blocks == 512 &&
              model::num_experts == 256 && model::top_k_experts == 8 && model::moe_inter == 512 &&
              model::moe_inter_per_card == 256 && model::shared_inter == 512 && model::shared_inter_per_card == 256 &&
              model::vocab_per_card == 124'160 && model::card_mask_words * 64 == model::vocab_per_card);

static_assert(model::df2_layers == 5 && model::df2_block_size == 8 && model::df2_mask_token == 248'077 &&
              model::df2_tap_layers == model::Array<Count, 5>{{19, 23, 27, 31, 35}} && model::df2_q_heads == 16 &&
              model::df2_kv_heads == 2 && model::df2_head_dim == 128 && model::df2_inter == 6144 && model::df2_window == 2048 &&
              model::df2_conv_k == 2 && model::df2_conv_group == 16 && model::df2_sel_rank == 256 && model::df2_sel_topk == 16 &&
              model::df2_ring_bytes_per_slot() == 10 * mib + model::df2_window * 4 &&
              model::kv_block_tokens == 4 * model::mma_tile_m &&
              model::rope_fp64_threshold == (Count{1} << (model::binary32_mantissa_bits - model::rope_min_phase_frac_bits)) &&
              model::max_verify_rows == 64 && model::max_draft_tokens == 63 && model::mtp_max_draft_depth == 6 && model::slots == 8);

constexpr Count mega_ws = model::mega_workspace_upper_bound_bytes();
constexpr Count prefill_ws = model::prefill_workspace_upper_bound_bytes(model::prefill_max_chunk_tokens);
static_assert(mega_ws > 170 * mib && mega_ws < 175 * mib && prefill_ws > 440 * mib && prefill_ws <= model::workspace_bytes &&
              model::workspace_bytes == model::allocated(std::max(mega_ws, prefill_ws)) &&
              model::workspace_bytes % model::allocation_granularity == 0 && model::workspace_bytes < 512 * mib);

[[nodiscard]] constexpr auto layer_schedule_exact() -> bool {
	auto constexpr expected_qsa = std::array{3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
	auto qsa_idx = std::size_t{0};
	auto gdn_count = Count{0};
	for (auto layer = -10; std::cmp_less_equal(layer, model::layers + 10); ++layer) {
		auto const qsa = model::is_qsa_layer(layer);
		auto const gdn = model::is_gdn_layer(layer);
		if (layer < 0 || std::cmp_greater_equal(layer, model::layers)) {
			if (qsa || gdn) { return false; }
			continue;
		}
		if (qsa == gdn) { return false; }
		if (qsa) {
			if (qsa_idx >= expected_qsa.size() || expected_qsa[qsa_idx] != layer || model::layer_kind(layer) != model::LayerKind::Qsa) {
				return false;
			}
			++qsa_idx;
		} else {
			if (model::layer_kind(layer) != model::LayerKind::Gdn) { return false; }
			++gdn_count;
		}
	}
	return qsa_idx == expected_qsa.size() && gdn_count == 30;
}

[[nodiscard]] constexpr auto is_prime(Count n) -> bool {
	if (n < 2 || (n > 2 && n % 2 == 0)) { return false; }
	for (auto d = Count{3}; d * d <= n; d += 2) {
		if (n % d == 0) { return false; }
	}
	return true;
}

[[nodiscard]] constexpr auto ple_table_and_primes_exact() -> bool {
	auto constexpr expected = model::Array<Count, 16>{{
	    10'000'019, 10'000'079, 10'000'103, 10'000'121, 10'000'139, 10'000'141, 10'000'169, 10'000'189,
	    10'000'223, 10'000'229, 10'000'247, 10'000'253, 10'000'261, 10'000'271, 10'000'303, 10'000'339,
	}};
	auto scanned = model::Array<Count, 16>{};
	for (auto cand = Count{10'000'000}, found = Count{0}; found < 16; ++cand) {
		if (is_prime(cand)) { scanned[found++] = cand; }
	}
	auto running = Count{0};
	for (auto head = Count{0}; head < model::ple_num_heads; ++head) {
		if (model::ple_head_offsets[head] != running) { return false; }
		running += model::ple_primes[head];
	}
	auto const padded = model::divide_up(running, model::ple_divisor) * model::ple_divisor;
	return model::ple_primes == expected && model::ple_primes == scanned && model::ple_layer_idx == 1 &&
	       model::ple_ngram_size == 3 && model::ple_heads_per_ngram == 8 && model::ple_num_heads == 16 &&
	       model::ple_head_dim == 128 && model::ple_conv_k == 4 && model::ple_conv_dilation == 3 &&
	       model::ple_conv_state_len == 9 && model::ple_seed == 1234 && model::ple_prime_1 == 10'007 &&
	       model::ple_base_prime == 10'000'000 && model::ple_divisor == 512 && running == 160'003'086 &&
	       padded == 160'003'584 && model::ple_total_rows == 160'003'584 &&
	       model::ple_host_bytes_bf16 == model::ple_total_rows * model::ple_head_dim * 2 &&
	       model::ple_host_bytes_fp8 == model::ple_total_rows * model::ple_head_dim &&
	       model::embed_host_bytes == model::vocab * model::hidden * 2;
}

[[nodiscard]] constexpr auto budget_invariants_hold(model::VramBudget const& b) -> bool {
	auto const sum_fixed = b.routed_experts + b.dense_body + b.lm_head + b.dflash2 + b.slot_state + b.workspace + b.driver_reserve;
	auto const pool_bytes = b.pool_blocks * b.kv_block_bytes;
	auto const taken = model::allocated(pool_bytes);
	return sum_fixed == b.fixed_total && b.fixed_total + b.free_for_kv == model::card_memory_bytes &&
	       b.fixed_total + taken <= model::card_memory_bytes &&
	       b.fixed_total + model::allocated((b.pool_blocks + 1) * b.kv_block_bytes) > model::card_memory_bytes &&
	       b.max_kv_tokens == b.pool_blocks * model::kv_block_tokens &&
	       b.snapshot_cap_blocks == b.snapshot_capacity * b.snapshot_blocks && b.snapshot_cap_blocks <= b.pool_blocks &&
	       taken % model::allocation_granularity == 0 && taken >= pool_bytes && taken < pool_bytes + model::allocation_granularity;
}

// Unified 32-combo proof: per-card invariants on every combination, monotonicity across all 5 axes, and saturation.
[[nodiscard]] consteval auto all_32_vram_combos_hold() -> bool {
	auto constexpr tiers = std::array{model::WeightTier::TierA_NvFp4, model::WeightTier::TierB_OfficialFp8};
	auto constexpr denses = std::array{model::DenseFormat::Int8PerChan, model::DenseFormat::Bf16};
	auto constexpr kvs = std::array{model::KvFormat::Bf16, model::KvFormat::Fp8E4m3};
	auto constexpr gdns = std::array{model::GdnStateFormat::Fp32, model::GdnStateFormat::Fp16};
	auto constexpr mtps = std::array{model::MtpMode::Included, model::MtpMode::Omitted};
	auto budgets = std::array<model::VramBudget, 32>{};
	for (auto m = std::size_t{0}; m < 32; ++m) {
		budgets[m] = model::vram_budget(model::VramConfig{
		    .weight_tier = tiers[m & 1U], .dense_format = denses[(m >> 1U) & 1U], .kv_format = kvs[(m >> 2U) & 1U],
		    .gdn_state_format = gdns[(m >> 3U) & 1U], .mtp = mtps[(m >> 4U) & 1U], .slot_count = model::slots});
		if (!budget_invariants_hold(budgets[m])) { return false; }
	}
	for (auto m = std::size_t{0}; m < 32; ++m) {
		auto const& b = budgets[m];
		auto const bad =
		    ((m & 1U) == 0 && (b.routed_experts >= budgets[m | 1U].routed_experts || b.max_kv_tokens <= budgets[m | 1U].max_kv_tokens)) ||
		    ((m & 2U) == 0 && (b.dense_body >= budgets[m | 2U].dense_body || b.max_kv_tokens <= budgets[m | 2U].max_kv_tokens)) ||
		    ((m & 4U) == 0 && (b.kv_bytes_per_token != 2 * budgets[m | 4U].kv_bytes_per_token || budgets[m | 4U].max_kv_tokens <= b.max_kv_tokens)) ||
		    ((m & 8U) == 0 && (budgets[m | 8U].slot_state >= b.slot_state || budgets[m | 8U].max_kv_tokens <= b.max_kv_tokens)) ||
		    ((m & 16U) == 0 && (budgets[m | 16U].fixed_total >= b.fixed_total || budgets[m | 16U].max_kv_tokens <= b.max_kv_tokens));
		if (bad) { return false; }
	}
	auto const sat = model::vram_budget(model::WeightTier::TierB_OfficialFp8, model::DenseFormat::Bf16, model::KvFormat::Bf16, 1000);
	return sat.fixed_total > model::card_memory_bytes && sat.free_for_kv == 0 && sat.pool_blocks == 0 && sat.max_kv_tokens == 0 &&
	       sat.headroom_at_1m == 0;
}

static_assert(layer_schedule_exact() && ple_table_and_primes_exact() && all_32_vram_combos_hold());
static_assert(budget_invariants_hold(model::tier_a_budget) && budget_invariants_hold(model::tier_a_bf16_dense_budget) &&
              budget_invariants_hold(model::tier_b_fp8_kv_budget) && budget_invariants_hold(model::tier_b_no_mtp_budget) &&
              budget_invariants_hold(model::tier_b_bf16_kv_budget) && model::tier_a_budget.kv_bytes_per_token == Count{10} * 1024 &&
              model::tier_a_budget.indexer_bytes_per_token == 640 && model::tier_a_budget.max_kv_tokens >= model::max_positions &&
              model::tier_a_budget.headroom_at_1m >= gib && model::tier_a_bf16_dense_budget.max_kv_tokens >= model::max_positions &&
              model::tier_a_bf16_dense_budget.headroom_at_1m > 0 && model::tier_b_fp8_kv_budget.kv_bytes_per_token == Count{5} * 1024 &&
              model::tier_b_fp8_kv_budget.indexer_bytes_per_token == 640 && model::tier_b_fp8_kv_budget.max_kv_tokens >= 960'000 &&
              model::tier_b_no_mtp_budget.max_kv_tokens >= model::max_positions && model::tier_b_no_mtp_budget.headroom_at_1m > 0 &&
              model::tier_b_bf16_kv_budget.max_kv_tokens >= 480'000 &&
              model::tier_b_no_mtp_budget.fixed_total < model::tier_b_fp8_kv_budget.fixed_total &&
              model::tier_a_budget.routed_experts < model::tier_b_fp8_kv_budget.routed_experts &&
              model::snapshot_blocks * model::kv_block_bytes >= model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32) &&
              (model::snapshot_blocks - 1) * model::kv_block_bytes < model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32) &&
              model::pool_blocks >= model::kv_table_blocks && model::snapshot_capacity >= model::slots);

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "model",
	              {
	                  t::test("geometry_schedule_ple_and_budgets_hold", [](t::Context& ctx) {
		                  ctx.expect(layer_schedule_exact() && ple_table_and_primes_exact() &&
		                                 budget_invariants_hold(model::tier_a_budget) && budget_invariants_hold(model::tier_b_fp8_kv_budget),
		                             "model geometry, PLE primes, and budgets hold");
	                  }),
	              });
}
