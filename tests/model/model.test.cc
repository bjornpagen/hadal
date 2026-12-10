// SPDX-License-Identifier: AGPL-3.0-only
//
// Independent verification of the Qwen4-35B-A3B compile-time geometry, PLE prime table, layer schedule,
// TP2 head/expert splits, precision enums, and exhaustive Tier A / Tier B per-card VRAM budget laws.
import std;
import engine.model;
import engine.testing;

namespace {

namespace model = engine::model;
namespace t = engine::testing;

using model::Count;

static_assert(std::same_as<std::underlying_type_t<model::WeightTier>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<model::DenseFormat>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<model::KvFormat>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<model::GdnStateFormat>, std::uint8_t>);
static_assert(std::same_as<std::underlying_type_t<model::MtpMode>, std::uint8_t>);

[[nodiscard]] auto independent_is_prime(Count n) -> bool {
	if (n < 2) {
		return false;
	}
	for (auto d = Count{2}; d * d <= n; ++d) {
		if (n % d == 0) {
			return false;
		}
	}
	return true;
}

auto core_dimensions_match_qwen4(t::Context& ctx) -> void {
	ctx.expect_eq(model::cards, Count{2});
	ctx.expect_eq(model::layers, Count{40});
	ctx.expect_eq(model::gdn_layers, Count{30});
	ctx.expect_eq(model::qsa_layers, Count{10});
	ctx.expect_eq(model::hidden, Count{2048});
	ctx.expect_eq(model::vocab, Count{248'320});
	ctx.expect_eq(model::sampled_vocabulary, Count{248'078});
	ctx.expect_eq(model::max_positions, Count{1'048'576});
	ctx.expect_eq(model::bos_token, Count{248'044});
	ctx.expect_eq(model::eos_token, Count{248'044});
	ctx.expect_eq(model::rms_eps, 1e-6F);
	ctx.expect_eq(model::hc_count, Count{4});
	ctx.expect_eq(model::hc_hidden, Count{8192});
	ctx.expect_eq(model::hc_lowrank, Count{256});
	ctx.expect_eq(model::mtp_layers, Count{1});
}

auto layer_schedule_matches_qwen4(t::Context& ctx) -> void {
	auto constexpr expected_qsa = std::array{3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
	auto found_qsa = std::vector<int>{};
	auto gdn_count = Count{0};
	for (auto layer = 0; std::cmp_less(layer, model::layers); ++layer) {
		auto const qsa = model::is_qsa_layer(layer);
		auto const gdn = model::is_gdn_layer(layer);
		ctx.expect_ne(qsa, gdn);
		if (qsa) {
			found_qsa.push_back(layer);
			ctx.expect_eq(model::layer_kind(layer), model::LayerKind::Qsa);
		} else {
			++gdn_count;
			ctx.expect_eq(model::layer_kind(layer), model::LayerKind::Gdn);
		}
	}
	for (auto layer = -10; layer < 0; ++layer) {
		ctx.expect(!model::is_qsa_layer(layer) && !model::is_gdn_layer(layer), "negative layer out of range");
	}
	for (auto layer = static_cast<int>(model::layers); std::cmp_less_equal(layer, model::layers + 10); ++layer) {
		ctx.expect(!model::is_qsa_layer(layer) && !model::is_gdn_layer(layer), "layer >= model::layers out of range");
	}
	ctx.expect(std::ranges::equal(found_qsa, expected_qsa), "QSA layers are 3, 7, ..., 39");
	ctx.expect_eq(gdn_count, Count{30});
}

auto ple_table_and_primes_are_exact(t::Context& ctx) -> void {
	auto constexpr expected_primes = std::array<Count, 16>{
	    10'000'019, 10'000'079, 10'000'103, 10'000'121, 10'000'139, 10'000'141, 10'000'169, 10'000'189,
	    10'000'223, 10'000'229, 10'000'247, 10'000'253, 10'000'261, 10'000'271, 10'000'303, 10'000'339,
	};
	// Verify via an independent scan from 10,000,000 that no prime was skipped or misclassified.
	auto scanned = std::vector<Count>{};
	for (auto candidate = Count{10'000'000}; scanned.size() < 16; ++candidate) {
		if (independent_is_prime(candidate)) {
			scanned.push_back(candidate);
		}
	}
	ctx.expect(std::ranges::equal(model::ple_primes, expected_primes), "ple_primes matches expected");
	ctx.expect(std::ranges::equal(model::ple_primes, scanned), "ple_primes matches independent prime scan");
	auto running = Count{0};
	for (auto head = Count{0}; head < model::ple_num_heads; ++head) {
		ctx.expect_eq(model::ple_head_offsets[head], running);
		running += model::ple_primes[head];
	}
	auto const padded = model::divide_up(running, model::ple_divisor) * model::ple_divisor;
	ctx.expect_eq(model::ple_layer_idx, Count{1});
	ctx.expect_eq(model::ple_ngram_size, Count{3});
	ctx.expect_eq(model::ple_heads_per_ngram, Count{8});
	ctx.expect_eq(model::ple_num_heads, Count{16});
	ctx.expect_eq(model::ple_head_dim, Count{128});
	ctx.expect_eq(model::ple_conv_k, Count{4});
	ctx.expect_eq(model::ple_conv_dilation, Count{3});
	ctx.expect_eq(model::ple_conv_state_len, Count{9});
	ctx.expect_eq(model::ple_seed, Count{1234});
	ctx.expect_eq(model::ple_prime_1, Count{10'007});
	ctx.expect_eq(model::ple_base_prime, Count{10'000'000});
	ctx.expect_eq(model::ple_divisor, Count{512});
	ctx.expect_eq(running, Count{160'003'086});
	ctx.expect_eq(padded, Count{160'003'584});
	ctx.expect_eq(model::ple_total_rows, Count{160'003'584});
	ctx.expect_eq(model::ple_host_bytes_bf16, model::ple_total_rows * model::ple_head_dim * 2);
	ctx.expect_eq(model::ple_host_bytes_fp8, model::ple_total_rows * model::ple_head_dim);
	ctx.expect_eq(model::embed_host_bytes, model::vocab * model::hidden * 2);
}

auto gdn_qsa_indexer_and_moe_splits_match_tp2(t::Context& ctx) -> void {
	auto constexpr expected_mrope = std::array<Count, 3>{11, 11, 10};
	ctx.expect_eq(model::gdn_k_heads, Count{16});
	ctx.expect_eq(model::gdn_k_heads_per_card, Count{8});
	ctx.expect_eq(model::gdn_v_heads, Count{32});
	ctx.expect_eq(model::gdn_v_heads_per_card, Count{16});
	ctx.expect_eq(model::gdn_head_dim, Count{128});
	ctx.expect_eq(model::gdn_conv_k, Count{4});
	ctx.expect_eq(model::gdn_output_gate, model::Gate::Sigmoid);
	ctx.expect_eq(model::gdn_conv_channels_per_card, Count{4096});

	ctx.expect_eq(model::qsa_q_heads, Count{16});
	ctx.expect_eq(model::qsa_q_heads_per_card, Count{8});
	ctx.expect_eq(model::qsa_kv_heads, Count{2});
	ctx.expect_eq(model::qsa_kv_heads_per_card, Count{1});
	ctx.expect_eq(model::qsa_head_dim, Count{256});
	ctx.expect_eq(model::qsa_rope_dim, Count{64});
	ctx.expect_eq(model::rope_theta, 10'000'000.0);
	ctx.expect(std::ranges::equal(model::mrope_section, expected_mrope), "mrope_section matches [11, 11, 10]");
	ctx.expect_eq(model::rope_fp64_threshold, Count{262'144});
	ctx.expect_eq(model::qsa_output_gate, model::Gate::Sigmoid);

	ctx.expect_eq(model::idx_q_heads, Count{4});
	ctx.expect_eq(model::idx_kv_heads, Count{1});
	ctx.expect_eq(model::idx_head_dim, Count{128});
	ctx.expect_eq(model::idx_compress_ratio, Count{4});
	ctx.expect_eq(model::idx_budget_tokens, Count{2048});
	ctx.expect_eq(model::idx_budget_blocks, Count{512});

	ctx.expect_eq(model::num_experts, Count{256});
	ctx.expect_eq(model::top_k_experts, Count{8});
	ctx.expect_eq(model::moe_inter, Count{512});
	ctx.expect_eq(model::moe_inter_per_card, Count{256});
	ctx.expect_eq(model::shared_inter, Count{512});
	ctx.expect_eq(model::shared_inter_per_card, Count{256});

	ctx.expect_eq(model::vocab_per_card, Count{124'160});
	ctx.expect_eq(model::card_mask_words * 64, model::vocab_per_card);
}

auto dflash2_geometry_matches_spec(t::Context& ctx) -> void {
	auto constexpr expected_taps = std::array<Count, 5>{19, 23, 27, 31, 35};
	ctx.expect_eq(model::df2_layers, Count{5});
	ctx.expect_eq(model::df2_block_size, Count{8});
	ctx.expect_eq(model::df2_mask_token, Count{248'077});
	ctx.expect(std::ranges::equal(model::df2_tap_layers, expected_taps), "DFlash2 tap layers match [19,23,27,31,35]");
	ctx.expect_eq(model::df2_q_heads, Count{16});
	ctx.expect_eq(model::df2_kv_heads, Count{2});
	ctx.expect_eq(model::df2_head_dim, Count{128});
	ctx.expect_eq(model::df2_inter, Count{6144});
	ctx.expect_eq(model::df2_window, Count{2048});
	ctx.expect_eq(model::df2_conv_k, Count{2});
	ctx.expect_eq(model::df2_conv_group, Count{16});
	ctx.expect_eq(model::df2_sel_rank, Count{256});
	ctx.expect_eq(model::df2_sel_topk, Count{16});
	ctx.expect_eq(model::df2_ring_bytes_per_slot(), Count{10} * 1024 * 1024 + model::df2_window * 4);
}

auto derived_geometry_and_workspace_match_laws(t::Context& ctx) -> void {
	ctx.expect_eq(model::kv_block_tokens, 4 * model::mma_tile_m);
	ctx.expect_eq(model::rope_fp64_threshold, Count{1} << (model::binary32_mantissa_bits - model::rope_min_phase_frac_bits));
	ctx.expect_eq(model::max_verify_rows, Count{64});
	ctx.expect_eq(model::max_draft_tokens, Count{63});
	ctx.expect_eq(model::mtp_max_draft_depth, Count{6});
	ctx.expect_eq(model::slots, Count{8});

	auto constexpr mega = model::mega_workspace_upper_bound_bytes();
	auto constexpr prefill = model::prefill_workspace_upper_bound_bytes(model::prefill_max_chunk_tokens);
	auto constexpr expected_ws = model::allocated(std::max(mega, prefill));
	ctx.expect_gt(mega, Count{170} * 1024 * 1024);
	ctx.expect_lt(mega, Count{175} * 1024 * 1024);
	ctx.expect_gt(prefill, Count{440} * 1024 * 1024);
	ctx.expect_le(prefill, model::workspace_bytes);
	ctx.expect_eq(model::workspace_bytes, expected_ws);
	ctx.expect_eq(model::workspace_bytes % model::allocation_granularity, Count{0});
	ctx.expect_lt(model::workspace_bytes, Count{512} * 1024 * 1024);
}

[[nodiscard]] auto fewest_pages(Count taken, Count bytes) -> bool {
	auto const page = model::allocation_granularity;
	return taken % page == 0 && taken >= bytes && taken < bytes + page;
}

auto check_vram_budget_invariants(t::Context& ctx, model::VramBudget const& budget) -> void {
	auto const sum_fixed = budget.routed_experts + budget.dense_body + budget.lm_head + budget.dflash2 + budget.slot_state +
	                       budget.workspace + budget.driver_reserve;
	auto const pool_taken = model::allocated(budget.pool_blocks * budget.kv_block_bytes);
	auto const next_pool_taken = model::allocated((budget.pool_blocks + 1) * budget.kv_block_bytes);
	ctx.expect_eq(sum_fixed, budget.fixed_total);
	ctx.expect_eq(budget.fixed_total + budget.free_for_kv, model::card_memory_bytes);
	ctx.expect_le(budget.fixed_total + pool_taken, model::card_memory_bytes);
	ctx.expect_gt(budget.fixed_total + next_pool_taken, model::card_memory_bytes);
	ctx.expect_eq(budget.max_kv_tokens, budget.pool_blocks * model::kv_block_tokens);
	ctx.expect_eq(budget.snapshot_cap_blocks, budget.snapshot_capacity * budget.snapshot_blocks);
	ctx.expect_le(budget.snapshot_cap_blocks, budget.pool_blocks);
	ctx.expect(fewest_pages(pool_taken, budget.pool_blocks * budget.kv_block_bytes), "pool_taken uses fewest pages");
}

[[nodiscard]] consteval auto all_precision_combinations_obey_monotonicity() -> bool {
	auto constexpr tiers = std::array{model::WeightTier::TierA_NvFp4, model::WeightTier::TierB_OfficialFp8};
	auto constexpr denses = std::array{model::DenseFormat::Int8PerChan, model::DenseFormat::Bf16};
	auto constexpr kvs = std::array{model::KvFormat::Bf16, model::KvFormat::Fp8E4m3};
	auto constexpr gdns = std::array{model::GdnStateFormat::Fp32, model::GdnStateFormat::Fp16};
	auto constexpr mtps = std::array{model::MtpMode::Included, model::MtpMode::Omitted};
	for (auto const dense : denses) {
		for (auto const kv : kvs) {
			for (auto const gdn : gdns) {
				for (auto const mtp : mtps) {
					auto const a = model::vram_budget(model::VramConfig{
					    .weight_tier = tiers[0],
					    .dense_format = dense,
					    .kv_format = kv,
					    .gdn_state_format = gdn,
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					auto const b = model::vram_budget(model::VramConfig{
					    .weight_tier = tiers[1],
					    .dense_format = dense,
					    .kv_format = kv,
					    .gdn_state_format = gdn,
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					if (a.routed_experts >= b.routed_experts || a.max_kv_tokens <= b.max_kv_tokens) {
						return false;
					}
				}
			}
		}
	}
	for (auto const tier : tiers) {
		for (auto const kv : kvs) {
			for (auto const gdn : gdns) {
				for (auto const mtp : mtps) {
					auto const i8 = model::vram_budget(model::VramConfig{
					    .weight_tier = tier,
					    .dense_format = denses[0],
					    .kv_format = kv,
					    .gdn_state_format = gdn,
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					auto const bf = model::vram_budget(model::VramConfig{
					    .weight_tier = tier,
					    .dense_format = denses[1],
					    .kv_format = kv,
					    .gdn_state_format = gdn,
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					if (i8.dense_body >= bf.dense_body || i8.max_kv_tokens <= bf.max_kv_tokens) {
						return false;
					}
				}
			}
		}
	}
	for (auto const tier : tiers) {
		for (auto const dense : denses) {
			for (auto const gdn : gdns) {
				for (auto const mtp : mtps) {
					auto const bf_kv = model::vram_budget(model::VramConfig{
					    .weight_tier = tier,
					    .dense_format = dense,
					    .kv_format = kvs[0],
					    .gdn_state_format = gdn,
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					auto const fp8_kv = model::vram_budget(model::VramConfig{
					    .weight_tier = tier,
					    .dense_format = dense,
					    .kv_format = kvs[1],
					    .gdn_state_format = gdn,
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					if (bf_kv.kv_bytes_per_token != 2 * fp8_kv.kv_bytes_per_token || fp8_kv.max_kv_tokens <= bf_kv.max_kv_tokens) {
						return false;
					}
				}
			}
		}
	}
	for (auto const tier : tiers) {
		for (auto const dense : denses) {
			for (auto const kv : kvs) {
				for (auto const mtp : mtps) {
					auto const fp32 = model::vram_budget(model::VramConfig{
					    .weight_tier = tier,
					    .dense_format = dense,
					    .kv_format = kv,
					    .gdn_state_format = gdns[0],
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					auto const fp16 = model::vram_budget(model::VramConfig{
					    .weight_tier = tier,
					    .dense_format = dense,
					    .kv_format = kv,
					    .gdn_state_format = gdns[1],
					    .mtp = mtp,
					    .slot_count = model::slots,
					});
					if (fp16.slot_state >= fp32.slot_state || fp16.max_kv_tokens <= fp32.max_kv_tokens) {
						return false;
					}
				}
			}
		}
	}
	auto const saturated = model::vram_budget(model::WeightTier::TierB_OfficialFp8, model::DenseFormat::Bf16, model::KvFormat::Bf16, 1000);
	return saturated.fixed_total > model::card_memory_bytes && saturated.free_for_kv == 0 && saturated.pool_blocks == 0 &&
	       saturated.max_kv_tokens == 0 && saturated.headroom_at_1m == 0;
}

static_assert(all_precision_combinations_obey_monotonicity(), "all 32 precision/mode combinations satisfy monotonicity and saturation");

auto tier_a_and_tier_b_budgets_satisfy_2x24gib_targets(t::Context& ctx) -> void {
	auto const& a = model::tier_a_budget;
	auto const& a_bf16 = model::tier_a_bf16_dense_budget;
	auto const& b_fp8 = model::tier_b_fp8_kv_budget;
	auto const& b_no_mtp = model::tier_b_no_mtp_budget;
	auto const& b_bf16 = model::tier_b_bf16_kv_budget;

	check_vram_budget_invariants(ctx, a);
	check_vram_budget_invariants(ctx, a_bf16);
	check_vram_budget_invariants(ctx, b_fp8);
	check_vram_budget_invariants(ctx, b_no_mtp);
	check_vram_budget_invariants(ctx, b_bf16);

	ctx.expect_eq(a.kv_bytes_per_token, Count{10} * 1024);
	ctx.expect_eq(a.indexer_bytes_per_token, Count{640});
	ctx.expect_ge(a.max_kv_tokens, model::max_positions);
	ctx.expect_ge(a.headroom_at_1m, Count{1} * 1024 * 1024 * 1024);
	ctx.expect_ge(a_bf16.max_kv_tokens, model::max_positions);
	ctx.expect_gt(a_bf16.headroom_at_1m, Count{0});

	ctx.expect_eq(b_fp8.kv_bytes_per_token, Count{5} * 1024);
	ctx.expect_eq(b_fp8.indexer_bytes_per_token, Count{640});
	ctx.expect_ge(b_fp8.max_kv_tokens, Count{960'000});
	ctx.expect_ge(b_no_mtp.max_kv_tokens, model::max_positions);
	ctx.expect_gt(b_no_mtp.headroom_at_1m, Count{0});
	ctx.expect_ge(b_bf16.max_kv_tokens, Count{480'000});
	ctx.expect_lt(b_no_mtp.fixed_total, b_fp8.fixed_total);
	ctx.expect_lt(a.routed_experts, b_fp8.routed_experts);

	ctx.expect_ge(model::snapshot_blocks * model::kv_block_bytes, model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32));
	ctx.expect_lt((model::snapshot_blocks - 1) * model::kv_block_bytes,
	              model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32));
	ctx.expect_ge(model::pool_blocks, model::kv_table_blocks);
	ctx.expect_ge(model::snapshot_capacity, model::slots);
}

auto precision_combinations_obey_monotonicity(t::Context& ctx) -> void {
	ctx.expect(all_precision_combinations_obey_monotonicity(), "all 32 precision/mode combinations satisfy monotonicity and saturation");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "model",
	              {
	                  t::test("core_dimensions_match_qwen4", core_dimensions_match_qwen4),
	                  t::test("layer_schedule_matches_qwen4", layer_schedule_matches_qwen4),
	                  t::test("ple_table_and_primes_are_exact", ple_table_and_primes_are_exact),
	                  t::test("gdn_qsa_indexer_and_moe_splits_match_tp2", gdn_qsa_indexer_and_moe_splits_match_tp2),
	                  t::test("dflash2_geometry_matches_spec", dflash2_geometry_matches_spec),
	                  t::test("derived_geometry_and_workspace_match_laws", derived_geometry_and_workspace_match_laws),
	                  t::test("tier_a_and_tier_b_budgets_satisfy_2x24gib_targets", tier_a_and_tier_b_budgets_satisfy_2x24gib_targets),
	                  t::test("precision_combinations_obey_monotonicity", precision_combinations_obey_monotonicity),
	              });
}
