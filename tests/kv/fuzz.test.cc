// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.kv;
import engine.kv_harness;
import engine.testing;

namespace {

namespace kv = engine::kv;
namespace harness = engine::kv_harness;
namespace t = engine::testing;

using kv::Count;
using kv::Geometry;

// Small pools put exhaustion, sharing at the cap, copy-on-write of partial blocks and snapshot refusal within a few
// operations; the model's pool checks the same invariants at the engine's real sizes.
constexpr auto tiny = Geometry{.block_tokens = 4, .pool_blocks = 40, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 5};
constexpr auto unit = Geometry{.block_tokens = 1, .pool_blocks = 24, .table_blocks = 32, .snapshot_blocks = 3, .snapshot_capacity = 2};
constexpr auto wide = Geometry{.block_tokens = 16, .pool_blocks = 12, .table_blocks = 8, .snapshot_blocks = 1, .snapshot_capacity = 3};

struct Outcome {
	bool held;
	harness::Reached reached;
};

/** One swarm run: weights drawn from the seed, then `operations` random operations, then everything given back. */
template<Geometry G>
[[nodiscard]] auto run_once(t::Context& ctx, std::uint64_t seed, Count operations, harness::Scale scale) -> Outcome {
	auto rng = t::generator(seed);
	auto weights = harness::Weights{};
	for (auto& weight : weights) {
		weight = rng() % 9;
	}
	// Opening and growing are the only ways out of the empty state, so no run may draw them never.
	weights[0] = std::max(weights[0], Count{1});
	weights[1] = std::max(weights[1], Count{1});
	auto checked = harness::Harness<G>{};
	for (auto step = Count{0}; step < operations; ++step) {
		checked.run(checked.draw(rng, weights, scale));
	}
	checked.finish();
	if (checked.failure()) {
		ctx.fail(std::format("seed {}: {}", seed, *checked.failure()));
	}
	return {.held = !checked.failure().has_value(), .reached = checked.reached()};
}

[[nodiscard]] constexpr auto merge(harness::Reached lhs, harness::Reached rhs) -> harness::Reached {
	return {
	    .grown = lhs.grown + rhs.grown,
	    .exhausted = lhs.exhausted + rhs.exhausted,
	    .copies = lhs.copies + rhs.copies,
	    .snapshots = lhs.snapshots + rhs.snapshots,
	    .refused = lhs.refused + rhs.refused,
	    .loads = lhs.loads + rhs.loads,
	};
}

auto check_reached(t::Context& ctx, Outcome outcome) -> void {
	auto const total = outcome.reached;
	ctx.expect(outcome.held, "all swarm runs held every invariant");
	ctx.expect_gt(total.grown, Count{0});
	ctx.expect_gt(total.exhausted, Count{0});
	ctx.expect_gt(total.copies, Count{0});
	ctx.expect_gt(total.snapshots, Count{0});
	ctx.expect_gt(total.refused, Count{0});
	ctx.expect_gt(total.loads, Count{0});
}

template<Geometry G>
[[nodiscard]] auto run_batch(t::Context& ctx, std::uint64_t first, Count runs, Count operations, harness::Scale scale) -> Outcome {
	auto held = true;
	auto total = harness::Reached{};
	for (auto seed = first; seed < first + runs; ++seed) {
		auto const outcome = run_once<G>(ctx, seed, operations, scale);
		held = held && outcome.held;
		total = merge(total, outcome.reached);
	}
	return {.held = held, .reached = total};
}

/** Every seed in [first, first + runs) holds, and together they reached every outcome the pool can produce. */
template<Geometry G>
auto swarm(t::Context& ctx, std::uint64_t first, Count runs, Count operations, harness::Scale scale) -> void {
	check_reached(ctx, run_batch<G>(ctx, first, runs, operations, scale));
}

/**
 * The Qwen4 model pool holds over 1M tokens and ~100 snapshots, so reaching both token exhaustion and snapshot-cap
 * refusal without blowing the sanitizer deadline splits into large-step runs and long small-step runs.
 */
auto model_swarm(t::Context& ctx) -> void {
	auto constexpr pool_tokens = kv::model_geometry.pool_blocks * kv::model_geometry.block_tokens;
	auto const large =
	    run_batch<kv::model_geometry>(ctx, 301, 3, 250, {.tokens = pool_tokens / 4, .drafts = kv::model_geometry.block_tokens});
	auto const deep = run_batch<kv::model_geometry>(ctx, 304, 24, 2000,
	                                                {.tokens = kv::model_geometry.block_tokens, .drafts = kv::model_geometry.block_tokens});
	check_reached(ctx, Outcome{.held = large.held && deep.held, .reached = merge(large.reached, deep.reached)});
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "kv.fuzz",
	              {
	                  t::test("tiny_pool_60_swarm_runs_seeds_1_to_60",
	                          [](t::Context& ctx) { swarm<tiny>(ctx, 1, 60, 1500, {.tokens = 12, .drafts = 5}); }),
	                  t::test("unit_blocks_40_swarm_runs_seeds_101_to_140",
	                          [](t::Context& ctx) { swarm<unit>(ctx, 101, 40, 1500, {.tokens = 5, .drafts = 3}); }),
	                  t::test("wide_blocks_40_swarm_runs_seeds_201_to_240",
	                          [](t::Context& ctx) { swarm<wide>(ctx, 201, 40, 1500, {.tokens = 40, .drafts = 8}); }),
	                  t::test("model_pool_swarm_seeds_301_to_327", model_swarm),
	              });
}
