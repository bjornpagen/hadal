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

constexpr auto tiny = Geometry{.block_tokens = 4, .pool_blocks = 40, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 5};
constexpr auto unit = Geometry{.block_tokens = 1, .pool_blocks = 24, .table_blocks = 32, .snapshot_blocks = 3, .snapshot_capacity = 2};
constexpr auto wide = Geometry{.block_tokens = 16, .pool_blocks = 12, .table_blocks = 8, .snapshot_blocks = 1, .snapshot_capacity = 3};

template<Geometry G>
[[nodiscard]] auto run_batch(t::Context& ctx, std::uint64_t first, Count runs, Count ops, harness::Scale scale)
    -> std::pair<bool, harness::Reached> {
	auto held = true;
	auto total = harness::Reached{};
	for (auto seed = first; seed < first + runs; ++seed) {
		auto rng = t::generator(seed);
		auto weights = harness::Weights{};
		for (auto& w : weights) { w = rng() % 9; }
		weights[0] = std::max(weights[0], Count{1});
		weights[1] = std::max(weights[1], Count{1});
		auto checked = harness::Harness<G>{};
		for (auto step = Count{0}; step < ops; ++step) {
			checked.run(checked.draw(rng, weights, scale));
		}
		checked.finish();
		if (checked.failure()) {
			ctx.fail(std::format("seed {}: {}", seed, *checked.failure()));
			held = false;
		}
		total += checked.reached();
	}
	return {held, total};
}

template<Geometry G>
auto swarm(t::Context& ctx, std::uint64_t first, Count runs, Count ops, harness::Scale scale) -> void {
	auto const [held, r] = run_batch<G>(ctx, first, runs, ops, scale);
	ctx.expect(held && r.grown > 0 && r.exhausted > 0 && r.copies > 0 && r.snapshots > 0 && r.refused > 0 && r.loads > 0,
	           "all swarm runs held every invariant and reached every outcome");
}

auto model_swarm_large_batch(t::Context& ctx, std::uint64_t first, Count runs) -> void {
	auto constexpr pool_tokens = kv::model_geometry.pool_blocks * kv::model_geometry.block_tokens;
	auto const [held, r] =
	    run_batch<kv::model_geometry>(ctx, first, runs, 250, {.tokens = pool_tokens / 4, .drafts = kv::model_geometry.block_tokens});
	ctx.expect(held && r.grown > 0 && r.exhausted > 0, "large-step model swarm held and hit exhaustion");
}

auto model_swarm_deep_shard(t::Context& ctx, std::uint64_t first, Count runs) -> void {
	auto const [held, r] = run_batch<kv::model_geometry>(
	    ctx, first, runs, 2000, {.tokens = kv::model_geometry.block_tokens, .drafts = kv::model_geometry.block_tokens});
	ctx.expect(held && r.grown > 0 && r.copies > 0 && r.snapshots > 0 && r.refused > 0 && r.loads > 0,
	           "deep model swarm held and hit copies/snapshots/refusals/loads");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "kv.fuzz",
	              {
	                  t::test("tiny_pool_60_swarm_runs_seeds_1_to_60", [](t::Context& ctx) { swarm<tiny>(ctx, 1, 60, 1500, {.tokens = 12, .drafts = 5}); }),
	                  t::test("unit_blocks_40_swarm_runs_seeds_101_to_140", [](t::Context& ctx) { swarm<unit>(ctx, 101, 40, 1500, {.tokens = 5, .drafts = 3}); }),
	                  t::test("wide_blocks_40_swarm_runs_seeds_201_to_240", [](t::Context& ctx) { swarm<wide>(ctx, 201, 40, 1500, {.tokens = 40, .drafts = 8}); }),
	                  t::test("model_pool_large_seeds_301_to_302", [](t::Context& ctx) { model_swarm_large_batch(ctx, 301, 2); }),
	                  t::test("model_pool_large_seed_303", [](t::Context& ctx) { model_swarm_large_batch(ctx, 303, 1); }),
	                  t::test("model_pool_deep_seeds_304_to_309", [](t::Context& ctx) { model_swarm_deep_shard(ctx, 304, 6); }),
	                  t::test("model_pool_deep_seeds_310_to_315", [](t::Context& ctx) { model_swarm_deep_shard(ctx, 310, 6); }),
	                  t::test("model_pool_deep_seeds_316_to_321", [](t::Context& ctx) { model_swarm_deep_shard(ctx, 316, 6); }),
	                  t::test("model_pool_deep_seeds_322_to_327", [](t::Context& ctx) { model_swarm_deep_shard(ctx, 322, 6); }),
	              });
}
