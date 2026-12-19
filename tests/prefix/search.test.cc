// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.kv;
import engine.kv_fake;
import engine.model;
import engine.prefix;
import engine.prefix_world;
import engine.testing;

namespace {

namespace kv = engine::kv;
namespace model = engine::model;
namespace prefix = engine::prefix;
namespace t = engine::testing;
namespace world = engine::prefix_world;

using engine::core::narrow;
using kv::Count;
using kv::Geometry;
using prefix::Point;
using prefix::PointKind;
using prefix::Token;
using world::OpenMode;
using world::Phase;
using world::World;

constexpr auto tiny = Geometry{.block_tokens = 4, .pool_blocks = 26, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 5};
constexpr auto unit = Geometry{.block_tokens = 1, .pool_blocks = 24, .table_blocks = 32, .snapshot_blocks = 3, .snapshot_capacity = 3};
constexpr auto wide = Geometry{.block_tokens = 16, .pool_blocks = 14, .table_blocks = 8, .snapshot_blocks = 1, .snapshot_capacity = 3};

struct Scale { Count longest; Count extension; Count chunk; Count generated; };
enum class Op : std::uint8_t { Open, Prefill, Generate, Close, Abandon, Evict, Peek };
inline constexpr Count op_kinds = 7;
using Rng = std::mt19937_64;

[[nodiscard]] auto below(Rng& rng, Count bound) -> Count { return bound == 0 ? 0 : narrow<Count>(rng() % bound); }

[[nodiscard]] auto random_tokens(Rng& rng, Count count) -> std::vector<Token> {
	auto tokens = std::vector<Token>(count);
	std::ranges::generate(tokens, [&] { return narrow<Token>(rng() % 3); });
	return tokens;
}

template<Geometry G>
[[nodiscard]] auto draw_prompt(Rng& rng, World<G> const& checked, Scale scale) -> std::vector<Token> {
	auto prompt = std::vector<Token>{};
	auto const history = checked.history();
	switch (below(rng, 4)) {
	case 0: break;
	case 1:
		if (!history.empty()) { prompt = history[history.size() - 1 - below(rng, std::min<Count>(history.size(), 6))]; }
		break;
	case 2:
		if (!history.empty()) {
			auto const& origin = history[below(rng, history.size())];
			prompt = engine::kv_fake::subvec<Token>(origin, 0, below(rng, origin.size() + 1));
		}
		break;
	default:
		if (auto const slot = below(rng, model::slots); checked.phase(slot) != Phase::Free) {
			auto const seq = checked.sequence(slot);
			prompt.assign(seq.begin(), seq.end());
		}
		break;
	}
	prompt.append_range(random_tokens(rng, 1 + below(rng, scale.extension)));
	if (prompt.size() > scale.longest) { prompt.resize(scale.longest); }
	return prompt;
}

[[nodiscard]] auto draw_points(Rng& rng, Count length) -> std::vector<Point> {
	auto constexpr kinds = std::array{PointKind::SystemEnd, PointKind::LastUserStart, PointKind::GenerationStart};
	auto points = std::vector<Point>{};
	for (auto count = below(rng, 4); count > 0; --count) { points.push_back({.kind = kinds[below(rng, kinds.size())], .position = below(rng, length)}); }
	if (rng() % 2 == 0) { points.push_back({.kind = PointKind::PromptEnd, .position = length - 1}); }
	return points;
}

template<Geometry G>
auto step(Rng& rng, World<G>& checked, Op op, Scale scale) -> void {
	auto const slot = below(rng, model::slots);
	auto const phase = checked.phase(slot);
	switch (op) {
	case Op::Open:
		if (phase == Phase::Free) {
			auto prompt = draw_prompt(rng, checked, scale);
			auto const points = draw_points(rng, prompt.size());
			std::ignore = checked.open(slot, std::move(prompt), points, OpenMode::VramOnly);
		}
		return;
	case Op::Prefill: if (phase == Phase::Reading) { std::ignore = checked.prefill(slot, 1 + below(rng, scale.chunk)); } return;
	case Op::Generate: {
		auto const count = 1 + below(rng, scale.generated);
		auto const drafts = below(rng, 4);
		if (phase == Phase::Generating && checked.sequence(slot).size() + count + drafts <= kv::table_positions(G)) {
			std::ignore = checked.generate(slot, count, drafts, rng());
		}
		return;
	}
	case Op::Close: if (phase != Phase::Free) { checked.close(slot); } return;
	case Op::Abandon: if (phase != Phase::Free) { checked.abandon(slot); } return;
	case Op::Evict: std::ignore = checked.evict(1 + below(rng, G.pool_blocks / 4)); return;
	case Op::Peek: std::ignore = checked.peek(draw_prompt(rng, checked, scale)); return;
	}
}

template<Geometry G, class Wanted>
auto swarm(t::Context& ctx, std::uint64_t first, Count runs, Count ops, Scale scale, Wanted wanted) -> void {
	auto held = true;
	auto total = world::Reached{};
	for (auto seed = first; seed < first + runs; ++seed) {
		auto rng = t::generator(seed);
		auto weights = std::array<Count, op_kinds>{};
		for (auto& w : weights) { w = 1 + below(rng, 8); }
		auto checked = World<G>{};
		for (auto done = Count{0}; done < ops && !checked.failure(); ++done) {
			step(rng, checked, static_cast<Op>(engine::kv_fake::weighted_pick(rng, weights)), scale);
		}
		checked.finish();
		if (checked.failure()) { ctx.fail(std::format("seed {}: {}", seed, *checked.failure())); held = false; }
		total += checked.reached();
	}
	// Random churn can leave a free page at every insertion. Also drive the exact last-page boundary
	// whenever this workload can fill the pool while keeping one requester waiting.
	auto const pages = scale.longest / G.block_tokens;
	if (pages * (model::slots - 1) >= G.pool_blocks) {
		auto rng = t::generator(first);
		auto checked = World<G>{};
		auto free = G.pool_blocks;
		for (auto slot = Count{0}; free > 0; ++slot) {
			auto const count = std::min(pages, free);
			auto const length = count * G.block_tokens;
			ctx.expect(checked.open(slot, random_tokens(rng, length), {}, OpenMode::VramOnly) == 0 &&
			               checked.prefill(slot, length) == world::Progress::Read, "every pressure page belongs to a live reader");
			free -= count;
		}
		constexpr auto waiting = model::slots - 1;
		ctx.expect(checked.open(waiting, random_tokens(rng, 1), {}, OpenMode::VramOnly) == 0 &&
		               checked.prefill(waiting, 1) == world::Progress::Stalled, "no reader can steal a live page");
		checked.close(0);
		ctx.expect(checked.reached().direct_host == 1 && checked.prefill(waiting, 1) == world::Progress::Read,
		           "direct parking releases the reader's pages and unblocks prefill");
		checked.finish();
		if (checked.failure()) { ctx.fail(*checked.failure()); held = false; }
		total += checked.reached();
	}
	ctx.expect(held && wanted(total),
	           std::format("prefix search passed (hits={}, tail_hits={}, waits={}, saved={}, present={}, direct_host={}, evicted={}, stalls={})",
	                       total.hits, total.tail_hits, total.waits, total.saved, total.present, total.direct_host, total.evicted, total.stalls));
}

[[nodiscard]] auto everything(world::Reached const& r) -> bool {
	return r.hits > 0 && r.tail_hits > 0 && r.waits > 0 && r.saved > 0 && r.present > 0 && r.direct_host > 0 && r.evicted > 0 && r.stalls > 0;
}
[[nodiscard]] auto everything_but_tails(world::Reached const& r) -> bool {
	return r.hits > 0 && r.waits > 0 && r.saved > 0 && r.present > 0 && r.direct_host > 0 && r.evicted > 0 && r.stalls > 0;
}
[[nodiscard]] auto sharing(world::Reached const& r) -> bool {
	return r.hits > 0 && r.tail_hits > 0 && r.waits > 0 && r.saved > 0 && r.present > 0 && r.evicted > 0;
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prefix.search",
	              {
	                  t::test("tiny_pool_60_runs_seeds_1_to_60", [](t::Context& ctx) {
		                  swarm<tiny>(ctx, 1, 60, 800, {.longest = 56, .extension = 12, .chunk = 9, .generated = 8}, everything);
	                  }),
	                  t::test("unit_blocks_40_runs_seeds_101_to_140", [](t::Context& ctx) {
		                  swarm<unit>(ctx, 101, 40, 800, {.longest = 24, .extension = 6, .chunk = 5, .generated = 4}, everything_but_tails);
	                  }),
	                  t::test("wide_blocks_40_runs_seeds_201_to_240", [](t::Context& ctx) {
		                  swarm<wide>(ctx, 201, 40, 800, {.longest = 100, .extension = 30, .chunk = 20, .generated = 12}, everything);
	                  }),
	                  t::test("model_pool_3_runs_seeds_301_to_303", [](t::Context& ctx) {
		                  swarm<kv::model_geometry>(ctx, 301, 3, 300, {.longest = 6000, .extension = 2000, .chunk = 1500, .generated = 300}, sharing);
	                  }),
	              });
}
