// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.kv;
import engine.model;
import engine.sched;
import engine.sched_world;
import engine.testing;
import engine.tokenizer;

namespace {

namespace core = engine::core;
namespace kv = engine::kv;
namespace model = engine::model;
namespace sched = engine::sched;
namespace t = engine::testing;
namespace tokenizer = engine::tokenizer;
namespace world = engine::sched_world;

using core::narrow;
using kv::Count;
using kv::Geometry;
using sched::Token;

constexpr auto roomy = Geometry{.block_tokens = 4, .pool_blocks = 400, .table_blocks = 96, .snapshot_blocks = 2, .snapshot_capacity = 24};
constexpr auto tight = Geometry{.block_tokens = 4, .pool_blocks = 72, .table_blocks = 96, .snapshot_blocks = 2, .snapshot_capacity = 8};
constexpr auto small = sched::Tuning{.chunk_tokens = 16, .share = {.numerator = 1, .denominator = 4}};
inline constexpr Count cycle_bound = 40'000;

enum class Sharing : std::uint8_t { None, Some };
enum class When : std::uint8_t { Boundary, InFlight };
struct Cancel { Count cycle; When when; };
struct Plan { Count arrival; world::Script script; std::optional<Cancel> cancel; std::optional<Count> follows; };
using Rng = std::mt19937_64;

[[nodiscard]] auto below(Rng& rng, Count bound) -> Count { return narrow<Count>(rng() % bound); }
[[nodiscard]] auto chance(Rng& rng, Count percent) -> bool { return below(rng, 100) < percent; }

[[nodiscard]] auto tokens(Rng& rng, Count count) -> std::vector<Token> {
	auto drawn = std::vector<Token>(count);
	std::ranges::generate(drawn, [&] { return narrow<Token>(below(rng, world::token_range)); });
	return drawn;
}

[[nodiscard]] auto workload(Rng& rng, Sharing sharing, Count longest) -> std::vector<Plan> {
	auto const system = tokens(rng, 20 + below(rng, 30));
	auto plans = std::vector<Plan>{};
	auto const count = 16 + below(rng, 12);
	for (auto i = Count{0}; i < count; ++i) {
		auto prompt = tokens(rng, 1 + below(rng, longest));
		auto shared = std::optional<Count>{};
		if (sharing == Sharing::Some && chance(rng, 40)) {
			prompt.insert(prompt.begin(), system.begin(), system.end());
			shared = system.size();
		}
		auto const len = prompt.size();
		auto const mark = [&] -> std::optional<Count> { return chance(rng, 50) ? std::optional{below(rng, len)} : std::nullopt; };
		auto const limit =
		    chance(rng, 30) ? sched::Limit{sched::UntilContextFull{}} : sched::Limit{sched::AtMost{.tokens = 1 + below(rng, 160)}};
		auto const arrival = below(rng, 150);
		auto const cancel = chance(rng, 12)
		                        ? std::optional{Cancel{.cycle = arrival + below(rng, 60), .when = chance(rng, 50) ? When::Boundary : When::InFlight}}
		                        : std::nullopt;
		auto const follows = (sharing == Sharing::Some && i > 0 && chance(rng, 25)) ? std::optional{below(rng, i)} : std::nullopt;
		plans.push_back({.arrival = arrival,
		                 .script = {.prompt = std::move(prompt), .marks = {.system_end = shared, .last_user_start = mark(), .generation_start = mark()}, .limit = limit, .stream = rng(), .rarity = 40 + below(rng, 300)},
		                 .cancel = cancel,
		                 .follows = follows});
	}
	return plans;
}

template<Geometry G, Count VerifyRows>
[[nodiscard]] auto simulate(tokenizer::Tokenizer const& tok, std::uint64_t seed, Sharing sharing)
    -> std::pair<std::optional<std::string>, world::Reached> {
	auto rng = Rng{seed};
	auto plans = workload(rng, sharing, G.pool_blocks > 100 ? 90 : 60);
	auto run = world::World<G, VerifyRows, small>{seed ^ 0x5eedULL, sharing == Sharing::None ? world::Waits::Impossible : world::Waits::Possible};
	auto handles = std::vector<std::optional<sched::RequestHandle>>(plans.size());
	auto submitted = std::vector<bool>(plans.size());
	auto const submit = [&](Count idx) -> std::optional<std::string> {
		auto& p = plans[idx];
		if (p.follows && handles[*p.follows]) {
			auto const stored = run.finished(*handles[*p.follows]).and_then([](sched::Finished const& fin) {
				return core::match(
				    fin.ending,
				    [](sched::Stopped const& s) -> std::optional<std::vector<Token>> { return s.sequence; },
				    [](sched::Truncated const& tr) -> std::optional<std::vector<Token>> { return tr.sequence; },
				    [](sched::Cancelled const&) -> std::optional<std::vector<Token>> { return std::nullopt; });
			});
			if (stored) {
				auto prompt = *stored;
				prompt.append_range(tokens(rng, 1 + below(rng, 20)));
				auto const len = prompt.size();
				p.script.prompt = std::move(prompt);
				p.script.marks = {.system_end = plans[*p.follows].script.marks.system_end, .last_user_start = len - 1};
			}
		}
		auto const len = p.script.prompt.size();
		auto const res = run.submit(tok, p.script);
		submitted[idx] = true;
		if (!res) {
			auto const fits = core::match(
			    p.script.limit,
			    [&](sched::AtMost const& m) { return m.tokens <= sched::room<G>(len); },
			    [&](sched::UntilContextFull const&) { return sched::room<G>(len) > 0; });
			return (fits || !std::holds_alternative<sched::PromptTooLong>(res.error().cause))
			           ? std::optional<std::string>{"refused only when prompt leaves too little room"}
			           : std::nullopt;
		}
		handles[idx] = res->request;
		return std::nullopt;
	};
	auto const due = [&](Count idx, Count cycle, When when) -> std::optional<sched::RequestHandle> {
		auto const& c = plans[idx].cancel;
		return c && c->when == when && c->cycle == cycle ? handles[idx] : std::nullopt;
	};
	for (auto cycle = Count{0}; cycle < cycle_bound; ++cycle) {
		for (auto idx = Count{0}; idx < plans.size(); ++idx) {
			auto const& p = plans[idx];
			auto const earlier = p.follows.transform([&](Count f) { return handles[f]; });
			auto const ready = !p.follows || (submitted[*p.follows] && (!earlier || !*earlier || run.finished(**earlier).has_value()));
			if (!submitted[idx] && p.arrival <= cycle && ready) {
				if (auto const refused = submit(idx)) { return {*refused, run.reached()}; }
			}
			if (auto const req = due(idx, cycle, When::Boundary)) { run.cancel(*req); }
		}
		if (run.plan()) {
			for (auto idx = Count{0}; idx < plans.size(); ++idx) {
				if (auto const req = due(idx, cycle, When::InFlight)) { run.cancel(*req); }
			}
			run.settle();
		} else if (std::ranges::all_of(submitted, std::identity{}) && run.all_finished()) {
			run.check_outcomes();
			return {run.failure(), run.reached()};
		}
		if (run.failure()) { return {run.failure(), run.reached()}; }
	}
	return {"the run ends within the cycle bound (no hang)", run.reached()};
}

template<Geometry G, Count VerifyRows>
[[nodiscard]] auto sweep(t::Context& ctx, tokenizer::Tokenizer const& tok, Sharing sharing, std::uint64_t first, std::uint64_t seeds)
    -> world::Reached {
	auto total = world::Reached{};
	for (auto seed = first; seed < first + seeds; ++seed) {
		auto const [failure, reached] = simulate<G, VerifyRows>(tok, seed, sharing);
		if (failure) {
			ctx.fail(std::format("seed {} failed: {}", seed, *failure));
			return total;
		}
		total += reached;
	}
	return total;
}

}

auto main(int argc, char** argv) -> int {
	auto loaded = std::optional<tokenizer::Tokenizer>{};
	auto suite = t::Suite{"sched.sim"};
	auto const add = [&](std::string_view name, auto fn) {
		suite.add(name, [&, fn](t::Context& ctx) {
			if (!loaded) {
				auto res = tokenizer::load();
				if (!ctx.expect(res.has_value(), "tokenizer loads")) { return; }
				loaded.emplace(std::move(*res));
			}
			fn(ctx, *loaded);
		});
	};
	constexpr auto seeds = std::uint64_t{40};
	add("roomy_wide64_shared_seeds_0_to_39", [&](t::Context& ctx, tokenizer::Tokenizer const& tok) {
		auto const r = sweep<roomy, sched::max_verify_rows>(ctx, tok, Sharing::Some, 0, seeds);
		ctx.expect(r.most_live == model::slots && r.shared_cycles > 0 && r.hits > 0 && r.stops > 0 && r.lengths > 0 && r.cancels > 0,
		           "Wide-64 sweep reached full occupancy and every outcome");
	});
	add("roomy_32_rows_shared_seeds_1000_to_1039", [&](t::Context& ctx, tokenizer::Tokenizer const& tok) {
		std::ignore = sweep<roomy, 32>(ctx, tok, Sharing::Some, 1000, seeds);
	});
	add("tight_pools_pause_and_end_oversized_seeds_2000_to_3039", [&](t::Context& ctx, tokenizer::Tokenizer const& tok) {
		auto const wide = sweep<tight, sched::max_verify_rows>(ctx, tok, Sharing::Some, 2000, seeds);
		auto const alone = sweep<tight, 32>(ctx, tok, Sharing::None, 3000, seeds);
		ctx.expect(wide.pauses > 0 && alone.pauses > 0 && wide.out_of_pool + alone.out_of_pool > 0,
		           "tight sweeps hit preemption and out-of-pool termination");
	});
	return suite.run(argc, argv);
}
