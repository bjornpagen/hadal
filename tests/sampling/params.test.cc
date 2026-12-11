// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.model;
import engine.sampling;
import engine.testing;

namespace {

namespace core = engine::core;
namespace model = engine::model;
namespace s = engine::sampling;
namespace t = engine::testing;
using s::Candidate, s::Defaults, s::Greedy, s::ParamError, s::ParamErrorKind, s::Params, s::PresenceSet, s::ReplyMode, s::Request, s::Sample;

constexpr auto fresh = std::uint64_t{0x5eed'0000'0000'0001};

// Independent specification of `parse`, separate from `src/sampling/params.cc`.
[[nodiscard]] constexpr auto in_range(double v, double hi) -> bool { return v >= 0.0 && v <= hi; }

[[nodiscard]] constexpr auto expected_error(double temp, double top_p) -> std::optional<ParamErrorKind> {
	if (!in_range(temp, 2.0)) { return ParamErrorKind::TemperatureOutOfRange; }
	if (!in_range(top_p, 1.0)) { return ParamErrorKind::TopPOutOfRange; }
	return std::nullopt;
}

[[nodiscard]] constexpr auto parse_all(double temp, std::int64_t top_k, double top_p, double min_p) -> core::Result<Params, ParamError> {
	return s::parse(Request{.temperature = temp, .top_p = top_p},
	                Defaults{.temperature = 1.0, .top_k = top_k, .top_p = 0.5, .min_p = min_p}, fresh);
}

[[nodiscard]] constexpr auto sample_of(core::Result<Params, ParamError> const& parsed) -> std::optional<Sample> {
	return parsed ? core::alternative<Sample>(*parsed).transform([](Sample const& v) { return v; }) : std::nullopt;
}

[[nodiscard]] constexpr auto agrees_with_spec(double temp, std::int64_t top_k, double top_p, double min_p) -> bool {
	auto const parsed = parse_all(temp, top_k, top_p, min_p);
	if (auto const err = expected_error(temp, top_p)) { return !parsed && parsed.error().kind == *err; }
	if (!parsed) { return false; }
	if (temp == 0.0 || top_k == 1 || top_p == 0.0) { return std::holds_alternative<Greedy>(*parsed); }
	auto const sample = sample_of(parsed);
	return sample && sample->temperature() == temp && sample->top_k() == top_k && sample->min_p() == min_p &&
	       sample->top_p() == (top_p == 1.0 ? std::optional<double>{} : std::optional{top_p}) && sample->seed() == fresh;
}

static_assert(!std::copy_constructible<PresenceSet> && !std::is_copy_assignable_v<PresenceSet> && std::movable<PresenceSet>,
              "PresenceSet is uniquely owned per assistant reply");
static_assert(s::defaults_for(ReplyMode::Thinking) == Defaults{.temperature = 1.0, .top_k = 20, .top_p = 0.95, .min_p = 0.0, .presence_penalty = 0.0} &&
              s::thinking_defaults == s::defaults_for(ReplyMode::Thinking) &&
              s::defaults_for(ReplyMode::NonThinking) == Defaults{.temperature = 0.7, .top_k = 20, .top_p = 0.80, .min_p = 0.0, .presence_penalty = 1.5} &&
              s::instruct_defaults == s::defaults_for(ReplyMode::NonThinking) &&
              s::presence_penalty_of(s::params_for(ReplyMode::Thinking, fresh)) == 0.0 &&
              s::presence_penalty_of(s::params_for(ReplyMode::NonThinking, fresh + 1)) == 1.5 &&
              s::presence_penalty_of(Params{Greedy{}}) == 0.0 &&
              ParamError{ParamErrorKind::TemperatureOutOfRange}.retry() == core::Retry::Permanent &&
              ParamError{ParamErrorKind::TopPOutOfRange}.retry() == core::Retry::Permanent);

static_assert([] {
	auto ok = true;
	for (auto k = std::int64_t{1}; k <= 64; ++k) { ok = ok && agrees_with_spec(0.7, k, 0.9, 0.05); }
	for (auto const e : std::array<std::uint64_t, 4>{0, 1, 0x8000'0000'0000'0000ULL, ~std::uint64_t{0}}) {
		auto const got = sample_of(s::parse({}, s::thinking_defaults, e));
		ok = ok && got.has_value() && got->seed() == e;
	}
	auto constexpr defs = Defaults{.temperature = 0.3, .top_k = 7, .top_p = 0.6, .min_p = 0.1};
	auto const d = sample_of(s::parse({}, defs, fresh));
	auto const m = sample_of(s::parse({.temperature = 1.5, .top_p = std::nullopt}, defs, fresh));
	auto const r = s::rule(parse_all(0.6, 33, 0.9, 0.25).value(), 3);
	auto const ro = s::rule(parse_all(0.6, 33, 1.0, 0.0).value(), 0);
	auto const rg = s::rule(Params{Greedy{}}, 5);
	return ok && d && d->temperature() == 0.3 && d->top_k() == 7 && d->top_p() == std::optional{0.6} && d->min_p() == 0.1 && m &&
	       m->temperature() == 1.5 && m->top_k() == 7 && m->top_p() == std::optional{0.6} && m->min_p() == 0.1 && r.seed == fresh &&
	       r.request == 3U && r.filter.temperature == 0.6 && r.filter.top_k == 33 && r.filter.top_p == 0.9 && r.filter.min_p == 0.25 &&
	       r.filter.nucleus == s::Nucleus::On && ro.filter.nucleus == s::Nucleus::Off && rg.filter.top_k == 1 && rg.request == 5U;
}());

[[nodiscard]] auto edge_doubles(double low, double high) -> std::array<double, 15> {
	auto constexpr inf = std::numeric_limits<double>::infinity();
	return {-inf, std::numeric_limits<double>::lowest(), -1.0, std::nextafter(low, -inf), low, std::nextafter(low, inf),
	        std::numeric_limits<double>::denorm_min(), 0.5, std::nextafter(high, -inf), high, std::nextafter(high, inf), high + 1.0,
	        std::numeric_limits<double>::max(), inf, std::numeric_limits<double>::quiet_NaN()};
}

auto every_edge_combination_agrees(t::Context& ctx) -> void {
	for (auto const temp : edge_doubles(0.0, 2.0)) {
		for (auto const top_k : std::array<std::int64_t, 5>{1, 2, 20, 63, 64}) {
			for (auto const top_p : edge_doubles(0.0, 1.0)) {
				for (auto const min_p : {0.0, std::numeric_limits<double>::denorm_min(), 0.5, 1.0}) {
					if (!ctx.expect(agrees_with_spec(temp, top_k, top_p, min_p), "edge combination agrees")) { return; }
				}
			}
		}
	}
}

auto random_requests_agree(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto wide = std::uniform_real_distribution<double>{-0.5, 2.5};
	auto choice = std::uniform_int_distribution<int>{0, 3};
	auto top_k = std::uniform_int_distribution<std::int64_t>{1, 64};
	auto min_p = std::uniform_real_distribution<double>{0.0, 1.0};
	auto const snap = [&](double v) {
		auto const c = choice(rng);
		return c < 3 ? static_cast<double>(c) : v;
	};
	for (auto round = 0; round < 200'000; ++round) {
		if (!ctx.expect(agrees_with_spec(snap(wide(rng)), top_k(rng), snap(wide(rng)), min_p(rng)), "random request agrees")) { return; }
	}
}

auto presence_set_isolates_turns_and_penalizes_once(t::Context& ctx) -> void {
	auto const toks = std::array{s::Token{0}, s::Token{42'123}, core::narrow<s::Token>(model::vocab - 1)};
	auto turn = std::optional<PresenceSet>{};
	turn.emplace();
	ctx.expect(turn->empty() && std::ranges::none_of(toks, [&](s::Token tok) { return turn->contains(tok); }), "fresh set empty");
	for (auto const tok : {toks[0], toks[0], toks[1], toks[1], toks[1], toks[2]}) { turn->record(tok); }
	ctx.expect(turn->count() == 3 && std::ranges::all_of(toks, [&](s::Token tok) { return turn->contains(tok); }) &&
	               !turn->contains(core::narrow<s::Token>(model::vocab)),
	           "presence counts each seen token once");
	auto const base = std::array{Candidate{.logit = 5.0F, .id = static_cast<int>(toks[1])}, Candidate{.logit = 4.2F, .id = 7},
	                             Candidate{.logit = 3.0F, .id = static_cast<int>(toks[0])}};
	auto thinking = base;
	turn->apply_penalty(thinking, 0.0F);
	ctx.expect(std::cmp_equal(thinking[0].id, toks[1]) && thinking[0].logit == 5.0F, "zero penalty leaves logits intact");
	auto direct = base;
	turn->apply_penalty(direct, 1.5F);
	ctx.expect(std::ranges::is_sorted(direct, s::ranks_before) && direct[0].id == 7 && direct[0].logit == 4.2F &&
	               std::cmp_equal(direct[1].id, toks[1]) && direct[1].logit == 3.5F && std::cmp_equal(direct[2].id, toks[0]) &&
	               direct[2].logit == 1.5F,
	           "1.5 penalty subtracts once and re-sorts");
	// Reset-by-destruction for a new reply (or post-tool reply): zero leakage from prior turn.
	turn.emplace();
	auto post_tool = base;
	turn->apply_penalty(post_tool, 1.5F);
	ctx.expect(turn->empty() && std::ranges::none_of(toks, [&](s::Token tok) { return turn->contains(tok); }) &&
	               std::cmp_equal(post_tool[0].id, toks[1]) && post_tool[0].logit == 5.0F,
	           "new turn PresenceSet has zero leakage");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.params",
	              {
	                  t::test("every_edge_combination_agrees", every_edge_combination_agrees),
	                  t::test("random_requests_agree_seed_1", [](t::Context& ctx) { random_requests_agree(ctx, 1); }),
	                  t::test("random_requests_agree_seed_2", [](t::Context& ctx) { random_requests_agree(ctx, 2); }),
	                  t::test("presence_set_isolates_turns_and_penalizes_once", presence_set_isolates_turns_and_penalizes_once),
	              });
}
