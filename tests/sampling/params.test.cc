// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.model;
import engine.sampling;
import engine.testing;

namespace {

namespace model = engine::model;
namespace t = engine::testing;

using engine::sampling::Candidate;
using engine::sampling::Defaults;
using engine::sampling::Greedy;
using engine::sampling::ParamError;
using engine::sampling::ParamErrorKind;
using engine::sampling::Params;
using engine::sampling::PresenceSet;
using engine::sampling::ReplyMode;
using engine::sampling::Request;
using engine::sampling::Sample;

static_assert(engine::sampling::parse({}, engine::sampling::thinking_defaults, 0).has_value());
static_assert(engine::sampling::parse({}, engine::sampling::instruct_defaults, 0).has_value());
static_assert(engine::sampling::thinking_defaults == engine::sampling::defaults_for(ReplyMode::Thinking));
static_assert(engine::sampling::instruct_defaults == engine::sampling::defaults_for(ReplyMode::NonThinking));
static_assert(!std::copy_constructible<PresenceSet> && !std::is_copy_assignable_v<PresenceSet>,
              "PresenceSet is uniquely owned per assistant reply");
static_assert(std::movable<PresenceSet>);

constexpr auto fresh = std::uint64_t{0x5eed'0000'0000'0001};

// The specification of each field, written independently of `parse`.
[[nodiscard]] auto temperature_ok(double value) -> bool {
	return !std::isnan(value) && value >= 0.0 && value <= 2.0;
}

[[nodiscard]] auto unit_ok(double value) -> bool {
	return !std::isnan(value) && value >= 0.0 && value <= 1.0;
}

[[nodiscard]] auto expected_error(double temperature, double top_p) -> std::optional<ParamErrorKind> {
	if (!temperature_ok(temperature)) {
		return ParamErrorKind::TemperatureOutOfRange;
	}
	if (!unit_ok(top_p)) {
		return ParamErrorKind::TopPOutOfRange;
	}
	return std::nullopt;
}

/** A request's temperature and top_p, under defaults whose top-k and min-p are the ones every request then uses. */
[[nodiscard]] auto parse_all(double temperature, std::int64_t top_k, double top_p, double min_p) -> engine::core::Result<Params, ParamError> {
	return engine::sampling::parse(Request{.temperature = temperature, .top_p = top_p},
	                               Defaults{.temperature = 1.0, .top_k = top_k, .top_p = 0.5, .min_p = min_p}, fresh);
}

[[nodiscard]] auto sample_of(engine::core::Result<Params, ParamError> const& parsed) -> std::optional<Sample> {
	if (!parsed || !std::holds_alternative<Sample>(*parsed)) {
		return std::nullopt;
	}
	return std::get<Sample>(*parsed);
}

// Accepted exactly when the specification accepts, refused with the first failing field's kind otherwise, and an
// accepted request is greedy exactly when its distribution is a point mass by construction.
[[nodiscard]] auto agrees_with_specification(double temperature, std::int64_t top_k, double top_p, double min_p) -> bool {
	auto const parsed = parse_all(temperature, top_k, top_p, min_p);
	auto const error = expected_error(temperature, top_p);
	if (error) {
		return !parsed && parsed.error().kind == *error;
	}
	if (!parsed) {
		return false;
	}
	auto const point_mass = temperature == 0.0 || top_k == 1 || top_p == 0.0;
	if (point_mass) {
		return std::holds_alternative<Greedy>(*parsed);
	}
	auto const sample = sample_of(parsed);
	return sample.has_value() && sample->temperature() == temperature && sample->top_k() == top_k && sample->min_p() == min_p &&
	       sample->top_p() == (top_p == 1.0 ? std::optional<double>{} : std::optional{top_p}) && sample->seed() == fresh;
}

[[nodiscard]] auto edge_doubles(double low, double high) -> std::vector<double> {
	auto constexpr infinity = std::numeric_limits<double>::infinity();
	return {
	    -infinity,
	    std::numeric_limits<double>::lowest(),
	    -1.0,
	    std::nextafter(low, -infinity),
	    low,
	    std::nextafter(low, infinity),
	    std::numeric_limits<double>::denorm_min(),
	    0.5,
	    std::nextafter(high, -infinity),
	    high,
	    std::nextafter(high, infinity),
	    high + 1.0,
	    std::numeric_limits<double>::max(),
	    infinity,
	    std::numeric_limits<double>::quiet_NaN(),
	};
}

auto every_edge_combination_agrees(t::Context& ctx) -> void {
	auto const temperatures = edge_doubles(0.0, 2.0);
	auto const units = edge_doubles(0.0, 1.0);
	// Top-k and min-p come from the program's defaults, so only their valid values are generated.
	auto const top_ks = std::array<std::int64_t, 5>{1, 2, 20, 63, 64};
	auto const min_ps = std::array{0.0, std::numeric_limits<double>::denorm_min(), 0.5, 1.0};
	for (auto const temperature : temperatures) {
		for (auto const top_k : top_ks) {
			for (auto const top_p : units) {
				for (auto const min_p : min_ps) {
					if (!ctx.expect(agrees_with_specification(temperature, top_k, top_p, min_p),
					                "edge combination agrees with specification")) {
						return;
					}
				}
			}
		}
	}
}

auto every_top_k_agrees(t::Context& ctx) -> void {
	for (auto top_k = std::int64_t{1}; top_k <= 64; ++top_k) {
		ctx.expect(agrees_with_specification(0.7, top_k, 0.9, 0.05), "top_k agrees with specification");
	}
}

auto random_requests_agree(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto wide = std::uniform_real_distribution<double>{-0.5, 2.5};
	auto choice = std::uniform_int_distribution<int>{0, 3};
	auto top_k = std::uniform_int_distribution<std::int64_t>{1, 64};
	auto min_p = std::uniform_real_distribution<double>{0.0, 1.0};
	auto const snap = [&](double value) {
		// Boundaries are where specifications and code part ways, so they are drawn often.
		switch (choice(generator)) {
		case 0:
			return 0.0;
		case 1:
			return 1.0;
		case 2:
			return 2.0;
		default:
			return value;
		}
	};
	for (auto round = 0; round < 200'000; ++round) {
		if (!ctx.expect(agrees_with_specification(snap(wide(generator)), top_k(generator), snap(wide(generator)), min_p(generator)),
		                "random request agrees with specification")) {
			return;
		}
	}
}

auto absent_fields_take_the_defaults(t::Context& ctx) -> void {
	auto constexpr defaults = Defaults{.temperature = 0.3, .top_k = 7, .top_p = 0.6, .min_p = 0.1};
	auto const parsed = engine::sampling::parse({}, defaults, fresh);
	auto const sample = sample_of(parsed);
	auto const mixed = sample_of(engine::sampling::parse(Request{.temperature = 1.5, .top_p = std::nullopt}, defaults, fresh));
	ctx.expect(sample.has_value(), "defaults parse to Sample");
	if (sample) {
		ctx.expect_eq(sample->temperature(), 0.3);
		ctx.expect_eq(sample->top_k(), 7);
		ctx.expect_eq(sample->top_p(), std::optional{0.6});
		ctx.expect_eq(sample->min_p(), 0.1);
	}
	ctx.expect(mixed.has_value(), "mixed request parses to Sample");
	if (mixed) {
		ctx.expect_eq(mixed->temperature(), 1.5);
		ctx.expect_eq(mixed->top_k(), 7);
		ctx.expect_eq(mixed->top_p(), std::optional{0.6});
		ctx.expect_eq(mixed->min_p(), 0.1);
	}
}

auto the_seed_is_always_fresh(t::Context& ctx) -> void {
	for (auto const entropy : std::array<std::uint64_t, 4>{0, 1, 0x8000'0000'0000'0000ULL, ~std::uint64_t{0}}) {
		auto const sample = sample_of(engine::sampling::parse({}, engine::sampling::thinking_defaults, entropy));
		ctx.expect(sample.has_value(), "thinking defaults parse to Sample");
		if (sample) {
			ctx.expect_eq(sample->seed(), entropy);
		}
	}
}

auto every_error_is_permanent(t::Context& ctx) -> void {
	for (auto const kind : std::array{ParamErrorKind::TemperatureOutOfRange, ParamErrorKind::TopPOutOfRange}) {
		ctx.expect_eq(ParamError{.kind = kind}.retry(), engine::core::Retry::Permanent);
	}
}

// The device form keeps the parameters it was made from, and greedy keeps exactly one candidate.
auto rules_carry_the_parameters(t::Context& ctx) -> void {
	auto const sampled = parse_all(0.6, 33, 0.9, 0.25);
	auto const nucleus_off = parse_all(0.6, 33, 1.0, 0.0);
	if (!ctx.expect(sampled.has_value() && nucleus_off.has_value(), "sample params parse")) {
		return;
	}
	auto const rule = engine::sampling::rule(*sampled, 3);
	auto const off = engine::sampling::rule(*nucleus_off, 0);
	auto const greedy = engine::sampling::rule(Params{Greedy{}}, 5);
	ctx.expect_eq(rule.seed, fresh);
	ctx.expect_eq(rule.request, std::uint32_t{3});
	ctx.expect_eq(rule.filter.temperature, 0.6);
	ctx.expect_eq(rule.filter.top_k, 33);
	ctx.expect_eq(rule.filter.top_p, 0.9);
	ctx.expect_eq(rule.filter.min_p, 0.25);
	ctx.expect_eq(rule.filter.nucleus, engine::sampling::Nucleus::On);
	ctx.expect_eq(off.filter.nucleus, engine::sampling::Nucleus::Off);
	ctx.expect_eq(greedy.filter.top_k, 1);
	ctx.expect_eq(greedy.request, std::uint32_t{5});
}

auto reply_mode_profiles_match_qwen4_spec(t::Context& ctx) -> void {
	auto constexpr thinking = engine::sampling::defaults_for(ReplyMode::Thinking);
	auto constexpr non_thinking = engine::sampling::defaults_for(ReplyMode::NonThinking);

	ctx.expect_eq(thinking.temperature, 1.0);
	ctx.expect_eq(thinking.top_p, 0.95);
	ctx.expect_eq(thinking.top_k, std::int64_t{20});
	ctx.expect_eq(thinking.min_p, 0.0);
	ctx.expect_eq(thinking.presence_penalty, 0.0);
	ctx.expect(thinking == engine::sampling::thinking_defaults, "thinking_defaults equals defaults_for(Thinking)");

	ctx.expect_eq(non_thinking.temperature, 0.7);
	ctx.expect_eq(non_thinking.top_p, 0.80);
	ctx.expect_eq(non_thinking.top_k, std::int64_t{20});
	ctx.expect_eq(non_thinking.min_p, 0.0);
	ctx.expect_eq(non_thinking.presence_penalty, 1.5);
	ctx.expect(non_thinking == engine::sampling::instruct_defaults, "instruct_defaults equals defaults_for(NonThinking)");

	auto const think_params = engine::sampling::params_for(ReplyMode::Thinking, fresh);
	auto const direct_params = engine::sampling::params_for(ReplyMode::NonThinking, fresh + 1);
	ctx.expect_eq(engine::sampling::presence_penalty_of(think_params), 0.0);
	ctx.expect_eq(engine::sampling::presence_penalty_of(direct_params), 1.5);
	ctx.expect_eq(engine::sampling::presence_penalty_of(Params{Greedy{}}), 0.0);
}

auto presence_set_isolates_turns_and_penalizes_once(t::Context& ctx) -> void {
	auto const first_tok = engine::sampling::Token{0};
	auto const mid_tok = engine::sampling::Token{42'123};
	auto const last_tok = engine::core::narrow<engine::sampling::Token>(model::vocab - 1);

	auto turn_presence = std::optional<PresenceSet>{};
	turn_presence.emplace();
	ctx.expect(turn_presence->empty(), "fresh PresenceSet is empty");
	ctx.expect(!turn_presence->contains(first_tok), "unseen token 0 absent");
	ctx.expect(!turn_presence->contains(mid_tok), "unseen middle token absent");
	ctx.expect(!turn_presence->contains(last_tok), "unseen boundary token absent");

	// Repeated recordings of one token count once (presence, not frequency).
	turn_presence->record(first_tok);
	turn_presence->record(first_tok);
	turn_presence->record(mid_tok);
	turn_presence->record(mid_tok);
	turn_presence->record(mid_tok);
	turn_presence->record(last_tok);
	ctx.expect_eq(turn_presence->count(), std::size_t{3});
	ctx.expect(turn_presence->contains(first_tok), "recorded token 0 present");
	ctx.expect(turn_presence->contains(mid_tok), "recorded middle token present");
	ctx.expect(turn_presence->contains(last_tok), "recorded vocab-1 token present");
	ctx.expect(!turn_presence->contains(engine::core::narrow<engine::sampling::Token>(model::vocab)), "out-of-vocab token absent");

	// Thinking mode (penalty = 0.0) leaves candidates untouched.
	auto thinking_cands = std::array{
	    Candidate{.logit = 5.0F, .id = static_cast<int>(mid_tok)},
	    Candidate{.logit = 4.2F, .id = 7},
	    Candidate{.logit = 3.0F, .id = static_cast<int>(first_tok)},
	};
	turn_presence->apply_penalty(thinking_cands, 0.0F);
	ctx.expect_eq(thinking_cands[0].id, static_cast<int>(mid_tok));
	ctx.expect_eq(thinking_cands[0].logit, 5.0F);

	// NonThinking mode (penalty = 1.5) subtracts 1.5 once from every seen token and re-sorts under ranks_before.
	auto direct_cands = thinking_cands;
	turn_presence->apply_penalty(direct_cands, 1.5F);
	ctx.expect(std::ranges::is_sorted(direct_cands, engine::sampling::ranks_before), "penalized candidates stay sorted by ranks_before");
	ctx.expect_eq(direct_cands[0].id, 7);
	ctx.expect_eq(direct_cands[0].logit, 4.2F);
	ctx.expect_eq(direct_cands[1].id, static_cast<int>(mid_tok));
	ctx.expect_eq(direct_cands[1].logit, 3.5F);
	ctx.expect_eq(direct_cands[2].id, static_cast<int>(first_tok));
	ctx.expect_eq(direct_cands[2].logit, 1.5F);

	// Reset-by-destruction for a new assistant reply (or post-tool assistant reply): zero leakage from prior turn.
	turn_presence.emplace();
	ctx.expect(turn_presence->empty(), "new turn PresenceSet starts completely empty");
	ctx.expect(!turn_presence->contains(first_tok), "prior turn token 0 does not leak");
	ctx.expect(!turn_presence->contains(mid_tok), "prior turn middle token does not leak");
	ctx.expect(!turn_presence->contains(last_tok), "prior turn boundary token does not leak");
	auto post_tool_cands = thinking_cands;
	turn_presence->apply_penalty(post_tool_cands, 1.5F);
	ctx.expect_eq(post_tool_cands[0].id, static_cast<int>(mid_tok));
	ctx.expect_eq(post_tool_cands[0].logit, 5.0F);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.params",
	              {
	                  t::test("every_edge_combination_agrees", every_edge_combination_agrees),
	                  t::test("every_top_k_agrees", every_top_k_agrees),
	                  t::test("random_requests_agree_seed_1", [](t::Context& ctx) { random_requests_agree(ctx, 1); }),
	                  t::test("random_requests_agree_seed_2", [](t::Context& ctx) { random_requests_agree(ctx, 2); }),
	                  t::test("absent_fields_take_defaults", absent_fields_take_the_defaults),
	                  t::test("seed_is_always_fresh", the_seed_is_always_fresh),
	                  t::test("every_error_is_permanent", every_error_is_permanent),
	                  t::test("rules_carry_parameters", rules_carry_the_parameters),
	                  t::test("reply_mode_profiles_match_qwen4_spec", reply_mode_profiles_match_qwen4_spec),
	                  t::test("presence_set_isolates_turns_and_penalizes_once", presence_set_isolates_turns_and_penalizes_once),
	              });
}
