// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.model;
import engine.sampling;
import engine.testing;

namespace {

namespace model = engine::model;
namespace t = engine::testing;

static_assert(engine::sampling::top_k_bound == 2 * engine::sampling::warp_lanes);
static_assert(engine::sampling::top_k_bound == 64);

using engine::sampling::Candidate;
using engine::sampling::Defaults;
using engine::sampling::Greedy;
using engine::sampling::Params;
using engine::sampling::Request;
using engine::sampling::Rule;
using engine::sampling::Survivors;
using engine::sampling::Verdict;

// A distribution over ids 0..n-1 with the given integer weights, out of their sum.
[[nodiscard]] auto counted(std::span<int const> weights, std::span<int const> ids) -> Survivors {
	auto distribution = Survivors{};
	distribution.count = static_cast<int>(weights.size());
	for (auto index = 0; index < distribution.count; ++index) {
		distribution.id[index] = ids[static_cast<std::size_t>(index)];
		distribution.weight[index] = weights[static_cast<std::size_t>(index)];
		distribution.total += distribution.weight[index];
	}
	return distribution;
}

// Every way to split `total` units over `parts` tokens.
[[nodiscard]] auto compositions(int total, int parts) -> std::vector<std::vector<int>> {
	if (parts == 1) {
		return {{total}};
	}
	auto all = std::vector<std::vector<int>>{};
	for (auto first = 0; first <= total; ++first) {
		for (auto rest : compositions(total - first, parts - 1)) {
			rest.insert(rest.begin(), first);
			all.push_back(std::move(rest));
		}
	}
	return all;
}

[[nodiscard]] auto weight_of(Survivors const& distribution, int id) -> double {
	for (auto index = 0; index < distribution.count; ++index) {
		if (distribution.id[index] == id) {
			return distribution.weight[index];
		}
	}
	return 0.0;
}

[[nodiscard]] auto units(Survivors const& distribution, int id) -> std::int64_t {
	return static_cast<std::int64_t>(engine::sampling::probability_of(distribution, id) * 8.0);
}

// With p and q in eighths every quantity is exact in binary64, so the output distribution of the rule (accept x with
// probability min(1, p(x)/q(x)), else draw from the engine's residual) is computed in integers and must equal p
// exactly: q(x) min(1, p/q) = min(p, q)(x), the rejection mass is the sum of (q - p)+, and so
// out(y) * C = C min(p, q)(y) + (sum (q - p)+) c(y), with c the residual's weights and C their total, in eighths.
// q is zero outside its own ids: over three ids, token 3 lies outside the draft vocabulary.
[[nodiscard]] auto output_is_exactly_p(Survivors const& target, Survivors const& draft) -> bool {
	auto const rest = engine::sampling::residual(target, draft);
	auto const rejected_mass = std::ranges::fold_left(
	    std::views::iota(0, 4) | std::views::transform([&](int id) { return std::max<std::int64_t>(0, units(draft, id) - units(target, id)); }),
	    std::int64_t{0}, std::plus{});
	auto const rest_total = static_cast<std::int64_t>(rest.total * 8.0);
	for (auto id = 0; id < 4; ++id) {
		auto const kept = std::min(units(target, id), units(draft, id));
		if (rest_total == 0) {
			if (rejected_mass != 0 || kept != units(target, id)) {
				return false;
			}
			continue;
		}
		auto const rest_units = static_cast<std::int64_t>(weight_of(rest, id) * 8.0);
		if (rest_total * kept + rejected_mass * rest_units != rest_total * units(target, id)) {
			return false;
		}
	}
	return true;
}

// The judge realizes that rule: it accepts exactly the uniforms with u q(x) < p(x) (all of them when p(x) >= q(x)),
// and on rejection draws the residual's token with the residual uniform.
[[nodiscard]] auto judge_realizes_the_rule(Survivors const& target, Survivors const& draft, std::span<double const> uniforms) -> bool {
	auto const rest = engine::sampling::residual(target, draft);
	for (auto index = 0; index < draft.count; ++index) {
		if (draft.weight[index] == 0.0) {
			continue;
		}
		auto const token = draft.id[index];
		auto const p = engine::sampling::probability_of(target, token);
		auto const q = draft.weight[index] / draft.total;
		for (auto const u : uniforms) {
			auto const judgement = engine::sampling::judge(target, draft, index, u, u);
			auto const accept = p >= q ? true : u * q < p;
			if ((judgement.verdict == Verdict::Accept) != accept ||
			    judgement.token != (accept ? token : rest.id[engine::sampling::pick(rest, u)])) {
				return false;
			}
		}
	}
	return true;
}

auto exhaustive_eighths(t::Context& ctx) -> void {
	auto const targets = compositions(8, 4);
	auto const full_drafts = compositions(8, 4);
	auto const narrow_drafts = compositions(8, 3);
	auto uniforms = std::vector<double>{0.0, 1.0 - 0x1p-53};
	for (auto numerator = 1; numerator < 8; ++numerator) {
		for (auto denominator = numerator + 1; denominator <= 8; ++denominator) {
			auto const ratio = static_cast<double>(numerator) / denominator;
			uniforms.insert(uniforms.end(), {std::nextafter(ratio, 0.0), ratio, std::nextafter(ratio, 1.0)});
		}
	}
	constexpr auto ids = std::array{0, 1, 2, 3};
	constexpr auto shuffled = std::array{2, 0, 3, 1};
	for (auto const& p : targets) {
		auto const target = counted(p, shuffled);
		for (auto const& q : full_drafts) {
			auto const draft = counted(q, ids);
			if (!ctx.expect(output_is_exactly_p(target, draft) && judge_realizes_the_rule(target, draft, uniforms),
			                "full draft matches exact target distribution")) {
				return;
			}
		}
		for (auto const& q : narrow_drafts) {
			auto const draft = counted(q, std::span{ids}.first(3));
			if (!ctx.expect(output_is_exactly_p(target, draft) && judge_realizes_the_rule(target, draft, uniforms),
			                "narrow draft matches exact target distribution")) {
				return;
			}
		}
	}
}

[[nodiscard]] auto sorted_candidates(std::span<float const> logits, std::span<int const> ids) -> std::vector<Candidate> {
	auto candidates = std::views::zip(logits, ids) |
	                  std::views::transform([](auto const& pair) {
		                  return Candidate{.logit = std::get<0>(pair), .id = std::get<1>(pair)};
	                  }) |
	                  std::ranges::to<std::vector>();
	std::ranges::sort(candidates, engine::sampling::ranks_before);
	candidates.resize(std::min(candidates.size(), std::size_t{engine::sampling::top_k_bound}));
	return candidates;
}

// Over real distributions from logits, with the drafter restricted to two thirds of the vocabulary, the output
// distribution computed from the rule's parts equals p to rounding.
auto real_distributions_recover_p(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto logit = std::uniform_real_distribution<float>{-6.0F, 6.0F};
	auto unit = std::uniform_real_distribution<double>{0.05, 1.0};
	auto top_k = std::uniform_int_distribution<int>{2, 64};
	auto const all_ids = std::views::iota(0, 200) | std::ranges::to<std::vector>();
	auto const draft_ids = all_ids | std::views::filter([](int id) { return id % 3 != 0; }) | std::ranges::to<std::vector>();
	for (auto round = 0; round < 3'000; ++round) {
		// The model's top-k is a default, so a test varies it through the defaults.
		auto const defaults = Defaults{.temperature = 1.0, .top_k = top_k(generator), .top_p = 1.0, .min_p = 0.0};
		auto const params =
		    engine::sampling::parse(Request{.temperature = 2.0 * unit(generator), .top_p = unit(generator)}, defaults, 0).value();
		auto const filter = engine::sampling::rule(params, 0).filter;
		auto target_logits = std::vector<float>(all_ids.size());
		std::ranges::generate(target_logits, [&] { return logit(generator); });
		auto draft_logits = std::vector<float>(draft_ids.size());
		std::ranges::generate(draft_logits, [&] { return logit(generator); });
		auto const target = engine::sampling::survivors(sorted_candidates(target_logits, all_ids), filter);
		auto const draft = engine::sampling::survivors(sorted_candidates(draft_logits, draft_ids), filter);
		auto const rest = engine::sampling::residual(target, draft);
		auto rejected = 0.0;
		auto output = std::vector<double>(all_ids.size(), 0.0);
		for (auto index = 0; index < draft.count; ++index) {
			auto const token = draft.id[index];
			auto const q = draft.weight[index] / draft.total;
			auto const p = engine::sampling::probability_of(target, token);
			output[static_cast<std::size_t>(token)] += std::min(p, q);
			rejected += q - std::min(p, q);
		}
		for (auto index = 0; index < rest.count; ++index) {
			output[static_cast<std::size_t>(rest.id[index])] += rest.total > 0.0 ? rejected * rest.weight[index] / rest.total : 0.0;
		}
		for (auto const id : all_ids) {
			if (!ctx.expect_near(output[static_cast<std::size_t>(id)], engine::sampling::probability_of(target, id), 1e-12)) {
				return;
			}
		}
	}
}

// Greedy targets and drafts are point masses, and verification is exactly argmax match: accept when the draft is the
// target's argmax, otherwise the argmax replaces it.
auto greedy_is_argmax_match(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto logit = std::uniform_int_distribution<int>{-3, 3};
	auto token = std::uniform_int_distribution<int>{0, 7};
	auto unit = std::uniform_real_distribution<double>{0.0, 1.0};
	auto logits = std::array<float, 8>{};
	for (auto round = 0; round < 100'000; ++round) {
		std::ranges::generate(logits, [&] { return static_cast<float>(logit(generator)); });
		auto const target = engine::sampling::survivors(Params{Greedy{}}, logits);
		auto const argmax = static_cast<int>(std::ranges::max_element(logits) - logits.begin());
		auto const drafted = token(generator);
		auto const judgement = engine::sampling::judge(target, engine::sampling::point_mass(drafted), 0, unit(generator), unit(generator));
		if (!ctx.expect_eq(target.count, 1) || !ctx.expect_eq(target.id[0], argmax) ||
		    !ctx.expect_eq(judgement.verdict == Verdict::Accept, drafted == argmax) || !ctx.expect_eq(judgement.token, argmax)) {
			return;
		}
	}
}

// A toy model: the next token's logits depend on the previous token. The target scores all six tokens; the drafter
// scores only tokens 0..3, its draft vocabulary.
struct Toy {
	std::array<std::array<float, 6>, 6> target;
	std::array<std::array<float, 4>, 6> draft;
};

[[nodiscard]] auto toy(std::uint64_t seed) -> Toy {
	auto generator = t::generator(seed);
	auto logit = std::uniform_real_distribution<float>{-2.0F, 2.0F};
	auto model = Toy{};
	for (auto& row : model.target) {
		std::ranges::generate(row, [&] { return logit(generator); });
	}
	for (auto& row : model.draft) {
		std::ranges::generate(row, [&] { return logit(generator); });
	}
	return model;
}

constexpr auto toy_ids = std::array{0, 1, 2, 3, 4, 5};

[[nodiscard]] auto toy_target(Toy const& model, Rule const& rule, int previous) -> Survivors {
	return engine::sampling::survivors(sorted_candidates(model.target[static_cast<std::size_t>(previous)], toy_ids), rule.filter);
}

[[nodiscard]] auto toy_draft(Toy const& model, Rule const& rule, int previous) -> Survivors {
	return engine::sampling::survivors(sorted_candidates(model.draft[static_cast<std::size_t>(previous)], std::span{toy_ids}.first(4)),
	                                   rule.filter);
}

struct ToyTables {
	std::array<Survivors, 6> target;
	std::array<Survivors, 6> draft;
};

[[nodiscard]] auto toy_tables(Toy const& model, Rule const& rule) -> ToyTables {
	auto tables = ToyTables{};
	for (auto row = 0; row < 6; ++row) {
		tables.target[static_cast<std::size_t>(row)] = toy_target(model, rule, row);
		tables.draft[static_cast<std::size_t>(row)] = toy_draft(model, rule, row);
	}
	return tables;
}

// Speculative decoding of the toy model from `context` at `position` until `length` tokens are out, three drafts per
// cycle, every draw keyed as the device keys it.
[[nodiscard]] auto speculate(ToyTables const& tables, Rule const& rule, int context, std::uint32_t position, std::size_t length)
    -> std::vector<int> {
	constexpr auto depth = std::size_t{3};
	auto out = std::vector<int>{};
	out.reserve(length + depth + 1);
	auto targets = std::array<Survivors, depth + 1>{};
	auto drafts = std::array<Survivors, depth>{};
	auto chosen = std::array<int, depth>{};
	auto drafted = std::array<int, depth>{};
	while (out.size() < length) {
		targets[0] = tables.target[static_cast<std::size_t>(context)];
		auto previous = context;
		for (auto step = std::size_t{0}; step < depth; ++step) {
			drafts[step] = tables.draft[static_cast<std::size_t>(previous)];
			chosen[step] = engine::sampling::propose(rule, position + static_cast<std::uint32_t>(step),
			                                         static_cast<std::uint32_t>(step), drafts[step]);
			previous = drafts[step].id[chosen[step]];
			drafted[step] = previous;
			targets[step + 1] = tables.target[static_cast<std::size_t>(previous)];
		}
		auto const settled = engine::sampling::settle(rule, position, targets, drafts, chosen);
		out.append_range(std::span{drafted}.first(static_cast<std::size_t>(settled.accepted)));
		out.push_back(settled.token);
		context = settled.token;
		position += static_cast<std::uint32_t>(settled.accepted + 1);
	}
	out.resize(length);
	return out;
}

// The Wilson-Hilferty approximation of chi-square's 1e-6 upper tail.
[[nodiscard]] auto chi_square_bound(int degrees) -> double {
	auto const scale = 2.0 / (9.0 * degrees);
	return degrees * std::pow(1.0 - scale + 4.75 * std::sqrt(scale), 3.0);
}

// Speculative sampling's first two tokens are distributed as the target's own: chi-square over the 36 pairs against
// the exact p(t1) p(t2 | t1), across 200,000 seeds.
auto speculative_output_is_distributed_as_p(t::Context& ctx, std::uint64_t model_seed) -> void {
	auto const model = toy(model_seed);
	auto const params = engine::sampling::parse(Request{.temperature = 0.9, .top_p = 0.95},
	                                            Defaults{.temperature = 1.0, .top_k = 5, .top_p = 1.0, .min_p = 0.01}, 0)
	                        .value();
	auto const base_rule = engine::sampling::rule(params, 0);
	auto const tables = toy_tables(model, base_rule);
	auto constexpr context = 2;
	auto constexpr trials = 200'000;
	auto observed = std::array<double, 36>{};
	for (auto trial = 0; trial < trials; ++trial) {
		auto rule = base_rule;
		rule.seed = static_cast<std::uint64_t>(trial) * 0x9E3779B97F4A7C15ULL + model_seed;
		auto const tokens = speculate(tables, rule, context, 100, 2);
		observed[static_cast<std::size_t>(tokens[0]) * 6 + static_cast<std::size_t>(tokens[1])] += 1.0;
	}
	auto const& first = tables.target[context];
	auto statistic = 0.0;
	auto degrees = -1;
	for (auto pair = 0; pair < 36; ++pair) {
		auto const expected = trials * engine::sampling::probability_of(first, pair / 6) *
		                      engine::sampling::probability_of(tables.target[static_cast<std::size_t>(pair / 6)], pair % 6);
		auto const seen = observed[static_cast<std::size_t>(pair)];
		if (expected == 0.0) {
			ctx.expect_eq(seen, 0.0);
			continue;
		}
		statistic += (seen - expected) * (seen - expected) / expected;
		++degrees;
	}
	ctx.expect_ge(degrees, 8);
	ctx.expect_lt(statistic, chi_square_bound(degrees));
}

// Greedy speculation emits exactly greedy decoding, whatever the drafter proposes.
auto greedy_speculation_is_greedy_decoding(t::Context& ctx, std::uint64_t model_seed) -> void {
	auto const model = toy(model_seed);
	auto const rule = engine::sampling::rule(Params{Greedy{}}, 0);
	auto const tables = toy_tables(model, rule);
	for (auto context = 0; context < 6; ++context) {
		auto const speculated = speculate(tables, rule, context, 0, 64);
		auto previous = context;
		for (auto const token : speculated) {
			auto const& row = model.target[static_cast<std::size_t>(previous)];
			auto const argmax = static_cast<int>(std::ranges::max_element(row) - row.begin());
			if (!ctx.expect_eq(token, argmax)) {
				return;
			}
			previous = token;
		}
	}
}

// Target and draft equal up to a few ulps: the judge stays inside p's survivors and the draft, whatever the uniforms.
auto rounding_level_differences_stay_in_support(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto logit = std::uniform_real_distribution<float>{-4.0F, 4.0F};
	auto nudge = std::uniform_int_distribution<int>{-3, 3};
	auto unit = std::uniform_real_distribution<double>{0.0, 1.0};
	auto const ids = std::views::iota(0, 40) | std::ranges::to<std::vector>();
	for (auto round = 0; round < 20'000; ++round) {
		auto logits = std::vector<float>(ids.size());
		std::ranges::generate(logits, [&] { return logit(generator); });
		auto const filter = engine::sampling::rule(engine::sampling::parse({}, engine::sampling::thinking_defaults, 0).value(), 0).filter;
		auto const target = engine::sampling::survivors(sorted_candidates(logits, ids), filter);
		auto draft = target;
		for (auto index = 0; index < draft.count; ++index) {
			for (auto step = nudge(generator); step != 0; step += step > 0 ? -1 : 1) {
				draft.weight[index] = std::nextafter(draft.weight[index], step > 0 ? 2.0 : 0.0);
			}
		}
		auto const index = engine::sampling::pick(draft, unit(generator));
		auto const judgement = engine::sampling::judge(target, draft, index, unit(generator), unit(generator));
		if (!ctx.expect_gt(engine::sampling::probability_of(target, judgement.token), 0.0)) {
			return;
		}
		auto const own = engine::sampling::pick(target, unit(generator));
		auto const same = engine::sampling::judge(target, target, own, unit(generator), unit(generator));
		if (!ctx.expect_eq(same.verdict, Verdict::Accept) || !ctx.expect_eq(same.token, target.id[own])) {
			return;
		}
	}
}

// Solo Wide-64 (`depth = model::max_verify_rows - 1 = 63`): verifies all-accept + bonus draw, rejection at every
// position in [0, 62], greedy equivalence, and exact stochastic distribution at depth = 63.
auto wide64_depth63_exact_verification(t::Context& ctx) -> void {
	auto constexpr depth = static_cast<std::size_t>(model::max_verify_rows - 1);
	static_assert(depth == 63);
	auto const rule = engine::sampling::rule(Params{Greedy{}}, 0);

	// 1. All 63 drafts accepted + bonus token from targets[63].
	{
		auto targets = std::vector<Survivors>{};
		auto drafts = std::vector<Survivors>{};
		auto chosen = std::vector<int>(depth, 0);
		for (auto step = std::size_t{0}; step < depth; ++step) {
			auto const tok = static_cast<int>(100 + step);
			targets.push_back(engine::sampling::point_mass(tok));
			drafts.push_back(engine::sampling::point_mass(tok));
		}
		targets.push_back(engine::sampling::point_mass(999));
		auto const settled = engine::sampling::settle(rule, 42, targets, drafts, chosen);
		ctx.expect_eq(settled.accepted, static_cast<int>(depth));
		ctx.expect_eq(settled.token, 999);
	}

	// 2. Rejection at every boundary and interior step in [0, 62] stops at exact step and emits residual token.
	for (auto fail_at = std::size_t{0}; fail_at < depth; ++fail_at) {
		auto targets = std::vector<Survivors>{};
		auto drafts = std::vector<Survivors>{};
		auto chosen = std::vector<int>(depth, 0);
		for (auto step = std::size_t{0}; step < depth; ++step) {
			auto const target_tok = static_cast<int>(200 + step);
			auto const draft_tok = step == fail_at ? static_cast<int>(500 + step) : target_tok;
			targets.push_back(engine::sampling::point_mass(target_tok));
			drafts.push_back(engine::sampling::point_mass(draft_tok));
		}
		targets.push_back(engine::sampling::point_mass(888));
		auto const settled = engine::sampling::settle(rule, 7, targets, drafts, chosen);
		if (!ctx.expect_eq(settled.accepted, static_cast<int>(fail_at)) ||
		    !ctx.expect_eq(settled.token, static_cast<int>(200 + fail_at))) {
			return;
		}
	}

	// 3. Stochastic depth = 63: identical target/draft accepts all 63 drafts and draws bonus from targets[63],
	// matching targets[63]'s distribution across 40,000 trials with zero shift.
	{
		auto const params = engine::sampling::params_for(engine::sampling::ReplyMode::NonThinking, 0);
		auto const dist = counted(std::array{4, 2, 1, 1}, std::array{10, 20, 30, 40});
		auto const targets = std::vector<Survivors>(depth + 1, dist);
		auto const drafts = std::vector<Survivors>(depth, dist);
		auto const chosen = std::vector<int>(depth, 0);
		auto counts = std::array<double, 4>{};
		auto constexpr trials = 40'000;
		for (auto trial = 0; trial < trials; ++trial) {
			auto trial_rule = engine::sampling::rule(params, 0);
			trial_rule.seed = static_cast<std::uint64_t>(trial) * 0x9E3779B97F4A7C15ULL + 64ULL;
			auto const settled = engine::sampling::settle(trial_rule, 1000, targets, drafts, chosen);
			if (!ctx.expect_eq(settled.accepted, static_cast<int>(depth))) {
				return;
			}
			auto const bucket = static_cast<std::size_t>((settled.token / 10) - 1);
			if (!ctx.expect_lt(bucket, std::size_t{4})) {
				return;
			}
			counts[bucket] += 1.0;
		}
		auto constexpr probs = std::array{0.5, 0.25, 0.125, 0.125};
		auto chi2 = 0.0;
		for (auto i = std::size_t{0}; i < 4; ++i) {
			auto const expected = trials * probs[i];
			chi2 += (counts[i] - expected) * (counts[i] - expected) / expected;
		}
		ctx.expect_lt(chi2, chi_square_bound(3));
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.verify",
	              {
	                  t::test("exhaustive_eighths", exhaustive_eighths),
	                  t::test("real_distributions_recover_p_seed_31",
	                          [](t::Context& ctx) { real_distributions_recover_p(ctx, 31); }),
	                  t::test("greedy_is_argmax_match_seed_32", [](t::Context& ctx) { greedy_is_argmax_match(ctx, 32); }),
	                  t::test("speculative_output_distributed_as_p_seed_33",
	                          [](t::Context& ctx) { speculative_output_is_distributed_as_p(ctx, 33); }),
	                  t::test("speculative_output_distributed_as_p_seed_34",
	                          [](t::Context& ctx) { speculative_output_is_distributed_as_p(ctx, 34); }),
	                  t::test("greedy_speculation_is_greedy_decoding_seed_35",
	                          [](t::Context& ctx) { greedy_speculation_is_greedy_decoding(ctx, 35); }),
	                  t::test("rounding_level_differences_stay_in_support_seed_36",
	                          [](t::Context& ctx) { rounding_level_differences_stay_in_support(ctx, 36); }),
	                  t::test("wide64_depth63_exact_verification", wide64_depth63_exact_verification),
	              });
}
