// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.model;
import engine.sampling;
import engine.testing;

namespace {

namespace model = engine::model;
namespace s = engine::sampling;
namespace t = engine::testing;
using s::Candidate, s::Defaults, s::Greedy, s::Params, s::Request, s::Rule, s::Survivors, s::Verdict;

static_assert(s::top_k_bound == 2 * s::warp_lanes && s::top_k_bound == 64);

[[nodiscard]] constexpr auto idx(int i) -> std::size_t { return static_cast<std::size_t>(i); }

[[nodiscard]] auto counted(std::span<int const> weights, std::span<int const> ids) -> Survivors {
	auto dist = Survivors{};
	dist.count = static_cast<int>(weights.size());
	for (auto i = 0; i < dist.count; ++i) {
		dist.id[i] = ids[idx(i)];
		dist.weight[i] = weights[idx(i)];
		dist.total += dist.weight[i];
	}
	return dist;
}

[[nodiscard]] auto compositions(int total, int parts) -> std::vector<std::vector<int>> {
	if (parts == 1) { return {{total}}; }
	auto all = std::vector<std::vector<int>>{};
	for (auto first = 0; first <= total; ++first) {
		for (auto rest : compositions(total - first, parts - 1)) {
			rest.insert(rest.begin(), first);
			all.push_back(std::move(rest));
		}
	}
	return all;
}

[[nodiscard]] auto weight_of(Survivors const& dist, int id) -> double {
	for (auto i = 0; i < dist.count; ++i) {
		if (dist.id[i] == id) { return dist.weight[i]; }
	}
	return 0.0;
}

// Exact integer verification in eighths (every quantity exact in binary64): residual mass law and judge verdicts.
[[nodiscard]] auto exact_eighths_match(Survivors const& target, Survivors const& draft, std::span<double const> uniforms) -> bool {
	auto const units = [](Survivors const& d, int id) { return static_cast<std::int64_t>(s::probability_of(d, id) * 8.0); };
	auto const rest = s::residual(target, draft);
	auto rejected = std::int64_t{0};
	for (auto id = 0; id < 4; ++id) { rejected += std::max<std::int64_t>(0, units(draft, id) - units(target, id)); }
	auto const rest_total = static_cast<std::int64_t>(rest.total * 8.0);
	for (auto id = 0; id < 4; ++id) {
		auto const kept = std::min(units(target, id), units(draft, id));
		if (rest_total == 0 ? (rejected != 0 || kept != units(target, id))
		                    : (rest_total * kept + rejected * static_cast<std::int64_t>(weight_of(rest, id) * 8.0) !=
		                       rest_total * units(target, id))) {
			return false;
		}
	}
	for (auto i = 0; i < draft.count; ++i) {
		if (draft.weight[i] == 0.0) { continue; }
		auto const tok = draft.id[i];
		auto const p = s::probability_of(target, tok);
		auto const q = draft.weight[i] / draft.total;
		for (auto const u : uniforms) {
			auto const j = s::judge(target, draft, i, u, u);
			auto const accept = p >= q || u * q < p;
			if ((j.verdict == Verdict::Accept) != accept || j.token != (accept ? tok : rest.id[s::pick(rest, u)])) { return false; }
		}
	}
	return true;
}

auto exhaustive_eighths(t::Context& ctx) -> void {
	auto const targets = compositions(8, 4);
	auto const full_drafts = compositions(8, 4);
	auto const narrow_drafts = compositions(8, 3);
	auto uniforms = std::vector<double>{0.0, 1.0 - 0x1p-53};
	for (auto num = 1; num < 8; ++num) {
		for (auto den = num + 1; den <= 8; ++den) {
			auto const r = static_cast<double>(num) / den;
			uniforms.insert(uniforms.end(), {std::nextafter(r, 0.0), r, std::nextafter(r, 1.0)});
		}
	}
	constexpr auto ids = std::array{0, 1, 2, 3};
	constexpr auto shuffled = std::array{2, 0, 3, 1};
	for (auto const& p : targets) {
		auto const target = counted(p, shuffled);
		for (auto const& q : full_drafts) {
			if (!ctx.expect(exact_eighths_match(target, counted(q, ids), uniforms), "full draft exact")) { return; }
		}
		for (auto const& q : narrow_drafts) {
			if (!ctx.expect(exact_eighths_match(target, counted(q, std::span{ids}.first(3)), uniforms), "narrow draft exact")) { return; }
		}
	}
}

[[nodiscard]] auto sorted_candidates(std::span<float const> logits, std::span<int const> ids) -> std::vector<Candidate> {
	auto cands = std::views::zip(logits, ids) |
	             std::views::transform([](auto const& p) { return Candidate{.logit = std::get<0>(p), .id = std::get<1>(p)}; }) |
	             std::ranges::to<std::vector>();
	std::ranges::sort(cands, s::ranks_before);
	cands.resize(std::min(cands.size(), std::size_t{s::top_k_bound}));
	return cands;
}

auto real_distributions_recover_p(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto logit = std::uniform_real_distribution<float>{-6.0F, 6.0F};
	auto unit = std::uniform_real_distribution<double>{0.05, 1.0};
	auto top_k = std::uniform_int_distribution<int>{2, 64};
	auto const all_ids = std::views::iota(0, 200) | std::ranges::to<std::vector>();
	auto const draft_ids = all_ids | std::views::filter([](int id) { return id % 3 != 0; }) | std::ranges::to<std::vector>();
	for (auto round = 0; round < 3'000; ++round) {
		auto const params = s::parse(Request{.temperature = 2.0 * unit(rng), .top_p = unit(rng)},
		                             Defaults{.temperature = 1.0, .top_k = top_k(rng), .top_p = 1.0, .min_p = 0.0}, 0)
		                        .value();
		auto const filter = s::rule(params, 0).filter;
		auto target_logits = std::vector<float>(all_ids.size());
		auto draft_logits = std::vector<float>(draft_ids.size());
		std::ranges::generate(target_logits, [&] { return logit(rng); });
		std::ranges::generate(draft_logits, [&] { return logit(rng); });
		auto const target = s::survivors(sorted_candidates(target_logits, all_ids), filter);
		auto const draft = s::survivors(sorted_candidates(draft_logits, draft_ids), filter);
		auto const rest = s::residual(target, draft);
		auto rejected = 0.0;
		auto output = std::vector<double>(all_ids.size(), 0.0);
		for (auto i = 0; i < draft.count; ++i) {
			auto const q = draft.weight[i] / draft.total;
			auto const keep = std::min(s::probability_of(target, draft.id[i]), q);
			output[idx(draft.id[i])] += keep;
			rejected += q - keep;
		}
		for (auto i = 0; i < rest.count; ++i) {
			output[idx(rest.id[i])] += rest.total > 0.0 ? rejected * rest.weight[i] / rest.total : 0.0;
		}
		for (auto const id : all_ids) {
			if (!ctx.expect_near(output[idx(id)], s::probability_of(target, id), 1e-12)) { return; }
		}
	}
}

auto greedy_is_argmax_match(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto logit = std::uniform_int_distribution<int>{-3, 3};
	auto token = std::uniform_int_distribution<int>{0, 7};
	auto unit = std::uniform_real_distribution<double>{0.0, 1.0};
	auto logits = std::array<float, 8>{};
	for (auto round = 0; round < 100'000; ++round) {
		std::ranges::generate(logits, [&] { return static_cast<float>(logit(rng)); });
		auto const target = s::survivors(Params{Greedy{}}, logits);
		auto const argmax = static_cast<int>(std::ranges::max_element(logits) - logits.begin());
		auto const drafted = token(rng);
		auto const j = s::judge(target, s::point_mass(drafted), 0, unit(rng), unit(rng));
		if (!ctx.expect(target.count == 1 && target.id[0] == argmax && (j.verdict == Verdict::Accept) == (drafted == argmax) &&
		                    j.token == argmax,
		                "greedy verify is argmax match")) {
			return;
		}
	}
}

struct Toy { std::array<std::array<float, 6>, 6> target; std::array<std::array<float, 4>, 6> draft; };
struct ToyTables { std::array<Survivors, 6> target; std::array<Survivors, 6> draft; };

[[nodiscard]] auto make_toy(std::uint64_t seed) -> Toy {
	auto rng = t::generator(seed);
	auto logit = std::uniform_real_distribution<float>{-2.0F, 2.0F};
	auto m = Toy{};
	for (auto& row : m.target) { std::ranges::generate(row, [&] { return logit(rng); }); }
	for (auto& row : m.draft) { std::ranges::generate(row, [&] { return logit(rng); }); }
	return m;
}

[[nodiscard]] auto make_tables(Toy const& m, Rule const& rule) -> ToyTables {
	constexpr auto ids = std::array{0, 1, 2, 3, 4, 5};
	auto tables = ToyTables{};
	for (auto r = std::size_t{0}; r < 6; ++r) {
		tables.target[r] = s::survivors(sorted_candidates(m.target[r], ids), rule.filter);
		tables.draft[r] = s::survivors(sorted_candidates(m.draft[r], std::span{ids}.first(4)), rule.filter);
	}
	return tables;
}

[[nodiscard]] auto speculate(ToyTables const& tables, Rule const& rule, int context, std::uint32_t pos, std::size_t len) -> std::vector<int> {
	constexpr auto depth = std::size_t{3};
	auto out = std::vector<int>{};
	out.reserve(len + depth + 1);
	auto targets = std::array<Survivors, depth + 1>{};
	auto drafts = std::array<Survivors, depth>{};
	auto chosen = std::array<int, depth>{};
	auto drafted = std::array<int, depth>{};
	while (out.size() < len) {
		targets[0] = tables.target[idx(context)];
		auto prev = context;
		for (auto step = std::size_t{0}; step < depth; ++step) {
			drafts[step] = tables.draft[idx(prev)];
			chosen[step] = s::propose(rule, pos + static_cast<std::uint32_t>(step), static_cast<std::uint32_t>(step), drafts[step]);
			prev = drafts[step].id[chosen[step]];
			drafted[step] = prev;
			targets[step + 1] = tables.target[idx(prev)];
		}
		auto const settled = s::settle(rule, pos, targets, drafts, chosen);
		out.append_range(std::span{drafted}.first(idx(settled.accepted)));
		out.push_back(settled.token);
		context = settled.token;
		pos += static_cast<std::uint32_t>(settled.accepted + 1);
	}
	out.resize(len);
	return out;
}

// Wilson-Hilferty 1e-6 upper tail of chi-square.
[[nodiscard]] auto chi_square_bound(int degrees) -> double {
	auto const scale = 2.0 / (9.0 * degrees);
	return degrees * std::pow(1.0 - scale + 4.75 * std::sqrt(scale), 3.0);
}

auto speculative_output_distributed_as_p(t::Context& ctx, std::uint64_t model_seed) -> void {
	auto const params =
	    s::parse(Request{.temperature = 0.9, .top_p = 0.95}, Defaults{.temperature = 1.0, .top_k = 5, .top_p = 1.0, .min_p = 0.01}, 0).value();
	auto const base_rule = s::rule(params, 0);
	auto const tables = make_tables(make_toy(model_seed), base_rule);
	auto constexpr context = 2;
	auto constexpr trials = 200'000;
	auto observed = std::array<double, 36>{};
	for (auto trial = 0; trial < trials; ++trial) {
		auto rule = base_rule;
		rule.seed = static_cast<std::uint64_t>(trial) * 0x9E3779B97F4A7C15ULL + model_seed;
		auto const toks = speculate(tables, rule, context, 100, 2);
		observed[idx(toks[0]) * 6 + idx(toks[1])] += 1.0;
	}
	auto stat = 0.0;
	auto degrees = -1;
	for (auto pair = 0; pair < 36; ++pair) {
		auto const expected =
		    trials * s::probability_of(tables.target[context], pair / 6) * s::probability_of(tables.target[idx(pair / 6)], pair % 6);
		if (expected == 0.0) { ctx.expect_eq(observed[idx(pair)], 0.0); continue; }
		stat += (observed[idx(pair)] - expected) * (observed[idx(pair)] - expected) / expected;
		++degrees;
	}
	ctx.expect(degrees >= 8 && stat < chi_square_bound(degrees), "speculative pairs pass chi-square");
}

auto greedy_speculation_is_greedy_decoding(t::Context& ctx, std::uint64_t model_seed) -> void {
	auto const m = make_toy(model_seed);
	auto const rule = s::rule(Params{Greedy{}}, 0);
	auto const tables = make_tables(m, rule);
	for (auto context = 0; context < 6; ++context) {
		auto prev = context;
		for (auto const tok : speculate(tables, rule, context, 0, 64)) {
			auto const& row = m.target[idx(prev)];
			if (!ctx.expect_eq(tok, static_cast<int>(std::ranges::max_element(row) - row.begin()))) { return; }
			prev = tok;
		}
	}
}

auto rounding_level_differences_stay_in_support(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto logit = std::uniform_real_distribution<float>{-4.0F, 4.0F};
	auto nudge = std::uniform_int_distribution<int>{-3, 3};
	auto unit = std::uniform_real_distribution<double>{0.0, 1.0};
	auto const ids = std::views::iota(0, 40) | std::ranges::to<std::vector>();
	auto const filter = s::rule(s::parse({}, s::thinking_defaults, 0).value(), 0).filter;
	for (auto round = 0; round < 20'000; ++round) {
		auto logits = std::vector<float>(ids.size());
		std::ranges::generate(logits, [&] { return logit(rng); });
		auto const target = s::survivors(sorted_candidates(logits, ids), filter);
		auto draft = target;
		for (auto i = 0; i < draft.count; ++i) {
			for (auto step = nudge(rng); step != 0; step += step > 0 ? -1 : 1) {
				draft.weight[i] = std::nextafter(draft.weight[i], step > 0 ? 2.0 : 0.0);
			}
		}
		auto const j = s::judge(target, draft, s::pick(draft, unit(rng)), unit(rng), unit(rng));
		auto const own = s::pick(target, unit(rng));
		auto const same = s::judge(target, target, own, unit(rng), unit(rng));
		if (!ctx.expect(s::probability_of(target, j.token) > 0.0 && same.verdict == Verdict::Accept && same.token == target.id[own],
		                "rounding differences stay in support")) {
			return;
		}
	}
}

// Solo Wide-64 (`depth = 63`): all-accept + bonus, rejection at every step in [0, 62], and 40K stochastic bonus parity.
auto wide64_depth63_exact_verification(t::Context& ctx) -> void {
	auto constexpr depth = static_cast<std::size_t>(model::max_verify_rows - 1);
	static_assert(depth == 63);
	auto const greedy_rule = s::rule(Params{Greedy{}}, 0);
	auto const chosen = std::vector<int>(depth, 0);
	for (auto fail_at = std::size_t{0}; fail_at <= depth; ++fail_at) {
		auto targets = std::vector<Survivors>{};
		auto drafts = std::vector<Survivors>{};
		for (auto step = std::size_t{0}; step < depth; ++step) {
			auto const target_tok = static_cast<int>(200 + step);
			targets.push_back(s::point_mass(target_tok));
			drafts.push_back(s::point_mass(step == fail_at ? static_cast<int>(500 + step) : target_tok));
		}
		targets.push_back(s::point_mass(999));
		auto const settled = s::settle(greedy_rule, 7, targets, drafts, chosen);
		auto const expected_tok = fail_at == depth ? 999 : static_cast<int>(200 + fail_at);
		if (!ctx.expect(std::cmp_equal(settled.accepted, fail_at) && settled.token == expected_tok, "depth-63 greedy settle exact")) {
			return;
		}
	}
	auto const params = s::params_for(s::ReplyMode::NonThinking, 0);
	auto const dist = counted(std::array{4, 2, 1, 1}, std::array{10, 20, 30, 40});
	auto const targets = std::vector<Survivors>(depth + 1, dist);
	auto const drafts = std::vector<Survivors>(depth, dist);
	auto counts = std::array<double, 4>{};
	auto constexpr trials = 40'000;
	for (auto trial = 0; trial < trials; ++trial) {
		auto rule = s::rule(params, 0);
		rule.seed = static_cast<std::uint64_t>(trial) * 0x9E3779B97F4A7C15ULL + 64ULL;
		auto const settled = s::settle(rule, 1000, targets, drafts, chosen);
		auto const bucket = static_cast<std::size_t>((settled.token / 10) - 1);
		if (!ctx.expect(std::cmp_equal(settled.accepted, depth) && bucket < 4, "depth-63 stochastic all-accept")) { return; }
		counts[bucket] += 1.0;
	}
	auto constexpr probs = std::array{0.5, 0.25, 0.125, 0.125};
	auto chi2 = 0.0;
	for (auto i = std::size_t{0}; i < 4; ++i) {
		auto const exp = trials * probs[i];
		chi2 += (counts[i] - exp) * (counts[i] - exp) / exp;
	}
	ctx.expect_lt(chi2, chi_square_bound(3));
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.verify",
	              {
	                  t::test("exhaustive_eighths", exhaustive_eighths),
	                  t::test("real_distributions_recover_p_seed_31", [](t::Context& ctx) { real_distributions_recover_p(ctx, 31); }),
	                  t::test("greedy_is_argmax_match_seed_32", [](t::Context& ctx) { greedy_is_argmax_match(ctx, 32); }),
	                  t::test("speculative_output_distributed_as_p_seed_33", [](t::Context& ctx) { speculative_output_distributed_as_p(ctx, 33); }),
	                  t::test("speculative_output_distributed_as_p_seed_34", [](t::Context& ctx) { speculative_output_distributed_as_p(ctx, 34); }),
	                  t::test("greedy_speculation_is_greedy_decoding_seed_35", [](t::Context& ctx) { greedy_speculation_is_greedy_decoding(ctx, 35); }),
	                  t::test("rounding_level_differences_stay_in_support_seed_36",
	                          [](t::Context& ctx) { rounding_level_differences_stay_in_support(ctx, 36); }),
	                  t::test("wide64_depth63_exact_verification", wide64_depth63_exact_verification),
	              });
}
