// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.sampling;
import engine.testing;

namespace {

namespace core = engine::core;
namespace s = engine::sampling;
namespace t = engine::testing;
using s::Defaults, s::Greedy, s::Outcome, s::Params, s::Request, s::Sample;

[[nodiscard]] constexpr auto idx(int i) -> std::size_t { return static_cast<std::size_t>(i); }

struct Expected { std::vector<int> order; int count; bool ambiguous; };
struct Filters { double temperature; int top_k; std::optional<double> top_p; double min_p; };
struct Setting { double temperature; std::int64_t top_k; double top_p; double min_p; };

[[nodiscard]] auto filters_of(Params const& params) -> Filters {
	return core::match(
	    params, [](Greedy) { return Filters{.temperature = 1.0, .top_k = 1, .top_p = std::nullopt, .min_p = 0.0}; },
	    [](Sample const& v) { return Filters{.temperature = v.temperature(), .top_k = v.top_k(), .top_p = v.top_p(), .min_p = v.min_p()}; });
}

// Independent filter-chain oracle: stable sort on logits, libm exp, pre-cut normalization, and threshold proximity flag.
[[nodiscard]] auto oracle(std::span<float const> logits, Filters const& f) -> Expected {
	auto order = std::views::iota(0, static_cast<int>(logits.size())) | std::ranges::to<std::vector>();
	std::ranges::stable_sort(order, std::greater{}, [&](int id) { return logits[idx(id)]; });
	auto count = std::min(f.top_k, static_cast<int>(order.size()));
	auto const top = static_cast<double>(logits[idx(order[0])]);
	auto rel = std::vector<double>{};
	for (auto i = 0; i < count; ++i) { rel.push_back(std::exp(static_cast<double>(logits[idx(order[idx(i)])]) - top)); }
	auto const mass = std::ranges::fold_left(rel, 0.0, std::plus{});
	auto ambiguous = false;
	auto const near = [](double v, double thr) { return std::abs(v - thr) <= 1e-12 * std::max(1.0, thr); };
	if (f.top_p) {
		auto cum = 0.0;
		for (auto i = 0; i < count; ++i) {
			cum += rel[idx(i)] / mass;
			ambiguous = ambiguous || near(cum, *f.top_p);
			if (cum >= *f.top_p) { count = i + 1; break; }
		}
	}
	for (auto i = 0; i < count; ++i) { ambiguous = ambiguous || (f.min_p > 0.0 && near(rel[idx(i)], f.min_p)); }
	for (auto i = 1; i < count; ++i) {
		if (rel[idx(i)] < f.min_p) { count = i; break; }
	}
	return {.order = std::move(order), .count = count, .ambiguous = ambiguous};
}

[[nodiscard]] auto matches_oracle(Params const& params, std::span<float const> logits) -> bool {
	auto const f = filters_of(params);
	auto const exp = oracle(logits, f);
	auto const actual = s::distribution(params, logits);
	auto const count = static_cast<int>(actual.size());
	if (count < 1 || (exp.ambiguous ? std::abs(count - exp.count) > 1 : count != exp.count)) { return false; }
	auto const top = static_cast<double>(logits[idx(exp.order[0])]);
	auto weights = std::span{exp.order}.first(idx(count)) |
	               std::views::transform([&](int id) { return std::exp((static_cast<double>(logits[idx(id)]) - top) / f.temperature); }) |
	               std::ranges::to<std::vector>();
	auto const total = std::ranges::fold_left(weights, 0.0, std::plus{});
	for (auto i = std::size_t{0}; i < actual.size(); ++i) {
		auto const p = weights[i] / total;
		if (actual[i].token != exp.order[i] || std::abs(actual[i].probability - p) > 1e-12 * p + 1e-300) { return false; }
	}
	return true;
}

[[nodiscard]] auto params_of(Setting const& st, std::uint64_t seed) -> Params {
	return s::parse(Request{.temperature = st.temperature, .top_p = st.top_p},
	                Defaults{.temperature = 1.0, .top_k = st.top_k, .top_p = 1.0, .min_p = st.min_p}, seed)
	    .value();
}

auto exhaustive_small_vocabulary(t::Context& ctx) -> void {
	constexpr auto grid = std::array{-1.0F, 0.0F, 0.5F, 2.0F};
	for (auto code = std::size_t{0}; code < 256; ++code) {
		auto const logits = std::array{grid[code & 3U], grid[(code >> 2U) & 3U], grid[(code >> 4U) & 3U], grid[(code >> 6U) & 3U]};
		for (auto const temp : {0.0, 0.5, 1.0, 2.0}) {
			for (auto const top_k : {1, 2, 3, 4}) {
				for (auto const top_p : {0.0, 0.3, 0.5, 0.9, 1.0}) {
					for (auto const min_p : {0.0, 0.2, 0.5, 1.0}) {
						if (!ctx.expect(matches_oracle(params_of({.temperature = temp, .top_k = top_k, .top_p = top_p, .min_p = min_p}, 11), logits),
						                "small-vocab oracle")) {
							return;
						}
					}
				}
			}
		}
	}
}

[[nodiscard]] auto random_logits(std::mt19937_64& rng) -> std::vector<float> {
	auto size = std::uniform_int_distribution<int>{1, 150};
	auto mode = std::uniform_int_distribution<int>{0, 3};
	auto spread = std::uniform_real_distribution<float>{-15.0F, 15.0F};
	auto pick = std::uniform_int_distribution<int>{0, 5};
	constexpr auto grid = std::array{-2.0F, -1.0F, 0.0F, 0.5F, 1.0F, 3.0F};
	auto const shape = mode(rng);
	auto logits = std::vector<float>(idx(size(rng)));
	for (auto& l : logits) {
		l = shape == 0 ? spread(rng)
		               : (shape == 1 ? grid[idx(pick(rng))]
		                             : (shape == 2 ? (pick(rng) == 0 ? -1.0e4F : spread(rng))
		                                           : std::nextafter(7.0F, 7.0F + static_cast<float>(pick(rng) - 3))));
	}
	return logits;
}

[[nodiscard]] auto random_request(std::mt19937_64& rng) -> Setting {
	auto unit = std::uniform_real_distribution<double>{0.0, 1.0};
	auto choice = std::uniform_int_distribution<int>{0, 7};
	auto top_k = std::uniform_int_distribution<int>{1, 64};
	auto const temps = std::array{0.0, 1e-3, 0.3, 0.7, 1.0, 1.5, 2.0, 2.0 * unit(rng)};
	auto const ks = std::array<std::int64_t, 8>{1, 2, 5, 20, 40, 63, 64, top_k(rng)};
	auto const ps = std::array{0.0, 0.1, 0.5, 0.8, 0.95, 1.0, 1.0, unit(rng)};
	auto const ms = std::array{0.0, 0.0, 0.01, 0.05, 0.2, 0.9, 1.0, unit(rng)};
	return {.temperature = temps[idx(choice(rng))], .top_k = ks[idx(choice(rng))], .top_p = ps[idx(choice(rng))], .min_p = ms[idx(choice(rng))]};
}

auto random_vocabularies_match_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto round = 0; round < 40'000; ++round) {
		auto const logits = random_logits(rng);
		if (!ctx.expect(matches_oracle(params_of(random_request(rng), 11), logits), "random vocabulary matches oracle")) { return; }
	}
}

auto candidates_are_exact_top_k(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto size = std::uniform_int_distribution<int>{1, 400};
	auto value = std::uniform_int_distribution<int>{-6, 6};
	for (auto round = 0; round < 5'000; ++round) {
		auto logits = std::vector<float>(idx(size(rng)));
		std::ranges::generate(logits, [&] { return static_cast<float>(value(rng)) * 0.25F; });
		auto const exp = oracle(logits, {.temperature = 1.0, .top_k = 64, .top_p = std::nullopt, .min_p = 0.0});
		auto const actual = s::candidates(logits);
		if (!ctx.expect_eq(actual.size(), std::min(logits.size(), std::size_t{64}))) { return; }
		for (auto i = std::size_t{0}; i < actual.size(); ++i) {
			if (!ctx.expect(actual[i].id == exp.order[i] && actual[i].logit == logits[idx(actual[i].id)], "top-k candidate exact")) {
				return;
			}
		}
	}
}

auto ties_and_boundaries_hold(t::Context& ctx) -> void {
	auto const flat = std::vector<float>(100, 1.5F);
	ctx.expect(s::distribution(params_of({.temperature = 1.0, .top_k = 3, .top_p = 1.0, .min_p = 0.0}, 11), flat) ==
	               std::vector<Outcome>{{.token = 0, .probability = 1.0 / 3.0},
	                                    {.token = 1, .probability = 1.0 / 3.0},
	                                    {.token = 2, .probability = 1.0 / 3.0}},
	           "top-3 picks lowest three ids");
	auto const nucleus = s::distribution(params_of({.temperature = 1.0, .top_k = 64, .top_p = 0.05, .min_p = 0.0}, 11), flat);
	ctx.expect(nucleus.size() == 4 && nucleus.back().token == 3, "nucleus takes shortest prefix");
	ctx.expect(s::distribution(Params{Greedy{}}, flat) == std::vector<Outcome>{{.token = 0, .probability = 1.0}}, "greedy picks lowest id");
	ctx.expect(s::distribution(params_of({.temperature = 1.0, .top_k = 4, .top_p = 0.5, .min_p = 0.0}, 11), flat) ==
	               std::vector<Outcome>{{.token = 0, .probability = 0.5}, {.token = 1, .probability = 0.5}},
	           "exact half top_p takes shortest prefix");
	auto const kept = s::survivors(params_of({.temperature = 1.0, .top_k = 4, .top_p = 1.0, .min_p = 0.0}, 11), std::vector<float>(8, 0.0F));
	ctx.expect_eq(kept.count, 4);
	for (auto i = 0; i < 4; ++i) {
		ctx.expect(s::pick(kept, i / 4.0) == i && s::pick(kept, std::nextafter((i + 1) / 4.0, 0.0)) == i, "boundary belongs to next survivor");
	}
}

auto inverse_cdf_shares(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto constexpr grid = 65'536;
	for (auto round = 0; round < 300; ++round) {
		auto const logits = random_logits(rng);
		auto const kept = s::survivors(params_of(random_request(rng), 11), logits);
		auto counts = std::vector<int>(idx(kept.count), 0);
		for (auto step = 0; step < grid; ++step) {
			auto const k = s::pick(kept, std::ldexp(static_cast<double>(step), -16));
			if (!ctx.expect(k >= 0 && k < kept.count && kept.weight[k] > 0.0, "pick selects positive-weight survivor")) { return; }
			counts[idx(k)] += 1;
		}
		auto last = 0;
		auto cum = 0.0;
		for (auto i = 0; i < kept.count; ++i) {
			if (!ctx.expect_near(static_cast<double>(counts[idx(i)]) / grid, kept.weight[i] / kept.total, 1.0 / grid + 1e-12)) { return; }
			auto const next = cum + kept.weight[i];
			last = next > cum ? i : last;
			cum = next;
		}
		if (!ctx.expect_eq(s::pick(kept, 1.0 - 0x1p-53), last)) { return; }
	}
}

auto drawn_tokens_follow_distribution(t::Context& ctx, std::uint64_t seed) -> void {
	auto const logits = std::vector<float>{2.0F, 1.5F, 1.5F, 0.0F, -1.0F, 3.0F, 2.5F, -0.5F, 1.0F, 0.25F};
	auto const params = params_of({.temperature = 0.8, .top_k = 8, .top_p = 0.97, .min_p = 0.02}, seed);
	auto const rule = s::rule(params, 0);
	auto const ref = s::distribution(params, logits);
	auto constexpr draws = 400'000;
	auto observed = std::vector<double>(ref.size(), 0.0);
	for (auto pos = std::uint32_t{0}; pos < draws; ++pos) {
		auto const found = std::ranges::find(ref, s::next_token(rule, pos, logits), &Outcome::token);
		if (!ctx.expect(found != ref.end(), "drawn token lies in reference support")) { return; }
		observed[static_cast<std::size_t>(found - ref.begin())] += 1.0;
	}
	auto chi2 = 0.0;
	for (auto i = std::size_t{0}; i < ref.size(); ++i) {
		auto const exp = ref[i].probability * draws;
		chi2 += (observed[i] - exp) * (observed[i] - exp) / exp;
	}
	ctx.expect(ref.size() >= 4 && chi2 < 37.0, "drawn tokens pass chi-square 1e-6 bound");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.distribution",
	              {
	                  t::test("exhaustive_small_vocabulary", exhaustive_small_vocabulary),
	                  t::test("random_vocabularies_match_oracle_seed_21", [](t::Context& ctx) { random_vocabularies_match_oracle(ctx, 21); }),
	                  t::test("random_vocabularies_match_oracle_seed_22", [](t::Context& ctx) { random_vocabularies_match_oracle(ctx, 22); }),
	                  t::test("candidates_are_exact_top_k_seed_23", [](t::Context& ctx) { candidates_are_exact_top_k(ctx, 23); }),
	                  t::test("ties_and_boundaries_hold", ties_and_boundaries_hold),
	                  t::test("inverse_cdf_shares_seed_24", [](t::Context& ctx) { inverse_cdf_shares(ctx, 24); }),
	                  t::test("drawn_tokens_follow_distribution_seed_25", [](t::Context& ctx) { drawn_tokens_follow_distribution(ctx, 25); }),
	              });
}
