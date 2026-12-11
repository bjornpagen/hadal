// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.sampling;
import engine.testing;

namespace {

namespace t = engine::testing;
using engine::sampling::exp_nonpositive;

[[nodiscard]] auto within_one_ulp(double x) -> bool {
	auto const a = std::bit_cast<std::int64_t>(exp_nonpositive(x));
	auto const b = std::bit_cast<std::int64_t>(std::exp(x));
	return (a > b ? static_cast<std::uint64_t>(a - b) : static_cast<std::uint64_t>(b - a)) <= 1;
}

auto dense_sweep_within_one_ulp(t::Context& ctx) -> void {
	for (auto step = 0; step <= 2'000'000; ++step) {
		if (!ctx.expect(within_one_ulp(-708.0 * step / 2'000'000.0), "exp_nonpositive within 1 ulp of libm")) { return; }
	}
}

auto every_binade_within_one_ulp(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto mantissa = std::uniform_real_distribution<double>{1.0, 2.0};
	for (auto exp = -1074; exp <= 9; ++exp) {
		for (auto draw = 0; draw < 2'000; ++draw) {
			auto const x = -std::ldexp(mantissa(rng), exp);
			if (x >= -708.0 && !ctx.expect(within_one_ulp(x), "binade sample within 1 ulp of libm")) { return; }
		}
	}
}

auto monotone(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto arg = std::uniform_real_distribution<double>{-708.0, 0.0};
	for (auto draw = 0; draw < 1'000'000; ++draw) {
		auto const x = arg(rng);
		if (!ctx.expect_le(exp_nonpositive(x), exp_nonpositive(std::nextafter(x, 0.0)))) { return; }
	}
}

constexpr auto probes = std::array{0.0, -1e-300, -1e-17, -0.1, -0.34657359027997264, -0.5, -1.0, -2.5, -10.0, -87.3, -300.25, -707.9};
constexpr auto constant_values = [] {
	auto out = std::array<double, probes.size()>{};
	for (auto i = std::size_t{0}; i < probes.size(); ++i) { out[i] = exp_nonpositive(probes[i]); }
	return out;
}();

auto range_ends_and_const_parity(t::Context& ctx) -> void {
	auto const cases = std::array<std::pair<double, double>, 6>{{
	    {0.0, 1.0}, {-0.0, 1.0}, {-std::numeric_limits<double>::infinity(), 0.0},
	    {std::numeric_limits<double>::lowest(), 0.0}, {std::nextafter(-708.0, -1000.0), 0.0}, {-std::numeric_limits<double>::denorm_min(), 1.0},
	}};
	for (auto const [x, expected] : cases) { ctx.expect_eq(exp_nonpositive(x), expected); }
	ctx.expect_ge(exp_nonpositive(-708.0), std::numeric_limits<double>::min());
	// Heap copy forces runtime evaluation rather than constant folding.
	auto const args = std::vector(probes.begin(), probes.end());
	for (auto i = std::size_t{0}; i < args.size(); ++i) {
		ctx.expect_eq(std::bit_cast<std::uint64_t>(exp_nonpositive(args[i])), std::bit_cast<std::uint64_t>(constant_values[i]));
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.exp",
	              {
	                  t::test("dense_sweep_within_one_ulp", dense_sweep_within_one_ulp),
	                  t::test("every_binade_within_one_ulp_seed_7", [](t::Context& ctx) { every_binade_within_one_ulp(ctx, 7); }),
	                  t::test("monotone_seed_8", [](t::Context& ctx) { monotone(ctx, 8); }),
	                  t::test("range_ends_and_const_parity", range_ends_and_const_parity),
	              });
}
