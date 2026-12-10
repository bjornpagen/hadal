// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.sampling;
import engine.testing;

namespace {

namespace t = engine::testing;

using engine::sampling::exp_nonpositive;

[[nodiscard]] auto ulps_apart(double a, double b) -> std::uint64_t {
	auto const x = std::bit_cast<std::int64_t>(a);
	auto const y = std::bit_cast<std::int64_t>(b);
	return x > y ? static_cast<std::uint64_t>(x - y) : static_cast<std::uint64_t>(y - x);
}

// The oracle is the platform's libm, correctly rounded or nearly so; within one ulp of it is within two of e^x.
[[nodiscard]] auto within_one_ulp(double x) -> bool {
	return ulps_apart(exp_nonpositive(x), std::exp(x)) <= 1;
}

auto dense_sweep_within_one_ulp(t::Context& ctx) -> void {
	for (auto step = 0; step <= 2'000'000; ++step) {
		if (!ctx.expect(within_one_ulp(-708.0 * step / 2'000'000.0), "exp_nonpositive within 1 ulp of libm")) {
			return;
		}
	}
}

// Every binade from 2^-1074 up, where the reduction and the series meet their small-argument cases.
auto every_binade_within_one_ulp(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto mantissa = std::uniform_real_distribution<double>{1.0, 2.0};
	for (auto exponent = -1074; exponent <= 9; ++exponent) {
		for (auto draw = 0; draw < 2'000; ++draw) {
			auto const x = -std::ldexp(mantissa(generator), exponent);
			if (x >= -708.0 && !ctx.expect(within_one_ulp(x), "binade sample within 1 ulp of libm")) {
				return;
			}
		}
	}
}

// Weights must not reorder candidates: the exponential never decreases as its argument grows.
auto monotone(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto argument = std::uniform_real_distribution<double>{-708.0, 0.0};
	for (auto draw = 0; draw < 1'000'000; ++draw) {
		auto const x = argument(generator);
		auto const above = std::nextafter(x, 0.0);
		if (!ctx.expect_le(exp_nonpositive(x), exp_nonpositive(above))) {
			return;
		}
	}
}

auto range_ends(t::Context& ctx) -> void {
	ctx.expect_eq(exp_nonpositive(0.0), 1.0);
	ctx.expect_eq(exp_nonpositive(-0.0), 1.0);
	ctx.expect_eq(exp_nonpositive(-std::numeric_limits<double>::infinity()), 0.0);
	ctx.expect_eq(exp_nonpositive(std::numeric_limits<double>::lowest()), 0.0);
	ctx.expect_eq(exp_nonpositive(std::nextafter(-708.0, -1000.0)), 0.0);
	ctx.expect_ge(exp_nonpositive(-708.0), std::numeric_limits<double>::min());
	ctx.expect_eq(exp_nonpositive(-std::numeric_limits<double>::denorm_min()), 1.0);
}

constexpr auto probes = std::array{0.0, -1e-300, -1e-17, -0.1, -0.34657359027997264, -0.5, -1.0, -2.5, -10.0, -87.3, -300.25, -707.9};

constexpr auto constant_values = [] {
	auto values = std::array<double, probes.size()>{};
	for (auto index = std::size_t{0}; index < probes.size(); ++index) {
		values[index] = exp_nonpositive(probes[index]);
	}
	return values;
}();

// The device evaluates at run time, the header's checks at compile time: both must be the same function.
auto run_time_matches_compile_time(t::Context& ctx) -> void {
	auto const arguments = std::vector(probes.begin(), probes.end());
	for (auto index = std::size_t{0}; index < arguments.size(); ++index) {
		ctx.expect_eq(std::bit_cast<std::uint64_t>(exp_nonpositive(arguments[index])),
		              std::bit_cast<std::uint64_t>(constant_values[index]));
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "sampling.exp",
	              {
	                  t::test("dense_sweep_within_one_ulp", dense_sweep_within_one_ulp),
	                  t::test("every_binade_within_one_ulp_seed_7", [](t::Context& ctx) { every_binade_within_one_ulp(ctx, 7); }),
	                  t::test("monotone_seed_8", [](t::Context& ctx) { monotone(ctx, 8); }),
	                  t::test("range_ends", range_ends),
	                  t::test("run_time_matches_compile_time", run_time_matches_compile_time),
	              });
}
