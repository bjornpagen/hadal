// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace sfu = engine::device::prims::sfu;
namespace t = engine::testing;

[[nodiscard]] auto rel_error(float got, double exact) -> double {
	auto const scale = std::max(std::abs(exact), 1.0e-30);
	return std::abs(static_cast<double>(got) - exact) / scale;
}

auto fast_exp_within_relative_bound(t::Context& ctx, std::uint64_t seed) -> void {
	auto max_rel_inner = 0.0;
	auto max_rel_full = 0.0;
	for (auto i = -8000; i <= 8000; ++i) {
		auto const x = static_cast<float>(i) * 0.01F;
		auto const err = rel_error(sfu::fast_exp(x), std::exp(static_cast<double>(x)));
		max_rel_full = std::max(max_rel_full, err);
		if (std::abs(x) <= 16.0F) {
			max_rel_inner = std::max(max_rel_inner, err);
		}
	}
	auto random = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-80.0F, 80.0F};
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const x = dist(random);
		max_rel_full = std::max(max_rel_full, rel_error(sfu::fast_exp(x), std::exp(static_cast<double>(x))));
	}
	ctx.expect_eq(sfu::fast_exp(0.0F), 1.0F);
	ctx.expect_eq(sfu::ex2_approx(-126.0F), 0x1p-126F);
	ctx.expect_eq(sfu::ex2_approx(-127.0F), 0.0F);
	ctx.expect(std::isinf(sfu::ex2_approx(128.0F)), "ex2_approx(128) overflows to inf");
	ctx.expect(std::isnan(sfu::fast_exp(std::numeric_limits<float>::quiet_NaN())), "fast_exp(NaN) is NaN");
	ctx.expect_lt(max_rel_inner, 1.0e-6);
	ctx.expect_lt(max_rel_full, 5.0e-6);
}

auto fast_sigmoid_within_relative_bound(t::Context& ctx, std::uint64_t seed) -> void {
	auto max_rel_inner = 0.0;
	auto max_rel_full = 0.0;
	for (auto i = -8000; i <= 8000; ++i) {
		auto const x = static_cast<float>(i) * 0.01F;
		auto const exact = 1.0 / (1.0 + std::exp(-static_cast<double>(x)));
		auto const err = rel_error(sfu::fast_sigmoid(x), exact);
		max_rel_full = std::max(max_rel_full, err);
		if (std::abs(x) <= 16.0F) {
			max_rel_inner = std::max(max_rel_inner, err);
		}
	}
	auto random = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-80.0F, 80.0F};
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const x = dist(random);
		auto const exact = 1.0 / (1.0 + std::exp(-static_cast<double>(x)));
		max_rel_full = std::max(max_rel_full, rel_error(sfu::fast_sigmoid(x), exact));
	}
	ctx.expect_eq(sfu::fast_sigmoid(0.0F), 0.5F);
	ctx.expect_eq(sfu::fast_sigmoid(100.0F), 1.0F);
	ctx.expect_eq(sfu::fast_sigmoid(-100.0F), 0.0F);
	ctx.expect_lt(max_rel_inner, 1.0e-6);
	ctx.expect_lt(max_rel_full, 5.0e-6);
}

auto fast_silu_within_relative_bound(t::Context& ctx, std::uint64_t seed) -> void {
	auto max_rel_inner = 0.0;
	auto max_rel_full = 0.0;
	for (auto i = -8000; i <= 8000; ++i) {
		auto const x = static_cast<float>(i) * 0.01F;
		auto const exact = static_cast<double>(x) / (1.0 + std::exp(-static_cast<double>(x)));
		auto const err = rel_error(sfu::fast_silu(x), exact);
		max_rel_full = std::max(max_rel_full, err);
		if (std::abs(x) <= 16.0F) {
			max_rel_inner = std::max(max_rel_inner, err);
		}
	}
	auto random = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-80.0F, 80.0F};
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const x = dist(random);
		auto const exact = static_cast<double>(x) / (1.0 + std::exp(-static_cast<double>(x)));
		max_rel_full = std::max(max_rel_full, rel_error(sfu::fast_silu(x), exact));
	}
	ctx.expect_eq(sfu::fast_silu(0.0F), 0.0F);
	ctx.expect_eq(sfu::fast_silu(100.0F), 100.0F);
	ctx.expect_eq(sfu::fast_silu(-100.0F), 0.0F);
	ctx.expect_lt(max_rel_inner, 1.0e-6);
	ctx.expect_lt(max_rel_full, 5.0e-6);
}

auto fast_softplus_within_relative_bound(t::Context& ctx, std::uint64_t seed) -> void {
	auto const oracle = [](double x) {
		return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
	};
	auto max_rel = 0.0;
	for (auto i = -8000; i <= 8000; ++i) {
		auto const x = static_cast<float>(i) * 0.01F;
		max_rel = std::max(max_rel, rel_error(sfu::fast_softplus(x), oracle(static_cast<double>(x))));
	}
	auto random = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-80.0F, 80.0F};
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const x = dist(random);
		max_rel = std::max(max_rel, rel_error(sfu::fast_softplus(x), oracle(static_cast<double>(x))));
	}
	ctx.expect_eq(sfu::fast_softplus(100.0F), 100.0F);
	ctx.expect_eq(sfu::fast_softplus(-100.0F), 0.0F);
	ctx.expect(std::isinf(sfu::fast_softplus(std::numeric_limits<float>::infinity())), "softplus(+inf) is +inf");
	ctx.expect_eq(sfu::fast_softplus(-std::numeric_limits<float>::infinity()), 0.0F);
	ctx.expect(std::isnan(sfu::fast_softplus(std::numeric_limits<float>::quiet_NaN())), "softplus(NaN) is NaN");
	ctx.expect_lt(max_rel, 5.0e-6);
}

auto rsqrt_and_rcp_match_reference(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{1.0e-6F, 1.0e6F};
	auto max_rsqrt = 0.0;
	auto max_rcp = 0.0;
	for (auto trial = 0; trial < 100'000; ++trial) {
		auto const x = dist(random);
		max_rsqrt = std::max(max_rsqrt, rel_error(sfu::rsqrt_approx(x), 1.0 / std::sqrt(static_cast<double>(x))));
		max_rcp = std::max(max_rcp, rel_error(sfu::rcp_approx(x), 1.0 / static_cast<double>(x)));
	}
	ctx.expect_lt(max_rsqrt, 1.0e-6);
	ctx.expect_lt(max_rcp, 1.0e-6);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.sfu",
	              {
	                  t::test("fast_exp_within_relative_bound_seed_61", [](t::Context& ctx) { fast_exp_within_relative_bound(ctx, 61); }),
	                  t::test("fast_sigmoid_within_relative_bound_seed_62",
	                          [](t::Context& ctx) { fast_sigmoid_within_relative_bound(ctx, 62); }),
	                  t::test("fast_silu_within_relative_bound_seed_63", [](t::Context& ctx) { fast_silu_within_relative_bound(ctx, 63); }),
	                  t::test("fast_softplus_within_relative_bound_seed_64",
	                          [](t::Context& ctx) { fast_softplus_within_relative_bound(ctx, 64); }),
	                  t::test("rsqrt_and_rcp_match_reference_seed_65", [](t::Context& ctx) { rsqrt_and_rcp_match_reference(ctx, 65); }),
	              });
}
