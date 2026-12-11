// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace sfu = engine::device::prims::sfu;
namespace t = engine::testing;

[[nodiscard]] auto rel_error(float got, double exact) -> double {
	return std::abs(static_cast<double>(got) - exact) / std::max(std::abs(exact), 1.0e-30);
}

template<class Eval, class Oracle>
auto sweep_unary(t::Context& ctx, std::uint64_t seed, Eval eval, Oracle oracle, double inner_bound, double full_bound) -> void {
	auto max_inner = 0.0;
	auto max_full = 0.0;
	for (auto i = -8000; i <= 8000; ++i) {
		auto const x = static_cast<float>(i) * 0.01F;
		auto const err = rel_error(eval(x), oracle(static_cast<double>(x)));
		max_full = std::max(max_full, err);
		if (std::abs(x) <= 16.0F) { max_inner = std::max(max_inner, err); }
	}
	auto rng = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-80.0F, 80.0F};
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const x = dist(rng);
		max_full = std::max(max_full, rel_error(eval(x), oracle(static_cast<double>(x))));
	}
	ctx.expect(max_inner < inner_bound && max_full < full_bound, "SFU relative error within bound");
}

auto rsqrt_and_rcp_match_reference(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{1.0e-6F, 1.0e6F};
	auto max_rsqrt = 0.0;
	auto max_rcp = 0.0;
	for (auto trial = 0; trial < 100'000; ++trial) {
		auto const x = dist(rng);
		max_rsqrt = std::max(max_rsqrt, rel_error(sfu::rsqrt_approx(x), 1.0 / std::sqrt(static_cast<double>(x))));
		max_rcp = std::max(max_rcp, rel_error(sfu::rcp_approx(x), 1.0 / static_cast<double>(x)));
	}
	ctx.expect(max_rsqrt < 1.0e-6 && max_rcp < 1.0e-6, "rsqrt and rcp within 1e-6");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(
	    argc, argv, "prims.sfu",
	    {
	        t::test("fast_exp_within_relative_bound_seed_61", [](t::Context& ctx) {
		        sweep_unary(ctx, 61, [](float x) { return sfu::fast_exp(x); }, [](double x) { return std::exp(x); }, 1.0e-6, 5.0e-6);
		        ctx.expect(sfu::fast_exp(0.0F) == 1.0F && sfu::ex2_approx(-126.0F) == 0x1p-126F && sfu::ex2_approx(-127.0F) == 0.0F &&
		                       std::isinf(sfu::ex2_approx(128.0F)) && std::isnan(sfu::fast_exp(std::numeric_limits<float>::quiet_NaN())),
		                   "fast_exp edge cases");
	        }),
	        t::test("fast_sigmoid_within_relative_bound_seed_62", [](t::Context& ctx) {
		        sweep_unary(ctx, 62, [](float x) { return sfu::fast_sigmoid(x); }, [](double x) { return 1.0 / (1.0 + std::exp(-x)); }, 1.0e-6, 5.0e-6);
		        ctx.expect(sfu::fast_sigmoid(0.0F) == 0.5F && sfu::fast_sigmoid(100.0F) == 1.0F && sfu::fast_sigmoid(-100.0F) == 0.0F,
		                   "fast_sigmoid edge cases");
	        }),
	        t::test("fast_silu_within_relative_bound_seed_63", [](t::Context& ctx) {
		        sweep_unary(ctx, 63, [](float x) { return sfu::fast_silu(x); }, [](double x) { return x / (1.0 + std::exp(-x)); }, 1.0e-6, 5.0e-6);
		        ctx.expect(sfu::fast_silu(0.0F) == 0.0F && sfu::fast_silu(100.0F) == 100.0F && sfu::fast_silu(-100.0F) == 0.0F,
		                   "fast_silu edge cases");
	        }),
	        t::test("fast_softplus_within_relative_bound_seed_64", [](t::Context& ctx) {
		        auto const ref = [](double x) { return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); };
		        sweep_unary(ctx, 64, [](float x) { return sfu::fast_softplus(x); }, ref, 5.0e-6, 5.0e-6);
		        auto constexpr inf = std::numeric_limits<float>::infinity();
		        ctx.expect(sfu::fast_softplus(100.0F) == 100.0F && sfu::fast_softplus(-100.0F) == 0.0F &&
		                       std::isinf(sfu::fast_softplus(inf)) && sfu::fast_softplus(-inf) == 0.0F &&
		                       std::isnan(sfu::fast_softplus(std::numeric_limits<float>::quiet_NaN())),
		                   "fast_softplus edge cases");
	        }),
	        t::test("rsqrt_and_rcp_match_reference_seed_65", [](t::Context& ctx) { rsqrt_and_rcp_match_reference(ctx, 65); }),
	    });
}
