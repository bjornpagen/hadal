// SPDX-License-Identifier: AGPL-3.0-only
//
// Exhaustive 2^32 fp32 sweep for each transcendental against a double-precision oracle, striped across 16 ctest shards.
import std;
import engine.core;
import engine.prims;
import engine.testing;

namespace {

namespace core = engine::core;
namespace math = engine::device::prims::math;
namespace t = engine::testing;

inline constexpr std::uint64_t shards = 16, stripe_size = std::uint64_t{1} << 16U, total_stripes = (std::uint64_t{1} << 32U) / stripe_size;
static_assert(total_stripes % shards == 0 && total_stripes * stripe_size == (std::uint64_t{1} << 32U));

// Beyond these thresholds the double oracle is exact without libm (e^-40 < 0.5 binary64 ulp, Taylor err < 2^-80).
inline constexpr double small_cutoff = 0x1p-26, saturate_high = 40.0, underflow_low = -150.0;

enum class Fn : std::uint8_t { Exp, Log, Rsqrt, Sigmoid, Silu, Softplus };
constexpr auto fn_names = core::EnumMap<Fn, 6>{.entries = {{
    {"exp", Fn::Exp}, {"log", Fn::Log}, {"rsqrt", Fn::Rsqrt}, {"sigmoid", Fn::Sigmoid}, {"silu", Fn::Silu}, {"softplus", Fn::Softplus},
}}};
static_assert(fn_names.valid_unique());

[[nodiscard]] constexpr auto ulp_at(double exact) -> double {
	auto const exp = static_cast<int>((std::bit_cast<std::uint64_t>(exact) & 0x7ff0'0000'0000'0000ULL) >> 52U) - 1023;
	return exp < -126 ? 0x1p-149 : std::bit_cast<double>(static_cast<std::uint64_t>(exp - 23 + 1023) << 52U);
}
static_assert(ulp_at(0x1p-127) == 0x1p-149 && ulp_at(0x1p-126) == 0x1p-149 && ulp_at(1.0) == 0x1p-23 && ulp_at(-2.0) == 0x1p-22 &&
              ulp_at(0x1p127) == 0x1p104);

struct Sweep {
	bool within_bound = true, nan_to_nan = true, limits_exact = true;
	double bound_ulp = 0.0, worst_ulp = 0.0;
	std::uint32_t worst_input = 0;
};

template<class Evaluate, class Reference>
[[nodiscard]] auto sweep(Evaluate evaluate, Reference reference, double bound_ulp, std::uint64_t shard) -> Sweep {
	auto res = Sweep{.bound_ulp = bound_ulp};
	for (auto stripe = shard; stripe < total_stripes; stripe += shards) {
		auto const first = stripe * stripe_size;
		for (auto bits = first; bits < first + stripe_size; ++bits) {
			auto const input = static_cast<std::uint32_t>(bits);
			auto const x = std::bit_cast<float>(input);
			auto const got = evaluate(x);
			auto const exact = reference(static_cast<double>(x));
			if (std::isnan(exact)) { res.nan_to_nan = res.nan_to_nan && std::isnan(got); continue; }
			auto const nearest = static_cast<float>(exact);
			if (std::isinf(nearest) || std::isinf(got) || exact == 0.0) {
				res.limits_exact = res.limits_exact && got == nearest && std::signbit(got) == std::signbit(nearest);
				continue;
			}
			// Round-to-nearest-even keeps |nearest - exact| <= 0.5 ulp, skipping division once worst_ulp >= 0.5.
			if (static_cast<double>(got) == exact || (got == nearest && res.worst_ulp >= 0.5)) { continue; }
			if (auto const err = std::abs(static_cast<double>(got) - exact) / ulp_at(exact); err > res.worst_ulp) {
				res.worst_ulp = err;
				res.worst_input = input;
			}
		}
	}
	res.within_bound = res.worst_ulp <= bound_ulp;
	return res;
}

template<class Taylor, class General>
[[nodiscard]] auto piecewise(double x, double hi, double hi_val, double lo_val, Taylor taylor, General general) -> double {
	if (std::isnan(x)) { return x; }
	if (x > hi) { return hi_val; }
	if (x < underflow_low) { return lo_val; }
	return std::abs(x) < small_cutoff ? taylor(x) : general(x);
}

[[nodiscard]] auto run_sweep(Fn fn, std::uint64_t shard) -> Sweep {
	auto constexpr inf = std::numeric_limits<double>::infinity(), qnan = std::numeric_limits<double>::quiet_NaN();
	switch (fn) {
	case Fn::Exp:
		return sweep([](float x) { return math::exp(x); },
		             [](double x) { return piecewise(x, 89.0, inf, 0.0, [](double v) { return 1.0 + v + 0.5 * v * v; }, [](double v) { return std::exp(v); }); },
		             1.0, shard);
	case Fn::Log:
		return sweep([](float x) { return math::log(x); },
		             [](double x) { return !(x >= 0.0) ? qnan : (x == 0.0 ? -inf : (std::isinf(x) ? x : std::log(x))); }, 1.0, shard);
	case Fn::Rsqrt:
		return sweep([](float x) { return math::rsqrt(x); }, [](double x) { return !(x >= 0.0) ? qnan : 1.0 / std::sqrt(x); }, 0.51, shard);
	case Fn::Sigmoid:
		return sweep([](float x) { return math::sigmoid(x); },
		             [](double x) { return piecewise(x, saturate_high, 1.0, 0.0, [](double v) { return 0.5 + 0.25 * v; }, [](double v) { return 1.0 / (1.0 + std::exp(-v)); }); },
		             2.5, shard);
	case Fn::Silu:
		return sweep([](float x) { return math::silu(x); },
		             [](double x) { return piecewise(x, saturate_high, x, -0.0, [](double v) { return v * (0.5 + 0.25 * v); }, [](double v) { return v / (1.0 + std::exp(-v)); }); },
		             2.5, shard);
	case Fn::Softplus:
		return sweep([](float x) { return math::softplus(x); },
		             [](double x) {
			             return piecewise(x, saturate_high, x, 0.0, [](double v) { return std::numbers::ln2 + 0.5 * v + 0.125 * v * v; },
			                              [](double v) { return v > 0.0 ? v + std::log1p(std::exp(-v)) : std::log1p(std::exp(v)); });
		             },
		             2.0, shard);
	}
	std::unreachable();
}

[[nodiscard]] auto parse_shard(std::string_view text) -> std::optional<std::uint64_t> {
	auto value = std::uint64_t{0};
	auto const parsed = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (text.empty() || std::make_error_code(parsed.ec) || parsed.ptr != std::to_address(text.end()) || value >= shards) { return std::nullopt; }
	return value;
}

}

auto main(int argc, char** argv) -> int {
	auto const args = t::init(argc, argv);
	auto const usage = [] { std::println("usage: transcendental <exp|log|rsqrt|sigmoid|silu|softplus> <shard 0-{}>", shards - 1); return 2; };
	if (args.size() != 2) { return usage(); }
	auto const fn = fn_names.parse(args[0]);
	auto const shard = parse_shard(args[1]);
	if (!fn || !shard) { return usage(); }
	auto const res = run_sweep(*fn, *shard);
	std::println("{} shard {}: worst {:.4f} ulp at {:a}", args[0], *shard, res.worst_ulp, std::bit_cast<float>(res.worst_input));
	auto suite = t::Suite{std::format("prims.transcendental.{}.{}", args[0], *shard)};
	suite.add("within_ulp_bound", [res](t::Context& ctx) { ctx.expect(res.worst_ulp <= res.bound_ulp && res.within_bound, "within ULP bound"); });
	suite.add("nan_to_nan", [res](t::Context& ctx) { ctx.expect(res.nan_to_nan, "nan wherever undefined"); });
	suite.add("limits_exact", [res](t::Context& ctx) { ctx.expect(res.limits_exact, "infinities and zeros exact"); });
	return suite.run(argc, argv);
}
