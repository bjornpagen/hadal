// SPDX-License-Identifier: AGPL-3.0-only
//
// Every fp32 input through each transcendental, against a double-precision reference: the stated ulp bound holds
// everywhere, nan goes to nan, and infinities and zeros go to the limits. The 2^32 inputs are split into shards, one
// ctest case each, so the sweep runs in parallel within each case's deadline.
import std;
import engine.prims;
import engine.testing;

namespace {

namespace math = engine::device::prims::math;
namespace t = engine::testing;

inline constexpr std::uint64_t shards = 16;
inline constexpr std::uint64_t stripe_size = std::uint64_t{1} << 16U;
inline constexpr std::uint64_t total_stripes = (std::uint64_t{1} << 32U) / stripe_size;
static_assert(total_stripes % shards == 0 && total_stripes * stripe_size == (std::uint64_t{1} << 32U));

// Beyond these thresholds the double-precision reference is exact without invoking libm: e^-40 < 2^-57 (< 0.5 binary64
// ulp), e^-150 < 2^-216 (< 2^-67 fp32 subnormal ulp), and Taylor remainders on |x| < 2^-26 stay below 2^-80.
inline constexpr double small_cutoff = 0x1p-26;
inline constexpr double saturate_high = 40.0;
inline constexpr double underflow_low = -150.0;

[[nodiscard]] auto reference_exp(double x) -> double {
	if (std::isnan(x)) {
		return x;
	}
	if (x > 89.0) {
		return std::numeric_limits<double>::infinity();
	}
	if (x < underflow_low) {
		return 0.0;
	}
	if (std::abs(x) < small_cutoff) {
		return 1.0 + x + 0.5 * x * x;
	}
	return std::exp(x);
}

[[nodiscard]] auto reference_log(double x) -> double {
	if (!(x >= 0.0)) {
		return std::numeric_limits<double>::quiet_NaN();
	}
	if (x == 0.0) {
		return -std::numeric_limits<double>::infinity();
	}
	if (std::isinf(x)) {
		return x;
	}
	return std::log(x);
}

[[nodiscard]] auto reference_rsqrt(double x) -> double {
	if (!(x >= 0.0)) {
		return std::numeric_limits<double>::quiet_NaN();
	}
	return 1.0 / std::sqrt(x);
}

[[nodiscard]] auto reference_sigmoid(double x) -> double {
	if (std::isnan(x)) {
		return x;
	}
	if (x > saturate_high) {
		return 1.0;
	}
	if (x < underflow_low) {
		return 0.0;
	}
	if (std::abs(x) < small_cutoff) {
		return 0.5 + 0.25 * x;
	}
	return 1.0 / (1.0 + std::exp(-x));
}

[[nodiscard]] auto reference_silu(double x) -> double {
	if (std::isnan(x)) {
		return x;
	}
	if (x > saturate_high) {
		return x;
	}
	if (x < underflow_low) {
		return -0.0;
	}
	if (std::abs(x) < small_cutoff) {
		return x * (0.5 + 0.25 * x);
	}
	return x / (1.0 + std::exp(-x));
}

[[nodiscard]] auto reference_softplus(double x) -> double {
	if (std::isnan(x)) {
		return x;
	}
	if (x > saturate_high) {
		return x;
	}
	if (x < underflow_low) {
		return 0.0;
	}
	if (std::abs(x) < small_cutoff) {
		return std::numbers::ln2 + 0.5 * x + 0.125 * x * x;
	}
	return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}

/** The fp32 ulp at the exact finite non-zero value `exact`: the subnormal step below 2^-126. */
[[nodiscard]] constexpr auto ulp_at(double exact) -> double {
	auto const exp_bits = std::bit_cast<std::uint64_t>(exact) & 0x7ff0'0000'0000'0000ULL;
	auto const exponent = static_cast<int>(exp_bits >> 52U) - 1023;
	if (exponent < -126) {
		return 0x1p-149;
	}
	return std::bit_cast<double>(static_cast<std::uint64_t>(exponent - 23 + 1023) << 52U);
}

static_assert(ulp_at(0x1p-127) == 0x1p-149);
static_assert(ulp_at(0x1p-126) == 0x1p-149);
static_assert(ulp_at(1.0) == 0x1p-23);
static_assert(ulp_at(-2.0) == 0x1p-22);
static_assert(ulp_at(0x1p127) == 0x1p104);

struct Sweep {
	bool within_bound;
	bool nan_to_nan;
	bool limits_exact;
	double bound_ulp;
	double worst_ulp;
	std::uint32_t worst_input;
};

template<class Evaluate, class Reference>
[[nodiscard]] auto sweep(Evaluate evaluate, Reference reference, double bound_ulp, std::uint64_t shard) -> Sweep {
	auto result = Sweep{.within_bound = true,
	                    .nan_to_nan = true,
	                    .limits_exact = true,
	                    .bound_ulp = bound_ulp,
	                    .worst_ulp = 0.0,
	                    .worst_input = 0};
	// Stripe 65,536-value runs round-robin across shards so every shard carries the same exponent mix while keeping
	// branches predictable inside each run; the disjoint union covers all 2^32 fp32 bit patterns.
	for (auto stripe = shard; stripe < total_stripes; stripe += shards) {
		auto const first = stripe * stripe_size;
		auto const last = first + stripe_size;
		for (auto bits = first; bits < last; ++bits) {
			auto const input = static_cast<std::uint32_t>(bits);
			auto const x = std::bit_cast<float>(input);
			auto const got = evaluate(x);
			auto const exact = reference(static_cast<double>(x));
			if (std::isnan(exact)) {
				result.nan_to_nan = result.nan_to_nan && std::isnan(got);
				continue;
			}
			auto const nearest = static_cast<float>(exact);
			if (std::isinf(nearest) || std::isinf(got) || exact == 0.0) {
				result.limits_exact = result.limits_exact && got == nearest && std::signbit(got) == std::signbit(nearest);
				continue;
			}
			// Round-to-nearest-even guarantees |nearest - exact| <= 0.5 ulp, so an exact or nearest-rounded match cannot
			// raise worst_ulp once a >= 0.5 ulp sample has been seen in the shard.
			if (static_cast<double>(got) == exact || (got == nearest && result.worst_ulp >= 0.5)) {
				continue;
			}
			auto const error = std::abs(static_cast<double>(got) - exact) / ulp_at(exact);
			if (error > result.worst_ulp) {
				result.worst_ulp = error;
				result.worst_input = input;
			}
		}
	}
	result.within_bound = result.worst_ulp <= bound_ulp;
	return result;
}

/** The sweep of one function's shard, against the bound the header states for it; nothing for an unknown name. */
[[nodiscard]] auto run_sweep(std::string_view name, std::uint64_t shard) -> std::optional<Sweep> {
	if (name == "exp") {
		return sweep([](float x) { return math::exp(x); }, reference_exp, 1.0, shard);
	}
	if (name == "log") {
		return sweep([](float x) { return math::log(x); }, reference_log, 1.0, shard);
	}
	if (name == "rsqrt") {
		return sweep([](float x) { return math::rsqrt(x); }, reference_rsqrt, 0.51, shard);
	}
	if (name == "sigmoid") {
		return sweep([](float x) { return math::sigmoid(x); }, reference_sigmoid, 2.5, shard);
	}
	if (name == "silu") {
		return sweep([](float x) { return math::silu(x); }, reference_silu, 2.5, shard);
	}
	if (name == "softplus") {
		return sweep([](float x) { return math::softplus(x); }, reference_softplus, 2.0, shard);
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_shard(std::string_view text) -> std::optional<std::uint64_t> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = std::uint64_t{0};
	auto const parsed = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (std::make_error_code(parsed.ec) || parsed.ptr != std::to_address(text.end()) || value >= shards) {
		return std::nullopt;
	}
	return value;
}

}

auto main(int argc, char** argv) -> int {
	auto const arguments = t::init(argc, argv);
	auto const usage = [] {
		std::println("usage: transcendental <exp|log|rsqrt|sigmoid|silu|softplus> <shard 0-{}>", shards - 1);
		return 2;
	};
	if (arguments.size() != 2) {
		return usage();
	}
	auto const name = arguments[0];
	auto const shard = parse_shard(arguments[1]);
	if (!shard) {
		return usage();
	}
	auto const swept = run_sweep(name, *shard);
	if (!swept) {
		return usage();
	}
	auto const& result = *swept;
	std::println("{} shard {}: worst {:.4f} ulp at {:a}", name, *shard, result.worst_ulp, std::bit_cast<float>(result.worst_input));
	auto suite = t::Suite{std::format("prims.transcendental.{}.{}", name, *shard)};
	suite.add("within_ulp_bound", [result](t::Context& ctx) {
		ctx.expect_le(result.worst_ulp, result.bound_ulp);
		ctx.expect(result.within_bound, "within stated ulp bound on every input of shard");
	});
	suite.add("nan_to_nan", [result](t::Context& ctx) { ctx.expect(result.nan_to_nan, "nan wherever exact function is undefined"); });
	suite.add("limits_exact",
	          [result](t::Context& ctx) { ctx.expect(result.limits_exact, "infinities and zeros match exact rounding"); });
	return suite.run(argc, argv);
}
