// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.json_model;
import engine.testing;

namespace {

namespace json = engine::json;
namespace model = engine::json_model;
namespace t = engine::testing;

[[nodiscard]] auto bits(double value) -> std::uint64_t { return std::bit_cast<std::uint64_t>(value); }
[[nodiscard]] auto is_real(engine::core::Result<model::Model, json::ReadError> const& r, double exp) -> bool {
	return r && std::holds_alternative<double>(r->value) && bits(std::get<double>(r->value)) == bits(exp);
}
[[nodiscard]] auto is_integer(engine::core::Result<model::Model, json::ReadError> const& r, std::int64_t exp) -> bool {
	return r && std::holds_alternative<std::int64_t>(r->value) && std::get<std::int64_t>(r->value) == exp;
}

auto integer_edges(t::Context& ctx) -> void {
	auto reader = model::make_reader();
	auto constexpr low = std::numeric_limits<std::int64_t>::min();
	auto constexpr high = std::numeric_limits<std::int64_t>::max();
	for (auto off = std::int64_t{0}; off < 4096; ++off) {
		if (!ctx.expect(is_integer(model::read_model(*reader, std::to_string(low + off)), low + off), "near int64 min") ||
		    !ctx.expect(is_integer(model::read_model(*reader, std::to_string(high - off)), high - off), "near int64 max")) {
			return;
		}
	}
	ctx.expect(is_real(model::read_model(*reader, "9223372036854775808"), 0x1p63), "int64 max + 1");
	ctx.expect(is_real(model::read_model(*reader, "-9223372036854775809"), -0x1p63), "int64 min - 1");
	ctx.expect(is_real(model::read_model(*reader, "18446744073709551615"), 0x1p64), "uint64 max");
	ctx.expect(is_integer(model::read_model(*reader, "-0"), 0), "-0");
	ctx.expect(is_real(model::read_model(*reader, "-0.0"), -0.0), "-0.0");
	ctx.expect(is_real(model::read_model(*reader, "1e-400"), 0.0), "1e-400");
	ctx.expect(!model::read_model(*reader, "1e400").has_value() && !model::read_model(*reader, "-1e400").has_value(), "overflows");
}

auto random_integers(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const v = std::bit_cast<std::int64_t>(rng()) / static_cast<std::int64_t>(std::uint64_t{1} << (rng() % 63));
		if (!ctx.expect(is_integer(model::read_model(*reader, std::to_string(v)), v), "random int64")) {
			return;
		}
	}
}

auto big_integers_round(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto lit = std::string{model::coin(rng) ? "" : "-"};
		lit += static_cast<char>('1' + (rng() % 9));
		for (auto d = 19 + (rng() % 60); d > 0; --d) {
			lit += static_cast<char>('0' + (rng() % 10));
		}
		auto expected = 0.0;
		std::ignore = std::from_chars(lit.data(), std::to_address(lit.end()), expected);
		if (!is_real(model::read_model(*reader, lit), expected)) {
			ctx.fail(std::format("big integer {} misread", lit));
			return;
		}
	}
}

auto doubles_round_trip(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const v = model::random_finite(rng);
		auto const shortest = model::number_text(model::real(v));
		auto digits = std::array<char, 40>{};
		auto const w = std::to_chars(digits.data(), std::to_address(digits.end()), v, std::chars_format::scientific, 16);
		if (!is_real(model::read_model(*reader, shortest), v) || !is_real(model::read_model(*reader, std::string_view{digits.data(), w.ptr}), v)) {
			ctx.fail(std::format("double {} misread", shortest));
			return;
		}
	}
}

[[nodiscard]] auto add_decimals(std::string left, std::string right) -> std::string {
	auto const w = std::max(left.size(), right.size());
	left.insert(0, w - left.size(), '0');
	right.insert(0, w - right.size(), '0');
	auto sum = std::string(w, '0');
	auto carry = 0;
	for (auto i = w; i-- > 0;) {
		if (left[i] == '.') {
			sum[i] = '.';
			continue;
		}
		auto const d = (left[i] - '0') + (right[i] - '0') + carry;
		sum[i] = static_cast<char>('0' + (d % 10));
		carry = d / 10;
	}
	if (carry > 0) {
		sum.insert(0, "1");
	}
	while (sum.size() > 1 && sum.front() == '0' && sum[1] != '.') {
		sum.erase(0, 1);
	}
	return sum;
}

auto halfway_cases_round_to_even(t::Context& ctx, std::uint64_t seed, std::size_t count) -> void {
	auto rng = t::generator(seed);
	auto reader = model::make_reader();
	auto const exact_dec = [](double value, int places) {
		auto digits = std::array<char, 512>{};
		auto const w = std::to_chars(digits.data(), std::to_address(digits.end()), value, std::chars_format::fixed, places);
		return std::string{digits.data(), w.ptr};
	};
	auto const dec_last = [](std::string s) {
		for (auto i = s.size(); i-- > 0;) {
			if (s[i] != '.') {
				if (s[i] != '0') {
					--s[i];
					return s;
				}
				s[i] = '9';
			}
		}
		return s;
	};
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const x = std::ldexp(1.0 + (static_cast<double>(rng() >> 12U) * 0x1p-52), static_cast<int>(rng() % 121) - 60);
		auto const next = std::nextafter(x, std::numeric_limits<double>::infinity());
		auto const last_bit = std::ilogb(x) - 52;
		auto const places = std::max(0, 1 - last_bit);
		auto const mid = add_decimals(exact_dec(x, places), exact_dec(std::ldexp(1.0, last_bit - 1), places));
		auto const neg = model::coin(rng);
		auto const sign = neg ? std::string{"-"} : std::string{};
		auto const sgn = [neg](double v) { return neg ? -v : v; };
		auto const exact = places == 0 ? mid + ".0" : mid;
		auto const above = places == 0 ? mid + ".1" : mid + "1";
		auto const below = places == 0 ? dec_last(mid) + ".9" : dec_last(mid) + "9";
		if (!is_real(model::read_model(*reader, sign + exact), sgn((bits(x) & 1U) == 0 ? x : next)) ||
		    !is_real(model::read_model(*reader, sign + above), sgn(next)) ||
		    !is_real(model::read_model(*reader, sign + below), sgn(x))) {
			ctx.fail(std::format("halfway case misread near {} ({})", x, exact));
			return;
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "json.numbers",
	              {
	                  t::test("integer_edges", integer_edges),
	                  t::test("random_integers_seed_1", [](t::Context& ctx) { random_integers(ctx, 1, 100000); }),
	                  t::test("big_integers_round_seed_2", [](t::Context& ctx) { big_integers_round(ctx, 2, 20000); }),
	                  t::test("doubles_round_trip_seed_3", [](t::Context& ctx) { doubles_round_trip(ctx, 3, 200000); }),
	                  t::test("halfway_cases_round_to_even_seed_4", [](t::Context& ctx) { halfway_cases_round_to_even(ctx, 4, 50000); }),
	              });
}
