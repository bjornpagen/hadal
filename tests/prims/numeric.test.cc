// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace ptx = device::ptx;
namespace decode = device::decode;
namespace t = engine::testing;

using device::Bf16;
using device::Bf16x2;
using device::E4m3;

[[nodiscard]] auto as_double(Bf16 value) -> double {
	return static_cast<double>(device::widen(value));
}

[[nodiscard]] auto bf16_of(double exact_bf16_value) -> Bf16 {
	return {.bits = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(static_cast<float>(exact_bf16_value)) >> 16U)};
}

[[nodiscard]] auto is_nan(Bf16 value) -> bool {
	return std::isnan(as_double(value));
}

/** The bf16 quantum at magnitude `value`: 2^(e - 7) in binade e, never finer than the subnormal step 2^-133. */
[[nodiscard]] auto quantum(double value) -> double {
	return std::ldexp(1.0, std::max(std::ilogb(value) - 7, -133));
}

/**
 * The oracle for one bf16 fma: the exact a * b + c held as an unevaluated double sum (two-sum), rounded to the
 * nearest bf16 with ties to even by scaling to the quantum and `nearbyint`.
 */
[[nodiscard]] auto oracle_fma(Bf16 a, Bf16 b, Bf16 c) -> Bf16 {
	constexpr auto canonical_nan = Bf16{.bits = 0x7fff};
	auto const x = as_double(a);
	auto const y = as_double(b);
	auto const z = as_double(c);
	if (std::isnan(x) || std::isnan(y) || std::isnan(z)) {
		return canonical_nan;
	}
	if ((std::isinf(x) && y == 0.0) || (std::isinf(y) && x == 0.0)) {
		return canonical_nan;
	}
	// a * b is exact in double: 16 significant bits, exponents within double's range.
	auto const product = x * y;
	if (std::isinf(product) && std::isinf(z) && std::signbit(product) != std::signbit(z)) {
		return canonical_nan;
	}
	if (std::isinf(product)) {
		return bf16_of(product);
	}
	if (std::isinf(z)) {
		return c;
	}
	if (product == 0.0 && z == 0.0) {
		return bf16_of(std::signbit(product) && std::signbit(z) ? -0.0 : 0.0);
	}
	auto const sum = product + z;
	auto const virtual_z = sum - product;
	auto const error = (product - (sum - virtual_z)) + (z - virtual_z);
	if (sum == 0.0) {
		return bf16_of(0.0);
	}
	auto const step = quantum(std::abs(sum));
	auto const scaled = sum / step;
	auto rounded = std::nearbyint(scaled);
	if (error != 0.0 && std::abs(scaled - std::trunc(scaled)) == 0.5) {
		// Exactly on a midpoint in the double sum: the lost error decides.
		rounded = (error > 0.0) == (sum > 0.0) ? std::trunc(scaled) + std::copysign(1.0, sum) : std::trunc(scaled);
	}
	auto const result = rounded * step;
	if (std::abs(result) >= 0x1p128) {
		return bf16_of(std::copysign(std::numeric_limits<double>::infinity(), sum));
	}
	return bf16_of(result == 0.0 ? std::copysign(0.0, sum) : result);
}

[[nodiscard]] auto same(Bf16 got, Bf16 expected) -> bool {
	return is_nan(expected) ? got.bits == 0x7fff : got == expected;
}

/** bf16 bits with exponents drawn near each other (where rounding happens) or anywhere (where only the sign does). */
struct Bf16Generator {
	std::mt19937_64 random;

	[[nodiscard]] auto any() -> Bf16 {
		return {.bits = static_cast<std::uint16_t>(random() & 0xffffU)};
	}

	[[nodiscard]] auto near(int exponent_field) -> Bf16 {
		auto const spread = static_cast<int>(random() % 21) - 10;
		auto const field = std::clamp(exponent_field + spread, 0, 254);
		auto const sign = static_cast<std::uint32_t>(random() & 1U) << 15U;
		auto const mantissa = static_cast<std::uint32_t>(random() & 0x7fU);
		return {.bits = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(field) << 7U) | mantissa)};
	}
};

auto fma_model_agrees_with_the_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = Bf16Generator{.random = t::generator(seed)};
	for (auto trial = 0; trial < 2'000'000; ++trial) {
		auto const a = generator.any();
		auto const b = trial % 2 == 0 ? generator.any() : generator.near(127);
		auto const product_field =
		    (static_cast<int>((std::uint32_t{a.bits} >> 7U) & 0xffU) + static_cast<int>((std::uint32_t{b.bits} >> 7U) & 0xffU)) - 127;
		auto const c = trial % 3 == 0 ? generator.any() : generator.near(std::clamp(product_field, 0, 254));
		if (!ctx.expect(same(ptx::fma_rn(a, b, c), oracle_fma(a, b, c)), "fma_rn matches exact two-sum oracle")) {
			return;
		}
	}
}

/** The decode's own fma, over every bf16: x * 2^120 + (-0) and + (+0). */
auto fma_model_agrees_on_every_scaling(t::Context& ctx) -> void {
	for (auto bits = 0U; bits <= 0xffffU; ++bits) {
		auto const a = Bf16{.bits = static_cast<std::uint16_t>(bits)};
		for (auto const addend : {Bf16{.bits = 0x8000}, Bf16{.bits = 0}}) {
			auto const scale = device::first(decode::two_to_120);
			if (!ctx.expect(same(ptx::fma_rn(a, scale, addend), oracle_fma(a, scale, addend)), "scaling fma_rn matches oracle")) {
				return;
			}
		}
	}
}

/** Each finite code's value, from its fields by an independent formula. */
[[nodiscard]] auto oracle_value(std::uint8_t code) -> double {
	auto const sign = (code & 0x80U) != 0 ? -1.0 : 1.0;
	auto const exponent = static_cast<int>((std::uint32_t{code} >> 3U) & 0xfU);
	auto const mantissa = static_cast<double>(code & 0x7U);
	return sign * (exponent == 0 ? std::ldexp(mantissa / 8.0, -6) : std::ldexp(1.0 + mantissa / 8.0, exponent - 7));
}

auto every_finite_code_converts_exactly(t::Context& ctx) -> void {
	auto finite = 0;
	for (auto code = 0U; code < 256; ++code) {
		auto const e4m3 = E4m3{.bits = static_cast<std::uint8_t>(code)};
		if (!device::finite(e4m3)) {
			continue;
		}
		++finite;
		auto const expected = oracle_value(static_cast<std::uint8_t>(code));
		auto const bf = as_double(device::to_bf16(e4m3));
		ctx.expect_eq(static_cast<double>(device::value(e4m3)), expected);
		ctx.expect_eq(bf, expected);
		ctx.expect_eq(std::signbit(bf), std::signbit(expected));
	}
	ctx.expect_eq(finite, 254);
}

/** Decoding through the instruction models gives the exact bf16 of every code, in every place of a word. */
auto decode_is_exact_for_every_pair_of_codes(t::Context& ctx) -> void {
	for (auto first = 0U; first < 256; ++first) {
		for (auto second = 0U; second < 256; ++second) {
			auto const x = E4m3{.bits = static_cast<std::uint8_t>(first)};
			auto const y = E4m3{.bits = static_cast<std::uint8_t>(second)};
			if (!device::finite(x) || !device::finite(y)) {
				continue;
			}
			auto const got = decode::model(decode::encode(x, y, y, x));
			if (!ctx.expect(got.top == device::pack(device::to_bf16(x), device::to_bf16(y)), "top pair exact") ||
			    !ctx.expect(got.bottom == device::pack(device::to_bf16(y), device::to_bf16(x)), "bottom pair exact")) {
				return;
			}
		}
	}
}

auto decode_is_exact_for_random_words(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	auto const draw = [&random] {
		for (;;) {
			auto const code = E4m3{.bits = static_cast<std::uint8_t>(random() & 0xffU)};
			if (device::finite(code)) {
				return code;
			}
		}
	};
	for (auto trial = 0; trial < 1'000'000; ++trial) {
		auto const codes = std::array{draw(), draw(), draw(), draw()};
		auto const got = decode::model(decode::encode(codes[0], codes[1], codes[2], codes[3]));
		if (!ctx.expect(got.top == device::pack(device::to_bf16(codes[0]), device::to_bf16(codes[1])), "random top pair exact") ||
		    !ctx.expect(got.bottom == device::pack(device::to_bf16(codes[2]), device::to_bf16(codes[3])), "random bottom pair exact")) {
			return;
		}
	}
}

/** Folding 2^120 into the scale instead is not exact: the payload alone is 2^-120 times the value. */
auto the_payload_is_the_value_scaled_by_two_to_minus_120(t::Context& ctx) -> void {
	for (auto code = 0U; code < 256; ++code) {
		auto const e4m3 = E4m3{.bits = static_cast<std::uint8_t>(code)};
		if (device::finite(e4m3)) {
			auto const payload = Bf16{.bits = static_cast<std::uint16_t>(decode::payload(e4m3))};
			ctx.expect_eq(as_double(payload), std::ldexp(oracle_value(static_cast<std::uint8_t>(code)), -120));
		}
	}
}

/** The nearest bf16 to a float by distance, ties to the even neighbour. */
[[nodiscard]] auto oracle_round(float value) -> std::uint16_t {
	auto const bits = std::bit_cast<std::uint32_t>(value);
	if (std::isnan(value)) {
		return 0x7fff;
	}
	auto const below = static_cast<std::uint16_t>(bits >> 16U);
	auto const above = static_cast<std::uint16_t>(below + 1U);
	auto const low = static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(below) << 16U));
	auto const high_float = std::bit_cast<float>(static_cast<std::uint32_t>(above) << 16U);
	// Past the largest finite bf16 the upper neighbour is infinity, at the distance the next binade would have.
	auto const high = std::isinf(high_float) ? std::copysign(0x1p128, static_cast<double>(value)) : static_cast<double>(high_float);
	auto const exact = static_cast<double>(value);
	auto const to_low = std::abs(exact - low);
	auto const to_high = std::abs(high - exact);
	if (to_low < to_high || (to_low == to_high && (below & 1U) == 0)) {
		return below;
	}
	return above;
}

auto rounding_to_bf16_is_nearest_even(t::Context& ctx, std::uint64_t seed) -> void {
	for (auto high = 0U; high <= 0xffffU; ++high) {
		for (auto const low : {0x0000U, 0x0001U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU}) {
			auto const value = std::bit_cast<float>((high << 16U) | low);
			if (!std::isnan(value) && (high & 0x7fffU) != 0x7f80U &&
			    !ctx.expect_eq(device::round_to_bf16(value).bits, oracle_round(value))) {
				return;
			}
		}
	}
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 4'000'000; ++trial) {
		auto const value = std::bit_cast<float>(static_cast<std::uint32_t>(random()));
		if (!std::isnan(value) && !std::isinf(value) && !ctx.expect_eq(device::round_to_bf16(value).bits, oracle_round(value))) {
			return;
		}
	}
	ctx.expect_eq(device::round_to_bf16(std::numeric_limits<float>::quiet_NaN()).bits, std::uint16_t{0x7fff});
	ctx.expect_eq(device::round_to_bf16(std::numeric_limits<float>::infinity()).bits, std::uint16_t{0x7f80});
}

/** bf16 widening is exact and inverts rounding on every bf16. */
auto widening_round_trips_every_bf16(t::Context& ctx) -> void {
	for (auto bits = 0U; bits <= 0xffffU; ++bits) {
		auto const value = Bf16{.bits = static_cast<std::uint16_t>(bits)};
		auto const wide = device::widen(value);
		if (!ctx.expect(std::isnan(wide) ? (bits & 0x7fffU) > 0x7f80U : device::round_to_bf16(wide) == value,
		                "bf16 widening round-trips")) {
			return;
		}
	}
}

/** The byte permutes the widening uses give exactly the bf16's fp32 bits, for both halves of every register. */
auto permute_widening_matches_the_bits(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 1'000'000; ++trial) {
		auto const pair = Bf16x2{.bits = static_cast<std::uint32_t>(random())};
		if (!ctx.expect_eq(device::widening::first_bits(pair), static_cast<std::uint32_t>(device::first(pair).bits) << 16U) ||
		    !ctx.expect_eq(device::widening::second_bits(pair), static_cast<std::uint32_t>(device::second(pair).bits) << 16U)) {
			return;
		}
	}
}

/** `lop3` under the decode's table is the bitwise select, and every table is the boolean function it encodes. */
auto lop3_tables_are_their_truth_tables(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 100'000; ++trial) {
		auto const a = static_cast<std::uint32_t>(random());
		auto const b = static_cast<std::uint32_t>(random());
		auto const c = static_cast<std::uint32_t>(random());
		if (!ctx.expect_eq(ptx::lop3(a, b, c, decode::select_lut), (c & a) | (~c & b)) ||
		    !ctx.expect_eq(ptx::lop3(a, b, c, 0xF0U), a) || !ctx.expect_eq(ptx::lop3(a, b, c, 0xCCU), b) ||
		    !ctx.expect_eq(ptx::lop3(a, b, c, 0xAAU), c) || !ctx.expect_eq(ptx::lop3(a, b, c, 0x96U), a ^ b ^ c) ||
		    !ctx.expect_eq(ptx::lop3(a, b, c, 0x80U), a & b & c)) {
			return;
		}
	}
}

/** `prmt`'s sign-replicate mode fills a byte with its source byte's top bit. */
auto prmt_selects_and_replicates_bytes(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 100'000; ++trial) {
		auto const a = static_cast<std::uint32_t>(random());
		auto const b = static_cast<std::uint32_t>(random());
		auto const source = static_cast<std::uint64_t>(a) | (static_cast<std::uint64_t>(b) << 32U);
		auto const selector = static_cast<std::uint32_t>(random() & 0xffffU);
		auto expected = std::uint32_t{0};
		for (auto byte = 0U; byte < 4; ++byte) {
			auto const nibble = (selector >> (4U * byte)) & 0xfU;
			auto const picked = static_cast<std::uint32_t>((source >> (8U * (nibble % 8U))) & 0xffU);
			auto const placed = nibble >= 8U ? ((picked >= 0x80U) ? 0xffU : 0U) : picked;
			expected |= placed << (8U * byte);
		}
		if (!ctx.expect_eq(ptx::prmt(a, b, selector), expected)) {
			return;
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.numeric",
	              {
	                  t::test("every_finite_e4m3_code_converts_exactly", every_finite_code_converts_exactly),
	                  t::test("payload_scaled_by_two_to_minus_120", the_payload_is_the_value_scaled_by_two_to_minus_120),
	                  t::test("decode_exact_for_every_pair_of_codes", decode_is_exact_for_every_pair_of_codes),
	                  t::test("decode_exact_for_random_words_seed_11", [](t::Context& ctx) { decode_is_exact_for_random_words(ctx, 11); }),
	                  t::test("fma_model_agrees_on_every_scaling", fma_model_agrees_on_every_scaling),
	                  t::test("fma_model_agrees_with_oracle_seed_12", [](t::Context& ctx) { fma_model_agrees_with_the_oracle(ctx, 12); }),
	                  t::test("fma_model_agrees_with_oracle_seed_13", [](t::Context& ctx) { fma_model_agrees_with_the_oracle(ctx, 13); }),
	                  t::test("rounding_to_bf16_nearest_even_seed_14", [](t::Context& ctx) { rounding_to_bf16_is_nearest_even(ctx, 14); }),
	                  t::test("widening_round_trips_every_bf16", widening_round_trips_every_bf16),
	                  t::test("permute_widening_matches_bits_seed_15",
	                          [](t::Context& ctx) { permute_widening_matches_the_bits(ctx, 15); }),
	                  t::test("lop3_tables_are_truth_tables_seed_16",
	                          [](t::Context& ctx) { lop3_tables_are_their_truth_tables(ctx, 16); }),
	                  t::test("prmt_selects_and_replicates_bytes_seed_17",
	                          [](t::Context& ctx) { prmt_selects_and_replicates_bytes(ctx, 17); }),
	              });
}
