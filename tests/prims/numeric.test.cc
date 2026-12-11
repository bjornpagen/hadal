// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.prims_test_support;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace ptx = device::ptx;
namespace decode = device::decode;
namespace support = engine::prims_test;
namespace t = engine::testing;
using device::Bf16, device::Bf16x2, device::E4m3;

[[nodiscard]] auto as_double(Bf16 v) -> double { return static_cast<double>(device::widen(v)); }
[[nodiscard]] auto bf16_of(double x) -> Bf16 {
	return {.bits = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(static_cast<float>(x)) >> 16U)};
}
[[nodiscard]] auto same_bf16(Bf16 got, Bf16 exp) -> bool { return std::isnan(as_double(exp)) ? got.bits == 0x7fff : got == exp; }

// Exact BF16 FMA oracle via double two-sum + ties-to-even rounding at the BF16 quantum.
[[nodiscard]] auto oracle_fma(Bf16 a, Bf16 b, Bf16 c) -> Bf16 {
	constexpr auto nan = Bf16{.bits = 0x7fff};
	auto const x = as_double(a), y = as_double(b), z = as_double(c);
	if (std::isnan(x) || std::isnan(y) || std::isnan(z) || (std::isinf(x) && y == 0.0) || (std::isinf(y) && x == 0.0)) { return nan; }
	auto const prod = x * y;
	if (std::isinf(prod) && std::isinf(z) && std::signbit(prod) != std::signbit(z)) { return nan; }
	if (std::isinf(prod)) { return bf16_of(prod); }
	if (std::isinf(z)) { return c; }
	if (prod == 0.0 && z == 0.0) { return bf16_of(std::signbit(prod) && std::signbit(z) ? -0.0 : 0.0); }
	auto const sum = prod + z;
	auto const vz = sum - prod;
	auto const err = (prod - (sum - vz)) + (z - vz);
	if (sum == 0.0) { return bf16_of(0.0); }
	auto const step = std::ldexp(1.0, std::max(std::ilogb(std::abs(sum)) - 7, -133));
	auto const scaled = sum / step;
	auto rounded = std::nearbyint(scaled);
	if (err != 0.0 && std::abs(scaled - std::trunc(scaled)) == 0.5) {
		rounded = (err > 0.0) == (sum > 0.0) ? std::trunc(scaled) + std::copysign(1.0, sum) : std::trunc(scaled);
	}
	auto const res = rounded * step;
	if (std::abs(res) >= 0x1p128) { return bf16_of(std::copysign(std::numeric_limits<double>::infinity(), sum)); }
	return bf16_of(res == 0.0 ? std::copysign(0.0, sum) : res);
}

auto fma_model_agrees_with_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto const any = [&] { return Bf16{.bits = static_cast<std::uint16_t>(rng() & 0xffffU)}; };
	auto const near = [&](int exp_field) {
		auto const field = std::clamp(exp_field + static_cast<int>(rng() % 21) - 10, 0, 254);
		return Bf16{.bits = static_cast<std::uint16_t>((static_cast<std::uint32_t>(rng() & 1U) << 15U) |
		                                               (static_cast<std::uint32_t>(field) << 7U) | static_cast<std::uint32_t>(rng() & 0x7fU))};
	};
	for (auto trial = 0; trial < 2'000'000; ++trial) {
		auto const a = any(), b = trial % 2 == 0 ? any() : near(127);
		auto const prod = static_cast<int>((std::uint32_t{a.bits} >> 7U) & 0xffU) + static_cast<int>((std::uint32_t{b.bits} >> 7U) & 0xffU) - 127;
		auto const c = trial % 3 == 0 ? any() : near(std::clamp(prod, 0, 254));
		if (!ctx.expect(same_bf16(ptx::fma_rn(a, b, c), oracle_fma(a, b, c)), "fma_rn matches oracle")) { return; }
	}
}

auto fma_model_agrees_on_every_scaling(t::Context& ctx) -> void {
	auto const scale = device::first(decode::two_to_120);
	for (auto bits = 0U; bits <= 0xffffU; ++bits) {
		auto const a = Bf16{.bits = static_cast<std::uint16_t>(bits)};
		for (auto const addend : {Bf16{0x8000}, Bf16{0}}) {
			if (!ctx.expect(same_bf16(ptx::fma_rn(a, scale, addend), oracle_fma(a, scale, addend)), "scaling fma_rn")) { return; }
		}
	}
}

auto e4m3_conversions_and_decode_exact(t::Context& ctx, std::uint64_t seed) -> void {
	auto finite = 0;
	for (auto first = 0U; first < 256U; ++first) {
		auto const x = E4m3{.bits = static_cast<std::uint8_t>(first)};
		if (!device::finite(x)) { continue; }
		++finite;
		auto const exp = support::e4m3_value(static_cast<std::uint8_t>(first));
		auto const bf = as_double(device::to_bf16(x));
		ctx.expect(static_cast<double>(device::value(x)) == exp && bf == exp && std::signbit(bf) == std::signbit(exp) &&
		               as_double(Bf16{.bits = static_cast<std::uint16_t>(decode::payload(x))}) == std::ldexp(exp, -120),
		           "E4M3 value, BF16, and payload exact");
		for (auto second = 0U; second < 256U; ++second) {
			auto const y = E4m3{.bits = static_cast<std::uint8_t>(second)};
			if (!device::finite(y)) { continue; }
			auto const got = decode::model(decode::encode(x, y, y, x));
			if (!ctx.expect(got.top == device::pack(device::to_bf16(x), device::to_bf16(y)) &&
			                    got.bottom == device::pack(device::to_bf16(y), device::to_bf16(x)),
			                "decode pair exact")) {
				return;
			}
		}
	}
	ctx.expect_eq(finite, 254);
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 1'000'000; ++trial) {
		auto const c = std::array{support::draw_finite_e4m3(rng), support::draw_finite_e4m3(rng), support::draw_finite_e4m3(rng),
		                          support::draw_finite_e4m3(rng)};
		auto const got = decode::model(decode::encode(c[0], c[1], c[2], c[3]));
		if (!ctx.expect(got.top == device::pack(device::to_bf16(c[0]), device::to_bf16(c[1])) &&
		                    got.bottom == device::pack(device::to_bf16(c[2]), device::to_bf16(c[3])),
		                "random decode exact")) {
			return;
		}
	}
}

[[nodiscard]] auto oracle_round_bf16(float value) -> std::uint16_t {
	if (std::isnan(value)) { return 0x7fff; }
	auto const below = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16U);
	auto const above = static_cast<std::uint16_t>(below + 1U);
	auto const low = static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(below) << 16U));
	auto const hi_f = std::bit_cast<float>(static_cast<std::uint32_t>(above) << 16U);
	auto const high = std::isinf(hi_f) ? std::copysign(0x1p128, static_cast<double>(value)) : static_cast<double>(hi_f);
	auto const to_low = std::abs(static_cast<double>(value) - low), to_high = std::abs(high - static_cast<double>(value));
	return (to_low < to_high || (to_low == to_high && (below & 1U) == 0)) ? below : above;
}

auto rounding_and_widening_bf16(t::Context& ctx, std::uint64_t seed) -> void {
	for (auto high = 0U; high <= 0xffffU; ++high) {
		auto const v = Bf16{.bits = static_cast<std::uint16_t>(high)};
		auto const wide = device::widen(v);
		if (!ctx.expect(std::isnan(wide) ? (high & 0x7fffU) > 0x7f80U : device::round_to_bf16(wide) == v, "widen round-trip")) { return; }
		for (auto const low : {0x0000U, 0x0001U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU}) {
			auto const f = std::bit_cast<float>((high << 16U) | low);
			if (!std::isnan(f) && (high & 0x7fffU) != 0x7f80U && !ctx.expect_eq(device::round_to_bf16(f).bits, oracle_round_bf16(f))) { return; }
		}
	}
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 4'000'000; ++trial) {
		auto const f = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
		if (!std::isnan(f) && !std::isinf(f) && !ctx.expect_eq(device::round_to_bf16(f).bits, oracle_round_bf16(f))) { return; }
	}
	ctx.expect(device::round_to_bf16(std::numeric_limits<float>::quiet_NaN()).bits == 0x7fffU &&
	               device::round_to_bf16(std::numeric_limits<float>::infinity()).bits == 0x7f80U,
	           "BF16 NaN and inf rounding exact");
}

auto ptx_bit_ops_match_models(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 1'000'000; ++trial) {
		auto const pair = Bf16x2{.bits = static_cast<std::uint32_t>(rng())};
		if (!ctx.expect(device::widening::first_bits(pair) == (static_cast<std::uint32_t>(device::first(pair).bits) << 16U) &&
		                    device::widening::second_bits(pair) == (static_cast<std::uint32_t>(device::second(pair).bits) << 16U),
		                "permute widening exact")) {
			return;
		}
	}
	for (auto trial = 0; trial < 100'000; ++trial) {
		auto const a = static_cast<std::uint32_t>(rng()), b = static_cast<std::uint32_t>(rng()), c = static_cast<std::uint32_t>(rng());
		auto const src = static_cast<std::uint64_t>(a) | (static_cast<std::uint64_t>(b) << 32U);
		auto const sel = static_cast<std::uint32_t>(rng() & 0xffffU);
		auto exp_prmt = std::uint32_t{0};
		for (auto byte = 0U; byte < 4U; ++byte) {
			auto const nib = (sel >> (4U * byte)) & 0xfU;
			auto const picked = static_cast<std::uint32_t>((src >> (8U * (nib % 8U))) & 0xffU);
			exp_prmt |= (nib >= 8U ? (picked >= 0x80U ? 0xffU : 0U) : picked) << (8U * byte);
		}
		if (!ctx.expect(ptx::lop3(a, b, c, decode::select_lut) == ((c & a) | (~c & b)) && ptx::lop3(a, b, c, 0xF0U) == a &&
		                    ptx::lop3(a, b, c, 0xCCU) == b && ptx::lop3(a, b, c, 0xAAU) == c && ptx::lop3(a, b, c, 0x96U) == (a ^ b ^ c) &&
		                    ptx::lop3(a, b, c, 0x80U) == (a & b & c) && ptx::prmt(a, b, sel) == exp_prmt,
		                "lop3 and prmt match truth tables")) {
			return;
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.numeric",
	              {t::test("e4m3_conversions_and_decode_exact_seed_11", [](t::Context& ctx) { e4m3_conversions_and_decode_exact(ctx, 11); }),
	               t::test("fma_model_agrees_on_every_scaling", fma_model_agrees_on_every_scaling),
	               t::test("fma_model_agrees_with_oracle_seed_12", [](t::Context& ctx) { fma_model_agrees_with_oracle(ctx, 12); }),
	               t::test("fma_model_agrees_with_oracle_seed_13", [](t::Context& ctx) { fma_model_agrees_with_oracle(ctx, 13); }),
	               t::test("rounding_and_widening_bf16_seed_14", [](t::Context& ctx) { rounding_and_widening_bf16(ctx, 14); }),
	               t::test("ptx_bit_ops_match_models_seed_15", [](t::Context& ctx) { ptx_bit_ops_match_models(ctx, 15); })});
}
