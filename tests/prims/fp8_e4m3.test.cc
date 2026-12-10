// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace t = engine::testing;

using device::Accumulator;
using device::Bf16;
using device::Chunk;
using device::E4m3;
using device::Fp8E4m3Tile;

[[nodiscard]] auto oracle_e4m3_value(std::uint8_t code) -> double {
	auto const sign = (code & 0x80U) != 0U ? -1.0 : 1.0;
	auto const exponent = static_cast<int>((static_cast<unsigned>(code) >> 3U) & 0xfU);
	auto const mantissa = static_cast<double>(code & 0x7U);
	return sign * (exponent == 0 ? std::ldexp(mantissa / 8.0, -6) : std::ldexp(1.0 + mantissa / 8.0, exponent - 7));
}

/** Brute-force nearest-even finite-saturating FP8 E4M3FN encoder oracle over all 127 non-negative finite codes. */
[[nodiscard]] auto oracle_round_to_e4m3(float x) -> E4m3 {
	auto const negative = std::signbit(x);
	auto const sign_bit = negative ? 0x80U : 0U;
	if (std::isnan(x)) {
		return {.bits = static_cast<unsigned char>(sign_bit | 0x7fU)};
	}
	auto const ax = std::abs(static_cast<double>(x));
	if (ax >= 448.0) {
		return {.bits = static_cast<unsigned char>(sign_bit | 0x7eU)};
	}
	auto best = 0U;
	auto best_dist = std::numeric_limits<double>::infinity();
	for (auto code = 0U; code <= 0x7eU; ++code) {
		auto const dist = std::abs(ax - oracle_e4m3_value(static_cast<std::uint8_t>(code)));
		if (dist < best_dist || (dist == best_dist && (code & 1U) == 0U)) {
			best_dist = dist;
			best = code;
		}
	}
	return {.bits = static_cast<unsigned char>(sign_bit | best)};
}

/** Exhaustive 254 x 254 = 64,516 finite pairs through the 5-op standard-byte E4M3FN decoder. */
auto five_op_decode_is_bit_exact_for_all_254_finite_codes(t::Context& ctx) -> void {
	auto finite_count = 0;
	for (auto a = 0U; a < 256U; ++a) {
		auto const ea = E4m3{.bits = static_cast<unsigned char>(a)};
		if (!device::finite(ea)) {
			continue;
		}
		++finite_count;
		auto const expected_a = oracle_e4m3_value(static_cast<std::uint8_t>(a));
		ctx.expect_eq(static_cast<double>(device::widen(device::to_bf16(ea))), expected_a);
		ctx.expect(device::round_to_e4m3(device::to_bf16(ea)) == ea, "bf16 round_to_e4m3 round-trips");
		ctx.expect(device::round_to_e4m3(device::value(ea)) == ea, "fp32 round_to_e4m3 round-trips");
		for (auto b = 0U; b < 256U; ++b) {
			auto const eb = E4m3{.bits = static_cast<unsigned char>(b)};
			if (!device::finite(eb)) {
				continue;
			}
			auto const word = device::pack_e4m3_x4_bytes(ea, eb, eb, ea);
			auto const got = device::decode_e4m3_x4_model(word);
			if (!ctx.expect(got.lo == device::pack(device::to_bf16(ea), device::to_bf16(eb)), "lo pair exact") ||
			    !ctx.expect(got.hi == device::pack(device::to_bf16(eb), device::to_bf16(ea)), "hi pair exact")) {
				return;
			}
		}
	}
	ctx.expect_eq(finite_count, 254);
}

/** Exhaustive verification of BF16 -> E4M3FN saturation rounding across all 65,536 BF16 bit patterns. */
auto round_to_e4m3_matches_oracle_for_every_bf16(t::Context& ctx) -> void {
	for (auto bits = 0U; bits <= 0xffffU; ++bits) {
		auto const bf = Bf16{.bits = static_cast<unsigned short>(bits)};
		auto const got = device::round_to_e4m3(bf);
		auto const expected = oracle_round_to_e4m3(device::widen(bf));
		if (!ctx.expect(device::finite(expected) ? got == expected : !device::finite(got), "BF16->E4M3FN matches oracle")) {
			return;
		}
	}
}

auto round_to_e4m3_fp32_matches_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	// Check every subnormal midpoint and normal transition boundary explicitly.
	for (auto step = 0; step <= 16; ++step) {
		auto const mid = std::ldexp(static_cast<float>(step) + 0.5F, -9);
		for (auto const x : {mid, -mid, std::nextafter(mid, 0.0F), std::nextafter(mid, 1.0F)}) {
			ctx.expect(device::round_to_e4m3(x) == oracle_round_to_e4m3(x), "subnormal boundary matches oracle");
		}
	}
	for (auto const x : {447.99997F, 448.0F, 448.00003F, 480.0F, 1.0e30F, std::numeric_limits<float>::infinity(), -448.0F, -480.0F,
	                     -std::numeric_limits<float>::infinity()}) {
		ctx.expect(device::round_to_e4m3(x) == oracle_round_to_e4m3(x), "saturation boundary matches oracle");
	}
	ctx.expect(!device::finite(device::round_to_e4m3(std::numeric_limits<float>::quiet_NaN())), "NaN stays NaN");

	auto random = t::generator(seed);
	for (auto trial = 0; trial < 500'000; ++trial) {
		auto const x = std::bit_cast<float>(static_cast<std::uint32_t>(random()));
		auto const got = device::round_to_e4m3(x);
		auto const expected = oracle_round_to_e4m3(x);
		if (!ctx.expect(device::finite(expected) ? got == expected : !device::finite(got), "random FP32->E4M3FN matches oracle")) {
			return;
		}
	}
}

auto fp8_kv_pack_and_tile_decode_round_trip(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	auto const draw_finite = [&random] {
		for (;;) {
			auto const code = E4m3{.bits = static_cast<unsigned char>(random() & 0xffU)};
			if (device::finite(code)) {
				return code;
			}
		}
	};
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto const c0 = draw_finite();
		auto const c1 = draw_finite();
		auto const c2 = draw_finite();
		auto const c3 = draw_finite();
		auto const lo = device::pack(device::to_bf16(c0), device::to_bf16(c1));
		auto const hi = device::pack(device::to_bf16(c2), device::to_bf16(c3));
		auto const packed = device::pack_e4m3_x4(lo, hi);
		auto const unpacked = device::decode_e4m3_x4_model(packed);
		if (!ctx.expect(unpacked.lo == lo && unpacked.hi == hi, "pack/unpack E4M3x4 round-trips")) {
			return;
		}
		auto const chunk = Chunk{.word = {packed, packed, packed, packed}};
		auto const tile_decoded = Fp8E4m3Tile::decode_model(chunk);
		for (auto const& step : tile_decoded.step) {
			if (!ctx.expect_eq(step.reg[0], lo.bits) || !ctx.expect_eq(step.reg[1], hi.bits) || !ctx.expect_eq(step.reg[2], lo.bits) ||
			    !ctx.expect_eq(step.reg[3], hi.bits)) {
				return;
			}
		}
	}
	auto const acc = Accumulator{.reg = {2.0F, -4.0F, 6.0F, -8.0F}};
	auto const ep = Fp8E4m3Tile::apply_epilogue(acc, {.block_scale = 0.25F});
	ctx.expect_eq(ep.reg[0], 0.5F);
	ctx.expect_eq(ep.reg[1], -1.0F);
	ctx.expect_eq(ep.reg[2], 1.5F);
	ctx.expect_eq(ep.reg[3], -2.0F);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.fp8_e4m3",
	              {
	                  t::test("five_op_decode_bit_exact_all_254_codes", five_op_decode_is_bit_exact_for_all_254_finite_codes),
	                  t::test("round_to_e4m3_matches_oracle_all_bf16", round_to_e4m3_matches_oracle_for_every_bf16),
	                  t::test("round_to_e4m3_fp32_matches_oracle_seed_41",
	                          [](t::Context& ctx) { round_to_e4m3_fp32_matches_oracle(ctx, 41); }),
	                  t::test("fp8_kv_pack_and_tile_decode_round_trip_seed_42",
	                          [](t::Context& ctx) { fp8_kv_pack_and_tile_decode_round_trip(ctx, 42); }),
	              });
}
