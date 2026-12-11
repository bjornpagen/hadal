// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.prims_test_support;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace support = engine::prims_test;
namespace t = engine::testing;
using device::Bf16, device::Chunk, device::E4m3, device::Fp8E4m3Tile;

[[nodiscard]] auto oracle_round_to_e4m3(float x) -> E4m3 {
	auto const sign_bit = std::signbit(x) ? 0x80U : 0U;
	if (std::isnan(x)) { return {.bits = static_cast<unsigned char>(sign_bit | 0x7fU)}; }
	auto const ax = std::abs(static_cast<double>(x));
	if (ax >= 448.0) { return {.bits = static_cast<unsigned char>(sign_bit | 0x7eU)}; }
	auto const best = support::nearest_even_index(ax, 0x7fU, [](std::size_t code) { return support::e4m3_value(static_cast<std::uint8_t>(code)); });
	return {.bits = static_cast<unsigned char>(sign_bit | static_cast<unsigned>(best))};
}

// Exhaustive 254 x 254 finite pairs through the 5-op standard-byte E4M3FN decoder.
auto five_op_decode_bit_exact_all_254(t::Context& ctx) -> void {
	auto finite_count = 0;
	for (auto a = 0U; a < 256U; ++a) {
		auto const ea = E4m3{.bits = static_cast<unsigned char>(a)};
		if (!device::finite(ea)) { continue; }
		++finite_count;
		ctx.expect_eq(static_cast<double>(device::widen(device::to_bf16(ea))), support::e4m3_value(static_cast<std::uint8_t>(a)));
		ctx.expect(device::round_to_e4m3(device::to_bf16(ea)) == ea && device::round_to_e4m3(device::value(ea)) == ea, "round-trips");
		for (auto b = 0U; b < 256U; ++b) {
			auto const eb = E4m3{.bits = static_cast<unsigned char>(b)};
			if (!device::finite(eb)) { continue; }
			auto const got = device::decode_e4m3_x4_model(device::pack_e4m3_x4_bytes(ea, eb, eb, ea));
			if (!ctx.expect(got.lo == device::pack(device::to_bf16(ea), device::to_bf16(eb)) &&
			                    got.hi == device::pack(device::to_bf16(eb), device::to_bf16(ea)),
			                "E4M3x4 pair exact")) {
				return;
			}
		}
	}
	ctx.expect_eq(finite_count, 254);
}

auto round_to_e4m3_matches_oracle_all_bf16(t::Context& ctx) -> void {
	for (auto bits = 0U; bits <= 0xffffU; ++bits) {
		auto const bf = Bf16{.bits = static_cast<unsigned short>(bits)};
		auto const got = device::round_to_e4m3(bf);
		auto const exp = oracle_round_to_e4m3(device::widen(bf));
		if (!ctx.expect(device::finite(exp) ? got == exp : !device::finite(got), "BF16->E4M3FN matches oracle")) { return; }
	}
}

auto round_to_e4m3_fp32_matches_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	for (auto step = 0; step <= 16; ++step) {
		auto const mid = std::ldexp(static_cast<float>(step) + 0.5F, -9);
		for (auto const x : {mid, -mid, std::nextafter(mid, 0.0F), std::nextafter(mid, 1.0F)}) {
			ctx.expect(device::round_to_e4m3(x) == oracle_round_to_e4m3(x), "subnormal boundary");
		}
	}
	auto constexpr inf = std::numeric_limits<float>::infinity();
	for (auto const x : {447.99997F, 448.0F, 448.00003F, 480.0F, 1.0e30F, inf, -448.0F, -480.0F, -inf}) {
		ctx.expect(device::round_to_e4m3(x) == oracle_round_to_e4m3(x), "saturation boundary");
	}
	ctx.expect(!device::finite(device::round_to_e4m3(std::numeric_limits<float>::quiet_NaN())), "NaN stays NaN");
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 500'000; ++trial) {
		auto const x = std::bit_cast<float>(static_cast<std::uint32_t>(rng()));
		auto const got = device::round_to_e4m3(x);
		auto const exp = oracle_round_to_e4m3(x);
		if (!ctx.expect(device::finite(exp) ? got == exp : !device::finite(got), "random FP32->E4M3FN")) { return; }
	}
}

auto fp8_kv_pack_and_tile_decode_round_trip(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto const lo = device::pack(device::to_bf16(support::draw_finite_e4m3(rng)), device::to_bf16(support::draw_finite_e4m3(rng)));
		auto const hi = device::pack(device::to_bf16(support::draw_finite_e4m3(rng)), device::to_bf16(support::draw_finite_e4m3(rng)));
		auto const packed = device::pack_e4m3_x4(lo, hi);
		auto const unpacked = device::decode_e4m3_x4_model(packed);
		if (!ctx.expect(unpacked.lo == lo && unpacked.hi == hi, "E4M3x4 pack round-trip")) { return; }
		for (auto const& step : Fp8E4m3Tile::decode_model(Chunk{.word = {packed, packed, packed, packed}}).step) {
			if (!ctx.expect(step.reg[0] == lo.bits && step.reg[1] == hi.bits && step.reg[2] == lo.bits && step.reg[3] == hi.bits,
			                "tile step matches")) {
				return;
			}
		}
	}
	support::check_tile_epilogue<Fp8E4m3Tile>(ctx, {.reg = {2.0F, -4.0F, 6.0F, -8.0F}}, {.block_scale = 0.25F}, {0.5F, -1.0F, 1.5F, -2.0F});
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.fp8_e4m3",
	              {t::test("five_op_decode_bit_exact_all_254_codes", five_op_decode_bit_exact_all_254),
	               t::test("round_to_e4m3_matches_oracle_all_bf16", round_to_e4m3_matches_oracle_all_bf16),
	               t::test("round_to_e4m3_fp32_matches_oracle_seed_41", [](t::Context& ctx) { round_to_e4m3_fp32_matches_oracle(ctx, 41); }),
	               t::test("fp8_kv_pack_and_tile_decode_round_trip_seed_42",
	                       [](t::Context& ctx) { fp8_kv_pack_and_tile_decode_round_trip(ctx, 42); })});
}
