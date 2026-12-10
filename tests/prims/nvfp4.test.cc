// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace t = engine::testing;

using device::Accumulator;
using device::AFragment;
using device::Chunk;
using device::E2m1;
using device::E4m3;
using device::NvFp4Tile;

inline constexpr auto e2m1_magnitudes = std::array{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

[[nodiscard]] auto oracle_e2m1_value(std::uint8_t code) -> double {
	auto const mag = e2m1_magnitudes.at(static_cast<std::size_t>(code & 0x7U));
	return (code & 0x8U) != 0U ? -mag : mag;
}

[[nodiscard]] auto oracle_round_to_e2m1(float x) -> E2m1 {
	if (std::isnan(x)) {
		return {.bits = 0U};
	}
	auto const negative = std::signbit(x);
	auto const ax = std::abs(static_cast<double>(x));
	auto best = std::size_t{0};
	auto best_dist = std::numeric_limits<double>::infinity();
	for (auto idx = std::size_t{0}; idx < e2m1_magnitudes.size(); ++idx) {
		auto const dist = std::abs(ax - e2m1_magnitudes.at(idx));
		if (dist < best_dist || (dist == best_dist && (idx & 1U) == 0U)) {
			best_dist = dist;
			best = idx;
		}
	}
	auto const sign_bit = negative ? 8U : 0U;
	return {.bits = static_cast<unsigned char>(sign_bit | static_cast<unsigned>(best))};
}

auto every_e2m1_code_is_exact_and_round_trips(t::Context& ctx) -> void {
	for (auto code = 0U; code < 16U; ++code) {
		auto const e = E2m1{.bits = static_cast<unsigned char>(code)};
		auto const expected = oracle_e2m1_value(static_cast<std::uint8_t>(code));
		auto const val = device::value(e);
		auto const bf = device::to_bf16(e);
		auto const wide = static_cast<double>(device::widen(bf));
		ctx.expect_eq(static_cast<double>(val), expected);
		ctx.expect_eq(std::signbit(val), std::signbit(expected));
		ctx.expect_eq(wide, expected);
		ctx.expect_eq(std::signbit(wide), std::signbit(expected));
		ctx.expect(device::round_to_e2m1(val) == e, "round_to_e2m1 round-trips code");
	}
}

auto rounding_to_e2m1_matches_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	auto const boundaries = std::array{
	    0.0F,  0.25F,  0.5F,  0.75F,  1.0F,  1.25F,  1.5F,  1.75F,  2.0F,  2.5F,  3.0F,  3.5F,  4.0F,  5.0F,  6.0F,  100.0F,
	    -0.0F, -0.25F, -0.5F, -0.75F, -1.0F, -1.25F, -1.5F, -1.75F, -2.0F, -2.5F, -3.0F, -3.5F, -4.0F, -5.0F, -6.0F, -100.0F,
	};
	for (auto const x : boundaries) {
		ctx.expect(device::round_to_e2m1(x) == oracle_round_to_e2m1(x), "boundary rounds to oracle");
		auto const below = std::nextafter(x, -std::numeric_limits<float>::infinity());
		auto const above = std::nextafter(x, std::numeric_limits<float>::infinity());
		ctx.expect(device::round_to_e2m1(below) == oracle_round_to_e2m1(below), "below boundary rounds to oracle");
		ctx.expect(device::round_to_e2m1(above) == oracle_round_to_e2m1(above), "above boundary rounds to oracle");
	}
	ctx.expect(device::round_to_e2m1(std::numeric_limits<float>::infinity()) == E2m1{.bits = 0x7U}, "+inf saturates to +6");
	ctx.expect(device::round_to_e2m1(-std::numeric_limits<float>::infinity()) == E2m1{.bits = 0xfU}, "-inf saturates to -6");
	ctx.expect(device::round_to_e2m1(std::numeric_limits<float>::quiet_NaN()) == E2m1{.bits = 0x0U}, "NaN maps to +0");

	auto random = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-8.0F, 8.0F};
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const x = dist(random);
		if (!ctx.expect(device::round_to_e2m1(x) == oracle_round_to_e2m1(x), "random float rounds to oracle")) {
			return;
		}
	}
}

auto decode_e2m1_x8_is_exact_for_all_pairs_and_random_words(t::Context& ctx, std::uint64_t seed) -> void {
	for (auto a = 0U; a < 16U; ++a) {
		for (auto b = 0U; b < 16U; ++b) {
			auto const ea = E2m1{.bits = static_cast<unsigned char>(a)};
			auto const eb = E2m1{.bits = static_cast<unsigned char>(b)};
			auto const packed = device::pack_e2m1_x8(ea, eb, eb, ea, ea, ea, eb, eb);
			auto const got = device::decode_e2m1_x8_model(packed);
			if (!ctx.expect(got.pair[0] == device::pack(device::to_bf16(ea), device::to_bf16(eb)), "pair 0 exact") ||
			    !ctx.expect(got.pair[1] == device::pack(device::to_bf16(eb), device::to_bf16(ea)), "pair 1 exact") ||
			    !ctx.expect(got.pair[2] == device::pack(device::to_bf16(ea), device::to_bf16(ea)), "pair 2 exact") ||
			    !ctx.expect(got.pair[3] == device::pack(device::to_bf16(eb), device::to_bf16(eb)), "pair 3 exact")) {
				return;
			}
		}
	}
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const packed = static_cast<unsigned>(random());
		auto const got = device::decode_e2m1_x8_model(packed);
		for (auto p = 0U; p < 4U; ++p) {
			auto const lo = E2m1{.bits = static_cast<unsigned char>((packed >> (8U * p)) & 0xfU)};
			auto const hi = E2m1{.bits = static_cast<unsigned char>((packed >> (8U * p + 4U)) & 0xfU)};
			if (!ctx.expect(got.pair[p] == device::pack(device::to_bf16(lo), device::to_bf16(hi)), "random pair exact")) {
				return;
			}
		}
	}
}

auto nvfp4_tile_decodes_prepermuted_chunks_exactly(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto chunk = Chunk{};
		auto expected = std::array<AFragment, 4>{};
		for (auto step = std::size_t{0}; step < 4U; ++step) {
			auto nibs = std::array<E2m1, 8>{};
			for (auto& n : nibs) {
				n = E2m1{.bits = static_cast<unsigned char>(random() & 0xfU)};
			}
			chunk.word[step] = device::encode_nvfp4_fragment(nibs[0], nibs[1], nibs[2], nibs[3], nibs[4], nibs[5], nibs[6], nibs[7]);
			expected.at(step) = {.reg = {
			                         device::pack(device::to_bf16(nibs[0]), device::to_bf16(nibs[1])).bits,
			                         device::pack(device::to_bf16(nibs[2]), device::to_bf16(nibs[3])).bits,
			                         device::pack(device::to_bf16(nibs[4]), device::to_bf16(nibs[5])).bits,
			                         device::pack(device::to_bf16(nibs[6]), device::to_bf16(nibs[7])).bits,
			                     }};
		}
		auto const decoded = NvFp4Tile::decode_model(chunk);
		for (auto step = std::size_t{0}; step < 4U; ++step) {
			for (auto reg = std::size_t{0}; reg < 4U; ++reg) {
				if (!ctx.expect_eq(decoded.step[step].reg[reg], expected.at(step).reg[reg])) {
					return;
				}
			}
		}
	}
}

/** Exhaustively verifies all 16 x 254 = 4,064 (E2M1, finite E4M3) group-16 scale products are exact in BF16. */
auto every_group16_scale_product_is_exact_in_bf16(t::Context& ctx) -> void {
	auto checked = 0;
	for (auto e2 = 0U; e2 < 16U; ++e2) {
		auto const w = E2m1{.bits = static_cast<unsigned char>(e2)};
		auto const w_word = device::encode_nvfp4_fragment(w, w, w, w, w, w, w, w);
		auto const raw = device::decode_nvfp4_fragment_model(w_word);
		for (auto sc = 0U; sc < 256U; ++sc) {
			auto const scale = E4m3{.bits = static_cast<unsigned char>(sc)};
			if (!device::finite(scale)) {
				continue;
			}
			++checked;
			auto const scaled = NvFp4Tile::apply_step_scale_model(raw, {.row_top = scale, .row_bottom = scale});
			auto const expected = static_cast<double>(device::value(w)) * static_cast<double>(device::value(scale));
			for (auto const reg_bits : scaled.reg) {
				auto const pair = device::Bf16x2{.bits = reg_bits};
				auto const lo = static_cast<double>(device::widen(device::first(pair)));
				auto const hi = static_cast<double>(device::widen(device::second(pair)));
				if (!ctx.expect_eq(lo, expected) || !ctx.expect_eq(std::signbit(lo), std::signbit(expected)) ||
				    !ctx.expect_eq(hi, expected) || !ctx.expect_eq(std::signbit(hi), std::signbit(expected))) {
					return;
				}
			}
		}
	}
	ctx.expect_eq(checked, 16 * 254);
}

auto nvfp4_epilogue_applies_scale_2(t::Context& ctx) -> void {
	auto const acc = Accumulator{.reg = {1.5F, -2.25F, 3.75F, 0.5F}};
	auto const out = NvFp4Tile::apply_epilogue(acc, {.scale_2 = 0.125F});
	ctx.expect_eq(out.reg[0], 1.5F * 0.125F);
	ctx.expect_eq(out.reg[1], -2.25F * 0.125F);
	ctx.expect_eq(out.reg[2], 3.75F * 0.125F);
	ctx.expect_eq(out.reg[3], 0.5F * 0.125F);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.nvfp4",
	              {
	                  t::test("every_e2m1_code_exact_and_round_trips", every_e2m1_code_is_exact_and_round_trips),
	                  t::test("rounding_to_e2m1_matches_oracle_seed_31",
	                          [](t::Context& ctx) { rounding_to_e2m1_matches_oracle(ctx, 31); }),
	                  t::test("decode_e2m1_x8_exact_seed_32",
	                          [](t::Context& ctx) { decode_e2m1_x8_is_exact_for_all_pairs_and_random_words(ctx, 32); }),
	                  t::test("nvfp4_tile_decodes_chunks_seed_33",
	                          [](t::Context& ctx) { nvfp4_tile_decodes_prepermuted_chunks_exactly(ctx, 33); }),
	                  t::test("every_group16_scale_product_exact_in_bf16", every_group16_scale_product_is_exact_in_bf16),
	                  t::test("nvfp4_epilogue_applies_scale_2", nvfp4_epilogue_applies_scale_2),
	              });
}
