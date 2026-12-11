// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.prims_test_support;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace support = engine::prims_test;
namespace t = engine::testing;
using device::AFragment, device::Chunk, device::E2m1, device::E4m3, device::NvFp4Tile;

inline constexpr auto e2m1_magnitudes = std::array{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

[[nodiscard]] constexpr auto oracle_e2m1_value(std::uint8_t code) -> double {
	auto const mag = e2m1_magnitudes[static_cast<std::size_t>(code & 0x7U)];
	return (code & 0x8U) != 0U ? -mag : mag;
}

[[nodiscard]] auto oracle_round_to_e2m1(float x) -> E2m1 {
	if (std::isnan(x)) { return {.bits = 0U}; }
	auto const best = support::nearest_even_index(std::abs(static_cast<double>(x)), e2m1_magnitudes.size(),
	                                              [](std::size_t idx) { return e2m1_magnitudes[idx]; });
	return {.bits = static_cast<unsigned char>((std::signbit(x) ? 8U : 0U) | static_cast<unsigned>(best))};
}

auto every_e2m1_code_exact_and_round_trips(t::Context& ctx) -> void {
	for (auto code = 0U; code < 16U; ++code) {
		auto const e = E2m1{.bits = static_cast<unsigned char>(code)};
		auto const exp = oracle_e2m1_value(static_cast<std::uint8_t>(code));
		auto const val = device::value(e);
		auto const wide = static_cast<double>(device::widen(device::to_bf16(e)));
		ctx.expect(static_cast<double>(val) == exp && std::signbit(val) == std::signbit(exp) && wide == exp &&
		               std::signbit(wide) == std::signbit(exp) && device::round_to_e2m1(val) == e,
		           "E2M1 code exact and round-trips");
	}
}

auto rounding_to_e2m1_matches_oracle(t::Context& ctx, std::uint64_t seed) -> void {
	auto constexpr inf = std::numeric_limits<float>::infinity();
	for (auto const mag : {0.0F, 0.25F, 0.5F, 0.75F, 1.0F, 1.25F, 1.5F, 1.75F, 2.0F, 2.5F, 3.0F, 3.5F, 4.0F, 5.0F, 6.0F, 100.0F}) {
		for (auto const x : {mag, -mag}) {
			for (auto const p : {std::nextafter(x, -inf), x, std::nextafter(x, inf)}) {
				ctx.expect(device::round_to_e2m1(p) == oracle_round_to_e2m1(p), "boundary matches oracle");
			}
		}
	}
	ctx.expect(device::round_to_e2m1(inf) == E2m1{0x7U} && device::round_to_e2m1(-inf) == E2m1{0xfU} &&
	               device::round_to_e2m1(std::numeric_limits<float>::quiet_NaN()) == E2m1{0x0U},
	           "special values match E2M1 contract");
	auto rng = t::generator(seed);
	auto dist = std::uniform_real_distribution<float>{-8.0F, 8.0F};
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const x = dist(rng);
		if (!ctx.expect(device::round_to_e2m1(x) == oracle_round_to_e2m1(x), "random float rounds to oracle")) { return; }
	}
}

auto decode_e2m1_x8_exact(t::Context& ctx, std::uint64_t seed) -> void {
	for (auto a = 0U; a < 16U; ++a) {
		for (auto b = 0U; b < 16U; ++b) {
			auto const ea = E2m1{.bits = static_cast<unsigned char>(a)}, eb = E2m1{.bits = static_cast<unsigned char>(b)};
			auto const got = device::decode_e2m1_x8_model(device::pack_e2m1_x8(ea, eb, eb, ea, ea, ea, eb, eb));
			auto const exp = std::array{device::pack(device::to_bf16(ea), device::to_bf16(eb)),
			                            device::pack(device::to_bf16(eb), device::to_bf16(ea)),
			                            device::pack(device::to_bf16(ea), device::to_bf16(ea)),
			                            device::pack(device::to_bf16(eb), device::to_bf16(eb))};
			if (!ctx.expect(std::ranges::equal(got.pair, exp), "E2M1x8 pair decode exact")) { return; }
		}
	}
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 200'000; ++trial) {
		auto const packed = static_cast<unsigned>(rng());
		auto const got = device::decode_e2m1_x8_model(packed);
		for (auto p = 0U; p < 4U; ++p) {
			auto const lo = E2m1{.bits = static_cast<unsigned char>((packed >> (8U * p)) & 0xfU)};
			auto const hi = E2m1{.bits = static_cast<unsigned char>((packed >> (8U * p + 4U)) & 0xfU)};
			if (!ctx.expect(got.pair[p] == device::pack(device::to_bf16(lo), device::to_bf16(hi)), "random pair exact")) { return; }
		}
	}
}

auto nvfp4_tile_decodes_chunks(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto chunk = Chunk{};
		auto expected = std::array<AFragment, 4>{};
		for (auto step = std::size_t{0}; step < 4U; ++step) {
			auto n = std::array<E2m1, 8>{};
			for (auto& nib : n) { nib = {.bits = static_cast<unsigned char>(rng() & 0xfU)}; }
			chunk.word[step] = device::encode_nvfp4_fragment(n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]);
			for (auto reg = std::size_t{0}; reg < 4U; ++reg) {
				expected[step].reg[reg] = device::pack(device::to_bf16(n[2 * reg]), device::to_bf16(n[2 * reg + 1])).bits;
			}
		}
		auto const decoded = NvFp4Tile::decode_model(chunk);
		for (auto step = std::size_t{0}; step < 4U; ++step) {
			if (!ctx.expect(std::ranges::equal(decoded.step[step].reg, expected[step].reg), "NVFP4 tile step exact")) { return; }
		}
	}
	support::check_tile_epilogue<NvFp4Tile>(ctx, {.reg = {1.5F, -2.25F, 3.75F, 0.5F}}, {.scale_2 = 0.125F},
	                                        {1.5F * 0.125F, -2.25F * 0.125F, 3.75F * 0.125F, 0.5F * 0.125F});
}

// All 16 x 254 (E2M1, finite E4M3) group-16 scale products are exact in BF16.
auto every_group16_scale_product_exact_in_bf16(t::Context& ctx) -> void {
	auto checked = 0;
	for (auto e2 = 0U; e2 < 16U; ++e2) {
		auto const w = E2m1{.bits = static_cast<unsigned char>(e2)};
		auto const raw = device::decode_nvfp4_fragment_model(device::encode_nvfp4_fragment(w, w, w, w, w, w, w, w));
		for (auto sc = 0U; sc < 256U; ++sc) {
			auto const scale = E4m3{.bits = static_cast<unsigned char>(sc)};
			if (!device::finite(scale)) { continue; }
			++checked;
			auto const scaled = NvFp4Tile::apply_step_scale_model(raw, {.row_top = scale, .row_bottom = scale});
			auto const exp = static_cast<double>(device::value(w)) * static_cast<double>(device::value(scale));
			for (auto const reg_bits : scaled.reg) {
				auto const pair = device::Bf16x2{.bits = reg_bits};
				for (auto const half : {device::first(pair), device::second(pair)}) {
					auto const got = static_cast<double>(device::widen(half));
					if (!ctx.expect(got == exp && std::signbit(got) == std::signbit(exp), "group-16 product exact")) { return; }
				}
			}
		}
	}
	ctx.expect_eq(checked, 16 * 254);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.nvfp4",
	              {t::test("every_e2m1_code_exact_and_round_trips", every_e2m1_code_exact_and_round_trips),
	               t::test("rounding_to_e2m1_matches_oracle_seed_31", [](t::Context& ctx) { rounding_to_e2m1_matches_oracle(ctx, 31); }),
	               t::test("decode_e2m1_x8_exact_seed_32", [](t::Context& ctx) { decode_e2m1_x8_exact(ctx, 32); }),
	               t::test("nvfp4_tile_decodes_chunks_and_epilogue_seed_33", [](t::Context& ctx) { nvfp4_tile_decodes_chunks(ctx, 33); }),
	               t::test("every_group16_scale_product_exact_in_bf16", every_group16_scale_product_exact_in_bf16)});
}
