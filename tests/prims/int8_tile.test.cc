// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.prims_test_support;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace support = engine::prims_test;
namespace t = engine::testing;
using device::Bf16Tile, device::Chunk, device::Fp8E4m3Tile, device::Int8PerChanTile, device::NvFp4Tile;

constexpr Chunk sample_chunk = {.word = {0x3f803f80U, 0xbf80bf80U, 0x40004000U, 0xc000c000U}};

static_assert(device::WeightTileDecoder<NvFp4Tile> && device::WeightTileDecoder<Fp8E4m3Tile> &&
              device::WeightTileDecoder<Int8PerChanTile> && device::WeightTileDecoder<Bf16Tile> &&
              std::ranges::equal(Bf16Tile::decode_model(sample_chunk).step[0].reg, sample_chunk.word) &&
              support::exercise_decoder<NvFp4Tile>(sample_chunk, {.row_top = {0x38U}, .row_bottom = {0x38U}}, {.scale_2 = 1.0F}) &&
              support::exercise_decoder<Fp8E4m3Tile>(sample_chunk, {}, {.block_scale = 1.0F}) &&
              support::exercise_decoder<Int8PerChanTile>(sample_chunk, {}, {.row_top = 1.0F, .row_bottom = 1.0F}) &&
              support::exercise_decoder<Bf16Tile>(sample_chunk, {}, {}));

auto every_int8_code_and_pair_decodes_exactly(t::Context& ctx) -> void {
	for (auto a = -128; a <= 127; ++a) {
		auto const sa = static_cast<signed char>(a);
		auto const ea = device::round_to_bf16(static_cast<float>(a));
		ctx.expect(device::to_bf16(sa) == ea && device::widen(ea) == static_cast<float>(a), "signed int8 exact BF16");
		for (auto b = -128; b <= 127; ++b) {
			auto const sb = static_cast<signed char>(b);
			auto const eb = device::round_to_bf16(static_cast<float>(b));
			auto const got = device::decode_int8_x4_model(device::pack_int8_x4(sa, sb, sb, sa));
			if (!ctx.expect(got.lo == device::pack(ea, eb) && got.hi == device::pack(eb, ea), "int8x4 pair exact")) { return; }
		}
	}
}

auto int8_tile_decodes_chunks_and_scales(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto chunk = Chunk{};
		for (auto& w : chunk.word) { w = static_cast<unsigned>(rng()); }
		auto const decoded = Int8PerChanTile::decode_model(chunk);
		for (auto s = std::size_t{0}; s < 2U; ++s) {
			auto const lo = device::decode_int8_x4_model(chunk.word[2U * s]);
			auto const hi = device::decode_int8_x4_model(chunk.word[2U * s + 1U]);
			if (!ctx.expect(decoded.step[s].reg[0] == lo.lo.bits && decoded.step[s].reg[1] == lo.hi.bits &&
			                    decoded.step[s].reg[2] == hi.lo.bits && decoded.step[s].reg[3] == hi.hi.bits,
			                "int8 tile step exact")) {
				return;
			}
		}
	}
	support::check_tile_epilogue<Int8PerChanTile>(ctx, {.reg = {10.0F, -20.0F, 30.0F, -40.0F}},
	                                              {.row_top = 0.5F, .row_bottom = -0.25F}, {5.0F, -10.0F, -7.5F, 10.0F});
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.int8_tile",
	              {t::test("every_int8_code_and_pair_decodes_exactly", every_int8_code_and_pair_decodes_exactly),
	               t::test("int8_tile_decodes_chunks_and_scales_seed_51",
	                       [](t::Context& ctx) { int8_tile_decodes_chunks_and_scales(ctx, 51); })});
}
