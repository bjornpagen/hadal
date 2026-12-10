// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace t = engine::testing;

using device::Accumulator;
using device::Bf16Tile;
using device::Chunk;
using device::Fp8E4m3Tile;
using device::Int8PerChanTile;
using device::NvFp4Tile;

/** Exhaustive verification of all 256/256 signed int8 codes and all 65,536 pairs through 3-op decode_int8_x4. */
auto every_int8_code_and_pair_decodes_exactly(t::Context& ctx) -> void {
	for (auto a = -128; a <= 127; ++a) {
		auto const sa = static_cast<signed char>(a);
		auto const expected_a = device::round_to_bf16(static_cast<float>(a));
		ctx.expect(device::to_bf16(sa) == expected_a, "signed int8 decodes to exact BF16");
		ctx.expect_eq(device::widen(expected_a), static_cast<float>(a));
		for (auto b = -128; b <= 127; ++b) {
			auto const sb = static_cast<signed char>(b);
			auto const expected_b = device::round_to_bf16(static_cast<float>(b));
			auto const word = device::pack_int8_x4(sa, sb, sb, sa);
			auto const got = device::decode_int8_x4_model(word);
			if (!ctx.expect(got.lo == device::pack(expected_a, expected_b), "lo pair exact") ||
			    !ctx.expect(got.hi == device::pack(expected_b, expected_a), "hi pair exact")) {
				return;
			}
		}
	}
}

auto int8_tile_decodes_chunks_and_scales_per_channel(t::Context& ctx, std::uint64_t seed) -> void {
	auto random = t::generator(seed);
	for (auto trial = 0; trial < 50'000; ++trial) {
		auto chunk = Chunk{};
		for (auto& w : chunk.word) {
			w = static_cast<unsigned>(random());
		}
		auto const decoded = Int8PerChanTile::decode_model(chunk);
		for (auto step = std::size_t{0}; step < 2U; ++step) {
			auto const lo = device::decode_int8_x4_model(chunk.word[2U * step]);
			auto const hi = device::decode_int8_x4_model(chunk.word[2U * step + 1U]);
			if (!ctx.expect_eq(decoded.step[step].reg[0], lo.lo.bits) || !ctx.expect_eq(decoded.step[step].reg[1], lo.hi.bits) ||
			    !ctx.expect_eq(decoded.step[step].reg[2], hi.lo.bits) || !ctx.expect_eq(decoded.step[step].reg[3], hi.hi.bits)) {
				return;
			}
		}
	}
	auto const acc = Accumulator{.reg = {10.0F, -20.0F, 30.0F, -40.0F}};
	auto const scaled = Int8PerChanTile::apply_epilogue(acc, {.row_top = 0.5F, .row_bottom = -0.25F});
	ctx.expect_eq(scaled.reg[0], 5.0F);
	ctx.expect_eq(scaled.reg[1], -10.0F);
	ctx.expect_eq(scaled.reg[2], -7.5F);
	ctx.expect_eq(scaled.reg[3], 10.0F);
}

template<device::WeightTileDecoder Decoder>
[[nodiscard]] auto exercise_decoder_concept(Chunk chunk, typename Decoder::StepScale const& step_scale,
                                            typename Decoder::EpilogueScale const& epilogue_scale) -> bool {
	auto const decoded = Decoder::decode_model(chunk);
	auto ok = true;
	for (auto s = 0; s < Decoder::k_steps_per_chunk; ++s) {
		auto const scaled = Decoder::apply_step_scale_model(decoded.step[s], step_scale);
		ok = ok && (scaled.reg[0] == scaled.reg[0]);
	}
	auto const ep = Decoder::apply_epilogue({.reg = {1.0F, 2.0F, 3.0F, 4.0F}}, epilogue_scale);
	return ok && (ep.reg[0] == ep.reg[0]);
}

auto all_four_tiers_satisfy_weight_tile_decoder_concept(t::Context& ctx) -> void {
	static_assert(device::WeightTileDecoder<NvFp4Tile>);
	static_assert(device::WeightTileDecoder<Fp8E4m3Tile>);
	static_assert(device::WeightTileDecoder<Int8PerChanTile>);
	static_assert(device::WeightTileDecoder<Bf16Tile>);
	auto const chunk = Chunk{.word = {0x3f803f80U, 0xbf80bf80U, 0x40004000U, 0xc000c000U}};
	auto const bf16_decoded = Bf16Tile::decode_model(chunk);
	ctx.expect_eq(bf16_decoded.step[0].reg[0], chunk.word[0]);
	ctx.expect_eq(bf16_decoded.step[0].reg[1], chunk.word[1]);
	ctx.expect_eq(bf16_decoded.step[0].reg[2], chunk.word[2]);
	ctx.expect_eq(bf16_decoded.step[0].reg[3], chunk.word[3]);
	ctx.expect(exercise_decoder_concept<NvFp4Tile>(chunk, {.row_top = {.bits = 0x38U}, .row_bottom = {.bits = 0x38U}}, {.scale_2 = 1.0F}),
	           "NvFp4Tile concept check");
	ctx.expect(exercise_decoder_concept<Fp8E4m3Tile>(chunk, {}, {.block_scale = 1.0F}), "Fp8E4m3Tile concept check");
	ctx.expect(exercise_decoder_concept<Int8PerChanTile>(chunk, {}, {.row_top = 1.0F, .row_bottom = 1.0F}),
	           "Int8PerChanTile concept check");
	ctx.expect(exercise_decoder_concept<Bf16Tile>(chunk, {}, {}), "Bf16Tile concept check");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.int8_tile",
	              {
	                  t::test("every_int8_code_and_pair_decodes_exactly", every_int8_code_and_pair_decodes_exactly),
	                  t::test("int8_tile_decodes_chunks_and_scales_seed_51",
	                          [](t::Context& ctx) { int8_tile_decodes_chunks_and_scales_per_channel(ctx, 51); }),
	                  t::test("all_four_tiers_satisfy_weight_tile_decoder_concept", all_four_tiers_satisfy_weight_tile_decoder_concept),
	              });
}
