// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace tile = device::tile;
namespace fragment = device::fragment;
namespace t = engine::testing;

using engine::prims::bake_bf16_tile;
using engine::prims::bake_e4m3_tile;

[[nodiscard]] constexpr auto index(int value) -> std::size_t {
	return static_cast<std::size_t>(value);
}

auto e4m3_slots_are_a_bijection(t::Context& ctx) -> void {
	auto seen = std::vector<int>(index(tile::words) * 4, 0);
	for (auto row = 0; row < tile::e4m3_rows; ++row) {
		for (auto column = 0; column < tile::e4m3_columns; ++column) {
			auto const slot = tile::e4m3_slot(row, column);
			if (!ctx.expect_ge(slot.word, 0) || !ctx.expect_lt(slot.word, tile::words) || !ctx.expect_ge(slot.place, 0) ||
			    !ctx.expect_lt(slot.place, 4) ||
			    !ctx.expect(tile::e4m3_element(slot) == fragment::Coordinate{.row = row, .column = column},
			                "e4m3_element inverts e4m3_slot")) {
				return;
			}
			seen.at(index(slot.word) * 4 + index(slot.place)) += 1;
		}
	}
	ctx.expect(std::ranges::all_of(seen, [](int count) { return count == 1; }), "every e4m3 slot visited once");
}

auto bf16_slots_are_a_bijection(t::Context& ctx) -> void {
	auto seen = std::vector<int>(index(tile::words) * 2, 0);
	for (auto row = 0; row < tile::bf16_rows; ++row) {
		for (auto column = 0; column < tile::bf16_columns; ++column) {
			auto const slot = tile::bf16_slot(row, column);
			if (!ctx.expect_ge(slot.word, 0) || !ctx.expect_lt(slot.word, tile::words) || !ctx.expect_ge(slot.place, 0) ||
			    !ctx.expect_lt(slot.place, 2) ||
			    !ctx.expect(tile::bf16_element(slot) == fragment::Coordinate{.row = row, .column = column},
			                "bf16_element inverts bf16_slot")) {
				return;
			}
			seen.at(index(slot.word) * 2 + index(slot.place)) += 1;
		}
	}
	ctx.expect(std::ranges::all_of(seen, [](int count) { return count == 1; }), "every bf16 slot visited once");
}

/** Every finite code in a fixed order, so a tile filled cyclically holds each code at every kind of position. */
[[nodiscard]] auto finite_codes() -> std::vector<std::uint8_t> {
	auto codes = std::vector<std::uint8_t>{};
	for (auto code = 0; code < 256; ++code) {
		if (code % 128 != 127) {
			codes.push_back(static_cast<std::uint8_t>(code));
		}
	}
	return codes;
}

/**
 * Reads a baked e4m3 tile the way a consumer warp does: lane l of unit u loads its four words, decodes each through
 * the bit-exact model of the device sequence into a-fragment registers for two k16 steps, and every register half
 * must hold the exact bf16 of the code the fragment map places there.
 */
[[nodiscard]] auto decodes_to(engine::prims::TileWords const& words, std::span<std::uint8_t const> row_major) -> bool {
	for (auto unit = 0; unit < tile::units; ++unit) {
		for (auto lane = 0; lane < fragment::lanes; ++lane) {
			auto const base = index(unit) * (tile::unit_bytes / 4) + 4 * index(lane);
			for (auto step = 0; step < 2; ++step) {
				auto const low_k = device::decode::model(words.at(base + static_cast<std::size_t>(2 * step)));
				auto const high_k = device::decode::model(words.at(base + static_cast<std::size_t>(2 * step + 1)));
				auto const registers = std::array{low_k.top, low_k.bottom, high_k.top, high_k.bottom};
				for (auto reg = 0; reg < 4; ++reg) {
					for (auto half = 0; half < 2; ++half) {
						auto const at = fragment::a(lane, reg, half);
						auto const row = 16 * (unit / 4) + at.row;
						auto const column = 32 * (unit % 4) + 16 * step + at.column;
						auto const code = device::E4m3{.bits = row_major[index(row) * tile::e4m3_columns + index(column)]};
						auto const pair = registers.at(static_cast<std::size_t>(reg));
						auto const got = half == 0 ? device::first(pair) : device::second(pair);
						if (got != device::to_bf16(code)) {
							return false;
						}
					}
				}
			}
		}
	}
	return true;
}

auto e4m3_tiles_round_trip(t::Context& ctx, std::uint64_t seed) -> void {
	auto const codes = finite_codes();
	auto generator = t::generator(seed);
	auto pick = std::uniform_int_distribution<std::size_t>{0, codes.size() - 1};
	auto row_major = std::vector<std::uint8_t>(tile::bytes);
	for (auto& code : row_major) {
		code = codes[pick(generator)];
	}
	auto const baked = bake_e4m3_tile(std::span<std::uint8_t const, tile::bytes>{row_major});
	ctx.expect(baked.has_value(), "bake_e4m3_tile succeeds");
	if (baked) {
		ctx.expect(decodes_to(*baked, row_major), "random e4m3 tile decodes bit-exact");
	}
}

auto e4m3_tile_of_every_code_round_trips(t::Context& ctx) -> void {
	auto const codes = finite_codes();
	auto row_major = std::vector<std::uint8_t>(tile::bytes);
	for (auto idx = std::size_t{0}; idx < row_major.size(); ++idx) {
		// 254 is coprime to neither 128 nor 2, so step by 129 to put every code in every row and column parity.
		row_major[idx] = codes[(idx * 129) % codes.size()];
	}
	auto const baked = bake_e4m3_tile(std::span<std::uint8_t const, tile::bytes>{row_major});
	ctx.expect(baked.has_value(), "bake_e4m3_tile succeeds");
	if (baked) {
		ctx.expect(decodes_to(*baked, row_major), "cyclic e4m3 tile decodes bit-exact");
	}
}

auto a_nan_code_anywhere_is_refused(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto position = std::uniform_int_distribution<std::size_t>{0, tile::bytes - 1};
	for (auto trial = 0; trial < 64; ++trial) {
		auto row_major = std::vector<std::uint8_t>(tile::bytes, std::uint8_t{0x38});
		row_major[position(generator)] = trial % 2 == 0 ? std::uint8_t{0x7f} : std::uint8_t{0xff};
		if (!ctx.expect(!bake_e4m3_tile(std::span<std::uint8_t const, tile::bytes>{row_major}).has_value(),
		                "tile containing NaN code is refused")) {
			return;
		}
	}
}

auto bf16_tiles_round_trip(t::Context& ctx, std::uint64_t seed) -> void {
	auto generator = t::generator(seed);
	auto bits = std::uniform_int_distribution<std::uint32_t>{0, 0xffff};
	auto row_major = std::vector<std::uint16_t>(tile::bytes / 2);
	for (auto& value : row_major) {
		value = static_cast<std::uint16_t>(bits(generator));
	}
	auto const words = bake_bf16_tile(std::span<std::uint16_t const, tile::bytes / 2>{row_major});
	for (auto unit = 0; unit < tile::units; ++unit) {
		for (auto lane = 0; lane < fragment::lanes; ++lane) {
			for (auto reg = 0; reg < 4; ++reg) {
				auto const word = words.at(index(unit) * (tile::unit_bytes / 4) + 4 * index(lane) + index(reg));
				for (auto half = 0; half < 2; ++half) {
					auto const at = fragment::a(lane, reg, half);
					auto const row = 16 * (unit / 4) + at.row;
					auto const column = 16 * (unit % 4) + at.column;
					auto const expected = row_major[index(row) * tile::bf16_columns + index(column)];
					if (!ctx.expect_eq((word >> (16U * static_cast<std::uint32_t>(half))) & 0xffffU, std::uint32_t{expected})) {
						return;
					}
				}
			}
		}
	}
}

/** A warp owning m16 block b reads 2 KiB in a row, and they hold exactly rows 16b .. 16b + 15. */
auto each_row_block_is_one_contiguous_run(t::Context& ctx) -> void {
	for (auto word = 0; word < tile::words; ++word) {
		auto const block = word / (4 * tile::unit_bytes / 4);
		for (auto place = 0; place < 4; ++place) {
			if (!ctx.expect_eq(tile::e4m3_element({.word = word, .place = place}).row / 16, block)) {
				return;
			}
		}
		for (auto place = 0; place < 2; ++place) {
			if (!ctx.expect_eq(tile::bf16_element({.word = word, .place = place}).row / 16, block)) {
				return;
			}
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.tile",
	              {
	                  t::test("e4m3_slots_are_bijection", e4m3_slots_are_a_bijection),
	                  t::test("bf16_slots_are_bijection", bf16_slots_are_a_bijection),
	                  t::test("e4m3_tile_every_code_round_trips", e4m3_tile_of_every_code_round_trips),
	                  t::test("e4m3_tiles_round_trip_seed_1", [](t::Context& ctx) { e4m3_tiles_round_trip(ctx, 1); }),
	                  t::test("e4m3_tiles_round_trip_seed_2", [](t::Context& ctx) { e4m3_tiles_round_trip(ctx, 2); }),
	                  t::test("e4m3_tiles_round_trip_seed_3", [](t::Context& ctx) { e4m3_tiles_round_trip(ctx, 3); }),
	                  t::test("nan_code_anywhere_refused_seed_4", [](t::Context& ctx) { a_nan_code_anywhere_is_refused(ctx, 4); }),
	                  t::test("bf16_tiles_round_trip_seed_5", [](t::Context& ctx) { bf16_tiles_round_trip(ctx, 5); }),
	                  t::test("each_row_block_is_contiguous_run", each_row_block_is_one_contiguous_run),
	              });
}
