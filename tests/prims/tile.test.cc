// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.prims;
import engine.prims_test_support;
import engine.testing;

namespace {

namespace device = engine::device::prims;
namespace tile = device::tile;
namespace fragment = device::fragment;
namespace support = engine::prims_test;
namespace t = engine::testing;

template<device::WeightTileDecoder Decoder>
[[nodiscard]] constexpr auto chunk_bijection_holds(std::uint64_t rows, std::uint64_t cols) -> bool {
	auto const total = tile::matrix_chunks<Decoder>(rows, cols);
	auto const row_tiles = rows / static_cast<std::uint64_t>(tile::mma_m);
	auto const k_chunks = tile::k_chunks_of<Decoder>(cols);
	if (total != row_tiles * k_chunks * static_cast<std::uint64_t>(tile::lanes)) { return false; }
	auto seen = std::vector<int>(static_cast<std::size_t>(total), 0);
	for (auto rt = std::uint64_t{0}; rt < row_tiles; ++rt) {
		for (auto kc = std::uint64_t{0}; kc < k_chunks; ++kc) {
			auto const base = tile::chunk_index<Decoder>(rt, kc, 0, cols);
			for (auto lane = std::uint64_t{0}; lane < static_cast<std::uint64_t>(tile::lanes); ++lane) {
				auto const idx = tile::chunk_index<Decoder>(rt, kc, lane, cols);
				if (idx != base + lane || idx >= total || idx / (k_chunks * static_cast<std::uint64_t>(tile::lanes)) != rt) { return false; }
				seen[static_cast<std::size_t>(idx)] += 1;
			}
		}
	}
	return std::ranges::all_of(seen, [](int count) { return count == 1; });
}

[[nodiscard]] constexpr auto nvfp4_scale_bijection_holds() -> bool {
	auto constexpr rows = std::uint64_t{128}, cols = std::uint64_t{256};
	auto constexpr k16_tiles = cols / static_cast<std::uint64_t>(tile::nvfp4_group_k), total = rows * k16_tiles;
	auto seen = std::vector<int>(static_cast<std::size_t>(total), 0);
	for (auto rt = std::uint64_t{0}; rt < rows / static_cast<std::uint64_t>(tile::mma_m); ++rt) {
		for (auto ct = std::uint64_t{0}; ct < k16_tiles; ++ct) {
			auto const base = tile::nvfp4_scale_index(rt, ct, 0, cols);
			if (base % 16ULL != 0ULL) { return false; }
			for (auto r = std::uint64_t{0}; r < 16ULL; ++r) {
				auto const idx = tile::nvfp4_scale_index(rt, ct, r, cols);
				if (idx != base + r || idx >= total) { return false; }
				seen[static_cast<std::size_t>(idx)] += 1;
			}
		}
	}
	return std::ranges::all_of(seen, [](int count) { return count == 1; });
}

[[nodiscard]] constexpr auto fragment_a_bijective() -> bool {
	auto coords = std::vector<fragment::Coordinate>{};
	for (auto lane = 0; lane < fragment::lanes; ++lane) {
		for (auto reg = 0; reg < 4; ++reg) {
			for (auto half = 0; half < 2; ++half) { coords.push_back(fragment::a(lane, reg, half)); }
		}
	}
	return support::covers_once(coords, tile::mma_m, tile::mma_k);
}

static_assert(chunk_bijection_holds<device::Bf16Tile>(64, 128) && chunk_bijection_holds<device::Int8PerChanTile>(64, 128) &&
              chunk_bijection_holds<device::Fp8E4m3Tile>(128, 256) && chunk_bijection_holds<device::NvFp4Tile>(128, 256) &&
              nvfp4_scale_bijection_holds() && fragment_a_bijective() && tile::fp8_block_scale_index(0, 0, 256) == 0 &&
              tile::fp8_block_scale_index(1, 0, 256) == 2 && tile::fp8_block_scale_index(1, 1, 256) == 3 &&
              tile::fp8_block_scale_index(2, 1, 160) == 5);

auto nvfp4_nibble_map_inverts_decoder(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto dist = std::uniform_int_distribution<unsigned>{0U, 15U};
	for (auto trial = 0; trial < 256; ++trial) {
		auto nibs = std::array<device::E2m1, 8>{};
		auto word = std::uint32_t{0};
		for (auto reg = 0U; reg < 4U; ++reg) {
			for (auto half = 0U; half < 2U; ++half) {
				auto const slot = 2U * reg + half;
				nibs[slot] = {.bits = static_cast<unsigned char>(dist(rng))};
				word |= static_cast<std::uint32_t>(nibs[slot].bits) << (4U * tile::nvfp4_nibble_index(reg, half));
			}
		}
		if (!ctx.expect_eq(word, device::encode_nvfp4_fragment(nibs[0], nibs[1], nibs[2], nibs[3], nibs[4], nibs[5], nibs[6], nibs[7]))) {
			return;
		}
		auto const decoded = device::decode_nvfp4_fragment_model(word);
		for (auto reg = std::size_t{0}; reg < 4U; ++reg) {
			auto const pair = device::Bf16x2{.bits = decoded.reg[reg]};
			if (!ctx.expect(device::first(pair) == device::to_bf16(nibs[2U * reg]) &&
			                    device::second(pair) == device::to_bf16(nibs[2U * reg + 1U]),
			                "nibble halves match")) {
				return;
			}
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prims.tile",
	              {t::test("chunk_and_scale_bijections_hold",
	                       [](t::Context& ctx) {
		                       ctx.expect(chunk_bijection_holds<device::Bf16Tile>(64, 128) &&
		                                      chunk_bijection_holds<device::NvFp4Tile>(128, 256) && nvfp4_scale_bijection_holds(),
		                                  "chunk and scale bijections hold");
	                       }),
	               t::test("nvfp4_nibble_map_inverts_decoder_seed_1", [](t::Context& ctx) { nvfp4_nibble_map_inverts_decoder(ctx, 1); })});
}
