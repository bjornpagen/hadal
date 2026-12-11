// SPDX-License-Identifier: AGPL-3.0-only
//
// Canonical MMA weight chunk and scale layout for Qwen4-35B-A3B on sm_86, held once for `hadal-bake`, `qwen4_mega`,
// `qwen4_prefill`, and `qwen4_draft`:
// - Weight chunks are ordered `[rt16][kc][lane]`, where `rt16 = row / 16`, `kc = col / Decoder::tile_k_per_chunk`,
//   and `lane in 0..31`. Each `(rt16, kc)` unit is 32 contiguous 16-byte `Chunk`s (512 B = 4 L2 cache lines), so a
//   warp fetches its operand with a single coalesced 512 B burst and zero `ldmatrix`.
// - Inside a lane's 16-byte `Chunk`:
//   * `Bf16Tile`        (K=16): `word[reg]` holds `(a(lane, reg, 0), a(lane, reg, 1))`.
//   * `Int8PerChanTile` (K=32): `word[2*s + p]` holds 4 signed int8 bytes for step `s`, registers `2*p` and `2*p + 1`.
//   * `Fp8E4m3Tile`     (K=32): `word[2*s + p]` holds 4 standard E4M3FN bytes for step `s`, registers `2*p` and `2*p + 1`.
//   * `NvFp4Tile`       (K=64): `word[s]` holds 8 E2M1 nibbles in `encode_nvfp4_fragment` order for step `s`.
// - Scales:
//   * `Int8PerChanTile`: `float row_scales[rows]`.
//   * `Fp8E4m3Tile`:     `float block_scales[ceil(rows/128) * ceil(cols/128)]` row-major.
//   * `NvFp4Tile`:       `E4m3 group_scales[(rows/16) * (cols/16) * 16]` ordered `[rt16][ct16][row_in_16]`
//                        (16 contiguous bytes per `(m16, k16)` tile, 16-byte aligned for `cp.async`), plus `float scale_2`.
#pragma once

#include "prims/chunk.h"
#include "prims/fragment.h"
#include "prims/tile_decode.h"

namespace engine::device::prims::tile {

inline constexpr int mma_m = 16;
inline constexpr int mma_k = 16;
inline constexpr int lanes = fragment::lanes;
inline constexpr int unit_chunks = lanes;
inline constexpr int unit_bytes = unit_chunks * static_cast<int>(sizeof(Chunk));
inline constexpr int fp8_scale_block = 128;
inline constexpr int nvfp4_group_k = 16;

static_assert(unit_bytes == 512, "one (m16, k_chunk) warp unit is 512 bytes (4 L2 cache lines)");

/** Total 16-byte `Chunk`s per `m16` row tile along `cols` for `Decoder`. */
template<WeightTileDecoder Decoder>
[[nodiscard]] constexpr auto k_chunks_of(unsigned long long cols) -> unsigned long long {
	return cols / static_cast<unsigned long long>(Decoder::tile_k_per_chunk);
}

/** Total 16-byte `Chunk`s in a packed `(rows, cols)` weight matrix for `Decoder`. */
template<WeightTileDecoder Decoder>
[[nodiscard]] constexpr auto matrix_chunks(unsigned long long rows, unsigned long long cols) -> unsigned long long {
	return (rows / static_cast<unsigned long long>(mma_m)) * k_chunks_of<Decoder>(cols) * static_cast<unsigned long long>(lanes);
}

/** Linear `Chunk` index of `(rt16, kc, lane)` inside a packed `(_, cols)` weight matrix for `Decoder`. */
template<WeightTileDecoder Decoder>
[[nodiscard]] constexpr auto chunk_index(unsigned long long rt16, unsigned long long kc, unsigned long long lane,
                                         unsigned long long cols) -> unsigned long long {
	return (rt16 * k_chunks_of<Decoder>(cols) + kc) * static_cast<unsigned long long>(lanes) + lane;
}

/** Linear byte index of NVFP4 group-16 E4M3 scale `(rt16, ct16, row_in_16)` inside `[rt16][ct16][16]`. */
[[nodiscard]] constexpr auto nvfp4_scale_index(unsigned long long rt16, unsigned long long ct16, unsigned long long row_in_16,
                                               unsigned long long cols) -> unsigned long long {
	unsigned long long const k16_tiles = cols / static_cast<unsigned long long>(nvfp4_group_k);
	return (rt16 * k16_tiles + ct16) * static_cast<unsigned long long>(mma_m) + row_in_16;
}

/** Linear index of FP8 128x128 block scale `(row_blk, col_blk)` in row-major order. */
[[nodiscard]] constexpr auto fp8_block_scale_index(unsigned long long row_blk, unsigned long long col_blk, unsigned long long cols)
    -> unsigned long long {
	unsigned long long const s_cols =
	    (cols + static_cast<unsigned long long>(fp8_scale_block) - 1ULL) / static_cast<unsigned long long>(fp8_scale_block);
	return row_blk * s_cols + col_blk;
}

/**
 * Exact nibble index `[0..7]` inside an `encode_nvfp4_fragment` 32-bit word for `mma.sync.m16n8k16` A-operand
 * `(reg, half)`: even nibbles hold row `g` (`reg` even), odd nibbles hold row `g + 8` (`reg` odd).
 */
[[nodiscard]] constexpr auto nvfp4_nibble_index(unsigned reg, unsigned half) -> unsigned {
	return (4U * (reg / 2U)) + (2U * half) + (reg % 2U);
}

static_assert(nvfp4_nibble_index(0U, 0U) == 0U && nvfp4_nibble_index(1U, 0U) == 1U && nvfp4_nibble_index(0U, 1U) == 2U &&
                  nvfp4_nibble_index(1U, 1U) == 3U && nvfp4_nibble_index(2U, 0U) == 4U && nvfp4_nibble_index(3U, 0U) == 5U &&
                  nvfp4_nibble_index(2U, 1U) == 6U && nvfp4_nibble_index(3U, 1U) == 7U,
              "nvfp4_nibble_index must match encode_nvfp4_fragment(top0, top1, bot0, bot1, top2, top3, bot2, bot3)");

/** Verifies `encode_nvfp4_fragment` + `decode_nvfp4_fragment_model` agree with `nvfp4_nibble_index` for all 8 slots. */
[[nodiscard]] consteval auto nvfp4_packing_matches_decoder() -> bool {
	E2m1 const nibs[8] = {{1}, {2}, {3}, {4}, {5}, {6}, {7}, {9}};
	unsigned word = 0U;
	for (unsigned reg = 0U; reg < 4U; ++reg) {
		for (unsigned half = 0U; half < 2U; ++half) {
			unsigned const slot = 2U * reg + half;
			unsigned const nib_idx = nvfp4_nibble_index(reg, half);
			word |= static_cast<unsigned>(nibs[slot].bits) << (4U * nib_idx);
		}
	}
	unsigned const encoded = encode_nvfp4_fragment(nibs[0], nibs[1], nibs[2], nibs[3], nibs[4], nibs[5], nibs[6], nibs[7]);
	if (word != encoded) {
		return false;
	}
	AFragment const decoded = decode_nvfp4_fragment_model(word);
	for (decltype(sizeof(0)) reg = 0; reg < 4; ++reg) {
		Bf16x2 const pair = {.bits = decoded.reg[reg]};
		if (first(pair) != to_bf16(nibs[2 * reg]) || second(pair) != to_bf16(nibs[2 * reg + 1])) {
			return false;
		}
	}
	return true;
}

static_assert(nvfp4_packing_matches_decoder(), "canonical NVFP4 nibble map must invert decode_nvfp4_fragment_model exactly");

}
