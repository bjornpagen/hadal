// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:mma_pack;

import std;
import engine.core;
import engine.model;
import :error;

namespace engine::bake {

/**
 * `sm_86` `mma.sync.aligned.m16n8k16` A-operand tile height, depth, and warp width.
 * @limitKind published
 * @owner src/bake/mma_pack.cc
 * @unit matrix elements / threads
 * @scope MMA weight pre-permutation tile dimensions
 * @constraint PTX ISA `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (M=16, K=16, warp=32 lanes)
 * @source NVIDIA PTX ISA 9.3 §9.7.14.5.14 (`mma.sync.aligned.m16n8k16`)
 * @quote "Shape .m16n8k16 ... executed collectively by a warp of 32 threads."
 * @verified 2026-12-09
 */
export inline constexpr std::uint32_t mma_tile_m = 16;
export inline constexpr std::uint32_t mma_tile_k = 16;
export inline constexpr std::uint32_t warp_lanes = 32;

/**
 * Official FP8 E4M3 quantization block side length, imported from `engine.model`.
 * @limitKind derived
 * @owner src/bake/mma_pack.cc
 * @unit matrix elements
 * @scope block-scale granularity in `repack_fp8_e4m3`
 * @derivation `model::fp8_scale_block` (`128`)
 * @from device/model.h engine::model::fp8_scale_block
 */
export inline constexpr std::uint32_t fp8_scale_block = core::narrow<std::uint32_t>(model::fp8_scale_block);

/**
 * Tier A NVFP4 E2M1 quantization group length along K, imported from `engine.model`.
 * @limitKind derived
 * @owner src/bake/mma_pack.cc
 * @unit matrix elements
 * @scope group-scale granularity in `repack_nvfp4_g16`
 * @derivation `model::nvfp4_scale_group` (`16`)
 * @from device/model.h engine::model::nvfp4_scale_group
 */
export inline constexpr std::uint32_t nvfp4_group_size = core::narrow<std::uint32_t>(model::nvfp4_scale_group);

/** Coordinate inside a 16x16 `mma.sync.m16n8k16` A-operand tile. */
export struct MmaCoord {
	std::uint32_t row;
	std::uint32_t col;

	[[nodiscard]] constexpr auto operator==(MmaCoord const&) const -> bool = default;
};

/** Exact `sm_86` `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` A-fragment coordinate for `(lane, reg, half)`. */
export [[nodiscard]] constexpr auto mma_a_coord(std::uint32_t lane, std::uint32_t reg, std::uint32_t half) -> MmaCoord {
	return {
	    .row = (lane / 4U) + (8U * (reg % 2U)),
	    .col = (2U * (lane % 4U)) + half + (8U * (reg / 2U)),
	};
}

[[nodiscard]] consteval auto mma_a_is_bijection() -> bool {
	auto seen = std::array<bool, std::size_t{mma_tile_m} * mma_tile_k>{};
	for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
		for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
			for (auto half = std::uint32_t{0}; half < 2; ++half) {
				auto const coord = mma_a_coord(lane, reg, half);
				if (coord.row >= mma_tile_m || coord.col >= mma_tile_k) {
					return false;
				}
				auto const flat = (std::size_t{coord.row} * mma_tile_k) + coord.col;
				if (seen.at(flat)) {
					return false;
				}
				seen.at(flat) = true;
			}
		}
	}
	return std::ranges::all_of(seen, [](bool hit) {
		return hit;
	});
}

static_assert(mma_a_is_bijection(), "mma.sync.m16n8k16 A-fragment map covers all 256 elements of a 16x16 tile exactly once");

/** Whether raw BF16 bit pattern is finite (neither NaN nor Inf). */
export [[nodiscard]] constexpr auto bf16_is_finite(std::uint16_t bits) -> bool {
	return (std::uint32_t{bits} & 0x7f80U) != 0x7f80U;
}

/** Exact lossless widening of a BF16 bit pattern to IEEE FP32. */
export [[nodiscard]] constexpr auto bf16_to_float(std::uint16_t bits) -> float {
	return std::bit_cast<float>(std::uint32_t{bits} << 16U);
}

/** Round-to-nearest-even conversion from FP32 to BF16 bit pattern; NaNs map to canonical `0x7fff`. */
export [[nodiscard]] constexpr auto float_to_bf16(float value) -> std::uint16_t {
	auto const bits = std::bit_cast<std::uint32_t>(value);
	if ((bits & 0x7fffffffU) > 0x7f800000U) {
		return 0x7fffU;
	}
	auto const rounded = bits + 0x7fffU + ((bits >> 16U) & 1U);
	return core::narrow<std::uint16_t>(rounded >> 16U);
}

/** Whether an E4M3FN byte is finite (only 0x7F and 0xFF are NaN). */
export [[nodiscard]] constexpr auto e4m3_is_finite(std::uint8_t bits) -> bool {
	return (std::uint32_t{bits} & 0x7fU) != 0x7fU;
}

/** Exact IEEE FP32 value of a finite E4M3FN byte. */
export [[nodiscard]] constexpr auto e4m3_to_float(std::uint8_t bits) -> float {
	auto const exponent = (std::uint32_t{bits} >> 3U) & 0xfU;
	auto const mantissa = std::uint32_t{bits} & 0x7U;
	auto const magnitude =
	    exponent == 0 ? static_cast<float>(mantissa) * 0x1p-9F : std::bit_cast<float>(((exponent + 120U) << 23U) | (mantissa << 20U));
	return (std::uint32_t{bits} & 0x80U) != 0 ? -magnitude : magnitude;
}

/** Exact IEEE FP32 value of an NVFP4 E2M1 4-bit nibble (`bits & 0xF`). */
export [[nodiscard]] constexpr auto e2m1_to_float(std::uint8_t nibble) -> float {
	auto constexpr table = std::array<float, 16>{
	    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F, -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F,
	};
	return table.at(std::size_t{nibble} & 0xfU);
}

[[nodiscard]] constexpr auto check_mma_shape(std::uint32_t rows, std::uint32_t cols) -> bool {
	return rows > 0 && cols > 0 && rows % mma_tile_m == 0 && cols % mma_tile_k == 0;
}

[[nodiscard]] constexpr auto divide_up_u32(std::uint32_t value, std::uint32_t by) -> std::uint32_t {
	return (value + by - 1U) / by;
}

auto write_u32_le(std::span<std::byte> out, std::size_t at, std::uint32_t word) -> void {
	for (auto index = std::size_t{0}; index < 4; ++index) {
		out[at + index] = static_cast<std::byte>((word >> (std::size_t{8} * index)) & 0xffU);
	}
}

[[nodiscard]] auto read_u32_le_pack(std::span<std::byte const> bytes, std::size_t at) -> std::uint32_t {
	auto word = std::uint32_t{0};
	for (auto index = std::size_t{0}; index < 4; ++index) {
		word |= std::to_integer<std::uint32_t>(bytes[at + index]) << (std::size_t{8} * index);
	}
	return word;
}

/** Deterministic round-to-nearest-even into `[lo, hi]`, independent of the ambient FP rounding mode. */
[[nodiscard]] auto round_nearest_even_clamped(float value, int lo, int hi) -> int {
	auto const clamped = std::clamp(static_cast<double>(value), static_cast<double>(lo), static_cast<double>(hi));
	auto const floored = std::floor(clamped);
	auto const frac = clamped - floored;
	auto rounded = static_cast<int>(floored);
	if (frac > 0.5 || (frac == 0.5 && rounded % 2 != 0)) {
		++rounded;
	}
	return std::clamp(rounded, lo, hi);
}

/** Pre-permuted BF16 weight tensor in `mma.sync.m16n8k16` lane-register order (4 `bf16x2` words per lane per tile). */
export struct PackedBf16 {
	std::vector<std::byte> packed;
	std::uint32_t rows;
	std::uint32_t cols;

	[[nodiscard]] auto operator==(PackedBf16 const&) const -> bool = default;
};

/** Pre-permutes row-major BF16 weights into `16x16` MMA A-fragment tiles (512 bytes/tile). */
export [[nodiscard]] auto repack_bf16(std::span<std::uint16_t const> row_major, std::uint32_t rows, std::uint32_t cols)
    -> core::Result<PackedBf16, BakeError> {
	if (!check_mma_shape(rows, cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const expected = std::size_t{rows} * cols;
	if (row_major.size() != expected) {
		return refuse(Failure::BufferSizeMismatch);
	}
	if (!std::ranges::all_of(row_major, bf16_is_finite)) {
		return refuse(Failure::NonFiniteWeight);
	}
	auto const row_tiles = rows / mma_tile_m;
	auto const col_tiles = cols / mma_tile_k;
	auto packed = std::vector<std::byte>(expected * 2);
	auto cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
					auto const c0 = mma_a_coord(lane, reg, 0);
					auto const c1 = mma_a_coord(lane, reg, 1);
					auto const w0 = std::uint32_t{row_major[(std::size_t{base_r + c0.row} * cols) + (base_c + c0.col)]};
					auto const w1 = std::uint32_t{row_major[(std::size_t{base_r + c1.row} * cols) + (base_c + c1.col)]};
					write_u32_le(packed, cursor, w0 | (w1 << 16U));
					cursor += 4;
				}
			}
		}
	}
	return PackedBf16{.packed = std::move(packed), .rows = rows, .cols = cols};
}

/** Exact inverse of `repack_bf16`, returning row-major BF16 bit patterns. */
export [[nodiscard]] auto unpack_bf16(PackedBf16 const& tensor) -> core::Result<std::vector<std::uint16_t>, BakeError> {
	if (!check_mma_shape(tensor.rows, tensor.cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const expected = std::size_t{tensor.rows} * tensor.cols;
	if (tensor.packed.size() != expected * 2) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto out = std::vector<std::uint16_t>(expected, 0);
	auto const row_tiles = tensor.rows / mma_tile_m;
	auto const col_tiles = tensor.cols / mma_tile_k;
	auto cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
					auto const word = read_u32_le_pack(tensor.packed, cursor);
					cursor += 4;
					auto const c0 = mma_a_coord(lane, reg, 0);
					auto const c1 = mma_a_coord(lane, reg, 1);
					out.at((std::size_t{base_r + c0.row} * tensor.cols) + (base_c + c0.col)) = core::narrow<std::uint16_t>(word & 0xffffU);
					out.at((std::size_t{base_r + c1.row} * tensor.cols) + (base_c + c1.col)) = core::narrow<std::uint16_t>(word >> 16U);
				}
			}
		}
	}
	return out;
}

/** Symmetric per-output-channel INT8 weight tensor pre-permuted into `mma.sync.m16n8k16` lane order. */
export struct PackedInt8 {
	std::vector<std::byte> packed;
	std::vector<float> row_scales;
	std::uint32_t rows;
	std::uint32_t cols;

	[[nodiscard]] auto operator==(PackedInt8 const&) const -> bool = default;
};

/**
 * Quantizes row-major BF16 weights to symmetric per-channel `int8_t` (`scale = max(|row|) / 127.0f`) and packs each
 * `16x16` MMA tile into 2 words/lane: word 0 holds `(r0h0, r0h1, r1h0, r1h1)` and word 1 `(r2h0, r2h1, r3h0, r3h1)`.
 */
export [[nodiscard]] auto quantize_and_repack_int8_per_chan(std::span<std::uint16_t const> row_major_bf16, std::uint32_t rows,
                                                            std::uint32_t cols) -> core::Result<PackedInt8, BakeError> {
	if (!check_mma_shape(rows, cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const expected = std::size_t{rows} * cols;
	if (row_major_bf16.size() != expected) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto scales = std::vector<float>(rows, 0.0F);
	auto quantized = std::vector<std::int8_t>(expected, 0);
	for (auto row = std::uint32_t{0}; row < rows; ++row) {
		auto max_abs = 0.0F;
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const bits = row_major_bf16[(std::size_t{row} * cols) + col];
			if (!bf16_is_finite(bits)) {
				return refuse(Failure::NonFiniteWeight);
			}
			max_abs = std::max(max_abs, std::abs(bf16_to_float(bits)));
		}
		auto const scale = max_abs / 127.0F;
		scales.at(row) = scale;
		if (scale == 0.0F) {
			continue;
		}
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const value = bf16_to_float(row_major_bf16[(std::size_t{row} * cols) + col]);
			auto const q = round_nearest_even_clamped(value / scale, -127, 127);
			quantized.at((std::size_t{row} * cols) + col) = core::narrow<std::int8_t>(q);
		}
	}
	auto const row_tiles = rows / mma_tile_m;
	auto const col_tiles = cols / mma_tile_k;
	auto packed = std::vector<std::byte>(expected);
	auto cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				for (auto pair = std::uint32_t{0}; pair < 2; ++pair) {
					auto word = std::uint32_t{0};
					for (auto slot = std::uint32_t{0}; slot < 4; ++slot) {
						auto const reg = (2U * pair) + (slot / 2U);
						auto const half = slot % 2U;
						auto const coord = mma_a_coord(lane, reg, half);
						auto const q = quantized.at((std::size_t{base_r + coord.row} * cols) + (base_c + coord.col));
						auto const u = std::bit_cast<std::uint8_t>(q);
						word |= std::uint32_t{u} << (8U * slot);
					}
					write_u32_le(packed, cursor, word);
					cursor += 4;
				}
			}
		}
	}
	return PackedInt8{.packed = std::move(packed), .row_scales = std::move(scales), .rows = rows, .cols = cols};
}

/** Exact inverse of `quantize_and_repack_int8_per_chan`, recovering the row-major `int8_t` matrix. */
export [[nodiscard]] auto unpack_int8_per_chan(PackedInt8 const& tensor) -> core::Result<std::vector<std::int8_t>, BakeError> {
	if (!check_mma_shape(tensor.rows, tensor.cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const expected = std::size_t{tensor.rows} * tensor.cols;
	if (tensor.packed.size() != expected || tensor.row_scales.size() != tensor.rows) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto out = std::vector<std::int8_t>(expected, 0);
	auto const row_tiles = tensor.rows / mma_tile_m;
	auto const col_tiles = tensor.cols / mma_tile_k;
	auto cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				for (auto pair = std::uint32_t{0}; pair < 2; ++pair) {
					auto const word = read_u32_le_pack(tensor.packed, cursor);
					cursor += 4;
					for (auto slot = std::uint32_t{0}; slot < 4; ++slot) {
						auto const reg = (2U * pair) + (slot / 2U);
						auto const half = slot % 2U;
						auto const coord = mma_a_coord(lane, reg, half);
						auto const u = core::narrow<std::uint8_t>((word >> (8U * slot)) & 0xffU);
						out.at((std::size_t{base_r + coord.row} * tensor.cols) + (base_c + coord.col)) = std::bit_cast<std::int8_t>(u);
					}
				}
			}
		}
	}
	return out;
}

/** Official FP8 E4M3 128x128 block-scaled tensor pre-permuted into `mma.sync.m16n8k16` lane order. */
export struct PackedFp8 {
	std::vector<std::byte> packed;
	std::vector<float> block_scales;
	std::uint32_t rows;
	std::uint32_t cols;
	std::uint32_t scale_rows;
	std::uint32_t scale_cols;

	[[nodiscard]] auto operator==(PackedFp8 const&) const -> bool = default;
};

/**
 * Validates all E4M3 codes (rejecting 0x7F/0xFF NaN) and 128x128 FP32 block scales, then pre-permutes into `16x16`
 * MMA lane order (2 `uint32_t` words per lane feeding the 5-op `Fp8E4m3Tile` PTX unpacker).
 */
export [[nodiscard]] auto repack_fp8_e4m3(std::span<std::uint8_t const> row_major_e4m3, std::span<float const> block_scales,
                                          std::uint32_t rows, std::uint32_t cols) -> core::Result<PackedFp8, BakeError> {
	if (!check_mma_shape(rows, cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const expected = std::size_t{rows} * cols;
	auto const s_rows = divide_up_u32(rows, fp8_scale_block);
	auto const s_cols = divide_up_u32(cols, fp8_scale_block);
	if (row_major_e4m3.size() != expected || block_scales.size() != std::size_t{s_rows} * s_cols) {
		return refuse(Failure::BufferSizeMismatch);
	}
	if (!std::ranges::all_of(row_major_e4m3, e4m3_is_finite)) {
		return refuse(Failure::NonFiniteWeight);
	}
	if (!std::ranges::all_of(block_scales, [](float scale) {
		    return std::isfinite(scale);
	    })) {
		return refuse(Failure::NonFiniteScale);
	}
	auto const row_tiles = rows / mma_tile_m;
	auto const col_tiles = cols / mma_tile_k;
	auto packed = std::vector<std::byte>(expected);
	auto cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				for (auto pair = std::uint32_t{0}; pair < 2; ++pair) {
					auto word = std::uint32_t{0};
					for (auto slot = std::uint32_t{0}; slot < 4; ++slot) {
						auto const reg = (2U * pair) + (slot / 2U);
						auto const half = slot % 2U;
						auto const coord = mma_a_coord(lane, reg, half);
						auto const code = row_major_e4m3[(std::size_t{base_r + coord.row} * cols) + (base_c + coord.col)];
						word |= std::uint32_t{code} << (8U * slot);
					}
					write_u32_le(packed, cursor, word);
					cursor += 4;
				}
			}
		}
	}
	return PackedFp8{
	    .packed = std::move(packed),
	    .block_scales = std::vector<float>(block_scales.begin(), block_scales.end()),
	    .rows = rows,
	    .cols = cols,
	    .scale_rows = s_rows,
	    .scale_cols = s_cols,
	};
}

/** Exact inverse of `repack_fp8_e4m3`, recovering row-major E4M3 codes. */
export [[nodiscard]] auto unpack_fp8_e4m3(PackedFp8 const& tensor) -> core::Result<std::vector<std::uint8_t>, BakeError> {
	if (!check_mma_shape(tensor.rows, tensor.cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const expected = std::size_t{tensor.rows} * tensor.cols;
	if (tensor.packed.size() != expected) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto out = std::vector<std::uint8_t>(expected, 0);
	auto const row_tiles = tensor.rows / mma_tile_m;
	auto const col_tiles = tensor.cols / mma_tile_k;
	auto cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				for (auto pair = std::uint32_t{0}; pair < 2; ++pair) {
					auto const word = read_u32_le_pack(tensor.packed, cursor);
					cursor += 4;
					for (auto slot = std::uint32_t{0}; slot < 4; ++slot) {
						auto const reg = (2U * pair) + (slot / 2U);
						auto const half = slot % 2U;
						auto const coord = mma_a_coord(lane, reg, half);
						out.at((std::size_t{base_r + coord.row} * tensor.cols) + (base_c + coord.col)) =
						    core::narrow<std::uint8_t>((word >> (8U * slot)) & 0xffU);
					}
				}
			}
		}
	}
	return out;
}

/**
 * Tier A NVFP4 E2M1 group-16 tensor pre-permuted into `16x16` MMA tiles: one 32-bit word (8 nibbles) per lane and
 * 16 contiguous E4M3 group scales per tile (16-byte aligned for `cp.async`).
 */
export struct PackedNvFp4 {
	std::vector<std::byte> packed_weights;
	std::vector<std::uint8_t> packed_scales;
	float scale_2;
	std::uint32_t rows;
	std::uint32_t cols;

	[[nodiscard]] auto operator==(PackedNvFp4 const&) const -> bool = default;
};

/**
 * Repacks row-major packed NVFP4 E2M1 nibbles (`[rows, cols / 2]`, low nibble = even col, high nibble = odd col)
 * and group-16 E4M3 scales (`[rows, cols / 16]`) + per-tensor `scale_2` into MMA `m16n8k16` lane order.
 */
export [[nodiscard]] auto repack_nvfp4_g16(std::span<std::uint8_t const> row_major_packed_nibbles,
                                           std::span<std::uint8_t const> row_major_group_scales, float scale_2, std::uint32_t rows,
                                           std::uint32_t cols) -> core::Result<PackedNvFp4, BakeError> {
	if (!check_mma_shape(rows, cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const half_cols = std::size_t{cols} / 2;
	auto const scale_cols = std::size_t{cols} / nvfp4_group_size;
	if (row_major_packed_nibbles.size() != std::size_t{rows} * half_cols ||
	    row_major_group_scales.size() != std::size_t{rows} * scale_cols) {
		return refuse(Failure::BufferSizeMismatch);
	}
	if (!std::isfinite(scale_2) || !std::ranges::all_of(row_major_group_scales, e4m3_is_finite)) {
		return refuse(Failure::NonFiniteScale);
	}
	auto const row_tiles = rows / mma_tile_m;
	auto const col_tiles = cols / mma_tile_k;
	auto packed_w = std::vector<std::byte>(std::size_t{rows} * half_cols);
	auto packed_s = std::vector<std::uint8_t>(std::size_t{rows} * scale_cols);
	auto w_cursor = std::size_t{0};
	auto s_cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			// One 16x16 tile covers exactly one K=16 scale group per row: emit all 16 E4M3 scales contiguously.
			for (auto r = std::uint32_t{0}; r < mma_tile_m; ++r) {
				packed_s.at(s_cursor++) = row_major_group_scales[(std::size_t{base_r + r} * scale_cols) + ct];
			}
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				auto word = std::uint32_t{0};
				for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
					for (auto half = std::uint32_t{0}; half < 2; ++half) {
						auto const coord = mma_a_coord(lane, reg, half);
						auto const abs_r = std::size_t{base_r + coord.row};
						auto const abs_c = std::size_t{base_c + coord.col};
						auto const byte = row_major_packed_nibbles[(abs_r * half_cols) + (abs_c / 2)];
						auto const nibble = (abs_c % 2 == 0) ? (std::uint32_t{byte} & 0xfU) : (std::uint32_t{byte} >> 4U);
						auto const nibble_index = (2U * reg) + half;
						word |= nibble << (4U * nibble_index);
					}
				}
				write_u32_le(packed_w, w_cursor, word);
				w_cursor += 4;
			}
		}
	}
	return PackedNvFp4{
	    .packed_weights = std::move(packed_w),
	    .packed_scales = std::move(packed_s),
	    .scale_2 = scale_2,
	    .rows = rows,
	    .cols = cols,
	};
}

/** Decoded row-major NVFP4 nibbles and scales recovered from a `PackedNvFp4` tensor. */
export struct UnpackedNvFp4 {
	std::vector<std::uint8_t> packed_nibbles;
	std::vector<std::uint8_t> group_scales;

	[[nodiscard]] auto operator==(UnpackedNvFp4 const&) const -> bool = default;
};

/** Exact inverse of `repack_nvfp4_g16`, recovering both row-major nibbles and row-major group-16 E4M3 scales. */
export [[nodiscard]] auto unpack_nvfp4_g16(PackedNvFp4 const& tensor) -> core::Result<UnpackedNvFp4, BakeError> {
	if (!check_mma_shape(tensor.rows, tensor.cols)) {
		return refuse(Failure::InvalidShape);
	}
	auto const half_cols = std::size_t{tensor.cols} / 2;
	auto const scale_cols = std::size_t{tensor.cols} / nvfp4_group_size;
	if (tensor.packed_weights.size() != std::size_t{tensor.rows} * half_cols ||
	    tensor.packed_scales.size() != std::size_t{tensor.rows} * scale_cols) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto nibbles = std::vector<std::uint8_t>(std::size_t{tensor.rows} * half_cols, 0);
	auto scales = std::vector<std::uint8_t>(std::size_t{tensor.rows} * scale_cols, 0);
	auto const row_tiles = tensor.rows / mma_tile_m;
	auto const col_tiles = tensor.cols / mma_tile_k;
	auto w_cursor = std::size_t{0};
	auto s_cursor = std::size_t{0};
	for (auto rt = std::uint32_t{0}; rt < row_tiles; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < col_tiles; ++ct) {
			auto const base_r = rt * mma_tile_m;
			auto const base_c = ct * mma_tile_k;
			for (auto r = std::uint32_t{0}; r < mma_tile_m; ++r) {
				scales.at((std::size_t{base_r + r} * scale_cols) + ct) = tensor.packed_scales.at(s_cursor++);
			}
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				auto const word = read_u32_le_pack(tensor.packed_weights, w_cursor);
				w_cursor += 4;
				for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
					for (auto half = std::uint32_t{0}; half < 2; ++half) {
						auto const coord = mma_a_coord(lane, reg, half);
						auto const abs_r = std::size_t{base_r + coord.row};
						auto const abs_c = std::size_t{base_c + coord.col};
						auto const nibble_index = (2U * reg) + half;
						auto const nibble = core::narrow<std::uint8_t>((word >> (4U * nibble_index)) & 0xfU);
						auto& dst = nibbles.at((abs_r * half_cols) + (abs_c / 2));
						if (abs_c % 2 == 0) {
							dst = core::narrow<std::uint8_t>((std::uint32_t{dst} & 0xf0U) | std::uint32_t{nibble});
						} else {
							dst = core::narrow<std::uint8_t>((std::uint32_t{dst} & 0x0fU) | (std::uint32_t{nibble} << 4U));
						}
					}
				}
			}
		}
	}
	return UnpackedNvFp4{.packed_nibbles = std::move(nibbles), .group_scales = std::move(scales)};
}

}
