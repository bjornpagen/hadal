// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:mma_pack;

import std;
import engine.core;
import engine.model;
import engine.prims;
import :error;

namespace engine::bake {

namespace dprims = engine::device::prims;
namespace dtile = engine::device::prims::tile;

export inline constexpr std::uint32_t mma_tile_m = core::narrow<std::uint32_t>(dtile::mma_m);
export inline constexpr std::uint32_t mma_tile_k = core::narrow<std::uint32_t>(dtile::mma_k);
export inline constexpr std::uint32_t warp_lanes = core::narrow<std::uint32_t>(dtile::lanes);
export inline constexpr std::uint32_t fp8_scale_block = core::narrow<std::uint32_t>(model::fp8_scale_block);
export inline constexpr std::uint32_t nvfp4_group_size = core::narrow<std::uint32_t>(model::nvfp4_scale_group);

export struct MmaCoord {
	std::uint32_t row;
	std::uint32_t col;
	[[nodiscard]] constexpr auto operator==(MmaCoord const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto mma_a_coord(std::uint32_t lane, std::uint32_t reg, std::uint32_t half) -> MmaCoord {
	auto const c = dprims::fragment::a(static_cast<int>(lane), static_cast<int>(reg), static_cast<int>(half));
	return {.row = core::narrow<std::uint32_t>(c.row), .col = core::narrow<std::uint32_t>(c.column)};
}

export [[nodiscard]] constexpr auto bf16_is_finite(std::uint16_t bits) -> bool { return (std::uint32_t{bits} & 0x7f80U) != 0x7f80U; }
export [[nodiscard]] constexpr auto bf16_to_float(std::uint16_t bits) -> float { return dprims::widen(dprims::Bf16{.bits = bits}); }
export [[nodiscard]] constexpr auto e4m3_is_finite(std::uint8_t bits) -> bool { return dprims::finite(dprims::E4m3{.bits = bits}); }
export [[nodiscard]] constexpr auto e4m3_to_float(std::uint8_t bits) -> float { return dprims::value(dprims::E4m3{.bits = bits}); }
export [[nodiscard]] constexpr auto e2m1_to_float(std::uint8_t nibble) -> float { return dprims::value(dprims::E2m1{.bits = nibble}); }

export [[nodiscard]] constexpr auto float_to_bf16(float value) -> std::uint16_t {
	auto const bits = std::bit_cast<std::uint32_t>(value);
	return (bits & 0x7fffffffU) > 0x7f800000U ? std::uint16_t{0x7fffU}
	                                          : core::narrow<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

/** Shared packed-nibble accessors for NVFP4 weight nibbles and `lm_head` 4-bit planes. */
template<class Byte>
    requires(sizeof(Byte) == 1)
[[nodiscard]] constexpr auto read_nibble(std::span<Byte const> buf, std::size_t idx) -> std::uint8_t {
	auto const b = std::uint32_t{std::bit_cast<std::uint8_t>(buf[idx / 2])};
	return core::narrow<std::uint8_t>(idx % 2 == 0 ? (b & 0xfU) : (b >> 4U));
}

template<class Byte>
    requires(sizeof(Byte) == 1)
constexpr auto write_nibble(std::span<Byte> buf, std::size_t idx, std::uint8_t nib) -> void {
	auto const b = std::uint32_t{std::bit_cast<std::uint8_t>(buf[idx / 2])};
	auto const merged = core::narrow<std::uint8_t>(idx % 2 == 0 ? ((b & 0xf0U) | (std::uint32_t{nib} & 0xfU))
	                                                            : ((b & 0x0fU) | ((std::uint32_t{nib} & 0xfU) << 4U)));
	buf[idx / 2] = std::bit_cast<Byte>(merged);
}

template<dprims::WeightTileDecoder Decoder>
[[nodiscard]] constexpr auto validate_shape(std::uint32_t rows, std::uint32_t cols, bool sizes_ok) -> core::Result<void, BakeError> {
	if (rows == 0 || cols == 0 || rows % mma_tile_m != 0 || cols % core::narrow<std::uint32_t>(Decoder::tile_k_per_chunk) != 0) {
		return refuse(Failure::InvalidShape);
	}
	return sizes_ok ? core::Result<void, BakeError>{} : refuse(Failure::BufferSizeMismatch);
}

/** Deterministic round-to-nearest-even into `[lo, hi]`, independent of the ambient FP rounding mode. */
[[nodiscard]] auto round_nearest_even_clamped(float value, int lo, int hi) -> int {
	auto const clamped = std::clamp(static_cast<double>(value), static_cast<double>(lo), static_cast<double>(hi));
	auto const floored = std::floor(clamped);
	auto const frac = clamped - floored;
	auto rounded = static_cast<int>(floored);
	if (frac > 0.5 || (frac == 0.5 && rounded % 2 != 0)) { ++rounded; }
	return std::clamp(rounded, lo, hi);
}

/** Traverses every `(rt16, kc, lane)` chunk in canonical `Decoder` order, passing `(chunk_idx, base_r, base_c, lane)`. */
template<dprims::WeightTileDecoder Decoder, class Fn>
auto for_each_mma_chunk(std::uint32_t rows, std::uint32_t cols, Fn body) -> void {
	auto const k_chunks = core::narrow<std::uint32_t>(dtile::k_chunks_of<Decoder>(cols));
	auto constexpr k_stride = core::narrow<std::uint32_t>(Decoder::tile_k_per_chunk);
	for (auto rt = std::uint32_t{0}; rt < rows / mma_tile_m; ++rt) {
		for (auto kc = std::uint32_t{0}; kc < k_chunks; ++kc) {
			for (auto lane = std::uint32_t{0}; lane < warp_lanes; ++lane) {
				body(core::narrow<std::size_t>(dtile::chunk_index<Decoder>(rt, kc, lane, cols)), rt * mma_tile_m, kc * k_stride, lane);
			}
		}
	}
}

template<dprims::WeightTileDecoder Decoder, class Fn>
[[nodiscard]] auto pack_chunks(std::uint32_t rows, std::uint32_t cols, Fn build_chunk) -> std::vector<std::byte> {
	auto out = std::vector<std::byte>(core::narrow<std::size_t>(dtile::matrix_chunks<Decoder>(rows, cols)) * sizeof(dprims::Chunk));
	for_each_mma_chunk<Decoder>(rows, cols, [&](std::size_t cidx, std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		auto const chunk = build_chunk(br, bc, lane);
		for (auto w = std::size_t{0}; w < 4; ++w) { core::write_le<std::uint32_t>(out, (cidx * sizeof(dprims::Chunk)) + (w * 4), chunk.word[w]); }
	});
	return out;
}

template<dprims::WeightTileDecoder Decoder, class Fn>
auto unpack_chunks(std::span<std::byte const> packed, std::uint32_t rows, std::uint32_t cols, Fn visit_chunk) -> void {
	for_each_mma_chunk<Decoder>(rows, cols, [&](std::size_t cidx, std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		auto chunk = dprims::Chunk{};
		for (auto w = std::size_t{0}; w < 4; ++w) { chunk.word[w] = core::read_le<std::uint32_t>(packed, (cidx * sizeof(dprims::Chunk)) + (w * 4)); }
		visit_chunk(chunk, br, bc, lane);
	});
}

template<class Fn>
auto for_each_8bit_slot(std::uint32_t br, std::uint32_t bc, std::uint32_t cols, std::uint32_t lane, Fn body) -> void {
	for (auto s = std::uint32_t{0}; s < 2; ++s) {
		for (auto p = std::uint32_t{0}; p < 2; ++p) {
			for (auto slot = std::uint32_t{0}; slot < 4; ++slot) {
				auto const c = mma_a_coord(lane, (2U * p) + (slot / 2U), slot % 2U);
				body((2U * s) + p, slot, (std::size_t{br + c.row} * cols) + bc + (std::size_t{s} * mma_tile_k) + c.col);
			}
		}
	}
}

template<dprims::WeightTileDecoder Decoder, class Elem>
    requires(Decoder::bits_per_element == 8 && sizeof(Elem) == 1)
[[nodiscard]] auto pack_8bit_tile(std::span<Elem const> src, std::uint32_t rows, std::uint32_t cols) -> std::vector<std::byte> {
	return pack_chunks<Decoder>(rows, cols, [&](std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		auto chunk = dprims::Chunk{};
		for_each_8bit_slot(br, bc, cols, lane, [&](std::uint32_t w, std::uint32_t slot, std::size_t idx) {
			chunk.word[w] |= std::uint32_t{std::bit_cast<std::uint8_t>(src[idx])} << (8U * slot);
		});
		return chunk;
	});
}

template<dprims::WeightTileDecoder Decoder, class Elem>
    requires(Decoder::bits_per_element == 8 && sizeof(Elem) == 1)
[[nodiscard]] auto unpack_8bit_tile(std::span<std::byte const> packed, std::uint32_t rows, std::uint32_t cols) -> std::vector<Elem> {
	auto out = std::vector<Elem>(std::size_t{rows} * cols);
	unpack_chunks<Decoder>(packed, rows, cols, [&](dprims::Chunk chunk, std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		for_each_8bit_slot(br, bc, cols, lane, [&](std::uint32_t w, std::uint32_t slot, std::size_t idx) {
			out.at(idx) = std::bit_cast<Elem>(core::narrow<std::uint8_t>((chunk.word[w] >> (8U * slot)) & 0xffU));
		});
	});
	return out;
}

template<class Fn>
auto for_each_nvfp4_scale(std::uint32_t rows, std::uint32_t cols, Fn body) -> void {
	auto const scale_cols = std::size_t{cols} / nvfp4_group_size;
	for (auto rt = std::uint32_t{0}; rt < rows / mma_tile_m; ++rt) {
		for (auto ct = std::uint32_t{0}; ct < cols / mma_tile_k; ++ct) {
			for (auto r = std::uint32_t{0}; r < mma_tile_m; ++r) {
				body(core::narrow<std::size_t>(dtile::nvfp4_scale_index(rt, ct, r, cols)), (std::size_t{(rt * mma_tile_m) + r} * scale_cols) + ct);
			}
		}
	}
}

export struct PackedBf16 {
	std::vector<std::byte> packed;
	std::uint32_t rows;
	std::uint32_t cols;
	[[nodiscard]] auto operator==(PackedBf16 const&) const -> bool = default;
};

export [[nodiscard]] auto repack_bf16(std::span<std::uint16_t const> row_major, std::uint32_t rows, std::uint32_t cols)
    -> core::Result<PackedBf16, BakeError> {
	if (auto const ok = validate_shape<dprims::Bf16Tile>(rows, cols, row_major.size() == std::size_t{rows} * cols); !ok) { return std::unexpected(ok.error()); }
	if (!std::ranges::all_of(row_major, bf16_is_finite)) { return refuse(Failure::NonFiniteWeight); }
	auto packed = pack_chunks<dprims::Bf16Tile>(rows, cols, [&](std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		auto chunk = dprims::Chunk{};
		for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
			auto const c0 = mma_a_coord(lane, reg, 0);
			auto const c1 = mma_a_coord(lane, reg, 1);
			chunk.word[reg] = std::uint32_t{row_major[(std::size_t{br + c0.row} * cols) + bc + c0.col]} |
			                  (std::uint32_t{row_major[(std::size_t{br + c1.row} * cols) + bc + c1.col]} << 16U);
		}
		return chunk;
	});
	return PackedBf16{.packed = std::move(packed), .rows = rows, .cols = cols};
}

export [[nodiscard]] auto unpack_bf16(PackedBf16 const& tensor) -> core::Result<std::vector<std::uint16_t>, BakeError> {
	auto const count = std::size_t{tensor.rows} * tensor.cols;
	if (auto const ok = validate_shape<dprims::Bf16Tile>(tensor.rows, tensor.cols, tensor.packed.size() == count * 2); !ok) { return std::unexpected(ok.error()); }
	auto out = std::vector<std::uint16_t>(count, 0);
	unpack_chunks<dprims::Bf16Tile>(tensor.packed, tensor.rows, tensor.cols, [&](dprims::Chunk chunk, std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
			auto const c0 = mma_a_coord(lane, reg, 0);
			auto const c1 = mma_a_coord(lane, reg, 1);
			out.at((std::size_t{br + c0.row} * tensor.cols) + bc + c0.col) = core::narrow<std::uint16_t>(chunk.word[reg] & 0xffffU);
			out.at((std::size_t{br + c1.row} * tensor.cols) + bc + c1.col) = core::narrow<std::uint16_t>(chunk.word[reg] >> 16U);
		}
	});
	return out;
}

export struct PackedInt8 {
	std::vector<std::byte> packed;
	std::vector<float> row_scales;
	std::uint32_t rows;
	std::uint32_t cols;
	[[nodiscard]] auto operator==(PackedInt8 const&) const -> bool = default;
};

export [[nodiscard]] auto quantize_and_repack_int8_per_chan(std::span<std::uint16_t const> row_major_bf16, std::uint32_t rows,
                                                            std::uint32_t cols) -> core::Result<PackedInt8, BakeError> {
	auto const count = std::size_t{rows} * cols;
	if (auto const ok = validate_shape<dprims::Int8PerChanTile>(rows, cols, row_major_bf16.size() == count); !ok) { return std::unexpected(ok.error()); }
	auto scales = std::vector<float>(rows, 0.0F);
	auto quantized = std::vector<std::int8_t>(count, 0);
	for (auto row = std::uint32_t{0}; row < rows; ++row) {
		auto max_abs = 0.0F;
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const bits = row_major_bf16[(std::size_t{row} * cols) + col];
			if (!bf16_is_finite(bits)) { return refuse(Failure::NonFiniteWeight); }
			max_abs = std::max(max_abs, std::abs(bf16_to_float(bits)));
		}
		auto const scale = max_abs / 127.0F;
		scales.at(row) = scale;
		if (scale == 0.0F) { continue; }
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const idx = (std::size_t{row} * cols) + col;
			quantized.at(idx) = core::narrow<std::int8_t>(round_nearest_even_clamped(bf16_to_float(row_major_bf16[idx]) / scale, -127, 127));
		}
	}
	return PackedInt8{.packed = pack_8bit_tile<dprims::Int8PerChanTile, std::int8_t>(quantized, rows, cols),
	                  .row_scales = std::move(scales), .rows = rows, .cols = cols};
}

export [[nodiscard]] auto unpack_int8_per_chan(PackedInt8 const& tensor) -> core::Result<std::vector<std::int8_t>, BakeError> {
	auto const ok = validate_shape<dprims::Int8PerChanTile>(
	    tensor.rows, tensor.cols, tensor.packed.size() == std::size_t{tensor.rows} * tensor.cols && tensor.row_scales.size() == tensor.rows);
	return ok ? core::Result<std::vector<std::int8_t>, BakeError>{unpack_8bit_tile<dprims::Int8PerChanTile, std::int8_t>(tensor.packed, tensor.rows, tensor.cols)}
	          : std::unexpected(ok.error());
}

export struct PackedFp8 {
	std::vector<std::byte> packed;
	std::vector<float> block_scales;
	std::uint32_t rows;
	std::uint32_t cols;
	std::uint32_t scale_rows;
	std::uint32_t scale_cols;
	[[nodiscard]] auto operator==(PackedFp8 const&) const -> bool = default;
};

export [[nodiscard]] auto repack_fp8_e4m3(std::span<std::uint8_t const> row_major_e4m3, std::span<float const> block_scales,
                                          std::uint32_t rows, std::uint32_t cols) -> core::Result<PackedFp8, BakeError> {
	auto const s_rows = core::narrow<std::uint32_t>(model::divide_up(rows, fp8_scale_block));
	auto const s_cols = core::narrow<std::uint32_t>(model::divide_up(cols, fp8_scale_block));
	auto const ok = validate_shape<dprims::Fp8E4m3Tile>(
	    rows, cols, row_major_e4m3.size() == std::size_t{rows} * cols && block_scales.size() == std::size_t{s_rows} * s_cols);
	if (!ok) { return std::unexpected(ok.error()); }
	if (!std::ranges::all_of(row_major_e4m3, e4m3_is_finite)) { return refuse(Failure::NonFiniteWeight); }
	if (!std::ranges::all_of(block_scales, [](float s) { return std::isfinite(s); })) { return refuse(Failure::NonFiniteScale); }
	return PackedFp8{.packed = pack_8bit_tile<dprims::Fp8E4m3Tile, std::uint8_t>(row_major_e4m3, rows, cols),
	                 .block_scales = {block_scales.begin(), block_scales.end()}, .rows = rows, .cols = cols, .scale_rows = s_rows, .scale_cols = s_cols};
}

export [[nodiscard]] auto unpack_fp8_e4m3(PackedFp8 const& tensor) -> core::Result<std::vector<std::uint8_t>, BakeError> {
	auto const ok = validate_shape<dprims::Fp8E4m3Tile>(tensor.rows, tensor.cols, tensor.packed.size() == std::size_t{tensor.rows} * tensor.cols);
	return ok ? core::Result<std::vector<std::uint8_t>, BakeError>{unpack_8bit_tile<dprims::Fp8E4m3Tile, std::uint8_t>(tensor.packed, tensor.rows, tensor.cols)}
	          : std::unexpected(ok.error());
}

export struct PackedNvFp4 {
	std::vector<std::byte> packed_weights;
	std::vector<std::uint8_t> packed_scales;
	float scale_2;
	std::uint32_t rows;
	std::uint32_t cols;
	[[nodiscard]] auto operator==(PackedNvFp4 const&) const -> bool = default;
};

export [[nodiscard]] auto repack_nvfp4_g16(std::span<std::uint8_t const> row_major_packed_nibbles,
                                           std::span<std::uint8_t const> row_major_group_scales, float scale_2, std::uint32_t rows,
                                           std::uint32_t cols) -> core::Result<PackedNvFp4, BakeError> {
	auto const half_cols = std::size_t{cols} / 2;
	auto const scale_cols = std::size_t{cols} / nvfp4_group_size;
	auto const ok = validate_shape<dprims::NvFp4Tile>(
	    rows, cols, row_major_packed_nibbles.size() == std::size_t{rows} * half_cols && row_major_group_scales.size() == std::size_t{rows} * scale_cols);
	if (!ok) { return std::unexpected(ok.error()); }
	if (!std::isfinite(scale_2) || !std::ranges::all_of(row_major_group_scales, e4m3_is_finite)) { return refuse(Failure::NonFiniteScale); }
	auto packed_s = std::vector<std::uint8_t>(std::size_t{rows} * scale_cols);
	for_each_nvfp4_scale(rows, cols, [&](std::size_t dst, std::size_t src) { packed_s.at(dst) = row_major_group_scales[src]; });
	auto packed_w = pack_chunks<dprims::NvFp4Tile>(rows, cols, [&](std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		auto chunk = dprims::Chunk{};
		for (auto step = std::uint32_t{0}; step < 4; ++step) {
			auto const nib_at = [&](std::uint32_t reg, std::uint32_t half) -> dprims::E2m1 {
				auto const c = mma_a_coord(lane, reg, half);
				return {.bits = read_nibble(row_major_packed_nibbles, (std::size_t{br + c.row} * cols) + bc + (std::size_t{step} * mma_tile_k) + c.col)};
			};
			chunk.word[step] = dprims::encode_nvfp4_fragment(nib_at(0, 0), nib_at(0, 1), nib_at(1, 0), nib_at(1, 1),
			                                                 nib_at(2, 0), nib_at(2, 1), nib_at(3, 0), nib_at(3, 1));
		}
		return chunk;
	});
	return PackedNvFp4{.packed_weights = std::move(packed_w), .packed_scales = std::move(packed_s), .scale_2 = scale_2, .rows = rows, .cols = cols};
}

export [[nodiscard]] auto quantize_and_repack_nvfp4_g16(std::span<std::uint16_t const> row_major_bf16, std::uint32_t rows,
                                                        std::uint32_t cols) -> core::Result<PackedNvFp4, BakeError> {
	if (auto const ok = validate_shape<dprims::NvFp4Tile>(rows, cols, row_major_bf16.size() == std::size_t{rows} * cols); !ok) { return std::unexpected(ok.error()); }
	auto tensor_max = 0.0F;
	for (auto const bits : row_major_bf16) {
		if (!bf16_is_finite(bits)) { return refuse(Failure::NonFiniteWeight); }
		tensor_max = std::max(tensor_max, std::abs(bf16_to_float(bits)));
	}
	auto const scale_2 = tensor_max == 0.0F ? 0.0F : (tensor_max / (6.0F * 448.0F));
	auto const scale_cols = std::size_t{cols} / nvfp4_group_size;
	auto nibbles = std::vector<std::uint8_t>(std::size_t{rows} * (cols / 2), 0);
	auto gscales = std::vector<std::uint8_t>(std::size_t{rows} * scale_cols, 0);
	if (scale_2 > 0.0F) {
		for (auto row = std::uint32_t{0}; row < rows; ++row) {
			for (auto grp = std::uint32_t{0}; grp < scale_cols; ++grp) {
				auto const base = (std::size_t{row} * cols) + (std::size_t{grp} * nvfp4_group_size);
				auto group_max = 0.0F;
				for (auto i = std::uint32_t{0}; i < nvfp4_group_size; ++i) { group_max = std::max(group_max, std::abs(bf16_to_float(row_major_bf16[base + i]))); }
				auto const e4 = dprims::round_to_e4m3(group_max / (6.0F * scale_2));
				gscales.at((std::size_t{row} * scale_cols) + grp) = e4.bits;
				auto const eff = dprims::value(e4) * scale_2;
				if (eff == 0.0F) { continue; }
				for (auto i = std::uint32_t{0}; i < nvfp4_group_size; ++i) {
					write_nibble(std::span{nibbles}, base + i, dprims::round_to_e2m1(bf16_to_float(row_major_bf16[base + i]) / eff).bits);
				}
			}
		}
	}
	return repack_nvfp4_g16(nibbles, gscales, scale_2, rows, cols);
}

export struct UnpackedNvFp4 {
	std::vector<std::uint8_t> packed_nibbles;
	std::vector<std::uint8_t> group_scales;
	[[nodiscard]] auto operator==(UnpackedNvFp4 const&) const -> bool = default;
};

export [[nodiscard]] auto unpack_nvfp4_g16(PackedNvFp4 const& tensor) -> core::Result<UnpackedNvFp4, BakeError> {
	auto const half_cols = std::size_t{tensor.cols} / 2;
	auto const scale_cols = std::size_t{tensor.cols} / nvfp4_group_size;
	auto const ok = validate_shape<dprims::NvFp4Tile>(
	    tensor.rows, tensor.cols,
	    tensor.packed_weights.size() == std::size_t{tensor.rows} * half_cols && tensor.packed_scales.size() == std::size_t{tensor.rows} * scale_cols);
	if (!ok) { return std::unexpected(ok.error()); }
	auto nibbles = std::vector<std::uint8_t>(std::size_t{tensor.rows} * half_cols, 0);
	auto scales = std::vector<std::uint8_t>(std::size_t{tensor.rows} * scale_cols, 0);
	for_each_nvfp4_scale(tensor.rows, tensor.cols, [&](std::size_t src, std::size_t dst) { scales.at(dst) = tensor.packed_scales.at(src); });
	unpack_chunks<dprims::NvFp4Tile>(tensor.packed_weights, tensor.rows, tensor.cols, [&](dprims::Chunk chunk, std::uint32_t br, std::uint32_t bc, std::uint32_t lane) {
		for (auto step = std::uint32_t{0}; step < 4; ++step) {
			for (auto reg = std::uint32_t{0}; reg < 4; ++reg) {
				for (auto half = std::uint32_t{0}; half < 2; ++half) {
					auto const c = mma_a_coord(lane, reg, half);
					auto const nib = core::narrow<std::uint8_t>((chunk.word[step] >> (4U * dtile::nvfp4_nibble_index(reg, half))) & 0xfU);
					write_nibble(std::span{nibbles}, (std::size_t{br + c.row} * tensor.cols) + bc + (std::size_t{step} * mma_tile_k) + c.col, nib);
				}
			}
		}
	});
	return UnpackedNvFp4{.packed_nibbles = std::move(nibbles), .group_scales = std::move(scales)};
}

}
