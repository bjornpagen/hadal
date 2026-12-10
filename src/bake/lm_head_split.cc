// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:lm_head_split;

import std;
import engine.core;
import :error;
import :mma_pack;

namespace engine::bake {

inline constexpr std::uint16_t lo12_escape_nonzero = 0xfffU;
inline constexpr std::uint16_t lo12_escape_zero_mag = 0x7ffU;

/** Per-row screening bounds and exponent anchor for a 3-plane bit-split exact BF16 `lm_head` shard. */
export struct LmHeadRowMeta {
	float scale;
	float l2_err;
	float max_err;
	float row_l2;
	std::uint32_t exception_begin;
	std::uint16_t exception_count;
	std::uint8_t max_exp;
	std::uint8_t pad;

	[[nodiscard]] constexpr auto operator==(LmHeadRowMeta const&) const -> bool = default;
};

/** Exact BF16 escape entry for rare weights below `2^-17` of their row's maximum exponent. */
export struct LmHeadException {
	std::uint16_t col;
	std::uint16_t bf16_bits;

	[[nodiscard]] constexpr auto operator==(LmHeadException const&) const -> bool = default;
};

/**
 * 3-plane bit-split exact BF16 `lm_head`:
 * - Plane 0 (`hi4`): 4-bit signed symmetric per-row quant (`q4 in [-7, +7]`, 4 bits/weight) read alone during screening;
 * - Plane 1 (`mid4`) + Plane 2 (`lo8`): 12-bit exact exponent-delta/mantissa payload recovering 0-ULP bit-identical BF16
 *   with zero duplicate weight copy (`hi4 + mid4 + lo8 == 16 bits/weight`, matching plain BF16 VRAM).
 */
export struct LmHeadPlanes {
	std::uint32_t rows;
	std::uint32_t cols;
	std::vector<std::byte> hi4;
	std::vector<std::byte> mid4;
	std::vector<std::byte> lo8;
	std::vector<LmHeadRowMeta> row_meta;
	std::vector<LmHeadException> exceptions;

	[[nodiscard]] auto operator==(LmHeadPlanes const&) const -> bool = default;
};

/** Provable lower and upper bounds on `exact_bf16_dot(x, row)` computed from Plane 0 (`hi4`) alone. */
export struct RowBound {
	float lower;
	float upper;
	float approx;

	[[nodiscard]] constexpr auto operator==(RowBound const&) const -> bool = default;
};

/** Precomputed activation norms reused across all 124,160 rows of one `lm_head` screening pass. */
export struct ActivationNorms {
	double l1;
	double l2;
};

/** One exact token logit produced after screening and exact BF16 rescoring. */
export struct ScoredToken {
	std::uint32_t row;
	float logit;

	[[nodiscard]] constexpr auto operator==(ScoredToken const&) const -> bool = default;
};

/** Outcome of 2-stage screened exact top-k: exact top-k logits plus survivor telemetry. */
export struct ScreenSummary {
	std::vector<ScoredToken> top_k;
	std::size_t survivors;
	double eliminated_fraction;
};

[[nodiscard]] auto round_up_float(double value) -> float {
	auto const narrowed = static_cast<float>(value);
	if (static_cast<double>(narrowed) < value) {
		return std::nextafter(narrowed, std::numeric_limits<float>::infinity());
	}
	return narrowed;
}

[[nodiscard]] auto round_down_float(double value) -> float {
	auto const narrowed = static_cast<float>(value);
	if (static_cast<double>(narrowed) > value) {
		return std::nextafter(narrowed, -std::numeric_limits<float>::infinity());
	}
	return narrowed;
}

[[nodiscard]] auto read_nibble(std::span<std::byte const> plane, std::size_t flat_index) -> std::uint8_t {
	auto const byte = std::to_integer<std::uint8_t>(plane[flat_index / 2]);
	return (flat_index % 2 == 0) ? core::narrow<std::uint8_t>(byte & 0xfU) : core::narrow<std::uint8_t>(byte >> 4U);
}

auto write_nibble(std::span<std::byte> plane, std::size_t flat_index, std::uint8_t nibble) -> void {
	auto const byte = std::to_integer<std::uint8_t>(plane[flat_index / 2]);
	auto const updated = (flat_index % 2 == 0) ? ((byte & 0xf0U) | (std::uint32_t{nibble} & 0xfU))
	                                           : ((byte & 0x0fU) | ((std::uint32_t{nibble} & 0xfU) << 4U));
	plane[flat_index / 2] = static_cast<std::byte>(updated);
}

[[nodiscard]] auto round_to_q4(float value) -> std::int8_t {
	auto const clamped = std::clamp(static_cast<double>(value), -7.0, 7.0);
	auto const floored = std::floor(clamped);
	auto const frac = clamped - floored;
	auto rounded = static_cast<int>(floored);
	if (frac > 0.5 || (frac == 0.5 && rounded % 2 != 0)) {
		++rounded;
	}
	return core::narrow<std::int8_t>(std::clamp(rounded, -7, 7));
}

/**
 * Encodes a row-major finite BF16 `[rows, cols]` `lm_head` shard (`cols` even, `<= 65535`) into 3 bit-planes:
 * `hi4` (screening plane), `mid4` + `lo8` (12-bit exact residual plane), per-row error bounds, and tiny exceptions.
 */
export [[nodiscard]] auto encode_lm_head_planes(std::span<std::uint16_t const> bf16_row_major, std::uint32_t rows, std::uint32_t cols)
    -> core::Result<LmHeadPlanes, BakeError> {
	if (rows == 0 || cols == 0 || cols % 2 != 0 || cols > std::numeric_limits<std::uint16_t>::max()) {
		return refuse(Failure::InvalidShape);
	}
	auto const total = std::size_t{rows} * cols;
	if (bf16_row_major.size() != total) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto hi4 = std::vector<std::byte>(total / 2, std::byte{0});
	auto mid4 = std::vector<std::byte>(total / 2, std::byte{0});
	auto lo8 = std::vector<std::byte>(total, std::byte{0});
	auto metas = std::vector<LmHeadRowMeta>{};
	metas.reserve(rows);
	auto exceptions = std::vector<LmHeadException>{};

	for (auto row = std::uint32_t{0}; row < rows; ++row) {
		auto max_abs = 0.0F;
		auto max_exp = std::uint8_t{0};
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const bits = bf16_row_major[(std::size_t{row} * cols) + col];
			if (!bf16_is_finite(bits)) {
				return refuse(Failure::NonFiniteWeight);
			}
			auto const val = std::abs(bf16_to_float(bits));
			max_abs = std::max(max_abs, val);
			auto const exp = core::narrow<std::uint8_t>((std::uint32_t{bits} >> 7U) & 0xffU);
			max_exp = std::max(max_exp, exp);
		}
		auto const scale = max_abs / 7.0F;
		auto const exc_begin = core::narrow<std::uint32_t>(exceptions.size());
		auto sum_err_sq = 0.0;
		auto max_err = 0.0;
		auto sum_w_sq = 0.0;
		auto const base_zero_exp = max_exp >= 3 ? core::narrow<std::uint8_t>(max_exp - 3) : max_exp;

		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const flat = (std::size_t{row} * cols) + col;
			auto const bits = bf16_row_major[flat];
			auto const w_f32 = bf16_to_float(bits);
			auto const w_d = static_cast<double>(w_f32);
			sum_w_sq += w_d * w_d;
			auto const q4 = scale == 0.0F ? std::int8_t{0} : round_to_q4(w_f32 / scale);
			auto const q4_nibble = core::narrow<std::uint8_t>(static_cast<int>(q4) + 7);
			write_nibble(hi4, flat, q4_nibble);

			auto const approx_d = static_cast<double>(q4) * static_cast<double>(scale);
			auto const err_d = std::abs(w_d - approx_d);
			sum_err_sq += err_d * err_d;
			max_err = std::max(max_err, err_d);

			auto const sign = (std::uint32_t{bits} >> 15U) & 1U;
			auto const exp = (std::uint32_t{bits} >> 7U) & 0xffU;
			auto const mant = std::uint32_t{bits} & 0x7fU;
			auto lo12 = std::uint16_t{0};

			if (q4 != 0) {
				auto const delta_exp = static_cast<int>(max_exp) - static_cast<int>(exp);
				auto const q4_neg = q4 < 0;
				if (delta_exp >= 0 && delta_exp <= 30 && q4_neg == (sign == 1U)) {
					lo12 = core::narrow<std::uint16_t>((static_cast<std::uint32_t>(delta_exp) << 7U) | mant);
				} else {
					lo12 = lo12_escape_nonzero;
					exceptions.push_back(LmHeadException{.col = core::narrow<std::uint16_t>(col), .bf16_bits = bits});
				}
			} else {
				if (exp == 0 && mant == 0) {
					lo12 = core::narrow<std::uint16_t>(sign << 11U);
				} else {
					auto const rel_exp = static_cast<int>(base_zero_exp) - static_cast<int>(exp);
					if (rel_exp >= 0 && rel_exp <= 14) {
						auto const mag11 = 1U + (static_cast<std::uint32_t>(rel_exp) << 7U) + mant;
						lo12 = core::narrow<std::uint16_t>((sign << 11U) | mag11);
					} else {
						lo12 = core::narrow<std::uint16_t>((sign << 11U) | lo12_escape_zero_mag);
						exceptions.push_back(LmHeadException{.col = core::narrow<std::uint16_t>(col), .bf16_bits = bits});
					}
				}
			}
			write_nibble(mid4, flat, core::narrow<std::uint8_t>((std::uint32_t{lo12} >> 8U) & 0xfU));
			lo8.at(flat) = static_cast<std::byte>(std::uint32_t{lo12} & 0xffU);
		}
		auto const exc_count = core::narrow<std::uint16_t>(exceptions.size() - exc_begin);
		metas.push_back(LmHeadRowMeta{
		    .scale = scale,
		    .l2_err = round_up_float(std::sqrt(sum_err_sq)),
		    .max_err = round_up_float(max_err),
		    .row_l2 = round_up_float(std::sqrt(sum_w_sq)),
		    .exception_begin = exc_begin,
		    .exception_count = exc_count,
		    .max_exp = max_exp,
		    .pad = 0,
		});
	}
	return LmHeadPlanes{
	    .rows = rows,
	    .cols = cols,
	    .hi4 = std::move(hi4),
	    .mid4 = std::move(mid4),
	    .lo8 = std::move(lo8),
	    .row_meta = std::move(metas),
	    .exceptions = std::move(exceptions),
	};
}

[[nodiscard]] auto validate_planes(LmHeadPlanes const& planes) -> core::Result<void, BakeError> {
	if (planes.rows == 0 || planes.cols == 0 || planes.cols % 2 != 0) {
		return refuse(Failure::InvalidShape);
	}
	auto const total = std::size_t{planes.rows} * planes.cols;
	if (planes.hi4.size() != total / 2 || planes.mid4.size() != total / 2 || planes.lo8.size() != total ||
	    planes.row_meta.size() != planes.rows) {
		return refuse(Failure::BufferSizeMismatch);
	}
	return {};
}

/** Reconstructs one exact BF16 row (`0` ULP error, bit-identical to the original BF16 weights) into `out`. */
export [[nodiscard]] auto decode_lm_head_row(LmHeadPlanes const& planes, std::uint32_t row, std::span<std::uint16_t> out)
    -> core::Result<void, BakeError> {
	if (auto const ok = validate_planes(planes); !ok) {
		return std::unexpected(ok.error());
	}
	if (row >= planes.rows) {
		return refuse(Failure::IndexOutOfRange);
	}
	if (out.size() != planes.cols) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto const& meta = planes.row_meta.at(row);
	auto const exc_end = std::size_t{meta.exception_begin} + meta.exception_count;
	if (exc_end > planes.exceptions.size()) {
		return refuse(Failure::CorruptHeader);
	}
	auto exc_cursor = std::size_t{meta.exception_begin};
	auto const base_zero_exp = meta.max_exp >= 3 ? core::narrow<std::uint8_t>(meta.max_exp - 3) : meta.max_exp;

	for (auto col = std::uint32_t{0}; col < planes.cols; ++col) {
		auto const flat = (std::size_t{row} * planes.cols) + col;
		auto const q4 = static_cast<int>(read_nibble(planes.hi4, flat)) - 7;
		auto const mid = std::uint32_t{read_nibble(planes.mid4, flat)};
		auto const lo = std::to_integer<std::uint32_t>(planes.lo8.at(flat));
		auto const lo12 = core::narrow<std::uint16_t>((mid << 8U) | lo);

		if (q4 != 0) {
			if (lo12 == lo12_escape_nonzero) {
				if (exc_cursor >= exc_end || planes.exceptions.at(exc_cursor).col != col) {
					return refuse(Failure::CorruptHeader);
				}
				out[col] = planes.exceptions.at(exc_cursor++).bf16_bits;
			} else {
				auto const sign = q4 < 0 ? 1U : 0U;
				auto const delta_exp = std::uint32_t{lo12} >> 7U;
				auto const mant = std::uint32_t{lo12} & 0x7fU;
				auto const exp = std::uint32_t{meta.max_exp} - delta_exp;
				out[col] = core::narrow<std::uint16_t>((sign << 15U) | (exp << 7U) | mant);
			}
		} else {
			auto const sign = (std::uint32_t{lo12} >> 11U) & 1U;
			auto const mag11 = std::uint32_t{lo12} & 0x7ffU;
			if (mag11 == 0) {
				out[col] = core::narrow<std::uint16_t>(sign << 15U);
			} else if (mag11 == lo12_escape_zero_mag) {
				if (exc_cursor >= exc_end || planes.exceptions.at(exc_cursor).col != col) {
					return refuse(Failure::CorruptHeader);
				}
				out[col] = planes.exceptions.at(exc_cursor++).bf16_bits;
			} else {
				auto const code = mag11 - 1U;
				auto const rel_exp = code >> 7U;
				auto const mant = code & 0x7fU;
				auto const exp = std::uint32_t{base_zero_exp} - rel_exp;
				out[col] = core::narrow<std::uint16_t>((sign << 15U) | (exp << 7U) | mant);
			}
		}
	}
	return {};
}

/** Reconstructs the entire `[rows, cols]` `lm_head` matrix bit-identically (`0` ULP error). */
export [[nodiscard]] auto decode_lm_head_exact(LmHeadPlanes const& planes) -> core::Result<std::vector<std::uint16_t>, BakeError> {
	if (auto const ok = validate_planes(planes); !ok) {
		return std::unexpected(ok.error());
	}
	auto out = std::vector<std::uint16_t>(std::size_t{planes.rows} * planes.cols, 0);
	for (auto row = std::uint32_t{0}; row < planes.rows; ++row) {
		auto const slice = std::span{out}.subspan(std::size_t{row} * planes.cols, planes.cols);
		if (auto const ok = decode_lm_head_row(planes, row, slice); !ok) {
			return std::unexpected(ok.error());
		}
	}
	return out;
}

/** Computes exact FP64-accumulated L1 and L2 activation norms reused across every row during screening. */
export [[nodiscard]] auto activation_norms(std::span<float const> activation) -> core::Result<ActivationNorms, BakeError> {
	auto l1 = 0.0;
	auto l2_sq = 0.0;
	for (auto const x : activation) {
		if (!std::isfinite(x)) {
			return refuse(Failure::NonFiniteScale);
		}
		auto const ax = std::abs(static_cast<double>(x));
		l1 += ax;
		l2_sq += ax * ax;
	}
	return ActivationNorms{.l1 = l1, .l2 = std::sqrt(l2_sq)};
}

/**
 * Computes a mathematically sound `[lower, upper]` interval for `exact_bf16_dot(activation, row)` using ONLY Plane 0
 * (`hi4`) and `row_meta`. Accounts for both quantization residual (tighter of Cauchy-Schwarz L2 and Holder L1-Linf)
 * and IEEE FP32 accumulation rounding so `lower <= exact_bf16_dot <= upper` holds for 100% of finite inputs.
 */
export [[nodiscard]] auto screen_lm_head_bound(LmHeadPlanes const& planes, std::span<float const> activation, ActivationNorms norms,
                                               std::uint32_t row) -> core::Result<RowBound, BakeError> {
	if (auto const ok = validate_planes(planes); !ok) {
		return std::unexpected(ok.error());
	}
	if (row >= planes.rows) {
		return refuse(Failure::IndexOutOfRange);
	}
	if (activation.size() != planes.cols) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto const& meta = planes.row_meta.at(row);
	auto const base = std::size_t{row} * planes.cols;
	auto qsum = 0.0F;
	for (auto col = std::uint32_t{0}; col < planes.cols; ++col) {
		auto const q4 = static_cast<int>(read_nibble(planes.hi4, base + col)) - 7;
		qsum += activation[col] * static_cast<float>(q4);
	}
	auto const approx = qsum * meta.scale;
	auto const approx_d = static_cast<double>(approx);
	auto const l2_bound = norms.l2 * static_cast<double>(meta.l2_err);
	auto const l1_bound = norms.l1 * static_cast<double>(meta.max_err);
	auto const quant_radius = std::min(l2_bound, l1_bound);
	// Higham gamma_n bound for two FP32 inner products of length `cols` so rounding never violates soundness.
	auto constexpr f32_unit_roundoff = 0x1p-24;
	auto const n_u = static_cast<double>(planes.cols + 4U) * f32_unit_roundoff;
	auto const gamma_n = n_u / (1.0 - n_u);
	auto const fp_slack = (2.0 * gamma_n * norms.l2 * (static_cast<double>(meta.row_l2) + static_cast<double>(meta.l2_err))) +
	                      (4.0 * f32_unit_roundoff * std::abs(approx_d));
	auto const total_radius = quant_radius + fp_slack;
	return RowBound{
	    .lower = round_down_float(approx_d - total_radius),
	    .upper = round_up_float(approx_d + total_radius),
	    .approx = approx,
	};
}

/** Convenience overload computing `activation_norms` before bounding one row. */
export [[nodiscard]] auto screen_lm_head_bound(LmHeadPlanes const& planes, std::span<float const> activation, std::uint32_t row)
    -> core::Result<RowBound, BakeError> {
	auto const norms = activation_norms(activation);
	if (!norms) {
		return std::unexpected(norms.error());
	}
	return screen_lm_head_bound(planes, activation, *norms, row);
}

/**
 * Full 2-stage screened exact top-k:
 * 1. Screen every row with Plane 0 (`hi4`) alone to get `(approx, upper)`;
 * 2. Decode and exact-rescore the `top_k` rows with largest `approx` to obtain an exact lower bound `tau` on the true
 *    k-th logit (eliminating the `-radius` penalty on the threshold), then prune every remaining row with `upper < tau`
 *    and exact-rescore only the survivors.
 */
export [[nodiscard]] auto screen_and_rescore_topk(LmHeadPlanes const& planes, std::span<float const> activation, std::size_t top_k)
    -> core::Result<ScreenSummary, BakeError> {
	if (auto const ok = validate_planes(planes); !ok) {
		return std::unexpected(ok.error());
	}
	if (top_k == 0 || top_k > planes.rows) {
		return refuse(Failure::InvalidShape);
	}
	if (activation.size() != planes.cols) {
		return refuse(Failure::BufferSizeMismatch);
	}
	auto const norms = activation_norms(activation);
	if (!norms) {
		return std::unexpected(norms.error());
	}
	auto bounds = std::vector<RowBound>{};
	bounds.reserve(planes.rows);
	auto order = std::vector<std::uint32_t>{};
	order.reserve(planes.rows);
	for (auto row = std::uint32_t{0}; row < planes.rows; ++row) {
		auto const bound = screen_lm_head_bound(planes, activation, *norms, row);
		if (!bound) {
			return std::unexpected(bound.error());
		}
		bounds.push_back(*bound);
		order.push_back(row);
	}
	auto const seed_end = order.begin() + core::narrow<std::ptrdiff_t>(top_k);
	std::ranges::nth_element(order, seed_end - 1, [&bounds](std::uint32_t lhs, std::uint32_t rhs) {
		return bounds.at(lhs).approx > bounds.at(rhs).approx;
	});

	auto row_bf16 = std::vector<std::uint16_t>(planes.cols, 0);
	auto const exact_dot = [&](std::uint32_t row) -> core::Result<float, BakeError> {
		if (auto const ok = decode_lm_head_row(planes, row, row_bf16); !ok) {
			return std::unexpected(ok.error());
		}
		auto dot = 0.0F;
		for (auto col = std::uint32_t{0}; col < planes.cols; ++col) {
			dot += activation[col] * bf16_to_float(row_bf16.at(col));
		}
		return dot;
	};

	auto seeded = std::vector<bool>(planes.rows, false);
	auto rescored = std::vector<ScoredToken>{};
	rescored.reserve(top_k * 2);
	auto threshold = std::numeric_limits<float>::infinity();
	for (auto index = std::size_t{0}; index < top_k; ++index) {
		auto const row = order.at(index);
		seeded.at(row) = true;
		auto const logit = exact_dot(row);
		if (!logit) {
			return std::unexpected(logit.error());
		}
		threshold = std::min(threshold, *logit);
		rescored.push_back(ScoredToken{.row = row, .logit = *logit});
	}

	for (auto row = std::uint32_t{0}; row < planes.rows; ++row) {
		if (seeded.at(row) || bounds.at(row).upper < threshold) {
			continue;
		}
		auto const logit = exact_dot(row);
		if (!logit) {
			return std::unexpected(logit.error());
		}
		rescored.push_back(ScoredToken{.row = row, .logit = *logit});
	}
	auto const survivors = rescored.size();
	std::ranges::sort(rescored, [](ScoredToken const& lhs, ScoredToken const& rhs) {
		return lhs.logit != rhs.logit ? lhs.logit > rhs.logit : lhs.row < rhs.row;
	});
	rescored.resize(top_k);
	auto const eliminated = static_cast<double>(planes.rows - survivors) / static_cast<double>(planes.rows);
	return ScreenSummary{
	    .top_k = std::move(rescored),
	    .survivors = survivors,
	    .eliminated_fraction = eliminated,
	};
}

}
