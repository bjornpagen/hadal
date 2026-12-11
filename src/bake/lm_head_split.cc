// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:lm_head_split;

import std;
import engine.core;
import :error;
import :mma_pack;

namespace engine::bake {

inline constexpr std::uint16_t lo12_escape_nonzero = 0xfffU;
inline constexpr std::uint16_t lo12_escape_zero_mag = 0x7ffU;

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

export struct LmHeadException {
	std::uint16_t col;
	std::uint16_t bf16_bits;
	[[nodiscard]] constexpr auto operator==(LmHeadException const&) const -> bool = default;
};

/** 3-plane bit-split exact BF16 `lm_head`: `hi4` screening plane + `mid4`/`lo8` 0-ULP residual + row bounds. */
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

export struct RowBound {
	float lower;
	float upper;
	float approx;
	[[nodiscard]] constexpr auto operator==(RowBound const&) const -> bool = default;
};

export struct ActivationNorms { double l1; double l2; };

export struct ScoredToken {
	std::uint32_t row;
	float logit;
	[[nodiscard]] constexpr auto operator==(ScoredToken const&) const -> bool = default;
};

export struct ScreenSummary {
	std::vector<ScoredToken> top_k;
	std::size_t survivors;
	double eliminated_fraction;
};

enum class RoundDir : std::uint8_t { Down, Up };

[[nodiscard]] auto round_directed(double value, RoundDir dir) -> float {
	auto const f = static_cast<float>(value);
	if (dir == RoundDir::Up && static_cast<double>(f) < value) { return std::nextafter(f, std::numeric_limits<float>::infinity()); }
	if (dir == RoundDir::Down && static_cast<double>(f) > value) { return std::nextafter(f, -std::numeric_limits<float>::infinity()); }
	return f;
}

[[nodiscard]] constexpr auto pack_bf16(std::uint32_t sign, std::uint32_t exp, std::uint32_t mant) -> std::uint16_t {
	return core::narrow<std::uint16_t>((sign << 15U) | (exp << 7U) | mant);
}

[[nodiscard]] constexpr auto zero_exp_base(std::uint8_t max_exp) -> std::uint8_t {
	return max_exp >= 3 ? core::narrow<std::uint8_t>(max_exp - 3) : max_exp;
}

/** Encodes a row-major finite BF16 `[rows, cols]` `lm_head` shard (`cols` even, `<= 65535`) into 3 bit-planes. */
export [[nodiscard]] auto encode_lm_head_planes(std::span<std::uint16_t const> bf16_row_major, std::uint32_t rows, std::uint32_t cols)
    -> core::Result<LmHeadPlanes, BakeError> {
	if (rows == 0 || cols == 0 || cols % 2 != 0 || cols > std::numeric_limits<std::uint16_t>::max()) { return refuse(Failure::InvalidShape); }
	auto const total = std::size_t{rows} * cols;
	if (bf16_row_major.size() != total) { return refuse(Failure::BufferSizeMismatch); }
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
			if (!bf16_is_finite(bits)) { return refuse(Failure::NonFiniteWeight); }
			max_abs = std::max(max_abs, std::abs(bf16_to_float(bits)));
			max_exp = std::max(max_exp, core::narrow<std::uint8_t>((std::uint32_t{bits} >> 7U) & 0xffU));
		}
		auto const scale = max_abs / 7.0F;
		auto const exc_begin = core::narrow<std::uint32_t>(exceptions.size());
		auto sum_err_sq = 0.0;
		auto max_err = 0.0;
		auto sum_w_sq = 0.0;
		auto const base_zero_exp = zero_exp_base(max_exp);
		for (auto col = std::uint32_t{0}; col < cols; ++col) {
			auto const flat = (std::size_t{row} * cols) + col;
			auto const bits = bf16_row_major[flat];
			auto const w_f32 = bf16_to_float(bits);
			auto const w_d = static_cast<double>(w_f32);
			sum_w_sq += w_d * w_d;
			auto const q4 = scale == 0.0F ? 0 : round_nearest_even_clamped(w_f32 / scale, -7, 7);
			write_nibble(std::span{hi4}, flat, core::narrow<std::uint8_t>(q4 + 7));
			auto const err_d = std::abs(w_d - (static_cast<double>(q4) * static_cast<double>(scale)));
			sum_err_sq += err_d * err_d;
			max_err = std::max(max_err, err_d);
			auto const sign = (std::uint32_t{bits} >> 15U) & 1U;
			auto const exp = (std::uint32_t{bits} >> 7U) & 0xffU;
			auto const mant = std::uint32_t{bits} & 0x7fU;
			auto lo12 = std::uint16_t{0};
			if (q4 != 0) {
				auto const delta = static_cast<int>(max_exp) - static_cast<int>(exp);
				if (delta >= 0 && delta <= 30 && (q4 < 0) == (sign == 1U)) {
					lo12 = core::narrow<std::uint16_t>((static_cast<std::uint32_t>(delta) << 7U) | mant);
				} else {
					lo12 = lo12_escape_nonzero;
					exceptions.push_back({.col = core::narrow<std::uint16_t>(col), .bf16_bits = bits});
				}
			} else if (exp == 0 && mant == 0) {
				lo12 = core::narrow<std::uint16_t>(sign << 11U);
			} else if (auto const rel = static_cast<int>(base_zero_exp) - static_cast<int>(exp); rel >= 0 && rel <= 14) {
				lo12 = core::narrow<std::uint16_t>((sign << 11U) | (1U + (static_cast<std::uint32_t>(rel) << 7U) + mant));
			} else {
				lo12 = core::narrow<std::uint16_t>((sign << 11U) | lo12_escape_zero_mag);
				exceptions.push_back({.col = core::narrow<std::uint16_t>(col), .bf16_bits = bits});
			}
			write_nibble(std::span{mid4}, flat, core::narrow<std::uint8_t>((std::uint32_t{lo12} >> 8U) & 0xfU));
			lo8.at(flat) = static_cast<std::byte>(std::uint32_t{lo12} & 0xffU);
		}
		metas.push_back({.scale = scale, .l2_err = round_directed(std::sqrt(sum_err_sq), RoundDir::Up),
		                 .max_err = round_directed(max_err, RoundDir::Up), .row_l2 = round_directed(std::sqrt(sum_w_sq), RoundDir::Up),
		                 .exception_begin = exc_begin, .exception_count = core::narrow<std::uint16_t>(exceptions.size() - exc_begin),
		                 .max_exp = max_exp, .pad = 0});
	}
	return LmHeadPlanes{.rows = rows, .cols = cols, .hi4 = std::move(hi4), .mid4 = std::move(mid4), .lo8 = std::move(lo8),
	                    .row_meta = std::move(metas), .exceptions = std::move(exceptions)};
}

[[nodiscard]] auto validate_planes(LmHeadPlanes const& p) -> core::Result<void, BakeError> {
	if (p.rows == 0 || p.cols == 0 || p.cols % 2 != 0) { return refuse(Failure::InvalidShape); }
	auto const total = std::size_t{p.rows} * p.cols;
	if (p.hi4.size() != total / 2 || p.mid4.size() != total / 2 || p.lo8.size() != total || p.row_meta.size() != p.rows) {
		return refuse(Failure::BufferSizeMismatch);
	}
	return {};
}

[[nodiscard]] auto validate_row_access(LmHeadPlanes const& p, std::uint32_t row, std::size_t width) -> core::Result<void, BakeError> {
	if (auto const ok = validate_planes(p); !ok) { return std::unexpected(ok.error()); }
	if (row >= p.rows) { return refuse(Failure::IndexOutOfRange); }
	return width == p.cols ? core::Result<void, BakeError>{} : refuse(Failure::BufferSizeMismatch);
}

[[nodiscard]] auto decode_row_unchecked(LmHeadPlanes const& p, std::uint32_t row, std::span<std::uint16_t> out)
    -> core::Result<void, BakeError> {
	auto const& meta = p.row_meta.at(row);
	auto const exc_end = std::size_t{meta.exception_begin} + meta.exception_count;
	if (exc_end > p.exceptions.size()) { return refuse(Failure::CorruptHeader); }
	auto exc_cur = std::size_t{meta.exception_begin};
	auto const base_zero_exp = zero_exp_base(meta.max_exp);
	auto const take_exc = [&](std::uint32_t col) -> core::Result<std::uint16_t, BakeError> {
		if (exc_cur >= exc_end || p.exceptions.at(exc_cur).col != col) { return refuse(Failure::CorruptHeader); }
		return p.exceptions.at(exc_cur++).bf16_bits;
	};
	for (auto col = std::uint32_t{0}; col < p.cols; ++col) {
		auto const flat = (std::size_t{row} * p.cols) + col;
		auto const q4 = static_cast<int>(read_nibble(std::span<std::byte const>{p.hi4}, flat)) - 7;
		auto const lo12 = core::narrow<std::uint16_t>((std::uint32_t{read_nibble(std::span<std::byte const>{p.mid4}, flat)} << 8U) |
		                                              std::to_integer<std::uint32_t>(p.lo8.at(flat)));
		if (q4 != 0) {
			if (lo12 == lo12_escape_nonzero) {
				auto const exc = take_exc(col);
				if (!exc) { return std::unexpected(exc.error()); }
				out[col] = *exc;
			} else {
				out[col] = pack_bf16(q4 < 0 ? 1U : 0U, std::uint32_t{meta.max_exp} - (std::uint32_t{lo12} >> 7U), std::uint32_t{lo12} & 0x7fU);
			}
		} else if (auto const sign = (std::uint32_t{lo12} >> 11U) & 1U, mag11 = std::uint32_t{lo12} & 0x7ffU; mag11 == 0) {
			out[col] = pack_bf16(sign, 0U, 0U);
		} else if (mag11 == lo12_escape_zero_mag) {
			auto const exc = take_exc(col);
			if (!exc) { return std::unexpected(exc.error()); }
			out[col] = *exc;
		} else {
			auto const code = mag11 - 1U;
			out[col] = pack_bf16(sign, std::uint32_t{base_zero_exp} - (code >> 7U), code & 0x7fU);
		}
	}
	return {};
}

export [[nodiscard]] auto decode_lm_head_row(LmHeadPlanes const& planes, std::uint32_t row, std::span<std::uint16_t> out)
    -> core::Result<void, BakeError> {
	if (auto const ok = validate_row_access(planes, row, out.size()); !ok) { return std::unexpected(ok.error()); }
	return decode_row_unchecked(planes, row, out);
}

export [[nodiscard]] auto decode_lm_head_exact(LmHeadPlanes const& planes) -> core::Result<std::vector<std::uint16_t>, BakeError> {
	if (auto const ok = validate_planes(planes); !ok) { return std::unexpected(ok.error()); }
	auto out = std::vector<std::uint16_t>(std::size_t{planes.rows} * planes.cols, 0);
	for (auto row = std::uint32_t{0}; row < planes.rows; ++row) {
		if (auto const ok = decode_row_unchecked(planes, row, std::span{out}.subspan(std::size_t{row} * planes.cols, planes.cols)); !ok) {
			return std::unexpected(ok.error());
		}
	}
	return out;
}

export [[nodiscard]] auto activation_norms(std::span<float const> activation) -> core::Result<ActivationNorms, BakeError> {
	auto l1 = 0.0;
	auto l2_sq = 0.0;
	for (auto const x : activation) {
		if (!std::isfinite(x)) { return refuse(Failure::NonFiniteScale); }
		auto const ax = std::abs(static_cast<double>(x));
		l1 += ax;
		l2_sq += ax * ax;
	}
	return ActivationNorms{.l1 = l1, .l2 = std::sqrt(l2_sq)};
}

[[nodiscard]] auto screen_bound_unchecked(LmHeadPlanes const& p, std::span<float const> activation, ActivationNorms norms,
                                          std::uint32_t row) -> RowBound {
	auto const& meta = p.row_meta.at(row);
	auto const base = std::size_t{row} * p.cols;
	auto qsum = 0.0F;
	for (auto col = std::uint32_t{0}; col < p.cols; ++col) {
		qsum += activation[col] * static_cast<float>(static_cast<int>(read_nibble(std::span<std::byte const>{p.hi4}, base + col)) - 7);
	}
	auto const approx = qsum * meta.scale;
	auto const approx_d = static_cast<double>(approx);
	auto const quant_radius = std::min(norms.l2 * static_cast<double>(meta.l2_err), norms.l1 * static_cast<double>(meta.max_err));
	// Higham gamma_n bound for two FP32 inner products of length `cols` so rounding never violates soundness.
	auto constexpr f32_u = 0x1p-24;
	auto const n_u = static_cast<double>(p.cols + 4U) * f32_u;
	auto const radius = quant_radius +
	                    (2.0 * (n_u / (1.0 - n_u)) * norms.l2 * (static_cast<double>(meta.row_l2) + static_cast<double>(meta.l2_err))) +
	                    (4.0 * f32_u * std::abs(approx_d));
	return {.lower = round_directed(approx_d - radius, RoundDir::Down), .upper = round_directed(approx_d + radius, RoundDir::Up), .approx = approx};
}

export [[nodiscard]] auto screen_lm_head_bound(LmHeadPlanes const& planes, std::span<float const> activation, ActivationNorms norms,
                                               std::uint32_t row) -> core::Result<RowBound, BakeError> {
	if (auto const ok = validate_row_access(planes, row, activation.size()); !ok) { return std::unexpected(ok.error()); }
	return screen_bound_unchecked(planes, activation, norms, row);
}

export [[nodiscard]] auto screen_lm_head_bound(LmHeadPlanes const& planes, std::span<float const> activation, std::uint32_t row)
    -> core::Result<RowBound, BakeError> {
	auto const norms = activation_norms(activation);
	return norms ? screen_lm_head_bound(planes, activation, *norms, row) : std::unexpected(norms.error());
}

/** 2-stage screened exact top-k: Plane 0 screening -> seed exact top-k threshold `tau` -> exact-rescore `upper >= tau`. */
export [[nodiscard]] auto screen_and_rescore_topk(LmHeadPlanes const& planes, std::span<float const> activation, std::size_t top_k)
    -> core::Result<ScreenSummary, BakeError> {
	if (auto const ok = validate_planes(planes); !ok) { return std::unexpected(ok.error()); }
	if (top_k == 0 || top_k > planes.rows) { return refuse(Failure::InvalidShape); }
	if (activation.size() != planes.cols) { return refuse(Failure::BufferSizeMismatch); }
	auto const norms = activation_norms(activation);
	if (!norms) { return std::unexpected(norms.error()); }
	auto bounds = std::vector<RowBound>{};
	bounds.reserve(planes.rows);
	auto order = std::vector<std::uint32_t>(planes.rows);
	for (auto row = std::uint32_t{0}; row < planes.rows; ++row) {
		bounds.push_back(screen_bound_unchecked(planes, activation, *norms, row));
		order.at(row) = row;
	}
	std::ranges::nth_element(order, order.begin() + core::narrow<std::ptrdiff_t>(top_k - 1),
	                         [&bounds](std::uint32_t l, std::uint32_t r) { return bounds.at(l).approx > bounds.at(r).approx; });
	auto row_bf16 = std::vector<std::uint16_t>(planes.cols, 0);
	auto rescored = std::vector<ScoredToken>{};
	rescored.reserve(top_k * 2);
	auto const push_exact = [&](std::uint32_t row) -> core::Result<float, BakeError> {
		if (auto const ok = decode_row_unchecked(planes, row, row_bf16); !ok) { return std::unexpected(ok.error()); }
		auto dot = 0.0F;
		for (auto col = std::uint32_t{0}; col < planes.cols; ++col) { dot += activation[col] * bf16_to_float(row_bf16.at(col)); }
		rescored.push_back({.row = row, .logit = dot});
		return dot;
	};
	auto seeded = std::vector<bool>(planes.rows, false);
	auto threshold = std::numeric_limits<float>::infinity();
	for (auto i = std::size_t{0}; i < top_k; ++i) {
		auto const row = order.at(i);
		seeded.at(row) = true;
		auto const logit = push_exact(row);
		if (!logit) { return std::unexpected(logit.error()); }
		threshold = std::min(threshold, *logit);
	}
	for (auto row = std::uint32_t{0}; row < planes.rows; ++row) {
		if (seeded.at(row) || bounds.at(row).upper < threshold) { continue; }
		if (auto const ok = push_exact(row); !ok) { return std::unexpected(ok.error()); }
	}
	auto const survivors = rescored.size();
	std::ranges::sort(rescored, [](ScoredToken const& l, ScoredToken const& r) { return l.logit != r.logit ? l.logit > r.logit : l.row < r.row; });
	rescored.resize(top_k);
	return ScreenSummary{.top_k = std::move(rescored), .survivors = survivors,
	                     .eliminated_fraction = static_cast<double>(planes.rows - survivors) / static_cast<double>(planes.rows)};
}

}
