// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:numeric;

import std;
import engine.core;
import engine.model;
import engine.tokenizer;
import :sam;

namespace engine::spec {

/** Numeric radix recognized by the progression detector. */
export enum class NumericBase : std::uint8_t {
	Decimal,
	Hex,
};

/** Letter case observed in hexadecimal literals (`0x0a` vs `0x0A`, or digits-only neutral). */
export enum class HexStyle : std::uint8_t {
	Neutral,
	Lower,
	Upper,
};

/** Polynomial degree of a detected monotonic numeric progression. */
export enum class ProgressionDegree : std::uint8_t {
	Arithmetic,
	Quadratic,
};

/** Why numeric progression detection or token proposal failed. */
export enum class NumericFault : std::uint8_t {
	/** `min_terms` was smaller than 3 (the minimum needed to establish a constant first difference). */
	MinTermsTooSmall,
	/** `lookback_tokens` was zero. */
	ZeroLookbackTokens,
	/** `max_scan_bytes` was zero. */
	ZeroScanBytes,
	/** `max_separator_bytes` was zero. */
	ZeroSeparatorBytes,
	/** `max_terms_ahead` was zero. */
	ZeroTermsAhead,
	/** Recent token history contained an identifier outside the tokenizer's vocabulary. */
	DecodeFailed,
	/** Formatting or encoding the continuation text failed. */
	EncodeFailed,
};

export struct [[nodiscard]] NumericError {
	NumericFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case NumericFault::MinTermsTooSmall:
		case NumericFault::ZeroLookbackTokens:
		case NumericFault::ZeroScanBytes:
		case NumericFault::ZeroSeparatorBytes:
		case NumericFault::ZeroTermsAhead:
		case NumericFault::DecodeFailed:
		case NumericFault::EncodeFailed:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(NumericError const&) const -> bool = default;
};

static_assert(core::Classified<NumericError>);

/** Explicit caller-supplied bounds for numeric progression detection. */
export struct NumericConfig {
	/** Minimum consecutive arithmetic terms required (`>= 3`; quadratic requires `min_terms + 1`). */
	std::size_t min_terms;
	/** Maximum recent tokens decoded when inspecting token history (`>= 1`). */
	std::size_t lookback_tokens;
	/** Maximum trailing UTF-8 bytes scanned for numeric literals (`>= 1`). */
	std::size_t max_scan_bytes;
	/** Maximum byte length of the repeated delimiter/prefix string between consecutive terms (`>= 1`). */
	std::size_t max_separator_bytes;
	/** Maximum future terms formatted into a single candidate continuation (`>= 1`). */
	std::size_t max_terms_ahead;

	[[nodiscard]] constexpr auto operator==(NumericConfig const&) const -> bool = default;
};

/** Validates `NumericConfig` at the caller boundary. */
export [[nodiscard]] constexpr auto validate_numeric_config(NumericConfig config) -> core::Result<void, NumericError> {
	if (config.min_terms < 3) {
		return std::unexpected(NumericError{.fault = NumericFault::MinTermsTooSmall});
	}
	if (config.lookback_tokens == 0) {
		return std::unexpected(NumericError{.fault = NumericFault::ZeroLookbackTokens});
	}
	if (config.max_scan_bytes == 0) {
		return std::unexpected(NumericError{.fault = NumericFault::ZeroScanBytes});
	}
	if (config.max_separator_bytes == 0) {
		return std::unexpected(NumericError{.fault = NumericFault::ZeroSeparatorBytes});
	}
	if (config.max_terms_ahead == 0) {
		return std::unexpected(NumericError{.fault = NumericFault::ZeroTermsAhead});
	}
	return {};
}

/** Detected deterministic numeric progression and its formatted continuation text. */
export struct NumericProgression {
	ProgressionDegree degree;
	NumericBase base;
	std::size_t matched_terms;
	/** Most recent first difference (`v[last] - v[last - 1]`). */
	std::int64_t step;
	/** Constant second difference (`0` for arithmetic, non-zero for quadratic). */
	std::int64_t second_diff;
	std::string separator;
	std::string continuation_text;
	std::vector<std::int64_t> predicted_values;

	[[nodiscard]] auto operator==(NumericProgression const&) const -> bool = default;
};

/** Tokenized candidate produced by the numeric progression detector. */
export struct NumericProposal {
	std::vector<Token> tokens;
	ProgressionDegree degree;
	std::size_t matched_terms;
	std::string continuation_text;

	[[nodiscard]] auto operator==(NumericProposal const&) const -> bool = default;
};

struct Literal {
	std::size_t begin;
	std::size_t end;
	std::int64_t value;
	NumericBase base;
	HexStyle hex_style;
	HexStyle prefix_style;
	std::size_t digit_count;
	std::optional<std::size_t> pad_width;
};

[[nodiscard]] constexpr auto is_ascii_digit(char ch) -> bool {
	return ch >= '0' && ch <= '9';
}

[[nodiscard]] constexpr auto is_ascii_hex(char ch) -> bool {
	return is_ascii_digit(ch) || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

[[nodiscard]] constexpr auto is_ascii_alpha(char ch) -> bool {
	return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

[[nodiscard]] constexpr auto is_ascii_alnum(char ch) -> bool {
	return is_ascii_alpha(ch) || is_ascii_digit(ch);
}

[[nodiscard]] constexpr auto can_precede_negative_sign(char ch) -> bool {
	return !is_ascii_alnum(ch) && ch != '_' && ch != ')' && ch != ']' && ch != '.';
}

[[nodiscard]] constexpr auto checked_add(std::int64_t lhs, std::int64_t rhs) -> std::optional<std::int64_t> {
	if (rhs > 0 && lhs > std::numeric_limits<std::int64_t>::max() - rhs) {
		return std::nullopt;
	}
	if (rhs < 0 && lhs < std::numeric_limits<std::int64_t>::min() - rhs) {
		return std::nullopt;
	}
	return lhs + rhs;
}

[[nodiscard]] constexpr auto checked_sub(std::int64_t lhs, std::int64_t rhs) -> std::optional<std::int64_t> {
	if (rhs < 0 && lhs > std::numeric_limits<std::int64_t>::max() + rhs) {
		return std::nullopt;
	}
	if (rhs > 0 && lhs < std::numeric_limits<std::int64_t>::min() + rhs) {
		return std::nullopt;
	}
	return lhs - rhs;
}

[[nodiscard]] constexpr auto merge_hex_style(HexStyle lhs, HexStyle rhs) -> std::optional<HexStyle> {
	if (lhs == HexStyle::Neutral) {
		return rhs;
	}
	if (rhs == HexStyle::Neutral || lhs == rhs) {
		return lhs;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_hex_value(std::string_view digits) -> std::optional<std::int64_t> {
	// 15 hex digits occupy at most 60 bits and always fit inside positive int64_t.
	if (digits.empty() || digits.size() > 15) {
		return std::nullopt;
	}
	auto acc = std::uint64_t{0};
	for (auto const ch : digits) {
		auto digit = std::uint64_t{0};
		if (ch >= '0' && ch <= '9') {
			digit = static_cast<std::uint64_t>(ch - '0');
		} else if (ch >= 'a' && ch <= 'f') {
			digit = static_cast<std::uint64_t>(ch - 'a') + 10ULL;
		} else {
			digit = static_cast<std::uint64_t>(ch - 'A') + 10ULL;
		}
		acc = (acc << 4U) | digit;
	}
	return core::narrow<std::int64_t>(acc);
}

[[nodiscard]] auto parse_decimal_value(std::string_view text) -> std::optional<std::int64_t> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto negative = false;
	auto start = std::size_t{0};
	if (text[0] == '-') {
		negative = true;
		start = 1;
	}
	if (start >= text.size()) {
		return std::nullopt;
	}
	auto const limit = negative ? (static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL)
	                            : static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
	auto acc = std::uint64_t{0};
	for (auto idx = start; idx < text.size(); ++idx) {
		auto const digit = static_cast<std::uint64_t>(text[idx] - '0');
		if (acc > (limit - digit) / 10ULL) {
			return std::nullopt;
		}
		acc = (acc * 10ULL) + digit;
	}
	if (negative) {
		if (acc == static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL) {
			return std::numeric_limits<std::int64_t>::min();
		}
		return -core::narrow<std::int64_t>(acc);
	}
	return core::narrow<std::int64_t>(acc);
}

[[nodiscard]] auto extract_literals(std::string_view window) -> std::vector<Literal> {
	auto out = std::vector<Literal>{};
	auto at = std::size_t{0};
	while (at < window.size()) {
		if (at + 2 < window.size() && window[at] == '0' && (window[at + 1] == 'x' || window[at + 1] == 'X') &&
		    is_ascii_hex(window[at + 2]) && (at == 0 || !is_ascii_alnum(window[at - 1]))) {
			auto end = at + 2;
			auto has_lower = false;
			auto has_upper = false;
			while (end < window.size() && is_ascii_hex(window[end])) {
				if (window[end] >= 'a' && window[end] <= 'f') {
					has_lower = true;
				} else if (window[end] >= 'A' && window[end] <= 'F') {
					has_upper = true;
				}
				++end;
			}
			auto const valid_boundary = end == window.size() || !is_ascii_alpha(window[end]);
			auto const digits = window.substr(at + 2, end - (at + 2));
			if (valid_boundary && !(has_lower && has_upper)) {
				if (auto const parsed = parse_hex_value(digits)) {
					auto const style = has_upper ? HexStyle::Upper : (has_lower ? HexStyle::Lower : HexStyle::Neutral);
					auto const prefix = window[at + 1] == 'X' ? HexStyle::Upper : HexStyle::Lower;
					auto const pad = (digits.size() >= 2 && digits[0] == '0') ? std::optional<std::size_t>{digits.size()} : std::nullopt;
					out.push_back(Literal{
					    .begin = at,
					    .end = end,
					    .value = *parsed,
					    .base = NumericBase::Hex,
					    .hex_style = style,
					    .prefix_style = prefix,
					    .digit_count = digits.size(),
					    .pad_width = pad,
					});
				}
			}
			at = end;
			continue;
		}

		auto const signed_start = window[at] == '-' && at + 1 < window.size() && is_ascii_digit(window[at + 1]) &&
		                          (at == 0 || can_precede_negative_sign(window[at - 1]));
		if (signed_start || is_ascii_digit(window[at])) {
			auto const digit_begin = signed_start ? at + 1 : at;
			auto end = digit_begin;
			while (end < window.size() && is_ascii_digit(window[end])) {
				++end;
			}
			// Skip decimal fractions like 3.14 while keeping list ordinals like "1. item" where '.' is not followed by a digit.
			auto const after_dot = at >= 2 && window[at - 1] == '.' && is_ascii_digit(window[at - 2]);
			auto const before_dot = end + 1 < window.size() && window[end] == '.' && is_ascii_digit(window[end + 1]);
			if (!after_dot && !before_dot) {
				auto const raw = window.substr(at, end - at);
				if (auto const parsed = parse_decimal_value(raw)) {
					auto const digit_count = end - digit_begin;
					auto const pad = (!signed_start && digit_count >= 2 && window[digit_begin] == '0')
					                     ? std::optional<std::size_t>{digit_count}
					                     : std::nullopt;
					out.push_back(Literal{
					    .begin = at,
					    .end = end,
					    .value = *parsed,
					    .base = NumericBase::Decimal,
					    .hex_style = HexStyle::Neutral,
					    .prefix_style = HexStyle::Neutral,
					    .digit_count = digit_count,
					    .pad_width = pad,
					});
				}
			}
			at = end;
			continue;
		}

		++at;
	}
	return out;
}

[[nodiscard]] auto format_term(std::int64_t value, NumericBase base, HexStyle hex_style, HexStyle prefix_style,
                               std::optional<std::size_t> pad_width) -> std::optional<std::string> {
	if (base == NumericBase::Hex) {
		if (value < 0) {
			return std::nullopt;
		}
		auto const prefix = prefix_style == HexStyle::Upper ? "0X" : "0x";
		auto const uval = static_cast<std::uint64_t>(value);
		if (hex_style == HexStyle::Upper) {
			if (pad_width) {
				return std::format("{}{:0{}X}", prefix, uval, *pad_width);
			}
			return std::format("{}{:X}", prefix, uval);
		}
		if (pad_width) {
			return std::format("{}{:0{}x}", prefix, uval, *pad_width);
		}
		return std::format("{}{:x}", prefix, uval);
	}
	if (pad_width && value >= 0) {
		return std::format("{:0{}}", value, *pad_width);
	}
	return std::format("{}", value);
}

/**
 * Inspects the trailing bytes of `text` for a strictly monotonic arithmetic (degree 1) or quadratic (degree 2)
 * numeric progression separated by a constant delimiter/prefix string.
 */
export [[nodiscard]] auto detect_progression(std::string_view text, NumericConfig config)
    -> core::Result<std::optional<NumericProgression>, NumericError> {
	if (auto const valid = validate_numeric_config(config); !valid) {
		return std::unexpected(valid.error());
	}
	if (text.empty()) {
		return std::optional<NumericProgression>{};
	}
	auto const scan_len = std::min(text.size(), config.max_scan_bytes);
	auto const window = text.substr(text.size() - scan_len);
	auto const literals = extract_literals(window);
	if (literals.size() < config.min_terms) {
		return std::optional<NumericProgression>{};
	}

	auto const last_idx = literals.size() - 1;
	auto const sep = window.substr(literals[last_idx - 1].end, literals[last_idx].begin - literals[last_idx - 1].end);
	if (sep.empty() || sep.size() > config.max_separator_bytes) {
		return std::optional<NumericProgression>{};
	}
	auto const tail = window.substr(literals[last_idx].end);
	if (!sep.starts_with(tail)) {
		return std::optional<NumericProgression>{};
	}

	auto const base = literals[last_idx].base;
	auto const prefix_style = literals[last_idx].prefix_style;
	auto hex_style = literals[last_idx].hex_style;
	auto run_first = last_idx;
	while (run_first > 0) {
		auto const& prev = literals[run_first - 1];
		auto const& curr = literals[run_first];
		if (prev.base != base || prev.prefix_style != prefix_style) {
			break;
		}
		auto const merged_hex = merge_hex_style(hex_style, prev.hex_style);
		if (!merged_hex) {
			break;
		}
		auto const between = window.substr(prev.end, curr.begin - prev.end);
		if (between != sep) {
			break;
		}
		hex_style = *merged_hex;
		--run_first;
	}

	auto const run_len = (last_idx - run_first) + 1;
	if (run_len < config.min_terms) {
		return std::optional<NumericProgression>{};
	}

	// Test degree-1 (arithmetic) over the longest matching suffix of the run.
	auto const last_diff = checked_sub(literals[last_idx].value, literals[last_idx - 1].value);
	if (!last_diff || *last_diff == 0) {
		return std::optional<NumericProgression>{};
	}
	auto arith_count = std::size_t{2};
	for (auto idx = last_idx - 1; idx > run_first; --idx) {
		auto const diff = checked_sub(literals[idx].value, literals[idx - 1].value);
		if (!diff || *diff != *last_diff) {
			break;
		}
		arith_count += 1;
	}

	auto degree = ProgressionDegree::Arithmetic;
	auto matched_terms = std::size_t{0};
	auto const step = *last_diff;
	auto second_diff = std::int64_t{0};

	if (arith_count >= config.min_terms) {
		degree = ProgressionDegree::Arithmetic;
		matched_terms = arith_count;
	} else if (run_len >= config.min_terms + 1) {
		// Test degree-2 (quadratic) with strictly monotonic first differences and constant non-zero second difference.
		auto const prev_diff = checked_sub(literals[last_idx - 1].value, literals[last_idx - 2].value);
		if (!prev_diff || *prev_diff == 0 || ((*prev_diff > 0) != (*last_diff > 0))) {
			return std::optional<NumericProgression>{};
		}
		auto const d2 = checked_sub(*last_diff, *prev_diff);
		if (!d2 || *d2 == 0) {
			return std::optional<NumericProgression>{};
		}
		auto quad_count = std::size_t{3};
		auto expected_diff = *prev_diff;
		for (auto idx = last_idx - 2; idx > run_first; --idx) {
			auto const earlier_diff = checked_sub(literals[idx].value, literals[idx - 1].value);
			auto const expected_prev = checked_sub(expected_diff, *d2);
			if (!earlier_diff || !expected_prev || *earlier_diff != *expected_prev) {
				break;
			}
			if (*earlier_diff == 0 || ((*earlier_diff > 0) != (*last_diff > 0))) {
				break;
			}
			expected_diff = *earlier_diff;
			quad_count += 1;
		}
		if (quad_count < config.min_terms + 1) {
			return std::optional<NumericProgression>{};
		}
		degree = ProgressionDegree::Quadratic;
		matched_terms = quad_count;
		second_diff = *d2;
	} else {
		return std::optional<NumericProgression>{};
	}

	// Preserve zero-padding when an earlier matched term used leading zeros and subsequent terms kept at least that width.
	auto pad_width = std::optional<std::size_t>{};
	auto const match_start = (last_idx + 1) - matched_terms;
	for (auto idx = match_start; idx <= last_idx; ++idx) {
		auto const lit_pad = literals[idx].pad_width;
		if (lit_pad) {
			if (!pad_width) {
				pad_width = lit_pad;
			} else if (*pad_width != *lit_pad) {
				pad_width = std::nullopt;
				break;
			}
		}
	}
	if (pad_width) {
		for (auto idx = match_start; idx <= last_idx; ++idx) {
			if (literals[idx].digit_count < *pad_width) {
				pad_width = std::nullopt;
				break;
			}
		}
	}

	auto predicted_values = std::vector<std::int64_t>{};
	predicted_values.reserve(config.max_terms_ahead);
	auto continuation = std::string{};
	auto current_val = literals[last_idx].value;
	auto current_diff = step;
	auto const initial_sep = sep.substr(tail.size());

	for (auto term = std::size_t{0}; term < config.max_terms_ahead; ++term) {
		if (degree == ProgressionDegree::Quadratic) {
			auto const next_diff = checked_add(current_diff, second_diff);
			if (!next_diff || *next_diff == 0 || ((*next_diff > 0) != (step > 0))) {
				break;
			}
			current_diff = *next_diff;
		}
		auto const next_val = checked_add(current_val, current_diff);
		if (!next_val) {
			break;
		}
		auto const formatted = format_term(*next_val, base, hex_style, prefix_style, pad_width);
		if (!formatted) {
			break;
		}
		continuation.append(term == 0 ? initial_sep : sep);
		continuation.append(*formatted);
		predicted_values.push_back(*next_val);
		current_val = *next_val;
	}

	if (predicted_values.empty() || continuation.empty()) {
		return std::optional<NumericProgression>{};
	}

	return NumericProgression{
	    .degree = degree,
	    .base = base,
	    .matched_terms = matched_terms,
	    .step = step,
	    .second_diff = second_diff,
	    .separator = std::string{sep},
	    .continuation_text = std::move(continuation),
	    .predicted_values = std::move(predicted_values),
	};
}

/**
 * Decodes the tail of `recent_tokens`, checks for an active numeric progression, and encodes up to `max_tokens`
 * deterministic continuation token IDs.
 */
export [[nodiscard]] auto propose_numeric(tokenizer::Tokenizer const& tokenizer, std::span<Token const> recent_tokens, NumericConfig config,
                                          std::size_t max_tokens) -> core::Result<std::optional<NumericProposal>, NumericError> {
	if (auto const valid = validate_numeric_config(config); !valid) {
		return std::unexpected(valid.error());
	}
	if (recent_tokens.empty() || max_tokens == 0) {
		return std::optional<NumericProposal>{};
	}
	auto const take = std::min(recent_tokens.size(), config.lookback_tokens);
	auto const decoded = tokenizer.decode(recent_tokens.last(take));
	if (!decoded) {
		return std::unexpected(NumericError{.fault = NumericFault::DecodeFailed});
	}
	auto detected = detect_progression(*decoded, config);
	if (!detected) {
		return std::unexpected(detected.error());
	}
	if (!*detected) {
		return std::optional<NumericProposal>{};
	}
	auto& progression = detected->value();
	auto const pieces = std::array<tokenizer::Piece, 1>{
	    tokenizer::Text{.utf8 = progression.continuation_text, .spelling = tokenizer::Spelling::Characters},
	};
	auto encoded = tokenizer.encode(pieces);
	if (!encoded) {
		return std::unexpected(NumericError{.fault = NumericFault::EncodeFailed});
	}
	auto const limit = std::min(max_tokens, max_wide_draft_tokens);
	if (encoded->size() > limit) {
		encoded->resize(limit);
	}
	if (encoded->empty()) {
		return std::optional<NumericProposal>{};
	}
	return NumericProposal{
	    .tokens = std::move(*encoded),
	    .degree = progression.degree,
	    .matched_terms = progression.matched_terms,
	    .continuation_text = std::move(progression.continuation_text),
	};
}

}
