// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:numeric;

import std;
import engine.core;
import engine.model;
import engine.tokenizer;
import :sam;

namespace engine::spec {

export enum class NumericBase : std::uint8_t { Decimal, Hex };
export enum class HexStyle : std::uint8_t { Neutral, Lower, Upper };
export enum class ProgressionDegree : std::uint8_t { Arithmetic, Quadratic };
export enum class NumericFault : std::uint8_t {
	MinTermsTooSmall, ZeroLookbackTokens, ZeroScanBytes, ZeroSeparatorBytes, ZeroTermsAhead, DecodeFailed, EncodeFailed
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

export struct NumericConfig {
	std::size_t min_terms;
	std::size_t lookback_tokens;
	std::size_t max_scan_bytes;
	std::size_t max_separator_bytes;
	std::size_t max_terms_ahead;

	[[nodiscard]] constexpr auto operator==(NumericConfig const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto validate_numeric_config(NumericConfig c) -> core::Result<void, NumericError> {
	auto const checks = std::array<std::pair<bool, NumericFault>, 5>{{
	    {c.min_terms < 3, NumericFault::MinTermsTooSmall}, {c.lookback_tokens == 0, NumericFault::ZeroLookbackTokens},
	    {c.max_scan_bytes == 0, NumericFault::ZeroScanBytes}, {c.max_separator_bytes == 0, NumericFault::ZeroSeparatorBytes},
	    {c.max_terms_ahead == 0, NumericFault::ZeroTermsAhead}
	}};
	return check_all<NumericError>(checks);
}

export struct NumericProgression {
	ProgressionDegree degree;
	NumericBase base;
	std::size_t matched_terms;
	std::int64_t step;
	std::int64_t second_diff;
	std::string separator;
	std::string continuation_text;
	std::vector<std::int64_t> predicted_values;

	[[nodiscard]] auto operator==(NumericProgression const&) const -> bool = default;
};

export struct NumericProposal {
	std::vector<Token> tokens;
	ProgressionDegree degree;
	std::size_t matched_terms;
	std::string continuation_text;

	[[nodiscard]] auto operator==(NumericProposal const&) const -> bool = default;
};

struct Literal {
	std::size_t begin = 0;
	std::size_t end = 0;
	std::int64_t value = 0;
	NumericBase base = NumericBase::Decimal;
	HexStyle hex_style = HexStyle::Neutral;
	HexStyle prefix_style = HexStyle::Neutral;
	std::size_t digit_count = 0;
	std::optional<std::size_t> pad_width = std::nullopt;
};

struct MatchedProgression {
	ProgressionDegree degree;
	std::size_t matched_terms;
	std::int64_t step;
	std::int64_t second_diff;
};

[[nodiscard]] auto encode_utf8_tokens(tokenizer::Tokenizer const& tokenizer, std::string_view utf8) -> std::optional<std::vector<Token>> {
	if (utf8.empty()) {
		return std::vector<Token>{};
	}
	auto const pieces = std::array<tokenizer::Piece, 1>{tokenizer::Text{.utf8 = utf8, .spelling = tokenizer::Spelling::Characters}};
	auto encoded = tokenizer.encode(pieces);
	return encoded ? std::optional{std::move(*encoded)} : std::nullopt;
}

[[nodiscard]] constexpr auto is_ascii_alpha(char ch) -> bool {
	auto const lo = core::ascii_lower(ch);
	return lo >= 'a' && lo <= 'z';
}

[[nodiscard]] constexpr auto is_ascii_alnum(char ch) -> bool {
	return is_ascii_alpha(ch) || core::ascii_digit(ch);
}

[[nodiscard]] constexpr auto checked_add(std::int64_t a, std::int64_t b) -> std::optional<std::int64_t> {
	if ((b > 0 && a > std::numeric_limits<std::int64_t>::max() - b) || (b < 0 && a < std::numeric_limits<std::int64_t>::min() - b)) {
		return std::nullopt;
	}
	return a + b;
}

[[nodiscard]] constexpr auto checked_sub(std::int64_t a, std::int64_t b) -> std::optional<std::int64_t> {
	if ((b < 0 && a > std::numeric_limits<std::int64_t>::max() + b) || (b > 0 && a < std::numeric_limits<std::int64_t>::min() + b)) {
		return std::nullopt;
	}
	return a - b;
}

[[nodiscard]] auto extract_literals(std::string_view window) -> std::vector<Literal> {
	auto out = std::vector<Literal>{};
	auto const zero_padded = [](std::string_view d) { return (d.size() >= 2 && d[0] == '0') ? std::optional{d.size()} : std::nullopt; };
	for (auto at = std::size_t{0}; at < window.size();) {
		if (at + 2 < window.size() && window[at] == '0' && core::ascii_lower(window[at + 1]) == 'x' &&
		    core::hex_digit(window[at + 2]).has_value() && (at == 0 || !is_ascii_alnum(window[at - 1]))) {
			auto end = at + 2;
			auto has_lower = false;
			auto has_upper = false;
			while (end < window.size() && core::hex_digit(window[end]).has_value()) {
				has_lower = has_lower || (window[end] >= 'a' && window[end] <= 'f');
				has_upper = has_upper || (window[end] >= 'A' && window[end] <= 'F');
				++end;
			}
			auto const digits = window.substr(at + 2, end - (at + 2));
			// 15 hex digits occupy at most 60 bits and always fit inside non-negative int64_t.
			if ((end == window.size() || !is_ascii_alpha(window[end])) && !(has_lower && has_upper) && digits.size() <= 15) {
				if (auto const parsed = core::parse_hex<std::uint64_t>(digits)) {
					auto const style = has_upper ? HexStyle::Upper : (has_lower ? HexStyle::Lower : HexStyle::Neutral);
					out.push_back(Literal{.begin = at, .end = end, .value = core::narrow<std::int64_t>(*parsed),
					                      .base = NumericBase::Hex, .hex_style = style,
					                      .prefix_style = window[at + 1] == 'X' ? HexStyle::Upper : HexStyle::Lower,
					                      .digit_count = digits.size(), .pad_width = zero_padded(digits)});
				}
			}
			at = end;
			continue;
		}
		auto const can_neg = at == 0 || (!is_ascii_alnum(window[at - 1]) && std::string_view{"_)]."}.find(window[at - 1]) == std::string_view::npos);
		auto const signed_start = window[at] == '-' && at + 1 < window.size() && core::ascii_digit(window[at + 1]) && can_neg;
		if (signed_start || core::ascii_digit(window[at])) {
			auto const digit_begin = signed_start ? at + 1 : at;
			auto end = digit_begin;
			while (end < window.size() && core::ascii_digit(window[end])) {
				++end;
			}
			// Skip decimal fractions like 3.14 while keeping list ordinals like "1. item" where '.' is not followed by a digit.
			auto const after_dot = at >= 2 && window[at - 1] == '.' && core::ascii_digit(window[at - 2]);
			auto const before_dot = end + 1 < window.size() && window[end] == '.' && core::ascii_digit(window[end + 1]);
			if (!after_dot && !before_dot) {
				auto const raw = window.substr(at, end - at);
				auto val = std::int64_t{0};
				if (auto const r = std::from_chars(raw.data(), std::to_address(raw.end()), val, 10);
				    !std::make_error_code(r.ec) && r.ptr == std::to_address(raw.end())) {
					auto const digits = window.substr(digit_begin, end - digit_begin);
					out.push_back(Literal{.begin = at, .end = end, .value = val, .digit_count = digits.size(),
					                      .pad_width = signed_start ? std::nullopt : zero_padded(digits)});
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
	auto const width = pad_width.value_or(1);
	if (base == NumericBase::Hex) {
		if (value < 0) {
			return std::nullopt;
		}
		auto const prefix = prefix_style == HexStyle::Upper ? "0X" : "0x";
		auto const uval = static_cast<std::uint64_t>(value);
		return hex_style == HexStyle::Upper ? std::format("{}{:0{}X}", prefix, uval, width)
		                                    : std::format("{}{:0{}x}", prefix, uval, width);
	}
	return (pad_width && value >= 0) ? std::format("{:0{}}", value, width) : std::format("{}", value);
}

[[nodiscard]] auto match_progression(std::span<Literal const> literals, std::size_t run_first, std::size_t min_terms)
    -> std::optional<MatchedProgression> {
	auto const last_idx = literals.size() - 1;
	auto const last_diff = checked_sub(literals[last_idx].value, literals[last_idx - 1].value);
	if (!last_diff || *last_diff == 0) {
		return std::nullopt;
	}
	auto const count_run = [&](std::size_t from, std::size_t init, std::int64_t expected, std::int64_t d2) {
		auto n = init;
		for (auto idx = from; idx > run_first; --idx) {
			auto const diff = checked_sub(literals[idx].value, literals[idx - 1].value);
			auto const want = checked_sub(expected, d2);
			if (!diff || !want || *diff != *want || *diff == 0 || ((*diff > 0) != (*last_diff > 0))) {
				break;
			}
			expected = *diff;
			++n;
		}
		return n;
	};
	if (auto const arith = count_run(last_idx - 1, 2, *last_diff, 0); arith >= min_terms) {
		return MatchedProgression{.degree = ProgressionDegree::Arithmetic, .matched_terms = arith, .step = *last_diff, .second_diff = 0};
	}
	if ((last_idx - run_first) + 1 < min_terms + 1) {
		return std::nullopt;
	}
	auto const prev_diff = checked_sub(literals[last_idx - 1].value, literals[last_idx - 2].value);
	if (!prev_diff || *prev_diff == 0 || ((*prev_diff > 0) != (*last_diff > 0))) {
		return std::nullopt;
	}
	auto const d2 = checked_sub(*last_diff, *prev_diff);
	if (!d2 || *d2 == 0) {
		return std::nullopt;
	}
	auto const quad = count_run(last_idx - 2, 3, *prev_diff, *d2);
	return quad < min_terms + 1
	           ? std::nullopt
	           : std::optional{MatchedProgression{.degree = ProgressionDegree::Quadratic, .matched_terms = quad,
	                                              .step = *last_diff, .second_diff = *d2}};
}

/** Detects a trailing monotonic arithmetic or quadratic progression separated by a constant delimiter string. */
export [[nodiscard]] auto detect_progression(std::string_view text, NumericConfig config)
    -> core::Result<std::optional<NumericProgression>, NumericError> {
	if (auto const valid = validate_numeric_config(config); !valid) {
		return std::unexpected(valid.error());
	}
	auto const window = text.substr(text.size() - std::min(text.size(), config.max_scan_bytes));
	auto const literals = extract_literals(window);
	if (literals.size() < config.min_terms) {
		return std::optional<NumericProgression>{};
	}
	auto const last_idx = literals.size() - 1;
	auto const& last = literals[last_idx];
	auto const sep = window.substr(literals[last_idx - 1].end, last.begin - literals[last_idx - 1].end);
	auto const tail = window.substr(last.end);
	if (sep.empty() || sep.size() > config.max_separator_bytes || !sep.starts_with(tail)) {
		return std::optional<NumericProgression>{};
	}

	auto hex_style = last.hex_style;
	auto run_first = last_idx;
	while (run_first > 0) {
		auto const& prev = literals[run_first - 1];
		auto const& curr = literals[run_first];
		auto const merged = hex_style == HexStyle::Neutral                                        ? std::optional{prev.hex_style}
		                    : (prev.hex_style == HexStyle::Neutral || hex_style == prev.hex_style) ? std::optional{hex_style}
		                                                                                           : std::nullopt;
		if (prev.base != last.base || prev.prefix_style != last.prefix_style || !merged ||
		    window.substr(prev.end, curr.begin - prev.end) != sep) {
			break;
		}
		hex_style = *merged;
		--run_first;
	}
	auto const matched = (last_idx - run_first) + 1 >= config.min_terms ? match_progression(literals, run_first, config.min_terms) : std::nullopt;
	if (!matched) {
		return std::optional<NumericProgression>{};
	}

	// Preserve zero-padding when an earlier matched term used leading zeros and subsequent terms kept at least that width.
	auto pad_width = std::optional<std::size_t>{};
	auto min_digits = std::numeric_limits<std::size_t>::max();
	auto pad_ok = true;
	for (auto idx = (last_idx + 1) - matched->matched_terms; idx <= last_idx; ++idx) {
		min_digits = std::min(min_digits, literals[idx].digit_count);
		if (auto const lp = literals[idx].pad_width) {
			pad_ok = pad_ok && (!pad_width || *pad_width == *lp);
			pad_width = lp;
		}
	}
	if (!pad_ok || (pad_width && min_digits < *pad_width)) {
		pad_width = std::nullopt;
	}

	auto predicted = std::vector<std::int64_t>{};
	predicted.reserve(config.max_terms_ahead);
	auto continuation = std::string{};
	auto current_val = last.value;
	auto current_diff = matched->step;
	auto const initial_sep = sep.substr(tail.size());
	for (auto term = std::size_t{0}; term < config.max_terms_ahead; ++term) {
		if (matched->degree == ProgressionDegree::Quadratic) {
			auto const nd = checked_add(current_diff, matched->second_diff);
			if (!nd || *nd == 0 || ((*nd > 0) != (matched->step > 0))) {
				break;
			}
			current_diff = *nd;
		}
		auto const next_val = checked_add(current_val, current_diff);
		if (!next_val) {
			break;
		}
		auto const formatted = format_term(*next_val, last.base, hex_style, last.prefix_style, pad_width);
		if (!formatted) {
			break;
		}
		continuation.append(term == 0 ? initial_sep : sep).append(*formatted);
		predicted.push_back(*next_val);
		current_val = *next_val;
	}
	if (predicted.empty() || continuation.empty()) {
		return std::optional<NumericProgression>{};
	}
	return NumericProgression{.degree = matched->degree, .base = last.base, .matched_terms = matched->matched_terms, .step = matched->step,
	                          .second_diff = matched->second_diff, .separator = std::string{sep},
	                          .continuation_text = std::move(continuation), .predicted_values = std::move(predicted)};
}

/** Decodes trailing `recent_tokens`, detects an active numeric progression, and encodes up to `max_tokens` drafts. */
export [[nodiscard]] auto propose_numeric(tokenizer::Tokenizer const& tokenizer, std::span<Token const> recent_tokens, NumericConfig config,
                                          std::size_t max_tokens) -> core::Result<std::optional<NumericProposal>, NumericError> {
	if (auto const valid = validate_numeric_config(config); !valid) {
		return std::unexpected(valid.error());
	}
	if (recent_tokens.empty() || max_tokens == 0) {
		return std::optional<NumericProposal>{};
	}
	auto const decoded = tokenizer.decode(recent_tokens.last(std::min(recent_tokens.size(), config.lookback_tokens)));
	if (!decoded) {
		return std::unexpected(NumericError{.fault = NumericFault::DecodeFailed});
	}
	auto detected = detect_progression(*decoded, config);
	if (!detected || !*detected) {
		return detected ? core::Result<std::optional<NumericProposal>, NumericError>{std::nullopt} : std::unexpected(detected.error());
	}
	auto& prog = detected->value();
	auto encoded = encode_utf8_tokens(tokenizer, prog.continuation_text);
	if (!encoded) {
		return std::unexpected(NumericError{.fault = NumericFault::EncodeFailed});
	}
	encoded->resize(std::min({encoded->size(), max_tokens, max_wide_draft_tokens}));
	return encoded->empty()
	           ? std::optional<NumericProposal>{}
	           : std::optional{NumericProposal{.tokens = std::move(*encoded), .degree = prog.degree,
	                                           .matched_terms = prog.matched_terms, .continuation_text = std::move(prog.continuation_text)}};
}

}
