// SPDX-License-Identifier: AGPL-3.0-only
export module engine.chat:dumps;

import std;
import engine.core;
import engine.json;

namespace engine::chat {

/** Front UTF-8 scalar of non-empty text, or nullopt if truncated; invalid bytes map to U+FFFD so scanning stays total. */
[[nodiscard]] constexpr auto front(std::string_view text) -> std::optional<core::utf8::Scalar> {
	return core::match(
	    core::utf8::step(text),
	    [](core::utf8::Scalar scalar) -> std::optional<core::utf8::Scalar> { return scalar; },
	    [](core::utf8::Invalid invalid) -> std::optional<core::utf8::Scalar> { return core::utf8::Scalar{.value = 0xfffd, .length = invalid.length}; },
	    [](core::utf8::Incomplete) -> std::optional<core::utf8::Scalar> { return std::nullopt; });
}

/** Python's `str.isspace`: what `str.strip` and the chat template's `trim` remove. */
[[nodiscard]] constexpr auto python_space(char32_t c) -> bool {
	return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
	       (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

/** Text without leading or trailing Python whitespace, matching `str.strip`. */
[[nodiscard]] constexpr auto strip(std::string_view text) -> std::string_view {
	while (!text.empty()) {
		if (auto const first = front(text); first && python_space(first->value)) {
			text.remove_prefix(first->length);
		} else {
			break;
		}
	}
	while (!text.empty()) {
		auto start = text.size() - 1;
		while (start > 0 && text.size() - start < 4 && (std::bit_cast<std::uint8_t>(text[start]) & 0xc0U) == 0x80U) {
			--start;
		}
		if (auto const last = front(text.substr(start)); last && start + last->length == text.size() && python_space(last->value)) {
			text.remove_suffix(last->length);
		} else {
			break;
		}
	}
	return text;
}

/** A finite double as Python's `repr` writes it: shortest round-trip digits, fixed for 1e-4 <= |x| < 1e16. */
[[nodiscard]] auto python_float(double value) -> std::string {
	core::invariant(std::isfinite(value));
	if (value == 0.0) {
		return std::signbit(value) ? "-0.0" : "0.0";
	}
	auto buffer = std::array<char, 32>{};
	auto const written = std::to_chars(buffer.data(), std::to_address(buffer.end()), value, std::chars_format::scientific);
	core::invariant(!std::make_error_code(written.ec));
	auto const text = std::string_view{buffer.data(), written.ptr};
	auto const negative = text.starts_with('-');
	auto const body = text.substr(negative ? 1 : 0);
	auto const e = body.find('e');
	auto digits = std::string{};
	std::ranges::copy_if(body.substr(0, e), std::back_inserter(digits), [](char c) { return c != '.'; });
	auto const exp_text = body.substr(e + (body[e + 1] == '+' ? 2 : 1));
	auto exponent = 0;
	auto const read = std::from_chars(exp_text.data(), std::to_address(exp_text.end()), exponent);
	core::invariant(!std::make_error_code(read.ec));
	auto const point = exponent + 1;
	auto const count = core::narrow<int>(digits.size());
	auto out = std::string{negative ? "-" : ""};
	if (point > -4 && point <= 16) {
		if (point <= 0) {
			return out.append("0.").append(core::narrow<std::size_t>(-point), '0').append(digits);
		}
		if (point >= count) {
			return out.append(digits).append(core::narrow<std::size_t>(point - count), '0').append(".0");
		}
		return out.append(digits, 0, core::narrow<std::size_t>(point)).append(".").append(digits, core::narrow<std::size_t>(point));
	}
	out.push_back(digits.front());
	if (count > 1) {
		out.append(".").append(digits, 1);
	}
	std::format_to(std::back_inserter(out), "e{}{:02}", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
	return out;
}

/** Whether an out-of-range decimal literal overflows to infinity rather than underflowing to zero. */
[[nodiscard]] auto overflows(std::string_view decimal) -> bool {
	auto const e = decimal.find_first_of("eE");
	auto const mantissa = decimal.substr(0, e);
	auto const point = std::min(mantissa.find('.'), mantissa.size());
	auto const first = mantissa.find_first_of("123456789");
	core::invariant(first != std::string_view::npos);
	if (e == std::string_view::npos) { return first < point; }
	auto exp_text = decimal.substr(e + 1);
	auto const negative = exp_text.starts_with('-');
	if (negative || exp_text.starts_with('+')) { exp_text.remove_prefix(1); }
	auto magnitude = std::size_t{0};
	if (std::from_chars(exp_text.data(), std::to_address(exp_text.end()), magnitude).ec == std::errc::result_out_of_range) {
		return !negative;
	}
	// Comparing distances avoids adding the exponent to a possibly out-of-range signed position.
	return first < point ? (!negative || magnitude < point - first) : (!negative && magnitude >= first - point);
}

enum class DecimalStyle : std::uint8_t { Json, Python };

/** Validates a decimal literal: `Json` requires strict RFC 8259 grammar; `Python` allows unsigned `.5`/`5.` floats. */
[[nodiscard]] auto valid_decimal(std::string_view text, DecimalStyle style) -> bool {
	auto at = std::size_t{0};
	auto const digits = [&] {
		auto const begin = at;
		while (at < text.size() && core::ascii_digit(text[at])) {
			++at;
		}
		return at - begin;
	};
	if (style == DecimalStyle::Json && at < text.size() && text[at] == '-') {
		++at;
	}
	auto const whole_begin = at;
	auto const whole = digits();
	if (style == DecimalStyle::Json && (whole == 0 || (whole > 1 && text[whole_begin] == '0'))) {
		return false;
	}
	auto frac = std::size_t{0};
	if (at < text.size() && text[at] == '.') {
		++at;
		frac = digits();
		if (style == DecimalStyle::Json && frac == 0) {
			return false;
		}
	}
	if (whole + frac == 0) {
		return false;
	}
	if (at < text.size() && (text[at] == 'e' || text[at] == 'E')) {
		++at;
		if (at < text.size() && (text[at] == '+' || text[at] == '-')) {
			++at;
		}
		if (digits() == 0) {
			return false;
		}
	}
	return at == text.size();
}

/** Python's `json.dumps(json.loads(literal))` for a JSON number; refuses values overflowing double to Infinity. */
[[nodiscard]] auto python_number(std::string_view literal) -> std::optional<std::string> {
	if (!valid_decimal(literal, DecimalStyle::Json)) {
		return std::nullopt;
	}
	if (literal.find_first_of(".eE") == std::string_view::npos) {
		return literal == "-0" ? std::string{"0"} : std::string{literal};
	}
	auto value = 0.0;
	auto const read = std::from_chars(literal.data(), std::to_address(literal.end()), value);
	if (read.ec == std::errc::result_out_of_range) {
		return overflows(literal) ? std::nullopt : std::optional<std::string>{literal.starts_with('-') ? "-0.0" : "0.0"};
	}
	core::invariant(!std::make_error_code(read.ec) && read.ptr == std::to_address(literal.end()));
	return python_float(value);
}

struct PythonNumber {
	[[nodiscard]] auto operator()(std::string_view literal, std::size_t max_chars) const -> core::Result<std::string, json::ParseError> {
		if (literal.size() > max_chars) {
			return std::unexpected(json::ParseError{.fault = json::ParseFault::NumberTooLong});
		}
		if (auto text = python_number(literal)) {
			return std::move(*text);
		}
		return std::unexpected(json::ParseError{.fault = json::ParseFault::InvalidNumber});
	}
};
static_assert(json::NumberPolicy<PythonNumber>);

template<json::Bounds B>
    requires json::Enforceable<B>
[[nodiscard]] auto load(json::Reader<B>& reader, std::string_view text) -> core::Result<json::DomValue, json::ReadError> {
	return json::parse_dom(reader, text, PythonNumber{});
}

auto dump(std::string& out, json::DomValue const& value) -> void { json::write_dom(out, value, json::DomFormat::Spaced); }
[[nodiscard]] auto dumps(json::DomValue const& value) -> std::string { return json::encode_dom(value, json::DomFormat::Spaced); }

[[nodiscard]] auto truthy(json::DomValue const& value) -> bool {
	return core::match(
	    value.held,
	    [](json::DomNull) { return false; },
	    [](std::same_as<bool> auto flag) { return flag; },
	    [](json::DomNumber const& n) { return n.text != "0" && n.text != "0.0" && n.text != "-0.0"; },
	    [](std::string const& s) { return !s.empty(); },
	    [](json::DomArray const& a) { return !a.empty(); },
	    [](json::DomObject const& o) { return !o.members.empty(); });
}

}
