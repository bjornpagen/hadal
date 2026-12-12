// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:literals;

import std;
import engine.core;
import engine.json;
import engine.regex;
import :error;

namespace engine::grammar {

inline constexpr json::Bounds schema_reading{
    .document_bytes = request_bounds.schema_bytes,
    .depth = request_bounds.schema_depth * 2,
    .string_bytes = request_bounds.schema_bytes,
    .members = request_bounds.properties,
    .number_chars = 128,
};
static_assert(json::Enforceable<schema_reading>);
using SchemaReader = json::Reader<schema_reading>;

template<json::NumberPolicy N>
[[nodiscard]] auto read_document(std::string_view text, std::string_view at, N const& numbers) -> Result<json::DomValue> {
	if (text.size() > request_bounds.schema_bytes) { return refuse(Refusal::SchemaTooLarge, std::string{at}); }
	return SchemaReader::make()
	    .and_then([text, &numbers](SchemaReader reader) { return json::parse_dom(reader, text, numbers); })
	    .transform_error([at](json::ReadError const& e) { return refuse_json(e, std::string{at}).error(); });
}

/** Bounds on JSON number spellings so every generated literal is a finite double within reader number limits. */
export inline constexpr std::uint32_t max_integer_digits = 20;
export inline constexpr std::uint32_t max_fraction_digits = 20;
export inline constexpr std::uint32_t max_exponent_digits = 2;

struct Decimal {
	bool negative;
	std::string digits;
	std::int64_t exponent;
	[[nodiscard]] auto operator==(Decimal const&) const -> bool = default;
};
struct Split { std::string whole; std::string fraction; };
struct Integer { bool negative; std::string magnitude; };
enum class Round : std::uint8_t { Up, Down };
enum class RealFault : std::uint8_t { Precision, Empty };
inline constexpr std::uint32_t strict_number_chars = 16;

export struct Bound { std::string literal; bool exclusive; };

[[nodiscard]] auto read_decimal(std::string_view literal) -> std::optional<Decimal> {
	auto out = Decimal{.negative = false, .digits = {}, .exponent = 0};
	auto at = std::size_t{0};
	if (literal.starts_with('-')) { out.negative = true; ++at; }
	for (auto point = false; at < literal.size(); ++at) {
		if (core::ascii_digit(literal[at])) { out.digits.push_back(literal[at]); out.exponent -= point ? 1 : 0; }
		else if (literal[at] == '.' && !point) { point = true; }
		else { break; }
	}
	if (out.digits.empty()) { return std::nullopt; }
	if (at < literal.size()) {
		if (literal[at] != 'e' && literal[at] != 'E') { return std::nullopt; }
		++at;
		auto sign = std::int64_t{1};
		if (at < literal.size() && (literal[at] == '+' || literal[at] == '-')) { sign = literal[at++] == '-' ? -1 : 1; }
		auto const begin = at;
		auto magnitude = std::int64_t{0};
		while (at < literal.size() && core::ascii_digit(literal[at])) {
			magnitude = std::min<std::int64_t>((magnitude * 10) + (literal[at++] - '0'), 100000);
		}
		if (at == begin || at != literal.size()) { return std::nullopt; }
		out.exponent += sign * magnitude;
	}
	out.digits.erase(0, out.digits.find_first_not_of('0'));
	while (!out.digits.empty() && out.digits.back() == '0') { out.digits.pop_back(); ++out.exponent; }
	if (out.digits.empty()) { out.negative = false; out.exponent = 0; }
	return out;
}

[[nodiscard]] auto split(Decimal const& value) -> std::optional<Split> {
	// Beyond the last writable decimal place only a nonzero remainder matters for rounding.
	auto const whole_len = std::max(-std::int64_t{max_fraction_digits}, core::narrow<std::int64_t>(value.digits.size()) + value.exponent);
	if (whole_len > std::int64_t{max_integer_digits} + 1) { return std::nullopt; }
	if (whole_len <= 0) { return Split{.whole = "0", .fraction = std::string(core::narrow<std::size_t>(-whole_len), '0') + value.digits}; }
	if (value.exponent >= 0) { return Split{.whole = value.digits + std::string(core::narrow<std::size_t>(value.exponent), '0'), .fraction = {}}; }
	auto const cut = core::narrow<std::size_t>(whole_len);
	return Split{.whole = value.digits.substr(0, cut), .fraction = value.digits.substr(cut)};
}

[[nodiscard]] auto byte_of(regex::Store& store, char ch) -> regex::Expr { return store.byte(std::bit_cast<std::uint8_t>(ch)); }
[[nodiscard]] auto digit(regex::Store& store, char lo, char hi) -> regex::Expr {
	return store.bytes(regex::ByteSet::range(std::bit_cast<std::uint8_t>(lo), std::bit_cast<std::uint8_t>(hi)));
}
[[nodiscard]] auto digits(regex::Store& store, std::uint32_t min, std::uint32_t max) -> regex::Expr { return store.repeat(digit(store, '0', '9'), min, max); }

[[nodiscard]] auto one_of_bytes(regex::Store& store, std::string_view chars) -> regex::Expr {
	auto set = regex::ByteSet::none();
	for (auto const c : chars) { set.add(std::bit_cast<std::uint8_t>(c)); }
	return store.bytes(set);
}

[[nodiscard]] auto same_length(regex::Store& store, std::string_view low, std::string_view high) -> regex::Expr {
	if (low.empty()) { return regex::empty; }
	if (low.front() == high.front()) { return store.concat(byte_of(store, low.front()), same_length(store, low.substr(1), high.substr(1))); }
	auto const rest = core::narrow<std::uint32_t>(low.size() - 1);
	if (low.substr(1).find_first_not_of('0') == std::string_view::npos && high.substr(1).find_first_not_of('9') == std::string_view::npos) {
		return store.concat(digit(store, low.front(), high.front()), digits(store, rest, rest));
	}
	auto choices = std::vector<regex::Expr>{
	    store.concat(byte_of(store, low.front()), same_length(store, low.substr(1), std::string(rest, '9'))),
	    store.concat(byte_of(store, high.front()), same_length(store, std::string(rest, '0'), high.substr(1))),
	};
	if (high.front() - low.front() > 1) {
		choices.push_back(store.concat(digit(store, static_cast<char>(low.front() + 1), static_cast<char>(high.front() - 1)), digits(store, rest, rest)));
	}
	return store.any_of(choices);
}

[[nodiscard]] auto natural_range(regex::Store& store, std::string const& low, std::string const& high) -> regex::Expr {
	auto choices = std::vector<regex::Expr>{};
	for (auto len = low.size(); len <= high.size(); ++len) {
		auto const from = len == low.size() ? low : (len == 1 ? std::string{"0"} : "1" + std::string(len - 1, '0'));
		choices.push_back(same_length(store, from, len == high.size() ? high : std::string(len, '9')));
	}
	return store.any_of(choices);
}

[[nodiscard]] auto increment(std::string value) -> std::string {
	for (auto& c : value | std::views::reverse) {
		if (c != '9') { ++c; return value; }
		c = '0';
	}
	return "1" + value;
}

[[nodiscard]] auto decrement(std::string value) -> std::string {
	for (auto& c : value | std::views::reverse) {
		if (c != '0') { --c; break; }
		c = '9';
	}
	auto const first = value.find_first_not_of('0');
	return first == std::string::npos ? std::string{"0"} : value.substr(first);
}

[[nodiscard]] auto less(Integer const& a, Integer const& b) -> bool {
	auto const mag = [](std::string const& x, std::string const& y) { return x.size() != y.size() ? x.size() < y.size() : x < y; };
	return a.negative != b.negative ? a.negative : (a.negative ? mag(b.magnitude, a.magnitude) : mag(a.magnitude, b.magnitude));
}

[[nodiscard]] auto widest() -> std::string { auto out = std::string(max_integer_digits, '9'); return out; }

[[nodiscard]] auto integer_endpoint(std::optional<Bound> const& bound, Round side) -> std::optional<Integer> {
	auto const up = side == Round::Up;
	if (!bound) { return Integer{.negative = up, .magnitude = widest()}; }
	auto const decimal = read_decimal(bound->literal).value();
	auto const parts = split(decimal);
	if (!parts) { return decimal.negative != up ? std::nullopt : std::optional{Integer{.negative = up, .magnitude = widest()}}; }
	auto const fractional = !parts->fraction.empty();
	auto mag = (fractional && (up != decimal.negative)) ? increment(parts->whole) : parts->whole;
	auto out = Integer{.negative = mag == "0" ? false : decimal.negative, .magnitude = std::move(mag)};
	if (bound->exclusive && !fractional) {
		out = up ? (out.negative ? Integer{.negative = out.magnitude != "1", .magnitude = decrement(out.magnitude)}
		                         : Integer{.negative = false, .magnitude = increment(out.magnitude)})
		         : (!out.negative && out.magnitude != "0" ? Integer{.negative = false, .magnitude = decrement(out.magnitude)}
		                                                  : Integer{.negative = true, .magnitude = increment(out.magnitude)});
	}
	if (out.magnitude.size() > max_integer_digits) {
		if (out.negative != up) { return std::nullopt; }
		out.magnitude = widest();
	}
	return out;
}

[[nodiscard]] auto integer_range(regex::Store& store, std::optional<Bound> const& minimum, std::optional<Bound> const& maximum)
    -> std::optional<regex::Expr> {
	auto const low = integer_endpoint(minimum, Round::Up);
	auto const high = integer_endpoint(maximum, Round::Down);
	if (!low || !high || less(*high, *low)) { return std::nullopt; }
	auto choices = std::vector<regex::Expr>{};
	if (!high->negative) { choices.push_back(natural_range(store, low->negative ? std::string{"0"} : low->magnitude, high->magnitude)); }
	if (low->negative) { choices.push_back(store.concat(byte_of(store, '-'), natural_range(store, high->negative ? high->magnitude : std::string{"1"}, low->magnitude))); }
	return store.any_of(choices);
}

[[nodiscard]] auto fraction_at_least(regex::Store& store, std::string_view f, std::uint32_t budget) -> regex::Expr {
	if (f.empty()) { return digits(store, 0, budget); }
	if (budget == 0) { return regex::nothing; }
	auto choices = std::vector<regex::Expr>{store.concat(byte_of(store, f.front()), fraction_at_least(store, f.substr(1), budget - 1))};
	if (f.front() < '9') { choices.push_back(store.concat(digit(store, static_cast<char>(f.front() + 1), '9'), digits(store, 0, budget - 1))); }
	return store.any_of(choices);
}

[[nodiscard]] auto fraction_at_most(regex::Store& store, std::string_view f, std::uint32_t budget) -> regex::Expr {
	if (f.empty()) { return store.repeat(byte_of(store, '0'), 0, budget); }
	if (budget == 0) { return regex::empty; }
	auto choices = std::vector<regex::Expr>{regex::empty, store.concat(byte_of(store, f.front()), fraction_at_most(store, f.substr(1), budget - 1))};
	if (f.front() > '0') { choices.push_back(store.concat(digit(store, '0', static_cast<char>(f.front() - 1)), digits(store, 0, budget - 1))); }
	return store.any_of(choices);
}

[[nodiscard]] auto magnitude(regex::Store& store, regex::Expr whole, regex::Expr frac) -> regex::Expr {
	return store.concat(whole, store.either(store.both(frac, regex::empty), store.concat(byte_of(store, '.'), store.both(frac, digits(store, 1, max_fraction_digits)))));
}

[[nodiscard]] auto magnitudes(regex::Store& store, Split const& bound, Round side) -> regex::Expr {
	auto const any_frac = digits(store, 0, max_fraction_digits);
	auto const whole = store.literal(bound.whole);
	if (side == Round::Up) {
		return store.either(magnitude(store, natural_range(store, increment(bound.whole), widest()), any_frac),
		                    magnitude(store, whole, fraction_at_least(store, bound.fraction, max_fraction_digits)));
	}
	auto const below = bound.whole == "0" ? regex::nothing : magnitude(store, natural_range(store, "0", decrement(bound.whole)), any_frac);
	return store.either(below, magnitude(store, whole, fraction_at_most(store, bound.fraction, max_fraction_digits)));
}

[[nodiscard]] auto any_magnitude(regex::Store& store) -> regex::Expr {
	return magnitude(store, natural_range(store, "0", widest()), digits(store, 0, max_fraction_digits));
}

[[nodiscard]] auto zero_magnitude(regex::Store& store) -> regex::Expr {
	return store.concat(byte_of(store, '0'), store.optional(store.concat(byte_of(store, '.'), store.repeat(byte_of(store, '0'), 1, max_fraction_digits))));
}

[[nodiscard]] auto any_number(regex::Store& store) -> regex::Expr {
	auto const exp = store.optional(store.sequence(std::array{one_of_bytes(store, "Ee"), store.optional(one_of_bytes(store, "+-")), digits(store, 1, max_exponent_digits)}));
	auto const all = any_magnitude(store);
	return store.either(store.concat(all, exp), store.sequence(std::array{byte_of(store, '-'), store.both(all, store.complement(zero_magnitude(store))), exp}));
}

[[nodiscard]] auto equal_magnitude(regex::Store& store, Split const& value) -> regex::Expr {
	auto const zeros = store.repeat(byte_of(store, '0'), 0, max_fraction_digits);
	return value.fraction.empty()
	           ? store.concat(store.literal(value.whole), store.optional(store.sequence(std::array{byte_of(store, '.'), byte_of(store, '0'), zeros})))
	           : store.sequence(std::array{store.literal(value.whole), byte_of(store, '.'), store.literal(value.fraction), zeros});
}

[[nodiscard]] auto real_range(regex::Store& store, std::optional<Bound> const& minimum, std::optional<Bound> const& maximum)
    -> std::expected<regex::Expr, RealFault> {
	auto const all = any_magnitude(store);
	auto const zero = zero_magnitude(store);
	auto const neg = [&](regex::Expr expr) { return store.concat(byte_of(store, '-'), store.both(expr, store.complement(zero))); };
	auto numbers = store.either(all, neg(all));
	auto exclusive = false;
	for (auto const& [bound, side] : {std::pair{minimum, Round::Up}, std::pair{maximum, Round::Down}}) {
		if (!bound) { continue; }
		auto const decimal = read_decimal(bound->literal).value();
		auto const parts = split(decimal);
		if (!parts) {
			if ((side == Round::Up) == decimal.negative) { continue; }
			return std::unexpected(RealFault::Empty);
		}
		auto within = decimal.digits.empty() ? (side == Round::Up ? all : store.either(store.both(all, zero), neg(all)))
		              : !decimal.negative    ? (side == Round::Up ? magnitudes(store, *parts, Round::Up) : store.either(magnitudes(store, *parts, Round::Down), neg(all)))
		                                     : (side == Round::Up ? store.either(all, neg(magnitudes(store, *parts, Round::Down))) : neg(magnitudes(store, *parts, Round::Up)));
		if (bound->exclusive) {
			if (decimal.digits.size() > 15) { return std::unexpected(RealFault::Precision); }
			exclusive = true;
			auto const same = equal_magnitude(store, *parts);
			within = store.both(within, store.complement(decimal.negative ? store.concat(byte_of(store, '-'), same) : same));
		}
		numbers = store.both(numbers, within);
	}
	if (exclusive) {
		numbers = store.both(numbers, store.concat(store.optional(byte_of(store, '-')), store.repeat(one_of_bytes(store, "0123456789."), 1, strict_number_chars)));
	}
	return numbers;
}

/** Bounded JSON whitespace (compact, Python-spaced, or up to 48-col indent) so models cannot loop on spaces. */
export inline constexpr std::string_view json_whitespace = R"((?:\x20|\n[\x20\t]{0,48})?)";

[[nodiscard]] auto regex_of(regex::Store& store, std::string_view text) -> regex::Expr {
	auto const parsed = regex::parse(store, text, regex::Matching::Whole);
	core::invariant(parsed.has_value());
	return *parsed;
}

[[nodiscard]] auto punctuation(regex::Store& store, std::string_view before, std::string_view text, std::string_view after) -> regex::Expr {
	auto const space = regex_of(store, json_whitespace);
	return store.sequence(std::array{before.empty() ? regex::empty : space, store.literal(text), after.empty() ? regex::empty : space});
}

[[nodiscard]] auto plain_characters() -> regex::CharClass {
	return regex::CharClass::all().minus(regex::CharClass::of(std::to_array<regex::Range>({
	    {.low = 0, .high = 0x1f}, {.low = '"', .high = '"'}, {.low = '\\', .high = '\\'},
	})));
}

[[nodiscard]] auto json_strings(regex::Store& store, std::uint32_t min, std::uint32_t max) -> regex::Expr {
	auto const unit = store.any_of(std::array{
	    regex::characters(store, plain_characters()),
	    store.concat(byte_of(store, '\\'), regex_of(store, R"(["\\/bfnrt])")),
	    store.concat(store.literal("\\u"), regex_of(store, "00[01][0-9a-fA-F]")),
	});
	return store.sequence(std::array{byte_of(store, '"'), store.repeat(unit, min, max), byte_of(store, '"')});
}

[[nodiscard]] auto any_json_string(regex::Store& store) -> regex::Expr { return json_strings(store, 0, regex::unbounded); }

[[nodiscard]] auto plain_json_string(regex::Store& store, regex::Expr values) -> regex::Expr {
	return store.sequence(std::array{byte_of(store, '"'), store.both(values, store.repeat(regex::characters(store, plain_characters()), 0, regex::unbounded)), byte_of(store, '"')});
}

[[nodiscard]] auto avoiding(regex::Store& store, regex::Expr forbidden) -> regex::Expr {
	return store.complement(store.sequence(std::array{regex::everything, forbidden, regex::everything}));
}

[[nodiscard]] auto any_literal(regex::Store& store, std::span<std::string_view const> words) -> regex::Expr {
	auto choices = std::vector<regex::Expr>{};
	choices.reserve(words.size());
	for (auto const word : words) { choices.push_back(store.literal(word)); }
	return store.any_of(choices);
}

export enum class Format : std::uint8_t { Date, Time, DateTime, Uuid, Ipv4, Email, Hostname };

inline constexpr auto format_names = core::EnumMap<Format, 7>{{{
    {"date", Format::Date}, {"time", Format::Time}, {"date-time", Format::DateTime}, {"uuid", Format::Uuid},
    {"ipv4", Format::Ipv4}, {"email", Format::Email}, {"hostname", Format::Hostname},
}}};
static_assert(format_names.valid_unique());

[[nodiscard]] constexpr auto format_named(std::string_view name) -> std::optional<Format> { return format_names.parse(name); }

inline constexpr std::string_view date_pattern =
    "(?:[0-9]{4}-(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])"
    "|[0-9]{4}-(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)"
    "|[0-9]{4}-02-(?:0[1-9]|1[0-9]|2[0-8])"
    "|(?:[0-9]{2}(?:0[48]|[2468][048]|[13579][26])|(?:[02468][048]|[13579][26])00)-02-29)";
inline constexpr std::string_view time_pattern =
    "(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](?:\\.[0-9]{1,9})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])";
inline constexpr std::string_view label_pattern = "[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?";

[[nodiscard]] auto format_language(regex::Store& store, Format format) -> regex::Expr {
	auto const label = std::string{label_pattern};
	switch (format) {
	case Format::Date: return regex_of(store, date_pattern);
	case Format::Time: return regex_of(store, time_pattern);
	case Format::DateTime: return regex_of(store, std::string{date_pattern} + "T" + std::string{time_pattern});
	case Format::Uuid: return regex_of(store, "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}");
	case Format::Ipv4: return regex_of(store, "(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])");
	case Format::Email: {
		auto const atom = std::string{"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+"};
		auto const local = store.both(regex_of(store, atom + "(?:\\." + atom + ")*"), regex_of(store, "[^@]{1,64}"));
		return store.sequence(std::array{local, byte_of(store, '@'), regex_of(store, label + "(?:\\." + label + "){1,2}")});
	}
	case Format::Hostname: return regex_of(store, label + "(?:\\." + label + "){0,2}");
	}
	std::unreachable();
}

}
