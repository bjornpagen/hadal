// SPDX-License-Identifier: AGPL-3.0-only
export module engine.regex:syntax;

import std;
import engine.core;
import :expr;
import :utf8;

namespace engine::regex {

/** Why a regular expression was refused: a malformed one, or a feature the engine does not implement exactly. */
export enum class Fault : std::uint8_t {
	UnexpectedEnd,
	UnbalancedGroup,
	NothingToRepeat,
	BadRepetition,
	RepetitionTooLarge,
	BadEscape,
	BadClass,
	BadCharacter,
	TooDeep,
	TooLarge,
	Lookaround,
	LazyQuantifier,
	Anchor,
	WordBoundary,
	Backreference,
	UnicodeProperty,
	/** A character past ascii under case-insensitivity: the engine folds ascii letters only, so it refuses the rest. */
	UnicodeCase,
	/** Class set syntax (`[[...]]`, `[:alpha:]`, `&&`, `--`, `~~`) or a class starting with `]`. */
	ClassSyntax,
	/** A group flag other than `i`, `s`, `m`, `u`, `R`, or group syntax other than `(?:`, `(?P<n>`, `(?<n>`. */
	GroupSyntax,
};

export struct [[nodiscard]] RegexError {
	Fault fault;
	/** Byte offset into the regex text where the fault was found. */
	std::size_t offset;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case Fault::UnexpectedEnd:
		case Fault::UnbalancedGroup:
		case Fault::NothingToRepeat:
		case Fault::BadRepetition:
		case Fault::RepetitionTooLarge:
		case Fault::BadEscape:
		case Fault::BadClass:
		case Fault::BadCharacter:
		case Fault::TooDeep:
		case Fault::TooLarge:
		case Fault::Lookaround:
		case Fault::LazyQuantifier:
		case Fault::Anchor:
		case Fault::WordBoundary:
		case Fault::Backreference:
		case Fault::UnicodeProperty:
		case Fault::UnicodeCase:
		case Fault::ClassSyntax:
		case Fault::GroupSyntax:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(RegexError const&) const -> bool = default;
};

export inline constexpr std::uint32_t max_repetition = 100'000;
export inline constexpr std::size_t max_nesting = 128;

/** Whole-text matching (Lark/tools) vs substring search with optional outer `^`/`$` anchors (JSON Schema `pattern`). */
export enum class Matching : std::uint8_t { Whole, Search };

enum class Case : std::uint8_t { Sensitive, Insensitive };
enum class Dot : std::uint8_t { Line, Any };
enum class Polarity : std::uint8_t { Enable, Disable };

struct Flags {
	Case letters;
	Dot dot;
};

inline constexpr auto digit_ranges = std::to_array<Range>({{.low = '0', .high = '9'}});
inline constexpr auto word_ranges =
    std::to_array<Range>({{.low = '0', .high = '9'}, {.low = 'A', .high = 'Z'}, {.low = '_', .high = '_'}, {.low = 'a', .high = 'z'}});
inline constexpr auto line_breaks = std::to_array<Range>({{.low = '\n', .high = '\n'}, {.low = '\r', .high = '\r'}, {.low = 0x2028, .high = 0x2029}});
// First 9 ranges are whitespace in both Rust regex and ECMA-262 (`\s`); the trailing two exist in only one dialect (`\S` excludes all 11).
inline constexpr auto all_space_ranges = std::to_array<Range>({
    {.low = 0x09, .high = 0x0d},     {.low = 0x20, .high = 0x20},     {.low = 0xa0, .high = 0xa0},     {.low = 0x1680, .high = 0x1680},
    {.low = 0x2000, .high = 0x200a}, {.low = 0x2028, .high = 0x2029}, {.low = 0x202f, .high = 0x202f}, {.low = 0x205f, .high = 0x205f},
    {.low = 0x3000, .high = 0x3000}, {.low = 0x85, .high = 0x85},     {.low = 0xfeff, .high = 0xfeff},
});

struct ClassSpec {
	std::span<Range const> ranges;
	/** When set, the escape denotes `universe \ ranges` instead of `ranges`. */
	std::optional<Range> universe;
};

inline constexpr auto class_escapes = std::to_array<std::pair<char, ClassSpec>>({
    {'d', {.ranges = digit_ranges, .universe = std::nullopt}},
    {'D', {.ranges = digit_ranges, .universe = Range{.low = 0, .high = 0x7f}}},
    {'w', {.ranges = word_ranges, .universe = std::nullopt}},
    {'W', {.ranges = word_ranges, .universe = Range{.low = 0, .high = 0x7f}}},
    {'s', {.ranges = std::span{all_space_ranges}.first(9), .universe = std::nullopt}},
    {'S', {.ranges = all_space_ranges, .universe = Range{.low = 0, .high = scalar_end - 1}}},
});
inline constexpr auto simple_escapes = std::to_array<std::pair<char, char32_t>>({
    {'n', '\n'}, {'t', '\t'}, {'r', '\r'}, {'f', '\f'}, {'v', '\v'}, {'a', '\a'},
});
inline constexpr auto hex_escapes = std::to_array<std::pair<char, std::size_t>>({{'x', 2}, {'u', 4}, {'U', 8}});
inline constexpr auto refused_escapes = std::to_array<std::pair<char, Fault>>({
    {'p', Fault::UnicodeProperty}, {'P', Fault::UnicodeProperty}, {'A', Fault::Anchor},
    {'z', Fault::Anchor},          {'Z', Fault::Anchor},          {'k', Fault::Backreference},
});
inline constexpr auto refused_atoms = std::to_array<std::pair<char, Fault>>({
    {'^', Fault::Anchor},          {'$', Fault::Anchor},          {'*', Fault::NothingToRepeat},
    {'+', Fault::NothingToRepeat}, {'?', Fault::NothingToRepeat}, {'{', Fault::BadRepetition},
});
inline constexpr auto short_quantifiers = std::to_array<std::pair<char, std::pair<std::uint64_t, std::uint64_t>>>({
    {'*', {0, unbounded}}, {'+', {1, unbounded}}, {'?', {0, 1}},
});
inline constexpr auto refused_quantifier_suffix = std::to_array<std::pair<char, Fault>>({
    {'?', Fault::LazyQuantifier}, {'+', Fault::BadRepetition}, {'*', Fault::NothingToRepeat}, {'{', Fault::NothingToRepeat},
});
inline constexpr auto lookaround_prefixes = std::to_array<std::string_view>({"?=", "?!", "?<=", "?<!"});

template<class T, std::size_t N>
[[nodiscard]] constexpr auto lookup(std::array<std::pair<char, T>, N> const& table, char code) -> std::optional<T> {
	for (auto const& [key, value] : table) {
		if (key == code) {
			return value;
		}
	}
	return std::nullopt;
}

/** The class with every ascii letter's other case added. */
[[nodiscard]] auto case_closed(CharClass const& set) -> CharClass {
	auto out = set;
	for (auto letter = char32_t{'a'}; letter <= 'z'; ++letter) {
		if (auto const upper = letter - 'a' + 'A'; set.contains(letter) || set.contains(upper)) {
			out.add({.low = letter, .high = letter});
			out.add({.low = upper, .high = upper});
		}
	}
	return out;
}

/** Every character of a text must be utf-8 for a literal to match it as written. */
export [[nodiscard]] auto valid_utf8(std::string_view text) -> bool {
	return core::utf8::valid(text);
}

struct Parsed {
	Expr expr;
	bool alternation;
};

template<class T>
using Parse = core::Result<T, RegexError>;

/**
 * Parses the common exact subset of Rust `regex` and ECMA-262, refusing dialect divergences and unimplemented features
 * by name. Where class escapes differ across dialects, each matches only characters both dialects agree on.
 */
class Reader {
public:
	Reader(Store& store, std::string_view text) : store_{store}, text_{text} {}

	[[nodiscard]] auto whole() -> Parse<Parsed> {
		auto parsed = alternation(Flags{.letters = Case::Sensitive, .dot = Dot::Line}, 0);
		if (!parsed) {
			return parsed;
		}
		if (at_ != text_.size()) {
			return fail(Fault::UnbalancedGroup);
		}
		return store_.full() ? Parse<Parsed>{fail(Fault::TooLarge)} : parsed;
	}

private:
	enum class Context : std::uint8_t { Outside, InClass };

	[[nodiscard]] auto fail(Fault fault) const -> std::unexpected<RegexError> {
		return std::unexpected(RegexError{.fault = fault, .offset = at_});
	}

	[[nodiscard]] auto peek() const -> std::optional<char> {
		return at_ < text_.size() ? std::optional{text_[at_]} : std::nullopt;
	}

	[[nodiscard]] auto rest() const -> std::string_view {
		return text_.substr(at_);
	}

	[[nodiscard]] static auto single_point(CharClass const& set) -> std::optional<char32_t> {
		auto const ranges = set.ranges();
		return ranges.size() == 1 && ranges.front().low == ranges.front().high ? std::optional{ranges.front().low} : std::nullopt;
	}

	[[nodiscard]] auto alternation(Flags flags, std::size_t depth) -> Parse<Parsed> {
		auto choices = std::vector<Expr>{};
		while (true) {
			auto branch = sequence(flags, depth);
			if (!branch) {
				return std::unexpected(branch.error());
			}
			choices.push_back(*branch);
			if (peek() != '|') {
				break;
			}
			++at_;
		}
		return Parsed{.expr = store_.any_of(choices), .alternation = choices.size() > 1};
	}

	[[nodiscard]] auto sequence(Flags& flags, std::size_t depth) -> Parse<Expr> {
		auto parts = std::vector<Expr>{};
		while (at_ < text_.size() && peek() != '|' && peek() != ')') {
			auto parsed = atom(flags, depth);
			if (!parsed) {
				return std::unexpected(parsed.error());
			}
			if (!*parsed) {
				// A flag group sets flags for the rest of the sequence and matches nothing itself.
				continue;
			}
			auto repeated = quantified(**parsed);
			if (!repeated) {
				return repeated;
			}
			parts.push_back(*repeated);
		}
		return store_.sequence(parts);
	}

	/** Reads one atom; empty for a flag group, which sets `flags` instead. */
	[[nodiscard]] auto atom(Flags& flags, std::size_t depth) -> Parse<std::optional<Expr>> {
		auto const c = peek().value_or('\0');
		if (auto const fault = lookup(refused_atoms, c)) {
			return fail(*fault);
		}
		if (c == '(') {
			return group(flags, depth);
		}
		if (c == '[') {
			++at_;
			return class_body(flags).transform([this](CharClass const& set) { return std::optional{characters(store_, set)}; });
		}
		if (c == '.') {
			++at_;
			return characters(store_, flags.dot == Dot::Any ? CharClass::all() : CharClass::all().minus(CharClass::of(line_breaks)));
		}
		return char_atom(Context::Outside).and_then([this, flags](CharClass set) -> Parse<std::optional<Expr>> {
			if (flags.letters == Case::Insensitive) {
				if (auto const point = single_point(set); point && *point >= 0x80) {
					return fail(Fault::UnicodeCase);
				}
				set = case_closed(set);
			}
			return characters(store_, set);
		});
	}

	[[nodiscard]] auto group(Flags& flags, std::size_t depth) -> Parse<std::optional<Expr>> {
		if (depth + 1 > max_nesting) {
			return fail(Fault::TooDeep);
		}
		++at_;
		auto inner = flags;
		if (peek() == '?') {
			auto const syntax = rest();
			if (std::ranges::any_of(lookaround_prefixes, [&](std::string_view prefix) { return syntax.starts_with(prefix); })) {
				return fail(Fault::Lookaround);
			}
			if (syntax.starts_with("?P<") || syntax.starts_with("?<")) {
				at_ += syntax.starts_with("?P<") ? 3 : 2;
				auto const close = rest().find('>');
				if (close == std::string_view::npos || close == 0) {
					return fail(Fault::GroupSyntax);
				}
				at_ += close + 1;
			} else {
				++at_;
				auto polarity = Polarity::Enable;
				for (auto c = peek();; c = peek()) {
					if (!c) {
						return fail(Fault::UnexpectedEnd);
					}
					++at_;
					if (*c == ':') {
						break;
					}
					if (*c == ')') {
						flags = inner;
						return std::nullopt;
					}
					if (*c == 'U') {
						return fail(Fault::LazyQuantifier);
					}
					if (*c == '-') {
						polarity = Polarity::Disable;
					} else if (*c == 'i') {
						inner.letters = polarity == Polarity::Disable ? Case::Sensitive : Case::Insensitive;
					} else if (*c == 's') {
						inner.dot = polarity == Polarity::Disable ? Dot::Line : Dot::Any;
					} else if (!std::string_view{"muR"}.contains(*c)) {
						// `m` affects only anchors (refused); `u` is already the semantics; `R` narrows `.` by `\r` (already excluded).
						return fail(Fault::GroupSyntax);
					}
				}
			}
		}
		auto body = alternation(inner, depth + 1);
		if (!body) {
			return std::unexpected(body.error());
		}
		if (peek() != ')') {
			return fail(Fault::UnbalancedGroup);
		}
		++at_;
		return body->expr;
	}

	[[nodiscard]] auto number() -> std::optional<std::uint64_t> {
		auto const begin = at_;
		auto value = std::uint64_t{0};
		while (at_ < text_.size() && core::ascii_digit(text_[at_])) {
			value = std::min((value * 10) + static_cast<std::uint64_t>(text_[at_] - '0'), std::uint64_t{max_repetition} + 1);
			++at_;
		}
		return at_ == begin ? std::nullopt : std::optional{value};
	}

	[[nodiscard]] auto quantified(Expr body) -> Parse<Expr> {
		auto bounds = peek().and_then([](char ch) { return lookup(short_quantifiers, ch); });
		if (bounds) {
			++at_;
		} else if (peek() == '{') {
			++at_;
			auto const low = number();
			if (!low) {
				return fail(Fault::BadRepetition);
			}
			auto max = *low;
			if (peek() == ',') {
				++at_;
				max = number().value_or(unbounded);
			}
			if (peek() != '}') {
				return fail(Fault::BadRepetition);
			}
			++at_;
			if (*low > max_repetition || (max != unbounded && max > max_repetition)) {
				return fail(Fault::RepetitionTooLarge);
			}
			if (*low > max) {
				return fail(Fault::BadRepetition);
			}
			bounds = std::pair{*low, max};
		} else {
			return body;
		}
		// Lazy (`?`), possessive (`+`), and stacked quantifiers (`*`, `{`) are all refused rather than guessed.
		if (auto const fault = peek().and_then([](char ch) { return lookup(refused_quantifier_suffix, ch); })) {
			return fail(*fault);
		}
		return store_.repeat(body, core::narrow<std::uint32_t>(bounds->first), core::narrow<std::uint32_t>(bounds->second));
	}

	[[nodiscard]] auto hex_scalar(std::size_t width) -> Parse<char32_t> {
		auto const braced = peek() == '{';
		auto const body = braced ? rest().substr(1) : rest();
		auto const len = braced ? body.find('}') : width;
		auto const value = len != std::string_view::npos && body.size() >= len ? core::parse_hex<std::uint32_t>(body.substr(0, len)) : std::nullopt;
		if (!value) {
			return fail(Fault::BadEscape);
		}
		at_ += len + (braced ? std::size_t{2} : std::size_t{0});
		auto const point = char32_t{*value};
		return core::utf8::is_scalar(point) ? Parse<char32_t>{point} : fail(Fault::BadCharacter);
	}

	/** Reads an escape after its backslash: the class of characters it stands for. */
	[[nodiscard]] auto escape(Context context) -> Parse<CharClass> {
		++at_;
		auto const c = peek();
		if (!c) {
			return fail(Fault::UnexpectedEnd);
		}
		++at_;
		if (auto const point = lookup(simple_escapes, *c)) {
			return CharClass::single(*point);
		}
		if (auto const width = lookup(hex_escapes, *c)) {
			return hex_scalar(*width).transform(CharClass::single);
		}
		if (auto const fault = lookup(refused_escapes, *c)) {
			return fail(*fault);
		}
		if (auto const spec = lookup(class_escapes, *c)) {
			auto const base = CharClass::of(spec->ranges);
			return spec->universe ? CharClass::of(std::array{*spec->universe}).minus(base) : base;
		}
		if (*c == 'b' || *c == 'B') {
			return fail(context == Context::InClass ? Fault::BadEscape : Fault::WordBoundary);
		}
		if (core::ascii_digit(*c)) {
			return fail(Fault::Backreference);
		}
		// Both dialects read an escaped ascii punctuation character as itself.
		if (std::string_view{"\\.+*?()|[]{}^$#&-~/\"'<>!@%,:;=_`"}.contains(*c)) {
			return CharClass::single(char32_t{static_cast<unsigned char>(*c)});
		}
		return fail(Fault::BadEscape);
	}

	/** One character or escape atom, decoding UTF-8 at the boundary. */
	[[nodiscard]] auto char_atom(Context context) -> Parse<CharClass> {
		if (peek() == '\\') {
			return escape(context);
		}
		if (at_ >= text_.size()) {
			return fail(Fault::UnexpectedEnd);
		}
		auto const next = core::utf8::step(rest());
		auto const scalar = core::alternative<core::utf8::Scalar>(next);
		if (!scalar) {
			return fail(Fault::BadCharacter);
		}
		at_ += scalar->length;
		return CharClass::single(scalar->value);
	}

	/** Reads a class after its `[`, through its `]`. */
	[[nodiscard]] auto class_body(Flags flags) -> Parse<CharClass> {
		auto const negated = peek() == '^';
		if (negated) {
			++at_;
		}
		if (peek() == ']') {
			return fail(Fault::ClassSyntax);
		}
		auto set = CharClass{};
		while (peek() != ']') {
			auto const c = peek();
			if (!c) {
				return fail(Fault::UnexpectedEnd);
			}
			if (*c == '[' || rest().starts_with("&&") || rest().starts_with("--") || rest().starts_with("~~")) {
				return fail(Fault::ClassSyntax);
			}
			auto const first = char_atom(Context::InClass);
			if (!first) {
				return first;
			}
			auto const point = single_point(*first);
			auto check_point = point;
			if (peek() == '-' && !rest().starts_with("-]")) {
				++at_;
				auto const last = char_atom(Context::InClass);
				if (!last) {
					return last;
				}
				check_point = single_point(*last);
				if (!point || !check_point || *point > *check_point) {
					return fail(Fault::BadClass);
				}
				set.add({.low = *point, .high = *check_point});
			} else {
				set.add(*first);
			}
			if (flags.letters == Case::Insensitive && check_point && *check_point >= 0x80) {
				return fail(Fault::UnicodeCase);
			}
		}
		++at_;
		if (flags.letters == Case::Insensitive) {
			set = case_closed(set);
		}
		if (negated) {
			set = set.complemented();
		}
		return set.empty() ? Parse<CharClass>{fail(Fault::BadClass)} : Parse<CharClass>{std::move(set)};
	}

	Store& store_;
	std::string_view text_;
	std::size_t at_ = 0;
};

/**
 * The language of a regular expression: the whole texts it matches. With `Matching::Search`, a pattern matches every
 * text containing a match, except that a leading `^` and a trailing `$` pin the match to that end; an anchor anywhere
 * else, or anchors around a top-level alternation (`^a|b$`), is refused.
 */
export [[nodiscard]] auto parse(Store& store, std::string_view text, Matching matching) -> core::Result<Expr, RegexError> {
	auto const anchored_start = matching == Matching::Search && text.starts_with('^');
	auto body = anchored_start ? text.substr(1) : text;
	auto slashes = std::size_t{0};
	while (matching == Matching::Search && body.size() > slashes + 1 && body[body.size() - 2 - slashes] == '\\') {
		++slashes;
	}
	auto const anchored_end = matching == Matching::Search && body.ends_with('$') && slashes % 2 == 0;
	if (anchored_end) {
		body.remove_suffix(1);
	}
	auto parsed = Reader{store, body}.whole().transform_error([anchored_start](RegexError error) {
		error.offset += anchored_start ? 1U : 0U;
		return error;
	});
	if (!parsed) {
		return std::unexpected(parsed.error());
	}
	if (matching == Matching::Whole) {
		return parsed->expr;
	}
	if ((anchored_start || anchored_end) && parsed->alternation) {
		return std::unexpected(RegexError{.fault = Fault::Anchor, .offset = 0});
	}
	auto const text_any = any_text(store);
	auto const out = store.sequence(std::array{anchored_start ? empty : text_any, parsed->expr, anchored_end ? empty : text_any});
	if (store.full()) {
		return std::unexpected(RegexError{.fault = Fault::TooLarge, .offset = 0});
	}
	return out;
}

}
