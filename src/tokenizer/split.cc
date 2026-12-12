// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tokenizer:split;

import std;
import engine.core;

namespace engine::tokenizer {

/** Disjoint Unicode categories distinguished by the pretokenizer: `\p{L}`, `\p{M}`, `\p{N}`, `\s`, and other. */
enum class Class : std::uint8_t { Other, Letter, Mark, Number, Whitespace };

inline constexpr std::uint8_t class_count = 5;
inline constexpr char32_t scalar_limit = 0x110000;

struct ClassRun {
	char32_t start;
	Class value;
};

/** Run-length encoded Unicode class table matching Qwen4's tiktoken and Hugging Face regex tables. */
struct Unicode {
	std::vector<ClassRun> classes;
};

/** Byte-aligned pretokenizer classes. A scalar's leading byte carries its class, so cuts are already UTF-8 byte offsets. */
enum class Kind : std::uint8_t { Other, LetterOrMark, Number, Whitespace, Space, Newline, Continuation };

[[nodiscard]] auto kind_of(Unicode const& unicode, char32_t point) -> Kind {
	if (point == U' ') {
		return Kind::Space;
	}
	if (point == U'\r' || point == U'\n') {
		return Kind::Newline;
	}
	auto const after = std::ranges::upper_bound(unicode.classes, point, {}, &ClassRun::start);
	constexpr auto map = std::array{Kind::Other, Kind::LetterOrMark, Kind::LetterOrMark, Kind::Number, Kind::Whitespace};
	static_assert(map.size() == class_count);
	return map.at(std::to_underlying(std::prev(after)->value));
}

[[nodiscard]] auto build_fast_kinds(Unicode const& unicode) -> std::array<Kind, 256> {
	auto table = std::array<Kind, 256>{};
	for (auto point = std::uint32_t{0}; point < 256U; ++point) {
		table.at(point) = kind_of(unicode, char32_t{point});
	}
	return table;
}

[[nodiscard]] auto kind_of(Unicode const& unicode, std::span<Kind const, 256> fast, char32_t point) -> Kind {
	return point < fast.size() ? fast[point] : kind_of(unicode, point);
}

[[nodiscard]] constexpr auto spacing(Kind kind) noexcept -> bool {
	return kind == Kind::Whitespace || kind == Kind::Space || kind == Kind::Newline;
}

// Contraction matching folds ASCII A-Z (via bit 0x20) and Unicode U+017F (long s -> 's').
[[nodiscard]] constexpr auto contraction(std::string_view text) noexcept -> std::optional<std::size_t> {
	if (text.size() < 2 || text[0] != '\'') {
		return std::nullopt;
	}
	auto const fold = [](char byte) { return std::bit_cast<std::uint8_t>(byte) | 0x20U; };
	auto const f1 = fold(text[1]);
	if (f1 == 's' || f1 == 't' || f1 == 'm' || f1 == 'd') {
		return std::size_t{2};
	}
	if (text.size() >= 3) {
		auto const f2 = fold(text[2]);
		if (text.starts_with("'ſ") || ((f1 == 'r' || f1 == 'v') && f2 == 'e') || (f1 == 'l' && f2 == 'l')) {
			return std::size_t{3};
		}
	}
	return std::nullopt;
}

/** The pretokenizer's pattern, exactly as tokenizer.json states it. `split` matches this pattern in linear time. */
export inline constexpr std::string_view pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

template<class Emit>
auto split(std::string_view text, std::span<Kind const> kinds, Emit const& emit) -> void {
	core::invariant(text.size() == kinds.size());
	auto const size = kinds.size();
	auto const run = [&](std::size_t from, Kind target) {
		while (from < size && (kinds[from] == target || kinds[from] == Kind::Continuation)) {
			++from;
		}
		return from;
	};
	for (auto at = std::size_t{0}; at < size;) {
		auto const here = kinds[at];
		auto const next = run(at + 1, Kind::Continuation);
		auto const followed_by = [&](Kind kind) { return next < size && kinds[next] == kind; };
		auto end = at;
		if (auto const length = contraction(text.substr(at))) {
			end = at + *length;
		} else if (here == Kind::LetterOrMark || (here != Kind::Newline && here != Kind::Number && followed_by(Kind::LetterOrMark))) {
			end = run(next, Kind::LetterOrMark);
		} else if (here == Kind::Number) {
			end = next;
		} else if (here == Kind::Other || (here == Kind::Space && followed_by(Kind::Other))) {
			end = run(run(next, Kind::Other), Kind::Newline);
		} else {
			// `\s*[\r\n]+` takes through the last newline; else `\s+(?!\S)` leaves the final space before a non-space.
			auto spaces = at;
			auto last = at;
			auto newline_end = at;
			while (spaces < size && spacing(kinds[spaces])) {
				last = spaces;
				spaces = run(last + 1, Kind::Continuation);
				if (kinds[last] == Kind::Newline) { newline_end = spaces; }
			}
			end = newline_end > at ? newline_end : (spaces == size || last == at ? spaces : last);
		}
		emit(text.substr(at, end - at));
		at = end;
	}
}

}
