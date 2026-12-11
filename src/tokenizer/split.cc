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

/** What the pretokenizer's pattern distinguishes about one character (`Space` is literal U+0020; `Newline` is CR/LF). */
enum class Kind : std::uint8_t { Other, Letter, Mark, Number, Whitespace, Space, Newline };

static_assert(std::to_underlying(Kind::Letter) == 1 && std::to_underlying(Kind::Mark) == 2,
              "Letter and Mark stay adjacent for single-range lettered check");
static_assert(std::to_underlying(Kind::Whitespace) == 4 && std::to_underlying(Kind::Space) == 5 &&
                  std::to_underlying(Kind::Newline) == 6,
              "Whitespace kinds stay contiguous at the top for single-compare spacing check");

[[nodiscard]] auto kind_of(Unicode const& unicode, char32_t point) -> Kind {
	if (point == U' ') {
		return Kind::Space;
	}
	if (point == U'\r' || point == U'\n') {
		return Kind::Newline;
	}
	auto const after = std::ranges::upper_bound(unicode.classes, point, {}, &ClassRun::start);
	constexpr auto map = std::array{Kind::Other, Kind::Letter, Kind::Mark, Kind::Number, Kind::Whitespace};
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
	if (point < fast.size()) [[likely]] {
		return fast[point];
	}
	auto const after = std::ranges::upper_bound(unicode.classes, point, {}, &ClassRun::start);
	constexpr auto map = std::array{Kind::Other, Kind::Letter, Kind::Mark, Kind::Number, Kind::Whitespace};
	static_assert(map.size() == class_count);
	return map.at(std::to_underlying(std::prev(after)->value));
}

[[nodiscard]] constexpr auto lettered(Kind kind) noexcept -> bool {
	return (std::uint32_t{std::to_underlying(kind)} - std::uint32_t{std::to_underlying(Kind::Letter)}) < 2U;
}

[[nodiscard]] constexpr auto spacing(Kind kind) noexcept -> bool {
	return std::to_underlying(kind) >= std::to_underlying(Kind::Whitespace);
}

// Contraction matching folds ASCII A-Z (via bit 0x20) and Unicode U+017F (long s -> 's').
[[nodiscard]] constexpr auto contraction(std::span<char32_t const> text) noexcept -> std::optional<std::size_t> {
	if (text.size() < 2 || text[0] != U'\'') {
		return std::nullopt;
	}
	auto const c1 = text[1];
	auto const f1 = c1 | char32_t{0x20U};
	if (f1 == U's' || c1 == U'ſ' || f1 == U't' || f1 == U'm' || f1 == U'd') {
		return std::size_t{2};
	}
	if (text.size() >= 3) {
		auto const f2 = text[2] | char32_t{0x20U};
		if ((f1 == U'r' && f2 == U'e') || (f1 == U'v' && f2 == U'e') || (f1 == U'l' && f2 == U'l')) {
			return std::size_t{3};
		}
	}
	return std::nullopt;
}

/** The pretokenizer's pattern, exactly as tokenizer.json states it. `split` matches this pattern in linear time. */
export inline constexpr std::string_view pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

template<class Emit>
auto split(std::span<char32_t const> text, std::span<Kind const> kinds, Emit const& emit) -> void {
	core::invariant(text.size() == kinds.size());
	auto const size = kinds.size();
	auto const run = [&](std::size_t from, auto const& member) {
		while (from < size && member(kinds[from])) {
			++from;
		}
		return from;
	};
	for (auto at = std::size_t{0}; at < size;) {
		auto const here = kinds[at];
		auto const next = at + 1 < size ? std::optional{kinds[at + 1]} : std::nullopt;
		auto end = at;
		if (auto const length = contraction(text.subspan(at))) {
			end = at + *length;
		} else if (here != Kind::Newline && here != Kind::Letter && here != Kind::Number && next && lettered(*next)) {
			end = run(at + 1, lettered);
		} else if (lettered(here)) {
			end = run(at, lettered);
		} else if (here == Kind::Number) {
			end = at + 1;
		} else if (here == Kind::Other || (here == Kind::Space && next == Kind::Other)) {
			auto const others = run(here == Kind::Space ? at + 1 : at, [](Kind k) { return k == Kind::Other; });
			end = run(others, [](Kind k) { return k == Kind::Newline; });
		} else {
			// `\s*[\r\n]+` takes through the last newline; else `\s+(?!\S)` leaves the final space before a non-space.
			auto spaces = at;
			auto newline_end = at;
			while (spaces < size && spacing(kinds[spaces])) {
				auto const is_nl = kinds[spaces] == Kind::Newline;
				++spaces;
				newline_end = is_nl ? spaces : newline_end;
			}
			end = newline_end > at ? newline_end : (spaces == size || spaces - at == 1 ? spaces : spaces - 1);
		}
		emit(at, end);
		at = end;
	}
}

}
