// SPDX-License-Identifier: AGPL-3.0-only
export module engine.regex:utf8;

import std;
import engine.core;
import :expr;

namespace engine::regex {

/** The code points past the last scalar value. */
export inline constexpr char32_t scalar_end = 0x110000;

/** Code points `low` through `high`, inclusive. */
export struct Range {
	char32_t low;
	char32_t high;

	[[nodiscard]] constexpr auto operator==(Range const&) const -> bool = default;
};

/** Sorted, disjoint, non-adjacent Unicode scalar ranges; surrogates are excluded on entry because UTF-8 cannot encode them. */
export class CharClass {
public:
	[[nodiscard]] static auto of(std::span<Range const> ranges) -> CharClass {
		auto out = CharClass{};
		std::ranges::for_each(ranges, [&out](Range range) { out.add(range); });
		return out;
	}

	[[nodiscard]] static auto single(char32_t point) -> CharClass {
		return of(std::array{Range{.low = point, .high = point}});
	}

	[[nodiscard]] static auto all() -> CharClass {
		return of(std::array{Range{.low = 0, .high = scalar_end - 1}});
	}

	auto add(Range range) -> void {
		core::invariant(range.low <= range.high && range.high < scalar_end);
		// Surrogates are cut out of every range on entry.
		if (range.low < 0xd800) {
			insert({.low = range.low, .high = std::min(range.high, char32_t{0xd7ff})});
		}
		if (range.high > 0xdfff) {
			insert({.low = std::max(range.low, char32_t{0xe000}), .high = range.high});
		}
	}

	auto add(CharClass const& other) -> void {
		std::ranges::for_each(other.ranges_, [this](Range range) { insert(range); });
	}

	[[nodiscard]] auto complemented() const -> CharClass {
		auto out = CharClass{};
		auto next = char32_t{0};
		for (auto const [low, high] : ranges_) {
			if (low > next) {
				out.add({.low = next, .high = low - 1});
			}
			next = high + 1;
		}
		if (next < scalar_end) {
			out.add({.low = next, .high = scalar_end - 1});
		}
		return out;
	}

	[[nodiscard]] auto minus(CharClass const& other) const -> CharClass {
		auto out = complemented();
		out.add(other);
		return out.complemented();
	}

	[[nodiscard]] auto contains(char32_t point) const -> bool {
		return std::ranges::any_of(ranges_, [point](Range range) { return range.low <= point && point <= range.high; });
	}

	[[nodiscard]] auto empty() const -> bool {
		return ranges_.empty();
	}

	[[nodiscard]] auto ranges() const -> std::span<Range const> {
		return ranges_;
	}

	[[nodiscard]] auto operator==(CharClass const&) const -> bool = default;

private:
	auto insert(Range range) -> void {
		auto const first = std::ranges::partition_point(ranges_, [&](Range existing) { return existing.high + 1 < range.low; });
		auto last = first;
		while (last != ranges_.end() && last->low <= range.high + 1) {
			range = {.low = std::min(range.low, last->low), .high = std::max(range.high, last->high)};
			++last;
		}
		if (first == last) {
			ranges_.insert(first, range);
		} else {
			*first = range;
			ranges_.erase(std::next(first), last);
		}
	}

	std::vector<Range> ranges_;
};

/** The utf-8 encoding of a scalar value. */
export [[nodiscard]] constexpr auto encode(char32_t point) -> std::string {
	return std::string{core::utf8::encode(point).view()};
}

/**
 * Appends the byte sequences of scalars `low` through `high`, all of one encoded length: the range is split until
 * every split's encodings, byte by byte, span whole ranges, so each is one sequence of byte sets.
 */
auto add_sequences(Store& store, std::vector<Expr>& out, char32_t low, char32_t high) -> void {
	auto const first = core::utf8::encode(low);
	auto const last = core::utf8::encode(high);
	core::invariant(first.length == last.length);
	for (auto suffix = std::size_t{1}; suffix < first.length; ++suffix) {
		auto const mask = (char32_t{1} << (6U * suffix)) - 1;
		if ((low & ~mask) != (high & ~mask) && ((low & mask) != 0 || (high & mask) != mask)) {
			auto const split = (low & mask) != 0 ? (low | mask) + 1 : (high & ~mask);
			add_sequences(store, out, low, split - 1);
			add_sequences(store, out, split, high);
			return;
		}
	}
	auto parts = std::array<Expr, 4>{};
	for (auto index = std::size_t{0}; index < first.length; ++index) {
		parts.at(index) = store.bytes(ByteSet::range(std::bit_cast<std::uint8_t>(first.bytes.at(index)),
		                                             std::bit_cast<std::uint8_t>(last.bytes.at(index))));
	}
	out.push_back(store.sequence(std::span{parts}.first(first.length)));
}

/** The language of one character of the class: its members' utf-8 encodings. */
export [[nodiscard]] auto characters(Store& store, CharClass const& set) -> Expr {
	auto sequences = std::vector<Expr>{};
	for (auto const [range_low, range_high] : set.ranges()) {
		auto low = range_low;
		for (auto const end : {char32_t{0x7f}, char32_t{0x7ff}, char32_t{0xffff}, char32_t{0x10ffff}}) {
			if (auto const bound = std::min(range_high, end); low <= bound) {
				add_sequences(store, sequences, low, bound);
				low = end + 1;
			}
		}
	}
	return store.any_of(sequences);
}

/** Any one character: every utf-8 encoded scalar value. */
export [[nodiscard]] auto any_character(Store& store) -> Expr {
	return characters(store, CharClass::all());
}

/** Any utf-8 text: a run of whole characters. */
export [[nodiscard]] auto any_text(Store& store) -> Expr {
	return store.repeat(any_character(store), 0, unbounded);
}

}
