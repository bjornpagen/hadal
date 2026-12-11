// SPDX-License-Identifier: AGPL-3.0-only
export module engine.core:utf8;

import std;
import engine.fail;

namespace engine::core::utf8 {

struct Lead {
	std::uint8_t length;
	std::uint8_t payload;
	std::uint8_t low;
	std::uint8_t high;
};

// The second byte's range depends on the lead: excludes overlong forms, surrogates, and >U+10FFFF (`length == 0` is invalid).
inline constexpr auto lead_table = [] consteval -> std::array<Lead, 256> {
	auto table = std::array<Lead, 256>{};
	for (auto first = std::uint32_t{0}; first < 256U; ++first) {
		if (first < 0x80U) {
			table[first] = {.length = 1, .payload = 0x7fU, .low = 0, .high = 0};
		} else if (first < 0xc2U) {
			table[first] = {.length = 0, .payload = 0, .low = 0, .high = 0};
		} else if (first < 0xe0U) {
			table[first] = {.length = 2, .payload = 0x1fU, .low = 0x80U, .high = 0xbfU};
		} else if (first < 0xf0U) {
			auto const low = first == 0xe0U ? std::uint8_t{0xa0U} : std::uint8_t{0x80U};
			auto const high = first == 0xedU ? std::uint8_t{0x9fU} : std::uint8_t{0xbfU};
			table[first] = {.length = 3, .payload = 0x0fU, .low = low, .high = high};
		} else if (first < 0xf5U) {
			auto const low = first == 0xf0U ? std::uint8_t{0x90U} : std::uint8_t{0x80U};
			auto const high = first == 0xf4U ? std::uint8_t{0x8fU} : std::uint8_t{0xbfU};
			table[first] = {.length = 4, .payload = 0x07U, .low = low, .high = high};
		}
	}
	return table;
}();

[[nodiscard]] constexpr auto byte_at(std::string_view bytes, std::size_t at) -> std::uint8_t {
	return std::bit_cast<std::uint8_t>(bytes[at]);
}

[[nodiscard]] constexpr auto as_char(char32_t bits) -> char {
	auto const raw = std::uint32_t{bits};
	fail::invariant(raw <= 0xffU);
	return std::bit_cast<char>(static_cast<std::uint8_t>(raw));
}

export struct Scalar {
	char32_t value;
	std::size_t length;

	[[nodiscard]] constexpr auto operator==(Scalar const&) const -> bool = default;
};

export struct Invalid {
	std::size_t length;

	[[nodiscard]] constexpr auto operator==(Invalid const&) const -> bool = default;
};

export struct Incomplete {
	[[nodiscard]] constexpr auto operator==(Incomplete const&) const -> bool = default;
};

export using Step = std::variant<Scalar, Invalid, Incomplete>;

export struct Encoded {
	std::array<char, 4> bytes;
	std::size_t length;

	[[nodiscard]] constexpr auto view() const -> std::string_view {
		return {bytes.data(), length};
	}
};

export struct NotUtf8 {
	std::size_t offset;

	[[nodiscard]] constexpr auto operator==(NotUtf8 const&) const -> bool = default;
};

export inline constexpr std::string_view replacement = "\xef\xbf\xbd";

/** Reads the front of non-empty bytes via 1-load table lookup, reporting scalar, maximal invalid subpart, or incomplete prefix. */
export [[nodiscard]] constexpr auto step(std::string_view bytes) -> Step {
	fail::invariant(!bytes.empty());
	auto const b0 = byte_at(bytes, 0);
	auto const first = lead_table[b0];
	if (first.length == 0U) {
		return Invalid{.length = 1};
	}
	auto value = char32_t{b0} & char32_t{first.payload};
	for (auto at = std::size_t{1}; at < first.length; ++at) {
		if (at == bytes.size()) {
			return Incomplete{};
		}
		auto const next = byte_at(bytes, at);
		auto const low = at == 1 ? first.low : std::uint8_t{0x80U};
		auto const high = at == 1 ? first.high : std::uint8_t{0xbfU};
		if (next < low || next > high) {
			return Invalid{.length = at};
		}
		value = (value << 6U) | (char32_t{next} & 0x3fU);
	}
	return Scalar{.value = value, .length = first.length};
}

/** Whether `value` is a valid Unicode scalar value (excludes UTF-16 surrogates and values > U+10FFFF). */
export [[nodiscard]] constexpr auto is_scalar(char32_t value) -> bool {
	return value <= 0x10ffffU && (value < 0xd800U || value > 0xdfffU);
}

/** Branchless UTF-8 encoded byte length in `[1, 4]` for a valid Unicode scalar value. */
export [[nodiscard]] constexpr auto encoded_length(char32_t value) -> std::size_t {
	fail::invariant(is_scalar(value));
	auto const raw = std::uint32_t{value};
	return std::size_t{1} + std::size_t{raw >= 0x80U} + std::size_t{raw >= 0x800U} + std::size_t{raw >= 0x10000U};
}

/** Encodes a Unicode scalar value to UTF-8. */
export [[nodiscard]] constexpr auto encode(char32_t value) -> Encoded {
	fail::invariant(is_scalar(value));
	if (value < 0x80U) {
		return {.bytes = {as_char(value), 0, 0, 0}, .length = 1};
	}
	if (value < 0x800U) {
		return {.bytes = {as_char(0xc0U | (value >> 6U)), as_char(0x80U | (value & 0x3fU)), 0, 0}, .length = 2};
	}
	if (value < 0x10000U) {
		return {.bytes = {as_char(0xe0U | (value >> 12U)), as_char(0x80U | ((value >> 6U) & 0x3fU)), as_char(0x80U | (value & 0x3fU)), 0},
		        .length = 3};
	}
	return {.bytes = {as_char(0xf0U | (value >> 18U)), as_char(0x80U | ((value >> 12U) & 0x3fU)), as_char(0x80U | ((value >> 6U) & 0x3fU)),
	                  as_char(0x80U | (value & 0x3fU))},
	        .length = 4};
}

/** Decodes valid UTF-8 into Unicode scalar values, or reports the first invalid/truncated byte offset. */
export [[nodiscard]] constexpr auto scalars(std::string_view bytes) -> std::expected<std::vector<char32_t>, NotUtf8> {
	auto out = std::vector<char32_t>{};
	out.reserve(bytes.size());
	auto at = std::size_t{0};
	while (at < bytes.size()) {
		auto const next = step(bytes.substr(at));
		if (!std::holds_alternative<Scalar>(next)) {
			return std::unexpected(NotUtf8{.offset = at});
		}
		auto const scalar = std::get<Scalar>(next);
		out.push_back(scalar.value);
		at += scalar.length;
	}
	return out;
}

/** Whether `bytes` is completely valid UTF-8. */
export [[nodiscard]] constexpr auto valid(std::string_view bytes) -> bool {
	auto at = std::size_t{0};
	while (at < bytes.size()) {
		auto const next = step(bytes.substr(at));
		if (!std::holds_alternative<Scalar>(next)) {
			return false;
		}
		at += std::get<Scalar>(next).length;
	}
	return true;
}

}
