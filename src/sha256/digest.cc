// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sha256:digest;

import std;
import engine.core;

namespace engine::sha256 {

export inline constexpr std::size_t digest_bytes = 32;

export struct Digest {
	std::array<std::byte, digest_bytes> bytes;
	[[nodiscard]] constexpr auto operator==(Digest const&) const -> bool = default;
};

export enum class HexFailure : std::uint8_t { WrongLength, NotHex };

export struct [[nodiscard]] HexError {
	HexFailure failure;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case HexFailure::WrongLength:
		case HexFailure::NotHex:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(HexError const&) const -> bool = default;
};

inline constexpr std::string_view lower_digits = "0123456789abcdef";

/** Lowercase hex, two digits per byte, high nibble first. */
export template<std::size_t N>
[[nodiscard]] constexpr auto hex(std::array<std::byte, N> const& bytes) -> std::array<char, 2 * N> {
	auto text = std::array<char, 2 * N>{};
	for (auto index = std::size_t{0}; index < N; ++index) {
		auto const value = std::to_integer<std::size_t>(bytes.at(index));
		text.at(2 * index) = lower_digits[value >> 4U];
		text.at((2 * index) + 1) = lower_digits[value & 0xfU];
	}
	return text;
}

/** Decodes exactly `2 N` hex digits of either case into `N` bytes, high nibble first. */
export template<std::size_t N>
[[nodiscard]] constexpr auto from_hex(std::string_view text) -> core::Result<std::array<std::byte, N>, HexError> {
	if (text.size() != 2 * N) {
		return std::unexpected(HexError{.failure = HexFailure::WrongLength});
	}
	auto bytes = std::array<std::byte, N>{};
	for (auto index = std::size_t{0}; index < N; ++index) {
		auto const high = core::hex_digit(text[2 * index]);
		auto const low = core::hex_digit(text[(2 * index) + 1]);
		if (!high || !low) {
			return std::unexpected(HexError{.failure = HexFailure::NotHex});
		}
		bytes.at(index) = std::byte{core::narrow<std::uint8_t>((std::uint32_t{*high} << 4U) | std::uint32_t{*low})};
	}
	return bytes;
}

export [[nodiscard]] constexpr auto parse(std::string_view text) -> core::Result<Digest, HexError> {
	return from_hex<digest_bytes>(text).transform([](std::array<std::byte, digest_bytes> const& bytes) { return Digest{.bytes = bytes}; });
}

/** Compile-time verified 64-hex-digit digest. */
export [[nodiscard]] consteval auto pinned(std::string_view text) -> Digest {
	auto const read = parse(text);
	core::invariant(read.has_value());
	return *read;
}

}

export template<>
struct std::formatter<engine::sha256::Digest> {
	constexpr auto parse(std::format_parse_context& context) -> std::format_parse_context::iterator {
		return context.begin();
	}

	auto format(engine::sha256::Digest const& digest, std::format_context& context) const -> std::format_context::iterator {
		return std::ranges::copy(engine::sha256::hex(digest.bytes), context.out()).out;
	}
};
