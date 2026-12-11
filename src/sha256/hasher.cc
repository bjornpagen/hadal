// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sha256:hasher;

import std;
import engine.core;
import engine.sha256_block;
import :digest;

namespace engine::sha256 {

inline constexpr std::uint64_t max_message_bytes = std::uint64_t{1} << 61U;

[[nodiscard]] constexpr auto big_endian_word(std::span<std::byte const, 4> bytes) -> std::uint32_t {
	return (std::to_integer<std::uint32_t>(bytes[0]) << 24U) | (std::to_integer<std::uint32_t>(bytes[1]) << 16U) |
	       (std::to_integer<std::uint32_t>(bytes[2]) << 8U) | std::to_integer<std::uint32_t>(bytes[3]);
}

/** Plain-arithmetic SHA-256 block compression used during constant evaluation where hardware SHA is unavailable. */
[[nodiscard]] constexpr auto portable_compress(sha256_block::State state, std::span<std::byte const> blocks) -> sha256_block::State {
	constexpr auto block_bytes = sha256_block::block_bytes;
	core::invariant(blocks.size() % block_bytes == 0);
	for (auto offset = std::size_t{0}; offset < blocks.size(); offset += block_bytes) {
		auto const block = blocks.subspan(offset, block_bytes);
		auto schedule = std::array<std::uint32_t, 64>{};
		for (auto index = std::size_t{0}; index < 16; ++index) {
			schedule.at(index) = big_endian_word(block.subspan(4 * index).first<4>());
		}
		for (auto index = std::size_t{16}; index < schedule.size(); ++index) {
			auto const early = schedule.at(index - 15);
			auto const late = schedule.at(index - 2);
			auto const sigma0 = std::rotr(early, 7) ^ std::rotr(early, 18) ^ (early >> 3U);
			auto const sigma1 = std::rotr(late, 17) ^ std::rotr(late, 19) ^ (late >> 10U);
			schedule.at(index) = schedule.at(index - 16) + sigma0 + schedule.at(index - 7) + sigma1;
		}
		auto work = state;
		for (auto round = std::size_t{0}; round < schedule.size(); ++round) {
			auto const [a, b, c, d, e, f, g, h] = work;
			auto const choose = (e & f) ^ (~e & g);
			auto const majority = (a & b) ^ (a & c) ^ (b & c);
			auto const big_sigma0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
			auto const big_sigma1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
			auto const first = h + big_sigma1 + choose + sha256_block::round_constants.at(round) + schedule.at(round);
			auto const second = big_sigma0 + majority;
			work = sha256_block::State{first + second, a, b, c, d + first, e, f, g};
		}
		for (auto index = std::size_t{0}; index < state.size(); ++index) {
			state.at(index) += work.at(index);
		}
	}
	return state;
}

/** Streaming SHA-256 usable both at compile time (portable rounds) and at run time (hardware SHA instructions). */
export class Hasher {
public:
	constexpr Hasher() = default;

	constexpr auto update(std::span<std::byte const> bytes) -> void {
		core::invariant(bytes.size() < max_message_bytes - total_);
		total_ += bytes.size();
		if (pending_size_ > 0) {
			auto const taken = std::min(bytes.size(), block_bytes - pending_size_);
			std::ranges::copy(bytes.first(taken), std::span{pending_}.subspan(pending_size_).begin());
			pending_size_ += taken;
			bytes = bytes.subspan(taken);
			if (pending_size_ < block_bytes) {
				return;
			}
			state_ = compress(state_, pending_);
			pending_size_ = 0;
		}
		auto const whole = bytes.size() - (bytes.size() % block_bytes);
		state_ = compress(state_, bytes.first(whole));
		std::ranges::copy(bytes.subspan(whole), pending_.begin());
		pending_size_ = bytes.size() - whole;
	}

	constexpr auto update(std::string_view text) -> void {
		auto chunk = std::array<std::byte, block_bytes>{};
		while (!text.empty()) {
			auto const piece = text.substr(0, block_bytes);
			std::ranges::transform(piece, chunk.begin(), [](char character) { return std::bit_cast<std::byte>(character); });
			update(std::span<std::byte const>{chunk}.first(piece.size()));
			text.remove_prefix(piece.size());
		}
	}

	[[nodiscard]] constexpr auto finish() && -> Digest {
		auto block = pending_;
		std::ranges::fill(std::span{block}.subspan(pending_size_), std::byte{0});
		block.at(pending_size_) = std::byte{0x80};
		if (pending_size_ + 1 > block_bytes - length_bytes) {
			state_ = compress(state_, block);
			block.fill(std::byte{0});
		}
		auto const bits = total_ * 8;
		for (auto index = std::size_t{0}; index < length_bytes; ++index) {
			block.at(block_bytes - 1 - index) = std::byte{core::narrow<std::uint8_t>((bits >> (8 * index)) & 0xffU)};
		}
		state_ = compress(state_, block);
		auto result = Digest{};
		for (auto index = std::size_t{0}; index < result.bytes.size(); ++index) {
			auto const word = state_.at(index / 4);
			result.bytes.at(index) = std::byte{core::narrow<std::uint8_t>((word >> (24 - (8 * (index % 4)))) & 0xffU)};
		}
		return result;
	}

private:
	using State = sha256_block::State;

	static constexpr std::size_t block_bytes = sha256_block::block_bytes;
	static constexpr std::size_t length_bytes = 8;

	[[nodiscard]] static constexpr auto compress(State state, std::span<std::byte const> blocks) -> State {
		if consteval {
			return portable_compress(state, blocks);
		}
		return sha256_block::compress(state, blocks);
	}

	State state_ = sha256_block::initial_state;
	std::array<std::byte, block_bytes> pending_ = {};
	std::size_t pending_size_ = 0;
	std::uint64_t total_ = 0;
};

export [[nodiscard]] constexpr auto digest(std::span<std::byte const> bytes) -> Digest {
	auto hasher = Hasher{};
	hasher.update(bytes);
	return std::move(hasher).finish();
}

export [[nodiscard]] constexpr auto digest(std::string_view text) -> Digest {
	auto hasher = Hasher{};
	hasher.update(text);
	return std::move(hasher).finish();
}

// 16 blocks per constant evaluation stays inside clang's per-evaluation step budget.
inline constexpr std::size_t stage_bytes = 1024;

template<auto const& text, std::size_t stage>
constexpr Hasher hashed_through = [] {
	auto hasher = Hasher{};
	if constexpr (stage > 0) {
		hasher = hashed_through<text, stage - 1>;
	}
	hasher.update(std::string_view{text.data(), text.size()}.substr(stage * stage_bytes, stage_bytes));
	return hasher;
}();

/** Compile-time digest of a program-lifetime character array, staged to stay under clang's constexpr step limit. */
export template<auto const& text>
inline constexpr Digest constant_digest = [] {
	auto hasher = hashed_through<text, std::size(text) / stage_bytes>;
	return std::move(hasher).finish();
}();

}
