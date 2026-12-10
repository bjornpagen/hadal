// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sampling:presence;

import std;
import engine.core;
import engine.model;
import engine.sampling_device;

namespace engine::sampling {

/** A token identifier in the model's vocabulary (`[0, model::vocab)`). */
export using Token = std::uint32_t;

/**
 * Reply-scoped presence bitset over Qwen4's full vocabulary: tracks which tokens have been emitted in the current
 * assistant reply so presence penalty (`NonThinking`: 1.5, `Thinking`: 0.0) penalizes each seen token once.
 *
 * Non-copyable and deliberately without a `clear()`/`reset()` method: each assistant reply owns a fresh `PresenceSet`
 * destroyed when the turn ends (or before a post-tool assistant reply begins), making cross-turn and post-tool
 * presence leakage unrepresentable by construction.
 */
export class PresenceSet {
	// @limitKind derived: exact 64-bit words covering `model::vocab` (248,320 / 64 = 3,880 words = 31,040 B).
	static constexpr std::size_t vocab_words = model::divide_up(model::vocab, 64);

public:
	constexpr PresenceSet() = default;
	PresenceSet(PresenceSet const&) = delete;
	auto operator=(PresenceSet const&) -> PresenceSet& = delete;
	PresenceSet(PresenceSet&&) noexcept = default;
	auto operator=(PresenceSet&&) noexcept -> PresenceSet& = default;
	~PresenceSet() = default;

	/** Marks `token` as emitted in this assistant reply; idempotent on repeated occurrences. */
	constexpr auto record(Token token) -> void {
		core::invariant(std::size_t{token} < model::vocab);
		auto const word = std::size_t{token} / 64;
		auto const mask = std::uint64_t{1} << (token % 64U);
		if ((bits_[word] & mask) == 0ULL) {
			bits_[word] |= mask;
			count_ += 1;
		}
	}

	/** Whether `token` has been emitted at least once in this assistant reply. */
	[[nodiscard]] constexpr auto contains(Token token) const noexcept -> bool {
		if (std::size_t{token} >= model::vocab) {
			return false;
		}
		auto const word = std::size_t{token} / 64;
		return ((bits_[word] >> (token % 64U)) & 1ULL) != 0ULL;
	}

	/** Distinct tokens recorded in this assistant reply. */
	[[nodiscard]] constexpr auto count() const noexcept -> std::size_t {
		return count_;
	}

	[[nodiscard]] constexpr auto empty() const noexcept -> bool {
		return count_ == 0;
	}

	/**
	 * Subtracts `penalty` once from the logit of every candidate present in this reply and restores canonical
	 * `ranks_before` ordering. Zero-cost when `penalty == 0.0F` (Thinking mode) or no tokens have been recorded yet.
	 */
	auto apply_penalty(std::span<sampling_device::Candidate> candidates, float penalty) const -> void {
		core::invariant(std::isfinite(penalty));
		if (count_ == 0 || penalty == 0.0F) {
			return;
		}
		for (auto& candidate : candidates) {
			if (candidate.id >= 0 && std::cmp_less(candidate.id, model::vocab) &&
			    contains(core::narrow<Token>(candidate.id))) {
				candidate.logit -= penalty;
			}
		}
		std::ranges::sort(candidates, sampling_device::ranks_before);
	}

private:
	std::array<std::uint64_t, vocab_words> bits_{};
	std::size_t count_ = 0;
};

}
