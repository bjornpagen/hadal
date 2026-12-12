// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sampling:reference;

import std;
import engine.core;
import engine.model;
import engine.sampling_device;
import :params;

namespace engine::sampling {

/** A token identifier in the model's vocabulary (`[0, model::vocab)`). */
export using Token = std::uint32_t;

/**
 * Reply-scoped presence bitset over Qwen4's full vocabulary: non-copyable and deliberately without `clear()`/`reset()`,
 * so each assistant reply owns a fresh instance and cross-turn / post-tool presence leakage is unrepresentable.
 */
export class PresenceSet {
	// Each rank uploads its contiguous half directly in the device's 32-bit mask order.
	static constexpr std::size_t vocab_words = model::divide_up(model::vocab, 32);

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
		auto const mask = std::uint32_t{1} << (token % 32U);
		auto& word = bits_[std::size_t{token} / 32];
		if ((word & mask) == 0) {
			word |= mask;
			count_ += 1;
		}
	}

	/** Whether `token` has been emitted at least once in this assistant reply. */
	[[nodiscard]] constexpr auto contains(Token token) const noexcept -> bool {
		return std::size_t{token} < model::vocab && ((bits_[std::size_t{token} / 32] >> (token % 32U)) & 1U) != 0;
	}

	[[nodiscard]] constexpr auto count() const noexcept -> std::size_t { return count_; }
	[[nodiscard]] constexpr auto empty() const noexcept -> bool { return count_ == 0; }
	[[nodiscard]] constexpr auto words() const noexcept -> std::span<std::uint32_t const, vocab_words> { return bits_; }

	/** Subtracts `penalty` once from each seen candidate and restores `ranks_before` order; zero-cost if empty or 0. */
	auto apply_penalty(std::span<sampling_device::Candidate> candidates, float penalty) const -> void {
		core::invariant(std::isfinite(penalty));
		if (count_ == 0 || penalty == 0.0F) { return; }
		for (auto& c : candidates) {
			if (c.id >= 0 && std::cmp_less(c.id, model::vocab) && contains(core::narrow<Token>(c.id))) {
				c.logit -= penalty;
			}
		}
		std::ranges::sort(candidates, sampling_device::ranks_before);
	}

private:
	std::array<std::uint32_t, vocab_words> bits_{};
	std::size_t count_ = 0;
};

/** Best min(V, top_k_bound) entries in rank order from finite `logits`; non-finite logits are an upstream bug. */
export [[nodiscard]] auto candidates(std::span<float const> logits) -> std::vector<sampling_device::Candidate> {
	core::invariant(!logits.empty() && std::in_range<int>(logits.size()));
	core::invariant(std::ranges::all_of(logits, [](float logit) { return std::isfinite(logit); }));
	auto ranked = std::views::iota(0, core::narrow<int>(logits.size())) |
	              std::views::transform([&](int id) { return sampling_device::Candidate{.logit = logits[core::narrow<std::size_t>(id)], .id = id}; }) |
	              std::ranges::to<std::vector>();
	auto const kept = std::min(ranked.size(), std::size_t{sampling_device::top_k_bound});
	std::ranges::partial_sort(ranked, ranked.begin() + core::narrow<std::ptrdiff_t>(kept), sampling_device::ranks_before);
	ranked.resize(kept);
	return ranked;
}

/** The distribution `params` define over `logits`, matching the device computation. */
export [[nodiscard]] auto survivors(Params const& params, std::span<float const> logits) -> sampling_device::Survivors {
	return sampling_device::survivors(candidates(logits), rule(params, 0).filter);
}

/** One token and its probability. */
export struct Outcome {
	std::int32_t token;
	double probability;
	[[nodiscard]] constexpr auto operator==(Outcome const&) const -> bool = default;
};

/** Exact renormalized survivor distribution in rank order; every absent token has probability zero. */
export [[nodiscard]] auto distribution(Params const& params, std::span<float const> logits) -> std::vector<Outcome> {
	auto const kept = survivors(params, logits);
	return std::views::iota(0, kept.count) |
	       std::views::transform([&](int i) { return Outcome{.token = kept.id[i], .probability = kept.weight[i] / kept.total}; }) |
	       std::ranges::to<std::vector>();
}

/** Token sampled by plain decoding at `position` from `logits` under `rule` (empty draft cycle). */
export [[nodiscard]] auto next_token(sampling_device::Rule const& rule, std::uint32_t position, std::span<float const> logits)
    -> std::int32_t {
	auto const targets = std::array{sampling_device::survivors(candidates(logits), rule.filter)};
	return sampling_device::settle(rule, position, targets, {}, {}).token;
}

}
