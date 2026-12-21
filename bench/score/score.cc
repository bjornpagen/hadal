// SPDX-License-Identifier: AGPL-3.0-only
export module engine.score;

import std;
import engine.core;
import engine.model;

namespace engine::score {

export enum class Fault : std::uint8_t { Tokens, Support, Logits };
export struct [[nodiscard]] Error {
	Fault fault;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] constexpr auto operator==(Error const&) const -> bool = default;
};

export struct Sequence {
	std::vector<std::uint32_t> prefix;
	std::vector<std::vector<std::uint32_t>> support;
};

/** Each length-prefixed u32 list is either a complete sequence or a sorted teacher support plus target. */
export [[nodiscard]] auto read_corpus(std::span<std::byte const> input) -> core::Result<std::vector<Sequence>, Error> {
	auto const take = [&](std::size_t max_count, Fault fault) -> core::Result<std::vector<std::uint32_t>, Error> {
		if (input.size() < sizeof(std::uint32_t)) { return std::unexpected(Error{.fault = fault}); }
		auto const n = core::read_le<std::uint32_t>(input, 0);
		input = input.subspan(sizeof(n));
		if (n == 0 || n > max_count || n > input.size() / sizeof(n)) { return std::unexpected(Error{.fault = fault}); }
		auto list = core::decode_le_vec<std::uint32_t>(input.first(n * sizeof(n)));
		input = input.subspan(n * sizeof(n));
		return list;
	};
	auto result = std::vector<Sequence>{};
	do {
		auto tokens = take(model::max_positions, Fault::Tokens);
		if (!tokens || tokens->size() < 2 || std::ranges::max(*tokens) >= model::sampled_vocabulary) {
			return std::unexpected(Error{.fault = Fault::Tokens});
		}
		auto rows = std::vector<std::vector<std::uint32_t>>{};
		rows.reserve(tokens->size() - 1);
		for (auto const next : std::span{*tokens}.subspan(1)) {
			auto support = take(model::vocab, Fault::Support);
			if (!support || support->back() >= model::vocab ||
			    std::ranges::adjacent_find(*support, std::greater_equal{}) != support->end() || !std::ranges::binary_search(*support, next)) {
				return std::unexpected(Error{.fault = Fault::Support});
			}
			rows.push_back(*std::move(support));
		}
		tokens->pop_back();
		result.push_back({.prefix = *std::move(tokens), .support = std::move(rows)});
	} while (!input.empty());
	return result;
}

/** Both shards contribute to the partition function, even when no requested ID belongs to one of them. */
export [[nodiscard]] auto logprobs(std::span<float const, model::vocab> logits, std::span<std::uint32_t const> support)
    -> core::Result<std::vector<double>, Error> {
	auto peak = -std::numeric_limits<double>::infinity();
	for (auto const v : logits) {
		if (!std::isfinite(v)) { return std::unexpected(Error{.fault = Fault::Logits}); }
		peak = std::max(peak, static_cast<double>(v));
	}
	auto total = 0.0;
	for (auto const v : logits) { total += std::exp(static_cast<double>(v) - peak); }
	auto const scale = std::log(total);
	auto out = std::vector<double>{};
	out.reserve(support.size());
	for (auto const id : support) {
		if (id >= logits.size()) { return std::unexpected(Error{.fault = Fault::Support}); }
		out.push_back((static_cast<double>(logits[id]) - peak) - scale);
	}
	return out;
}

}
