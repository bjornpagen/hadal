// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:policy;

import std;
import engine.core;
import engine.grammar;
import engine.model;
import :sam;

namespace engine::spec {

export enum class Dflash2Availability : std::uint8_t { Available, Unavailable };
export enum class DraftSource : std::uint8_t { Dflash2, SuffixWide, GrammarJumpForward, None };

export struct JumpForwardPlan { std::vector<Token> tokens; };
export struct SuffixWidePlan { std::vector<Token> tokens; };
export struct Dflash2Plan { std::uint8_t draft_depth; };
export struct NoDraftPlan {};

export using DraftPlan = std::variant<Dflash2Plan, SuffixWidePlan, JumpForwardPlan, NoDraftPlan>;

export [[nodiscard]] constexpr auto draft_source(DraftPlan const& plan) -> DraftSource {
	return core::match(
	    plan,
	    [](Dflash2Plan const&) { return DraftSource::Dflash2; },
	    [](SuffixWidePlan const&) { return DraftSource::SuffixWide; },
	    [](JumpForwardPlan const&) { return DraftSource::GrammarJumpForward; },
	    [](NoDraftPlan const&) { return DraftSource::None; });
}

export [[nodiscard]] constexpr auto draft_count(DraftPlan const& plan) -> std::size_t {
	return core::match(
	    plan,
	    [](Dflash2Plan const& p) { return std::size_t{p.draft_depth}; },
	    [](NoDraftPlan const&) { return std::size_t{0}; },
	    [](auto const& p) { return p.tokens.size(); });
}

export struct StepContext {
	std::size_t active_streams;
	std::size_t verify_row_budget;
	Dflash2Availability dflash2;
};

export struct ActiveGrammarView {
	grammar::Matcher& matcher;
	grammar::Vocabulary const& vocabulary;

	// Lookahead may fail midway through a token. Restore only committed positions, and never mask an earlier failure.
	[[nodiscard]] auto probe(auto inspect) const {
		auto const before = matcher.committed();
		auto result = inspect(matcher);
		matcher.rollback(matcher.committed() - before);
		if (result) {
			if (auto anchor = matcher.mask(vocabulary); !anchor) { result = std::unexpected(anchor.error()); }
		}
		return result;
	}
};

// @limitKind provisional
// @guards Only DFlash2 has a tunable depth. Grammar and suffix lengths follow the actual legal proposal.
// @measure Accepted tokens per step and wall time on the target machine.
class AcceptanceTracker {
public:
	auto observe(DraftSource source, std::size_t accepted) -> void {
		plain_steps_ = source == DraftSource::None ? plain_steps_ + 1 : 0;
		if (source == DraftSource::Dflash2) {
			++observations_;
			accepted_ = std::lerp(accepted_, static_cast<double>(accepted), 0.25);
		}
	}

	[[nodiscard]] auto dflash2(std::size_t limit) const -> DraftPlan {
		// A poor acceptance run warrants an occasional new observation when the continuation changes.
		if (observations_ >= 4 && accepted_ < 0.60 && plain_steps_ < 16) { return NoDraftPlan{}; }
		constexpr auto max_depth = model::df2_block_size - 1;
		static_assert(max_depth > 0 && max_depth < model::max_verify_rows);
		auto const upper = std::min(limit, max_depth);
		core::invariant(upper > 0);
		auto const depth = std::clamp(std::ceil(accepted_ + 1.0), 1.0, static_cast<double>(upper));
		return Dflash2Plan{.draft_depth = static_cast<std::uint8_t>(depth)};
	}

private:
	double accepted_ = 4.0;
	std::size_t observations_ = 0;
	std::size_t plain_steps_ = 0;
};

/** Speculative validation must leave both the parser and its current mask at the original anchor. */
[[nodiscard]] auto legal_prefix(ActiveGrammarView grammar, std::span<Token const> prefix, std::span<Token const> candidates)
    -> core::Result<std::size_t, grammar::MatchError> {
	return grammar.probe([&](grammar::Matcher& matcher) -> core::Result<std::size_t, grammar::MatchError> {
		for (auto const token : prefix) {
			if (auto const step = matcher.advance(grammar.vocabulary, token); !step) { return std::unexpected(step.error()); }
		}
		auto legal = 0UZ;
		for (auto const token : candidates) {
			if (matcher.ended()) { break; }
			auto const mask = matcher.mask(grammar.vocabulary);
			if (!mask) { return std::unexpected(mask.error()); }
			if (!mask->allows(token)) { break; }
			if (auto const step = matcher.advance(grammar.vocabulary, token); !step) { return std::unexpected(step.error()); }
			++legal;
		}
		return legal;
	});
}

}
