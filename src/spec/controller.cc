// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:controller;

import std;
import engine.core;
import engine.grammar;
import engine.model;
import engine.tokenizer;
import :policy;
import :sam;
import :suffix;

namespace engine::spec {

export enum class BonusToken : std::uint8_t { Included, OmittedOnStop };

export enum class ControllerFault : std::uint8_t {
	InvalidSuffixConfig, ZeroSuffixContextTokens, InvalidStepContext,
	AcceptedExceedsDrafted, CommittedCountMismatch,
	TokenOutOfRange, SuffixFailed, GrammarMatchFailed
};

export struct [[nodiscard]] ControllerError {
	ControllerFault fault;
	std::variant<std::monostate, SuffixFault, grammar::MatchFault> cause = std::monostate{};
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] constexpr auto operator==(ControllerError const&) const -> bool = default;
};

static_assert(core::Classified<ControllerError>);

[[nodiscard]] constexpr auto grammar_error(grammar::MatchError error) -> std::unexpected<ControllerError> {
	return std::unexpected(ControllerError{.fault = ControllerFault::GrammarMatchFailed, .cause = error.fault});
}

[[nodiscard]] constexpr auto suffix_error(SuffixError error) -> ControllerError {
	return {.fault = ControllerFault::SuffixFailed, .cause = error.fault};
}

export struct ControllerConfig {
	SuffixConfig suffix;
	std::size_t suffix_context_tokens;
};

export [[nodiscard]] auto provisional_controller_config(SamConfig sam) -> core::Result<ControllerConfig, ControllerError> {
	auto suffix = provisional_suffix_config(sam);
	if (!suffix) {
		return std::unexpected(ControllerError{.fault = ControllerFault::InvalidSuffixConfig, .cause = suffix.error().fault});
	}
	return ControllerConfig{.suffix = *suffix, .suffix_context_tokens = model::max_verify_rows};
}

export struct VerifiedOutcome {
	std::size_t accepted_drafts;
	BonusToken bonus;
	std::vector<Token> committed_tokens;
};

/** Planning leaves no pending state. Only the scheduler-owned row can advance the suffix history. */
export class SpecController {
public:
	[[nodiscard]] static auto make(ControllerConfig config) -> core::Result<SpecController, ControllerError> {
		if (config.suffix_context_tokens == 0) {
			return std::unexpected(ControllerError{.fault = ControllerFault::ZeroSuffixContextTokens});
		}
		auto drafter = SuffixDrafter::make(config.suffix);
		if (!drafter) {
			return std::unexpected(ControllerError{.fault = ControllerFault::InvalidSuffixConfig, .cause = drafter.error().fault});
		}
		return SpecController{*std::move(drafter), config.suffix_context_tokens};
	}

	[[nodiscard]] auto ingest_prompt(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens)
	    -> core::Result<void, ControllerError> {
		return drafter_.ingest(tokenizer, tokens).transform_error(suffix_error);
	}

	[[nodiscard]] auto on_verified(tokenizer::Tokenizer const& tokenizer, DraftSource source, std::size_t drafted, VerifiedOutcome const& outcome)
	    -> core::Result<void, ControllerError> {
		auto const committed = outcome.accepted_drafts + (outcome.bonus == BonusToken::Included ? 1UZ : 0UZ);
		auto const out_of_range = std::ranges::any_of(outcome.committed_tokens, [](Token tok) { return tok >= model::vocab; });
		auto const valid = check_all<ControllerError>(std::array<std::pair<bool, ControllerFault>, 3>{{
		    {outcome.accepted_drafts > drafted, ControllerFault::AcceptedExceedsDrafted},
		    {committed == 0 || outcome.committed_tokens.size() != committed, ControllerFault::CommittedCountMismatch},
		    {out_of_range, ControllerFault::TokenOutOfRange},
		}});
		if (!valid) { return valid; }
		auto const ingested = drafter_.ingest(tokenizer, outcome.committed_tokens);
		if (!ingested) { return std::unexpected(suffix_error(ingested.error())); }
		tracker_.observe(source, outcome.accepted_drafts);
		return {};
	}

	[[nodiscard]] auto plan_step(tokenizer::Tokenizer const& tokenizer, StepContext ctx, std::optional<ActiveGrammarView> grammar)
	    -> core::Result<DraftPlan, ControllerError> {
		if (ctx.active_streams == 0 || ctx.verify_row_budget == 0 || ctx.verify_row_budget > model::max_verify_rows) {
			return std::unexpected(ControllerError{.fault = ControllerFault::InvalidStepContext});
		}
		auto const room = ctx.verify_row_budget - 1;
		if (room == 0 || (grammar && grammar->matcher.ended())) { return NoDraftPlan{}; }
		auto const propose = [&](std::span<Token const> prefix) {
			return drafter_.propose(tokenizer, prefix, {.max_draft_tokens = room - prefix.size(), .max_context_tokens = lookback_});
		};
		// Forced tokens are legal across slots. Only ask for a suffix after discovering the actual forced prefix.
		if (grammar) {
			auto forced = grammar->matcher.forced_chain(grammar->vocabulary, room);
			if (!forced) { return grammar_error(forced.error()); }
			if (!forced->empty()) {
				if (forced->size() < room) {
					auto continuation = propose(*forced);
					if (!continuation) { return std::unexpected(suffix_error(continuation.error())); }
					if (!continuation->tokens.empty()) {
						auto const legal = legal_prefix(*grammar, *forced, continuation->tokens);
						if (!legal) { return grammar_error(legal.error()); }
						forced->append_range(std::span{continuation->tokens}.first(*legal));
					}
				}
				return JumpForwardPlan{.tokens = *std::move(forced)};
			}
		}
		if (ctx.active_streams != 1) { return NoDraftPlan{}; }
		// @limitKind provisional
		// @guards Suffix acceptance at widths beyond a DFlash2 block.
		// @measure Coding and structured-output throughput on the target cards.
		constexpr auto wide_confidence_threshold = 0.65;
		if (room >= model::df2_block_size) {
			auto suffix = propose({});
			if (!suffix) { return std::unexpected(suffix_error(suffix.error())); }
			auto& tokens = suffix->tokens;
			if (tokens.size() >= model::df2_block_size && suffix->confidence >= wide_confidence_threshold) {
				if (grammar) {
					auto const legal = legal_prefix(*grammar, {}, tokens);
					if (!legal) { return grammar_error(legal.error()); }
					tokens.resize(*legal);
				}
				if (tokens.size() >= model::df2_block_size) { return SuffixWidePlan{.tokens = std::move(tokens)}; }
			}
		}
		if (ctx.dflash2 == Dflash2Availability::Unavailable) { return NoDraftPlan{}; }
		// The next grammar mask depends on the first proposal. End decisions belong to the target sampler.
		if (grammar) {
			if (grammar->matcher.accepting() || std::ranges::all_of(grammar->matcher.rows_u32(), [](auto word) { return word == 0; })) {
				return NoDraftPlan{};
			}
			return tracker_.dflash2(1);
		}
		return tracker_.dflash2(room);
	}

private:
	SpecController(SuffixDrafter drafter, std::size_t lookback) : drafter_{std::move(drafter)}, lookback_{lookback} {}

	SuffixDrafter drafter_;
	std::size_t lookback_;
	AcceptanceTracker tracker_;
};

}
