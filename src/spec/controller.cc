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

export enum class RingSyncMode : std::uint8_t { Current, AppendDeferred, RebuildWindow };
export enum class PromptRingState : std::uint8_t { Synced, Deferred };
export enum class BonusToken : std::uint8_t { Included, OmittedOnStop };
export enum class DflashRingUpdate : std::uint8_t { Synced, Deferred };

export struct DflashCatchup {
	std::uint32_t deferred_tap_tokens;
	std::uint32_t ring_inject_tokens;
	RingSyncMode sync_mode;

	[[nodiscard]] constexpr auto operator==(DflashCatchup const&) const -> bool = default;
};

export enum class ControllerFault : std::uint8_t {
	InvalidSuffixConfig, InvalidPolicyConfig, ZeroSuffixContextTokens, StepAlreadyInFlight, NoStepInFlight,
	OutcomeSourceMismatch, OutcomeDraftCountMismatch, AcceptedExceedsDrafted, CommittedCountMismatch,
	TokenOutOfRange, SuffixFailed, PolicyFailed
};

/** Typed underlying fault cause attached to `ControllerError`, making conflicting nested faults unrepresentable. */
export using ControllerCause = std::variant<std::monostate, SuffixFault, PolicyError>;

export struct [[nodiscard]] ControllerError {
	ControllerFault fault;
	ControllerCause cause = std::monostate{};

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case ControllerFault::InvalidSuffixConfig:
		case ControllerFault::InvalidPolicyConfig:
		case ControllerFault::ZeroSuffixContextTokens:
		case ControllerFault::StepAlreadyInFlight:
		case ControllerFault::NoStepInFlight:
		case ControllerFault::OutcomeSourceMismatch:
		case ControllerFault::OutcomeDraftCountMismatch:
		case ControllerFault::AcceptedExceedsDrafted:
		case ControllerFault::CommittedCountMismatch:
		case ControllerFault::TokenOutOfRange:
		case ControllerFault::SuffixFailed:
		case ControllerFault::PolicyFailed:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(ControllerError const&) const -> bool = default;
};

static_assert(core::Classified<ControllerError>);

[[nodiscard]] constexpr auto controller_err(ControllerFault fault) -> std::unexpected<ControllerError> {
	return std::unexpected(ControllerError{.fault = fault});
}

[[nodiscard]] constexpr auto controller_err(ControllerFault fault, ControllerCause cause) -> std::unexpected<ControllerError> {
	return std::unexpected(ControllerError{.fault = fault, .cause = cause});
}

export struct ControllerConfig {
	SuffixConfig suffix;
	PolicyConfig policy;
	std::size_t suffix_context_tokens;

	[[nodiscard]] constexpr auto operator==(ControllerConfig const&) const -> bool = default;
};

export [[nodiscard]] auto validate_controller_config(ControllerConfig const& config) -> core::Result<void, ControllerError> {
	if (auto const suffix_ok = validate_suffix_config(config.suffix); !suffix_ok) {
		return controller_err(ControllerFault::InvalidSuffixConfig, suffix_ok.error().fault);
	}
	if (auto const policy_ok = validate_policy_config(config.policy); !policy_ok) {
		return controller_err(ControllerFault::InvalidPolicyConfig, policy_ok.error());
	}
	if (config.suffix_context_tokens == 0) {
		return controller_err(ControllerFault::ZeroSuffixContextTokens);
	}
	return {};
}

/** @limitKind provisional @guards Suffix lookback width & provisional suffix/policy thresholds @measure Live 2x 3090 tok/s. */
export [[nodiscard]] auto provisional_controller_config(SamConfig sam) -> core::Result<ControllerConfig, ControllerError> {
	auto suffix = provisional_suffix_config(sam);
	if (!suffix) {
		return controller_err(ControllerFault::InvalidSuffixConfig, suffix.error().fault);
	}
	return ControllerConfig{.suffix = *suffix, .policy = provisional_policy_config(), .suffix_context_tokens = model::max_verify_rows};
}

export struct PlannedStep {
	DraftPlan plan;
	DflashCatchup dflash_catchup;

	[[nodiscard]] auto operator==(PlannedStep const&) const -> bool = default;
};

export struct VerifiedOutcome {
	DraftSource source;
	std::size_t drafted_count;
	std::size_t accepted_drafts;
	BonusToken bonus;
	std::vector<Token> committed_tokens;

	[[nodiscard]] auto operator==(VerifiedOutcome const&) const -> bool = default;
};

[[nodiscard]] constexpr auto saturating_add_u32(std::uint32_t current, std::size_t delta) -> std::uint32_t {
	constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
	return delta >= std::size_t{limit - current} ? limit : current + core::narrow<std::uint32_t>(delta);
}

[[nodiscard]] constexpr auto compute_catchup(std::uint32_t deferred) -> DflashCatchup {
	constexpr auto window = core::narrow<std::uint32_t>(model::df2_window);
	auto const mode = deferred == 0 ? RingSyncMode::Current
	                                : (deferred >= window ? RingSyncMode::RebuildWindow : RingSyncMode::AppendDeferred);
	return DflashCatchup{.deferred_tap_tokens = deferred, .ring_inject_tokens = std::min(deferred, window), .sync_mode = mode};
}

/** Per-request speculation state machine owning `SuffixDrafter`, `AcceptanceTracker`, and deferred DFlash2 ring counter. */
export class SpecController {
public:
	[[nodiscard]] static auto make(ControllerConfig config) -> core::Result<SpecController, ControllerError> {
		auto const valid = validate_controller_config(config);
		return valid ? core::Result<SpecController, ControllerError>{SpecController{
		                   config, SuffixDrafter::make(config.suffix).value(), AcceptanceTracker::make(config.policy).value()}}
		             : std::unexpected(valid.error());
	}

	auto reserve() -> void {
		drafter_.reserve();
	}

	[[nodiscard]] auto ingest_prompt(tokenizer::Tokenizer const& tokenizer, std::span<Token const> prompt_tokens,
	                                 PromptRingState ring_state) -> core::Result<void, ControllerError> {
		return ingest_prompt_impl(tokenizer, prompt_tokens, ring_state);
	}

	[[nodiscard]] auto ingest_prompt_raw(std::span<Token const> prompt_tokens, PromptRingState ring_state)
	    -> core::Result<void, ControllerError> {
		return ingest_prompt_impl(std::nullopt, prompt_tokens, ring_state);
	}

	[[nodiscard]] auto plan_step(tokenizer::Tokenizer const& tokenizer, StepContext ctx, std::optional<ActiveGrammarView> active_grammar)
	    -> core::Result<PlannedStep, ControllerError> {
		return plan_step_impl(tokenizer, ctx, active_grammar);
	}

	[[nodiscard]] auto plan_step_raw(StepContext ctx, std::optional<ActiveGrammarView> active_grammar)
	    -> core::Result<PlannedStep, ControllerError> {
		return plan_step_impl(std::nullopt, ctx, active_grammar);
	}

	[[nodiscard]] auto on_verified(tokenizer::Tokenizer const& tokenizer, VerifiedOutcome const& outcome)
	    -> core::Result<void, ControllerError> {
		return on_verified_impl(tokenizer, outcome);
	}

	[[nodiscard]] auto on_verified_raw(VerifiedOutcome const& outcome) -> core::Result<void, ControllerError> {
		return on_verified_impl(std::nullopt, outcome);
	}

	auto cancel_in_flight() -> void {
		phase_ = Ready{};
	}

	auto mark_dflash2_synced() -> void {
		deferred_tap_tokens_ = 0;
	}

	[[nodiscard]] auto deferred_tap_tokens() const -> std::uint32_t {
		return deferred_tap_tokens_;
	}

	[[nodiscard]] auto dflash_catchup() const -> DflashCatchup {
		return compute_catchup(deferred_tap_tokens_);
	}

	[[nodiscard]] auto in_flight() const -> bool {
		return std::holds_alternative<InFlight>(phase_);
	}

	[[nodiscard]] auto tracker() const -> AcceptanceTracker const& {
		return tracker_;
	}

private:
	struct Ready {};

	struct InFlight {
		DraftSource source;
		std::size_t drafted_count;
		DflashRingUpdate ring_update;
	};

	using Phase = std::variant<Ready, InFlight>;

	SpecController(ControllerConfig config, SuffixDrafter drafter, AcceptanceTracker tracker)
	    : config_{config}, drafter_{std::move(drafter)}, tracker_{std::move(tracker)} {}

	[[nodiscard]] auto ingest_prompt_impl(std::optional<tokenizer::Tokenizer const&> tokenizer, std::span<Token const> prompt_tokens,
	                                      PromptRingState ring_state) -> core::Result<void, ControllerError> {
		if (std::holds_alternative<InFlight>(phase_)) {
			return controller_err(ControllerFault::StepAlreadyInFlight);
		}
		if (auto const ok = drafter_.ingest_with(tokenizer, prompt_tokens); !ok) {
			return controller_err(ControllerFault::SuffixFailed, ok.error().fault);
		}
		deferred_tap_tokens_ = ring_state == PromptRingState::Synced ? 0 : saturating_add_u32(deferred_tap_tokens_, prompt_tokens.size());
		return {};
	}

	[[nodiscard]] auto plan_step_impl(std::optional<tokenizer::Tokenizer const&> tokenizer, StepContext ctx,
	                                  std::optional<ActiveGrammarView> active_grammar) -> core::Result<PlannedStep, ControllerError> {
		if (std::holds_alternative<InFlight>(phase_)) {
			return controller_err(ControllerFault::StepAlreadyInFlight);
		}
		auto suffix_proposal = SuffixProposal{};
		if (ctx.active_streams == 1 && ctx.verify_row_budget > 1 && ctx.verify_row_budget <= model::max_verify_rows) {
			auto const q = SuffixQuery{.max_draft_tokens = std::min(ctx.verify_row_budget - 1, max_wide_draft_tokens),
			                           .max_context_tokens = config_.suffix_context_tokens};
			auto proposed = drafter_.propose_with(tokenizer, {}, q);
			if (!proposed) {
				return controller_err(ControllerFault::SuffixFailed, proposed.error().fault);
			}
			suffix_proposal = std::move(*proposed);
		}
		auto ext_error = std::optional<SuffixFault>{};
		auto selected = select_plan_with_extension(
		    tracker_, ctx, suffix_proposal, active_grammar, [&](std::span<Token const> forced, std::size_t max_append) -> std::vector<Token> {
			    auto ext = drafter_.propose_with(tokenizer, forced,
			                                     {.max_draft_tokens = max_append, .max_context_tokens = config_.suffix_context_tokens});
			    if (!ext) {
				    ext_error = ext.error().fault;
				    return {};
			    }
			    return std::move(ext->tokens);
		    });
		if (ext_error) {
			return controller_err(ControllerFault::SuffixFailed, *ext_error);
		}
		if (!selected) {
			return controller_err(ControllerFault::PolicyFailed, selected.error());
		}
		auto const ring_update = core::match(
		    *selected, [](Dflash2Plan const&) { return DflashRingUpdate::Synced; },
		    [](SuffixWidePlan const& wide) {
			    return wide.dflash_defer == LazyDflashDefer::Update ? DflashRingUpdate::Synced : DflashRingUpdate::Deferred;
		    },
		    [](auto const&) { return DflashRingUpdate::Deferred; });
		auto const catchup = ring_update == DflashRingUpdate::Synced
		                         ? compute_catchup(deferred_tap_tokens_)
		                         : DflashCatchup{.deferred_tap_tokens = deferred_tap_tokens_,
		                                         .ring_inject_tokens = 0,
		                                         .sync_mode = RingSyncMode::Current};
		phase_ = InFlight{.source = draft_source(*selected), .drafted_count = draft_count(*selected), .ring_update = ring_update};
		return PlannedStep{.plan = std::move(*selected), .dflash_catchup = catchup};
	}

	[[nodiscard]] auto on_verified_impl(std::optional<tokenizer::Tokenizer const&> tokenizer, VerifiedOutcome const& outcome)
	    -> core::Result<void, ControllerError> {
		auto const flight = core::alternative<InFlight>(phase_);
		if (!flight) {
			return controller_err(ControllerFault::NoStepInFlight);
		}
		auto const expected = outcome.bonus == BonusToken::Included
		                          ? std::optional<std::size_t>{outcome.accepted_drafts + 1}
		                          : (outcome.accepted_drafts == 0 ? std::nullopt : std::optional<std::size_t>{outcome.accepted_drafts});
		auto const out_of_range = std::ranges::any_of(outcome.committed_tokens, [](Token tok) { return std::size_t{tok} >= model::vocab; });
		if (auto const valid = check_all<ControllerError>(std::array<std::pair<bool, ControllerFault>, 5>{{
		        {outcome.source != flight->source, ControllerFault::OutcomeSourceMismatch},
		        {outcome.drafted_count != flight->drafted_count, ControllerFault::OutcomeDraftCountMismatch},
		        {outcome.accepted_drafts > outcome.drafted_count, ControllerFault::AcceptedExceedsDrafted},
		        {!expected || outcome.committed_tokens.size() != *expected, ControllerFault::CommittedCountMismatch},
		        {out_of_range, ControllerFault::TokenOutOfRange},
		    }});
		    !valid) {
			return std::unexpected(valid.error());
		}
		if (auto const ok = drafter_.ingest_with(tokenizer, outcome.committed_tokens); !ok) {
			return controller_err(ControllerFault::SuffixFailed, ok.error().fault);
		}
		tracker_.observe(outcome.source, outcome.drafted_count, outcome.accepted_drafts);
		deferred_tap_tokens_ = flight->ring_update == DflashRingUpdate::Synced
		                           ? 0
		                           : saturating_add_u32(deferred_tap_tokens_, outcome.committed_tokens.size());
		phase_ = Ready{};
		return {};
	}

	ControllerConfig config_;
	SuffixDrafter drafter_;
	AcceptanceTracker tracker_;
	Phase phase_;
	std::uint32_t deferred_tap_tokens_ = 0;
};

}
