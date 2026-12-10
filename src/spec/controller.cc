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

/** How DFlash2's `W = model::df2_window` sliding-window KV ring must be synchronized before drafting. */
export enum class RingSyncMode : std::uint8_t {
	/** Ring already reflects every committed token (`deferred_tap_tokens == 0`). */
	Current,
	/** Append `ring_inject_tokens` deferred target taps onto the existing ring. */
	AppendDeferred,
	/** Deferred gap reached or exceeded `model::df2_window`; overwrite the ring with the latest window only. */
	RebuildWindow,
};

/** Whether prompt prefill already populated DFlash2's sliding-window KV ring. */
export enum class PromptRingState : std::uint8_t {
	Synced,
	Deferred,
};

/** Whether a verification step also committed a target bonus token after the accepted draft prefix. */
export enum class BonusToken : std::uint8_t {
	Included,
	OmittedOnStop,
};

/** Whether the in-flight step updates DFlash2's KV ring or defers tap ingestion. */
export enum class DflashRingUpdate : std::uint8_t {
	Synced,
	Deferred,
};

/** Exact DFlash2 KV-ring catch-up required when resuming DFlash2 after deferred Wide-64, Jump-Forward, or MTP steps. */
export struct DflashCatchup {
	/** Total tokens committed since DFlash2's ring was last synchronized (saturated to uint32_t max). */
	std::uint32_t deferred_tap_tokens;
	/** Number of trailing target taps to inject into the ring (`min(deferred_tap_tokens, model::df2_window)`). */
	std::uint32_t ring_inject_tokens;
	RingSyncMode sync_mode;

	[[nodiscard]] constexpr auto operator==(DflashCatchup const&) const -> bool = default;
};

/** Why `SpecController` construction, prompt ingestion, planning, or verification settlement failed. */
export enum class ControllerFault : std::uint8_t {
	InvalidSuffixConfig,
	InvalidPolicyConfig,
	ZeroSuffixContextTokens,
	StepAlreadyInFlight,
	NoStepInFlight,
	OutcomeSourceMismatch,
	OutcomeDraftCountMismatch,
	AcceptedExceedsDrafted,
	CommittedCountMismatch,
	TokenOutOfRange,
	SuffixFailed,
	PolicyFailed,
};

export struct [[nodiscard]] ControllerError {
	ControllerFault fault;
	std::optional<SuffixFault> suffix_fault;
	std::optional<PolicyFault> policy_fault;
	std::optional<grammar::MatchFault> grammar_fault;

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

/** Explicit caller-supplied configuration for one per-request `SpecController`. */
export struct ControllerConfig {
	SuffixConfig suffix;
	PolicyConfig policy;
	/** Maximum trailing tokens examined when querying `SuffixDrafter` (`>= 1`). */
	std::size_t suffix_context_tokens;

	[[nodiscard]] constexpr auto operator==(ControllerConfig const&) const -> bool = default;
};

[[nodiscard]] constexpr auto controller_error(ControllerFault fault) -> ControllerError {
	return ControllerError{
	    .fault = fault,
	    .suffix_fault = std::nullopt,
	    .policy_fault = std::nullopt,
	    .grammar_fault = std::nullopt,
	};
}

/** Validates `ControllerConfig` at the caller boundary. */
export [[nodiscard]] auto validate_controller_config(ControllerConfig const& config) -> core::Result<void, ControllerError> {
	if (auto const suffix_ok = validate_suffix_config(config.suffix); !suffix_ok) {
		return std::unexpected(ControllerError{
		    .fault = ControllerFault::InvalidSuffixConfig,
		    .suffix_fault = suffix_ok.error().fault,
		    .policy_fault = std::nullopt,
		    .grammar_fault = std::nullopt,
		});
	}
	if (auto const policy_ok = validate_policy_config(config.policy); !policy_ok) {
		return std::unexpected(ControllerError{
		    .fault = ControllerFault::InvalidPolicyConfig,
		    .suffix_fault = std::nullopt,
		    .policy_fault = policy_ok.error().fault,
		    .grammar_fault = policy_ok.error().grammar_fault,
		});
	}
	if (config.suffix_context_tokens == 0) {
		return std::unexpected(controller_error(ControllerFault::ZeroSuffixContextTokens));
	}
	return {};
}

/**
 * Provisional baseline `ControllerConfig` pairing `provisional_suffix_config` and `provisional_policy_config`.
 * @limitKind provisional
 * @guards Suffix query lookback width (`model::max_verify_rows`) and all provisional suffix/policy thresholds.
 * @measure Live 2x 3090 end-to-end tok/s and suffix query latency across 64K-1M coding sessions.
 */
export [[nodiscard]] auto provisional_controller_config(SamConfig sam) -> core::Result<ControllerConfig, ControllerError> {
	auto suffix = provisional_suffix_config(sam);
	if (!suffix) {
		return std::unexpected(ControllerError{
		    .fault = ControllerFault::InvalidSuffixConfig,
		    .suffix_fault = suffix.error().fault,
		    .policy_fault = std::nullopt,
		    .grammar_fault = std::nullopt,
		});
	}
	auto const config = ControllerConfig{
	    .suffix = *suffix,
	    .policy = provisional_policy_config(),
	    .suffix_context_tokens = model::max_verify_rows,
	};
	if (auto const valid = validate_controller_config(config); !valid) {
		return std::unexpected(valid.error());
	}
	return config;
}

/** Output of `SpecController::plan_step`: the chosen `DraftPlan` and any DFlash2 ring catch-up required. */
export struct PlannedStep {
	DraftPlan plan;
	DflashCatchup dflash_catchup;

	[[nodiscard]] auto operator==(PlannedStep const&) const -> bool = default;
};

/**
 * Verification settlement reported back from the GPU target verify pass. Owning so it can cross async/sender
 * boundaries cleanly.
 */
export struct VerifiedOutcome {
	/** Speculative tier that executed (must match the in-flight plan). */
	DraftSource source;
	/** Number of draft tokens proposed by the plan (`0` for `NoDraftPlan`). */
	std::size_t drafted_count;
	/** Number of proposed draft tokens accepted by target verification (`<= drafted_count`). */
	std::size_t accepted_drafts;
	/** Whether a bonus target token follows the accepted draft prefix. */
	BonusToken bonus;
	/** All newly committed tokens in order: accepted drafts followed by the bonus token when `BonusToken::Included`. */
	std::vector<Token> committed_tokens;

	[[nodiscard]] auto operator==(VerifiedOutcome const&) const -> bool = default;
};

[[nodiscard]] constexpr auto saturating_add_u32(std::uint32_t current, std::size_t delta) -> std::uint32_t {
	auto constexpr limit = std::numeric_limits<std::uint32_t>::max();
	auto const room = std::size_t{limit - current};
	if (delta >= room) {
		return limit;
	}
	return current + core::narrow<std::uint32_t>(delta);
}

[[nodiscard]] constexpr auto compute_catchup(std::uint32_t deferred) -> DflashCatchup {
	if (deferred == 0) {
		return DflashCatchup{
		    .deferred_tap_tokens = 0,
		    .ring_inject_tokens = 0,
		    .sync_mode = RingSyncMode::Current,
		};
	}
	auto constexpr window = core::narrow<std::uint32_t>(model::df2_window);
	if (deferred >= window) {
		return DflashCatchup{
		    .deferred_tap_tokens = deferred,
		    .ring_inject_tokens = window,
		    .sync_mode = RingSyncMode::RebuildWindow,
		};
	}
	return DflashCatchup{
	    .deferred_tap_tokens = deferred,
	    .ring_inject_tokens = deferred,
	    .sync_mode = RingSyncMode::AppendDeferred,
	};
}

/**
 * Per-request speculation state machine owning `SuffixDrafter v5`, `AcceptanceTracker`, the in-flight step phase, and
 * the deferred DFlash2 `W = 2048` KV-ring catch-up counter.
 */
export class SpecController {
public:
	[[nodiscard]] static auto make(ControllerConfig config) -> core::Result<SpecController, ControllerError> {
		if (auto const valid = validate_controller_config(config); !valid) {
			return std::unexpected(valid.error());
		}
		auto drafter = SuffixDrafter::make(config.suffix);
		if (!drafter) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::InvalidSuffixConfig,
			    .suffix_fault = drafter.error().fault,
			    .policy_fault = std::nullopt,
			    .grammar_fault = std::nullopt,
			});
		}
		auto tracker = AcceptanceTracker::make(config.policy);
		if (!tracker) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::InvalidPolicyConfig,
			    .suffix_fault = std::nullopt,
			    .policy_fault = tracker.error().fault,
			    .grammar_fault = tracker.error().grammar_fault,
			});
		}
		return SpecController{config, std::move(*drafter), std::move(*tracker)};
	}

	/** Pre-allocates the full worst-case SAM arenas before entering the steady-state serving loop. */
	auto reserve() -> void {
		drafter_.reserve();
	}

	/** Ingests prompt tokens across all three synchronized SAM views and initializes deferred DFlash2 ring state. */
	[[nodiscard]] auto ingest_prompt(tokenizer::Tokenizer const& tokenizer, std::span<Token const> prompt_tokens,
	                                 PromptRingState ring_state) -> core::Result<void, ControllerError> {
		if (std::holds_alternative<InFlight>(phase_)) {
			return std::unexpected(controller_error(ControllerFault::StepAlreadyInFlight));
		}
		if (auto const ok = drafter_.ingest(tokenizer, prompt_tokens); !ok) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::SuffixFailed,
			    .suffix_fault = ok.error().fault,
			    .policy_fault = std::nullopt,
			    .grammar_fault = std::nullopt,
			});
		}
		apply_prompt_ring_state(prompt_tokens.size(), ring_state);
		return {};
	}

	/** Raw-SAM prompt ingestion without a tokenizer (updates raw SAM and deferred DFlash2 ring state). */
	[[nodiscard]] auto ingest_prompt_raw(std::span<Token const> prompt_tokens, PromptRingState ring_state)
	    -> core::Result<void, ControllerError> {
		if (std::holds_alternative<InFlight>(phase_)) {
			return std::unexpected(controller_error(ControllerFault::StepAlreadyInFlight));
		}
		if (auto const ok = drafter_.ingest_raw(prompt_tokens); !ok) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::SuffixFailed,
			    .suffix_fault = ok.error().fault,
			    .policy_fault = std::nullopt,
			    .grammar_fault = std::nullopt,
			});
		}
		apply_prompt_ring_state(prompt_tokens.size(), ring_state);
		return {};
	}

	/**
	 * Plans the next speculative step using full `SuffixDrafter v5` (Raw + JSON shadow + Diff shadow + Numeric),
	 * Grammar Jump-Forward with seamless suffix extension, and the adaptive 3-tier policy.
	 */
	[[nodiscard]] auto plan_step(tokenizer::Tokenizer const& tokenizer, StepContext ctx, std::optional<ActiveGrammarView> active_grammar)
	    -> core::Result<PlannedStep, ControllerError> {
		if (std::holds_alternative<InFlight>(phase_)) {
			return std::unexpected(controller_error(ControllerFault::StepAlreadyInFlight));
		}
		auto suffix_proposal = SuffixProposal{
		    .tokens = {},
		    .match_len = 0,
		    .frequency = 0,
		    .confidence = 0.0,
		    .chosen_width = std::nullopt,
		    .origin = CandidateOrigin::None,
		};
		if (ctx.active_streams == 1 && ctx.verify_row_budget > 1 && ctx.verify_row_budget <= model::max_verify_rows) {
			auto const query = SuffixQuery{
			    .max_draft_tokens = std::min(ctx.verify_row_budget - 1, max_wide_draft_tokens),
			    .max_context_tokens = config_.suffix_context_tokens,
			};
			auto proposed = drafter_.propose(tokenizer, query);
			if (!proposed) {
				return std::unexpected(ControllerError{
				    .fault = ControllerFault::SuffixFailed,
				    .suffix_fault = proposed.error().fault,
				    .policy_fault = std::nullopt,
				    .grammar_fault = std::nullopt,
				});
			}
			suffix_proposal = std::move(*proposed);
		}
		auto ext_error = std::optional<SuffixFault>{};
		auto selected = select_plan_with_extension(tracker_, ctx, suffix_proposal, active_grammar,
		                                           [&](std::span<Token const> forced, std::size_t max_append) -> std::vector<Token> {
			                                           auto const ext_query = SuffixQuery{
			                                               .max_draft_tokens = max_append,
			                                               .max_context_tokens = config_.suffix_context_tokens,
			                                           };
			                                           auto ext = drafter_.propose_after(tokenizer, forced, ext_query);
			                                           if (!ext) {
				                                           ext_error = ext.error().fault;
				                                           return {};
			                                           }
			                                           return std::move(ext->tokens);
		                                           });
		if (ext_error) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::SuffixFailed,
			    .suffix_fault = ext_error,
			    .policy_fault = std::nullopt,
			    .grammar_fault = std::nullopt,
			});
		}
		if (!selected) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::PolicyFailed,
			    .suffix_fault = std::nullopt,
			    .policy_fault = selected.error().fault,
			    .grammar_fault = selected.error().grammar_fault,
			});
		}
		return enter_in_flight(std::move(*selected));
	}

	/** Plans the next speculative step using raw-SAM proposals only (no tokenizer required). */
	[[nodiscard]] auto plan_step_raw(StepContext ctx, std::optional<ActiveGrammarView> active_grammar)
	    -> core::Result<PlannedStep, ControllerError> {
		if (std::holds_alternative<InFlight>(phase_)) {
			return std::unexpected(controller_error(ControllerFault::StepAlreadyInFlight));
		}
		auto suffix_proposal = SuffixProposal{
		    .tokens = {},
		    .match_len = 0,
		    .frequency = 0,
		    .confidence = 0.0,
		    .chosen_width = std::nullopt,
		    .origin = CandidateOrigin::None,
		};
		if (ctx.active_streams == 1 && ctx.verify_row_budget > 1 && ctx.verify_row_budget <= model::max_verify_rows) {
			auto const query = SuffixQuery{
			    .max_draft_tokens = std::min(ctx.verify_row_budget - 1, max_wide_draft_tokens),
			    .max_context_tokens = config_.suffix_context_tokens,
			};
			suffix_proposal = drafter_.propose_raw(query);
		}
		auto selected = select_plan_with_extension(tracker_, ctx, suffix_proposal, active_grammar,
		                                           [&](std::span<Token const> forced, std::size_t max_append) -> std::vector<Token> {
			                                           auto const ext_query = SuffixQuery{
			                                               .max_draft_tokens = max_append,
			                                               .max_context_tokens = config_.suffix_context_tokens,
			                                           };
			                                           return drafter_.propose_raw_after(forced, ext_query).tokens;
		                                           });
		if (!selected) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::PolicyFailed,
			    .suffix_fault = std::nullopt,
			    .policy_fault = selected.error().fault,
			    .grammar_fault = selected.error().grammar_fault,
			});
		}
		return enter_in_flight(std::move(*selected));
	}

	/**
	 * Settles a completed verification step atomically: validates `outcome`, ingests all committed tokens (accepted
	 * drafts + bonus token) into `SuffixDrafter v5`, updates EWMA acceptance, and updates `deferred_tap_tokens`.
	 */
	[[nodiscard]] auto on_verified(tokenizer::Tokenizer const& tokenizer, VerifiedOutcome const& outcome)
	    -> core::Result<void, ControllerError> {
		auto const flight = validate_outcome(outcome);
		if (!flight) {
			return std::unexpected(flight.error());
		}
		if (auto const ok = drafter_.ingest(tokenizer, outcome.committed_tokens); !ok) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::SuffixFailed,
			    .suffix_fault = ok.error().fault,
			    .policy_fault = std::nullopt,
			    .grammar_fault = std::nullopt,
			});
		}
		commit_settlement(*flight, outcome);
		return {};
	}

	/** Raw-SAM verification settlement without a tokenizer (updates raw SAM, EWMA, and `deferred_tap_tokens`). */
	[[nodiscard]] auto on_verified_raw(VerifiedOutcome const& outcome) -> core::Result<void, ControllerError> {
		auto const flight = validate_outcome(outcome);
		if (!flight) {
			return std::unexpected(flight.error());
		}
		if (auto const ok = drafter_.ingest_raw(outcome.committed_tokens); !ok) {
			return std::unexpected(ControllerError{
			    .fault = ControllerFault::SuffixFailed,
			    .suffix_fault = ok.error().fault,
			    .policy_fault = std::nullopt,
			    .grammar_fault = std::nullopt,
			});
		}
		commit_settlement(*flight, outcome);
		return {};
	}

	/** Aborts an unexecuted in-flight plan without mutating EWMA, SAM state, or `deferred_tap_tokens`. */
	auto cancel_in_flight() -> void {
		phase_ = Ready{};
	}

	/** Marks DFlash2's sliding-window KV ring as externally synchronized, resetting `deferred_tap_tokens` to zero. */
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

	[[nodiscard]] auto total_committed_tokens() const -> std::uint64_t {
		return total_committed_tokens_;
	}

	[[nodiscard]] auto tracker() const -> AcceptanceTracker const& {
		return tracker_;
	}

	[[nodiscard]] auto drafter() const -> SuffixDrafter const& {
		return drafter_;
	}

	[[nodiscard]] auto config() const -> ControllerConfig const& {
		return config_;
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

	auto apply_prompt_ring_state(std::size_t prompt_len, PromptRingState ring_state) -> void {
		total_committed_tokens_ += prompt_len;
		switch (ring_state) {
		case PromptRingState::Synced:
			deferred_tap_tokens_ = 0;
			return;
		case PromptRingState::Deferred:
			deferred_tap_tokens_ = saturating_add_u32(deferred_tap_tokens_, prompt_len);
			return;
		}
		std::unreachable();
	}

	struct RingUpdateVisitor {
		[[nodiscard]] constexpr auto operator()(Dflash2Plan const&) const -> DflashRingUpdate {
			return DflashRingUpdate::Synced;
		}

		[[nodiscard]] constexpr auto operator()(SuffixWidePlan const& wide) const -> DflashRingUpdate {
			return wide.dflash_defer == LazyDflashDefer::Update ? DflashRingUpdate::Synced : DflashRingUpdate::Deferred;
		}

		[[nodiscard]] constexpr auto operator()(JumpForwardPlan const&) const -> DflashRingUpdate {
			return DflashRingUpdate::Deferred;
		}

		[[nodiscard]] constexpr auto operator()(NativeMtpPlan const&) const -> DflashRingUpdate {
			return DflashRingUpdate::Deferred;
		}

		[[nodiscard]] constexpr auto operator()(NoDraftPlan const&) const -> DflashRingUpdate {
			return DflashRingUpdate::Deferred;
		}
	};

	[[nodiscard]] auto enter_in_flight(DraftPlan plan) -> PlannedStep {
		auto const source = draft_source(plan);
		auto const drafted = draft_count(plan);
		auto const ring_update = std::visit(RingUpdateVisitor{}, plan);
		auto const catchup = ring_update == DflashRingUpdate::Synced ? compute_catchup(deferred_tap_tokens_)
		                                                             : DflashCatchup{
		                                                                   .deferred_tap_tokens = deferred_tap_tokens_,
		                                                                   .ring_inject_tokens = 0,
		                                                                   .sync_mode = RingSyncMode::Current,
		                                                               };
		phase_ = InFlight{.source = source, .drafted_count = drafted, .ring_update = ring_update};
		return PlannedStep{.plan = std::move(plan), .dflash_catchup = catchup};
	}

	[[nodiscard]] auto validate_outcome(VerifiedOutcome const& outcome) const -> core::Result<InFlight, ControllerError> {
		auto const flight = core::alternative<InFlight>(phase_);
		if (!flight) {
			return std::unexpected(controller_error(ControllerFault::NoStepInFlight));
		}
		if (outcome.source != flight->source) {
			return std::unexpected(controller_error(ControllerFault::OutcomeSourceMismatch));
		}
		if (outcome.drafted_count != flight->drafted_count) {
			return std::unexpected(controller_error(ControllerFault::OutcomeDraftCountMismatch));
		}
		if (outcome.accepted_drafts > outcome.drafted_count) {
			return std::unexpected(controller_error(ControllerFault::AcceptedExceedsDrafted));
		}
		auto const expected_committed = [&] -> std::optional<std::size_t> {
			switch (outcome.bonus) {
			case BonusToken::Included:
				return outcome.accepted_drafts + 1;
			case BonusToken::OmittedOnStop:
				if (outcome.accepted_drafts == 0) {
					return std::nullopt;
				}
				return outcome.accepted_drafts;
			}
			std::unreachable();
		}();
		if (!expected_committed || outcome.committed_tokens.size() != *expected_committed) {
			return std::unexpected(controller_error(ControllerFault::CommittedCountMismatch));
		}
		for (auto const tok : outcome.committed_tokens) {
			if (std::size_t{tok} >= model::vocab) {
				return std::unexpected(controller_error(ControllerFault::TokenOutOfRange));
			}
		}
		return *flight;
	}

	auto commit_settlement(InFlight flight, VerifiedOutcome const& outcome) -> void {
		tracker_.observe(outcome.source, outcome.drafted_count, outcome.accepted_drafts);
		total_committed_tokens_ += outcome.committed_tokens.size();
		switch (flight.ring_update) {
		case DflashRingUpdate::Synced:
			deferred_tap_tokens_ = 0;
			break;
		case DflashRingUpdate::Deferred:
			deferred_tap_tokens_ = saturating_add_u32(deferred_tap_tokens_, outcome.committed_tokens.size());
			break;
		}
		phase_ = Ready{};
	}

	ControllerConfig config_;
	SuffixDrafter drafter_;
	AcceptanceTracker tracker_;
	Phase phase_ = Ready{};
	std::uint32_t deferred_tap_tokens_ = 0;
	std::uint64_t total_committed_tokens_ = 0;
};

}
