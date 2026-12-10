// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:policy;

import std;
import engine.core;
import engine.grammar;
import engine.model;
import :sam;
import :suffix;

namespace engine::spec {

/** Maximum DFlash2 draft depth per block (1 anchor + 7 masks = `model::df2_block_size`). */
export inline constexpr std::uint8_t dflash2_max_draft_depth = core::narrow<std::uint8_t>(model::df2_block_size - 1);

/**
 * Minimum adaptive DFlash2 draft depth. At `k = 1`, single-layer Native MTP beats the 5-layer DFlash2 body.
 * @limitKind provisional
 * @guards DFlash2 vs Native MTP crossover latency at low acceptance.
 * @measure Live 2x 3090 step latency and acceptance on prose and mixed coding turns.
 */
export inline constexpr std::uint8_t dflash2_min_draft_depth = 2;

/** Minimum Native MTP draft depth (one speculative token beyond the committed anchor). */
export inline constexpr std::uint8_t mtp_min_draft_depth = 1;

/**
 * Maximum adaptive Native MTP draft depth (`blk.40` serial autoregressive chain).
 * @limitKind provisional
 * @guards Serial MTP drafting latency versus verify-pass amortization.
 * @measure Live 2x 3090 multi-stream (c=2..16) and prose c=1 throughput across k=1..6.
 */
export inline constexpr std::uint8_t mtp_max_draft_depth = 6;

static_assert(std::size_t{dflash2_max_draft_depth} + 1 == model::df2_block_size);
static_assert(dflash2_min_draft_depth >= 1 && dflash2_min_draft_depth <= dflash2_max_draft_depth);
static_assert(mtp_min_draft_depth >= 1 && mtp_min_draft_depth <= mtp_max_draft_depth);
static_assert(std::size_t{mtp_max_draft_depth} < model::max_verify_rows);

/** Whether a Wide-64 suffix step defers updating DFlash2's sliding-window KV ring. */
export enum class LazyDflashDefer : std::uint8_t {
	Defer,
	Update,
};

/** Whether the drafter applies a per-token grammar bitmask or runs on the zero-cost mask-free fast path. */
export enum class GrammarMaskMode : std::uint8_t {
	Unconstrained,
	Masked,
};

/** Whether the DFlash2 drafter weights and KV ring are resident and eligible for this request. */
export enum class Dflash2Availability : std::uint8_t {
	Available,
	Unavailable,
};

/** Caller workload hint steering solo DFlash2 vs Native MTP selection. */
export enum class RegimeHint : std::uint8_t {
	/** Select DFlash2 or Native MTP dynamically from live EWMA acceptance. */
	Adaptive,
	/** Prefer DFlash2 when solo and above break-even acceptance. */
	CodeMathAgent,
	/** Prefer Native MTP (conversational prose turns where MTP outperforms DFlash2). */
	Prose,
};

/** Why policy validation, tracker construction, or step planning failed. */
export enum class PolicyFault : std::uint8_t {
	InvalidEwmaAlpha,
	InvalidWideThreshold,
	InvalidWideMinTokens,
	InvalidDflash2DepthRange,
	InvalidMtpDepthRange,
	InvalidAcceptanceThreshold,
	InvalidDepthHeadroom,
	InvalidInitialEwma,
	InvalidStepContext,
	GrammarMatchFailed,
};

export struct [[nodiscard]] PolicyError {
	PolicyFault fault;
	std::optional<grammar::MatchFault> grammar_fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case PolicyFault::InvalidEwmaAlpha:
		case PolicyFault::InvalidWideThreshold:
		case PolicyFault::InvalidWideMinTokens:
		case PolicyFault::InvalidDflash2DepthRange:
		case PolicyFault::InvalidMtpDepthRange:
		case PolicyFault::InvalidAcceptanceThreshold:
		case PolicyFault::InvalidDepthHeadroom:
		case PolicyFault::InvalidInitialEwma:
		case PolicyFault::InvalidStepContext:
		case PolicyFault::GrammarMatchFailed:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(PolicyError const&) const -> bool = default;
};

static_assert(core::Classified<PolicyError>);

/** Grammar Jump-Forward plan: forced deterministic grammar tokens plus optional grammar-legal suffix extension. */
export struct JumpForwardPlan {
	std::vector<Token> tokens;
	std::size_t forced_count;
	std::size_t suffix_extended_count;
	WideWidth width;

	[[nodiscard]] auto operator==(JumpForwardPlan const&) const -> bool = default;
};

/** Solo Wide-64 suffix plan bypassing DFlash2/MTP completely and deferring DFlash2 ring maintenance. */
export struct SuffixWidePlan {
	std::vector<Token> tokens;
	WideWidth width;
	LazyDflashDefer dflash_defer;
	double confidence;
	CandidateOrigin origin;

	[[nodiscard]] auto operator==(SuffixWidePlan const&) const -> bool = default;
};

/** Native MTP (`blk.40`) speculative draft plan for multi-stream (`c >= 2`) or prose/low-acceptance turns. */
export struct NativeMtpPlan {
	std::uint8_t draft_depth;
	GrammarMaskMode mask_mode;

	[[nodiscard]] constexpr auto operator==(NativeMtpPlan const&) const -> bool = default;
};

/** DFlash2 5-layer speculative draft plan for solo (`c == 1`) code, math, and agentic turns. */
export struct Dflash2Plan {
	std::uint8_t draft_depth;
	GrammarMaskMode mask_mode;

	[[nodiscard]] constexpr auto operator==(Dflash2Plan const&) const -> bool = default;
};

/** Plain `M = 1` verification with zero drafted tokens when acceptance collapses or verify budget is 1. */
export struct NoDraftPlan {
	[[nodiscard]] constexpr auto operator==(NoDraftPlan const&) const -> bool = default;
};

/** Closed algebraic decision returned by `select_plan`. */
export using DraftPlan = std::variant<JumpForwardPlan, SuffixWidePlan, NativeMtpPlan, Dflash2Plan, NoDraftPlan>;

struct DraftSourceVisitor {
	[[nodiscard]] constexpr auto operator()(JumpForwardPlan const&) const -> DraftSource {
		return DraftSource::GrammarJumpForward;
	}

	[[nodiscard]] constexpr auto operator()(SuffixWidePlan const&) const -> DraftSource {
		return DraftSource::SuffixWide;
	}

	[[nodiscard]] constexpr auto operator()(NativeMtpPlan const&) const -> DraftSource {
		return DraftSource::NativeMtp;
	}

	[[nodiscard]] constexpr auto operator()(Dflash2Plan const&) const -> DraftSource {
		return DraftSource::Dflash2;
	}

	[[nodiscard]] constexpr auto operator()(NoDraftPlan const&) const -> DraftSource {
		return DraftSource::None;
	}
};

struct DraftCountVisitor {
	[[nodiscard]] constexpr auto operator()(JumpForwardPlan const& jump) const -> std::size_t {
		return jump.tokens.size();
	}

	[[nodiscard]] constexpr auto operator()(SuffixWidePlan const& wide) const -> std::size_t {
		return wide.tokens.size();
	}

	[[nodiscard]] constexpr auto operator()(NativeMtpPlan const& mtp) const -> std::size_t {
		return std::size_t{mtp.draft_depth};
	}

	[[nodiscard]] constexpr auto operator()(Dflash2Plan const& df2) const -> std::size_t {
		return std::size_t{df2.draft_depth};
	}

	[[nodiscard]] constexpr auto operator()(NoDraftPlan const&) const -> std::size_t {
		return 0;
	}
};

/** Maps a `DraftPlan` alternative to its `DraftSource` tag. */
export [[nodiscard]] constexpr auto draft_source(DraftPlan const& plan) -> DraftSource {
	return std::visit(DraftSourceVisitor{}, plan);
}

/** Number of drafted tokens carried or requested by `plan` (excluding the 1 committed anchor row). */
export [[nodiscard]] constexpr auto draft_count(DraftPlan const& plan) -> std::size_t {
	return std::visit(DraftCountVisitor{}, plan);
}

/** Total target verify rows (`1 + draft_count(plan)`) consumed by `plan`. */
export [[nodiscard]] constexpr auto plan_verify_rows(DraftPlan const& plan) -> std::size_t {
	return 1 + draft_count(plan);
}

/** Explicit caller-supplied policy thresholds for the 3-tier speculation controller. No hidden defaults. */
export struct PolicyConfig {
	/** EWMA smoothing factor in `(0.0, 1.0]` applied to accepted-draft counts per step. */
	double ewma_alpha;
	/** Minimum `SuffixProposal::confidence` in `(0.0, 1.0]` required to trigger Solo Wide-64. */
	double wide_confidence_threshold;
	/** Minimum proposed draft tokens (`[1, max_wide_draft_tokens]`) required to trigger Solo Wide-64. */
	std::size_t wide_min_tokens;
	/** Adaptive DFlash2 draft depth lower bound (`[dflash2_min_draft_depth, dflash2_max_k]`). */
	std::uint8_t dflash2_min_k;
	/** Adaptive DFlash2 draft depth upper bound (`[dflash2_min_k, dflash2_max_draft_depth]`). */
	std::uint8_t dflash2_max_k;
	/** Adaptive Native MTP draft depth lower bound (`[mtp_min_draft_depth, mtp_max_k]`). */
	std::uint8_t mtp_min_k;
	/** Adaptive Native MTP draft depth upper bound (`[mtp_min_k, mtp_max_draft_depth]`). */
	std::uint8_t mtp_max_k;
	/** Solo DFlash2 EWMA below which `Adaptive` mode hands off to Native MTP (`>= 0.0`). */
	double dflash2_switch_to_mtp_ewma;
	/** Minimum DFlash2 EWMA required to beat plain `M = 1` decoding (`>= 0.0`). */
	double dflash2_breakeven_ewma;
	/** Minimum Native MTP EWMA required to beat plain `M = 1` decoding (`>= 0.0`). */
	double mtp_breakeven_ewma;
	/** Positive headroom added to EWMA before `ceil` so adaptive `k` can climb upward (`> 0.0`). */
	double depth_headroom;
	/** Cold-start EWMA estimate for DFlash2 accepted drafts (`>= 0.0`). */
	double initial_dflash2_ewma;
	/** Cold-start EWMA estimate for Native MTP accepted drafts (`>= 0.0`). */
	double initial_mtp_ewma;
	/** Cold-start EWMA estimate for Suffix Wide-64 accepted drafts (`>= 0.0`). */
	double initial_suffix_ewma;
	/** Minimum observed steps for a drafter before switching away from it on low EWMA. */
	std::uint32_t min_steps_before_switch;
	/** Consecutive solo MTP steps after which `Adaptive` mode re-probes DFlash2 once (`0` disables reprobing). */
	std::uint32_t dflash2_reprobe_interval;
	/** Consecutive `NoDraftPlan` steps after which speculation re-probes once (`0` disables reprobing). */
	std::uint32_t fallback_reprobe_interval;

	[[nodiscard]] constexpr auto operator==(PolicyConfig const&) const -> bool = default;
};

[[nodiscard]] auto is_finite_non_negative(double value) -> bool {
	return std::isfinite(value) && value >= 0.0;
}

[[nodiscard]] auto is_unit_interval(double value) -> bool {
	return std::isfinite(value) && value > 0.0 && value <= 1.0;
}

/** Validates every threshold and depth range of `PolicyConfig` at the caller boundary. */
export [[nodiscard]] auto validate_policy_config(PolicyConfig const& config) -> core::Result<void, PolicyError> {
	if (!is_unit_interval(config.ewma_alpha)) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidEwmaAlpha, .grammar_fault = std::nullopt});
	}
	if (!is_unit_interval(config.wide_confidence_threshold)) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidWideThreshold, .grammar_fault = std::nullopt});
	}
	if (config.wide_min_tokens == 0 || config.wide_min_tokens > max_wide_draft_tokens) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidWideMinTokens, .grammar_fault = std::nullopt});
	}
	if (config.dflash2_min_k < dflash2_min_draft_depth || config.dflash2_min_k > config.dflash2_max_k ||
	    config.dflash2_max_k > dflash2_max_draft_depth) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidDflash2DepthRange, .grammar_fault = std::nullopt});
	}
	if (config.mtp_min_k < mtp_min_draft_depth || config.mtp_min_k > config.mtp_max_k || config.mtp_max_k > mtp_max_draft_depth) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidMtpDepthRange, .grammar_fault = std::nullopt});
	}
	if (!is_finite_non_negative(config.dflash2_switch_to_mtp_ewma) || !is_finite_non_negative(config.dflash2_breakeven_ewma) ||
	    !is_finite_non_negative(config.mtp_breakeven_ewma)) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidAcceptanceThreshold, .grammar_fault = std::nullopt});
	}
	if (!std::isfinite(config.depth_headroom) || config.depth_headroom <= 0.0) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidDepthHeadroom, .grammar_fault = std::nullopt});
	}
	if (!is_finite_non_negative(config.initial_dflash2_ewma) || !is_finite_non_negative(config.initial_mtp_ewma) ||
	    !is_finite_non_negative(config.initial_suffix_ewma)) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidInitialEwma, .grammar_fault = std::nullopt});
	}
	return {};
}

/**
 * Provisional baseline `PolicyConfig` calibrated from published RTX 3090 Qwen4-35B-A3B speculation crossovers until
 * tuned directly on the live 2x 3090 NVLink4 system.
 * @limitKind provisional
 * @guards EWMA responsiveness, Wide-64 trigger bar, DFlash2/MTP regime crossover, and break-even M=1 fallback.
 * @measure Live 2x 3090 tok/s across HumanEval+, LMX R1/C1/C4, code-edit Wide-64, and prose benchmarks.
 */
export [[nodiscard]] constexpr auto provisional_policy_config() -> PolicyConfig {
	return PolicyConfig{
	    .ewma_alpha = 0.25,
	    .wide_confidence_threshold = 0.65,
	    .wide_min_tokens = model::df2_block_size,
	    .dflash2_min_k = dflash2_min_draft_depth,
	    .dflash2_max_k = dflash2_max_draft_depth,
	    .mtp_min_k = mtp_min_draft_depth,
	    .mtp_max_k = mtp_max_draft_depth,
	    .dflash2_switch_to_mtp_ewma = 2.0,
	    .dflash2_breakeven_ewma = 0.60,
	    .mtp_breakeven_ewma = 0.35,
	    .depth_headroom = 1.0,
	    .initial_dflash2_ewma = 4.0,
	    .initial_mtp_ewma = 2.0,
	    .initial_suffix_ewma = static_cast<double>(model::df2_block_size),
	    .min_steps_before_switch = 4,
	    .dflash2_reprobe_interval = 16,
	    .fallback_reprobe_interval = 16,
	};
}

/** Cumulative step and token counters for one speculative source. */
export struct SourceStats {
	std::uint64_t steps;
	std::uint64_t drafted_tokens;
	std::uint64_t accepted_drafts;

	[[nodiscard]] constexpr auto operator==(SourceStats const&) const -> bool = default;
};

/** Per-request EWMA acceptance tracker driving adaptive draft depth `k` and tier handoffs. */
export class AcceptanceTracker {
public:
	[[nodiscard]] static auto make(PolicyConfig config) -> core::Result<AcceptanceTracker, PolicyError> {
		if (auto const valid = validate_policy_config(config); !valid) {
			return std::unexpected(valid.error());
		}
		return AcceptanceTracker{config};
	}

	/** Records one verified step's accepted draft count (excluding the target bonus token). */
	auto observe(DraftSource source, std::size_t drafted_count, std::size_t accepted_drafts) -> void {
		core::invariant(accepted_drafts <= drafted_count);
		auto const alpha = config_.ewma_alpha;
		auto const sample = static_cast<double>(accepted_drafts);
		switch (source) {
		case DraftSource::Dflash2:
			dflash2_ewma_ = (alpha * sample) + ((1.0 - alpha) * dflash2_ewma_);
			dflash2_stats_.steps += 1;
			dflash2_stats_.drafted_tokens += drafted_count;
			dflash2_stats_.accepted_drafts += accepted_drafts;
			consecutive_mtp_steps_ = 0;
			consecutive_no_draft_steps_ = 0;
			return;
		case DraftSource::NativeMtp:
			mtp_ewma_ = (alpha * sample) + ((1.0 - alpha) * mtp_ewma_);
			mtp_stats_.steps += 1;
			mtp_stats_.drafted_tokens += drafted_count;
			mtp_stats_.accepted_drafts += accepted_drafts;
			consecutive_mtp_steps_ += 1;
			consecutive_no_draft_steps_ = 0;
			return;
		case DraftSource::SuffixWide:
			suffix_ewma_ = (alpha * sample) + ((1.0 - alpha) * suffix_ewma_);
			suffix_stats_.steps += 1;
			suffix_stats_.drafted_tokens += drafted_count;
			suffix_stats_.accepted_drafts += accepted_drafts;
			consecutive_no_draft_steps_ = 0;
			return;
		case DraftSource::GrammarJumpForward:
			jump_stats_.steps += 1;
			jump_stats_.drafted_tokens += drafted_count;
			jump_stats_.accepted_drafts += accepted_drafts;
			consecutive_no_draft_steps_ = 0;
			return;
		case DraftSource::None:
			no_draft_stats_.steps += 1;
			consecutive_no_draft_steps_ += 1;
			return;
		}
		std::unreachable();
	}

	/** Computes adaptive DFlash2 draft depth in `[dflash2_min_k, min(dflash2_max_k, max_drafts)]`. */
	[[nodiscard]] auto recommended_dflash2_depth(std::size_t max_drafts) const -> std::optional<std::uint8_t> {
		if (max_drafts < std::size_t{config_.dflash2_min_k}) {
			return std::nullopt;
		}
		auto const upper = std::min(std::size_t{config_.dflash2_max_k}, max_drafts);
		return adapt_depth(dflash2_ewma_, config_.depth_headroom, config_.dflash2_min_k, core::narrow<std::uint8_t>(upper));
	}

	/** Computes adaptive Native MTP draft depth in `[mtp_min_k, min(mtp_max_k, max_drafts)]`. */
	[[nodiscard]] auto recommended_mtp_depth(std::size_t max_drafts) const -> std::optional<std::uint8_t> {
		if (max_drafts < std::size_t{config_.mtp_min_k}) {
			return std::nullopt;
		}
		auto const upper = std::min(std::size_t{config_.mtp_max_k}, max_drafts);
		return adapt_depth(mtp_ewma_, config_.depth_headroom, config_.mtp_min_k, core::narrow<std::uint8_t>(upper));
	}

	[[nodiscard]] auto dflash2_ewma() const -> double {
		return dflash2_ewma_;
	}

	[[nodiscard]] auto mtp_ewma() const -> double {
		return mtp_ewma_;
	}

	[[nodiscard]] auto suffix_ewma() const -> double {
		return suffix_ewma_;
	}

	[[nodiscard]] auto consecutive_mtp_steps() const -> std::uint32_t {
		return consecutive_mtp_steps_;
	}

	[[nodiscard]] auto consecutive_no_draft_steps() const -> std::uint32_t {
		return consecutive_no_draft_steps_;
	}

	[[nodiscard]] auto stats(DraftSource source) const -> SourceStats {
		switch (source) {
		case DraftSource::Dflash2:
			return dflash2_stats_;
		case DraftSource::NativeMtp:
			return mtp_stats_;
		case DraftSource::SuffixWide:
			return suffix_stats_;
		case DraftSource::GrammarJumpForward:
			return jump_stats_;
		case DraftSource::None:
			return no_draft_stats_;
		}
		std::unreachable();
	}

	[[nodiscard]] auto config() const -> PolicyConfig const& {
		return config_;
	}

private:
	explicit AcceptanceTracker(PolicyConfig config)
	    : config_{config},
	      dflash2_ewma_{config.initial_dflash2_ewma},
	      mtp_ewma_{config.initial_mtp_ewma},
	      suffix_ewma_{config.initial_suffix_ewma} {}

	[[nodiscard]] static auto adapt_depth(double ewma, double headroom, std::uint8_t min_k, std::uint8_t max_k) -> std::uint8_t {
		auto const target = std::ceil(ewma + headroom);
		auto const clamped = std::clamp(target, static_cast<double>(min_k), static_cast<double>(max_k));
		return static_cast<std::uint8_t>(clamped);
	}

	PolicyConfig config_;
	double dflash2_ewma_;
	double mtp_ewma_;
	double suffix_ewma_;
	SourceStats dflash2_stats_{.steps = 0, .drafted_tokens = 0, .accepted_drafts = 0};
	SourceStats mtp_stats_{.steps = 0, .drafted_tokens = 0, .accepted_drafts = 0};
	SourceStats suffix_stats_{.steps = 0, .drafted_tokens = 0, .accepted_drafts = 0};
	SourceStats jump_stats_{.steps = 0, .drafted_tokens = 0, .accepted_drafts = 0};
	SourceStats no_draft_stats_{.steps = 0, .drafted_tokens = 0, .accepted_drafts = 0};
	std::uint32_t consecutive_mtp_steps_ = 0;
	std::uint32_t consecutive_no_draft_steps_ = 0;
};

/** Runtime step facts governing tier selection for one request. */
export struct StepContext {
	/** Active concurrent streams in the current batch (`1` = solo, `>= 2` = multi-stream). */
	std::size_t active_streams;
	/** Maximum total verify rows available to this request (`1 .. model::max_verify_rows`; `1` forces `NoDraftPlan`). */
	std::size_t verify_row_budget;
	RegimeHint regime;
	Dflash2Availability dflash2;
	model::MtpMode mtp;

	[[nodiscard]] constexpr auto operator==(StepContext const&) const -> bool = default;
};

/** Call-scoped borrow pairing a request's active `grammar::Matcher` with its shared `grammar::Vocabulary`. */
export struct ActiveGrammarView {
	grammar::Matcher& matcher;
	grammar::Vocabulary const& vocabulary;
};

/** Callable that proposes optional suffix tokens immediately following a Grammar Jump-Forward forced prefix. */
export template<class Fn>
concept JumpExtensionProposer = requires(std::remove_reference_t<Fn>& fn, std::span<Token const> forced, std::size_t max_append) {
	{ fn(forced, max_append) } -> std::same_as<std::vector<Token>>;
};

[[nodiscard]] auto validate_step_context(StepContext ctx) -> core::Result<void, PolicyError> {
	if (ctx.active_streams == 0 || ctx.verify_row_budget == 0 || ctx.verify_row_budget > model::max_verify_rows) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidStepContext, .grammar_fault = std::nullopt});
	}
	return {};
}

/**
 * Validates candidate tokens sequentially against `grammar`, advancing temporarily across `prefix_to_advance` plus each
 * legal candidate and rolling `grammar.matcher` back to its exact original committed position and fresh mask.
 */
[[nodiscard]] auto collect_grammar_legal_prefix(ActiveGrammarView grammar, std::span<Token const> prefix_to_advance,
                                                std::span<Token const> candidates, std::size_t max_append)
    -> core::Result<std::vector<Token>, PolicyError> {
	auto legal = std::vector<Token>{};
	if (max_append == 0 || candidates.empty()) {
		return legal;
	}
	auto advanced = std::size_t{0};
	for (auto const tok : prefix_to_advance) {
		auto const stepped = grammar.matcher.advance(grammar.vocabulary, tok);
		if (!stepped) {
			grammar.matcher.rollback(advanced);
			return std::unexpected(PolicyError{.fault = PolicyFault::GrammarMatchFailed, .grammar_fault = stepped.error().fault});
		}
		advanced += 1;
	}

	legal.reserve(std::min(candidates.size(), max_append));
	for (auto const tok : candidates) {
		if (legal.size() >= max_append || grammar.matcher.ended()) {
			break;
		}
		auto const refreshed = grammar.matcher.mask(grammar.vocabulary);
		if (!refreshed) {
			grammar.matcher.rollback(advanced);
			return std::unexpected(PolicyError{.fault = PolicyFault::GrammarMatchFailed, .grammar_fault = refreshed.error().fault});
		}
		if (!grammar.matcher.allows(tok)) {
			break;
		}
		legal.push_back(tok);
		if (grammar.vocabulary.ends_with(tok)) {
			break;
		}
		auto const stepped = grammar.matcher.advance(grammar.vocabulary, tok);
		if (!stepped) {
			legal.pop_back();
			break;
		}
		advanced += 1;
	}

	grammar.matcher.rollback(advanced);
	if (auto const restored = grammar.matcher.mask(grammar.vocabulary); !restored) {
		return std::unexpected(PolicyError{.fault = PolicyFault::GrammarMatchFailed, .grammar_fault = restored.error().fault});
	}
	return legal;
}

/**
 * Selects the optimal speculative execution tier for the next verify cycle, invoking `propose_jump_extension` only
 * when Grammar Jump-Forward fires and remaining verify-row budget permits appending grammar-legal suffix tokens.
 */
export template<JumpExtensionProposer ExtensionFn>
[[nodiscard]] auto select_plan_with_extension(AcceptanceTracker const& tracker, StepContext ctx, SuffixProposal const& suffix_proposal,
                                              std::optional<ActiveGrammarView> active_grammar, ExtensionFn&& propose_jump_extension)
    -> core::Result<DraftPlan, PolicyError> {
	if (auto const valid = validate_step_context(ctx); !valid) {
		return std::unexpected(valid.error());
	}
	if (ctx.verify_row_budget == 1) {
		return DraftPlan{NoDraftPlan{}};
	}
	auto const& config = tracker.config();
	auto const max_drafts = std::min(ctx.verify_row_budget - 1, max_wide_draft_tokens);

	// Tier 1: Grammar Jump-Forward (highest priority whenever grammar forces >= 1 deterministic token).
	if (active_grammar) {
		auto grammar_view = *active_grammar;
		auto forced = grammar_view.matcher.forced_chain(grammar_view.vocabulary, max_drafts);
		if (!forced) {
			return std::unexpected(PolicyError{.fault = PolicyFault::GrammarMatchFailed, .grammar_fault = forced.error().fault});
		}
		if (!forced->empty()) {
			auto const forced_len = forced->size();
			auto plan_tokens = std::move(*forced);
			auto extended_len = std::size_t{0};
			auto const remaining = max_drafts - forced_len;
			if (remaining > 0) {
				auto const extension_candidates =
				    std::forward<ExtensionFn>(propose_jump_extension)(std::span<Token const>{plan_tokens}, remaining);
				if (!extension_candidates.empty()) {
					auto legal_ext = collect_grammar_legal_prefix(grammar_view, plan_tokens, extension_candidates, remaining);
					if (!legal_ext) {
						return std::unexpected(legal_ext.error());
					}
					extended_len = legal_ext->size();
					plan_tokens.insert(plan_tokens.end(), legal_ext->begin(), legal_ext->end());
				}
			}
			auto const width = tightest_wide_width(plan_tokens.size());
			core::invariant(width.has_value());
			return DraftPlan{JumpForwardPlan{
			    .tokens = std::move(plan_tokens),
			    .forced_count = forced_len,
			    .suffix_extended_count = extended_len,
			    .width = width.value(),
			}};
		}
	}

	// Tier 2: Solo Wide-64 Suffix (c == 1 and high-confidence match, skipping DFlash2 and deferring ring updates).
	if (ctx.active_streams == 1 && !suffix_proposal.tokens.empty() && suffix_proposal.confidence >= config.wide_confidence_threshold) {
		auto const take = std::min(suffix_proposal.tokens.size(), max_drafts);
		auto candidate_tokens = std::vector<Token>{};
		if (active_grammar) {
			auto legal = collect_grammar_legal_prefix(*active_grammar, std::span<Token const>{},
			                                          std::span<Token const>{suffix_proposal.tokens}.first(take), take);
			if (!legal) {
				return std::unexpected(legal.error());
			}
			candidate_tokens = std::move(*legal);
		} else {
			candidate_tokens.assign(suffix_proposal.tokens.begin(), suffix_proposal.tokens.begin() + core::narrow<std::ptrdiff_t>(take));
		}
		if (candidate_tokens.size() >= config.wide_min_tokens) {
			auto const width = tightest_wide_width(candidate_tokens.size());
			core::invariant(width.has_value());
			return DraftPlan{SuffixWidePlan{
			    .tokens = std::move(candidate_tokens),
			    .width = width.value(),
			    .dflash_defer = LazyDflashDefer::Defer,
			    .confidence = suffix_proposal.confidence,
			    .origin = suffix_proposal.origin,
			}};
		}
	}

	auto const mask_mode = active_grammar.has_value() ? GrammarMaskMode::Masked : GrammarMaskMode::Unconstrained;
	auto const fallback_reprobe =
	    config.fallback_reprobe_interval > 0 && tracker.consecutive_no_draft_steps() >= config.fallback_reprobe_interval;

	auto const df2_steps = tracker.stats(DraftSource::Dflash2).steps;
	auto const mtp_steps = tracker.stats(DraftSource::NativeMtp).steps;
	auto const df2_above_breakeven =
	    df2_steps < config.min_steps_before_switch || tracker.dflash2_ewma() >= config.dflash2_breakeven_ewma || fallback_reprobe;
	auto const mtp_above_breakeven =
	    mtp_steps < config.min_steps_before_switch || tracker.mtp_ewma() >= config.mtp_breakeven_ewma || fallback_reprobe;

	auto const df2_depth = tracker.recommended_dflash2_depth(max_drafts);
	auto const mtp_depth = tracker.recommended_mtp_depth(max_drafts);
	auto const mtp_usable = ctx.mtp == model::MtpMode::Included && mtp_depth.has_value() && mtp_above_breakeven;
	auto const df2_usable =
	    ctx.active_streams == 1 && ctx.dflash2 == Dflash2Availability::Available && df2_depth.has_value() && df2_above_breakeven;

	auto const df2_low_acceptance =
	    df2_steps >= config.min_steps_before_switch && tracker.dflash2_ewma() < config.dflash2_switch_to_mtp_ewma;
	auto const df2_reprobe_due = ctx.regime == RegimeHint::Adaptive && config.dflash2_reprobe_interval > 0 &&
	                             tracker.consecutive_mtp_steps() >= config.dflash2_reprobe_interval;

	// Tier 3: Multi-stream (c >= 2), explicit Prose turns, or low-acceptance DFlash2 regime -> Native MTP.
	auto const prefer_mtp = ctx.active_streams >= 2 || ctx.regime == RegimeHint::Prose || (df2_low_acceptance && !df2_reprobe_due);
	if (prefer_mtp) {
		if (mtp_usable) {
			return DraftPlan{NativeMtpPlan{.draft_depth = *mtp_depth, .mask_mode = mask_mode}};
		}
		if (df2_usable && ctx.regime != RegimeHint::Prose) {
			return DraftPlan{Dflash2Plan{.draft_depth = *df2_depth, .mask_mode = mask_mode}};
		}
		return DraftPlan{NoDraftPlan{}};
	}

	// Tier 4: Solo (c == 1) Code / Math / Agent regime -> DFlash2 (falling back to Native MTP if DFlash2 unavailable).
	if (df2_usable) {
		return DraftPlan{Dflash2Plan{.draft_depth = *df2_depth, .mask_mode = mask_mode}};
	}
	if (mtp_usable) {
		return DraftPlan{NativeMtpPlan{.draft_depth = *mtp_depth, .mask_mode = mask_mode}};
	}

	// Tier 5: Fallback to plain M=1 verification when acceptance collapses below break-even.
	return DraftPlan{NoDraftPlan{}};
}

/**
 * Pure 3-tier + Grammar Jump-Forward decision function using caller-supplied `jump_extension_candidates` (or matching
 * continuation from `suffix_proposal` when `jump_extension_candidates` is empty and `suffix_proposal` starts with the
 * forced chain).
 */
export [[nodiscard]] auto select_plan(AcceptanceTracker const& tracker, StepContext ctx, SuffixProposal const& suffix_proposal,
                                      std::span<Token const> jump_extension_candidates, std::optional<ActiveGrammarView> active_grammar)
    -> core::Result<DraftPlan, PolicyError> {
	return select_plan_with_extension(
	    tracker, ctx, suffix_proposal, active_grammar, [&](std::span<Token const> forced, std::size_t max_append) {
		    if (!jump_extension_candidates.empty()) {
			    auto const take = std::min(jump_extension_candidates.size(), max_append);
			    return std::vector<Token>{jump_extension_candidates.begin(),
				                          jump_extension_candidates.begin() + core::narrow<std::ptrdiff_t>(take)};
		    }
		    if (suffix_proposal.tokens.size() > forced.size() &&
			    std::ranges::equal(std::span<Token const>{suffix_proposal.tokens}.first(forced.size()), forced)) {
			    auto const rest = std::span<Token const>{suffix_proposal.tokens}.subspan(forced.size());
			    auto const take = std::min(rest.size(), max_append);
			    return std::vector<Token>{rest.begin(), rest.begin() + core::narrow<std::ptrdiff_t>(take)};
		    }
		    return std::vector<Token>{};
	    });
}

}
