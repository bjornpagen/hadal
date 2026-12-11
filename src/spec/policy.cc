// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:policy;

import std;
import engine.core;
import engine.grammar;
import engine.model;
import :sam;
import :suffix;

namespace engine::spec {

export inline constexpr std::uint8_t dflash2_max_draft_depth = core::narrow<std::uint8_t>(model::df2_block_size - 1);
/** @limitKind provisional @guards DFlash2 vs Native MTP crossover at k=1 @measure Live 2x 3090 step latency/acceptance. */
export inline constexpr std::uint8_t dflash2_min_draft_depth = 2;
export inline constexpr std::uint8_t mtp_min_draft_depth = 1;
/** @limitKind provisional @guards Serial MTP latency vs verify amortization @measure Live 2x 3090 c=1..16 throughput. */
export inline constexpr std::uint8_t mtp_max_draft_depth = 6;

static_assert(std::size_t{dflash2_max_draft_depth} + 1 == model::df2_block_size &&
              dflash2_min_draft_depth >= 1 && dflash2_min_draft_depth <= dflash2_max_draft_depth &&
              mtp_min_draft_depth >= 1 && mtp_min_draft_depth <= mtp_max_draft_depth &&
              std::size_t{mtp_max_draft_depth} < model::max_verify_rows);
static_assert(std::to_underlying(DraftSource::Dflash2) == 0 && std::to_underlying(DraftSource::NativeMtp) == 1 &&
              std::to_underlying(DraftSource::SuffixWide) == 2 && std::to_underlying(DraftSource::GrammarJumpForward) == 3 &&
              std::to_underlying(DraftSource::None) == 4);

export enum class LazyDflashDefer : std::uint8_t { Defer, Update };
export enum class GrammarMaskMode : std::uint8_t { Unconstrained, Masked };
export enum class Dflash2Availability : std::uint8_t { Available, Unavailable };
export enum class RegimeHint : std::uint8_t { Adaptive, CodeMathAgent, Prose };

export enum class PolicyFault : std::uint8_t {
	InvalidEwmaAlpha, InvalidWideThreshold, InvalidWideMinTokens, InvalidDflash2DepthRange, InvalidMtpDepthRange,
	InvalidAcceptanceThreshold, InvalidDepthHeadroom, InvalidInitialEwma, InvalidStepContext, GrammarMatchFailed
};

export struct [[nodiscard]] PolicyError {
	PolicyFault fault;
	std::optional<grammar::MatchFault> grammar_fault = std::nullopt;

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

[[nodiscard]] constexpr auto grammar_err(grammar::MatchFault fault) -> std::unexpected<PolicyError> {
	return std::unexpected(PolicyError{.fault = PolicyFault::GrammarMatchFailed, .grammar_fault = fault});
}

export struct JumpForwardPlan {
	std::vector<Token> tokens;
	std::size_t forced_count;
	std::size_t suffix_extended_count;
	WideWidth width;

	[[nodiscard]] auto operator==(JumpForwardPlan const&) const -> bool = default;
};

export struct SuffixWidePlan {
	std::vector<Token> tokens;
	WideWidth width;
	LazyDflashDefer dflash_defer;
	double confidence;
	CandidateOrigin origin;

	[[nodiscard]] auto operator==(SuffixWidePlan const&) const -> bool = default;
};

export struct NativeMtpPlan {
	std::uint8_t draft_depth;
	GrammarMaskMode mask_mode;

	[[nodiscard]] constexpr auto operator==(NativeMtpPlan const&) const -> bool = default;
};

export struct Dflash2Plan {
	std::uint8_t draft_depth;
	GrammarMaskMode mask_mode;

	[[nodiscard]] constexpr auto operator==(Dflash2Plan const&) const -> bool = default;
};

export struct NoDraftPlan {
	[[nodiscard]] constexpr auto operator==(NoDraftPlan const&) const -> bool = default;
};

export using DraftPlan = std::variant<Dflash2Plan, NativeMtpPlan, SuffixWidePlan, JumpForwardPlan, NoDraftPlan>;

static_assert(std::is_same_v<std::variant_alternative_t<std::to_underlying(DraftSource::Dflash2), DraftPlan>, Dflash2Plan> &&
              std::is_same_v<std::variant_alternative_t<std::to_underlying(DraftSource::NativeMtp), DraftPlan>, NativeMtpPlan> &&
              std::is_same_v<std::variant_alternative_t<std::to_underlying(DraftSource::SuffixWide), DraftPlan>, SuffixWidePlan> &&
              std::is_same_v<std::variant_alternative_t<std::to_underlying(DraftSource::GrammarJumpForward), DraftPlan>, JumpForwardPlan> &&
              std::is_same_v<std::variant_alternative_t<std::to_underlying(DraftSource::None), DraftPlan>, NoDraftPlan>);

export [[nodiscard]] constexpr auto draft_source(DraftPlan const& plan) -> DraftSource {
	return static_cast<DraftSource>(plan.index());
}

export [[nodiscard]] constexpr auto draft_count(DraftPlan const& plan) -> std::size_t {
	return core::match(
	    plan,
	    [](auto const& p)
	        requires requires { p.tokens; }
	    { return p.tokens.size(); },
	    [](auto const& p)
	        requires requires { p.draft_depth; }
	    { return std::size_t{p.draft_depth}; },
	    [](NoDraftPlan const&) { return std::size_t{0}; });
}

export [[nodiscard]] constexpr auto plan_verify_rows(DraftPlan const& plan) -> std::size_t {
	return 1 + draft_count(plan);
}

export struct PolicyConfig {
	double ewma_alpha;
	double wide_confidence_threshold;
	std::size_t wide_min_tokens;
	std::uint8_t dflash2_min_k;
	std::uint8_t dflash2_max_k;
	std::uint8_t mtp_min_k;
	std::uint8_t mtp_max_k;
	double dflash2_switch_to_mtp_ewma;
	double dflash2_breakeven_ewma;
	double mtp_breakeven_ewma;
	double depth_headroom;
	double initial_dflash2_ewma;
	double initial_mtp_ewma;
	double initial_suffix_ewma;
	std::uint32_t min_steps_before_switch;
	std::uint32_t dflash2_reprobe_interval;
	std::uint32_t fallback_reprobe_interval;

	[[nodiscard]] constexpr auto operator==(PolicyConfig const&) const -> bool = default;
};

export [[nodiscard]] auto validate_policy_config(PolicyConfig const& c) -> core::Result<void, PolicyError> {
	auto const non_neg = [](double v) { return std::isfinite(v) && v >= 0.0; };
	auto const unit = [](double v) { return std::isfinite(v) && v > 0.0 && v <= 1.0; };
	return check_all<PolicyError>(std::array<std::pair<bool, PolicyFault>, 8>{{
	    {!unit(c.ewma_alpha), PolicyFault::InvalidEwmaAlpha}, {!unit(c.wide_confidence_threshold), PolicyFault::InvalidWideThreshold},
	    {c.wide_min_tokens == 0 || c.wide_min_tokens > max_wide_draft_tokens, PolicyFault::InvalidWideMinTokens},
	    {c.dflash2_min_k < dflash2_min_draft_depth || c.dflash2_min_k > c.dflash2_max_k || c.dflash2_max_k > dflash2_max_draft_depth,
	     PolicyFault::InvalidDflash2DepthRange},
	    {c.mtp_min_k < mtp_min_draft_depth || c.mtp_min_k > c.mtp_max_k || c.mtp_max_k > mtp_max_draft_depth, PolicyFault::InvalidMtpDepthRange},
	    {!non_neg(c.dflash2_switch_to_mtp_ewma) || !non_neg(c.dflash2_breakeven_ewma) || !non_neg(c.mtp_breakeven_ewma),
	     PolicyFault::InvalidAcceptanceThreshold},
	    {!std::isfinite(c.depth_headroom) || c.depth_headroom <= 0.0, PolicyFault::InvalidDepthHeadroom},
	    {!non_neg(c.initial_dflash2_ewma) || !non_neg(c.initial_mtp_ewma) || !non_neg(c.initial_suffix_ewma), PolicyFault::InvalidInitialEwma}
	}});
}

/** @limitKind provisional @guards EWMA/Wide-64/DFlash2-MTP crossover & M=1 fallback @measure Live 2x 3090 tok/s suites. */
export [[nodiscard]] constexpr auto provisional_policy_config() -> PolicyConfig {
	return PolicyConfig{.ewma_alpha = 0.25, .wide_confidence_threshold = 0.65, .wide_min_tokens = model::df2_block_size,
	                    .dflash2_min_k = dflash2_min_draft_depth, .dflash2_max_k = dflash2_max_draft_depth,
	                    .mtp_min_k = mtp_min_draft_depth, .mtp_max_k = mtp_max_draft_depth,
	                    .dflash2_switch_to_mtp_ewma = 2.0, .dflash2_breakeven_ewma = 0.60, .mtp_breakeven_ewma = 0.35,
	                    .depth_headroom = 1.0, .initial_dflash2_ewma = 4.0, .initial_mtp_ewma = 2.0,
	                    .initial_suffix_ewma = static_cast<double>(model::df2_block_size),
	                    .min_steps_before_switch = 4, .dflash2_reprobe_interval = 16, .fallback_reprobe_interval = 16};
}

export struct SourceStats {
	std::uint64_t steps = 0;
	std::uint64_t drafted_tokens = 0;
	std::uint64_t accepted_drafts = 0;

	[[nodiscard]] constexpr auto operator==(SourceStats const&) const -> bool = default;
};

/** Per-request EWMA acceptance tracker driving adaptive draft depth `k` and tier handoffs. */
export class AcceptanceTracker {
public:
	[[nodiscard]] static auto make(PolicyConfig config) -> core::Result<AcceptanceTracker, PolicyError> {
		auto const valid = validate_policy_config(config);
		return valid ? core::Result<AcceptanceTracker, PolicyError>{AcceptanceTracker{config}} : std::unexpected(valid.error());
	}

	auto observe(DraftSource source, std::size_t drafted_count, std::size_t accepted_drafts) -> void {
		core::invariant(accepted_drafts <= drafted_count);
		auto const idx = std::size_t{std::to_underlying(source)};
		auto& st = stats_[idx];
		++st.steps;
		if (source == DraftSource::None) {
			++consecutive_no_draft_steps_;
			return;
		}
		st.drafted_tokens += drafted_count;
		st.accepted_drafts += accepted_drafts;
		consecutive_no_draft_steps_ = 0;
		if (idx < ewma_.size()) {
			ewma_[idx] = (config_.ewma_alpha * static_cast<double>(accepted_drafts)) + ((1.0 - config_.ewma_alpha) * ewma_[idx]);
		}
		consecutive_mtp_steps_ = source == DraftSource::Dflash2     ? 0
		                         : source == DraftSource::NativeMtp ? consecutive_mtp_steps_ + 1
		                                                            : consecutive_mtp_steps_;
	}

	[[nodiscard]] auto recommended_dflash2_depth(std::size_t max_drafts) const -> std::optional<std::uint8_t> {
		return recommended_depth(DraftSource::Dflash2, config_.dflash2_min_k, config_.dflash2_max_k, max_drafts);
	}

	[[nodiscard]] auto recommended_mtp_depth(std::size_t max_drafts) const -> std::optional<std::uint8_t> {
		return recommended_depth(DraftSource::NativeMtp, config_.mtp_min_k, config_.mtp_max_k, max_drafts);
	}

	[[nodiscard]] auto ewma(DraftSource source) const -> double {
		auto const idx = std::size_t{std::to_underlying(source)};
		core::invariant(idx < ewma_.size());
		return ewma_[idx];
	}

	[[nodiscard]] auto consecutive_mtp_steps() const -> std::uint32_t {
		return consecutive_mtp_steps_;
	}

	[[nodiscard]] auto consecutive_no_draft_steps() const -> std::uint32_t {
		return consecutive_no_draft_steps_;
	}

	[[nodiscard]] auto stats(DraftSource source) const -> SourceStats {
		return stats_[std::to_underlying(source)];
	}

	[[nodiscard]] auto config() const -> PolicyConfig const& {
		return config_;
	}

private:
	explicit AcceptanceTracker(PolicyConfig config)
	    : config_{config}, ewma_{config.initial_dflash2_ewma, config.initial_mtp_ewma, config.initial_suffix_ewma} {}

	[[nodiscard]] auto recommended_depth(DraftSource source, std::uint8_t min_k, std::uint8_t max_k, std::size_t max_drafts) const
	    -> std::optional<std::uint8_t> {
		if (max_drafts < std::size_t{min_k}) {
			return std::nullopt;
		}
		auto const upper = core::narrow<std::uint8_t>(std::min(std::size_t{max_k}, max_drafts));
		auto const target = std::ceil(ewma_[std::to_underlying(source)] + config_.depth_headroom);
		return static_cast<std::uint8_t>(std::clamp(target, static_cast<double>(min_k), static_cast<double>(upper)));
	}

	PolicyConfig config_;
	std::array<double, 3> ewma_;
	std::array<SourceStats, 5> stats_{};
	std::uint32_t consecutive_mtp_steps_ = 0;
	std::uint32_t consecutive_no_draft_steps_ = 0;
};

export struct StepContext {
	std::size_t active_streams;
	std::size_t verify_row_budget;
	RegimeHint regime;
	Dflash2Availability dflash2;
	model::MtpMode mtp;

	[[nodiscard]] constexpr auto operator==(StepContext const&) const -> bool = default;
};

export struct ActiveGrammarView {
	grammar::Matcher& matcher;
	grammar::Vocabulary const& vocabulary;
};

export template<class Fn>
concept JumpExtensionProposer = requires(std::remove_reference_t<Fn>& fn, std::span<Token const> forced, std::size_t max_append) {
	{ fn(forced, max_append) } -> std::same_as<std::vector<Token>>;
};

/** Validates candidates against `grammar` after `prefix`, then rolls `grammar.matcher` back to its exact original state. */
[[nodiscard]] auto collect_grammar_legal_prefix(ActiveGrammarView grammar, std::span<Token const> prefix,
                                                std::span<Token const> candidates, std::size_t max_append)
    -> core::Result<std::vector<Token>, PolicyError> {
	auto legal = std::vector<Token>{};
	if (max_append == 0 || candidates.empty()) {
		return legal;
	}
	auto advanced = std::size_t{0};
	auto const fail_rolled = [&](grammar::MatchFault fault) {
		grammar.matcher.rollback(advanced);
		return grammar_err(fault);
	};
	for (auto const tok : prefix) {
		if (auto const stepped = grammar.matcher.advance(grammar.vocabulary, tok); !stepped) {
			return fail_rolled(stepped.error().fault);
		}
		++advanced;
	}
	legal.reserve(std::min(candidates.size(), max_append));
	for (auto const tok : candidates) {
		if (legal.size() >= max_append || grammar.matcher.ended()) {
			break;
		}
		if (auto const refreshed = grammar.matcher.mask(grammar.vocabulary); !refreshed) {
			return fail_rolled(refreshed.error().fault);
		}
		if (!grammar.matcher.allows(tok)) {
			break;
		}
		legal.push_back(tok);
		if (grammar.vocabulary.ends_with(tok)) {
			break;
		}
		if (!grammar.matcher.advance(grammar.vocabulary, tok)) {
			legal.pop_back();
			break;
		}
		++advanced;
	}
	grammar.matcher.rollback(advanced);
	if (auto const restored = grammar.matcher.mask(grammar.vocabulary); !restored) {
		return grammar_err(restored.error().fault);
	}
	return legal;
}

/** Selects the optimal speculative tier, invoking `propose_jump_extension` only when Grammar Jump-Forward fires. */
export template<JumpExtensionProposer ExtensionFn>
[[nodiscard]] auto select_plan_with_extension(AcceptanceTracker const& tracker, StepContext ctx, SuffixProposal const& suffix_proposal,
                                              std::optional<ActiveGrammarView> active_grammar, ExtensionFn&& propose_jump_extension)
    -> core::Result<DraftPlan, PolicyError> {
	if (ctx.active_streams == 0 || ctx.verify_row_budget == 0 || ctx.verify_row_budget > model::max_verify_rows) {
		return std::unexpected(PolicyError{.fault = PolicyFault::InvalidStepContext});
	}
	if (ctx.verify_row_budget == 1) {
		return DraftPlan{NoDraftPlan{}};
	}
	auto const& config = tracker.config();
	auto const max_drafts = std::min(ctx.verify_row_budget - 1, max_wide_draft_tokens);

	if (active_grammar) {
		auto gv = *active_grammar;
		auto forced = gv.matcher.forced_chain(gv.vocabulary, max_drafts);
		if (!forced) {
			return grammar_err(forced.error().fault);
		}
		if (!forced->empty()) {
			auto const forced_len = forced->size();
			auto plan_tokens = std::move(*forced);
			if (auto const rem = max_drafts - forced_len; rem > 0) {
				if (auto const ext_cand = std::forward<ExtensionFn>(propose_jump_extension)(plan_tokens, rem); !ext_cand.empty()) {
					auto legal_ext = collect_grammar_legal_prefix(gv, plan_tokens, ext_cand, rem);
					if (!legal_ext) {
						return std::unexpected(legal_ext.error());
					}
					plan_tokens.append_range(*legal_ext);
				}
			}
			auto const ext_len = plan_tokens.size() - forced_len;
			auto const width = tightest_wide_width(plan_tokens.size()).value();
			return DraftPlan{JumpForwardPlan{.tokens = std::move(plan_tokens), .forced_count = forced_len,
			                                 .suffix_extended_count = ext_len, .width = width}};
		}
	}

	if (ctx.active_streams == 1 && !suffix_proposal.tokens.empty() && suffix_proposal.confidence >= config.wide_confidence_threshold) {
		auto const slice = std::span<Token const>{suffix_proposal.tokens}.first(std::min(suffix_proposal.tokens.size(), max_drafts));
		auto candidate = active_grammar ? collect_grammar_legal_prefix(*active_grammar, {}, slice, slice.size())
		                                : core::Result<std::vector<Token>, PolicyError>{std::vector<Token>{slice.begin(), slice.end()}};
		if (!candidate) {
			return std::unexpected(candidate.error());
		}
		if (candidate->size() >= config.wide_min_tokens) {
			auto const width = tightest_wide_width(candidate->size()).value();
			return DraftPlan{SuffixWidePlan{.tokens = std::move(*candidate), .width = width, .dflash_defer = LazyDflashDefer::Defer,
			                                .confidence = suffix_proposal.confidence, .origin = suffix_proposal.origin}};
		}
	}

	auto const mask_mode = active_grammar ? GrammarMaskMode::Masked : GrammarMaskMode::Unconstrained;
	auto const reprobe =
	    config.fallback_reprobe_interval > 0 && tracker.consecutive_no_draft_steps() >= config.fallback_reprobe_interval;
	auto const usable_depth = [&](DraftSource src, double bar, std::optional<std::uint8_t> depth, bool allowed)
	    -> std::optional<std::uint8_t> {
		auto const ok = allowed && (tracker.stats(src).steps < config.min_steps_before_switch || tracker.ewma(src) >= bar || reprobe);
		return ok ? depth : std::nullopt;
	};
	auto const mtp_k = usable_depth(DraftSource::NativeMtp, config.mtp_breakeven_ewma, tracker.recommended_mtp_depth(max_drafts),
	                                ctx.mtp == model::MtpMode::Included);
	auto const df2_k = usable_depth(DraftSource::Dflash2, config.dflash2_breakeven_ewma, tracker.recommended_dflash2_depth(max_drafts),
	                                ctx.active_streams == 1 && ctx.dflash2 == Dflash2Availability::Available);
	auto const df2_low = tracker.stats(DraftSource::Dflash2).steps >= config.min_steps_before_switch &&
	                     tracker.ewma(DraftSource::Dflash2) < config.dflash2_switch_to_mtp_ewma;
	auto const df2_reprobe = ctx.regime == RegimeHint::Adaptive && config.dflash2_reprobe_interval > 0 &&
	                         tracker.consecutive_mtp_steps() >= config.dflash2_reprobe_interval;
	auto const prefer_mtp = ctx.active_streams >= 2 || ctx.regime == RegimeHint::Prose || (df2_low && !df2_reprobe);

	if (df2_k && !(prefer_mtp && mtp_k) && (!prefer_mtp || ctx.regime != RegimeHint::Prose)) {
		return DraftPlan{Dflash2Plan{.draft_depth = *df2_k, .mask_mode = mask_mode}};
	}
	if (mtp_k) {
		return DraftPlan{NativeMtpPlan{.draft_depth = *mtp_k, .mask_mode = mask_mode}};
	}
	return DraftPlan{NoDraftPlan{}};
}

export [[nodiscard]] auto select_plan(AcceptanceTracker const& tracker, StepContext ctx, SuffixProposal const& suffix_proposal,
                                      std::span<Token const> jump_extension_candidates, std::optional<ActiveGrammarView> active_grammar)
    -> core::Result<DraftPlan, PolicyError> {
	return select_plan_with_extension(
	    tracker, ctx, suffix_proposal, active_grammar, [&](std::span<Token const> forced, std::size_t max_append) {
		    auto const props = std::span<Token const>{suffix_proposal.tokens};
		    auto const matched_prefix = props.size() > forced.size() && std::ranges::equal(props.first(forced.size()), forced);
		    auto const src = !jump_extension_candidates.empty() ? jump_extension_candidates
		                                                        : (matched_prefix ? props.subspan(forced.size()) : std::span<Token const>{});
		    auto const capped = src.first(std::min(src.size(), max_append));
		    return std::vector<Token>{capped.begin(), capped.end()};
	    });
}

}
