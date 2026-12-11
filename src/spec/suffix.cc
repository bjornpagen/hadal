// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:suffix;

import std;
import engine.core;
import engine.model;
import engine.tokenizer;
import :numeric;
import :sam;

namespace engine::spec {

export enum class DiffMarker : std::uint8_t { Context, Added, Removed };
export enum class LineStart : std::uint8_t { MidLine, Begin };
export enum class CandidateOrigin : std::uint8_t { None, RawSam, JsonShadowSam, DiffShadowSam, NumericProgression };

export [[nodiscard]] constexpr auto diff_marker_char(DiffMarker marker) -> char {
	constexpr auto chars = std::string_view{" +-"};
	static_assert(chars[std::to_underlying(DiffMarker::Context)] == ' ' && chars[std::to_underlying(DiffMarker::Added)] == '+' &&
	              chars[std::to_underlying(DiffMarker::Removed)] == '-');
	return chars[std::to_underlying(marker)];
}

export enum class SuffixFault : std::uint8_t {
	InvalidSamConfig, InvalidNumericConfig, ZeroMinMatchLen, ZeroConfidenceHalfSaturation,
	InvalidDiscount, InvalidNumericConfidence, TokenOutOfRange, TokenizerCodecFailed
};

export struct [[nodiscard]] SuffixError {
	SuffixFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case SuffixFault::InvalidSamConfig:
		case SuffixFault::InvalidNumericConfig:
		case SuffixFault::ZeroMinMatchLen:
		case SuffixFault::ZeroConfidenceHalfSaturation:
		case SuffixFault::InvalidDiscount:
		case SuffixFault::InvalidNumericConfidence:
		case SuffixFault::TokenOutOfRange:
		case SuffixFault::TokenizerCodecFailed:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(SuffixError const&) const -> bool = default;
};

static_assert(core::Classified<SuffixError>);

export struct SuffixConfig {
	SamConfig sam;
	NumericConfig numeric;
	std::size_t min_match_len;
	std::size_t confidence_half_saturation;
	double json_shadow_discount;
	double diff_shadow_discount;
	double numeric_arithmetic_confidence;
	double numeric_quadratic_confidence;

	[[nodiscard]] constexpr auto operator==(SuffixConfig const&) const -> bool = default;
};

export [[nodiscard]] auto validate_suffix_config(SuffixConfig const& c) -> core::Result<void, SuffixError> {
	auto const unit = [](double v) { return std::isfinite(v) && v > 0.0 && v <= 1.0; };
	return check_all<SuffixError>(std::array<std::pair<bool, SuffixFault>, 6>{{
	    {!validate_sam_config(c.sam), SuffixFault::InvalidSamConfig},
	    {!validate_numeric_config(c.numeric), SuffixFault::InvalidNumericConfig},
	    {c.min_match_len == 0, SuffixFault::ZeroMinMatchLen}, {c.confidence_half_saturation == 0, SuffixFault::ZeroConfidenceHalfSaturation},
	    {!unit(c.json_shadow_discount) || !unit(c.diff_shadow_discount), SuffixFault::InvalidDiscount},
	    {!unit(c.numeric_arithmetic_confidence) || !unit(c.numeric_quadratic_confidence), SuffixFault::InvalidNumericConfidence}
	}});
}

/** @limitKind provisional @guards Wide-64 precision & shadow discounts @measure Live 2x 3090 code-edit/diff/JSON suites. */
export [[nodiscard]] auto provisional_suffix_config(SamConfig sam) -> core::Result<SuffixConfig, SuffixError> {
	if (!validate_sam_config(sam)) {
		return std::unexpected(SuffixError{.fault = SuffixFault::InvalidSamConfig});
	}
	return SuffixConfig{.sam = sam,
	                    .numeric = {.min_terms = 3, .lookback_tokens = model::max_verify_rows,
	                                .max_scan_bytes = model::max_verify_rows * model::df2_block_size,
	                                .max_separator_bytes = model::max_verify_rows, .max_terms_ahead = model::df2_block_size * 2},
	                    .min_match_len = 3, .confidence_half_saturation = 4,
	                    .json_shadow_discount = 0.92, .diff_shadow_discount = 0.90,
	                    .numeric_arithmetic_confidence = 0.85, .numeric_quadratic_confidence = 0.78};
}

export struct SuffixQuery {
	std::size_t max_draft_tokens;
	std::size_t max_context_tokens;

	[[nodiscard]] constexpr auto operator==(SuffixQuery const&) const -> bool = default;
};

export struct SuffixProposal {
	std::vector<Token> tokens;
	std::size_t match_len = 0;
	std::uint32_t frequency = 0;
	double confidence = 0.0;
	std::optional<WideWidth> chosen_width = std::nullopt;
	CandidateOrigin origin = CandidateOrigin::None;

	[[nodiscard]] auto operator==(SuffixProposal const&) const -> bool = default;
};

// First 5 pairs are bidirectional (escaped on output); trailing `\/` is decoded only.
constexpr auto json_codes = std::string_view{"\"\\ntr/"};
constexpr auto json_raws = std::string_view{"\"\\\n\t\r/"};
static_assert(json_codes.size() == json_raws.size());

export [[nodiscard]] auto has_json_escapes(std::string_view text) -> bool {
	for (auto idx = std::size_t{0}; idx + 1 < text.size(); ++idx) {
		if (text[idx] == '\\' && json_codes.find(text[idx + 1]) != std::string_view::npos) {
			return true;
		}
	}
	return false;
}

export [[nodiscard]] auto unescape_json_fragment(std::string_view text) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	for (auto idx = std::size_t{0}; idx < text.size(); ++idx) {
		if (text[idx] == '\\' && idx + 1 < text.size()) {
			if (auto const pos = json_codes.find(text[idx + 1]); pos != std::string_view::npos) {
				out.push_back(json_raws[pos]);
				++idx;
				continue;
			}
		}
		out.push_back(text[idx]);
	}
	return out;
}

export [[nodiscard]] auto escape_json_fragment(std::string_view text) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	for (auto const ch : text) {
		if (auto const pos = json_raws.substr(0, 5).find(ch); pos != std::string_view::npos) {
			out.push_back('\\');
			out.push_back(json_codes[pos]);
		} else {
			out.push_back(ch);
		}
	}
	return out;
}

struct DiffScanState {
	std::optional<DiffMarker> active = std::nullopt;
	LineStart line_pos = LineStart::Begin;
};

/** Streaming unified-diff line scanner shared by marker stripping, active-marker detection, and diff-shadow ingest. */
[[nodiscard]] auto scan_diff(std::string_view input, DiffScanState& state, std::optional<std::string&> out) -> bool {
	auto changed = false;
	for (auto at = std::size_t{0}; at < input.size();) {
		auto const nl = input.find('\n', at);
		auto const has_nl = nl != std::string_view::npos;
		auto const next_at = has_nl ? nl + 1 : input.size();
		auto const line = input.substr(at, (has_nl ? nl : input.size()) - at);
		if (state.line_pos == LineStart::MidLine) {
			if (out) {
				out->append(input.substr(at, next_at - at));
			}
		} else if (line.starts_with("+++ ") || line.starts_with("--- ") || line.starts_with("@@ ") || line.starts_with("diff --git ")) {
			changed = true;
			if (line.starts_with("@@ ")) {
				state.active = DiffMarker::Context;
			}
		} else if (line.empty()) {
			if (out) {
				out->push_back('\n');
			}
		} else {
			auto const marker = line[0] == '+'                     ? std::optional{DiffMarker::Added}
			                    : line[0] == '-'                   ? std::optional{DiffMarker::Removed}
			                    : (state.active && line[0] == ' ') ? std::optional{DiffMarker::Context}
			                                                       : std::nullopt;
			state.active = marker;
			changed = changed || marker.has_value();
			if (out) {
				out->append(marker ? line.substr(1) : line);
				if (has_nl) {
					out->push_back('\n');
				}
			}
		}
		state.line_pos = has_nl ? LineStart::Begin : LineStart::MidLine;
		at = next_at;
	}
	return changed;
}

export [[nodiscard]] auto strip_unified_diff_markers(std::string_view text) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	auto state = DiffScanState{};
	std::ignore = scan_diff(text, state, out);
	return out;
}

export [[nodiscard]] auto detect_active_diff_marker(std::string_view tail) -> std::optional<DiffMarker> {
	auto state = DiffScanState{};
	std::ignore = scan_diff(tail, state, std::nullopt);
	return state.active;
}

export [[nodiscard]] auto apply_unified_diff_marker(std::string_view text, DiffMarker marker, LineStart head) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	auto const prefix = diff_marker_char(marker);
	for (auto idx = std::size_t{0}; idx < text.size(); ++idx) {
		if ((idx == 0 && head == LineStart::Begin) || (idx > 0 && text[idx - 1] == '\n')) {
			out.push_back(prefix);
		}
		out.push_back(text[idx]);
	}
	return out;
}

[[nodiscard]] constexpr auto score_sam_match(std::size_t match_len, std::size_t half_sat, double discount) -> double {
	return (static_cast<double>(match_len) / static_cast<double>(match_len + half_sat)) * discount;
}

[[nodiscard]] auto better_proposal(SuffixProposal const& a, SuffixProposal const& b) -> bool {
	if (a.tokens.empty() || b.tokens.empty()) {
		return !a.tokens.empty();
	}
	constexpr auto prio = std::array<std::uint8_t, 5>{0, 4, 2, 1, 3};
	return std::tuple{a.confidence, a.tokens.size(), a.match_len, prio[std::to_underlying(a.origin)]} >
	       std::tuple{b.confidence, b.tokens.size(), b.match_len, prio[std::to_underlying(b.origin)]};
}

[[nodiscard]] auto decode_raw_bytes(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens)
    -> core::Result<std::string, SuffixError> {
	auto out = std::string{};
	for (auto const tok : tokens) {
		if (tok < tokenizer::vocabulary) {
			auto const piece = tokenizer.token(tok);
			if (!piece) {
				return std::unexpected(SuffixError{.fault = SuffixFault::TokenizerCodecFailed});
			}
			out.append(*piece);
		}
	}
	return out;
}

/** SuffixDrafter v5: three synchronized bounded SAMs (Raw, JSON-shadow, Diff-shadow) plus numeric progressions. */
export class SuffixDrafter {
public:
	[[nodiscard]] static auto make(SuffixConfig config) -> core::Result<SuffixDrafter, SuffixError> {
		if (auto const valid = validate_suffix_config(config); !valid) {
			return std::unexpected(valid.error());
		}
		auto const s = [&] { return SuffixAutomaton::make(config.sam).value(); };
		return SuffixDrafter{config, {s(), s(), s()}};
	}

	auto reserve() -> void {
		for (auto& sam : sams_) {
			sam.reserve();
		}
	}

	auto clear() -> void {
		for (auto& sam : sams_) {
			sam.clear();
		}
		json_carry_ = JsonCarry::None;
		sync_ = {ShadowSync::IdenticalToRaw, ShadowSync::IdenticalToRaw};
		diff_state_ = DiffScanState{};
	}

	[[nodiscard]] auto ingest(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens) -> core::Result<void, SuffixError> {
		return ingest_with(tokenizer, tokens);
	}

	[[nodiscard]] auto ingest_with(std::optional<tokenizer::Tokenizer const&> tokenizer, std::span<Token const> tokens)
	    -> core::Result<void, SuffixError> {
		if (!tokenizer) {
			return sams_[0].extend_span(tokens) ? core::Result<void, SuffixError>{}
			                                    : std::unexpected(SuffixError{.fault = SuffixFault::TokenOutOfRange});
		}
		if (std::ranges::any_of(tokens, [](Token tok) { return std::size_t{tok} >= model::vocab; })) {
			return std::unexpected(SuffixError{.fault = SuffixFault::TokenOutOfRange});
		}
		if (tokens.empty()) {
			return {};
		}
		auto const decoded = decode_raw_bytes(*tokenizer, tokens);
		if (!decoded) {
			return std::unexpected(decoded.error());
		}
		auto next_carry = json_carry_;
		auto next_sync = sync_;
		auto const reencode = [&](std::string_view text, std::size_t idx) -> core::Result<std::vector<Token>, SuffixError> {
			auto encoded = encode_utf8_tokens(*tokenizer, text);
			if (!encoded) {
				return std::unexpected(SuffixError{.fault = SuffixFault::TokenizerCodecFailed});
			}
			next_sync[idx] = ShadowSync::Diverged;
			return std::move(*encoded);
		};
		auto json_reencoded = std::optional<std::vector<Token>>{};
		if (json_carry_ == JsonCarry::TrailingBackslash || has_json_escapes(*decoded) || decoded->ends_with('\\')) {
			auto work = next_carry == JsonCarry::TrailingBackslash ? ("\\" + *decoded) : *decoded;
			next_carry = JsonCarry::None;
			// Odd trailing backslash count leaves one incomplete escape across the chunk boundary.
			auto const last_other = work.find_last_not_of('\\');
			auto const trailing = last_other == std::string::npos ? work.size() : (work.size() - 1 - last_other);
			if ((trailing % 2) == 1) {
				work.pop_back();
				next_carry = JsonCarry::TrailingBackslash;
			}
			auto encoded = reencode(unescape_json_fragment(work), 0);
			if (!encoded) {
				return std::unexpected(encoded.error());
			}
			json_reencoded = std::move(*encoded);
		}

		auto next_diff = diff_state_;
		auto diff_reencoded = std::optional<std::vector<Token>>{};
		auto stripped = std::string{};
		stripped.reserve(decoded->size());
		if (scan_diff(*decoded, next_diff, stripped)) {
			auto encoded = reencode(stripped, 1);
			if (!encoded) {
				return std::unexpected(encoded.error());
			}
			diff_reencoded = std::move(*encoded);
		}

		core::invariant(sams_[0].extend_span(tokens).has_value());
		core::invariant(sams_[1].extend_span(json_reencoded ? std::span<Token const>{*json_reencoded} : tokens).has_value());
		core::invariant(sams_[2].extend_span(diff_reencoded ? std::span<Token const>{*diff_reencoded} : tokens).has_value());
		json_carry_ = next_carry;
		sync_ = next_sync;
		diff_state_ = next_diff;
		return {};
	}

	[[nodiscard]] auto propose(tokenizer::Tokenizer const& tokenizer, SuffixQuery query) -> core::Result<SuffixProposal, SuffixError> {
		return propose_with(tokenizer, {}, query);
	}

	[[nodiscard]] auto propose_with(std::optional<tokenizer::Tokenizer const&> tokenizer, std::span<Token const> virtual_prefix,
	                                SuffixQuery query) -> core::Result<SuffixProposal, SuffixError> {
		auto const max_drafts = std::min(query.max_draft_tokens, max_wide_draft_tokens);
		auto const tail = max_drafts > 0 ? build_query_tail(virtual_prefix, query.max_context_tokens) : std::vector<Token>{};
		if (tail.empty()) {
			return SuffixProposal{};
		}
		auto best = query_sam_direct(sams_[0], tail, max_drafts, CandidateOrigin::RawSam, 1.0);
		if (!tokenizer) {
			return best;
		}
		auto const consider = [&](SuffixProposal candidate) {
			if (better_proposal(candidate, best)) {
				best = std::move(candidate);
			}
		};
		auto const tail_text = decode_raw_bytes(*tokenizer, tail);
		if (!tail_text) {
			return std::unexpected(tail_text.error());
		}

		auto const tail_sv = std::string_view{*tail_text};
		auto json_canon = has_json_escapes(tail_sv)
		                      ? std::optional{unescape_json_fragment(tail_sv.ends_with('\\') ? tail_sv.substr(0, tail_sv.size() - 1) : tail_sv)}
		                      : std::nullopt;
		consider(query_shadow(*tokenizer, sams_[1], tail, max_drafts, sync_[0], CandidateOrigin::JsonShadowSam,
		                      config_.json_shadow_discount, std::move(json_canon),
		                      [](std::string_view cont) { return escape_json_fragment(cont); }));

		auto const diff_marker = detect_active_diff_marker(tail_sv);
		consider(query_shadow(*tokenizer, sams_[2], tail, max_drafts, sync_[1], CandidateOrigin::DiffShadowSam,
		                      config_.diff_shadow_discount,
		                      diff_marker ? std::optional{strip_unified_diff_markers(tail_sv)} : std::nullopt, [&](std::string_view cont) {
			                      return apply_unified_diff_marker(cont, diff_marker.value(),
			                                                       tail_sv.ends_with('\n') ? LineStart::Begin : LineStart::MidLine);
		                      }));

		if (auto numeric = propose_numeric(*tokenizer, tail, config_.numeric, max_drafts); numeric && *numeric) {
			auto& hit = numeric->value();
			auto const conf = hit.degree == ProgressionDegree::Arithmetic ? config_.numeric_arithmetic_confidence
			                                                              : config_.numeric_quadratic_confidence;
			consider(make_proposal(std::move(hit.tokens), hit.matched_terms, core::narrow<std::uint32_t>(hit.matched_terms), conf,
			                       CandidateOrigin::NumericProgression));
		}
		return best;
	}

	[[nodiscard]] auto json_sam() const -> SuffixAutomaton const& {
		return sams_[1];
	}

private:
	enum class JsonCarry : std::uint8_t { None, TrailingBackslash };
	enum class ShadowSync : std::uint8_t { IdenticalToRaw, Diverged };

	SuffixDrafter(SuffixConfig config, std::array<SuffixAutomaton, 3> sams) : config_{config}, sams_{std::move(sams)} {}

	[[nodiscard]] static auto make_proposal(std::vector<Token> tokens, std::size_t match_len, std::uint32_t frequency, double confidence,
	                                        CandidateOrigin origin) -> SuffixProposal {
		auto const width = tightest_wide_width(tokens.size());
		return width ? SuffixProposal{.tokens = std::move(tokens), .match_len = match_len, .frequency = frequency,
		                              .confidence = confidence, .chosen_width = width, .origin = origin}
		             : SuffixProposal{};
	}

	[[nodiscard]] auto query_sam_direct(SuffixAutomaton& sam, std::span<Token const> tail, std::size_t max_drafts, CandidateOrigin origin,
	                                    double discount) const -> SuffixProposal {
		auto const match = sam.query_longest_suffix(tail, max_drafts);
		if (!match || match->match_len < config_.min_match_len || match->continuation.empty()) {
			return SuffixProposal{};
		}
		return make_proposal({match->continuation.begin(), match->continuation.end()}, match->match_len, match->frequency,
		                     score_sam_match(match->match_len, config_.confidence_half_saturation, discount), origin);
	}

	template<class WrapFn>
	[[nodiscard]] auto query_shadow(tokenizer::Tokenizer const& tokenizer, SuffixAutomaton& sam, std::span<Token const> raw_tail,
	                                std::size_t max_drafts, ShadowSync sync, CandidateOrigin origin, double discount,
	                                std::optional<std::string> canonical_tail, WrapFn&& wrap) const -> SuffixProposal {
		if (!canonical_tail) {
			return sync == ShadowSync::Diverged ? query_sam_direct(sam, raw_tail, max_drafts, origin, discount) : SuffixProposal{};
		}
		auto const canon_tokens = encode_utf8_tokens(tokenizer, *canonical_tail);
		if (!canon_tokens || canon_tokens->empty()) {
			return SuffixProposal{};
		}
		auto const match = sam.query_longest_suffix(*canon_tokens, max_drafts);
		if (!match || match->match_len < config_.min_match_len) {
			return SuffixProposal{};
		}
		auto const cont_text = decode_raw_bytes(tokenizer, match->continuation);
		if (!cont_text) {
			return SuffixProposal{};
		}
		auto draft_tokens = encode_utf8_tokens(tokenizer, std::forward<WrapFn>(wrap)(*cont_text));
		if (!draft_tokens || draft_tokens->empty()) {
			return SuffixProposal{};
		}
		draft_tokens->resize(std::min(draft_tokens->size(), max_drafts));
		return make_proposal(std::move(*draft_tokens), match->match_len, match->frequency,
		                     score_sam_match(match->match_len, config_.confidence_half_saturation, discount), origin);
	}

	[[nodiscard]] auto build_query_tail(std::span<Token const> virtual_prefix, std::size_t max_context) const -> std::vector<Token> {
		auto const committed = sams_[0].tokens();
		auto const want = std::min(committed.size() + virtual_prefix.size(), max_context);
		auto const from_prefix = std::min(virtual_prefix.size(), want);
		auto const c_slice = committed.last(want - from_prefix);
		auto const p_slice = virtual_prefix.last(from_prefix);
		auto tail = std::vector<Token>{};
		tail.reserve(want);
		tail.insert(tail.end(), c_slice.begin(), c_slice.end());
		tail.insert(tail.end(), p_slice.begin(), p_slice.end());
		return tail;
	}

	SuffixConfig config_;
	std::array<SuffixAutomaton, 3> sams_;
	JsonCarry json_carry_ = JsonCarry::None;
	std::array<ShadowSync, 2> sync_{ShadowSync::IdenticalToRaw, ShadowSync::IdenticalToRaw};
	DiffScanState diff_state_;
};

}
