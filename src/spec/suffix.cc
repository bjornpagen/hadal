// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:suffix;

import std;
import engine.core;
import engine.model;
import engine.tokenizer;
import :numeric;
import :sam;

namespace engine::spec {

export enum class DiffMarker : char { Context = ' ', Added = '+', Removed = '-' };
export enum class LineStart : std::uint8_t { MidLine, Begin };
// Origin breaks otherwise equal proposal ranks.
export enum class CandidateOrigin : std::uint8_t { None, DiffShadowSam, JsonShadowSam, NumericProgression, RawSam };

export [[nodiscard]] constexpr auto diff_marker_char(DiffMarker marker) -> char {
	return std::to_underlying(marker);
}

export enum class SuffixFault : std::uint8_t {
	InvalidSamConfig, InvalidNumericConfig, ZeroMinMatchLen, ZeroConfidenceHalfSaturation,
	InvalidDiscount, InvalidNumericConfidence, TokenOutOfRange
};

export struct [[nodiscard]] SuffixError {
	SuffixFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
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
	double confidence = 0.0;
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
[[nodiscard]] auto scan_diff(std::string_view input, DiffScanState& state) -> std::optional<std::string> {
	auto out = std::optional<std::string>{};
	auto kept = 0UZ;
	for (auto at = 0UZ; at < input.size();) {
		auto const nl = input.find('\n', at);
		auto const has_nl = nl != std::string_view::npos;
		auto const next_at = has_nl ? nl + 1 : input.size();
		auto const line = input.substr(at, (has_nl ? nl : input.size()) - at);
		if (state.line_pos == LineStart::Begin && !line.empty()) {
			auto skip = 0UZ;
			if (line.starts_with("+++ ") || line.starts_with("--- ") || line.starts_with("@@ ") || line.starts_with("diff --git ")) {
				skip = next_at - at;
				if (line.starts_with("@@ ")) {
					state.active = DiffMarker::Context;
				}
			} else {
				state.active = line.front() == '+'                    ? std::optional{DiffMarker::Added}
				             : line.front() == '-'                    ? std::optional{DiffMarker::Removed}
				             : (state.active && line.front() == ' ') ? std::optional{DiffMarker::Context}
				                                                      : std::nullopt;
				skip = state.active ? 1UZ : 0UZ;
			}
			// Plain prompts need no shadow bytes. Copy only the spans between removed markers.
			if (skip != 0) {
				if (!out) { out.emplace().reserve(input.size()); }
				out->append(input.substr(kept, at - kept));
				kept = at + skip;
			}
		}
		state.line_pos = has_nl ? LineStart::Begin : LineStart::MidLine;
		at = next_at;
	}
	if (out) { out->append(input.substr(kept)); }
	return out;
}

export [[nodiscard]] auto strip_unified_diff_markers(std::string_view text) -> std::string {
	auto state = DiffScanState{};
	auto out = scan_diff(text, state);
	return out ? std::move(*out) : std::string{text};
}

export [[nodiscard]] auto detect_active_diff_marker(std::string_view tail) -> std::optional<DiffMarker> {
	auto state = DiffScanState{};
	std::ignore = scan_diff(tail, state);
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

[[nodiscard]] auto proposal_rank(SuffixProposal const& p) {
	return std::tuple{p.confidence, p.tokens.size(), p.match_len, p.origin};
}

[[nodiscard]] auto decode_raw_bytes(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens) -> std::string {
	auto out = std::string{};
	for (auto const tok : tokens) {
		// Only padding rows lack a spelling.
		if (auto const piece = tokenizer.token(tok)) {
			out.append(*piece);
		}
	}
	return out;
}

export class SuffixDrafter {
public:
	[[nodiscard]] static auto make(SuffixConfig config) -> core::Result<SuffixDrafter, SuffixError> {
		if (auto const valid = validate_suffix_config(config); !valid) {
			return std::unexpected(valid.error());
		}
		return SuffixDrafter{config, SuffixAutomaton::make(config.sam).value()};
	}

	[[nodiscard]] auto ingest(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens) -> core::Result<void, SuffixError> {
		if (std::ranges::any_of(tokens, [](Token tok) { return std::size_t{tok} >= model::vocab; })) {
			return std::unexpected(SuffixError{.fault = SuffixFault::TokenOutOfRange});
		}
		if (tokens.empty()) {
			return {};
		}
		auto decoded = decode_raw_bytes(tokenizer, tokens);
		// Until its first rewrite a shadow has the same history as the raw index. Fork before advancing that history.
		auto const append = [&](std::optional<SuffixAutomaton>& shadow, std::optional<std::string> const& rewritten) {
			if (rewritten) {
				if (!shadow) { shadow.emplace(raw_); }
				core::invariant(shadow->extend_span(tokenizer.encode_fragment(*rewritten)).has_value());
			} else if (shadow) {
				core::invariant(shadow->extend_span(tokens).has_value());
			}
		};
		append(diff_, scan_diff(decoded, diff_state_));

		auto json = std::optional<std::string>{};
		if (json_carry_ == JsonCarry::TrailingBackslash || decoded.ends_with('\\') || has_json_escapes(decoded)) {
			if (json_carry_ == JsonCarry::TrailingBackslash) {
				decoded.insert(0, 1, '\\');
			}
			json_carry_ = JsonCarry::None;
			// Odd trailing backslash count leaves one incomplete escape across the chunk boundary.
			auto const last_other = decoded.find_last_not_of('\\');
			auto const trailing = last_other == std::string::npos ? decoded.size() : (decoded.size() - 1 - last_other);
			if ((trailing % 2) == 1) {
				decoded.pop_back();
				json_carry_ = JsonCarry::TrailingBackslash;
			}
			json = unescape_json_fragment(decoded);
		}
		append(json_, json);
		core::invariant(raw_.extend_span(tokens).has_value());
		return {};
	}

	[[nodiscard]] auto propose(tokenizer::Tokenizer const& tokenizer, std::span<Token const> virtual_prefix, SuffixQuery query)
	    -> SuffixProposal {
		auto const max_drafts = std::min(query.max_draft_tokens, max_wide_draft_tokens);
		if (max_drafts == 0) { return {}; }
		auto const prefix = virtual_prefix.last(std::min(virtual_prefix.size(), query.max_context_tokens));
		auto const committed = raw_.tokens();
		auto const history = committed.last(std::min(committed.size(), query.max_context_tokens - prefix.size()));
		auto const tail = std::views::concat(history, prefix) | std::ranges::to<std::vector>();
		if (tail.empty()) { return {}; }

		auto best = SuffixProposal{};
		auto const consider = [&](std::vector<Token> tokens, std::size_t length, double confidence, CandidateOrigin origin) {
			if (tokens.empty()) { return; }
			tokens.resize(std::min(tokens.size(), max_drafts));
			auto candidate = SuffixProposal{.tokens = std::move(tokens), .match_len = length, .confidence = confidence, .origin = origin};
			if (proposal_rank(candidate) > proposal_rank(best)) { best = std::move(candidate); }
		};
		auto const search = [&](SuffixAutomaton& index, std::span<Token const> key, CandidateOrigin origin, double discount,
		                        std::invocable<std::span<Token const>> auto render) {
			auto const match = index.query_longest_suffix(key, max_drafts);
			if (!match || match->match_len < config_.min_match_len) { return; }
			auto const length = match->match_len;
			auto const score = static_cast<double>(length) / static_cast<double>(length + config_.confidence_half_saturation) * discount;
			// Ties need the rendered token count. A strictly lower score can never win.
			if (score >= best.confidence) { consider(render(match->continuation), length, score, origin); }
		};
		auto const direct = [](std::span<Token const> ids) { return ids | std::ranges::to<std::vector>(); };
		auto const shadow = [&](std::optional<SuffixAutomaton>& index, CandidateOrigin origin, double discount,
		                        std::optional<std::string> const& canonical, std::invocable<std::string_view> auto wrap) {
			if (!canonical) {
				if (index) { search(*index, tail, origin, discount, direct); }
				return;
			}
			if (auto const key = encode_utf8_tokens(tokenizer, *canonical)) {
				search(index ? *index : raw_, *key, origin, discount, [&](std::span<Token const> ids) {
					return encode_utf8_tokens(tokenizer, wrap(decode_raw_bytes(tokenizer, ids))).value_or(std::vector<Token>{});
				});
			}
		};
		search(raw_, tail, CandidateOrigin::RawSam, 1.0, direct);
		auto const tail_text = decode_raw_bytes(tokenizer, tail);
		auto const tail_sv = std::string_view{tail_text};
		auto const json_canon = has_json_escapes(tail_sv)
		                            ? std::optional{unescape_json_fragment(tail_sv.ends_with('\\') ? tail_sv.substr(0, tail_sv.size() - 1) : tail_sv)}
		                            : std::nullopt;
		shadow(json_, CandidateOrigin::JsonShadowSam, config_.json_shadow_discount, json_canon, escape_json_fragment);

		auto state = DiffScanState{};
		auto diff = scan_diff(tail_sv, state);
		if (!state.active) { diff.reset(); }
		shadow(diff_, CandidateOrigin::DiffShadowSam, config_.diff_shadow_discount, diff, [&](std::string_view cont) {
			return apply_unified_diff_marker(cont, state.active.value(), state.line_pos);
		});

		if (best.confidence > std::max(config_.numeric_arithmetic_confidence, config_.numeric_quadratic_confidence)) { return best; }
		if (auto numeric = propose_numeric(tokenizer, tail, config_.numeric, max_drafts); numeric && *numeric) {
			auto& hit = numeric->value();
			auto const conf = hit.degree == ProgressionDegree::Arithmetic ? config_.numeric_arithmetic_confidence
			                                                              : config_.numeric_quadratic_confidence;
			consider(std::move(hit.tokens), hit.matched_terms, conf, CandidateOrigin::NumericProgression);
		}
		return best;
	}

private:
	enum class JsonCarry : std::uint8_t { None, TrailingBackslash };

	SuffixDrafter(SuffixConfig config, SuffixAutomaton raw) : config_{config}, raw_{std::move(raw)} {}

	SuffixConfig config_;
	SuffixAutomaton raw_;
	std::optional<SuffixAutomaton> json_, diff_;
	JsonCarry json_carry_ = JsonCarry::None;
	DiffScanState diff_state_;
};

}
