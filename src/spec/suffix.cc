// SPDX-License-Identifier: AGPL-3.0-only
export module engine.spec:suffix;

import std;
import engine.core;
import engine.model;
import engine.tokenizer;
import :numeric;
import :sam;

namespace engine::spec {

/** Leading 1-character marker used on lines of a unified diff hunk. */
export enum class DiffMarker : std::uint8_t {
	Context,
	Added,
	Removed,
};

/** Maps a `DiffMarker` to its single ASCII prefix character. */
export [[nodiscard]] constexpr auto diff_marker_char(DiffMarker marker) -> char {
	switch (marker) {
	case DiffMarker::Context:
		return ' ';
	case DiffMarker::Added:
		return '+';
	case DiffMarker::Removed:
		return '-';
	}
	std::unreachable();
}

/** Which candidate generator produced a `SuffixProposal`. */
export enum class CandidateOrigin : std::uint8_t {
	None,
	RawSam,
	JsonShadowSam,
	DiffShadowSam,
	NumericProgression,
};

/** Why `SuffixDrafter` construction, ingestion, or proposal failed. */
export enum class SuffixFault : std::uint8_t {
	InvalidSamConfig,
	InvalidNumericConfig,
	ZeroMinMatchLen,
	ZeroConfidenceHalfSaturation,
	InvalidDiscount,
	InvalidNumericConfidence,
	TokenOutOfRange,
	TokenizerCodecFailed,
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

/** Explicit caller-supplied configuration for `SuffixDrafter`. No field carries a hidden library default. */
export struct SuffixConfig {
	SamConfig sam;
	NumericConfig numeric;
	/** Minimum suffix match length (in tokens) required to consider a SAM candidate (`>= 1`). */
	std::size_t min_match_len;
	/** Suffix match length where raw SAM confidence equals 0.5 in `m / (m + half_sat)` (`>= 1`). */
	std::size_t confidence_half_saturation;
	/** Multiplicative confidence factor in `(0.0, 1.0]` applied to JSON-shadow candidates. */
	double json_shadow_discount;
	/** Multiplicative confidence factor in `(0.0, 1.0]` applied to unified-diff-shadow candidates. */
	double diff_shadow_discount;
	/** Confidence in `(0.0, 1.0]` assigned to an active arithmetic numeric progression. */
	double numeric_arithmetic_confidence;
	/** Confidence in `(0.0, 1.0]` assigned to an active quadratic numeric progression. */
	double numeric_quadratic_confidence;

	[[nodiscard]] constexpr auto operator==(SuffixConfig const&) const -> bool = default;
};

[[nodiscard]] auto is_unit_open_closed(double value) -> bool {
	return std::isfinite(value) && value > 0.0 && value <= 1.0;
}

/** Validates every bound and scoring factor in `SuffixConfig` at the caller boundary. */
export [[nodiscard]] auto validate_suffix_config(SuffixConfig const& config) -> core::Result<void, SuffixError> {
	if (!validate_sam_config(config.sam)) {
		return std::unexpected(SuffixError{.fault = SuffixFault::InvalidSamConfig});
	}
	if (!validate_numeric_config(config.numeric)) {
		return std::unexpected(SuffixError{.fault = SuffixFault::InvalidNumericConfig});
	}
	if (config.min_match_len == 0) {
		return std::unexpected(SuffixError{.fault = SuffixFault::ZeroMinMatchLen});
	}
	if (config.confidence_half_saturation == 0) {
		return std::unexpected(SuffixError{.fault = SuffixFault::ZeroConfidenceHalfSaturation});
	}
	if (!is_unit_open_closed(config.json_shadow_discount) || !is_unit_open_closed(config.diff_shadow_discount)) {
		return std::unexpected(SuffixError{.fault = SuffixFault::InvalidDiscount});
	}
	if (!is_unit_open_closed(config.numeric_arithmetic_confidence) || !is_unit_open_closed(config.numeric_quadratic_confidence)) {
		return std::unexpected(SuffixError{.fault = SuffixFault::InvalidNumericConfidence});
	}
	return {};
}

/**
 * Provisional baseline `SuffixConfig` tuned for code-edit, diff, and tool-JSON workloads until calibrated on live
 * 2x RTX 3090 benchmarks.
 * @limitKind provisional
 * @guards Wide-64 trigger precision, JSON/diff shadow re-tokenization acceptance, and numeric progression false-positive rate.
 * @measure Live 2x 3090 accepted-tokens-per-verify-row across code-edit, unified-diff, and JSON tool-call suites.
 */
export [[nodiscard]] auto provisional_suffix_config(SamConfig sam) -> core::Result<SuffixConfig, SuffixError> {
	auto const config = SuffixConfig{
	    .sam = sam,
	    .numeric =
	        NumericConfig{
	            .min_terms = 3,
	            .lookback_tokens = model::max_verify_rows,
	            .max_scan_bytes = model::max_verify_rows * model::df2_block_size,
	            .max_separator_bytes = model::max_verify_rows,
	            .max_terms_ahead = model::df2_block_size * 2,
	        },
	    .min_match_len = 3,
	    .confidence_half_saturation = 4,
	    .json_shadow_discount = 0.92,
	    .diff_shadow_discount = 0.90,
	    .numeric_arithmetic_confidence = 0.85,
	    .numeric_quadratic_confidence = 0.78,
	};
	if (auto const valid = validate_suffix_config(config); !valid) {
		return std::unexpected(valid.error());
	}
	return config;
}

/** Caller parameters for one `SuffixDrafter::propose` query. */
export struct SuffixQuery {
	/** Upper bound on drafted tokens returned (clamped to `max_wide_draft_tokens = model::max_verify_rows - 1`). */
	std::size_t max_draft_tokens;
	/** Maximum trailing context tokens examined against each SAM. */
	std::size_t max_context_tokens;

	[[nodiscard]] constexpr auto operator==(SuffixQuery const&) const -> bool = default;
};

/** Best scored suffix or numeric candidate and its tightest matching `WideWidth` bucket. */
export struct SuffixProposal {
	std::vector<Token> tokens;
	std::size_t match_len;
	std::uint32_t frequency;
	/** Calibrated confidence in `[0.0, 1.0]`. */
	double confidence;
	/** Tightest `WideWidth` covering `1 + tokens.size()` verify rows, or `std::nullopt` when empty. */
	std::optional<WideWidth> chosen_width;
	CandidateOrigin origin;

	[[nodiscard]] auto operator==(SuffixProposal const&) const -> bool = default;
};

/** Whether `text` contains at least one recognized JSON string escape sequence (`\"`, `\n`, `\t`, `\r`, `\\`, `\/`). */
export [[nodiscard]] auto has_json_escapes(std::string_view text) -> bool {
	for (auto idx = std::size_t{0}; idx + 1 < text.size(); ++idx) {
		if (text[idx] != '\\') {
			continue;
		}
		auto const next = text[idx + 1];
		if (next == '"' || next == '\\' || next == 'n' || next == 't' || next == 'r' || next == '/') {
			return true;
		}
	}
	return false;
}

/** Translates JSON string escapes (`\"`, `\n`, `\t`, `\r`, `\\`, `\/`) to their raw canonical characters. */
export [[nodiscard]] auto unescape_json_fragment(std::string_view text) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	for (auto idx = std::size_t{0}; idx < text.size(); ++idx) {
		if (text[idx] == '\\' && idx + 1 < text.size()) {
			auto const next = text[idx + 1];
			switch (next) {
			case '"':
				out.push_back('"');
				++idx;
				continue;
			case '\\':
				out.push_back('\\');
				++idx;
				continue;
			case 'n':
				out.push_back('\n');
				++idx;
				continue;
			case 't':
				out.push_back('\t');
				++idx;
				continue;
			case 'r':
				out.push_back('\r');
				++idx;
				continue;
			case '/':
				out.push_back('/');
				++idx;
				continue;
			default:
				break;
			}
		}
		out.push_back(text[idx]);
	}
	return out;
}

/** Escapes raw text characters (`"`, `\`, LF, TAB, CR) for emission inside a JSON string value. */
export [[nodiscard]] auto escape_json_fragment(std::string_view text) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	for (auto const ch : text) {
		switch (ch) {
		case '"':
			out.append("\\\"");
			break;
		case '\\':
			out.append("\\\\");
			break;
		case '\n':
			out.append("\\n");
			break;
		case '\t':
			out.append("\\t");
			break;
		case '\r':
			out.append("\\r");
			break;
		default:
			out.push_back(ch);
			break;
		}
	}
	return out;
}

[[nodiscard]] auto is_diff_header_line(std::string_view line) -> bool {
	return line.starts_with("+++ ") || line.starts_with("--- ") || line.starts_with("@@ ") || line.starts_with("diff --git ");
}

/**
 * Strips leading 1-character unified-diff markers (`+`, `-`, and ` ` context lines within diff hunks) and skips hunk
 * metadata headers so diff text matches raw source context.
 */
export [[nodiscard]] auto strip_unified_diff_markers(std::string_view text) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	auto in_hunk = false;
	auto at = std::size_t{0};
	while (at < text.size()) {
		auto const nl = text.find('\n', at);
		auto const has_nl = nl != std::string_view::npos;
		auto const line_end = has_nl ? nl : text.size();
		auto const line = text.substr(at, line_end - at);
		if (is_diff_header_line(line)) {
			if (line.starts_with("@@ ")) {
				in_hunk = true;
			}
		} else if (!line.empty() && (line[0] == '+' || line[0] == '-')) {
			in_hunk = true;
			out.append(line.substr(1));
			if (has_nl) {
				out.push_back('\n');
			}
		} else if (in_hunk && !line.empty() && line[0] == ' ') {
			out.append(line.substr(1));
			if (has_nl) {
				out.push_back('\n');
			}
		} else {
			in_hunk = false;
			out.append(line);
			if (has_nl) {
				out.push_back('\n');
			}
		}
		at = has_nl ? nl + 1 : text.size();
	}
	return out;
}

/**
 * Detects whether the tail of `text` is inside a unified diff hunk and returns the active line marker (`+`, `-`, or
 * ` ` context) for continuation re-prefixing.
 */
export [[nodiscard]] auto detect_active_diff_marker(std::string_view tail) -> std::optional<DiffMarker> {
	auto saw_hunk_signal = false;
	auto active = std::optional<DiffMarker>{};
	auto at = std::size_t{0};
	while (at < tail.size()) {
		auto const nl = tail.find('\n', at);
		auto const has_nl = nl != std::string_view::npos;
		auto const line_end = has_nl ? nl : tail.size();
		auto const line = tail.substr(at, line_end - at);
		if (is_diff_header_line(line)) {
			if (line.starts_with("@@ ")) {
				saw_hunk_signal = true;
				active = DiffMarker::Context;
			}
		} else if (!line.empty() && line[0] == '+') {
			saw_hunk_signal = true;
			active = DiffMarker::Added;
		} else if (!line.empty() && line[0] == '-') {
			saw_hunk_signal = true;
			active = DiffMarker::Removed;
		} else if (saw_hunk_signal && !line.empty() && line[0] == ' ') {
			active = DiffMarker::Context;
		} else if (!line.empty()) {
			saw_hunk_signal = false;
			active = std::nullopt;
		}
		at = has_nl ? nl + 1 : tail.size();
	}
	if (!saw_hunk_signal) {
		return std::nullopt;
	}
	return active;
}

/**
 * Re-applies `marker` at the start of every new line inside `text`. When `start_at_line_head` is `LineStart::Begin`
 * (the context ended right after `\n`), `marker` is also prepended before the first character of `text`.
 */
export enum class LineStart : std::uint8_t {
	MidLine,
	Begin,
};

export [[nodiscard]] auto apply_unified_diff_marker(std::string_view text, DiffMarker marker, LineStart start_at_line_head) -> std::string {
	auto out = std::string{};
	out.reserve(text.size());
	auto const prefix = diff_marker_char(marker);
	if (start_at_line_head == LineStart::Begin && !text.empty()) {
		out.push_back(prefix);
	}
	for (auto idx = std::size_t{0}; idx < text.size(); ++idx) {
		out.push_back(text[idx]);
		if (text[idx] == '\n' && idx + 1 < text.size()) {
			out.push_back(prefix);
		}
	}
	return out;
}

[[nodiscard]] constexpr auto origin_priority(CandidateOrigin origin) -> std::uint8_t {
	switch (origin) {
	case CandidateOrigin::None:
		return 0;
	case CandidateOrigin::DiffShadowSam:
		return 1;
	case CandidateOrigin::JsonShadowSam:
		return 2;
	case CandidateOrigin::NumericProgression:
		return 3;
	case CandidateOrigin::RawSam:
		return 4;
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto score_sam_match(std::size_t match_len, std::size_t half_saturation, double discount) -> double {
	auto const num = static_cast<double>(match_len);
	auto const den = static_cast<double>(match_len + half_saturation);
	return (num / den) * discount;
}

[[nodiscard]] auto better_proposal(SuffixProposal const& candidate, SuffixProposal const& incumbent) -> bool {
	if (candidate.tokens.empty()) {
		return false;
	}
	if (incumbent.tokens.empty()) {
		return true;
	}
	if (candidate.confidence != incumbent.confidence) {
		return candidate.confidence > incumbent.confidence;
	}
	if (candidate.tokens.size() != incumbent.tokens.size()) {
		return candidate.tokens.size() > incumbent.tokens.size();
	}
	if (candidate.match_len != incumbent.match_len) {
		return candidate.match_len > incumbent.match_len;
	}
	return origin_priority(candidate.origin) > origin_priority(incumbent.origin);
}

[[nodiscard]] auto decode_raw_bytes(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens)
    -> core::Result<std::string, SuffixError> {
	auto out = std::string{};
	for (auto const tok : tokens) {
		if (tok >= tokenizer::vocabulary) {
			continue;
		}
		auto const piece = tokenizer.token(tok);
		if (!piece) {
			return std::unexpected(SuffixError{.fault = SuffixFault::TokenizerCodecFailed});
		}
		out.append(*piece);
	}
	return out;
}

[[nodiscard]] auto encode_characters(tokenizer::Tokenizer const& tokenizer, std::string_view utf8)
    -> core::Result<std::vector<Token>, SuffixError> {
	if (utf8.empty()) {
		return std::vector<Token>{};
	}
	auto const pieces = std::array<tokenizer::Piece, 1>{
	    tokenizer::Text{.utf8 = utf8, .spelling = tokenizer::Spelling::Characters},
	};
	auto encoded = tokenizer.encode(pieces);
	if (!encoded) {
		return std::unexpected(SuffixError{.fault = SuffixFault::TokenizerCodecFailed});
	}
	return std::move(*encoded);
}

[[nodiscard]] auto empty_proposal() -> SuffixProposal {
	return SuffixProposal{
	    .tokens = {},
	    .match_len = 0,
	    .frequency = 0,
	    .confidence = 0.0,
	    .chosen_width = std::nullopt,
	    .origin = CandidateOrigin::None,
	};
}

/**
 * SuffixDrafter v5: maintains three synchronized bounded Suffix Automatons (Raw, JSON-escaped shadow, and
 * unified-diff shadow) alongside the polynomial numeric progression detector.
 */
export class SuffixDrafter {
public:
	[[nodiscard]] static auto make(SuffixConfig config) -> core::Result<SuffixDrafter, SuffixError> {
		if (auto const valid = validate_suffix_config(config); !valid) {
			return std::unexpected(valid.error());
		}
		auto raw = SuffixAutomaton::make(config.sam);
		auto json = SuffixAutomaton::make(config.sam);
		auto diff = SuffixAutomaton::make(config.sam);
		if (!raw || !json || !diff) {
			return std::unexpected(SuffixError{.fault = SuffixFault::InvalidSamConfig});
		}
		return SuffixDrafter{config, std::move(*raw), std::move(*json), std::move(*diff)};
	}

	/** Pre-allocates the full worst-case arenas for all three synchronized SAMs. */
	auto reserve() -> void {
		raw_sam_.reserve();
		json_sam_.reserve();
		diff_sam_.reserve();
	}

	/** Clears all three SAMs and shadow parser state while retaining allocated capacity. */
	auto clear() -> void {
		raw_sam_.clear();
		json_sam_.clear();
		diff_sam_.clear();
		json_carry_ = JsonCarry::None;
		json_sync_ = ShadowSync::IdenticalToRaw;
		diff_sync_ = ShadowSync::IdenticalToRaw;
		diff_hunk_ = DiffHunkState::Outside;
		diff_line_pos_ = LineStart::Begin;
	}

	/** Raw-only token ingestion (updates only the raw SAM; useful when no tokenizer is attached). */
	[[nodiscard]] auto ingest_raw(std::span<Token const> tokens) -> core::Result<void, SuffixError> {
		if (auto const extended = raw_sam_.extend_span(tokens); !extended) {
			return std::unexpected(SuffixError{.fault = SuffixFault::TokenOutOfRange});
		}
		return {};
	}

	/**
	 * Synchronized ingestion across all three views (Raw, JSON-escaped shadow, and unified-diff shadow). Validates all
	 * token IDs and encodings before mutating any SAM so failures remain atomic.
	 */
	[[nodiscard]] auto ingest(tokenizer::Tokenizer const& tokenizer, std::span<Token const> tokens) -> core::Result<void, SuffixError> {
		for (auto const tok : tokens) {
			if (std::size_t{tok} >= model::vocab) {
				return std::unexpected(SuffixError{.fault = SuffixFault::TokenOutOfRange});
			}
		}
		if (tokens.empty()) {
			return {};
		}
		auto const decoded = decode_raw_bytes(tokenizer, tokens);
		if (!decoded) {
			return std::unexpected(decoded.error());
		}

		// Prepare JSON-shadow canonical tokens before committing any state change.
		auto next_json_carry = json_carry_;
		auto next_json_sync = json_sync_;
		auto json_reencoded = std::optional<std::vector<Token>>{};
		auto const needs_json_transform =
		    json_carry_ == JsonCarry::TrailingBackslash || has_json_escapes(*decoded) || decoded->ends_with('\\');
		if (needs_json_transform) {
			auto work = std::string{};
			work.reserve(decoded->size() + 1);
			if (next_json_carry == JsonCarry::TrailingBackslash) {
				work.push_back('\\');
				next_json_carry = JsonCarry::None;
			}
			work.append(*decoded);
			// Count trailing consecutive backslashes; an odd count leaves one incomplete escape across the chunk boundary.
			auto trailing_slashes = std::size_t{0};
			while (trailing_slashes < work.size() && work[work.size() - 1 - trailing_slashes] == '\\') {
				trailing_slashes += 1;
			}
			if ((trailing_slashes % 2) == 1) {
				work.pop_back();
				next_json_carry = JsonCarry::TrailingBackslash;
			}
			auto const unescaped = unescape_json_fragment(work);
			auto encoded = encode_characters(tokenizer, unescaped);
			if (!encoded) {
				return std::unexpected(encoded.error());
			}
			json_reencoded = std::move(*encoded);
			next_json_sync = ShadowSync::Diverged;
		}

		// Prepare unified-diff-shadow canonical tokens using the streaming line-head state machine.
		auto next_diff_hunk = diff_hunk_;
		auto next_diff_pos = diff_line_pos_;
		auto next_diff_sync = diff_sync_;
		auto diff_reencoded = std::optional<std::vector<Token>>{};
		if (auto const stripped = transform_diff_stream(*decoded, next_diff_hunk, next_diff_pos)) {
			auto encoded = encode_characters(tokenizer, *stripped);
			if (!encoded) {
				return std::unexpected(encoded.error());
			}
			diff_reencoded = std::move(*encoded);
			next_diff_sync = ShadowSync::Diverged;
		}

		// Commit all three SAMs together once every transform succeeded.
		core::invariant(raw_sam_.extend_span(tokens).has_value());
		if (json_reencoded) {
			core::invariant(json_sam_.extend_span(*json_reencoded).has_value());
		} else {
			core::invariant(json_sam_.extend_span(tokens).has_value());
		}
		if (diff_reencoded) {
			core::invariant(diff_sam_.extend_span(*diff_reencoded).has_value());
		} else {
			core::invariant(diff_sam_.extend_span(tokens).has_value());
		}
		json_carry_ = next_json_carry;
		json_sync_ = next_json_sync;
		diff_hunk_ = next_diff_hunk;
		diff_line_pos_ = next_diff_pos;
		diff_sync_ = next_diff_sync;
		return {};
	}

	/** Proposes from the raw SAM only (no tokenizer required). */
	[[nodiscard]] auto propose_raw(SuffixQuery query) -> SuffixProposal {
		return propose_raw_after(std::span<Token const>{}, query);
	}

	/** Proposes from the raw SAM as if `virtual_prefix` immediately followed the committed history. */
	[[nodiscard]] auto propose_raw_after(std::span<Token const> virtual_prefix, SuffixQuery query) -> SuffixProposal {
		auto const max_drafts = std::min(query.max_draft_tokens, max_wide_draft_tokens);
		if (max_drafts == 0 || query.max_context_tokens == 0) {
			return empty_proposal();
		}
		auto const tail = build_query_tail(virtual_prefix, query.max_context_tokens);
		if (tail.empty()) {
			return empty_proposal();
		}
		return query_sam_direct(raw_sam_, tail, max_drafts, CandidateOrigin::RawSam, 1.0);
	}

	/**
	 * Scores raw, JSON-shadow, unified-diff-shadow, and numeric candidates against the current sequence tail and
	 * returns the highest-confidence proposal with its tightest `WideWidth`.
	 */
	[[nodiscard]] auto propose(tokenizer::Tokenizer const& tokenizer, SuffixQuery query) -> core::Result<SuffixProposal, SuffixError> {
		return propose_after(tokenizer, std::span<Token const>{}, query);
	}

	/**
	 * Same as `propose`, but evaluates candidates as if `virtual_prefix` (for example a Grammar Jump-Forward forced
	 * chain) immediately followed the current committed history, without mutating any SAM.
	 */
	[[nodiscard]] auto propose_after(tokenizer::Tokenizer const& tokenizer, std::span<Token const> virtual_prefix, SuffixQuery query)
	    -> core::Result<SuffixProposal, SuffixError> {
		auto const max_drafts = std::min(query.max_draft_tokens, max_wide_draft_tokens);
		if (max_drafts == 0 || query.max_context_tokens == 0) {
			return empty_proposal();
		}
		auto const tail = build_query_tail(virtual_prefix, query.max_context_tokens);
		if (tail.empty()) {
			return empty_proposal();
		}

		// 1. Raw SAM candidate.
		auto best = query_sam_direct(raw_sam_, tail, max_drafts, CandidateOrigin::RawSam, 1.0);

		auto const tail_text = decode_raw_bytes(tokenizer, tail);
		if (!tail_text) {
			return std::unexpected(tail_text.error());
		}

		// 2. JSON-escaped shadow SAM candidate (handles both raw->JSON and JSON->raw directions).
		if (has_json_escapes(*tail_text)) {
			auto query_text = std::string_view{*tail_text};
			if (query_text.ends_with('\\')) {
				query_text.remove_suffix(1);
			}
			auto const unescaped = unescape_json_fragment(query_text);
			auto const canon_tokens = encode_characters(tokenizer, unescaped);
			if (canon_tokens && !canon_tokens->empty()) {
				if (auto const match = json_sam_.query_longest_suffix(*canon_tokens, max_drafts)) {
					if (match->match_len >= config_.min_match_len) {
						if (auto const cont_text = decode_raw_bytes(tokenizer, match->continuation)) {
							auto const escaped = escape_json_fragment(*cont_text);
							if (auto draft_tokens = encode_characters(tokenizer, escaped); draft_tokens && !draft_tokens->empty()) {
								if (draft_tokens->size() > max_drafts) {
									draft_tokens->resize(max_drafts);
								}
								auto const candidate = make_proposal(
								    std::move(*draft_tokens), match->match_len, match->frequency,
								    score_sam_match(match->match_len, config_.confidence_half_saturation, config_.json_shadow_discount),
								    CandidateOrigin::JsonShadowSam);
								if (better_proposal(candidate, best)) {
									best = candidate;
								}
							}
						}
					}
				}
			}
		} else if (json_sync_ == ShadowSync::Diverged) {
			auto const candidate =
			    query_sam_direct(json_sam_, tail, max_drafts, CandidateOrigin::JsonShadowSam, config_.json_shadow_discount);
			if (better_proposal(candidate, best)) {
				best = candidate;
			}
		}

		// 3. Unified-diff shadow SAM candidate (handles both raw->diff and diff->raw directions).
		if (auto const marker = detect_active_diff_marker(*tail_text)) {
			auto const stripped_tail = strip_unified_diff_markers(*tail_text);
			auto const canon_tokens = encode_characters(tokenizer, stripped_tail);
			if (canon_tokens && !canon_tokens->empty()) {
				if (auto const match = diff_sam_.query_longest_suffix(*canon_tokens, max_drafts)) {
					if (match->match_len >= config_.min_match_len) {
						if (auto const cont_text = decode_raw_bytes(tokenizer, match->continuation)) {
							auto const line_start = tail_text->ends_with('\n') ? LineStart::Begin : LineStart::MidLine;
							auto const prefixed = apply_unified_diff_marker(*cont_text, *marker, line_start);
							if (auto draft_tokens = encode_characters(tokenizer, prefixed); draft_tokens && !draft_tokens->empty()) {
								if (draft_tokens->size() > max_drafts) {
									draft_tokens->resize(max_drafts);
								}
								auto const candidate = make_proposal(
								    std::move(*draft_tokens), match->match_len, match->frequency,
								    score_sam_match(match->match_len, config_.confidence_half_saturation, config_.diff_shadow_discount),
								    CandidateOrigin::DiffShadowSam);
								if (better_proposal(candidate, best)) {
									best = candidate;
								}
							}
						}
					}
				}
			}
		} else if (diff_sync_ == ShadowSync::Diverged) {
			auto const candidate =
			    query_sam_direct(diff_sam_, tail, max_drafts, CandidateOrigin::DiffShadowSam, config_.diff_shadow_discount);
			if (better_proposal(candidate, best)) {
				best = candidate;
			}
		}

		// 4. Polynomial / arithmetic numeric progression candidate.
		if (auto numeric = propose_numeric(tokenizer, tail, config_.numeric, max_drafts)) {
			auto& maybe_hit = *numeric;
			if (maybe_hit) {
				auto& hit = *maybe_hit;
				auto const conf = hit.degree == ProgressionDegree::Arithmetic ? config_.numeric_arithmetic_confidence
				                                                              : config_.numeric_quadratic_confidence;
				auto const candidate =
				    make_proposal(std::move(hit.tokens), hit.matched_terms, core::narrow<std::uint32_t>(hit.matched_terms), conf,
					              CandidateOrigin::NumericProgression);
				if (better_proposal(candidate, best)) {
					best = candidate;
				}
			}
		}

		return best;
	}

	[[nodiscard]] auto raw_sam() const -> SuffixAutomaton const& {
		return raw_sam_;
	}

	[[nodiscard]] auto json_sam() const -> SuffixAutomaton const& {
		return json_sam_;
	}

	[[nodiscard]] auto diff_sam() const -> SuffixAutomaton const& {
		return diff_sam_;
	}

	[[nodiscard]] auto config() const -> SuffixConfig const& {
		return config_;
	}

private:
	enum class JsonCarry : std::uint8_t {
		None,
		TrailingBackslash,
	};

	enum class ShadowSync : std::uint8_t {
		IdenticalToRaw,
		Diverged,
	};

	enum class DiffHunkState : std::uint8_t {
		Outside,
		Inside,
	};

	SuffixDrafter(SuffixConfig config, SuffixAutomaton raw, SuffixAutomaton json, SuffixAutomaton diff)
	    : config_{config}, raw_sam_{std::move(raw)}, json_sam_{std::move(json)}, diff_sam_{std::move(diff)} {}

	[[nodiscard]] static auto make_proposal(std::vector<Token> tokens, std::size_t match_len, std::uint32_t frequency, double confidence,
	                                        CandidateOrigin origin) -> SuffixProposal {
		auto const width = tightest_wide_width(tokens.size());
		if (!width) {
			return empty_proposal();
		}
		return SuffixProposal{
		    .tokens = std::move(tokens),
		    .match_len = match_len,
		    .frequency = frequency,
		    .confidence = confidence,
		    .chosen_width = width,
		    .origin = origin,
		};
	}

	[[nodiscard]] auto query_sam_direct(SuffixAutomaton& sam, std::span<Token const> tail, std::size_t max_drafts, CandidateOrigin origin,
	                                    double discount) const -> SuffixProposal {
		auto const match = sam.query_longest_suffix(tail, max_drafts);
		if (!match || match->match_len < config_.min_match_len || match->continuation.empty()) {
			return empty_proposal();
		}
		auto tokens = std::vector<Token>{match->continuation.begin(), match->continuation.end()};
		auto const conf = score_sam_match(match->match_len, config_.confidence_half_saturation, discount);
		return make_proposal(std::move(tokens), match->match_len, match->frequency, conf, origin);
	}

	[[nodiscard]] auto build_query_tail(std::span<Token const> virtual_prefix, std::size_t max_context) const -> std::vector<Token> {
		auto const committed = raw_sam_.tokens();
		auto const total = committed.size() + virtual_prefix.size();
		auto const want = std::min(total, max_context);
		auto tail = std::vector<Token>{};
		tail.reserve(want);
		auto const from_prefix = std::min(virtual_prefix.size(), want);
		auto const from_committed = want - from_prefix;
		if (from_committed > 0) {
			auto const slice = committed.last(from_committed);
			tail.insert(tail.end(), slice.begin(), slice.end());
		}
		if (from_prefix > 0) {
			auto const slice = virtual_prefix.last(from_prefix);
			tail.insert(tail.end(), slice.begin(), slice.end());
		}
		return tail;
	}

	[[nodiscard]] static auto transform_diff_stream(std::string_view input, DiffHunkState& hunk_state, LineStart& line_pos)
	    -> std::optional<std::string> {
		auto out = std::string{};
		out.reserve(input.size());
		auto changed = false;
		auto at = std::size_t{0};
		while (at < input.size()) {
			if (line_pos == LineStart::Begin) {
				auto const rest = input.substr(at);
				if (is_diff_header_line(rest)) {
					changed = true;
					if (rest.starts_with("@@ ")) {
						hunk_state = DiffHunkState::Inside;
					}
					auto const nl = input.find('\n', at);
					if (nl == std::string_view::npos) {
						line_pos = LineStart::MidLine;
						break;
					}
					at = nl + 1;
					line_pos = LineStart::Begin;
					continue;
				}
				auto const ch = input[at];
				if (ch == '\n') {
					out.push_back('\n');
					++at;
					continue;
				}
				if (ch == '+' || ch == '-') {
					hunk_state = DiffHunkState::Inside;
					line_pos = LineStart::MidLine;
					changed = true;
					++at;
					continue;
				}
				if (hunk_state == DiffHunkState::Inside && ch == ' ') {
					line_pos = LineStart::MidLine;
					changed = true;
					++at;
					continue;
				}
				hunk_state = DiffHunkState::Outside;
				line_pos = LineStart::MidLine;
				out.push_back(ch);
				++at;
				continue;
			}
			auto const ch = input[at];
			out.push_back(ch);
			if (ch == '\n') {
				line_pos = LineStart::Begin;
			}
			++at;
		}
		if (!changed) {
			return std::nullopt;
		}
		return out;
	}

	SuffixConfig config_;
	SuffixAutomaton raw_sam_;
	SuffixAutomaton json_sam_;
	SuffixAutomaton diff_sam_;
	JsonCarry json_carry_ = JsonCarry::None;
	ShadowSync json_sync_ = ShadowSync::IdenticalToRaw;
	ShadowSync diff_sync_ = ShadowSync::IdenticalToRaw;
	DiffHunkState diff_hunk_ = DiffHunkState::Outside;
	LineStart diff_line_pos_ = LineStart::Begin;
};

}
