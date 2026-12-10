// SPDX-License-Identifier: AGPL-3.0-only
//
// Comprehensive GoogleTest suite (`engine.testing`) covering every component of `engine.spec`:
// 1. Bounded Suffix Automaton + Link-Cut Tree vs independent brute-force oracle across 220+ random & adversarial
//    sequences + deterministic compaction and error classification;
// 2. Arithmetic / quadratic / hex / prefixed / negative / zero-padded numeric progressions + real tokenizer codec;
// 3. `SuffixDrafter v5` raw + JSON-escaped shadow + unified-diff shadow SAMs + numeric detector on real Qwen4 tokens;
// 4. Grammar Jump-Forward + grammar-legal suffix extension + rollback safety with `engine.grammar`;
// 5. Adaptive 3-tier `SpecController` transitions (Solo Wide-64 -> deferred DFlash2 ring catch-up -> c>=2 Native MTP
//    -> solo DFlash2 -> low-acceptance switch -> fallback NoDraft -> reprobe & error protocol).
import std;
import engine.core;
import engine.grammar;
import engine.model;
import engine.spec;
import engine.testing;
import engine.tokenizer;

namespace {

namespace core = engine::core;
namespace grammar = engine::grammar;
namespace model = engine::model;
namespace spec = engine::spec;
namespace t = engine::testing;
namespace tokenizer = engine::tokenizer;

using spec::Token;

// ---------------------------------------------------------------------------
// 1. Independent brute-force oracle for Bounded SAM + Link-Cut Tree
// ---------------------------------------------------------------------------

struct BruteMatch {
	std::size_t continuation_pos;
	std::size_t match_len;
	std::uint32_t frequency;
	std::vector<Token> continuation;

	[[nodiscard]] auto operator==(BruteMatch const&) const -> bool = default;
};

/**
 * Plain O(N^2) specification of `SuffixAutomaton::query_longest_suffix`:
 * finds the longest non-empty suffix of `suffix` that occurs strictly before the active tail (`end < tokens.size() - 1`),
 * returns its exact occurrence count across the whole window `[0, tokens.size())`, and continues from its most recent
 * occurrence strictly before the tail.
 */
[[nodiscard]] auto brute_longest_suffix(std::span<Token const> tokens, std::span<Token const> suffix, std::size_t max_continuation)
    -> std::optional<BruteMatch> {
	if (suffix.empty() || max_continuation == 0 || tokens.size() < 2) {
		return std::nullopt;
	}
	auto const max_len = std::min(suffix.size(), tokens.size() - 1);
	for (auto len = max_len; len >= 1; --len) {
		auto const needle = suffix.last(len);
		auto freq = std::uint32_t{0};
		auto latest_non_tail = std::optional<std::size_t>{};
		for (auto end = len - 1; end < tokens.size(); ++end) {
			auto const start = end + 1 - len;
			if (std::ranges::equal(tokens.subspan(start, len), needle)) {
				freq += 1;
				if (end + 1 < tokens.size()) {
					latest_non_tail = end;
				}
			}
		}
		if (latest_non_tail) {
			auto const cont_pos = *latest_non_tail + 1;
			auto const take = std::min(max_continuation, tokens.size() - cont_pos);
			return BruteMatch{
			    .continuation_pos = cont_pos,
			    .match_len = len,
			    .frequency = freq,
			    .continuation = {tokens.begin() + core::narrow<std::ptrdiff_t>(cont_pos),
			                     tokens.begin() + core::narrow<std::ptrdiff_t>(cont_pos + take)},
			};
		}
	}
	return std::nullopt;
}

auto check_sam_matches_oracle(t::Context& ctx, spec::SuffixAutomaton& sam, std::span<Token const> query, std::size_t max_cont,
                              std::string_view label) -> bool {
	auto const actual = sam.query_longest_suffix(query, max_cont);
	auto const expected = brute_longest_suffix(sam.tokens(), query, max_cont);
	if (!ctx.expect_eq(actual.has_value(), expected.has_value())) {
		ctx.fail(std::format("{}: presence mismatch (actual={}, expected={})", label, actual.has_value(), expected.has_value()));
		return false;
	}
	if (!actual || !expected) {
		return true;
	}
	auto const actual_vec = std::vector<Token>{actual->continuation.begin(), actual->continuation.end()};
	if (actual->continuation_pos != expected->continuation_pos || actual->match_len != expected->match_len ||
	    actual->frequency != expected->frequency || actual_vec != expected->continuation) {
		ctx.fail(std::format("{}: mismatch (pos {} vs {}, len {} vs {}, freq {} vs {})", label, actual->continuation_pos,
		                     expected->continuation_pos, actual->match_len, expected->match_len, actual->frequency, expected->frequency));
		return false;
	}
	return true;
}

auto sam_config_validation_and_wide_widths(t::Context& ctx) -> void {
	// WideWidth / verify_rows / tightest_wide_width exhaustive across 0..65.
	ctx.expect(!spec::tightest_wide_width(0).has_value(), "0 drafts has no WideWidth");
	ctx.expect(!spec::tightest_wide_width(64).has_value(), "64 drafts exceeds max_wide_draft_tokens (63)");
	for (auto d = std::size_t{1}; d <= spec::max_wide_draft_tokens; ++d) {
		auto const w = spec::tightest_wide_width(d);
		ctx.expect(w.has_value(), "every draft count in 1..63 maps to a WideWidth");
		if (!w) {
			return;
		}
		ctx.expect_ge(spec::max_drafts_for(*w), d);
		ctx.expect_eq(spec::verify_rows(*w), spec::max_drafts_for(*w) + 1);
	}
	ctx.expect_eq(spec::tightest_wide_width(7), std::optional{spec::WideWidth::W8});
	ctx.expect_eq(spec::tightest_wide_width(8), std::optional{spec::WideWidth::W16});
	ctx.expect_eq(spec::tightest_wide_width(15), std::optional{spec::WideWidth::W16});
	ctx.expect_eq(spec::tightest_wide_width(16), std::optional{spec::WideWidth::W32});
	ctx.expect_eq(spec::tightest_wide_width(31), std::optional{spec::WideWidth::W32});
	ctx.expect_eq(spec::tightest_wide_width(32), std::optional{spec::WideWidth::W48});
	ctx.expect_eq(spec::tightest_wide_width(47), std::optional{spec::WideWidth::W48});
	ctx.expect_eq(spec::tightest_wide_width(48), std::optional{spec::WideWidth::W64});
	ctx.expect_eq(spec::tightest_wide_width(63), std::optional{spec::WideWidth::W64});

	// Config validation & error classification.
	auto const zero = spec::SuffixAutomaton::make({.max_tokens = 0, .retain_tokens = 0});
	auto const huge = spec::SuffixAutomaton::make({.max_tokens = model::max_positions + 1, .retain_tokens = 0});
	auto const bad_retain = spec::SuffixAutomaton::make({.max_tokens = 16, .retain_tokens = 16});
	ctx.expect(!zero && zero.error().fault == spec::SamFault::CapacityZero, "zero capacity refused");
	ctx.expect(!huge && huge.error().fault == spec::SamFault::CapacityExceedsContext, "capacity > max_positions refused");
	ctx.expect(!bad_retain && bad_retain.error().fault == spec::SamFault::InvalidRetainWindow, "retain >= max refused");
	for (auto const fault :
	     {spec::SamFault::CapacityZero, spec::SamFault::CapacityExceedsContext, spec::SamFault::InvalidRetainWindow, spec::SamFault::TokenOutOfRange}) {
		ctx.expect_eq(spec::SamError{.fault = fault}.retry(), core::Retry::Permanent);
	}

	// Failure-transparent extend_span: out-of-range trailing token mutates zero state.
	auto sam = spec::SuffixAutomaton::make({.max_tokens = 32, .retain_tokens = 16});
	if (!ctx.expect(sam.has_value(), "valid SAM created")) {
		return;
	}
	sam->reserve();
	auto const ok = sam->extend_span(std::array<Token, 3>{1, 2, 3});
	ctx.expect(ok.has_value(), "valid span accepted");
	auto const bad_batch = std::array<Token, 3>{4, 5, core::narrow<Token>(model::vocab)};
	auto const refused = sam->extend_span(bad_batch);
	ctx.expect(!refused && refused.error().fault == spec::SamFault::TokenOutOfRange, "out-of-range token refused");
	ctx.expect_eq(sam->size(), std::size_t{3});
}

auto sam_vs_bruteforce_oracle_random_and_adversarial(t::Context& ctx) -> void {
	auto rng = t::generator(0x5A3'2026ULL);

	// 1. 220 random sequences across varied alphabets {2, 3, 5, 16, 256} and lengths.
	constexpr auto alphabets = std::array<Token, 5>{2, 3, 5, 16, 256};
	for (auto trial = std::size_t{0}; trial < 220; ++trial) {
		auto const alpha = alphabets[trial % alphabets.size()];
		auto const len = std::size_t{4} + static_cast<std::size_t>(rng() % 72);
		auto sam = spec::SuffixAutomaton::make({.max_tokens = 256, .retain_tokens = 128});
		if (!ctx.expect(sam.has_value(), "SAM constructed")) {
			return;
		}
		auto seq = std::vector<Token>(len);
		for (auto& tok : seq) {
			tok = core::narrow<Token>(rng() % alpha);
		}
		if (!ctx.expect(sam->extend_span(seq).has_value(), "random sequence ingested")) {
			return;
		}
		// Check self-suffix queries of varying tail lengths + unseen-prefix + random queries.
		for (auto qlen = std::size_t{1}; qlen <= std::min(len, std::size_t{14}); ++qlen) {
			auto const tail = std::span<Token const>{seq}.last(qlen);
			if (!check_sam_matches_oracle(ctx, *sam, tail, 16, "random_tail")) {
				return;
			}
		}
		for (auto q = std::size_t{0}; q < 8; ++q) {
			auto query = std::vector<Token>(1 + static_cast<std::size_t>(rng() % 10));
			for (auto& tok : query) {
				tok = core::narrow<Token>(rng() % (alpha + 1));
			}
			if (!check_sam_matches_oracle(ctx, *sam, query, 1 + static_cast<std::size_t>(rng() % 12), "random_query")) {
				return;
			}
		}
	}

	// 2. Adversarial sequences: unary run, Fibonacci word, Thue-Morse word, periodic-with-break, tail-only suffix link.
	auto const check_sequence = [&](std::span<Token const> seq, std::string_view name) -> bool {
		auto sam = spec::SuffixAutomaton::make({.max_tokens = 512, .retain_tokens = 256});
		if (!ctx.expect(sam.has_value(), "adversarial SAM created")) {
			return false;
		}
		if (!ctx.expect(sam->extend_span(seq).has_value(), "adversarial sequence ingested")) {
			return false;
		}
		for (auto qlen = std::size_t{1}; qlen <= std::min(seq.size(), std::size_t{32}); ++qlen) {
			if (!check_sam_matches_oracle(ctx, *sam, seq.last(qlen), 32, name)) {
				return false;
			}
		}
		// Also probe interior substrings ending at random positions to test every state's LCT frequency.
		for (auto end = std::size_t{1}; end < seq.size(); end += std::max<std::size_t>(1, seq.size() / 16)) {
			auto const sub_len = std::min(end, std::size_t{10});
			if (!check_sam_matches_oracle(ctx, *sam, seq.subspan(end - sub_len, sub_len), 16, name)) {
				return false;
			}
		}
		return true;
	};

	// Unary run: 120 identical tokens.
	auto const unary = std::vector<Token>(120, 7);
	if (!check_sequence(unary, "unary")) {
		return;
	}

	// Fibonacci word (~144 tokens): maximally dense suffix-link clones.
	auto fib_a = std::vector<Token>{0};
	auto fib_b = std::vector<Token>{0, 1};
	while (fib_b.size() < 144) {
		auto next = fib_b;
		next.append_range(fib_a);
		fib_a = std::move(fib_b);
		fib_b = std::move(next);
	}
	if (!check_sequence(fib_b, "fibonacci")) {
		return;
	}

	// Thue-Morse word (128 tokens): cube-free, rich suffix tree.
	auto tm = std::vector<Token>{0};
	while (tm.size() < 128) {
		auto const cur = tm.size();
		for (auto i = std::size_t{0}; i < cur; ++i) {
			tm.push_back(1 - tm[i]);
		}
	}
	if (!check_sequence(tm, "thue_morse")) {
		return;
	}

	// Tail-only unique suffix whose proper suffix repeated earlier: forces suffix-link fallback in query_longest_suffix.
	auto const tail_unique = std::vector<Token>{1, 2, 3, 4, 9, 9, 2, 3, 4, 8, 8, 5, 2, 3, 4};
	if (!check_sequence(tail_unique, "tail_only_fallback")) {
		return;
	}
}

auto sam_deterministic_compaction_matches_oracle(t::Context& ctx) -> void {
	auto rng = t::generator(0xC039'AC7ULL);
	for (auto const cfg : std::array<spec::SamConfig, 3>{
	         spec::SamConfig{.max_tokens = 24, .retain_tokens = 0},
	         spec::SamConfig{.max_tokens = 24, .retain_tokens = 12},
	         spec::SamConfig{.max_tokens = 24, .retain_tokens = 1},
	     }) {
		auto sam = spec::SuffixAutomaton::make(cfg);
		if (!ctx.expect(sam.has_value(), "compaction SAM created")) {
			return;
		}
		sam->reserve();
		auto model_window = std::vector<Token>{};
		auto expected_compactions = std::uint64_t{0};
		for (auto step = std::size_t{0}; step < 120; ++step) {
			auto const tok = core::narrow<Token>(rng() % 4);
			if (model_window.size() == cfg.max_tokens) {
				expected_compactions += 1;
				if (cfg.retain_tokens == 0) {
					model_window.clear();
				} else {
					auto const drop = model_window.size() - cfg.retain_tokens;
					model_window.erase(model_window.begin(), model_window.begin() + core::narrow<std::ptrdiff_t>(drop));
				}
			}
			model_window.push_back(tok);
			if (!ctx.expect(sam->extend(tok).has_value(), "extend succeeds across compactions")) {
				return;
			}
			ctx.expect_eq(sam->compactions(), expected_compactions);
			ctx.expect(std::ranges::equal(sam->tokens(), model_window), "SAM token window matches retained tail exactly");
			if (!check_sam_matches_oracle(ctx, *sam, std::span<Token const>{model_window}.last(std::min<std::size_t>(8, model_window.size())),
			                              16, "post_compaction")) {
				return;
			}
		}
		sam->clear();
		ctx.expect_eq(sam->size(), std::size_t{0});
		ctx.expect(!sam->query_longest_suffix(std::array<Token, 2>{0, 1}, 8).has_value(), "cleared SAM returns no matches");
	}
}

// ---------------------------------------------------------------------------
// 2. Numeric progressions: arithmetic / quadratic / hex / prefixed / negative
// ---------------------------------------------------------------------------

auto numeric_progressions_cover_all_families(t::Context& ctx, tokenizer::Tokenizer const& tok) -> void {
	auto constexpr cfg = spec::NumericConfig{
	    .min_terms = 3,
	    .lookback_tokens = 64,
	    .max_scan_bytes = 512,
	    .max_separator_bytes = 32,
	    .max_terms_ahead = 4,
	};

	// Config validation errors.
	ctx.expect(!spec::validate_numeric_config({.min_terms = 2, .lookback_tokens = 1, .max_scan_bytes = 1, .max_separator_bytes = 1, .max_terms_ahead = 1}),
	           "min_terms < 3 refused");
	ctx.expect(!spec::validate_numeric_config({.min_terms = 3, .lookback_tokens = 0, .max_scan_bytes = 1, .max_separator_bytes = 1, .max_terms_ahead = 1}),
	           "lookback_tokens == 0 refused");

	// Arithmetic ascending + partial separator tail.
	{
		auto const r = spec::detect_progression("10, 20, 30,", cfg);
		if (ctx.expect(r.has_value() && r->has_value(), "arithmetic progression detected")) {
			auto const& p = r->value();
			ctx.expect_eq(p.degree, spec::ProgressionDegree::Arithmetic);
			ctx.expect_eq(p.base, spec::NumericBase::Decimal);
			ctx.expect_eq(p.step, std::int64_t{10});
			ctx.expect_eq(p.second_diff, std::int64_t{0});
			ctx.expect_eq(p.predicted_values, (std::vector<std::int64_t>{40, 50, 60, 70}));
			ctx.expect_eq(p.continuation_text, std::string{" 40, 50, 60, 70"});
		}
	}

	// Zero-padded arithmetic.
	{
		auto const r = spec::detect_progression("001, 002, 003", cfg);
		if (ctx.expect(r.has_value() && r->has_value(), "zero-padded arithmetic detected")) {
			ctx.expect_eq(r->value().continuation_text, std::string{", 004, 005, 006, 007"});
		}
	}

	// Quadratic progression (squares: 1, 4, 9, 16 -> 25, 36, 49, 64).
	{
		auto const r = spec::detect_progression("1, 4, 9, 16", cfg);
		if (ctx.expect(r.has_value() && r->has_value(), "quadratic progression detected")) {
			auto const& p = r->value();
			ctx.expect_eq(p.degree, spec::ProgressionDegree::Quadratic);
			ctx.expect_eq(p.second_diff, std::int64_t{2});
			ctx.expect_eq(p.predicted_values, (std::vector<std::int64_t>{25, 36, 49, 64}));
			ctx.expect_eq(p.continuation_text, std::string{", 25, 36, 49, 64"});
		}
	}

	// Hex progressions (lowercase, uppercase, uppercase 0X, zero-padded, and negative stop).
	{
		auto const lower = spec::detect_progression("0x08, 0x0a, 0x0c", cfg);
		if (ctx.expect(lower.has_value() && lower->has_value(), "lowercase padded hex detected")) {
			ctx.expect_eq(lower->value().base, spec::NumericBase::Hex);
			ctx.expect_eq(lower->value().continuation_text, std::string{", 0x0e, 0x10, 0x12, 0x14"});
		}
		auto const upper = spec::detect_progression("0X10 | 0X1A | 0X24", cfg);
		if (ctx.expect(upper.has_value() && upper->has_value(), "uppercase 0X hex detected")) {
			ctx.expect_eq(upper->value().continuation_text, std::string{" | 0X2E | 0X38 | 0X42 | 0X4C"});
		}
		auto const desc_hex = spec::detect_progression("0x06, 0x04, 0x02", cfg);
		if (ctx.expect(desc_hex.has_value() && desc_hex->has_value(), "descending hex stops cleanly at 0x00")) {
			ctx.expect_eq(desc_hex->value().predicted_values, (std::vector<std::int64_t>{0}));
		}
	}

	// Prefixed progression ("item_0\nitem_1\nitem_2\nitem_").
	{
		auto const r = spec::detect_progression("item_0\nitem_1\nitem_2\nitem_", cfg);
		if (ctx.expect(r.has_value() && r->has_value(), "prefixed progression detected")) {
			ctx.expect_eq(r->value().predicted_values, (std::vector<std::int64_t>{3, 4, 5, 6}));
			ctx.expect_eq(r->value().continuation_text, std::string{"3\nitem_4\nitem_5\nitem_6"});
		}
	}

	// Negative progressions (ascending through zero and descending).
	{
		auto const neg_up = spec::detect_progression("-10, -7, -4", cfg);
		if (ctx.expect(neg_up.has_value() && neg_up->has_value(), "ascending negative progression detected")) {
			ctx.expect_eq(neg_up->value().predicted_values, (std::vector<std::int64_t>{-1, 2, 5, 8}));
			ctx.expect_eq(neg_up->value().continuation_text, std::string{", -1, 2, 5, 8"});
		}
		auto const neg_down = spec::detect_progression("-2, -4, -6", cfg);
		if (ctx.expect(neg_down.has_value() && neg_down->has_value(), "descending negative progression detected")) {
			ctx.expect_eq(neg_down->value().predicted_values, (std::vector<std::int64_t>{-8, -10, -12, -14}));
		}
	}

	// Non-progressions return nullopt cleanly (constant values, decimals, mixed hex case).
	ctx.expect(spec::detect_progression("5, 5, 5", cfg).value() == std::nullopt, "constant run is not a progression");
	ctx.expect(spec::detect_progression("1.5, 2.5, 3.5", cfg).value() == std::nullopt, "fractional decimals skipped");
	ctx.expect(spec::detect_progression("0x0a, 0x0B, 0x0c", cfg).value() == std::nullopt, "mixed hex case rejected");

	// Real Qwen4 tokenizer round-trip via `propose_numeric`.
	auto const pieces = std::array<tokenizer::Piece, 1>{
	    tokenizer::Text{.utf8 = "row_100, row_200, row_300", .spelling = tokenizer::Spelling::Characters},
	};
	auto const encoded = tok.encode(pieces);
	if (!ctx.expect(encoded.has_value(), "numeric prompt encoded")) {
		return;
	}
	auto const proposal = spec::propose_numeric(tok, *encoded, cfg, 32);
	if (ctx.expect(proposal.has_value() && proposal->has_value(), "propose_numeric produced tokenized continuation")) {
		auto const decoded = tok.decode(proposal->value().tokens);
		ctx.expect(decoded.has_value() && *decoded == ", row_400, row_500, row_600, row_700",
		           "decoded numeric proposal matches exact continuation");
	}
}

// ---------------------------------------------------------------------------
// 3. SuffixDrafter v5: Raw + JSON shadow + Unified-diff shadow on real Qwen4
// ---------------------------------------------------------------------------

[[nodiscard]] auto encode_chars(tokenizer::Tokenizer const& tok, std::string_view utf8) -> std::vector<Token> {
	auto const pieces = std::array<tokenizer::Piece, 1>{
	    tokenizer::Text{.utf8 = utf8, .spelling = tokenizer::Spelling::Characters},
	};
	auto encoded = tok.encode(pieces);
	core::invariant(encoded.has_value());
	return std::move(*encoded);
}

auto suffix_drafter_v5_raw_json_and_diff_shadows(t::Context& ctx, tokenizer::Tokenizer const& tok) -> void {
	auto const cfg = spec::provisional_suffix_config({.max_tokens = 4096, .retain_tokens = 2048});
	if (!ctx.expect(cfg.has_value(), "provisional_suffix_config valid")) {
		return;
	}

	// 1. Raw SAM on real C++ code repetition.
	{
		auto drafter = spec::SuffixDrafter::make(*cfg);
		if (!ctx.expect(drafter.has_value(), "SuffixDrafter constructed")) {
			return;
		}
		drafter->reserve();
		auto const code = std::string_view{
		    "auto compute_alpha(int row, int col) -> float {\n"
		    "    return static_cast<float>(row * 16 + col) * 0.25F;\n"
		    "}\n"
		    "// Second copy starts below:\n"
		    "auto compute_alpha(int row, int col)"};
		ctx.expect(drafter->ingest(tok, encode_chars(tok, code)).has_value(), "raw code ingested");
		auto const prop = drafter->propose(tok, {.max_draft_tokens = 32, .max_context_tokens = 32});
		if (ctx.expect(prop.has_value(), "raw proposal succeeds")) {
			ctx.expect_eq(prop->origin, spec::CandidateOrigin::RawSam);
			ctx.expect(!prop->tokens.empty(), "raw proposal non-empty");
			ctx.expect(prop->chosen_width.has_value(), "chosen_width populated");
			auto const text = tok.decode(prop->tokens);
			ctx.expect(text.has_value() && text->starts_with(" -> float {\n"), "raw continuation matches source code");
		}
	}

	// 2. JSON-escaped shadow SAM: ingest raw code with quotes/newlines/tabs, query JSON-escaped string tail!
	{
		auto drafter = spec::SuffixDrafter::make(*cfg);
		if (!ctx.expect(drafter.has_value(), "JSON shadow drafter created")) {
			return;
		}
		auto const raw_source = std::string_view{
		    "def format_report(title):\n\tmsg = \"Status: \" + title\n\treturn msg + \"\\nDone\"\n"};
		auto const json_tail = std::string_view{
		    R"({"content": "def format_report(title):\n\tmsg = \"Status:)"};
		ctx.expect(drafter->ingest(tok, encode_chars(tok, raw_source)).has_value(), "raw source ingested");
		ctx.expect(drafter->ingest(tok, encode_chars(tok, json_tail)).has_value(), "JSON-escaped prefix ingested");
		auto const prop = drafter->propose(tok, {.max_draft_tokens = 32, .max_context_tokens = 48});
		if (ctx.expect(prop.has_value(), "JSON shadow proposal succeeds")) {
			ctx.expect_eq(prop->origin, spec::CandidateOrigin::JsonShadowSam);
			auto const text = tok.decode(prop->tokens);
			ctx.expect(text.has_value() && text->find("\\n\\treturn msg") != std::string::npos,
			           "JSON shadow re-escapes continuation cleanly for JSON string emission");
		}

		// Verify chunked trailing backslash carry across consecutive ingest() calls.
		drafter->clear();
		ctx.expect(drafter->ingest(tok, encode_chars(tok, "alpha\\")).has_value(), "chunk ending in backslash ingested");
		ctx.expect(drafter->ingest(tok, encode_chars(tok, "nbeta")).has_value(), "following chunk resolves escape");
		auto const json_decoded = tok.decode(drafter->json_sam().tokens());
		ctx.expect(json_decoded.has_value() && *json_decoded == "alpha\nbeta", "streaming backslash carry unescaped cleanly");
	}

	// 3. Unified-diff shadow SAM: ingest raw file, query inside a multi-line `+` unified diff hunk!
	{
		auto drafter = spec::SuffixDrafter::make(*cfg);
		if (!ctx.expect(drafter.has_value(), "diff shadow drafter created")) {
			return;
		}
		auto const raw_file = std::string_view{
		    "int accumulate_tile(int base, int stride) {\n"
		    "    int total = base + stride;\n"
		    "    return total * 4;\n"
		    "}\n"};
		auto const diff_prefix = std::string_view{
		    "diff --git a/tile.cc b/tile.cc\n"
		    "--- a/tile.cc\n"
		    "+++ b/tile.cc\n"
		    "@@ -1,4 +1,4 @@\n"
		    "+int accumulate_tile(int base, int stride) {\n"
		    "+    int total = base + stride;\n"};
		ctx.expect(drafter->ingest(tok, encode_chars(tok, raw_file)).has_value(), "raw file ingested");
		ctx.expect(drafter->ingest(tok, encode_chars(tok, diff_prefix)).has_value(), "multi-line diff hunk ingested");
		auto const prop = drafter->propose(tok, {.max_draft_tokens = 32, .max_context_tokens = 48});
		if (ctx.expect(prop.has_value(), "diff shadow proposal succeeds")) {
			ctx.expect_eq(prop->origin, spec::CandidateOrigin::DiffShadowSam);
			auto const text = tok.decode(prop->tokens);
			ctx.expect(text.has_value() && text->starts_with("+    return total * 4;\n+}"),
			           "diff shadow matches across '+' line boundaries and re-prefixes every emitted line with '+'");
		}
	}

	// 4. Unified-diff helpers round-trip sanity.
	ctx.expect_eq(spec::escape_json_fragment(spec::unescape_json_fragment(R"(a\nb\t\"c\"\\d)")), R"(a\nb\t\"c\"\\d)");
	ctx.expect_eq(spec::detect_active_diff_marker("@@ -1,2 +1,2 @@\n-old line\n"), std::optional{spec::DiffMarker::Removed});
	ctx.expect_eq(spec::apply_unified_diff_marker("foo\nbar\n", spec::DiffMarker::Added, spec::LineStart::Begin), "+foo\n+bar\n");
}

// ---------------------------------------------------------------------------
// 4. Grammar Jump-Forward + grammar-legal suffix extension + rollback safety
// ---------------------------------------------------------------------------

struct ByteVocab {
	grammar::Vocabulary vocabulary;
	grammar::Layout layout;
	std::array<Token, 128> char_to_token{};
	Token end_token = 0;

	[[nodiscard]] auto encode_ascii(std::string_view text) const -> std::vector<Token> {
		auto out = std::vector<Token>{};
		out.reserve(text.size());
		for (auto const ch : text) {
			out.push_back(char_to_token[static_cast<std::size_t>(static_cast<unsigned char>(ch))]);
		}
		return out;
	}
};

/** Single-byte unambiguous vocabulary so forced literal chains in JSON schemas have exact popcount == 1 at every token. */
[[nodiscard]] auto make_ascii_vocab() -> ByteVocab {
	auto result = ByteVocab{
	    .vocabulary = grammar::Vocabulary::make({}, {}, {.tokens = 1, .rows = 1}),
	    .layout = {},
	};
	auto tokens = std::vector<grammar::TokenBytes>{};
	auto next_id = Token{0};
	for (auto ch = std::uint32_t{32}; ch < 127; ++ch) {
		auto const id = next_id++;
		result.char_to_token[ch] = id;
		tokens.push_back(grammar::TokenBytes{.token = id, .bytes = std::string(1, static_cast<char>(ch)), .row = id});
	}
	result.end_token = next_id++;
	result.layout = grammar::Layout{.tokens = next_id, .rows = next_id};
	auto const ends = std::array{grammar::EndToken{.token = result.end_token, .row = result.end_token}};
	result.vocabulary = grammar::Vocabulary::make(tokens, ends, result.layout);
	return result;
}

auto grammar_jump_forward_extension_and_rollback_safety(t::Context& ctx) -> void {
	auto const vocab = make_ascii_vocab();
	// Strict grammar with a 16-token deterministic forced prefix `{"ok":true,"id":` followed by digits `[1-9][0-9]*` and `}`.
	constexpr auto strict_pattern = R"(\{"ok":true,"id":[1-9][0-9]*\})";
	auto compiled = grammar::compile_regex(strict_pattern);
	if (!ctx.expect(compiled.has_value(), "strict JSON regex grammar compiled")) {
		return;
	}
	auto matcher = grammar::Matcher::make(std::move(*compiled), vocab.layout);
	auto const initial_mask = matcher.mask(vocab.vocabulary);
	if (!ctx.expect(initial_mask.has_value(), "initial grammar mask computed")) {
		return;
	}
	auto const initial_allowed_count = initial_mask->count();
	auto const initial_committed = matcher.committed();

	auto const policy_cfg = spec::provisional_policy_config();
	auto tracker = spec::AcceptanceTracker::make(policy_cfg);
	if (!ctx.expect(tracker.has_value(), "AcceptanceTracker constructed")) {
		return;
	}

	auto const step_ctx = spec::StepContext{
	    .active_streams = 1,
	    .verify_row_budget = model::max_verify_rows,
	    .regime = spec::RegimeHint::Adaptive,
	    .dflash2 = spec::Dflash2Availability::Available,
	    .mtp = model::MtpMode::Included,
	};
	auto const empty_suffix = spec::SuffixProposal{
	    .tokens = {},
	    .match_len = 0,
	    .frequency = 0,
	    .confidence = 0.0,
	    .chosen_width = std::nullopt,
	    .origin = spec::CandidateOrigin::None,
	};

	// Candidate suffix right after the forced prefix: "42}" is grammar-legal, followed by illegal "ZZZ".
	auto const ext_candidates = vocab.encode_ascii("42}ZZZ");
	auto const view = spec::ActiveGrammarView{.matcher = matcher, .vocabulary = vocab.vocabulary};
	auto const plan = spec::select_plan_with_extension(
	    *tracker, step_ctx, empty_suffix, view,
	    [&](std::span<Token const> forced, std::size_t max_append) -> std::vector<Token> {
		    ctx.expect(!forced.empty(), "extension proposer receives non-empty forced chain");
		    auto const take = std::min(ext_candidates.size(), max_append);
		    return {ext_candidates.begin(), ext_candidates.begin() + core::narrow<std::ptrdiff_t>(take)};
	    });

	if (!ctx.expect(plan.has_value(), "select_plan_with_extension succeeded")) {
		return;
	}
	auto const* jump = std::get_if<spec::JumpForwardPlan>(&*plan);
	if (!ctx.expect(jump != nullptr, "Grammar Jump-Forward selected")) {
		return;
	}
	ctx.expect_eq(jump->forced_count, std::size_t{16});
	ctx.expect_eq(jump->suffix_extended_count, std::size_t{3});
	ctx.expect_eq(jump->tokens.size(), jump->forced_count + jump->suffix_extended_count);
	ctx.expect_eq(spec::draft_source(*plan), spec::DraftSource::GrammarJumpForward);
	ctx.expect_eq(spec::draft_count(*plan), jump->tokens.size());
	ctx.expect_eq(spec::plan_verify_rows(*plan), 1 + jump->tokens.size());

	// Rollback safety: matcher committed count, ended state, and exact allowed token count are 100% preserved!
	ctx.expect_eq(matcher.committed(), initial_committed);
	ctx.expect(!matcher.ended(), "matcher remains open after non-mutating Jump-Forward");
	auto const post_mask = matcher.mask(vocab.vocabulary);
	ctx.expect(post_mask.has_value() && post_mask->count() == initial_allowed_count, "allowed token mask unchanged after rollback");

	// Advancing every token in JumpForwardPlan::tokens succeeds and leaves the grammar accepting!
	for (auto const tok : jump->tokens) {
		if (!ctx.expect(matcher.advance(vocab.vocabulary, tok).has_value(), "every Jump-Forward token is strictly grammar-legal")) {
			return;
		}
	}
	ctx.expect(matcher.accepting(), "advancing forced chain + legal suffix reaches accepting state");
	matcher.rollback(jump->tokens.size());
	ctx.expect_eq(matcher.committed(), initial_committed);

	// 0-cost mask-free fast path vs Masked mode at a non-forced choice point (regex "(a|b|c)+").
	auto branch_grammar = grammar::compile_regex("(a|b|c)+");
	if (!ctx.expect(branch_grammar.has_value(), "branching regex compiled")) {
		return;
	}
	auto branch_matcher = grammar::Matcher::make(std::move(*branch_grammar), vocab.layout);
	auto const branch_view = spec::ActiveGrammarView{.matcher = branch_matcher, .vocabulary = vocab.vocabulary};
	auto const masked_plan = spec::select_plan(*tracker, step_ctx, empty_suffix, {}, branch_view);
	auto const unmasked_plan = spec::select_plan(*tracker, step_ctx, empty_suffix, {}, std::nullopt);
	if (ctx.expect(masked_plan.has_value() && unmasked_plan.has_value(), "both masked and unmasked plans succeed")) {
		auto const* m_df2 = std::get_if<spec::Dflash2Plan>(&*masked_plan);
		auto const* u_df2 = std::get_if<spec::Dflash2Plan>(&*unmasked_plan);
		ctx.expect(m_df2 != nullptr && m_df2->mask_mode == spec::GrammarMaskMode::Masked, "constrained path enables Masked mode");
		ctx.expect(u_df2 != nullptr && u_df2->mask_mode == spec::GrammarMaskMode::Unconstrained,
		           "unconstrained path uses 0-cost mask-free fast path");
	}
}

// ---------------------------------------------------------------------------
// 5. Adaptive 3-tier SpecController transitions & protocol validation
// ---------------------------------------------------------------------------

auto spec_controller_adaptive_3tier_transitions(t::Context& ctx) -> void {
	auto cfg = spec::provisional_controller_config({.max_tokens = 1024, .retain_tokens = 512});
	if (!ctx.expect(cfg.has_value(), "provisional_controller_config valid")) {
		return;
	}
	cfg->policy.min_steps_before_switch = 3;
	cfg->policy.dflash2_reprobe_interval = 4;
	cfg->policy.fallback_reprobe_interval = 3;

	auto ctrl = spec::SpecController::make(*cfg);
	if (!ctx.expect(ctrl.has_value(), "SpecController constructed")) {
		return;
	}
	ctrl->reserve();

	// Ingest a prompt containing a strong repeating 24-token motif followed by its first 9 tokens at the tail
	// (match_len = 9 -> confidence 9/(9+4) = 0.692 >= 0.65, continuation = 15 tokens >= 8).
	auto prompt = std::vector<Token>{};
	for (auto t_id = Token{10}; t_id < 34; ++t_id) {
		prompt.push_back(t_id);
	}
	prompt.push_back(99);
	for (auto t_id = Token{10}; t_id < 19; ++t_id) {
		prompt.push_back(t_id);
	}
	ctx.expect(ctrl->ingest_prompt_raw(prompt, spec::PromptRingState::Synced).has_value(), "prompt ingested");
	ctx.expect_eq(ctrl->deferred_tap_tokens(), std::uint32_t{0});

	auto const solo_ctx = spec::StepContext{
	    .active_streams = 1,
	    .verify_row_budget = model::max_verify_rows,
	    .regime = spec::RegimeHint::Adaptive,
	    .dflash2 = spec::Dflash2Availability::Available,
	    .mtp = model::MtpMode::Included,
	};

	// Step 1: Solo Wide-64 Suffix fires (c == 1, high-confidence >= 8-token match), deferring DFlash2 KV ring!
	auto const s1 = ctrl->plan_step_raw(solo_ctx, std::nullopt);
	if (!ctx.expect(s1.has_value(), "Solo Wide-64 plan succeeds")) {
		return;
	}
	auto const* wide = std::get_if<spec::SuffixWidePlan>(&s1->plan);
	if (!ctx.expect(wide != nullptr, "Tier 1 Solo Wide-64 selected on strong suffix match")) {
		return;
	}
	ctx.expect_eq(wide->dflash_defer, spec::LazyDflashDefer::Defer);
	ctx.expect_ge(wide->tokens.size(), std::size_t{8});
	ctx.expect_eq(s1->dflash_catchup.ring_inject_tokens, std::uint32_t{0});
	ctx.expect(ctrl->in_flight(), "controller tracks in-flight step");

	// Protocol safety: double plan_step fails with StepAlreadyInFlight.
	auto const dup_plan = ctrl->plan_step_raw(solo_ctx, std::nullopt);
	ctx.expect(!dup_plan && dup_plan.error().fault == spec::ControllerFault::StepAlreadyInFlight, "double plan refused");

	// Settle Wide-64 with 10 accepted drafts + 1 novel bonus token (breaks the motif for next step).
	auto committed_1 = std::vector<Token>{wide->tokens.begin(), wide->tokens.begin() + 10};
	committed_1.push_back(501);
	auto const v1 = ctrl->on_verified_raw({
	    .source = spec::DraftSource::SuffixWide,
	    .drafted_count = wide->tokens.size(),
	    .accepted_drafts = 10,
	    .bonus = spec::BonusToken::Included,
	    .committed_tokens = committed_1,
	});
	ctx.expect(v1.has_value(), "Wide-64 settlement succeeds");
	ctx.expect(!ctrl->in_flight(), "controller returns to Ready after settlement");
	ctx.expect_eq(ctrl->deferred_tap_tokens(), std::uint32_t{11});

	// Step 2: Back to solo DFlash2 (no suffix match after novel token 501) -> AppendDeferred catch-up of 11 taps!
	auto const s2 = ctrl->plan_step_raw(solo_ctx, std::nullopt);
	if (!ctx.expect(s2.has_value(), "solo DFlash2 plan succeeds")) {
		return;
	}
	auto const* df2 = std::get_if<spec::Dflash2Plan>(&s2->plan);
	if (!ctx.expect(df2 != nullptr, "Tier 2 solo DFlash2 selected")) {
		return;
	}
	ctx.expect_eq(s2->dflash_catchup.sync_mode, spec::RingSyncMode::AppendDeferred);
	ctx.expect_eq(s2->dflash_catchup.deferred_tap_tokens, std::uint32_t{11});
	ctx.expect_eq(s2->dflash_catchup.ring_inject_tokens, std::uint32_t{11});

	// Settle DFlash2 step -> deferred_tap_tokens resets to 0!
	ctx.expect(ctrl->on_verified_raw({
	                   .source = spec::DraftSource::Dflash2,
	                   .drafted_count = df2->draft_depth,
	                   .accepted_drafts = 0,
	                   .bonus = spec::BonusToken::Included,
	                   .committed_tokens = {502},
	               })
	               .has_value(),
	           "DFlash2 settlement succeeds");
	ctx.expect_eq(ctrl->deferred_tap_tokens(), std::uint32_t{0});

	// Step 3: Multi-stream c >= 2 -> Native MTP (`NativeMtpPlan`)!
	auto multi_ctx = solo_ctx;
	multi_ctx.active_streams = 4;
	auto const s3 = ctrl->plan_step_raw(multi_ctx, std::nullopt);
	if (!ctx.expect(s3.has_value(), "multi-stream plan succeeds")) {
		return;
	}
	auto const* mtp_multi = std::get_if<spec::NativeMtpPlan>(&s3->plan);
	if (!ctx.expect(mtp_multi != nullptr, "c >= 2 switches immediately to Native MTP")) {
		return;
	}
	ctx.expect_ge(mtp_multi->draft_depth, spec::mtp_min_draft_depth);
	ctx.expect_le(mtp_multi->draft_depth, spec::mtp_max_draft_depth);
	ctrl->cancel_in_flight();
	ctx.expect(!ctrl->in_flight(), "cancel_in_flight returns cleanly to Ready without mutating state");

	// Step 4: Drive solo DFlash2 acceptance down to 0 -> automatic Adaptive switch to Native MTP!
	auto next_novel = Token{600};
	auto switched_to_mtp = false;
	for (auto step = 0; step < 10; ++step) {
		auto const plan = ctrl->plan_step_raw(solo_ctx, std::nullopt);
		if (!ctx.expect(plan.has_value(), "adaptive step planned")) {
			return;
		}
		if (auto const* mtp = std::get_if<spec::NativeMtpPlan>(&plan->plan)) {
			switched_to_mtp = true;
			ctx.expect(ctrl->on_verified_raw({
			                   .source = spec::DraftSource::NativeMtp,
			                   .drafted_count = mtp->draft_depth,
			                   .accepted_drafts = 0,
			                   .bonus = spec::BonusToken::Included,
			                   .committed_tokens = {next_novel++},
			               })
			               .has_value(),
			           "MTP step settled");
			break;
		}
		auto const* d = std::get_if<spec::Dflash2Plan>(&plan->plan);
		if (!ctx.expect(d != nullptr, "expected DFlash2 before switch")) {
			return;
		}
		ctx.expect(ctrl->on_verified_raw({
		                   .source = spec::DraftSource::Dflash2,
		                   .drafted_count = d->draft_depth,
		                   .accepted_drafts = 0,
		                   .bonus = spec::BonusToken::Included,
		                   .committed_tokens = {next_novel++},
		               })
		               .has_value(),
		           "low-acceptance DFlash2 settled");
	}
	ctx.expect(switched_to_mtp, "low-acceptance DFlash2 automatically switches to Native MTP");

	// Step 5: Drive Native MTP acceptance below break-even too -> fallback to NoDraftPlan!
	auto hit_no_draft = false;
	for (auto step = 0; step < 16; ++step) {
		auto const plan = ctrl->plan_step_raw(solo_ctx, std::nullopt);
		if (!ctx.expect(plan.has_value(), "step planned during MTP decay")) {
			return;
		}
		if (std::holds_alternative<spec::NoDraftPlan>(plan->plan)) {
			hit_no_draft = true;
			ctx.expect_eq(spec::draft_count(plan->plan), std::size_t{0});
			ctx.expect_eq(spec::plan_verify_rows(plan->plan), std::size_t{1});
			ctx.expect(ctrl->on_verified_raw({
			                   .source = spec::DraftSource::None,
			                   .drafted_count = 0,
			                   .accepted_drafts = 0,
			                   .bonus = spec::BonusToken::Included,
			                   .committed_tokens = {next_novel++},
			               })
			               .has_value(),
			           "NoDraftPlan settled");
			break;
		}
		ctx.expect(ctrl->on_verified_raw({
		                   .source = spec::draft_source(plan->plan),
		                   .drafted_count = spec::draft_count(plan->plan),
		                   .accepted_drafts = 0,
		                   .bonus = spec::BonusToken::Included,
		                   .committed_tokens = {next_novel++},
		               })
		               .has_value(),
		           "decay step settled");
	}
	ctx.expect(hit_no_draft, "sustained collapse below break-even falls back to NoDraftPlan");

	// Step 6: After fallback_reprobe_interval NoDraft steps, controller re-probes speculation once!
	auto reprobed = false;
	for (auto step = 0; step < 6; ++step) {
		auto const plan = ctrl->plan_step_raw(solo_ctx, std::nullopt);
		if (!ctx.expect(plan.has_value(), "reprobe loop step planned")) {
			return;
		}
		if (!std::holds_alternative<spec::NoDraftPlan>(plan->plan)) {
			reprobed = true;
			ctrl->cancel_in_flight();
			break;
		}
		ctx.expect(ctrl->on_verified_raw({
		                   .source = spec::DraftSource::None,
		                   .drafted_count = 0,
		                   .accepted_drafts = 0,
		                   .bonus = spec::BonusToken::Included,
		                   .committed_tokens = {next_novel++},
		               })
		               .has_value(),
		           "NoDraft step settled");
	}
	ctx.expect(reprobed, "fallback_reprobe_interval re-probes speculation after consecutive NoDraft steps");

	// Step 7: RebuildWindow catch-up when deferred tokens >= model::df2_window (2048).
	auto big_ctrl = spec::SpecController::make(*cfg);
	if (!ctx.expect(big_ctrl.has_value(), "second SpecController created")) {
		return;
	}
	auto const long_prompt = std::vector<Token>(model::df2_window + 100, 42);
	ctx.expect(big_ctrl->ingest_prompt_raw(long_prompt, spec::PromptRingState::Deferred).has_value(), "long deferred prompt ingested");
	auto const catchup = big_ctrl->dflash_catchup();
	ctx.expect_eq(catchup.sync_mode, spec::RingSyncMode::RebuildWindow);
	ctx.expect_eq(catchup.ring_inject_tokens, core::narrow<std::uint32_t>(model::df2_window));
	big_ctrl->mark_dflash2_synced();
	ctx.expect_eq(big_ctrl->deferred_tap_tokens(), std::uint32_t{0});

	// Step 8: Outcome mismatch / protocol validation errors.
	auto const no_flight = big_ctrl->on_verified_raw({
	    .source = spec::DraftSource::None,
	    .drafted_count = 0,
	    .accepted_drafts = 0,
	    .bonus = spec::BonusToken::Included,
	    .committed_tokens = {1},
	});
	ctx.expect(!no_flight && no_flight.error().fault == spec::ControllerFault::NoStepInFlight, "settle without plan refused");
	auto budget1_ctx = solo_ctx;
	budget1_ctx.verify_row_budget = 1;
	auto const b1 = big_ctrl->plan_step_raw(budget1_ctx, std::nullopt);
	ctx.expect(b1.has_value() && std::holds_alternative<spec::NoDraftPlan>(b1->plan), "verify_row_budget==1 forces NoDraftPlan");
	auto const bad_src = big_ctrl->on_verified_raw({
	    .source = spec::DraftSource::Dflash2,
	    .drafted_count = 0,
	    .accepted_drafts = 0,
	    .bonus = spec::BonusToken::Included,
	    .committed_tokens = {1},
	});
	ctx.expect(!bad_src && bad_src.error().fault == spec::ControllerFault::OutcomeSourceMismatch, "source mismatch refused");
	auto const bad_stop = big_ctrl->on_verified_raw({
	    .source = spec::DraftSource::None,
	    .drafted_count = 0,
	    .accepted_drafts = 0,
	    .bonus = spec::BonusToken::OmittedOnStop,
	    .committed_tokens = {},
	});
	ctx.expect(!bad_stop && bad_stop.error().fault == spec::ControllerFault::CommittedCountMismatch,
	           "OmittedOnStop with 0 accepted drafts refused");
	big_ctrl->cancel_in_flight();
}

}

auto main(int argc, char** argv) -> int {
	auto loaded = std::optional<tokenizer::Tokenizer>{};
	auto const with_tokenizer = [&](t::Context& ctx, auto fn) {
		if (!loaded) {
			auto res = tokenizer::load();
			if (!ctx.expect(res.has_value(), "Qwen4 tokenizer image loads")) {
				return;
			}
			loaded.emplace(std::move(*res));
		}
		fn(ctx, *loaded);
	};

	auto suite = t::Suite{"spec"};
	suite.add("sam_config_validation_and_wide_widths", sam_config_validation_and_wide_widths);
	suite.add("sam_vs_bruteforce_oracle_random_and_adversarial", sam_vs_bruteforce_oracle_random_and_adversarial);
	suite.add("sam_deterministic_compaction_matches_oracle", sam_deterministic_compaction_matches_oracle);
	suite.add("numeric_progressions_cover_all_families",
	          [&](t::Context& ctx) { with_tokenizer(ctx, numeric_progressions_cover_all_families); });
	suite.add("suffix_drafter_v5_raw_json_and_diff_shadows",
	          [&](t::Context& ctx) { with_tokenizer(ctx, suffix_drafter_v5_raw_json_and_diff_shadows); });
	suite.add("grammar_jump_forward_extension_and_rollback_safety", grammar_jump_forward_extension_and_rollback_safety);
	suite.add("spec_controller_adaptive_3tier_transitions", spec_controller_adaptive_3tier_transitions);
	return suite.run(argc, argv);
}
