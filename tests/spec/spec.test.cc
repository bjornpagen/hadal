// SPDX-License-Identifier: AGPL-3.0-only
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

struct BruteMatch {
	std::size_t continuation_pos;
	std::size_t match_len;
	std::uint32_t frequency;
	std::vector<Token> continuation;

	[[nodiscard]] auto operator==(BruteMatch const&) const -> bool = default;
};

/** Independent O(N^2) oracle matching `SuffixAutomaton::query_longest_suffix`. */
[[nodiscard]] auto brute_longest_suffix(std::span<Token const> tokens, std::span<Token const> suffix, std::size_t max_continuation)
    -> std::optional<BruteMatch> {
	if (suffix.empty() || max_continuation == 0 || tokens.size() < 2) {
		return std::nullopt;
	}
	for (auto len = std::min(suffix.size(), tokens.size() - 1); len >= 1; --len) {
		auto const needle = suffix.last(len);
		auto freq = std::uint32_t{0};
		auto latest_non_tail = std::optional<std::size_t>{};
		for (auto end = len - 1; end < tokens.size(); ++end) {
			if (std::ranges::equal(tokens.subspan(end + 1 - len, len), needle)) {
				++freq;
				if (end + 1 < tokens.size()) {
					latest_non_tail = end;
				}
			}
		}
		if (latest_non_tail) {
			auto const cont_pos = *latest_non_tail + 1;
			auto const slice = tokens.subspan(cont_pos, std::min(max_continuation, tokens.size() - cont_pos));
			return BruteMatch{.continuation_pos = cont_pos, .match_len = len, .frequency = freq, .continuation = {slice.begin(), slice.end()}};
		}
	}
	return std::nullopt;
}

[[nodiscard]] auto check_sam_matches_oracle(t::Context& ctx, spec::SuffixAutomaton& sam, std::span<Token const> query,
                                            std::size_t max_cont, std::string_view label) -> bool {
	auto const actual = sam.query_longest_suffix(query, max_cont);
	auto const expected = brute_longest_suffix(sam.tokens(), query, max_cont);
	auto const actual_match =
	    actual ? std::optional{BruteMatch{.continuation_pos = actual->continuation_pos,
	                                      .match_len = actual->match_len,
	                                      .frequency = actual->frequency,
	                                      .continuation = {actual->continuation.begin(), actual->continuation.end()}}}
	           : std::nullopt;
	if (actual_match != expected) {
		ctx.fail(std::format("{}: SAM disagreed with brute-force oracle", label));
		return false;
	}
	return true;
}

[[nodiscard]] auto encode_chars(tokenizer::Tokenizer const& tok, std::string_view utf8) -> std::vector<Token> {
	auto const pieces = std::array<tokenizer::Piece, 1>{tokenizer::Text{.utf8 = utf8, .spelling = tokenizer::Spelling::Characters}};
	return tok.encode(pieces).value();
}

auto sam_config_validation_and_wide_widths(t::Context& ctx) -> void {
	ctx.expect(!spec::tightest_wide_width(0).has_value() && !spec::tightest_wide_width(64).has_value(), "0 and 64 have no WideWidth");
	for (auto d = std::size_t{1}; d <= spec::max_wide_draft_tokens; ++d) {
		auto const w = spec::tightest_wide_width(d).value();
		ctx.expect_ge(spec::max_drafts_for(w), d);
		ctx.expect_eq(spec::verify_rows(w), spec::max_drafts_for(w) + 1);
	}
	for (auto const [d, w] : std::array<std::pair<std::size_t, spec::WideWidth>, 9>{{
	         {7, spec::WideWidth::W8}, {8, spec::WideWidth::W16}, {15, spec::WideWidth::W16},
	         {16, spec::WideWidth::W32}, {31, spec::WideWidth::W32}, {32, spec::WideWidth::W48},
	         {47, spec::WideWidth::W48}, {48, spec::WideWidth::W64}, {63, spec::WideWidth::W64}
	     }}) {
		ctx.expect_eq(spec::tightest_wide_width(d), std::optional{w});
	}
	auto const res = std::array<std::pair<spec::SamConfig, spec::SamFault>, 3>{{
	    {{.max_tokens = 0, .retain_tokens = 0}, spec::SamFault::CapacityZero},
	    {{.max_tokens = model::max_positions + 1, .retain_tokens = 0}, spec::SamFault::CapacityExceedsContext},
	    {{.max_tokens = 16, .retain_tokens = 16}, spec::SamFault::InvalidRetainWindow}
	}};
	for (auto const [cfg, fault] : res) {
		auto const r = spec::SuffixAutomaton::make(cfg);
		ctx.expect(!r && r.error().fault == fault && r.error().retry() == core::Retry::Permanent, "invalid SamConfig refused");
	}
	ctx.expect_eq(spec::SamError{.fault = spec::SamFault::TokenOutOfRange}.retry(), core::Retry::Permanent);
	auto sam = spec::SuffixAutomaton::make({.max_tokens = 32, .retain_tokens = 16}).value();
	sam.reserve();
	ctx.expect(sam.extend_span(std::array<Token, 3>{1, 2, 3}).has_value(), "valid span accepted");
	auto const refused = sam.extend_span(std::array<Token, 3>{4, 5, core::narrow<Token>(model::vocab)});
	ctx.expect(!refused && refused.error().fault == spec::SamFault::TokenOutOfRange, "out-of-range token refused");
	ctx.expect_eq(sam.size(), std::size_t{3});
}

auto sam_vs_bruteforce_oracle_random_and_adversarial(t::Context& ctx) -> void {
	auto rng = t::generator(0x5A3'2026ULL);
	constexpr auto alphabets = std::array<Token, 5>{2, 3, 5, 16, 256};
	for (auto trial = std::size_t{0}; trial < 220; ++trial) {
		auto const alpha = alphabets[trial % alphabets.size()];
		auto const len = std::size_t{4} + static_cast<std::size_t>(rng() % 72);
		auto sam = spec::SuffixAutomaton::make({.max_tokens = 256, .retain_tokens = 128}).value();
		auto seq = std::vector<Token>(len);
		for (auto& tok : seq) {
			tok = core::narrow<Token>(rng() % alpha);
		}
		ctx.expect(sam.extend_span(seq).has_value(), "random sequence ingested");
		for (auto qlen = std::size_t{1}; qlen <= std::min(len, std::size_t{14}); ++qlen) {
			if (!check_sam_matches_oracle(ctx, sam, std::span<Token const>{seq}.last(qlen), 16, "random_tail")) {
				return;
			}
		}
		for (auto q = std::size_t{0}; q < 8; ++q) {
			auto query = std::vector<Token>(1 + static_cast<std::size_t>(rng() % 10));
			for (auto& tok : query) {
				tok = core::narrow<Token>(rng() % (alpha + 1));
			}
			if (!check_sam_matches_oracle(ctx, sam, query, 1 + static_cast<std::size_t>(rng() % 12), "random_query")) {
				return;
			}
		}
	}

	auto fib_a = std::vector<Token>{0};
	auto fib_b = std::vector<Token>{0, 1};
	while (fib_b.size() < 144) {
		auto next = fib_b;
		next.append_range(fib_a);
		fib_a = std::move(fib_b);
		fib_b = std::move(next);
	}
	auto tm = std::vector<Token>{0};
	while (tm.size() < 128) {
		auto const cur = tm.size();
		for (auto i = std::size_t{0}; i < cur; ++i) {
			tm.push_back(1 - tm[i]);
		}
	}
	for (auto const& [name, seq] : std::array<std::pair<std::string_view, std::vector<Token>>, 4>{{
	         {"unary", std::vector<Token>(120, 7)}, {"fibonacci", std::move(fib_b)},
	         {"thue_morse", std::move(tm)}, {"tail_only_fallback", {1, 2, 3, 4, 9, 9, 2, 3, 4, 8, 8, 5, 2, 3, 4}}
	     }}) {
		auto sam = spec::SuffixAutomaton::make({.max_tokens = 512, .retain_tokens = 256}).value();
		ctx.expect(sam.extend_span(seq).has_value(), "adversarial ingested");
		for (auto qlen = std::size_t{1}; qlen <= std::min(seq.size(), std::size_t{32}); ++qlen) {
			if (!check_sam_matches_oracle(ctx, sam, std::span<Token const>{seq}.last(qlen), 32, name)) {
				return;
			}
		}
		for (auto end = std::size_t{1}; end < seq.size(); end += std::max<std::size_t>(1, seq.size() / 16)) {
			auto const sub_len = std::min(end, std::size_t{10});
			if (!check_sam_matches_oracle(ctx, sam, std::span<Token const>{seq}.subspan(end - sub_len, sub_len), 16, name)) {
				return;
			}
		}
	}
}

auto sam_deterministic_compaction_matches_oracle(t::Context& ctx) -> void {
	auto rng = t::generator(0xC039'AC7ULL);
	for (auto const retain : std::array<std::size_t, 3>{0, 12, 1}) {
		auto sam = spec::SuffixAutomaton::make({.max_tokens = 24, .retain_tokens = retain}).value();
		sam.reserve();
		auto model_window = std::vector<Token>{};
		auto expected_compactions = std::uint64_t{0};
		for (auto step = std::size_t{0}; step < 120; ++step) {
			auto const tok = core::narrow<Token>(rng() % 4);
			if (model_window.size() == 24) {
				++expected_compactions;
				model_window.erase(model_window.begin(), model_window.begin() + core::narrow<std::ptrdiff_t>(24 - retain));
			}
			model_window.push_back(tok);
			ctx.expect(sam.extend(tok).has_value(), "extend succeeds across compactions");
			ctx.expect_eq(sam.compactions(), expected_compactions);
			ctx.expect(std::ranges::equal(sam.tokens(), model_window), "SAM window matches retained tail");
			auto const tail = std::span<Token const>{model_window}.last(std::min<std::size_t>(8, model_window.size()));
			if (!check_sam_matches_oracle(ctx, sam, tail, 16, "post_compaction")) {
				return;
			}
		}
		sam.clear();
		ctx.expect_eq(sam.size(), std::size_t{0});
		ctx.expect(!sam.query_longest_suffix(std::array<Token, 2>{0, 1}, 8).has_value(), "cleared SAM empty");
	}
}

auto numeric_progressions_cover_all_families(t::Context& ctx, tokenizer::Tokenizer const& tok) -> void {
	constexpr auto cfg =
	    spec::NumericConfig{.min_terms = 3, .lookback_tokens = 64, .max_scan_bytes = 512, .max_separator_bytes = 32, .max_terms_ahead = 4};
	ctx.expect(!spec::validate_numeric_config({.min_terms = 2, .lookback_tokens = 1, .max_scan_bytes = 1, .max_separator_bytes = 1, .max_terms_ahead = 1}),
	           "min_terms < 3 refused");
	ctx.expect(!spec::validate_numeric_config({.min_terms = 3, .lookback_tokens = 0, .max_scan_bytes = 1, .max_separator_bytes = 1, .max_terms_ahead = 1}),
	           "lookback_tokens == 0 refused");

	struct NumericCase {
		std::string_view input;
		spec::ProgressionDegree degree;
		spec::NumericBase base;
		std::int64_t step;
		std::int64_t second_diff;
		std::vector<std::int64_t> values;
		std::string_view continuation;
	};
	for (auto const& tc : std::array<NumericCase, 9>{{
	         {.input = "10, 20, 30,", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Decimal,
	          .step = 10, .second_diff = 0, .values = {40, 50, 60, 70}, .continuation = " 40, 50, 60, 70"},
	         {.input = "001, 002, 003", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Decimal,
	          .step = 1, .second_diff = 0, .values = {4, 5, 6, 7}, .continuation = ", 004, 005, 006, 007"},
	         {.input = "1, 4, 9, 16", .degree = spec::ProgressionDegree::Quadratic, .base = spec::NumericBase::Decimal,
	          .step = 7, .second_diff = 2, .values = {25, 36, 49, 64}, .continuation = ", 25, 36, 49, 64"},
	         {.input = "0x08, 0x0a, 0x0c", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Hex,
	          .step = 2, .second_diff = 0, .values = {14, 16, 18, 20}, .continuation = ", 0x0e, 0x10, 0x12, 0x14"},
	         {.input = "0X10 | 0X1A | 0X24", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Hex,
	          .step = 10, .second_diff = 0, .values = {46, 56, 66, 76}, .continuation = " | 0X2E | 0X38 | 0X42 | 0X4C"},
	         {.input = "0x06, 0x04, 0x02", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Hex,
	          .step = -2, .second_diff = 0, .values = {0}, .continuation = ", 0x00"},
	         {.input = "item_0\nitem_1\nitem_2\nitem_", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Decimal,
	          .step = 1, .second_diff = 0, .values = {3, 4, 5, 6}, .continuation = "3\nitem_4\nitem_5\nitem_6"},
	         {.input = "-10, -7, -4", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Decimal,
	          .step = 3, .second_diff = 0, .values = {-1, 2, 5, 8}, .continuation = ", -1, 2, 5, 8"},
	         {.input = "-2, -4, -6", .degree = spec::ProgressionDegree::Arithmetic, .base = spec::NumericBase::Decimal,
	          .step = -2, .second_diff = 0, .values = {-8, -10, -12, -14}, .continuation = ", -8, -10, -12, -14"}
	     }}) {
		auto const res = spec::detect_progression(tc.input, cfg);
		if (!res || !*res) {
			ctx.fail(std::format("progression missed for '{}'", tc.input));
			continue;
		}
		auto const& p = res->value();
		ctx.expect(p.degree == tc.degree && p.base == tc.base && p.step == tc.step && p.second_diff == tc.second_diff, "progression params match");
		ctx.expect_eq(p.predicted_values, tc.values);
		ctx.expect_eq(p.continuation_text, std::string{tc.continuation});
	}
	for (auto const rejected : std::array<std::string_view, 3>{"5, 5, 5", "1.5, 2.5, 3.5", "0x0a, 0x0B, 0x0c"}) {
		auto const res = spec::detect_progression(rejected, cfg);
		ctx.expect(res.has_value() && !res->has_value(), "non-progression rejected");
	}
	auto const proposal = spec::propose_numeric(tok, encode_chars(tok, "row_100, row_200, row_300"), cfg, 32).value();
	ctx.expect(proposal.has_value(), "propose_numeric produced tokenized continuation");
	if (proposal) {
		ctx.expect_eq(tok.decode(proposal->tokens).value(), std::string{", row_400, row_500, row_600, row_700"});
	}
}

auto suffix_drafter_v5_raw_json_and_diff_shadows(t::Context& ctx, tokenizer::Tokenizer const& tok) -> void {
	auto drafter = spec::SuffixDrafter::make(spec::provisional_suffix_config({.max_tokens = 4096, .retain_tokens = 2048}).value()).value();
	drafter.reserve();

	struct ShadowCase {
		std::string_view first;
		std::string_view second;
		std::size_t ctx_tokens;
		spec::CandidateOrigin origin;
		std::string_view needle;
	};
	for (auto const& sc : std::array<ShadowCase, 3>{{
	         {.first = "auto compute_alpha(int row, int col) -> float {\n    return static_cast<float>(row * 16 + col) * 0.25F;\n}\n"
	                   "// Second copy starts below:\nauto compute_alpha(int row, int col)",
	          .second = "", .ctx_tokens = 32, .origin = spec::CandidateOrigin::RawSam, .needle = " -> float {\n"},
	         {.first = "def format_report(title):\n\tmsg = \"Status: \" + title\n\treturn msg + \"\\nDone\"\n",
	          .second = R"({"content": "def format_report(title):\n\tmsg = \"Status:)",
	          .ctx_tokens = 48, .origin = spec::CandidateOrigin::JsonShadowSam, .needle = "\\n\\treturn msg"},
	         {.first = "int accumulate_tile(int base, int stride) {\n    int total = base + stride;\n    return total * 4;\n}\n",
	          .second = "diff --git a/tile.cc b/tile.cc\n--- a/tile.cc\n+++ b/tile.cc\n@@ -1,4 +1,4 @@\n"
	                    "+int accumulate_tile(int base, int stride) {\n+    int total = base + stride;\n",
	          .ctx_tokens = 48, .origin = spec::CandidateOrigin::DiffShadowSam, .needle = "+    return total * 4;\n+}"}
	     }}) {
		drafter.clear();
		ctx.expect(drafter.ingest(tok, encode_chars(tok, sc.first)).has_value(), "first chunk ingested");
		if (!sc.second.empty()) {
			ctx.expect(drafter.ingest(tok, encode_chars(tok, sc.second)).has_value(), "second chunk ingested");
		}
		auto const prop = drafter.propose(tok, {.max_draft_tokens = 32, .max_context_tokens = sc.ctx_tokens}).value();
		ctx.expect_eq(prop.origin, sc.origin);
		ctx.expect(!prop.tokens.empty() && prop.chosen_width.has_value(), "proposal populated");
		ctx.expect(tok.decode(prop.tokens).value().find(sc.needle) != std::string::npos, "proposal matches continuation");
	}
	drafter.clear();
	ctx.expect(drafter.ingest(tok, encode_chars(tok, "alpha\\")).has_value(), "trailing backslash ingested");
	ctx.expect(drafter.ingest(tok, encode_chars(tok, "nbeta")).has_value(), "next chunk resolves escape");
	ctx.expect_eq(tok.decode(drafter.json_sam().tokens()).value(), std::string{"alpha\nbeta"});
	ctx.expect_eq(spec::escape_json_fragment(spec::unescape_json_fragment(R"(a\nb\t\"c\"\\d)")), R"(a\nb\t\"c\"\\d)");
	ctx.expect_eq(spec::detect_active_diff_marker("@@ -1,2 +1,2 @@\n-old line\n"), std::optional{spec::DiffMarker::Removed});
	ctx.expect_eq(spec::apply_unified_diff_marker("foo\nbar\n", spec::DiffMarker::Added, spec::LineStart::Begin), "+foo\n+bar\n");
}

struct ByteVocab {
	grammar::Vocabulary vocabulary;
	grammar::Layout layout;
	std::array<Token, 128> char_to_token{};

	[[nodiscard]] auto encode_ascii(std::string_view text) const -> std::vector<Token> {
		auto out = std::vector<Token>{};
		out.reserve(text.size());
		for (auto const ch : text) {
			out.push_back(char_to_token[static_cast<std::size_t>(static_cast<unsigned char>(ch))]);
		}
		return out;
	}
};

[[nodiscard]] auto make_ascii_vocab() -> ByteVocab {
	auto res = ByteVocab{.vocabulary = grammar::Vocabulary::make({}, {}, {.tokens = 1, .rows = 1}), .layout = {}};
	auto tokens = std::vector<grammar::TokenBytes>{};
	auto next_id = Token{0};
	for (auto ch = std::uint32_t{32}; ch < 127; ++ch) {
		auto const id = next_id++;
		res.char_to_token[ch] = id;
		tokens.push_back({.token = id, .bytes = std::string(1, static_cast<char>(ch)), .row = id});
	}
	auto const end_id = next_id++;
	res.layout = {.tokens = next_id, .rows = next_id};
	res.vocabulary = grammar::Vocabulary::make(tokens, std::array{grammar::EndToken{.token = end_id, .row = end_id}}, res.layout);
	return res;
}

auto grammar_jump_forward_extension_and_rollback_safety(t::Context& ctx) -> void {
	auto const vocab = make_ascii_vocab();
	auto matcher = grammar::Matcher::make(grammar::compile_regex(R"(\{"ok":true,"id":[1-9][0-9]*\})").value(), vocab.layout);
	auto const initial_allowed = matcher.mask(vocab.vocabulary).value().count();
	auto const initial_committed = matcher.committed();
	auto const tracker = spec::AcceptanceTracker::make(spec::provisional_policy_config()).value();
	auto const step_ctx = spec::StepContext{.active_streams = 1, .verify_row_budget = model::max_verify_rows,
	                                        .regime = spec::RegimeHint::Adaptive, .dflash2 = spec::Dflash2Availability::Available,
	                                        .mtp = model::MtpMode::Included};
	auto const ext_candidates = vocab.encode_ascii("42}ZZZ");
	auto const plan = spec::select_plan_with_extension(
	                      tracker, step_ctx, spec::SuffixProposal{},
	                      spec::ActiveGrammarView{.matcher = matcher, .vocabulary = vocab.vocabulary},
	                      [&](std::span<Token const> forced, std::size_t max_append) -> std::vector<Token> {
		                      ctx.expect(!forced.empty(), "forced chain non-empty");
		                      auto const slice = std::span<Token const>{ext_candidates}.first(std::min(ext_candidates.size(), max_append));
		                      return {slice.begin(), slice.end()};
	                      })
	                      .value();
	auto const jump = core::alternative<spec::JumpForwardPlan>(plan);
	if (!jump) {
		ctx.fail("Grammar Jump-Forward selected");
		return;
	}
	ctx.expect(jump->forced_count == 16 && jump->suffix_extended_count == 3 && jump->tokens.size() == 19 &&
	               spec::draft_source(plan) == spec::DraftSource::GrammarJumpForward && spec::draft_count(plan) == 19 &&
	               spec::plan_verify_rows(plan) == 20,
	           "Jump-Forward plan carries 16 forced + 3 legal suffix tokens");
	ctx.expect(matcher.committed() == initial_committed && !matcher.ended() &&
	               matcher.mask(vocab.vocabulary).value().count() == initial_allowed,
	           "matcher rolled back cleanly after Jump-Forward");
	for (auto const tok : jump->tokens) {
		ctx.expect(matcher.advance(vocab.vocabulary, tok).has_value(), "Jump-Forward token is grammar-legal");
	}
	ctx.expect(matcher.accepting(), "advancing forced + legal suffix accepts");
	matcher.rollback(jump->tokens.size());
	ctx.expect_eq(matcher.committed(), initial_committed);

	auto branch_matcher = grammar::Matcher::make(grammar::compile_regex("(a|b|c)+").value(), vocab.layout);
	auto const masked = spec::select_plan(tracker, step_ctx, spec::SuffixProposal{}, {},
	                                      spec::ActiveGrammarView{.matcher = branch_matcher, .vocabulary = vocab.vocabulary})
	                        .value();
	auto const unmasked = spec::select_plan(tracker, step_ctx, spec::SuffixProposal{}, {}, std::nullopt).value();
	auto const m_df2 = core::alternative<spec::Dflash2Plan>(masked);
	auto const u_df2 = core::alternative<spec::Dflash2Plan>(unmasked);
	ctx.expect(m_df2.has_value() && m_df2->mask_mode == spec::GrammarMaskMode::Masked, "constrained path Masked");
	ctx.expect(u_df2.has_value() && u_df2->mask_mode == spec::GrammarMaskMode::Unconstrained, "unconstrained path mask-free");
}

auto spec_controller_adaptive_3tier_transitions(t::Context& ctx) -> void {
	auto cfg = spec::provisional_controller_config({.max_tokens = 1024, .retain_tokens = 512}).value();
	cfg.policy.min_steps_before_switch = 3;
	cfg.policy.dflash2_reprobe_interval = 4;
	cfg.policy.fallback_reprobe_interval = 3;
	auto ctrl = spec::SpecController::make(cfg).value();
	ctrl.reserve();

	auto prompt = std::vector<Token>(34);
	std::iota(prompt.begin(), prompt.begin() + 24, Token{10});
	prompt[24] = 99;
	std::iota(prompt.begin() + 25, prompt.end(), Token{10});
	ctx.expect(ctrl.ingest_prompt_raw(prompt, spec::PromptRingState::Synced).has_value(), "prompt ingested");
	ctx.expect_eq(ctrl.deferred_tap_tokens(), std::uint32_t{0});

	auto const solo_ctx = spec::StepContext{.active_streams = 1, .verify_row_budget = model::max_verify_rows,
	                                        .regime = spec::RegimeHint::Adaptive, .dflash2 = spec::Dflash2Availability::Available,
	                                        .mtp = model::MtpMode::Included};
	auto const settle_zero = [&](spec::DraftPlan const& plan, Token bonus_tok) {
		return ctrl.on_verified_raw({.source = spec::draft_source(plan), .drafted_count = spec::draft_count(plan),
		                             .accepted_drafts = 0, .bonus = spec::BonusToken::Included, .committed_tokens = {bonus_tok}});
	};

	auto const s1 = ctrl.plan_step_raw(solo_ctx, std::nullopt).value();
	auto const wide = core::alternative<spec::SuffixWidePlan>(s1.plan);
	if (!wide) {
		ctx.fail("Solo Wide-64 selected on strong suffix match");
		return;
	}
	ctx.expect(wide->dflash_defer == spec::LazyDflashDefer::Defer && wide->tokens.size() >= 8 &&
	               s1.dflash_catchup.ring_inject_tokens == 0 && ctrl.in_flight(),
	           "Wide-64 defers ring and tracks in-flight");
	auto const dup = ctrl.plan_step_raw(solo_ctx, std::nullopt);
	ctx.expect(!dup && dup.error().fault == spec::ControllerFault::StepAlreadyInFlight && dup.error().retry() == core::Retry::Permanent,
	           "double plan refused");

	auto committed_1 = std::vector<Token>{wide->tokens.begin(), wide->tokens.begin() + 10};
	committed_1.push_back(501);
	ctx.expect(ctrl.on_verified_raw({.source = spec::DraftSource::SuffixWide, .drafted_count = wide->tokens.size(),
	                                 .accepted_drafts = 10, .bonus = spec::BonusToken::Included, .committed_tokens = committed_1})
	               .has_value(),
	           "Wide-64 settled");
	ctx.expect(!ctrl.in_flight() && ctrl.deferred_tap_tokens() == 11, "controller Ready with 11 deferred taps");

	auto const s2 = ctrl.plan_step_raw(solo_ctx, std::nullopt).value();
	ctx.expect(core::alternative<spec::Dflash2Plan>(s2.plan).has_value(), "solo DFlash2 selected");
	ctx.expect_eq(s2.dflash_catchup,
	              (spec::DflashCatchup{.deferred_tap_tokens = 11, .ring_inject_tokens = 11, .sync_mode = spec::RingSyncMode::AppendDeferred}));
	ctx.expect(settle_zero(s2.plan, 502).has_value() && ctrl.deferred_tap_tokens() == 0, "DFlash2 settled and synced");

	auto multi_ctx = solo_ctx;
	multi_ctx.active_streams = 4;
	auto const s3 = ctrl.plan_step_raw(multi_ctx, std::nullopt).value();
	auto const mtp_multi = core::alternative<spec::NativeMtpPlan>(s3.plan);
	ctx.expect(mtp_multi.has_value() && mtp_multi->draft_depth >= spec::mtp_min_draft_depth &&
	               mtp_multi->draft_depth <= spec::mtp_max_draft_depth,
	           "c >= 2 switches immediately to Native MTP");
	ctrl.cancel_in_flight();
	ctx.expect(!ctrl.in_flight(), "cancel_in_flight returns to Ready");

	auto next_novel = Token{600};
	auto const run_until = [&](int max_steps, auto&& stop_pred) -> bool {
		for (auto step = 0; step < max_steps; ++step) {
			auto const plan = ctrl.plan_step_raw(solo_ctx, std::nullopt).value();
			if (stop_pred(plan.plan)) {
				return true;
			}
			ctx.expect(settle_zero(plan.plan, next_novel++).has_value(), "transition step settled");
		}
		return false;
	};
	ctx.expect(run_until(10, [&](spec::DraftPlan const& p) {
		           if (core::alternative<spec::NativeMtpPlan>(p)) {
			           ctx.expect(settle_zero(p, next_novel++).has_value(), "MTP step settled");
			           return true;
		           }
		           ctx.expect(core::alternative<spec::Dflash2Plan>(p).has_value(), "expected DFlash2 before switch");
		           return false;
	           }),
	           "low-acceptance DFlash2 switches to Native MTP");
	ctx.expect(run_until(16, [&](spec::DraftPlan const& p) {
		           if (!std::holds_alternative<spec::NoDraftPlan>(p)) {
			           return false;
		           }
		           ctx.expect_eq(spec::draft_count(p), std::size_t{0});
		           ctx.expect_eq(spec::plan_verify_rows(p), std::size_t{1});
		           ctx.expect(settle_zero(p, next_novel++).has_value(), "NoDraftPlan settled");
		           return true;
	           }),
	           "sustained collapse falls back to NoDraftPlan");
	ctx.expect(run_until(6, [&](spec::DraftPlan const& p) {
		           if (std::holds_alternative<spec::NoDraftPlan>(p)) {
			           return false;
		           }
		           ctrl.cancel_in_flight();
		           return true;
	           }),
	           "fallback_reprobe_interval re-probes speculation");

	auto big_ctrl = spec::SpecController::make(cfg).value();
	ctx.expect(big_ctrl.ingest_prompt_raw(std::vector<Token>(model::df2_window + 100, 42), spec::PromptRingState::Deferred).has_value(),
	           "long deferred prompt ingested");
	ctx.expect_eq(big_ctrl.dflash_catchup(),
	              (spec::DflashCatchup{.deferred_tap_tokens = core::narrow<std::uint32_t>(model::df2_window + 100),
	                                   .ring_inject_tokens = core::narrow<std::uint32_t>(model::df2_window),
	                                   .sync_mode = spec::RingSyncMode::RebuildWindow}));
	big_ctrl.mark_dflash2_synced();
	ctx.expect_eq(big_ctrl.deferred_tap_tokens(), std::uint32_t{0});

	auto const no_flight = big_ctrl.on_verified_raw(
	    {.source = spec::DraftSource::None, .drafted_count = 0, .accepted_drafts = 0, .bonus = spec::BonusToken::Included, .committed_tokens = {1}});
	ctx.expect(!no_flight && no_flight.error().fault == spec::ControllerFault::NoStepInFlight, "settle without plan refused");
	auto budget1_ctx = solo_ctx;
	budget1_ctx.verify_row_budget = 1;
	auto const b1 = big_ctrl.plan_step_raw(budget1_ctx, std::nullopt);
	ctx.expect(b1.has_value() && std::holds_alternative<spec::NoDraftPlan>(b1->plan), "verify_row_budget==1 forces NoDraftPlan");
	for (auto const& [outcome, fault] : std::array<std::pair<spec::VerifiedOutcome, spec::ControllerFault>, 2>{{
	         {{.source = spec::DraftSource::Dflash2, .drafted_count = 0, .accepted_drafts = 0, .bonus = spec::BonusToken::Included, .committed_tokens = {1}},
	          spec::ControllerFault::OutcomeSourceMismatch},
	         {{.source = spec::DraftSource::None, .drafted_count = 0, .accepted_drafts = 0, .bonus = spec::BonusToken::OmittedOnStop, .committed_tokens = {}},
	          spec::ControllerFault::CommittedCountMismatch}
	     }}) {
		auto const bad = big_ctrl.on_verified_raw(outcome);
		ctx.expect(!bad && bad.error().fault == fault, "invalid settlement refused");
	}
	big_ctrl.cancel_in_flight();
}

}

auto main(int argc, char** argv) -> int {
	auto loaded = std::optional<tokenizer::Tokenizer>{};
	auto const with_tok = [&](t::Context& ctx, auto fn) {
		if (!loaded) {
			loaded.emplace(tokenizer::load().value());
		}
		fn(ctx, *loaded);
	};
	auto suite = t::Suite{"spec"};
	suite.add("sam_config_validation_and_wide_widths", sam_config_validation_and_wide_widths);
	suite.add("sam_vs_bruteforce_oracle_random_and_adversarial", sam_vs_bruteforce_oracle_random_and_adversarial);
	suite.add("sam_deterministic_compaction_matches_oracle", sam_deterministic_compaction_matches_oracle);
	suite.add("numeric_progressions_cover_all_families", [&](t::Context& ctx) { with_tok(ctx, numeric_progressions_cover_all_families); });
	suite.add("suffix_drafter_v5_raw_json_and_diff_shadows",
	          [&](t::Context& ctx) { with_tok(ctx, suffix_drafter_v5_raw_json_and_diff_shadows); });
	suite.add("grammar_jump_forward_extension_and_rollback_safety", grammar_jump_forward_extension_and_rollback_safety);
	suite.add("spec_controller_adaptive_3tier_transitions", spec_controller_adaptive_3tier_transitions);
	return suite.run(argc, argv);
}
