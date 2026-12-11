// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.testing;

namespace {

namespace grammar = engine::grammar;
namespace support = engine::grammar_support;
namespace t = engine::testing;

using Texts = std::vector<std::string_view>;
using Event = support::DecodedEvent;

[[nodiscard]] auto behaves(grammar::Vocabulary const& bytes, std::string_view lark, Texts const& accepted, Texts const& rejected) -> bool {
	return support::check_behaves(grammar::compile_lark(lark), bytes, accepted, rejected);
}

[[nodiscard]] constexpr auto tok(std::uint32_t id, std::uint32_t s, std::uint32_t e) -> Event { return {.tag = 0, .id = id, .branch = 0, .start = s, .end = e}; }
[[nodiscard]] constexpr auto red(std::uint32_t id, std::uint32_t b, std::uint32_t s, std::uint32_t e) -> Event { return {.tag = 1, .id = id, .branch = b, .start = s, .end = e}; }

auto check_tape(t::Context& ctx, grammar::Grammar const& compiled, std::array<std::uint8_t, 32> const& digest, std::string_view input,
                std::span<Event const> expected, std::string_view label) -> void {
	auto const tape = grammar::extract_derivation_tape(compiled, input, digest);
	auto const decoded = tape ? support::decode_tape(*tape) : std::nullopt;
	if (!ctx.expect(decoded.has_value(), label) || !decoded) { return; }
	ctx.expect_eq(decoded->flags, grammar::tape_flag_unambiguous);
	ctx.expect(decoded->sha256 == digest, label);
	ctx.expect_eq(decoded->text, std::string{input});
	ctx.expect(std::ranges::equal(decoded->events, expected), label);
}

struct BehaviorCase {
	std::string_view test;
	std::string_view label;
	std::string_view lark;
	Texts accepted;
	Texts rejected;
};

[[nodiscard]] auto behavior_cases() -> std::vector<BehaviorCase> {
	return {
	    {.test = "dot_matches_multibyte_char", .label = "dot matches one scalar character", .lark = R"(start: /.../ "abc" /.../)",
	     .accepted = {"abcabcabc", "aaaabcccc", "🔵🟠✅abc❌🟠🔵"},
	     .rejected = {"aaabcccc", "aaaaabcccc", "FINAL_REJECT:aaaabccc", "aaaabccccc", "🔵🟠✅❌abc❌✅🟠🔵", "🔵🟠abc🟠🔵"}},
	    {.test = "bounded_repetition_of_rule", .label = "bounded repetition", .lark = "start:  ab{3,5}\nab:  \"a\" | \"b\"\n",
	     .accepted = {"aba", "abaa", "aaaaa", "aabaa"}, .rejected = {"FINAL_REJECT:aa", "FINAL_REJECT:ab", "aaaaaa"}},
	    {.test = "repetition_without_upper_bound", .label = "unbounded upper repetition", .lark = "start:  ab{3,}\nab:  \"a\" | \"b\"\n",
	     .accepted = {"aba", "abaa", "aaaaa", "aabaa", "aaaaaa"}, .rejected = {"FINAL_REJECT:aa", "FINAL_REJECT:ab"}},
	    {.test = "repetition_without_lower_bound", .label = "unbounded lower repetition", .lark = "start:  ab{,5}\nab:  \"a\" | \"b\"\n",
	     .accepted = {"", "aa", "b", "aba", "abaa", "aaaaa", "aabaa"}, .rejected = {"aaaaaa"}},
	    {.test = "tilde_repetition_of_terminal", .label = "~ repetition", .lark = "start:  HI~0..2\nHI:  \"hi\"\n", .accepted = {"", "hi", "hihi"}, .rejected = {"hihihi", "hi hi"}},
	    {.test = "ambiguous_lexeme_scanned_as_both", .label = "ambiguous lexeme", .lark = "start: \"'foo'\" /a+/ | STRING /b+/\nSTRING: /'[^']*'/\n",
	     .accepted = {"'foo'a", "'foo'aaa", "'bar'b", "'bar'bbb", "'foo'bb"}, .rejected = {"'bar'a", "'bar'c"}},
	    {.test = "lazy_rule_ends_at_first_match", .label = "lazy rule", .lark = "start: with_lazy\nwith_lazy[lazy]: /(.|\\n)*<end>/\n",
	     .accepted = {"foo<end>", "<end>"}, .rejected = {"foo<end>bar<end>", "FINAL_REJECT:foo<en"}},
	    {.test = "suffix_rule_ends_at_first_match", .label = "suffix rule", .lark = "start: with_suffix \"!\"\nwith_suffix[suffix=\"<end>\"]: /.*/\n",
	     .accepted = {"foo<end>!", "<end>!"}, .rejected = {"foo<end>bar<end>!"}},
	    {.test = "lazy_heads_interleave_tool_calls", .label = "lazy heads interleave with text",
	     .lark = "start: ( f_foo | f_bar )* f_end\nf_end: TEXT\nTEXT: /(.|\\n)*/\nf_foo_hd[lazy]: TEXT \"<function\"\n"
	             "f_foo: f_foo_hd \"=foo>\" %json { \"type\": \"object\" } \"</function>\"\nf_bar_hd[lazy]: TEXT \"<function\"\n"
	             "f_bar: f_bar_hd \"=bar>\" /[0-9]+/ \"</function>\"\n",
	     .accepted = {"hello", "", "x<function=bar>123</function>tail", "a<function=foo>{}</function>",
	                  "<function=foo>{\"a\": 1}</function>b<function=bar>7</function>"},
	     .rejected = {"x<function=baz>", "x<function=bar>12a", "FINAL_REJECT:x<function=foo>{\"a\": 1}"}},
	    {.test = "ignored_text_between_lexemes", .label = "%ignore whitespace", .lark = "start: \"a\" \"b\"+\n%ignore \" \"\n",
	     .accepted = {"ab", "a b", " a  b ", "a b b"}, .rejected = {"ab c", "FINAL_REJECT: a "}},
	    {.test = "common_terminals_import_with_alias", .label = "%import common terminals",
	     .lark = "start: NUM (\",\" NUM)*\n%import common.NUMBER -> NUM\n%import common.WS\n%ignore WS\n",
	     .accepted = {"1", "1, 2.5,3e4", " 7 "}, .rejected = {"1,,2", "FINAL_REJECT:1,"}},
	    {.test = "intersection_and_complement_in_terminal", .label = "terminal intersection and complement",
	     .lark = "start: ASCII_LINES\nASCII_LINES: /[a-zA-Z \\n]*/ & ~/(?s:.*)\\n\\n(?s:.*)/\n", .accepted = {"ab\ncd", "", "a b"}, .rejected = {"ab\n\ncd"}},
	    {.test = "case_insensitive_literals_and_regex", .label = "case-insensitive literals and regex", .lark = "start: \"select\"i \" \" /[a-z]+/i\n",
	     .accepted = {"SELECT abc", "Select ABC", "select x"}, .rejected = {"selec x", "select 1"}},
	    {.test = "embedded_json_schema_with_integer_bounds", .label = "embedded %json integer bounds",
	     .lark = "start: %json {\"type\": \"integer\", \"minimum\": 3, \"maximum\": 12}\n", .accepted = {"3", "12", "7"}, .rejected = {"2", "13", "03", "-1"}},
	    {.test = "recursive_arithmetic_rules", .label = "recursive arithmetic",
	     .lark = "start: expr\nexpr: expr \"+\" term | term\nterm: term \"*\" factor | factor\nfactor: \"(\" expr \")\" | NUMBER\nNUMBER: /[0-9]+/\n",
	     .accepted = {"1", "1+2*3", "(1+2)*3", "((4))"}, .rejected = {"FINAL_REJECT:1+", "FINAL_REJECT:(1+2", "()", "1++"}},
	    {.test = "character_range_literal", .label = "character range literal", .lark = "start: (\"a\"..\"f\")+\n", .accepted = {"abc", "fed"}, .rejected = {"g", "abg"}},
	    {.test = "multiline_alternatives", .label = "multiline alternatives", .lark = "start: \"a\"\n     | \"b\"\n     | (\"c\"\n        \"d\")\n",
	     .accepted = {"a", "b", "cd"}, .rejected = {"FINAL_REJECT:c", "ab"}},
	};
}

}

auto main(int argc, char** argv) -> int {
	auto bytes = std::optional<grammar::Vocabulary>{};
	auto const get_bytes = [&] -> grammar::Vocabulary const& {
		if (!bytes) { bytes.emplace(support::byte_vocabulary()); }
		return *bytes;
	};
	auto suite = t::Suite{"grammar.lark"};
	for (auto const& tc : behavior_cases()) {
		suite.add(tc.test, [&, tc](t::Context& ctx) { ctx.expect(behaves(get_bytes(), tc.lark, tc.accepted, tc.rejected), tc.label); });
	}
	suite.add("refusals_by_kind", [](t::Context& ctx) {
		struct RefusalCase { std::string_view lark; grammar::Refusal expected; std::string_view label; };
		auto constexpr cases = std::to_array<RefusalCase>({
		    {.lark = "root: \"abc\"\n", .expected = grammar::Refusal::LarkNoStart, .label = "no start rule"},
		    {.lark = "start: A\nA.2: \"a\"\n", .expected = grammar::Refusal::LarkPriority, .label = "terminal priorities"},
		    {.lark = "start: <|im_end|>\n", .expected = grammar::Refusal::LarkToken, .label = "special tokens"},
		    {.lark = "start: @sub\n", .expected = grammar::Refusal::LarkToken, .label = "grammar references"},
		    {.lark = "start: /a(?=b)/\n", .expected = grammar::Refusal::Regex, .label = "lookaround"},
		    {.lark = "start: /a*?/\n", .expected = grammar::Refusal::Regex, .label = "lazy quantifiers"},
		    {.lark = "%declare FOO\nstart: \"a\"\n", .expected = grammar::Refusal::LarkDirective, .label = "%declare"},
		    {.lark = "%import other.FOO\nstart: \"a\"\n", .expected = grammar::Refusal::LarkDirective, .label = "non-common %import"},
		    {.lark = "start: foo\nfoo[stop=\"x\"]: /.*/\n", .expected = grammar::Refusal::LarkOption, .label = "stop option"},
		    {.lark = "start: foo\nfoo[max_tokens=5]: /.*/\n", .expected = grammar::Refusal::LarkOption, .label = "max_tokens option"},
		    {.lark = "start: foo\n", .expected = grammar::Refusal::LarkUndefined, .label = "undefined rule"},
		    {.lark = "start: FOO\n", .expected = grammar::Refusal::LarkUndefined, .label = "undefined terminal"},
		    {.lark = "start: A\nA: \"a\" A?\n", .expected = grammar::Refusal::LarkRecursiveTerminal, .label = "recursive terminal"},
		    {.lark = "start: \"a\" & \"b\"\n", .expected = grammar::Refusal::LarkOperator, .label = "& in rule"},
		    {.lark = "start: ~\"a\"\n", .expected = grammar::Refusal::LarkOperator, .label = "~ in rule"},
		    {.lark = "start: pair{\"a\"}\npair{x}: x x\n", .expected = grammar::Refusal::LarkTemplate, .label = "templates"},
		    {.lark = "start: \"d\"..\"a\"\n", .expected = grammar::Refusal::LarkSyntax, .label = "reversed char range"},
		    {.lark = "start: \"é\"i\n", .expected = grammar::Refusal::Regex, .label = "non-ASCII case-insensitive literal"},
		    {.lark = "start: \"abc\n", .expected = grammar::Refusal::LarkSyntax, .label = "unterminated string"},
		    {.lark = "start: a\na: \"x\" a\n", .expected = grammar::Refusal::Empty, .label = "no finite derivation"},
		});
		for (auto const& tc : cases) { ctx.expect(support::check_refusal(grammar::compile_lark(tc.lark), tc.expected), tc.label); }
	});
	suite.add("leo_right_recursion_5000_elements", [&](t::Context& ctx) {
		auto const& vocab = get_bytes();
		auto const compiled = grammar::compile_lark("start: \"a\" start | \"a\"\n");
		if (!ctx.expect(compiled.has_value(), "right-recursive grammar compiles")) { return; }
		auto matcher = grammar::Matcher::make(*compiled, support::byte_layout);
		constexpr auto count = std::size_t{5000};
		for (auto i = std::size_t{0}; i < count; ++i) {
			if (!ctx.expect(matcher.advance(vocab, static_cast<grammar::Token>('a')).has_value(), "accepts 'a'")) { return; }
		}
		ctx.expect(matcher.accepting(), "accepting after 5000 elements");
		// Leo's optimization bounds every row to O(1) items instead of O(N).
		ctx.expect_le(matcher.peak_row_items(), std::size_t{16});
		if (auto const mask_at_end = matcher.mask(vocab); ctx.expect(mask_at_end.has_value(), "mask succeeds at 5000")) {
			ctx.expect(mask_at_end->allows(static_cast<grammar::Token>('a')), "allows another 'a'");
			ctx.expect(mask_at_end->allows(support::byte_end), "allows end token");
			ctx.expect(!mask_at_end->allows(static_cast<grammar::Token>('b')), "refuses 'b'");
		}
		matcher.rollback(2500);
		ctx.expect_eq(matcher.committed(), std::size_t{2500});
		ctx.expect(matcher.accepting(), "still accepting at 2500");
		ctx.expect(matcher.advance(vocab, static_cast<grammar::Token>('a')).has_value(), "advances after rollback");
		ctx.expect(!matcher.advance(vocab, static_cast<grammar::Token>('b')).has_value(), "refuses 'b' after rollback");
		if (auto const mutual = grammar::compile_lark("start: a\na: \"x\" b\nb: a | \"y\"\n");
		    ctx.expect(mutual.has_value(), "mutual right-recursive grammar compiles")) {
			auto m = grammar::Matcher::make(*mutual, support::byte_layout);
			for (auto i = std::size_t{0}; i < count; ++i) {
				if (!ctx.expect(m.advance(vocab, static_cast<grammar::Token>('x')).has_value(), "accepts 'x'")) { return; }
			}
			ctx.expect(!m.accepting(), "not accepting before 'y'");
			ctx.expect(m.advance(vocab, static_cast<grammar::Token>('y')).has_value(), "accepts closing 'y'");
			ctx.expect(m.accepting(), "accepting after 'y'");
			ctx.expect_le(m.peak_row_items(), std::size_t{24});
		}
		ctx.expect(behaves(vocab, "start: a \"x\" | b\nb: \"y\"\na: start\n", {"y", "yx", "yxx"}, {"FINAL_REJECT:", "x", "yy"}),
		           "row-0 start completion preserved with Leo");
	});
	suite.add("bounded_lexer_rollback_greedy_trap", [&](t::Context& ctx) {
		auto const& vocab = get_bytes();
		ctx.expect(behaves(vocab, "start: (FLOAT | NUM | DOT | IDENT)+\nNUM: /[0-9]+/\nFLOAT: /[0-9]+\\.[0-9]+/\nDOT: /\\./\nIDENT: /[a-z]+/\n",
		                   {"12.foo", "12.34", "12.foo.34.bar", "0.a.1.b", "12.", "foo.12"}, {"FINAL_REJECT:", "12.foo!"}),
		           "bounded rollback accepts 12.foo and 12.");
		ctx.expect(behaves(vocab, "start: NUM DOT | FLOAT\nNUM: /[0-9]+/\nFLOAT: /[0-9]+\\.[0-9]+/\nDOT: /\\./\n",
		                   {"12.", "12.34"}, {"FINAL_REJECT:12", "12.3."}),
		           "bounded rollback accepts 12. at EOF");
		ctx.expect(behaves(vocab, "start: (ABCD | A | BC | B | C | X)+\nA: \"a\"\nB: \"b\"\nC: \"c\"\nBC: \"bc\"\nABCD: \"abcd\"\nX: \"x\"\n",
		                   {"abx", "abcx", "abcdx", "ab", "abc", "ababc"}, {"abz"}),
		           "chained multi-byte rollback");
	});
	suite.add("derivation_tape_unambiguous_and_metadata", [&](t::Context& ctx) {
		auto const& vocab = get_bytes();
		auto const lark_text = std::string_view{"start: expr\nexpr: expr \"+\" NUM | NUM\nNUM: /[0-9]+/\n"};
		auto const compiled = grammar::compile_lark(lark_text);
		if (!ctx.expect(compiled.has_value(), "arithmetic grammar compiles")) { return; }
		if (auto const meta = compiled->lark_meta(); ctx.expect(meta.has_value(), "lark metadata populated")) {
			ctx.expect_eq(meta->rules.size(), std::size_t{2});
			ctx.expect_eq(meta->rules[0].name, std::string{"start"});
			ctx.expect_eq(meta->rules[0].branches, std::uint32_t{1});
			ctx.expect_eq(meta->rules[1].name, std::string{"expr"});
			ctx.expect_eq(meta->rules[1].branches, std::uint32_t{2});
			ctx.expect_eq(meta->terminals.size(), std::size_t{1});
			ctx.expect_eq(meta->terminals[0], std::string{"NUM"});
		}
		auto matcher = grammar::Matcher::make(*compiled, support::byte_layout);
		for (auto const ch : std::string_view{"1+23+4"}) { ctx.expect(matcher.advance(vocab, std::bit_cast<std::uint8_t>(ch)).has_value(), "advances"); }
		auto const digest = support::sha256_bytes(lark_text);
		auto const before = matcher.extract_derivation_tape(digest);
		ctx.expect(matcher.advance(vocab, support::byte_end).has_value(), "commits EOS");
		auto const after = matcher.extract_derivation_tape(digest);
		if (!ctx.expect(before.has_value() && after.has_value(), "tapes extracted")) { return; }
		ctx.expect(*before == *after, "tape identical before and after EOS");
		auto const expected = std::array<Event, 7>{
		    tok(0, 0, 1), red(1, 1, 0, 1), tok(0, 2, 4), red(1, 0, 0, 4), tok(0, 5, 6), red(1, 0, 0, 6), red(0, 0, 0, 6),
		};
		if (auto const decoded = support::decode_tape(*after); ctx.expect(decoded.has_value(), "tape decodes cleanly") && decoded) {
			ctx.expect_eq(decoded->flags, grammar::tape_flag_unambiguous);
			ctx.expect(decoded->sha256 == digest, "exact 32-byte SHA-256 embedded");
			ctx.expect_eq(decoded->text, std::string{"1+23+4"});
			ctx.expect(std::ranges::equal(decoded->events, expected), "exact post-order TOK and REDUCE sequence");
		}
	});
	suite.add("derivation_tape_leo_unfolding", [&](t::Context& ctx) {
		auto const right_rec = std::string_view{"start: \"a\" start | \"a\"\n"};
		auto const compiled = grammar::compile_lark(right_rec);
		if (!ctx.expect(compiled.has_value(), "compiles")) { return; }
		auto const input = std::string(5000, 'a');
		auto const tape = grammar::extract_derivation_tape(*compiled, input, support::sha256_bytes(right_rec));
		auto const decoded = tape ? support::decode_tape(*tape) : std::nullopt;
		if (!ctx.expect(decoded.has_value(), "5000-element Leo tape decodes") || !decoded) { return; }
		ctx.expect_eq(decoded->flags, grammar::tape_flag_unambiguous);
		ctx.expect_eq(decoded->text, input);
		ctx.expect_eq(decoded->events.size(), std::size_t{5000});
		ctx.expect(decoded->events.front() == red(0, 1, 4999, 5000), "innermost base first");
		ctx.expect(decoded->events[1] == red(0, 0, 4998, 5000), "second wraps [4998, 5000)");
		ctx.expect(decoded->events.back() == red(0, 0, 0, 5000), "outermost spans [0, 5000)");
		auto const mutual = std::string_view{"start: a\na: \"x\" b\nb: a | \"y\"\n"};
		if (auto const cm = grammar::compile_lark(mutual); ctx.expect(cm.has_value(), "mutual compiles")) {
			check_tape(ctx, *cm, support::sha256_bytes(mutual), "xxy",
			           std::array<Event, 5>{red(2, 1, 2, 3), red(1, 0, 1, 3), red(2, 0, 1, 3), red(1, 0, 0, 3), red(0, 0, 0, 3)},
			           "mutual unit-rule Leo chain exact post-order");
		}
	});
	suite.add("derivation_tape_ignore_rollback_and_nullable_terminal", [&](t::Context& ctx) {
		auto const ignored = std::string_view{"start: NUM (\",\" NUM)*\n%import common.NUMBER -> NUM\n%import common.WS\n%ignore WS\n"};
		if (auto const cg = grammar::compile_lark(ignored); ctx.expect(cg.has_value(), "ignore compiles")) {
			auto const d = support::sha256_bytes(ignored);
			check_tape(ctx, *cg, d, " 1 , 23 ", std::array<Event, 3>{tok(0, 1, 2), tok(0, 5, 7), red(0, 0, 1, 7)}, "ignore trimmed spans");
			check_tape(ctx, *cg, d, " 7 ", std::array<Event, 2>{tok(0, 1, 2), red(0, 0, 1, 2)}, "single item trimmed span");
		}
		auto const rollback = std::string_view{"start: (FLOAT | NUM | DOT | IDENT)+\nNUM: /[0-9]+/\nFLOAT: /[0-9]+\\.[0-9]+/\nDOT: /\\./\nIDENT: /[a-z]+/\n"};
		if (auto const cg = grammar::compile_lark(rollback); ctx.expect(cg.has_value(), "rollback compiles")) {
			check_tape(ctx, *cg, support::sha256_bytes(rollback), "12.foo",
			           std::array<Event, 4>{tok(0, 0, 2), tok(2, 2, 3), tok(3, 3, 6), red(0, 0, 0, 6)}, "rollback byte offsets");
		}
		auto const nullable = std::string_view{"start: OPT \"x\"\nOPT: /[a-z]*/\n%ignore \" \"\n"};
		if (auto const cg = grammar::compile_lark(nullable); ctx.expect(cg.has_value(), "nullable compiles")) {
			auto const d = support::sha256_bytes(nullable);
			check_tape(ctx, *cg, d, " x ", std::array<Event, 2>{tok(0, 1, 1), red(0, 0, 1, 2)}, "empty nullable terminal span");
			check_tape(ctx, *cg, d, " hi x ", std::array<Event, 2>{tok(0, 1, 3), red(0, 0, 1, 5)}, "non-empty nullable terminal span");
		}
	});
	suite.add("derivation_tape_ambiguous_stops_early", [&](t::Context& ctx) {
		struct Case { std::string_view lark; std::string_view input; std::string_view label; };
		auto constexpr cases = std::to_array<Case>({
		    {.lark = "start: expr\nexpr: expr \"+\" expr | NUM\nNUM: /[0-9]+/\n", .input = "1+2+3", .label = "ambiguous infix"},
		    {.lark = "start: a | b\na: \"x\"\nb: \"x\"\n", .input = "x", .label = "ambiguous duplicate branches"},
		    {.lark = "start: a\na: a | \"x\"\n", .input = "x", .label = "ambiguous unit cycle"},
		    {.lark = "start: \"a\" start | \"a\" \"a\" start | \"a\"\n", .input = "aaa", .label = "ambiguous right recursion"},
		});
		for (auto const& tc : cases) {
			auto const compiled = grammar::compile_lark(tc.lark);
			auto const digest = support::sha256_bytes(tc.lark);
			auto const tape = compiled ? grammar::extract_derivation_tape(*compiled, tc.input, digest) : std::nullopt;
			auto const decoded = tape ? support::decode_tape(*tape) : std::nullopt;
			if (!ctx.expect(decoded.has_value(), tc.label) || !tape || !decoded) { continue; }
			ctx.expect_eq(tape->size(), grammar::tape_header_bytes + tc.input.size());
			ctx.expect_eq(decoded->flags, std::uint32_t{0});
			ctx.expect(decoded->events.empty(), tc.label);
			ctx.expect(decoded->sha256 == digest, tc.label);
			ctx.expect_eq(decoded->text, std::string{tc.input});
		}
	});
	suite.add("base64_encode_rfc4648_vectors", [](t::Context& ctx) {
		for (auto const& [in, out] : std::to_array<std::pair<std::string_view, std::string_view>>(
		         {{"", ""}, {"f", "Zg=="}, {"fo", "Zm8="}, {"foo", "Zm9v"}, {"foob", "Zm9vYg=="}, {"fooba", "Zm9vYmE="}, {"foobar", "Zm9vYmFy"}})) {
			auto raw = std::vector<std::uint8_t>{};
			for (auto const c : in) { raw.push_back(std::bit_cast<std::uint8_t>(c)); }
			ctx.expect_eq(grammar::base64_encode(raw), std::string{out});
		}
	});
	return suite.run(argc, argv);
}
