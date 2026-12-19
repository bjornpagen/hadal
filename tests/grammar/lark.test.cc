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

[[nodiscard]] auto behaves(grammar::Vocabulary const& bytes, std::string_view lark, Texts const& accepted, Texts const& rejected) -> bool {
	return support::check_behaves(grammar::compile_lark(lark), bytes, accepted, rejected);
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
	return suite.run(argc, argv);
}
