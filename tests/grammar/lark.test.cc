// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.grammar;
import engine.grammar_support;
import engine.testing;

namespace {

namespace grammar = engine::grammar;
namespace support = engine::grammar_support;

using Texts = std::vector<std::string_view>;

/** The grammar accepts and refuses exactly as the cases say (llguidance's form, `FINAL_REJECT:` for prefixes). */
[[nodiscard]] auto behaves(grammar::Vocabulary const& bytes, std::string_view lark, Texts const& accepted, Texts const& rejected) -> bool {
	auto compiled = grammar::compile_lark(lark);
	if (!compiled) {
		std::println("  refused: {} at {:?}", std::to_underlying(compiled.error().refusal), compiled.error().at);
		return false;
	}
	return support::agrees(*compiled, bytes, accepted, rejected);
}

[[nodiscard]] auto refuses(std::string_view lark, grammar::Refusal refusal) -> bool {
	auto const compiled = grammar::compile_lark(lark);
	if (compiled) {
		std::println("  compiled, expected refusal {}", std::to_underlying(refusal));
		return false;
	}
	if (compiled.error().refusal != refusal) {
		std::println("  refused with {}, expected {}", std::to_underlying(compiled.error().refusal), std::to_underlying(refusal));
		return false;
	}
	return true;
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto bytes = std::optional<grammar::Vocabulary>{};
	auto const get_bytes = [&] -> grammar::Vocabulary const& {
		if (!bytes) {
			bytes.emplace(support::byte_vocabulary());
		}
		return *bytes;
	};
	// Cases taken from llguidance's own lark tests and syntax examples, where the engine
	// implements the feature they test.
	auto suite = t::Suite{"grammar.lark"};
	suite.add("dot_matches_multibyte_char", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), R"(start: /.../ "abc" /.../)", {"abcabcabc", "aaaabcccc", "🔵🟠✅abc❌🟠🔵"},
		                   {"aaabcccc", "aaaaabcccc", "FINAL_REJECT:aaaabccc", "aaaabccccc", "🔵🟠✅❌abc❌✅🟠🔵", "🔵🟠abc🟠🔵"}),
		           "dot matches one scalar character");
	});
	suite.add("bounded_repetition_of_rule", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start:  ab{3,5}\nab:  \"a\" | \"b\"\n", {"aba", "abaa", "aaaaa", "aabaa"},
		                   {"FINAL_REJECT:aa", "FINAL_REJECT:ab", "aaaaaa"}),
		           "bounded repetition");
	});
	suite.add("repetition_without_upper_bound", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start:  ab{3,}\nab:  \"a\" | \"b\"\n", {"aba", "abaa", "aaaaa", "aabaa", "aaaaaa"},
		                   {"FINAL_REJECT:aa", "FINAL_REJECT:ab"}),
		           "unbounded upper repetition");
	});
	suite.add("repetition_without_lower_bound", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start:  ab{,5}\nab:  \"a\" | \"b\"\n", {"", "aa", "b", "aba", "abaa", "aaaaa", "aabaa"},
		                   {"aaaaaa"}),
		           "unbounded lower repetition");
	});
	suite.add("tilde_repetition_of_terminal", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start:  HI~0..2\nHI:  \"hi\"\n", {"", "hi", "hihi"}, {"hihihi", "hi hi"}),
		           "~ repetition");
	});
	suite.add("ambiguous_lexeme_scanned_as_both", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: \"'foo'\" /a+/ | STRING /b+/\nSTRING: /'[^']*'/\n",
		                   {"'foo'a", "'foo'aaa", "'bar'b", "'bar'bbb", "'foo'bb"}, {"'bar'a", "'bar'c"}),
		           "ambiguous lexeme");
	});
	suite.add("lazy_rule_ends_at_first_match", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: with_lazy\nwith_lazy[lazy]: /(.|\\n)*<end>/\n", {"foo<end>", "<end>"},
		                   {"foo<end>bar<end>", "FINAL_REJECT:foo<en"}),
		           "lazy rule");
	});
	suite.add("suffix_rule_ends_at_first_match", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: with_suffix \"!\"\nwith_suffix[suffix=\"<end>\"]: /.*/\n", {"foo<end>!", "<end>!"},
		                   {"foo<end>bar<end>!"}),
		           "suffix rule");
	});
	suite.add("lazy_heads_interleave_tool_calls", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(),
		                   "start: ( f_foo | f_bar )* f_end\n"
		                   "f_end: TEXT\n"
		                   "TEXT: /(.|\\n)*/\n"
		                   "f_foo_hd[lazy]: TEXT \"<function\"\n"
		                   "f_foo: f_foo_hd \"=foo>\" %json { \"type\": \"object\" } \"</function>\"\n"
		                   "f_bar_hd[lazy]: TEXT \"<function\"\n"
		                   "f_bar: f_bar_hd \"=bar>\" /[0-9]+/ \"</function>\"\n",
		                   {"hello", "", "x<function=bar>123</function>tail", "a<function=foo>{}</function>",
		                    "<function=foo>{\"a\": 1}</function>b<function=bar>7</function>"},
		                   {"x<function=baz>", "x<function=bar>12a", "FINAL_REJECT:x<function=foo>{\"a\": 1}"}),
		           "lazy heads interleave with text");
	});
	suite.add("ignored_text_between_lexemes", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: \"a\" \"b\"+\n%ignore \" \"\n", {"ab", "a b", " a  b ", "a b b"},
		                   {"ab c", "FINAL_REJECT: a "}),
		           "%ignore whitespace");
	});
	suite.add("common_terminals_import_with_alias", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: NUM (\",\" NUM)*\n%import common.NUMBER -> NUM\n%import common.WS\n%ignore WS\n",
		                   {"1", "1, 2.5,3e4", " 7 "}, {"1,,2", "FINAL_REJECT:1,"}),
		           "%import common terminals");
	});
	suite.add("intersection_and_complement_in_terminal", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: ASCII_LINES\nASCII_LINES: /[a-zA-Z \\n]*/ & ~/(?s:.*)\\n\\n(?s:.*)/\n",
		                   {"ab\ncd", "", "a b"}, {"ab\n\ncd"}),
		           "terminal intersection and complement");
	});
	suite.add("case_insensitive_literals_and_regex", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: \"select\"i \" \" /[a-z]+/i\n", {"SELECT abc", "Select ABC", "select x"},
		                   {"selec x", "select 1"}),
		           "case-insensitive literals and regex");
	});
	suite.add("embedded_json_schema_with_integer_bounds", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: %json {\"type\": \"integer\", \"minimum\": 3, \"maximum\": 12}\n", {"3", "12", "7"},
		                   {"2", "13", "03", "-1"}),
		           "embedded %json integer bounds");
	});
	suite.add("recursive_arithmetic_rules", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(),
		                   "start: expr\nexpr: expr \"+\" term | term\nterm: term \"*\" factor | factor\nfactor: \"(\" expr \")\" | NUMBER\nNUMBER: /[0-9]+/\n",
		                   {"1", "1+2*3", "(1+2)*3", "((4))"}, {"FINAL_REJECT:1+", "FINAL_REJECT:(1+2", "()", "1++"}),
		           "recursive arithmetic");
	});
	suite.add("character_range_literal", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: (\"a\"..\"f\")+\n", {"abc", "fed"}, {"g", "abg"}), "character range literal");
	});
	suite.add("multiline_alternatives", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), "start: \"a\"\n     | \"b\"\n     | (\"c\"\n        \"d\")\n", {"a", "b", "cd"},
		                   {"FINAL_REJECT:c", "ab"}),
		           "multiline alternatives");
	});
	suite.add("refusals_by_kind", [](t::Context& ctx) {
		ctx.expect(refuses("root: \"abc\"\n", grammar::Refusal::LarkNoStart), "no start rule");
		ctx.expect(refuses("start: A\nA.2: \"a\"\n", grammar::Refusal::LarkPriority), "terminal priorities");
		ctx.expect(refuses("start: <|im_end|>\n", grammar::Refusal::LarkToken), "special tokens");
		ctx.expect(refuses("start: @sub\n", grammar::Refusal::LarkToken), "grammar references");
		ctx.expect(refuses("start: /a(?=b)/\n", grammar::Refusal::Regex), "lookaround");
		ctx.expect(refuses("start: /a*?/\n", grammar::Refusal::Regex), "lazy quantifiers");
		ctx.expect(refuses("%declare FOO\nstart: \"a\"\n", grammar::Refusal::LarkDirective), "%declare");
		ctx.expect(refuses("%import other.FOO\nstart: \"a\"\n", grammar::Refusal::LarkDirective), "non-common %import");
		ctx.expect(refuses("start: foo\nfoo[stop=\"x\"]: /.*/\n", grammar::Refusal::LarkOption), "stop option");
		ctx.expect(refuses("start: foo\nfoo[max_tokens=5]: /.*/\n", grammar::Refusal::LarkOption), "max_tokens option");
		ctx.expect(refuses("start: foo\n", grammar::Refusal::LarkUndefined), "undefined rule");
		ctx.expect(refuses("start: FOO\n", grammar::Refusal::LarkUndefined), "undefined terminal");
		ctx.expect(refuses("start: A\nA: \"a\" A?\n", grammar::Refusal::LarkRecursiveTerminal), "recursive terminal");
		ctx.expect(refuses("start: \"a\" & \"b\"\n", grammar::Refusal::LarkOperator), "& in rule");
		ctx.expect(refuses("start: ~\"a\"\n", grammar::Refusal::LarkOperator), "~ in rule");
		ctx.expect(refuses("start: pair{\"a\"}\npair{x}: x x\n", grammar::Refusal::LarkTemplate), "templates");
		ctx.expect(refuses("start: \"d\"..\"a\"\n", grammar::Refusal::LarkSyntax), "reversed char range");
		ctx.expect(refuses("start: \"é\"i\n", grammar::Refusal::Regex), "non-ASCII case-insensitive literal");
		ctx.expect(refuses("start: \"abc\n", grammar::Refusal::LarkSyntax), "unterminated string");
		ctx.expect(refuses("start: a\na: \"x\" a\n", grammar::Refusal::Empty), "no finite derivation");
	});
	return suite.run(argc, argv);
}
