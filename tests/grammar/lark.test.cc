// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.sha256;
import engine.testing;

namespace {

namespace grammar = engine::grammar;
namespace sha256 = engine::sha256;
namespace support = engine::grammar_support;

using Texts = std::vector<std::string_view>;

[[nodiscard]] auto read_le32(std::span<std::uint8_t const> bytes, std::size_t offset) -> std::uint32_t {
	return std::uint32_t{bytes[offset]} | (std::uint32_t{bytes[offset + 1]} << 8U) | (std::uint32_t{bytes[offset + 2]} << 16U) |
	       (std::uint32_t{bytes[offset + 3]} << 24U);
}

struct DecodedEvent {
	std::uint32_t tag;
	std::uint32_t id;
	std::uint32_t branch;
	std::uint32_t start;
	std::uint32_t end;

	[[nodiscard]] constexpr auto operator==(DecodedEvent const&) const -> bool = default;
};

struct DecodedTape {
	std::uint32_t flags;
	std::array<std::uint8_t, 32> sha256;
	std::vector<DecodedEvent> events;
};

[[nodiscard]] auto decode_tape(std::span<std::uint8_t const> bytes) -> std::optional<DecodedTape> {
	if (bytes.size() < grammar::tape_header_bytes) {
		return std::nullopt;
	}
	if (!std::ranges::equal(bytes.first(4), grammar::tape_magic)) {
		return std::nullopt;
	}
	auto const flags = read_le32(bytes, 4);
	auto digest = std::array<std::uint8_t, 32>{};
	std::ranges::copy(bytes.subspan(8, 32), digest.begin());
	auto const count = read_le32(bytes, 40);
	if (bytes.size() != grammar::tape_header_bytes + (std::size_t{count} * grammar::tape_record_bytes)) {
		return std::nullopt;
	}
	auto events = std::vector<DecodedEvent>{};
	events.reserve(count);
	for (auto index = std::size_t{0}; index < count; ++index) {
		auto const base = grammar::tape_header_bytes + (index * grammar::tape_record_bytes);
		auto const w0 = read_le32(bytes, base);
		auto const w1 = read_le32(bytes, base + 4);
		auto const w2 = read_le32(bytes, base + 8);
		auto const w3 = read_le32(bytes, base + 12);
		events.push_back(DecodedEvent{
		    .tag = w0 >> 31U,
		    .id = w0 & 0x7fff'ffffU,
		    .branch = w1,
		    .start = w2,
		    .end = w3,
		});
	}
	return DecodedTape{.flags = flags, .sha256 = digest, .events = std::move(events)};
}

[[nodiscard]] auto sha256_bytes(std::string_view text) -> std::array<std::uint8_t, 32> {
	auto const digest = sha256::digest(text);
	auto out = std::array<std::uint8_t, 32>{};
	std::ranges::transform(digest.bytes, out.begin(), [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
	return out;
}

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
	suite.add("leo_right_recursion_5000_elements", [&](t::Context& ctx) {
		auto const& vocab = get_bytes();
		auto const lark_text = std::string_view{"start: \"a\" start | \"a\"\n"};
		auto const compiled = grammar::compile_lark(lark_text);
		if (!ctx.expect(compiled.has_value(), "right-recursive grammar compiles")) {
			return;
		}
		auto matcher = grammar::Matcher::make(*compiled, support::byte_layout);
		constexpr auto count = std::size_t{5000};
		for (auto i = std::size_t{0}; i < count; ++i) {
			if (!ctx.expect(matcher.advance(vocab, static_cast<grammar::Token>('a')).has_value(), "accepts 'a'")) {
				return;
			}
		}
		ctx.expect(matcher.accepting(), "accepting after 5000 elements");
		// Leo's optimization bounds every row to O(1) items (5 items/row instead of 5000).
		ctx.expect_le(matcher.peak_row_items(), std::size_t{16});

		// Mask, advance, and rollback stay exact deep inside the Leo chain.
		auto const mask_at_end = matcher.mask(vocab);
		if (ctx.expect(mask_at_end.has_value(), "mask succeeds at 5000")) {
			ctx.expect(mask_at_end->allows(static_cast<grammar::Token>('a')), "allows another 'a'");
			ctx.expect(mask_at_end->allows(support::byte_end), "allows end token");
			ctx.expect(!mask_at_end->allows(static_cast<grammar::Token>('b')), "refuses 'b'");
		}
		matcher.rollback(2500);
		ctx.expect_eq(matcher.committed(), std::size_t{2500});
		ctx.expect(matcher.accepting(), "still accepting at 2500");
		ctx.expect(matcher.advance(vocab, static_cast<grammar::Token>('a')).has_value(), "advances after rollback");
		ctx.expect(!matcher.advance(vocab, static_cast<grammar::Token>('b')).has_value(), "refuses 'b' after rollback");

		// Mutual right-recursion through a unit rule also stays O(1) items/row.
		auto const mutual = grammar::compile_lark("start: a\na: \"x\" b\nb: a | \"y\"\n");
		if (ctx.expect(mutual.has_value(), "mutual right-recursive grammar compiles")) {
			auto m = grammar::Matcher::make(*mutual, support::byte_layout);
			for (auto i = std::size_t{0}; i < count; ++i) {
				if (!ctx.expect(m.advance(vocab, static_cast<grammar::Token>('x')).has_value(), "accepts 'x'")) {
					return;
				}
			}
			ctx.expect(!m.accepting(), "not accepting before 'y'");
			ctx.expect(m.advance(vocab, static_cast<grammar::Token>('y')).has_value(), "accepts closing 'y'");
			ctx.expect(m.accepting(), "accepting after 'y'");
			ctx.expect_le(m.peak_row_items(), std::size_t{24});
		}

		// Row 0's start rule keeps its implicit accept waiter (must not collapse past start completion).
		ctx.expect(behaves(vocab, "start: a \"x\" | b\nb: \"y\"\na: start\n", {"y", "yx", "yxx"}, {"FINAL_REJECT:", "x", "yy"}),
		           "row-0 start completion preserved with Leo");
	});
	suite.add("bounded_lexer_rollback_greedy_trap", [&](t::Context& ctx) {
		auto const& vocab = get_bytes();
		auto const lark_text = std::string_view{
		    "start: (FLOAT | NUM | DOT | IDENT)+\n"
		    "NUM: /[0-9]+/\n"
		    "FLOAT: /[0-9]+\\.[0-9]+/\n"
		    "DOT: /\\./\n"
		    "IDENT: /[a-z]+/\n"};
		ctx.expect(behaves(vocab, lark_text, {"12.foo", "12.34", "12.foo.34.bar", "0.a.1.b", "12.", "foo.12"},
		                   {"FINAL_REJECT:", "12.foo!"}),
		           "bounded rollback accepts 12.foo and 12.");

		// Rollback at EOF when the longer prefix died only by reaching end of input.
		auto const eof_lark = std::string_view{
		    "start: NUM DOT | FLOAT\n"
		    "NUM: /[0-9]+/\n"
		    "FLOAT: /[0-9]+\\.[0-9]+/\n"
		    "DOT: /\\./\n"};
		ctx.expect(behaves(vocab, eof_lark, {"12.", "12.34"}, {"FINAL_REJECT:12", "12.3."}),
		           "bounded rollback accepts 12. at EOF");

		// Multi-byte chained rollback across nested prefixes.
		auto const chained = std::string_view{
		    "start: (ABCD | A | BC | B | C | X)+\n"
		    "A: \"a\"\n"
		    "B: \"b\"\n"
		    "C: \"c\"\n"
		    "BC: \"bc\"\n"
		    "ABCD: \"abcd\"\n"
		    "X: \"x\"\n"};
		ctx.expect(behaves(vocab, chained, {"abx", "abcx", "abcdx", "ab", "abc", "ababc"}, {"abz"}),
		           "chained multi-byte rollback");
	});
	suite.add("derivation_tape_unambiguous_and_metadata", [&](t::Context& ctx) {
		auto const& vocab = get_bytes();
		auto const lark_text = std::string_view{
		    "start: expr\n"
		    "expr: expr \"+\" NUM | NUM\n"
		    "NUM: /[0-9]+/\n"};
		auto const compiled = grammar::compile_lark(lark_text);
		if (!ctx.expect(compiled.has_value(), "arithmetic grammar compiles")) {
			return;
		}
		auto const meta = compiled->lark_meta();
		if (ctx.expect(meta.has_value(), "lark metadata populated")) {
			ctx.expect_eq(meta->rules.size(), std::size_t{2});
			ctx.expect_eq(meta->rules[0].name, std::string{"start"});
			ctx.expect_eq(meta->rules[0].branches, std::uint32_t{1});
			ctx.expect_eq(meta->rules[1].name, std::string{"expr"});
			ctx.expect_eq(meta->rules[1].branches, std::uint32_t{2});
			ctx.expect_eq(meta->terminals.size(), std::size_t{1});
			ctx.expect_eq(meta->terminals[0], std::string{"NUM"});
		}
		auto matcher = grammar::Matcher::make(*compiled, support::byte_layout);
		for (auto const ch : std::string_view{"1+23+4"}) {
			ctx.expect(matcher.advance(vocab, std::bit_cast<std::uint8_t>(ch)).has_value(), "advances");
		}
		auto const digest = sha256_bytes(lark_text);
		auto const tape_before_eos = matcher.extract_derivation_tape(digest);
		ctx.expect(matcher.advance(vocab, support::byte_end).has_value(), "commits EOS");
		auto const tape_after_eos = matcher.extract_derivation_tape(digest);
		if (!ctx.expect(tape_before_eos.has_value() && tape_after_eos.has_value(), "tapes extracted")) {
			return;
		}
		ctx.expect(*tape_before_eos == *tape_after_eos, "tape identical before and after EOS");
		auto const decoded = decode_tape(*tape_after_eos);
		if (!ctx.expect(decoded.has_value(), "tape decodes cleanly")) {
			return;
		}
		ctx.expect_eq(decoded->flags, grammar::tape_flag_unambiguous);
		ctx.expect(decoded->sha256 == digest, "exact 32-byte SHA-256 embedded");
		auto const expected = std::vector<DecodedEvent>{
		    {.tag = 0, .id = 0, .branch = 0, .start = 0, .end = 1},
		    {.tag = 1, .id = 1, .branch = 1, .start = 0, .end = 1},
		    {.tag = 0, .id = 0, .branch = 0, .start = 2, .end = 4},
		    {.tag = 1, .id = 1, .branch = 0, .start = 0, .end = 4},
		    {.tag = 0, .id = 0, .branch = 0, .start = 5, .end = 6},
		    {.tag = 1, .id = 1, .branch = 0, .start = 0, .end = 6},
		    {.tag = 1, .id = 0, .branch = 0, .start = 0, .end = 6},
		};
		ctx.expect(decoded->events == expected, "exact post-order TOK and REDUCE sequence");
	});
	suite.add("derivation_tape_leo_unfolding", [&](t::Context& ctx) {
		auto const right_rec = std::string_view{"start: \"a\" start | \"a\"\n"};
		auto const compiled = grammar::compile_lark(right_rec);
		if (!ctx.expect(compiled.has_value(), "compiles")) {
			return;
		}
		auto const input = std::string(5000, 'a');
		auto const digest = sha256_bytes(right_rec);
		auto const tape = grammar::extract_derivation_tape(*compiled, input, digest);
		if (!ctx.expect(tape.has_value(), "tape extracted for 5000-element Leo chain")) {
			return;
		}
		auto const decoded = decode_tape(*tape);
		if (!ctx.expect(decoded.has_value(), "decodes")) {
			return;
		}
		ctx.expect_eq(decoded->flags, grammar::tape_flag_unambiguous);
		ctx.expect_eq(decoded->events.size(), std::size_t{5000});
		ctx.expect(decoded->events.front() == DecodedEvent{.tag = 1, .id = 0, .branch = 1, .start = 4999, .end = 5000},
		           "innermost base branch first in post-order");
		ctx.expect(decoded->events[1] == DecodedEvent{.tag = 1, .id = 0, .branch = 0, .start = 4998, .end = 5000},
		           "second event wraps [4998, 5000)");
		ctx.expect(decoded->events.back() == DecodedEvent{.tag = 1, .id = 0, .branch = 0, .start = 0, .end = 5000},
		           "outermost start spans [0, 5000)");

		// Mutual right-recursion through unit rule: start=0, a=1, b=2.
		auto const mutual = std::string_view{"start: a\na: \"x\" b\nb: a | \"y\"\n"};
		auto const compiled_m = grammar::compile_lark(mutual);
		if (ctx.expect(compiled_m.has_value(), "mutual compiles")) {
			auto const tape_m = grammar::extract_derivation_tape(*compiled_m, "xxy", sha256_bytes(mutual));
			auto const decoded_m = tape_m ? decode_tape(*tape_m) : std::nullopt;
			if (ctx.expect(decoded_m.has_value(), "mutual decodes")) {
				ctx.expect_eq(decoded_m->flags, grammar::tape_flag_unambiguous);
				auto const expected_m = std::vector<DecodedEvent>{
				    {.tag = 1, .id = 2, .branch = 1, .start = 2, .end = 3},
				    {.tag = 1, .id = 1, .branch = 0, .start = 1, .end = 3},
				    {.tag = 1, .id = 2, .branch = 0, .start = 1, .end = 3},
				    {.tag = 1, .id = 1, .branch = 0, .start = 0, .end = 3},
				    {.tag = 1, .id = 0, .branch = 0, .start = 0, .end = 3},
				};
				ctx.expect(decoded_m->events == expected_m, "mutual unit-rule Leo chain exact post-order");
			}
		}
	});
	suite.add("derivation_tape_ignore_rollback_and_nullable_terminal", [&](t::Context& ctx) {
		// %ignore WS must stay unambiguous and trim ignored whitespace from rule spans.
		auto const ignored = std::string_view{
		    "start: NUM (\",\" NUM)*\n"
		    "%import common.NUMBER -> NUM\n"
		    "%import common.WS\n"
		    "%ignore WS\n"};
		auto const compiled_ig = grammar::compile_lark(ignored);
		if (ctx.expect(compiled_ig.has_value(), "ignore grammar compiles")) {
			auto const tape = grammar::extract_derivation_tape(*compiled_ig, " 1 , 23 ", sha256_bytes(ignored));
			auto const decoded = tape ? decode_tape(*tape) : std::nullopt;
			if (ctx.expect(decoded.has_value(), "ignore tape decodes")) {
				ctx.expect_eq(decoded->flags, grammar::tape_flag_unambiguous);
				auto const expected = std::vector<DecodedEvent>{
				    {.tag = 0, .id = 0, .branch = 0, .start = 1, .end = 2},
				    {.tag = 0, .id = 0, .branch = 0, .start = 5, .end = 7},
				    {.tag = 1, .id = 0, .branch = 0, .start = 1, .end = 7},
				};
				ctx.expect(decoded->events == expected, "ignore spans trimmed to non-ignored bytes");
			}
			auto const single_tape = grammar::extract_derivation_tape(*compiled_ig, " 7 ", sha256_bytes(ignored));
			auto const single_decoded = single_tape ? decode_tape(*single_tape) : std::nullopt;
			if (ctx.expect(single_decoded.has_value(), "single item with trailing ws decodes")) {
				ctx.expect_eq(single_decoded->flags, grammar::tape_flag_unambiguous);
				auto const expected_single = std::vector<DecodedEvent>{
				    {.tag = 0, .id = 0, .branch = 0, .start = 1, .end = 2},
				    {.tag = 1, .id = 0, .branch = 0, .start = 1, .end = 2},
				};
				ctx.expect(single_decoded->events == expected_single, "single item trimmed span");
			}
		}

		// Lexer rollback preserves exact byte offsets in the tape.
		auto const rollback_lark = std::string_view{
		    "start: (FLOAT | NUM | DOT | IDENT)+\n"
		    "NUM: /[0-9]+/\n"
		    "FLOAT: /[0-9]+\\.[0-9]+/\n"
		    "DOT: /\\./\n"
		    "IDENT: /[a-z]+/\n"};
		auto const compiled_rb = grammar::compile_lark(rollback_lark);
		if (ctx.expect(compiled_rb.has_value(), "rollback grammar compiles")) {
			auto const tape = grammar::extract_derivation_tape(*compiled_rb, "12.foo", sha256_bytes(rollback_lark));
			auto const decoded = tape ? decode_tape(*tape) : std::nullopt;
			if (ctx.expect(decoded.has_value(), "rollback tape decodes")) {
				ctx.expect_eq(decoded->flags, grammar::tape_flag_unambiguous);
				auto const expected = std::vector<DecodedEvent>{
				    {.tag = 0, .id = 0, .branch = 0, .start = 0, .end = 2},
				    {.tag = 0, .id = 2, .branch = 0, .start = 2, .end = 3},
				    {.tag = 0, .id = 3, .branch = 0, .start = 3, .end = 6},
				    {.tag = 1, .id = 0, .branch = 0, .start = 0, .end = 6},
				};
				ctx.expect(decoded->events == expected, "rollback byte offsets exact");
			}
		}

		// Nullable named terminal emits TOK for both empty and non-empty matches.
		auto const nullable_lark = std::string_view{"start: OPT \"x\"\nOPT: /[a-z]*/\n%ignore \" \"\n"};
		auto const compiled_nu = grammar::compile_lark(nullable_lark);
		if (ctx.expect(compiled_nu.has_value(), "nullable terminal compiles")) {
			auto const empty_tape = grammar::extract_derivation_tape(*compiled_nu, " x ", sha256_bytes(nullable_lark));
			auto const empty_dec = empty_tape ? decode_tape(*empty_tape) : std::nullopt;
			if (ctx.expect(empty_dec.has_value(), "empty nullable terminal decodes")) {
				ctx.expect_eq(empty_dec->flags, grammar::tape_flag_unambiguous);
				auto const expected_empty = std::vector<DecodedEvent>{
				    {.tag = 0, .id = 0, .branch = 0, .start = 1, .end = 1},
				    {.tag = 1, .id = 0, .branch = 0, .start = 1, .end = 2},
				};
				ctx.expect(empty_dec->events == expected_empty, "empty nullable terminal span");
			}
			auto const non_empty_tape = grammar::extract_derivation_tape(*compiled_nu, " hi x ", sha256_bytes(nullable_lark));
			auto const non_empty_dec = non_empty_tape ? decode_tape(*non_empty_tape) : std::nullopt;
			if (ctx.expect(non_empty_dec.has_value(), "non-empty nullable terminal decodes")) {
				ctx.expect_eq(non_empty_dec->flags, grammar::tape_flag_unambiguous);
				auto const expected_non_empty = std::vector<DecodedEvent>{
				    {.tag = 0, .id = 0, .branch = 0, .start = 1, .end = 3},
				    {.tag = 1, .id = 0, .branch = 0, .start = 1, .end = 5},
				};
				ctx.expect(non_empty_dec->events == expected_non_empty, "non-empty nullable terminal trimmed span");
			}
		}
	});
	suite.add("derivation_tape_ambiguous_stops_early", [&](t::Context& ctx) {
		auto const check_ambiguous = [&](std::string_view lark_text, std::string_view input, std::string_view label) {
			auto const compiled = grammar::compile_lark(lark_text);
			if (!ctx.expect(compiled.has_value(), label)) {
				return;
			}
			auto const digest = sha256_bytes(lark_text);
			auto const tape = grammar::extract_derivation_tape(*compiled, input, digest);
			if (!ctx.expect(tape.has_value(), label)) {
				return;
			}
			ctx.expect_eq(tape->size(), grammar::tape_header_bytes);
			auto const decoded = decode_tape(*tape);
			if (ctx.expect(decoded.has_value(), label)) {
				ctx.expect_eq(decoded->flags, std::uint32_t{0});
				ctx.expect(decoded->events.empty(), label);
				ctx.expect(decoded->sha256 == digest, label);
			}
		};
		check_ambiguous("start: expr\nexpr: expr \"+\" expr | NUM\nNUM: /[0-9]+/\n", "1+2+3", "ambiguous infix");
		check_ambiguous("start: a | b\na: \"x\"\nb: \"x\"\n", "x", "ambiguous duplicate branches");
		check_ambiguous("start: a\na: a | \"x\"\n", "x", "ambiguous unit cycle");
		check_ambiguous("start: \"a\" start | \"a\" \"a\" start | \"a\"\n", "aaa", "ambiguous right recursion");
	});
	suite.add("base64_encode_rfc4648_vectors", [](t::Context& ctx) {
		auto const enc = [](std::string_view text) {
			auto raw = std::vector<std::uint8_t>{};
			raw.reserve(text.size());
			for (auto const c : text) {
				raw.push_back(std::bit_cast<std::uint8_t>(c));
			}
			return grammar::base64_encode(raw);
		};
		ctx.expect_eq(enc(""), std::string{""});
		ctx.expect_eq(enc("f"), std::string{"Zg=="});
		ctx.expect_eq(enc("fo"), std::string{"Zm8="});
		ctx.expect_eq(enc("foo"), std::string{"Zm9v"});
		ctx.expect_eq(enc("foob"), std::string{"Zm9vYg=="});
		ctx.expect_eq(enc("fooba"), std::string{"Zm9vYmE="});
		ctx.expect_eq(enc("foobar"), std::string{"Zm9vYmFy"});
	});
	return suite.run(argc, argv);
}
