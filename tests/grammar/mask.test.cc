// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.regex;
import engine.testing;

namespace {

namespace grammar = engine::grammar;
namespace regex = engine::regex;

/**
 * Pieces random tokens are made of: single bytes the grammars care about, whole and split multi-byte characters,
 * markers and their parts, and words; tokens join one to three of them, so a token may span lexemes, characters
 * and markers the way real tokens do.
 */
inline constexpr auto pieces = std::to_array<std::string_view>({
    "a",
    "b",
    "c",
    "x",
    "0",
    "1",
    "7",
    "-",
    ".",
    "e",
    " ",
    "\n",
    "\t",
    "\"",
    "\\",
    "{",
    "}",
    "[",
    "]",
    ":",
    ",",
    "<",
    ">",
    "/",
    "=",
    "é",
    "\xc3",
    "\xa9",
    "😀",
    "\xf0\x9f",
    "\x98\x80",
    "true",
    "false",
    "null",
    "<tool_call>",
    "</tool_call>",
    "<tool_",
    "call>",
    "</think>",
    "<parameter=",
    "</parameter>",
    "</function>",
    "<function=",
    "\n<",
    "abc",
    "name",
    "id",
    "12",
    "3.5",
    "\"a\"",
    ": ",
    ", ",
    "<|im_end|>",
});

struct Sample {
	grammar::Vocabulary vocabulary;
	/** Every token's bytes, by id; the end token last. */
	std::vector<std::string> bytes;
	grammar::Token end;
	grammar::Layout layout;
	/** Each token's row bit: a permutation, so the two layouts differ. */
	std::vector<std::uint32_t> rows;
};

/** Every single byte, then random joins of pieces, then one end token; rows are a random permutation of ids. */
[[nodiscard]] auto sample_vocabulary(std::uint64_t seed, std::size_t joined) -> Sample {
	auto random = engine::testing::generator(seed);
	auto bytes = std::vector<std::string>{};
	for (auto byte = 0U; byte < 256U; ++byte) {
		bytes.emplace_back(1, static_cast<char>(static_cast<std::uint8_t>(byte)));
	}
	auto const pick = [&random](std::size_t count) {
		return std::uniform_int_distribution<std::size_t>{0, count - 1}(random);
	};
	while (bytes.size() < 256 + joined) {
		auto token = std::string{};
		for (auto count = pick(3) + 1; count > 0; --count) {
			token.append(pieces.at(pick(pieces.size())));
		}
		if (!std::ranges::contains(bytes, token)) {
			bytes.push_back(token);
		}
	}
	auto const end = static_cast<grammar::Token>(bytes.size());
	auto const layout = grammar::Layout{.tokens = bytes.size() + 1, .rows = bytes.size() + 1};
	auto rows = std::vector<std::uint32_t>(layout.rows);
	std::ranges::iota(rows, 0U);
	std::ranges::shuffle(rows, random);
	auto tokens = std::vector<grammar::TokenBytes>{};
	for (auto const [id, text] : std::views::enumerate(bytes)) {
		auto const token = static_cast<grammar::Token>(id);
		tokens.push_back(grammar::TokenBytes{.token = token, .bytes = text, .row = rows[token]});
	}
	auto const ends = std::array{grammar::EndToken{.token = end, .row = rows[end]}};
	return Sample{.vocabulary = grammar::Vocabulary::make(tokens, ends, layout),
	              .bytes = std::move(bytes),
	              .end = end,
	              .layout = layout,
	              .rows = std::move(rows)};
}

/**
 * The mask's oracle is the matcher's own byte-by-byte advance: a token is in the mask exactly when committing it
 * succeeds, and the end token exactly when the output may end. Checked at every position of random walks, in both
 * layouts; the walk also never reaches a position with nothing allowed before it ends.
 */
[[nodiscard]] auto masks_match_advance(grammar::Grammar const& compiled, Sample const& sample, std::uint64_t seed, std::size_t walks,
                                       std::size_t steps, std::span<std::string_view const> prefixes) -> bool {
	auto random = engine::testing::generator(seed);
	for (auto walk = std::size_t{0}; walk < walks; ++walk) {
		auto matcher = grammar::Matcher::make(compiled, sample.layout);
		// Each walk starts from one of the prefixes, written byte by byte, so walks reach deep into the grammar.
		auto const prefix = prefixes.empty() ? std::string_view{} : prefixes[walk % prefixes.size()];
		for (auto const letter : prefix) {
			if (!matcher.advance(sample.vocabulary, std::bit_cast<std::uint8_t>(letter))) {
				std::println("  prefix refused: {:?}", prefix);
				return false;
			}
		}
		for (auto step = std::size_t{0}; step < steps && !matcher.ended(); ++step) {
			auto const mask = matcher.mask(sample.vocabulary);
			if (!mask) {
				std::println("  mask failed: {}", std::to_underlying(mask.error().fault));
				return false;
			}
			auto const tokens = std::vector<std::uint64_t>{mask->tokens.begin(), mask->tokens.end()};
			auto const rows = std::vector<std::uint64_t>{mask->rows.begin(), mask->rows.end()};
			auto const allows = [&tokens](grammar::Token token) {
				return ((tokens[token / 64] >> (token % 64U)) & 1U) != 0;
			};
			auto const allows_row = [&rows](std::uint32_t row) {
				return ((rows[row / 64] >> (row % 64U)) & 1U) != 0;
			};
			auto allowed = std::vector<grammar::Token>{};
			for (auto token = grammar::Token{0}; token <= sample.end; ++token) {
				auto const committed = matcher.advance(sample.vocabulary, token);
				if (committed) {
					matcher.rollback(1);
					allowed.push_back(token);
				}
				if (allows(token) != committed.has_value() || allows_row(sample.rows[token]) != committed.has_value()) {
					auto const text = token == sample.end ? std::string{"<end>"} : sample.bytes[token];
					std::println("  walk {} step {}: token {:?} mask {} row {} advance {}", walk, step, text, allows(token),
					             allows_row(sample.rows[token]), committed.has_value());
					return false;
				}
			}
			if (allowed.empty()) {
				std::println("  walk {} step {}: nothing allowed", walk, step);
				return false;
			}
			auto const chosen = allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)];
			if (!matcher.advance(sample.vocabulary, chosen)) {
				return false;
			}
		}
	}
	return true;
}

/** Rolling back k tokens restores the exact mask and acceptance of k tokens before. */
[[nodiscard]] auto rollback_restores(grammar::Grammar const& compiled, Sample const& sample, std::uint64_t seed) -> bool {
	auto random = engine::testing::generator(seed);
	auto matcher = grammar::Matcher::make(compiled, sample.layout);
	auto const snapshot = [&] {
		auto const mask = matcher.mask(sample.vocabulary);
		auto words = std::vector<std::uint64_t>{mask->tokens.begin(), mask->tokens.end()};
		words.insert(words.end(), mask->rows.begin(), mask->rows.end());
		words.push_back(matcher.accepting() ? 1 : 0);
		return words;
	};
	auto history = std::vector<std::vector<std::uint64_t>>{snapshot()};
	for (auto step = 0; step < 200; ++step) {
		auto const back = std::uniform_int_distribution<std::size_t>{0, std::min<std::size_t>(5, matcher.committed())}(random);
		if (back > 0 && std::uniform_int_distribution<int>{0, 2}(random) == 0) {
			matcher.rollback(back);
			history.resize(history.size() - back);
			if (snapshot() != history.back()) {
				std::println("  rollback of {} at step {} differs", back, step);
				return false;
			}
			continue;
		}
		auto const mask = matcher.mask(sample.vocabulary);
		auto allowed = std::vector<grammar::Token>{};
		for (auto token = grammar::Token{0}; token < sample.end; ++token) {
			if (mask->allows(token)) {
				allowed.push_back(token);
			}
		}
		if (allowed.empty()) {
			break;
		}
		std::ignore =
		    matcher.advance(sample.vocabulary, allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)]);
		history.push_back(snapshot());
	}
	return true;
}

/**
 * A grammar's masks are the prefix language of an independent oracle: a regex compiled to its own automaton, apart
 * from any grammar. From `prefix`, written byte by byte, a token is allowed exactly when the text with its bytes still
 * leads to a live oracle state, and the end exactly when the oracle accepts.
 */
[[nodiscard]] auto masks_match_regex(grammar::Grammar compiled, std::string_view oracle, std::string_view prefix, Sample const& sample,
                                     std::uint64_t seed, int steps) -> bool {
	auto store = regex::Store{std::size_t{1} << 22U};
	auto const automaton = *regex::Automaton::build(store, *regex::parse(store, oracle, regex::Matching::Whole), 200000);
	auto random = engine::testing::generator(seed);
	auto matcher = grammar::Matcher::make(std::move(compiled), sample.layout);
	auto text = std::string{prefix};
	for (auto const letter : prefix) {
		if (!matcher.advance(sample.vocabulary, std::bit_cast<std::uint8_t>(letter))) {
			std::println("  prefix refused: {:?}", prefix);
			return false;
		}
	}
	for (auto step = 0; step < steps && !matcher.ended(); ++step) {
		auto const mask = matcher.mask(sample.vocabulary);
		auto state = automaton.start();
		for (auto const letter : text) {
			state = automaton.step(state, std::bit_cast<std::uint8_t>(letter));
		}
		auto allowed = std::vector<grammar::Token>{};
		for (auto token = grammar::Token{0}; token < sample.end; ++token) {
			auto next = state;
			for (auto const letter : sample.bytes[token]) {
				next = automaton.step(next, std::bit_cast<std::uint8_t>(letter));
			}
			if (mask->allows(token) != (next != regex::dead)) {
				std::println("  {:?} after {:?}: token {:?}", oracle, text.size() > 80 ? text.substr(text.size() - 80) : text,
				             sample.bytes[token]);
				return false;
			}
			if (next != regex::dead) {
				allowed.push_back(token);
			}
		}
		if (mask->allows(sample.end) != automaton.accepting(state)) {
			std::println("  {:?}: end after {} bytes", oracle, text.size());
			return false;
		}
		if (allowed.empty()) {
			break;
		}
		auto const chosen = allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)];
		text.append(sample.bytes[chosen]);
		std::ignore = matcher.advance(sample.vocabulary, chosen);
	}
	return true;
}

/** For a regular expression the prefix language's oracle is the expression's own automaton, built apart. */
[[nodiscard]] auto regex_masks_match_prefixes(std::string_view pattern, Sample const& sample, std::uint64_t seed) -> bool {
	auto compiled = grammar::compile_regex(pattern);
	return compiled && masks_match_regex(std::move(*compiled), pattern, "", sample, seed, 40);
}

/**
 * Counted strings against the same strings with the bound written into the oracle's expression: a JSON string of
 * `min` to `max` characters, escapes counting one, written after `prefix`.
 */
[[nodiscard]] auto counted_masks_match(std::uint32_t min, std::uint32_t max, std::string_view prefix, Sample const& sample,
                                       std::uint64_t seed) -> bool {
	auto const schema = max == std::numeric_limits<std::uint32_t>::max()
	                        ? std::format(R"({{"type": "string", "minLength": {}}})", min)
	                        : std::format(R"({{"type": "string", "minLength": {}, "maxLength": {}}})", min, max);
	auto compiled = grammar::compile_schema(schema);
	if (!compiled) {
		std::println("  refused {}", schema);
		return false;
	}
	auto const bound = max == std::numeric_limits<std::uint32_t>::max() ? std::format("{{{},}}", min) : std::format("{{{},{}}}", min, max);
	auto const oracle = std::format(R"("(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u00[01][0-9a-fA-F]){}")", bound);
	return masks_match_regex(std::move(*compiled), oracle, prefix, sample, seed, 30);
}

[[nodiscard]] auto lark(std::string_view text) -> grammar::Grammar {
	auto compiled = grammar::compile_lark(text);
	engine::core::invariant(compiled.has_value());
	return std::move(*compiled);
}

[[nodiscard]] auto output(grammar::OutputRequest const& request) -> grammar::Grammar {
	auto compiled = grammar::compile(request);
	if (!compiled) {
		std::println("  refused {} at {}", std::to_underlying(compiled.error().refusal), compiled.error().at);
	}
	engine::core::invariant(compiled.has_value() && compiled->has_value());
	return std::move(compiled.value()).value();
}

[[nodiscard]] auto byte_vocab() -> grammar::Vocabulary {
	auto tokens = std::vector<grammar::TokenBytes>{};
	for (auto byte = 0U; byte < 256U; ++byte) {
		tokens.push_back(
		    grammar::TokenBytes{.token = byte, .bytes = std::string(1, static_cast<char>(static_cast<std::uint8_t>(byte))), .row = byte});
	}
	auto const ends = std::array{grammar::EndToken{.token = 256, .row = 256}};
	return grammar::Vocabulary::make(tokens, ends, grammar::Layout{.tokens = 257, .rows = 257});
}

[[nodiscard]] auto bytes_of_tokens(std::span<grammar::Token const> tokens) -> std::string {
	auto out = std::string{};
	for (auto const token : tokens) {
		out.push_back(static_cast<char>(token));
	}
	return out;
}

/**
 * Grammar Jump-Forward: deterministic literal prefixes (`{"name":"`, schema property keys, `const` strings) jump
 * forward in one shot, stop cleanly at branching (`popcount > 1`) or accepting states, honor `max_tokens`, and leave
 * the matcher's committed state and fresh mask completely untouched (rollback-safe).
 */
[[nodiscard]] auto forced_chain_jumps_forward_and_stays_rollback_safe() -> bool {
	auto const vocab = byte_vocab();
	auto const layout = vocab.layout();

	// 1. Strict JSON pattern: deterministic `{"name":"` jumps all 9 tokens in one shot, stopping at `[a-z]+`.
	auto const pattern = grammar::compile_regex(R"(\{"name":"[a-z]+"\})");
	if (!pattern) {
		return false;
	}
	auto matcher = grammar::Matcher::make(*pattern, layout);
	auto const before_mask = matcher.mask(vocab);
	if (!before_mask) {
		return false;
	}
	auto const before_tokens = std::vector<std::uint64_t>{before_mask->tokens.begin(), before_mask->tokens.end()};
	auto const chain = matcher.forced_chain(vocab, 32);
	if (!chain || bytes_of_tokens(*chain) != R"({"name":")" || matcher.committed() != 0) {
		return false;
	}
	// Cached mask is preserved after rollback-safe forced_chain.
	if (!matcher.allows(static_cast<grammar::Token>('{')) || matcher.allows(static_cast<grammar::Token>('x'))) {
		return false;
	}
	// `max_tokens` caps the chain length cleanly.
	auto const capped = matcher.forced_chain(vocab, 4);
	if (!capped || bytes_of_tokens(*capped) != R"({"na)" || matcher.committed() != 0) {
		return false;
	}
	// Committing the chain reaches the branching `[a-z]+` position where forced_chain returns empty.
	for (auto const token : *chain) {
		if (!matcher.advance(vocab, token)) {
			return false;
		}
	}
	auto const at_branch = matcher.forced_chain(vocab, 16);
	if (!at_branch || !at_branch->empty() || matcher.committed() != chain->size()) {
		return false;
	}
	// Rolling back restores exact initial mask.
	matcher.rollback(chain->size());
	auto const after_mask = matcher.mask(vocab);
	if (!after_mask || !std::ranges::equal(after_mask->tokens, before_tokens)) {
		return false;
	}

	// 2. Strict JSON schema: inside property key `{"` -> jumps forward `name"`, and on `const` string jumps `"hello"` and stops at
	// accepting.
	auto const schema = grammar::compile_schema(
	    R"({"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false})");
	auto const constant = grammar::compile_schema(R"({"type":"string","const":"hello"})");
	if (!schema || !constant) {
		return false;
	}
	auto schema_matcher = grammar::Matcher::make(*schema, layout);
	if (!schema_matcher.advance(vocab, static_cast<grammar::Token>('{')) ||
	    !schema_matcher.advance(vocab, static_cast<grammar::Token>('"'))) {
		return false;
	}
	auto const key_jump = schema_matcher.forced_chain(vocab, 16);
	if (!key_jump || bytes_of_tokens(*key_jump) != R"(name")" || schema_matcher.committed() != 2) {
		return false;
	}

	auto const_matcher = grammar::Matcher::make(*constant, layout);
	auto const const_jump = const_matcher.forced_chain(vocab, 32);
	if (!const_jump || bytes_of_tokens(*const_jump) != R"("hello")" || const_matcher.committed() != 0) {
		return false;
	}
	for (auto const token : *const_jump) {
		if (!const_matcher.advance(vocab, token)) {
			return false;
		}
	}
	// Accepting state stops forced_chain cleanly without consuming end tokens.
	auto const at_accept = const_matcher.forced_chain(vocab, 8);
	return const_matcher.accepting() && at_accept && at_accept->empty();
}

/** Draft masking: `Matcher::allows(token)` and `Matcher::rows_u32()` match `MaskView` bit-for-bit at every step. */
[[nodiscard]] auto draft_masking_matches_mask_view(grammar::Grammar const& compiled, Sample const& sample, std::uint64_t seed) -> bool {
	auto random = engine::testing::generator(seed);
	auto matcher = grammar::Matcher::make(compiled, sample.layout);
	for (auto step = 0; step < 30 && !matcher.ended(); ++step) {
		auto const view = matcher.mask(sample.vocabulary);
		if (!view) {
			return false;
		}
		auto const u32 = matcher.rows_u32();
		if (u32.size() != view->rows.size() * 2) {
			return false;
		}
		auto allowed = std::vector<grammar::Token>{};
		for (auto token = grammar::Token{0}; token <= sample.end; ++token) {
			auto const expected = view->allows(token);
			auto const row = sample.rows[token];
			auto const u32_bit = ((u32[row / 32] >> (row % 32U)) & 1U) != 0;
			if (matcher.allows(token) != expected || u32_bit != expected) {
				return false;
			}
			if (expected && token != sample.end) {
				allowed.push_back(token);
			}
		}
		// Out-of-range tokens are cleanly refused as false.
		if (matcher.allows(static_cast<grammar::Token>(sample.layout.tokens + 100))) {
			return false;
		}
		if (allowed.empty()) {
			break;
		}
		if (!matcher.advance(sample.vocabulary, allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)])) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] auto weather() -> grammar::OutputRequest {
	return grammar::OutputRequest{
	    .reasoning = grammar::Reasoning::Thinking,
	    .tools =
	        {grammar::FunctionTool{
	             .name = "get_weather",
	             .parameters =
	                 R"({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 14}, "units": {"enum": ["c", "f"]}}, "required": ["city"], "additionalProperties": false})"},
			 grammar::CustomTool{.name = "calc",
			                     .input = grammar::LarkInput{.definition = "start: expr\nexpr: NUM | expr \"+\" NUM\nNUM: /[0-9]+/\n"}}},
	    .tool_choice = grammar::Calls::Auto,
	    .parallel = grammar::Parallel::Many,
	    .format = grammar::PlainText{},
	};
}

inline constexpr auto json_schema = std::string_view{
    R"({"type": "object", "properties": {"a": {"type": "string", "maxLength": 4}, "b": {"type": "array", "items": {"type": "number"}}, "c": {"anyOf": [{"type": "null"}, {"type": "boolean"}]}}, "required": ["a"], "additionalProperties": false})"};
inline constexpr auto strings_schema =
    std::string_view{R"({"type": "array", "items": {"type": "string", "minLength": 2, "maxLength": 5}, "maxItems": 3})"};

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto small_cache = std::optional<Sample>{};
	auto other_cache = std::optional<Sample>{};
	auto const get_small = [&] -> Sample const& {
		if (!small_cache) {
			small_cache.emplace(sample_vocabulary(11, 300));
		}
		return *small_cache;
	};
	auto const get_other = [&] -> Sample const& {
		if (!other_cache) {
			other_cache.emplace(sample_vocabulary(12, 600));
		}
		return *other_cache;
	};
	auto const none = std::vector<std::string_view>{};
	auto const json_prefixes = std::vector<std::string_view>{"", R"({"a": "x)", R"({"a": "xy", "b": [1, 2.)", R"({"a": "", "c": )"};
	auto const call_prefixes = std::vector<std::string_view>{
	    "",
	    "hmm</think>",
	    "hmm</think>\n\nok<tool_call>\n<function=get_weather>\n<parameter=city>\nPa",
	    "a</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n1",
	    "a</think><tool_call>\n<function=calc>\n<parameter=input>\n12+3",
	    "a</think><tool_call>\n<function=calc>\n<parameter=input>\n12+3\n</parameter>\n</function>\n</tool_call>",
	    "a</think><tool_call>\n<function=get_weather>\n<parameter=city>\nP\n</parameter>\n<parameter=units>\n",
	};
	auto const custom_prefixes = std::vector<std::string_view>{"", "<tool_call>\n<function=calc>\n<parameter=input>\nabc",
	                                                           "<tool_call>\n<function=calc>\n<parameter=input>\nabc\n</para"};
	auto const content_prefixes =
	    std::vector<std::string_view>{"", R"({"a": "x")", "{\"a\": \"x\"}\n<tool_call>\n<function=get_weather>\n<parameter=city>\nx"};
	auto const custom = grammar::OutputRequest{
	    .reasoning = grammar::Reasoning::Direct,
	    .tools = {grammar::CustomTool{.name = "calc", .input = grammar::LarkInput{.definition = "start: TEXT\nTEXT: /(.|\\n)+/\n"}}},
	    .tool_choice = grammar::ForcedTool{.name = "calc"},
	    .parallel = grammar::Parallel::One,
	    .format = grammar::PlainText{}};
	auto const content = grammar::OutputRequest{.reasoning = grammar::Reasoning::Direct,
	                                            .tools = weather().tools,
	                                            .tool_choice = grammar::Calls::Required,
	                                            .parallel = grammar::Parallel::Many,
	                                            .format = grammar::JsonSchema{.schema = std::string{json_schema}}};
	auto const string_prefixes =
	    std::vector<std::string_view>{"", R"(["ab)", R"(["abcd)", R"(["abcde)", R"(["a\n)", R"(["a\u001)", "[\"é😀é", R"(["ab", "x)"};
	auto const counted_tool = grammar::OutputRequest{
	    .reasoning = grammar::Reasoning::Direct,
	    .tools = {grammar::FunctionTool{
	        .name = "f",
	        .parameters =
	            R"({"type": "object", "properties": {"s": {"type": "string", "minLength": 2, "maxLength": 4}, "n": {"type": ["string", "null"], "maxLength": 3}}, "required": ["s"], "additionalProperties": false})"}},
	    .tool_choice = grammar::ForcedTool{.name = "f"},
	    .parallel = grammar::Parallel::One,
	    .format = grammar::PlainText{}};
	auto const counted_prefixes = std::vector<std::string_view>{
	    "<tool_call>\n<function=f>\n<parameter=s>\n",
	    "<tool_call>\n<function=f>\n<parameter=s>\na",
	    "<tool_call>\n<function=f>\n<parameter=s>\nabc",
	    "<tool_call>\n<function=f>\n<parameter=s>\nabcd",
	    "<tool_call>\n<function=f>\n<parameter=s>\nabcd\n</par",
	    "<tool_call>\n<function=f>\n<parameter=s>\nab\n<",
	    "<tool_call>\n<function=f>\n<parameter=s>\né😀",
	    "<tool_call>\n<function=f>\n<parameter=s>\nab\n</parameter>\n<parameter=n>\nnu",
	};
	auto const long_prefix = "\"" + std::string(545, 'a');
	auto const across_prefix = "\"" + std::string(507, 'a');

	auto suite = t::Suite{"grammar.mask"};
	suite.add("masks_match_advance_lark_ignore_seed_1", [&](t::Context& ctx) {
		ctx.expect(masks_match_advance(lark("start: item (\",\" item)*\nitem: WORD | \"<\" WORD \">\"\nWORD: /[a-zé😀]+/\n%ignore /[ \\n]+/\n"),
		                               get_small(), 1, 8, 40, none),
		           "lark with ignore");
	});
	suite.add("masks_match_advance_lazy_lexemes_seed_2", [&](t::Context& ctx) {
		ctx.expect(masks_match_advance(lark("start: head \"=\" /[0-9]+/ tail\nhead[lazy]: /(.|\\n)*<function/\ntail: /[^<]*/\n"),
		                               get_small(), 2, 8, 40, none),
		           "lazy lexemes");
	});
	suite.add("masks_match_advance_json_schema_seed_3", [&](t::Context& ctx) {
		auto const schema = grammar::compile_schema(json_schema);
		if (ctx.expect(schema.has_value(), "schema compiles")) {
			ctx.expect(masks_match_advance(*schema, get_other(), 3, 8, 60, json_prefixes), "JSON schema masks");
		}
	});
	suite.add("masks_match_advance_composed_tools_seed_4", [&](t::Context& ctx) {
		ctx.expect(masks_match_advance(output(weather()), get_other(), 4, 14, 50, call_prefixes), "composed output with tools");
	});
	suite.add("masks_match_advance_custom_lark_tool_seed_5", [&](t::Context& ctx) {
		ctx.expect(masks_match_advance(output(custom), get_small(), 5, 9, 50, custom_prefixes), "custom lark tool");
	});
	suite.add("masks_match_advance_json_and_required_calls_seed_6", [&](t::Context& ctx) {
		ctx.expect(masks_match_advance(output(content), get_other(), 6, 9, 50, content_prefixes), "JSON content + required calls");
	});
	suite.add("rollback_restores_masks_tools_seed_7", [&](t::Context& ctx) {
		ctx.expect(rollback_restores(output(weather()), get_other(), 7), "rollback restores tools masks");
	});
	suite.add("rollback_restores_masks_json_seed_8", [&](t::Context& ctx) {
		auto const schema = grammar::compile_schema(json_schema);
		if (ctx.expect(schema.has_value(), "schema compiles")) {
			ctx.expect(rollback_restores(*schema, get_small(), 8), "rollback restores JSON masks");
		}
	});
	suite.add("regex_masks_match_prefixes", [&](t::Context& ctx) {
		ctx.expect(regex_masks_match_prefixes("[0-9]{4}-[0-9]{2}-[0-9]{2}", get_small(), 9), "dates prefix language");
		ctx.expect(regex_masks_match_prefixes("(?s:.*)", get_other(), 10), "free text prefix language");
		ctx.expect(regex_masks_match_prefixes("(?:abc|a(?:é|😀)+|[0-9]+\\.[0-9]+)\\n?", get_other(), 11),
		           "alternatives and unicode prefix language");
	});
	suite.add("counted_strings_masks_match_advance_seed_12", [&](t::Context& ctx) {
		auto const strings = grammar::compile_schema(strings_schema);
		if (ctx.expect(strings.has_value(), "strings schema compiles")) {
			ctx.expect(masks_match_advance(*strings, get_other(), 12, 16, 40, string_prefixes), "counted strings masks");
		}
	});
	suite.add("counted_arguments_masks_match_advance_seed_13", [&](t::Context& ctx) {
		ctx.expect(masks_match_advance(output(counted_tool), get_other(), 13, 16, 40, counted_prefixes), "counted arguments masks");
	});
	suite.add("counted_strings_prefix_language", [&](t::Context& ctx) {
		ctx.expect(counted_masks_match(2, 5, "", get_other(), 14), "counted 2..5");
		ctx.expect(counted_masks_match(2, 5, R"("ab\tc)", get_small(), 15), "counted at bound");
		ctx.expect(counted_masks_match(3, std::numeric_limits<std::uint32_t>::max(), "", get_other(), 16), "counted no maximum");
		ctx.expect(counted_masks_match(550, 600, long_prefix, get_other(), 17), "counted past horizon");
		ctx.expect(counted_masks_match(500, 520, across_prefix, get_other(), 18), "counted across horizon");
	});
	suite.add("rollback_restores_counted_strings_seed_19", [&](t::Context& ctx) {
		auto const strings = grammar::compile_schema(strings_schema);
		if (ctx.expect(strings.has_value(), "strings schema compiles")) {
			ctx.expect(rollback_restores(*strings, get_other(), 19), "rollback in counted strings");
		}
	});
	suite.add("forced_chain_jump_forward", [](t::Context& ctx) {
		ctx.expect(forced_chain_jumps_forward_and_stays_rollback_safe(), "forced_chain jump-forward and rollback");
	});
	suite.add("draft_masking_matches_mask_view_seed_20", [&](t::Context& ctx) {
		auto const schema = grammar::compile_schema(json_schema);
		if (ctx.expect(schema.has_value(), "schema compiles")) {
			ctx.expect(draft_masking_matches_mask_view(*schema, get_other(), 20), "draft masking matches MaskView");
		}
	});
	suite.add("masks_match_advance_lexer_rollback_seed_21", [&](t::Context& ctx) {
		auto const rollback_grammar = lark("start: (FLOAT | NUM | DOT | IDENT)+\n"
		                                   "NUM: /[0-9]+/\n"
		                                   "FLOAT: /[0-9]+\\.[0-9]+/\n"
		                                   "DOT: /\\./\n"
		                                   "IDENT: /[a-z]+/\n");
		auto const rollback_prefixes = std::vector<std::string_view>{"", "12", "12.", "12.a", "12.3", "12.abc."};
		ctx.expect(masks_match_advance(rollback_grammar, get_other(), 21, 12, 40, rollback_prefixes),
		           "bounded lexer rollback masks match advance");
		ctx.expect(rollback_restores(rollback_grammar, get_small(), 22), "rollback restores lexer-rollback masks");
	});
	suite.add("masks_match_advance_leo_right_recursion_seed_23", [&](t::Context& ctx) {
		auto const leo_grammar = lark("start: \"a\" start | \"a\"\n");
		auto const leo_prefixes = std::vector<std::string_view>{"", "a", "aaaa", "aaaaaaaaaa"};
		ctx.expect(masks_match_advance(leo_grammar, get_small(), 23, 8, 40, leo_prefixes),
		           "Leo right-recursion masks match advance");
		ctx.expect(rollback_restores(leo_grammar, get_small(), 24), "rollback restores Leo masks");
	});
	return suite.run(argc, argv);
}
