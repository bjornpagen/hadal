// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.regex;
import engine.testing;

namespace {

namespace core = engine::core;
namespace grammar = engine::grammar;
namespace regex = engine::regex;
namespace support = engine::grammar_support;
namespace t = engine::testing;

inline constexpr auto pieces = std::to_array<std::string_view>({
    "a", "b", "c", "x", "0", "1", "7", "-", ".", "e", " ", "\n", "\t", "\"", "\\", "{", "}", "[", "]", ":", ",", "<", ">", "/", "=",
    "é", "\xc3", "\xa9", "😀", "\xf0\x9f", "\x98\x80", "true", "false", "null", "<tool_call>", "</tool_call>", "<tool_", "call>",
    "</think>", "<parameter=", "</parameter>", "</function>", "<function=", "\n<", "abc", "name", "id", "12", "3.5", "\"a\"", ": ",
    ", ", "<|im_end|>",
});

struct Sample {
	grammar::Vocabulary vocabulary;
	std::vector<std::string> bytes;
	grammar::Token end;
	grammar::Layout layout;
	std::vector<std::uint32_t> rows;
};

[[nodiscard]] auto sample_vocabulary(std::uint64_t seed, std::size_t joined) -> Sample {
	auto random = t::generator(seed);
	auto bytes = std::vector<std::string>{};
	for (auto byte = 0U; byte < 256U; ++byte) { bytes.emplace_back(1, std::bit_cast<char>(static_cast<std::uint8_t>(byte))); }
	auto const pick = [&random](std::size_t count) { return std::uniform_int_distribution<std::size_t>{0, count - 1}(random); };
	while (bytes.size() < 256 + joined) {
		auto token = std::string{};
		for (auto count = pick(3) + 1; count > 0; --count) { token.append(pieces.at(pick(pieces.size()))); }
		if (!std::ranges::contains(bytes, token)) { bytes.push_back(std::move(token)); }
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
	return Sample{.vocabulary = grammar::Vocabulary::make(tokens, std::array{grammar::EndToken{.token = end, .row = rows[end]}}, layout),
	              .bytes = std::move(bytes),
	              .end = end,
	              .layout = layout,
	              .rows = std::move(rows)};
}

[[nodiscard]] auto advance_bytes(grammar::Matcher& matcher, grammar::Vocabulary const& vocab, std::string_view text) -> bool {
	for (auto const letter : text) {
		if (!matcher.advance(vocab, std::bit_cast<std::uint8_t>(letter))) {
			std::println("  prefix refused: {:?}", text);
			return false;
		}
	}
	return true;
}

/** A token is in the mask (and its row bit) iff committing it succeeds, and end iff accepting. */
[[nodiscard]] auto masks_match_advance(grammar::Grammar const& compiled, Sample const& sample, std::uint64_t seed, std::size_t walks,
                                       std::size_t steps, std::span<std::string_view const> prefixes) -> bool {
	auto random = t::generator(seed);
	for (auto walk = std::size_t{0}; walk < walks; ++walk) {
		auto matcher = grammar::Matcher::make(compiled, sample.layout);
		auto const prefix = prefixes.empty() ? std::string_view{} : prefixes[walk % prefixes.size()];
		if (!advance_bytes(matcher, sample.vocabulary, prefix)) { return false; }
		for (auto step = std::size_t{0}; step < steps && !matcher.ended(); ++step) {
			auto const mask = matcher.mask(sample.vocabulary);
			if (!mask) { std::println("  mask failed: {}", std::to_underlying(mask.error().fault)); return false; }
			auto const tokens = std::vector<std::uint32_t>{mask->tokens.begin(), mask->tokens.end()};
			auto const rows = std::vector<std::uint32_t>{mask->rows_u32.begin(), mask->rows_u32.end()};
			auto const bit = [](std::span<std::uint32_t const> words, std::uint32_t id) { return ((words[id / 32] >> (id % 32U)) & 1U) != 0; };
			auto allowed = std::vector<grammar::Token>{};
			for (auto token = grammar::Token{0}; token <= sample.end; ++token) {
				auto const committed = matcher.advance(sample.vocabulary, token);
				if (committed) { matcher.rollback(1); allowed.push_back(token); }
				if (bit(tokens, token) != committed.has_value() || bit(rows, sample.rows[token]) != committed.has_value()) {
					auto const text = token == sample.end ? std::string{"<end>"} : sample.bytes[token];
					std::println("  walk {} step {}: token {:?} mask {} row {} advance {}", walk, step, text, bit(tokens, token),
					             bit(rows, sample.rows[token]), committed.has_value());
					return false;
				}
			}
			if (allowed.empty()) { std::println("  walk {} step {}: nothing allowed", walk, step); return false; }
			auto const chosen = allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)];
			if (!matcher.advance(sample.vocabulary, chosen)) { return false; }
		}
	}
	return true;
}

[[nodiscard]] auto rollback_restores(grammar::Grammar const& compiled, Sample const& sample, std::uint64_t seed) -> bool {
	auto random = t::generator(seed);
	auto matcher = grammar::Matcher::make(compiled, sample.layout);
	auto const snapshot = [&] {
		auto const mask = matcher.mask(sample.vocabulary);
		auto words = std::vector<std::uint32_t>{mask->tokens.begin(), mask->tokens.end()};
		words.insert(words.end(), mask->rows_u32.begin(), mask->rows_u32.end());
		words.push_back(matcher.accepting() ? 1 : 0);
		return words;
	};
	auto history = std::vector<std::vector<std::uint32_t>>{snapshot()};
	for (auto step = 0; step < 200; ++step) {
		auto const back = std::uniform_int_distribution<std::size_t>{0, std::min<std::size_t>(5, matcher.committed())}(random);
		if (back > 0 && std::uniform_int_distribution<int>{0, 2}(random) == 0) {
			matcher.rollback(back);
			history.resize(history.size() - back);
			if (snapshot() != history.back()) { std::println("  rollback of {} at step {} differs", back, step); return false; }
			continue;
		}
		auto const mask = matcher.mask(sample.vocabulary);
		auto allowed = std::vector<grammar::Token>{};
		for (auto token = grammar::Token{0}; token < sample.end; ++token) {
			if (mask->allows(token)) { allowed.push_back(token); }
		}
		if (allowed.empty()) { break; }
		std::ignore = matcher.advance(sample.vocabulary, allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)]);
		history.push_back(snapshot());
	}
	return true;
}

/** Masks match the prefix language of an independent regex automaton compiled separately from the grammar. */
[[nodiscard]] auto masks_match_regex(grammar::Grammar compiled, std::string_view oracle, std::string_view prefix, Sample const& sample,
                                     std::uint64_t seed, int steps) -> bool {
	auto store = regex::Store{std::size_t{1} << 22U};
	auto const automaton = *regex::Automaton::build(store, *regex::parse(store, oracle, regex::Matching::Whole), 200000);
	auto random = t::generator(seed);
	auto matcher = grammar::Matcher::make(std::move(compiled), sample.layout);
	auto text = std::string{prefix};
	if (!advance_bytes(matcher, sample.vocabulary, prefix)) { return false; }
	for (auto step = 0; step < steps && !matcher.ended(); ++step) {
		auto const mask = matcher.mask(sample.vocabulary);
		auto state = automaton.start();
		for (auto const letter : text) { state = automaton.step(state, std::bit_cast<std::uint8_t>(letter)); }
		auto allowed = std::vector<grammar::Token>{};
		for (auto token = grammar::Token{0}; token < sample.end; ++token) {
			auto next = state;
			for (auto const letter : sample.bytes[token]) { next = automaton.step(next, std::bit_cast<std::uint8_t>(letter)); }
			if (mask->allows(token) != (next != regex::dead)) {
				std::println("  {:?} after {:?}: token {:?}", oracle, text.size() > 80 ? text.substr(text.size() - 80) : text, sample.bytes[token]);
				return false;
			}
			if (next != regex::dead) { allowed.push_back(token); }
		}
		if (mask->allows(sample.end) != automaton.accepting(state)) { std::println("  {:?}: end after {} bytes", oracle, text.size()); return false; }
		if (allowed.empty()) { break; }
		auto const chosen = allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)];
		text.append(sample.bytes[chosen]);
		std::ignore = matcher.advance(sample.vocabulary, chosen);
	}
	return true;
}

[[nodiscard]] auto regex_masks_match_prefixes(std::string_view pattern, Sample const& sample, std::uint64_t seed) -> bool {
	auto compiled = grammar::compile_regex(pattern);
	return compiled && masks_match_regex(std::move(*compiled), pattern, "", sample, seed, 40);
}

[[nodiscard]] auto counted_masks_match(std::uint32_t min, std::uint32_t max, std::string_view prefix, Sample const& sample,
                                       std::uint64_t seed) -> bool {
	auto const unbounded = max == std::numeric_limits<std::uint32_t>::max();
	auto const schema = unbounded ? std::format(R"({{"type": "string", "minLength": {}}})", min)
	                              : std::format(R"({{"type": "string", "minLength": {}, "maxLength": {}}})", min, max);
	auto compiled = grammar::compile_schema(schema);
	if (!compiled) { std::println("  refused {}", schema); return false; }
	auto const bound = unbounded ? std::format("{{{},}}", min) : std::format("{{{},{}}}", min, max);
	auto const oracle = std::format(R"("(?:[^"\\\x00-\x1f]|\\["\\/bfnrt]|\\u00[01][0-9a-fA-F]){}")", bound);
	return masks_match_regex(std::move(*compiled), oracle, prefix, sample, seed, 30);
}

[[nodiscard]] auto lark(std::string_view text) -> grammar::Grammar {
	auto compiled = grammar::compile_lark(text);
	core::invariant(compiled.has_value());
	return std::move(*compiled);
}

[[nodiscard]] auto output(grammar::OutputRequest const& request) -> grammar::Grammar {
	auto compiled = grammar::compile(request);
	if (!compiled) { std::println("  refused {} at {}", std::to_underlying(compiled.error().refusal), compiled.error().at); }
	core::invariant(compiled.has_value() && compiled->has_value());
	return std::move(compiled.value()).value();
}

[[nodiscard]] auto bytes_of_tokens(std::span<grammar::Token const> tokens) -> std::string {
	auto out = std::string{};
	for (auto const token : tokens) { out.push_back(static_cast<char>(token)); }
	return out;
}

[[nodiscard]] auto forced_chain_jumps_forward_and_stays_rollback_safe() -> bool {
	auto const vocab = support::byte_vocabulary();
	auto const layout = vocab.layout();
	auto const advance_all = [&vocab](grammar::Matcher& m, std::span<grammar::Token const> toks) {
		return std::ranges::all_of(toks, [&](grammar::Token tok) { return m.advance(vocab, tok).has_value(); });
	};
	auto const pattern = grammar::compile_regex(R"(\{"name":"[a-z]+"\})");
	if (!pattern) { return false; }
	auto matcher = grammar::Matcher::make(*pattern, layout);
	auto const before_mask = matcher.mask(vocab);
	if (!before_mask) { return false; }
	auto const before_tokens = std::vector<std::uint32_t>{before_mask->tokens.begin(), before_mask->tokens.end()};
	auto const chain = matcher.forced_chain(vocab, 32);
	if (!chain || bytes_of_tokens(*chain) != R"({"name":")" || matcher.committed() != 0) { return false; }
	if (!matcher.allows(static_cast<grammar::Token>('{')) || matcher.allows(static_cast<grammar::Token>('x'))) { return false; }
	if (auto const capped = matcher.forced_chain(vocab, 4); !capped || bytes_of_tokens(*capped) != R"({"na)" || matcher.committed() != 0) { return false; }
	if (!advance_all(matcher, *chain)) { return false; }
	if (auto const at_branch = matcher.forced_chain(vocab, 16); !at_branch || !at_branch->empty() || matcher.committed() != chain->size()) { return false; }
	matcher.rollback(chain->size());
	auto const after_mask = matcher.mask(vocab);
	if (!after_mask || !std::ranges::equal(after_mask->tokens, before_tokens)) { return false; }

	auto const schema = grammar::compile_schema(R"({"type":"object","properties":{"name":{"type":"string"}},"required":["name"],"additionalProperties":false})");
	auto const constant = grammar::compile_schema(R"({"type":"string","const":"hello"})");
	if (!schema || !constant) { return false; }
	auto schema_matcher = grammar::Matcher::make(*schema, layout);
	if (!advance_bytes(schema_matcher, vocab, R"({")")) { return false; }
	if (auto const key_jump = schema_matcher.forced_chain(vocab, 16); !key_jump || bytes_of_tokens(*key_jump) != R"(name")" || schema_matcher.committed() != 2) { return false; }
	auto const_matcher = grammar::Matcher::make(*constant, layout);
	auto const const_jump = const_matcher.forced_chain(vocab, 32);
	if (!const_jump || bytes_of_tokens(*const_jump) != R"("hello")" || const_matcher.committed() != 0 || !advance_all(const_matcher, *const_jump)) { return false; }
	auto const at_accept = const_matcher.forced_chain(vocab, 8);
	return const_matcher.accepting() && at_accept && at_accept->empty();
}

[[nodiscard]] auto draft_masking_matches_mask_view(grammar::Grammar const& compiled, Sample const& sample, std::uint64_t seed) -> bool {
	auto random = t::generator(seed);
	auto matcher = grammar::Matcher::make(compiled, sample.layout);
	for (auto step = 0; step < 30 && !matcher.ended(); ++step) {
		auto const view = matcher.mask(sample.vocabulary);
		if (!view) { return false; }
		auto const u32 = matcher.rows_u32();
		if (u32.size() != view->rows_u32.size()) { return false; }
		auto allowed = std::vector<grammar::Token>{};
		for (auto token = grammar::Token{0}; token <= sample.end; ++token) {
			auto const expected = view->allows(token);
			auto const row = sample.rows[token];
			if (matcher.allows(token) != expected || (((u32[row / 32] >> (row % 32U)) & 1U) != 0) != expected) { return false; }
			if (expected && token != sample.end) { allowed.push_back(token); }
		}
		if (matcher.allows(static_cast<grammar::Token>(sample.layout.tokens + 100))) { return false; }
		if (allowed.empty()) { break; }
		if (!matcher.advance(sample.vocabulary, allowed[std::uniform_int_distribution<std::size_t>{0, allowed.size() - 1}(random)])) { return false; }
	}
	return true;
}

[[nodiscard]] auto weather() -> grammar::OutputRequest {
	return {.reasoning = grammar::Reasoning::Thinking,
	        .tools = {grammar::FunctionTool{.name = "get_weather", .parameters = R"({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 14}, "units": {"enum": ["c", "f"]}}, "required": ["city"], "additionalProperties": false})"},
	                  grammar::CustomTool{.name = "calc", .input = grammar::LarkInput{.definition = "start: expr\nexpr: NUM | expr \"+\" NUM\nNUM: /[0-9]+/\n"}}},
	        .tool_choice = grammar::Calls::Auto, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}};
}

inline constexpr std::string_view json_schema =
    R"({"type": "object", "properties": {"a": {"type": "string", "maxLength": 4}, "b": {"type": "array", "items": {"type": "number"}}, "c": {"anyOf": [{"type": "null"}, {"type": "boolean"}]}}, "required": ["a"], "additionalProperties": false})";
inline constexpr std::string_view strings_schema =
    R"({"type": "array", "items": {"type": "string", "minLength": 2, "maxLength": 5}, "maxItems": 3})";

}

auto main(int argc, char** argv) -> int {
	auto small_cache = std::optional<Sample>{};
	auto other_cache = std::optional<Sample>{};
	auto const get_small = [&] -> Sample const& { if (!small_cache) { small_cache.emplace(sample_vocabulary(11, 300)); } return *small_cache; };
	auto const get_other = [&] -> Sample const& { if (!other_cache) { other_cache.emplace(sample_vocabulary(12, 600)); } return *other_cache; };
	auto const json_prefixes = std::vector<std::string_view>{"", R"({"a": "x)", R"({"a": "xy", "b": [1, 2.)", R"({"a": "", "c": )"};
	// This vocabulary exposes every byte separately, including the private control lead used by the reply grammar.
	auto const call_prefixes = std::vector<std::string_view>{
	    "", "hmm\xff/think>", "hmm\xff/think>\n\nok\xfftool_call>\n<function=get_weather>\n<parameter=city>\nPa",
	    "a\xff/think>\xfftool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n1",
	    "a\xff/think>\xfftool_call>\n<function=calc>\n<parameter=input>\n12+3",
	    "a\xff/think>\xfftool_call>\n<function=calc>\n<parameter=input>\n12+3\n</parameter>\n</function>\n\xff/tool_call>",
	    "a\xff/think>\xfftool_call>\n<function=get_weather>\n<parameter=city>\nP\n</parameter>\n<parameter=units>\n",
	};
	auto const custom_prefixes = std::vector<std::string_view>{"", "\xfftool_call>\n<function=calc>\n<parameter=input>\nabc",
	                                                           "\xfftool_call>\n<function=calc>\n<parameter=input>\nabc\n</para"};
	auto const content_prefixes = std::vector<std::string_view>{"", R"({"a": "x")", "{\"a\": \"x\"}\n\xfftool_call>\n<function=get_weather>\n<parameter=city>\nx"};
	auto const custom = grammar::OutputRequest{.reasoning = grammar::Reasoning::Direct, .tools = {grammar::CustomTool{.name = "calc", .input = grammar::LarkInput{.definition = "start: TEXT\nTEXT: /(.|\\n)+/\n"}}}, .tool_choice = grammar::ForcedTool{.name = "calc"}, .parallel = grammar::Parallel::One, .format = grammar::PlainText{}};
	auto const content = grammar::OutputRequest{.reasoning = grammar::Reasoning::Direct, .tools = weather().tools, .tool_choice = grammar::Calls::Required, .parallel = grammar::Parallel::Many, .format = grammar::JsonSchema{.schema = std::string{json_schema}}};
	auto const string_prefixes = std::vector<std::string_view>{"", R"(["ab)", R"(["abcd)", R"(["abcde)", R"(["a\n)", R"(["a\u001)", "[\"é😀é", R"(["ab", "x)"};
	auto const counted_tool = grammar::OutputRequest{.reasoning = grammar::Reasoning::Direct, .tools = {grammar::FunctionTool{.name = "f", .parameters = R"({"type": "object", "properties": {"s": {"type": "string", "minLength": 2, "maxLength": 4}, "n": {"type": ["string", "null"], "maxLength": 3}}, "required": ["s"], "additionalProperties": false})"}}, .tool_choice = grammar::ForcedTool{.name = "f"}, .parallel = grammar::Parallel::One, .format = grammar::PlainText{}};
	auto const counted_prefixes = std::vector<std::string_view>{
	    "\xfftool_call>\n<function=f>\n<parameter=s>\n", "\xfftool_call>\n<function=f>\n<parameter=s>\na", "\xfftool_call>\n<function=f>\n<parameter=s>\nabc",
	    "\xfftool_call>\n<function=f>\n<parameter=s>\nabcd", "\xfftool_call>\n<function=f>\n<parameter=s>\nabcd\n</par", "\xfftool_call>\n<function=f>\n<parameter=s>\nab\n<",
	    "\xfftool_call>\n<function=f>\n<parameter=s>\né😀", "\xfftool_call>\n<function=f>\n<parameter=s>\nab\n</parameter>\n<parameter=n>\nnu",
	};
	auto const long_prefix = "\"" + std::string(545, 'a');
	auto const across_prefix = "\"" + std::string(507, 'a');
	auto const compile_schema = [](std::string_view text) {
		auto compiled = grammar::compile_schema(text);
		core::invariant(compiled.has_value());
		return std::move(*compiled);
	};

	enum class Vocab : std::uint8_t { Small, Other };
	auto const vocab_of = [&](Vocab v) -> Sample const& { return v == Vocab::Small ? get_small() : get_other(); };

	auto suite = t::Suite{"grammar.mask"};
	struct AdvanceCase { std::string_view test; std::function<grammar::Grammar()> make; Vocab vocab; std::uint64_t seed; std::size_t walks; std::size_t steps; std::vector<std::string_view> prefixes; std::string_view label; };
	auto const advance_cases = std::vector<AdvanceCase>{
	    {.test = "masks_match_advance_lark_ignore_seed_1", .make = [] { return lark("start: item (\",\" item)*\nitem: WORD | \"<\" WORD \">\"\nWORD: /[a-zé😀]+/\n%ignore /[ \\n]+/\n"); }, .vocab = Vocab::Small, .seed = 1, .walks = 8, .steps = 40, .prefixes = {}, .label = "lark with ignore"},
	    {.test = "masks_match_advance_lazy_lexemes_seed_2", .make = [] { return lark("start: head \"=\" /[0-9]+/ tail\nhead[lazy]: /(.|\\n)*<function/\ntail: /[^<]*/\n"); }, .vocab = Vocab::Small, .seed = 2, .walks = 8, .steps = 40, .prefixes = {}, .label = "lazy lexemes"},
	    {.test = "masks_match_advance_json_schema_seed_3", .make = [&] { return compile_schema(json_schema); }, .vocab = Vocab::Other, .seed = 3, .walks = 8, .steps = 60, .prefixes = json_prefixes, .label = "JSON schema masks"},
	    {.test = "masks_match_advance_composed_tools_seed_4", .make = [] { return output(weather()); }, .vocab = Vocab::Other, .seed = 4, .walks = 14, .steps = 50, .prefixes = call_prefixes, .label = "composed output with tools"},
	    {.test = "masks_match_advance_custom_lark_tool_seed_5", .make = [custom] { return output(custom); }, .vocab = Vocab::Small, .seed = 5, .walks = 9, .steps = 50, .prefixes = custom_prefixes, .label = "custom lark tool"},
	    {.test = "masks_match_advance_json_and_required_calls_seed_6", .make = [content] { return output(content); }, .vocab = Vocab::Other, .seed = 6, .walks = 9, .steps = 50, .prefixes = content_prefixes, .label = "JSON content + required calls"},
	    {.test = "counted_strings_masks_match_advance_seed_12", .make = [&] { return compile_schema(strings_schema); }, .vocab = Vocab::Other, .seed = 12, .walks = 16, .steps = 40, .prefixes = string_prefixes, .label = "counted strings masks"},
	    {.test = "counted_arguments_masks_match_advance_seed_13", .make = [counted_tool] { return output(counted_tool); }, .vocab = Vocab::Other, .seed = 13, .walks = 16, .steps = 40, .prefixes = counted_prefixes, .label = "counted arguments masks"},
	};
	for (auto const& tc : advance_cases) {
		suite.add(tc.test, [&, tc](t::Context& ctx) { ctx.expect(masks_match_advance(tc.make(), vocab_of(tc.vocab), tc.seed, tc.walks, tc.steps, tc.prefixes), tc.label); });
	}
	struct RollbackCase { std::string_view test; std::function<grammar::Grammar()> make; Vocab vocab; std::uint64_t seed; std::string_view label; };
	for (auto const& tc : std::vector<RollbackCase>{
	         {.test = "rollback_restores_masks_tools_seed_7", .make = [] { return output(weather()); }, .vocab = Vocab::Other, .seed = 7, .label = "rollback restores tools masks"},
	         {.test = "rollback_restores_masks_json_seed_8", .make = [&] { return compile_schema(json_schema); }, .vocab = Vocab::Small, .seed = 8, .label = "rollback restores JSON masks"},
	         {.test = "rollback_restores_counted_strings_seed_19", .make = [&] { return compile_schema(strings_schema); }, .vocab = Vocab::Other, .seed = 19, .label = "rollback in counted strings"},
	     }) {
		suite.add(tc.test, [&, tc](t::Context& ctx) { ctx.expect(rollback_restores(tc.make(), vocab_of(tc.vocab), tc.seed), tc.label); });
	}
	suite.add("regex_masks_match_prefixes", [&](t::Context& ctx) {
		struct Case { std::string_view pattern; Vocab vocab; std::uint64_t seed; std::string_view label; };
		for (auto const& tc : std::to_array<Case>({
		         {.pattern = "[0-9]{4}-[0-9]{2}-[0-9]{2}", .vocab = Vocab::Small, .seed = 9, .label = "dates prefix language"},
		         {.pattern = "(?s:.*)", .vocab = Vocab::Other, .seed = 10, .label = "free text prefix language"},
		         {.pattern = "(?:abc|a(?:é|😀)+|[0-9]+\\.[0-9]+)\\n?", .vocab = Vocab::Other, .seed = 11, .label = "alternatives and unicode prefix language"},
		     })) {
			ctx.expect(regex_masks_match_prefixes(tc.pattern, vocab_of(tc.vocab), tc.seed), tc.label);
		}
	});
	suite.add("counted_strings_prefix_language", [&](t::Context& ctx) {
		struct Case { std::uint32_t low; std::uint32_t high; std::string_view prefix; Vocab vocab; std::uint64_t seed; std::string_view label; };
		for (auto const& tc : std::to_array<Case>({
		         {.low = 2, .high = 5, .prefix = "", .vocab = Vocab::Other, .seed = 14, .label = "counted 2..5"},
		         {.low = 2, .high = 5, .prefix = R"("ab\tc)", .vocab = Vocab::Small, .seed = 15, .label = "counted at bound"},
		         {.low = 3, .high = std::numeric_limits<std::uint32_t>::max(), .prefix = "", .vocab = Vocab::Other, .seed = 16, .label = "counted no maximum"},
		         {.low = 550, .high = 600, .prefix = long_prefix, .vocab = Vocab::Other, .seed = 17, .label = "counted past horizon"},
		         {.low = 500, .high = 520, .prefix = across_prefix, .vocab = Vocab::Other, .seed = 18, .label = "counted across horizon"},
		     })) {
			ctx.expect(counted_masks_match(tc.low, tc.high, tc.prefix, vocab_of(tc.vocab), tc.seed), tc.label);
		}
	});
	suite.add("forced_chain_jump_forward", [](t::Context& ctx) {
		ctx.expect(forced_chain_jumps_forward_and_stays_rollback_safe(), "forced_chain jump-forward and rollback");
	});
	suite.add("draft_masking_matches_mask_view_seed_20", [&](t::Context& ctx) {
		ctx.expect(draft_masking_matches_mask_view(compile_schema(json_schema), get_other(), 20), "draft masking matches MaskView");
	});
	suite.add("masks_match_advance_lexer_rollback_seed_21", [&](t::Context& ctx) {
		auto const g = lark("start: (FLOAT | NUM | DOT | IDENT)+\nNUM: /[0-9]+/\nFLOAT: /[0-9]+\\.[0-9]+/\nDOT: /\\./\nIDENT: /[a-z]+/\n");
		ctx.expect(masks_match_advance(g, get_other(), 21, 12, 40, std::array<std::string_view, 6>{"", "12", "12.", "12.a", "12.3", "12.abc."}), "bounded lexer rollback masks match advance");
		ctx.expect(rollback_restores(g, get_small(), 22), "rollback restores lexer-rollback masks");
	});
	suite.add("masks_match_advance_leo_right_recursion_seed_23", [&](t::Context& ctx) {
		auto const g = lark("start: \"a\" start | \"a\"\n");
		ctx.expect(masks_match_advance(g, get_small(), 23, 8, 40, std::array<std::string_view, 4>{"", "a", "aaaa", "aaaaaaaaaa"}), "Leo right-recursion masks match advance");
		ctx.expect(rollback_restores(g, get_small(), 24), "rollback restores Leo masks");
	});
	return suite.run(argc, argv);
}
