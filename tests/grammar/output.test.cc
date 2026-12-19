// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.chat;
import engine.grammar;
import engine.grammar_support;
import engine.json;
import engine.model;
import engine.testing;
import engine.tokenizer;

namespace {

namespace core = engine::core;
namespace grammar = engine::grammar;
namespace json = engine::json;
namespace support = engine::grammar_support;
namespace t = engine::testing;

struct Scenario {
	std::string_view test;
	std::string_view name;
	grammar::OutputRequest request;
};

inline constexpr std::string_view weather_schema =
    R"({"type": "object", "properties": {"city": {"type": "string", "minLength": 1}, "days": {"type": "integer", "minimum": 1, "maximum": 14}, "units": {"enum": ["celsius", "fahrenheit"]}}, "required": ["city", "days"], "additionalProperties": false})";

inline constexpr std::string_view mixed_schema = R"({"type": "object", "properties": {
  "count": {"type": "integer", "minimum": -5, "maximum": 300}, "ratio": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
  "flag": {"type": "boolean"}, "note": {"type": ["string", "null"]}, "choice": {"type": ["boolean", "string"]},
  "level": {"anyOf": [{"type": "boolean"}, {"type": "integer", "minimum": 0, "maximum": 3}]},
  "tags": {"type": "array", "items": {"type": "string", "pattern": "^[a-z]+$"}, "maxItems": 3}, "when": {"type": "string", "format": "date"},
  "spot": {"type": "object", "properties": {"lat": {"type": "number"}, "name": {"type": "string"}}, "required": ["lat"], "additionalProperties": false},
  "items": {"type": "array", "items": {"$ref": "#/$defs/item"}}, "extra": {"type": "string"}},
  "required": ["count", "flag", "level"], "additionalProperties": false,
  "$defs": {"item": {"type": "object", "properties": {"id": {"type": "integer"}, "children": {"type": "array", "items": {"$ref": "#/$defs/leaf"}, "maxItems": 2}}, "required": ["id"], "additionalProperties": false}, "leaf": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"], "additionalProperties": false}}})";

inline constexpr std::string_view answer_schema =
    R"({"type": "object", "properties": {"answer": {"type": "string"}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "sources": {"type": "array", "items": {"type": "string", "format": "uri-free"}}}, "required": ["answer", "confidence"], "additionalProperties": false})";

inline constexpr std::string_view answer_schema_supported =
    R"({"type": "object", "properties": {"answer": {"type": "string"}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "id": {"type": "string", "format": "uuid"}}, "required": ["answer", "confidence"], "additionalProperties": false})";

inline constexpr std::string_view calc_lark =
    "start: expr\nexpr: term ((\"+\" | \"-\") term)*\nterm: NUMBER | \"(\" expr \")\"\nNUMBER: /[0-9]+/\n%ignore \" \"\n";
inline constexpr std::string_view code_lark = "start: line+\nline: /[a-z =]+/ \"\\n\"\n";

[[nodiscard]] auto tools() -> std::vector<grammar::Tool> {
	return {
	    grammar::FunctionTool{.name = "get_weather", .parameters = std::string{weather_schema}},
	    grammar::FunctionTool{.name = "record", .parameters = std::string{mixed_schema}},
	    grammar::FunctionTool{.name = "ping", .parameters = std::nullopt},
	    grammar::CustomTool{.name = "calc", .input = grammar::LarkInput{.definition = std::string{calc_lark}}},
	    grammar::CustomTool{.name = "code", .input = grammar::LarkInput{.definition = std::string{code_lark}}},
	    grammar::CustomTool{.name = "stamp", .input = grammar::RegexInput{.definition = "[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}"}},
	    grammar::CustomTool{.name = "note", .input = grammar::TextInput{}},
	};
}

[[nodiscard]] auto scenarios() -> std::vector<Scenario> {
	return {
	    {.test = "thinking_any_tool_free_content", .name = "thinking, any tool, free content",
	     .request = {.reasoning = grammar::Reasoning::Thinking, .tools = tools(), .tool_choice = grammar::Calls::Auto, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}},
	    {.test = "required_call_typed_arguments", .name = "a call required, typed arguments",
	     .request = {.reasoning = grammar::Reasoning::Direct, .tools = tools(), .tool_choice = grammar::AllowedTools{.calls = grammar::Calls::Required, .names = {"record", "get_weather"}}, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}},
	    {.test = "forced_custom_lark_call", .name = "one forced custom lark call",
	     .request = {.reasoning = grammar::Reasoning::Thinking, .tools = tools(), .tool_choice = grammar::ForcedTool{.name = "calc"}, .parallel = grammar::Parallel::One, .format = grammar::PlainText{}}},
	    {.test = "forced_custom_calls_lark_regex_text", .name = "forced custom calls: lark lines, regex, text",
	     .request = {.reasoning = grammar::Reasoning::Direct, .tools = tools(), .tool_choice = grammar::AllowedTools{.calls = grammar::Calls::Required, .names = {"code", "stamp", "note"}}, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}},
	    {.test = "no_tools_schema_content", .name = "no tools may be called, schema content",
	     .request = {.reasoning = grammar::Reasoning::Thinking, .tools = tools(), .tool_choice = grammar::Calls::None, .parallel = grammar::Parallel::Many, .format = grammar::JsonSchema{.schema = std::string{answer_schema_supported}}}},
	    {.test = "json_object_or_calls", .name = "a JSON object, or calls",
	     .request = {.reasoning = grammar::Reasoning::Direct, .tools = tools(), .tool_choice = grammar::Calls::Auto, .parallel = grammar::Parallel::Many, .format = grammar::JsonObject{}}},
	    {.test = "thinking_registered_byte_grammar", .name = "typed custom calls through real BPE token masks",
	     .request = {.reasoning = grammar::Reasoning::Thinking,
	                 .tools = {grammar::CustomTool{.name = "pairs", .input = grammar::read_typecomb(support::unhex(support::balanced_hex)).value()}},
	                 .tool_choice = grammar::ForcedTool{.name = "pairs"}, .parallel = grammar::Parallel::One, .format = grammar::PlainText{}}},
	};
}

[[nodiscard]] auto chat_tools(std::vector<grammar::Tool> const& list) -> std::vector<json::Tool> {
	auto reader = json::Reader<json::fragment_bounds>::make();
	core::invariant(reader.has_value());
	auto out = std::vector<json::Tool>{};
	for (auto const& tool : list) {
		out.push_back(core::match(
		    tool,
		    [&reader](grammar::FunctionTool const& fn) {
			    auto params = fn.parameters.transform([&reader](std::string const& s) {
				    auto parsed = json::JsonText::from(*reader, s);
				    core::invariant(parsed.has_value());
				    return std::move(*parsed);
			    });
			    return json::Tool{.name = fn.name, .description = std::nullopt, .input = json::FunctionTool{.parameters = std::move(params)}};
		    },
		    [](grammar::CustomTool const& custom) {
			    auto g = core::match(
			        custom.input,
			        [](grammar::TypecombInput const&) -> std::optional<json::Grammar> {
				        return json::Grammar{.syntax = json::GrammarSyntax::Typecomb, .definition = support::sha256_hex(support::unhex(support::balanced_hex))};
			        },
			        [](grammar::LarkInput const& l) -> std::optional<json::Grammar> { return json::Grammar{.syntax = json::GrammarSyntax::Lark, .definition = l.definition}; },
			        [](grammar::RegexInput const& r) -> std::optional<json::Grammar> { return json::Grammar{.syntax = json::GrammarSyntax::Regex, .definition = r.definition}; },
			        [](grammar::TextInput const&) -> std::optional<json::Grammar> { return std::nullopt; });
			    return json::Tool{.name = custom.name, .description = std::nullopt, .input = json::CustomTool{.grammar = std::move(g)}};
		    }));
	}
	return out;
}

[[nodiscard]] auto tool_named(std::vector<grammar::Tool> const& list, std::string_view name) -> std::optional<grammar::Tool const&> {
	auto const found = std::ranges::find(list, name, [](grammar::Tool const& tool) -> std::string const& {
		return std::visit([](auto const& held) -> std::string const& { return held.name; }, tool);
	});
	return found == list.end() ? std::nullopt : std::optional<grammar::Tool const&>{*found};
}

[[nodiscard]] auto callable(grammar::OutputRequest const& request) -> std::vector<std::string> {
	return core::match(
	    request.tool_choice,
	    [&request](grammar::Calls calls) {
		    auto out = std::vector<std::string>{};
		    if (calls != grammar::Calls::None) {
			    for (auto const& tool : request.tools) {
				    out.push_back(std::visit([](auto const& held) { return held.name; }, tool));
			    }
		    }
		    return out;
	    },
	    [](grammar::ForcedTool const& f) { return std::vector<std::string>{f.name}; },
	    [](grammar::AllowedTools const& a) { return a.names; });
}

[[nodiscard]] auto must_call(grammar::OutputRequest const& request) -> bool {
	return core::match(
	    request.tool_choice,
	    [](grammar::Calls c) { return c == grammar::Calls::Required; },
	    [](grammar::ForcedTool const&) { return true; },
	    [](grammar::AllowedTools const& a) { return a.calls == grammar::Calls::Required; });
}

struct Coverage {
	std::size_t walks = 0;
	std::size_t calls = 0;
	std::size_t custom_calls = 0;
	std::size_t typed_arguments = 0;
};

[[nodiscard]] auto reply_is_valid(engine::tokenizer::Tokenizer const& tokenizer, Scenario const& scenario, support::Walk const& taken,
                                  Coverage& coverage) -> bool {
	auto const& request = scenario.request;
	auto const thinking = request.reasoning == grammar::Reasoning::Thinking ? engine::chat::Thinking::Enabled : engine::chat::Thinking::Disabled;
	auto const fail = [&taken](std::string_view why) { std::println("  {}: {:?}", why, taken.text); return false; };
	auto const reply = engine::chat::parse(tokenizer, taken.tokens, chat_tools(request.tools), thinking);
	if (!reply) { return fail("chat could not parse"); }
	auto const names = callable(request);
	if (must_call(request) && reply->calls.empty()) { return fail("a required call is missing"); }
	if (request.parallel == grammar::Parallel::One && reply->calls.size() > 1) { return fail("more than one call"); }
	for (auto const& call : reply->calls) {
		if (!std::ranges::contains(names, call.name)) { return fail("a call names a tool the choice does not allow"); }
		auto const arguments = support::parse_json(call.arguments);
		if (!arguments) { return fail("arguments are not JSON"); }
		auto const tool = tool_named(request.tools, call.name);
		if (auto const fn = core::alternative<grammar::FunctionTool>(tool.value())) {
			auto const schema = support::parse_json(fn->parameters.value_or(R"({"type": "object", "additionalProperties": false})"));
			if (!schema || !support::validates(*schema, *schema, *arguments)) {
				std::println("  arguments {} of {}", call.arguments, call.name);
				return fail("function arguments do not satisfy the schema");
			}
			coverage.typed_arguments += fn->parameters ? 1 : 0;
		} else {
			auto const input_text = arguments->string_at("input");
			auto const members = arguments->object_at({});
			if (!input_text || !members || members->size() != 1) { return fail("a custom call's arguments are not one input string"); }
			auto const& custom = std::get<grammar::CustomTool>(tool.value());
			auto const standalone = core::match(
			    custom.input,
			    [](grammar::TypecombInput const& entry) -> std::optional<grammar::Grammar> { return grammar::compile_typecomb(entry).value(); },
			    [](grammar::LarkInput const& l) -> std::optional<grammar::Grammar> { return grammar::compile_lark(l.definition).value(); },
			    [](grammar::RegexInput const& r) -> std::optional<grammar::Grammar> { return grammar::compile_regex(r.definition).value(); },
			    [](grammar::TextInput const&) -> std::optional<grammar::Grammar> { return std::nullopt; });
			if (standalone && support::judge(*standalone, support::byte_vocabulary(), *input_text) != support::Verdict::Accepted) {
				std::println("  input {:?}", *input_text);
				return fail("a custom call's input is not in its grammar's language");
			}
			++coverage.custom_calls;
		}
		++coverage.calls;
	}
	if (auto const format = core::alternative<grammar::JsonSchema>(request.format)) {
		if (!reply->calls.empty() && reply->content.empty()) { return true; }
		auto const content = support::parse_json(reply->content);
		auto const schema = support::parse_json(format->schema);
		if (!content || !schema || !support::validates(*schema, *schema, *content)) {
			std::println("  content {:?}", reply->content);
			return fail("content does not satisfy its schema");
		}
	}
	if (std::holds_alternative<grammar::JsonObject>(request.format) && (reply->calls.empty() || !reply->content.empty())) {
		auto const content = support::parse_json(reply->content);
		if (!content || !content->object_at({}).has_value()) { return fail("content is not a JSON object"); }
	}
	++coverage.walks;
	return true;
}

[[nodiscard]] auto walks_are_valid(engine::tokenizer::Tokenizer const& tokenizer, Scenario const& scenario, grammar::Vocabulary const& vocabulary,
                                   support::Walker const& walker, std::uint64_t seed, std::size_t walks) -> bool {
	auto compiled = grammar::compile(scenario.request);
	if (!compiled || !*compiled) {
		std::println("  refused or unconstrained: {}", compiled ? -1 : std::to_underlying(compiled.error().refusal));
		return false;
	}
	auto coverage = Coverage{};
	for (auto index = std::size_t{0}; index < walks; ++index) {
		auto const taken = support::walk(**compiled, vocabulary, walker, (seed * 1000) + index, 100 + (index * 25), 700);
		if (!taken) { return false; }
		if (!taken->ended) { std::println("  did not end: {:?}", taken->text); return false; }
		if (!reply_is_valid(tokenizer, scenario, *taken, coverage)) { return false; }
	}
	std::println("  {}: {} replies, {} calls ({} custom, {} with schemas)", scenario.name, coverage.walks, coverage.calls,
	             coverage.custom_calls, coverage.typed_arguments);
	return coverage.walks == walks && (callable(scenario.request).empty() || coverage.calls > 0);
}

[[nodiscard]] auto unconstrained_requests_skip_grammar() -> bool {
	enum class Expected : std::uint8_t { Unconstrained, Constrained };
	struct Case { grammar::OutputRequest req; Expected expected; };
	auto const cases = std::vector<Case>{
	    {.req = {.reasoning = grammar::Reasoning::Thinking, .tools = {}, .tool_choice = grammar::Calls::Auto, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}, .expected = Expected::Unconstrained},
	    {.req = {.reasoning = grammar::Reasoning::Direct, .tools = {}, .tool_choice = grammar::Calls::None, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}, .expected = Expected::Unconstrained},
	    {.req = {.reasoning = grammar::Reasoning::Thinking, .tools = {grammar::FunctionTool{.name = "f", .parameters = std::nullopt}}, .tool_choice = grammar::Calls::None, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}, .expected = Expected::Unconstrained},
	    {.req = {.reasoning = grammar::Reasoning::Direct, .tools = {}, .tool_choice = grammar::Calls::Auto, .parallel = grammar::Parallel::Many, .format = grammar::JsonObject{}}, .expected = Expected::Constrained},
	};
	return std::ranges::all_of(cases, [](Case const& tc) {
		auto const want = tc.expected == Expected::Constrained;
		auto const compiled = grammar::compile(tc.req);
		return grammar::requires_grammar(tc.req) == want && compiled && compiled->has_value() == want;
	});
}

[[nodiscard]] auto tp2_card_masks_u32_match_card_rows(grammar::Vocabulary const& vocabulary) -> bool {
	auto compiled = grammar::compile_schema(R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]})");
	if (!compiled) { return false; }
	auto matcher = grammar::Matcher::make(*std::move(compiled), grammar::engine_layout);
	auto const view = matcher.mask(vocabulary);
	if (!view) { return false; }
	for (auto const card : {engine::model::Card::Zero, engine::model::Card::One}) {
		auto const u32_matcher = matcher.card_mask_u32(card);
		if (u32_matcher.size() != grammar::card_mask_words_u32 || !std::ranges::equal(u32_matcher, grammar::card_rows_u32(*view, card))) { return false; }
	}
	return true;
}

// An independent prefix recognizer for aⁿbⁿ followed by the exact tool delimiter.
[[nodiscard]] auto pairs_prefix(std::string_view body) -> bool {
	auto opens = 0UZ;
	while (body.starts_with('a')) { ++opens; body.remove_prefix(1); }
	while (opens != 0 && body.starts_with('b')) { --opens; body.remove_prefix(1); }
	constexpr auto tail = std::string_view{"\n</parameter>\n</function>\n\xff/tool_call>"};
	return body.empty() || (opens == 0 && tail.starts_with(body));
}

auto registered_token_masks(t::Context& ctx, engine::tokenizer::Tokenizer const& tokenizer, grammar::Vocabulary const& vocab) -> void {
	namespace tok = engine::tokenizer;
	auto singletons = std::bitset<256>{};
	for (auto id = tok::Id{0}; id < tok::vocabulary; ++id) {
		if (auto const piece = vocab.bytes(id); piece && piece->size() == 1) { singletons.set(std::bit_cast<std::uint8_t>(piece->front())); }
	}
	// Every possible UTF-8 byte has a one-token spelling. The private control lead never occurs alone.
	for (auto b = 0U; b < 0xf5U; ++b) {
		if (b != 0xc0U && b != 0xc1U && !ctx.expect(singletons.test(b), "byte coverage")) { return; }
	}
	ctx.expect(!singletons.test(0xff), "no control prefix in ordinary text");
	auto const request = grammar::OutputRequest{
	    .reasoning = grammar::Reasoning::Direct,
	    .tools = {grammar::CustomTool{.name = "f", .input = grammar::read_typecomb(support::unhex(support::balanced_hex)).value()}},
	    .tool_choice = grammar::Calls::Required, .parallel = grammar::Parallel::One, .format = grammar::PlainText{}};
	auto matcher = grammar::Matcher::make(grammar::compile(request).value().value(), grammar::engine_layout);
	for (auto const prefix : std::to_array<std::string_view>({"", "a", "aaa", "aaab", "aaabbb", "ab\n</para", "ab\n</parameter>\n</function>\n"})) {
		matcher.rollback(matcher.committed());
		auto const text = std::format("<tool_call>\n<function=f>\n<parameter=input>\n{}", prefix);
		auto const ids = tokenizer.encode(std::array{tok::Piece{tok::Text{.utf8 = text, .spelling = tok::Spelling::Token}}}).value();
		for (auto const id : ids) {
			if (!ctx.expect(matcher.advance(vocab, id).has_value(), "tokenized prefix")) { return; }
		}
		auto const mask = matcher.mask(vocab).value();
		for (auto id = tok::Id{0}; id < tok::vocabulary; ++id) {
			auto const piece = vocab.bytes(id);
			auto const legal = piece && pairs_prefix(std::string{prefix}.append(*piece));
			if (mask.allows(id) != legal) { ctx.fail(std::format("wrong mask for token {} after {:?}", id, prefix)); return; }
		}
	}
}

[[nodiscard]] auto with_tool(grammar::Tool tool) -> grammar::OutputRequest {
	return {.reasoning = grammar::Reasoning::Direct, .tools = {std::move(tool)}, .tool_choice = grammar::Calls::Auto, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}};
}

[[nodiscard]] auto function(std::string_view schema) -> grammar::Tool {
	return grammar::FunctionTool{.name = "f", .parameters = std::string{schema}};
}

}

auto main(int argc, char** argv) -> int {
	struct Loaded { engine::tokenizer::Tokenizer tokenizer; grammar::Vocabulary vocabulary; support::Walker walker; };
	auto loaded = std::optional<Loaded>{};
	auto const get_loaded = [&] -> Loaded const& {
		if (!loaded) {
			auto tok = engine::tokenizer::load().value();
			auto vocab = grammar::engine_vocabulary(tok);
			auto walker = support::make_walker(tok);
			loaded.emplace(Loaded{.tokenizer = std::move(tok), .vocabulary = std::move(vocab), .walker = std::move(walker)});
		}
		return *loaded;
	};
	auto suite = t::Suite{"grammar.output"};
	for (auto const [index, scenario] : std::views::enumerate(scenarios())) {
		suite.add(scenario.test, [&, scenario, index](t::Context& ctx) {
			auto const& env = get_loaded();
			ctx.expect(walks_are_valid(env.tokenizer, scenario, env.vocabulary, env.walker, static_cast<std::uint64_t>(index) + 1, 4), scenario.name);
		});
	}
	suite.add("unconstrained_requests_skip_grammar", [](t::Context& ctx) {
		ctx.expect(unconstrained_requests_skip_grammar(), "unconstrained plain-text requests take 0-cost fast path");
	});
	suite.add("tp2_card_masks_u32_match_card_rows", [&](t::Context& ctx) {
		ctx.expect(tp2_card_masks_u32_match_card_rows(get_loaded().vocabulary), "TP2 32-bit card masks match the row view");
	});
	suite.add("registered_token_masks", [&](t::Context& ctx) {
		auto const& env = get_loaded();
		registered_token_masks(ctx, env.tokenizer, env.vocabulary);
	});
	suite.add("refusals_by_kind", [](t::Context& ctx) {
		struct Case { grammar::OutputRequest req; grammar::Refusal expected; std::string_view label; };
		auto const cases = std::vector<Case>{
		    {.req = {.reasoning = grammar::Reasoning::Direct, .tools = {function("{}"), function("{}")}, .tool_choice = grammar::Calls::Auto, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}, .expected = grammar::Refusal::ToolDuplicate, .label = "duplicate tool name"},
		    {.req = {.reasoning = grammar::Reasoning::Direct, .tools = {function("{}")}, .tool_choice = grammar::ForcedTool{.name = "g"}, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}, .expected = grammar::Refusal::ToolUnknown, .label = "unknown forced tool"},
		    {.req = {.reasoning = grammar::Reasoning::Direct, .tools = {}, .tool_choice = grammar::Calls::Required, .parallel = grammar::Parallel::Many, .format = grammar::PlainText{}}, .expected = grammar::Refusal::ToolUnknown, .label = "required call without tools"},
		    {.req = with_tool(grammar::FunctionTool{.name = "a>b", .parameters = std::nullopt}), .expected = grammar::Refusal::ToolName, .label = "unwritable tool name"},
		    {.req = with_tool(function(R"({"type": "object", "properties": {"a\nb": {"type": "string"}}})")), .expected = grammar::Refusal::ToolName, .label = "unwritable parameter name"},
		    {.req = with_tool(function(R"({"type": "array"})")), .expected = grammar::Refusal::ToolParameters, .label = "non-object parameter schema"},
		    {.req = with_tool(function(R"({"type": "object", "properties": {"a": {"type": ["string", "integer"]}}})")), .expected = grammar::Refusal::SchemaStringUnion, .label = "string union in argument"},
		    {.req = with_tool(function(R"({"type": "object", "properties": {"a": {"type": "object"}}})")), .expected = grammar::Refusal::SchemaOpenArgument, .label = "open object in argument"},
		    {.req = with_tool(function(R"({"type": "object", "properties": {"t": {"type": "object", "properties": {"c": {"type": "array", "items": {"$ref": "#/$defs/n"}}}, "additionalProperties": false}}, "$defs": {"n": {"type": "object", "properties": {"c": {"type": "array", "items": {"$ref": "#/$defs/n"}}}, "additionalProperties": false}}})")), .expected = grammar::Refusal::SchemaRecursiveArgument, .label = "recursive argument schema"},
		    {.req = with_tool(function(R"({"type": "object", "properties": {"a": {"enum": [1, 2]}}})")), .expected = grammar::Refusal::Empty, .label = "unwritable argument enum"},
		    {.req = {.reasoning = grammar::Reasoning::Direct, .tools = {}, .tool_choice = grammar::Calls::None, .parallel = grammar::Parallel::Many, .format = grammar::JsonSchema{.schema = std::string{answer_schema}}}, .expected = grammar::Refusal::SchemaFormat, .label = "unsupported format"},
		    {.req = with_tool(grammar::CustomTool{.name = "c", .input = grammar::LarkInput{.definition = "start: A\nA.2: \"a\"\n"}}), .expected = grammar::Refusal::LarkPriority, .label = "unsupported custom lark"},
		    {.req = with_tool(grammar::CustomTool{.name = "c", .input = grammar::RegexInput{.definition = "a(?=b)"}}), .expected = grammar::Refusal::Regex, .label = "unsupported custom regex"},
		};
		for (auto const& tc : cases) { ctx.expect(support::check_refusal(grammar::compile(tc.req), tc.expected), tc.label); }
	});
	return suite.run(argc, argv);
}
