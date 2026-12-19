// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.chat;
import engine.core;
import engine.grammar;
import engine.json;
import engine.openai;
import engine.sampling;
import engine.sched;
import engine.testing;
import engine.tokenizer;

namespace {

namespace chat = engine::chat;
namespace core = engine::core;
namespace json = engine::json;
namespace openai = engine::openai;
namespace sched = engine::sched;
namespace tok = engine::tokenizer;

struct [[nodiscard]] CardFailure {
	core::Retry retried;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return retried; }
	[[nodiscard]] constexpr auto operator==(CardFailure const&) const -> bool = default;
};

[[nodiscard]] auto describe(CardFailure const& failure) -> std::string {
	return std::format("the cards disagree on ticket 7 (retry class {})", std::to_underlying(failure.retried));
}
static_assert(openai::Describable<CardFailure>);

[[nodiscard]] auto object(std::string_view text) -> json::JsonText {
	auto reader = json::Reader<json::fragment_bounds>::make();
	core::invariant(reader.has_value());
	auto read = json::JsonText::from(*reader, text);
	core::invariant(read.has_value());
	return *std::move(read);
}

constexpr auto words = std::to_array<std::string_view>({"hello", "world", "naïve", "日本語", "😀", "<think>", "</think>",
                                                        "<tool_call>", "{\"a\": 1}", "\\", "\"", "\n", "  ", "x<y", "<|im_end|>"});
constexpr auto efforts = std::array{json::Effort::None, json::Effort::Low, json::Effort::High, json::Effort::XHigh};

[[nodiscard]] auto phrase(std::mt19937_64& rng) -> std::string {
	auto text = std::string{};
	for (auto n = 1 + (rng() % 6); n > 0; --n) { text += words[rng() % words.size()]; text += ' '; }
	return text;
}

[[nodiscard]] auto tools_of(std::mt19937_64& rng) -> std::vector<json::Tool> {
	auto tools = std::vector<json::Tool>{};
	if (rng() % 2 == 0) {
		tools.push_back({.name = "get_weather", .description = "the weather",
		                 .input = json::FunctionTool{.parameters = object(R"({"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}})")}});
	}
	if (rng() % 2 == 0) { tools.push_back({.name = "run", .description = std::nullopt, .input = json::CustomTool{.grammar = std::nullopt}}); }
	return tools;
}

[[nodiscard]] auto items_of(std::mt19937_64& rng, std::size_t count) -> std::vector<json::InputItem> {
	auto items = std::vector<json::InputItem>{json::MessageItem{.role = json::Role::User, .text = phrase(rng)}};
	for (auto i = std::size_t{1}; i < count; ++i) {
		switch (rng() % 6) {
		case 0: items.emplace_back(json::MessageItem{.role = json::Role::User, .text = phrase(rng)}); break;
		case 1: items.emplace_back(json::MessageItem{.role = json::Role::Assistant, .text = phrase(rng)}); break;
		case 2: items.emplace_back(json::ReasoningItem{.text = phrase(rng)}); break;
		case 3: items.emplace_back(json::FunctionCallItem{.call_id = "c1", .name = "get_weather", .arguments = object(R"({"city": "Oslo", "days": 2})")}); break;
		case 4: items.emplace_back(json::CustomCallItem{.call_id = "c2", .name = "run", .input = phrase(rng)}); break;
		default: items.emplace_back(json::FunctionOutputItem{.call_id = "c1", .output = phrase(rng)}); break;
		}
	}
	return items;
}

[[nodiscard]] auto submission(openai::Prompt prompt, std::vector<json::Tool> tools, json::Effort effort, std::uint64_t seed) -> openai::Submission {
	auto const params = engine::sampling::parse({.temperature = std::nullopt, .top_p = std::nullopt}, engine::sampling::thinking_defaults, seed);
	auto catalog = openai::GrammarCatalog{};
	auto compiled = openai::compile_output(tools, json::ToolChoiceMode::Auto, json::TextFormatMode::Text, effort, catalog);
	core::invariant(params.has_value() && compiled.has_value());
	return {.tag = std::format("req-{}", seed), .prompt = std::move(prompt), .grammar = *std::move(compiled),
	        .tools = std::move(tools), .sampling = *params, .limit = sched::AtMost{.tokens = 1 + (seed % 100)}};
}

[[nodiscard]] auto fresh_prompts_are_the_render(std::uint64_t seed, tok::Tokenizer const& tokenizer) -> bool {
	auto rng = engine::testing::generator(seed);
	auto front = openai::Front::make();
	auto renderer = chat::Renderer::make();
	if (!front || !renderer) { return false; }
	for (auto round = 0; round < 40; ++round) {
		auto const tools = tools_of(rng);
		auto const items = items_of(rng, 1 + (rng() % 8));
		auto const effort = efforts[rng() % efforts.size()];
		auto const instr = rng() % 2 == 0 ? std::optional<std::string_view>{"be brief"} : std::nullopt;
		auto const conv = chat::conversation({.instructions = instr, .items = items, .tools = tools, .effort = effort});
		auto const expected = renderer->render(tokenizer, conv);
		if (!expected) { return false; }
		auto const asked = submission(openai::Fresh{.conversation = conv}, tools, effort, rng());
		auto const prepared = front->prepare(tokenizer, asked);
		auto const& req = prepared.request;
		auto const sys_end = expected->first_turn > 0 ? std::optional<sched::Count>{expected->first_turn} : std::nullopt;
		if (req.prompt != expected->ids || req.marks.system_end != sys_end || req.marks.last_user_start != expected->last_query ||
		    req.marks.generation_start != expected->generation || req.sampling != asked.sampling || req.limit != asked.limit ||
		    prepared.tag != asked.tag) { return false; }
	}
	return true;
}

[[nodiscard]] auto continuations_are_the_sequence_then_the_turns(std::uint64_t seed, tok::Tokenizer const& tokenizer) -> bool {
	auto rng = engine::testing::generator(seed);
	auto front = openai::Front::make();
	auto renderer = chat::Renderer::make();
	if (!front || !renderer) { return false; }
	for (auto round = 0; round < 40; ++round) {
		auto seq = std::vector<tok::Id>{};
		for (auto len = rng() % 300; len > 0; --len) { seq.push_back(static_cast<tok::Id>(rng() % tok::bpe_vocabulary)); }
		seq.push_back(tok::id(tok::Added::im_end));
		auto const effort = efforts[rng() % efforts.size()];
		auto turns = chat::continuation(items_of(rng, rng() % 6));
		auto const options = chat::options_of(effort);
		auto const rest = renderer->continuation(tokenizer, turns, options);
		if (!rest) { return false; }
		auto expected = seq;
		expected.insert(expected.end(), rest->ids.begin(), rest->ids.end());
		auto const prepared = front->prepare(
		    tokenizer, submission(openai::Continued{.sequence = seq, .turns = std::move(turns), .options = options}, tools_of(rng), effort, rng()));
		if (prepared.request.prompt != expected || prepared.request.marks.generation_start != seq.size() + rest->generation) { return false; }
	}
	return true;
}

[[nodiscard]] auto output_tokens(tok::Tokenizer const& tokenizer, std::string_view text) -> std::vector<tok::Id> {
	auto ids = tokenizer.encode(std::array{tok::Piece{tok::Text{.utf8 = text, .spelling = tok::Spelling::Token}}});
	core::invariant(ids.has_value());
	return *std::move(ids);
}

[[nodiscard]] auto matchers_start_from_the_compiled_grammar(tok::Tokenizer const& tokenizer) -> bool {
	auto front = openai::Front::make();
	if (!front) { return false; }
	auto const vocab = engine::grammar::engine_vocabulary(tokenizer);
	auto const tools = std::vector<json::Tool>{{.name = "run", .description = std::nullopt, .input = json::CustomTool{.grammar = std::nullopt}}};
	auto conv = chat::conversation({.instructions = std::nullopt, .items = std::vector<json::InputItem>{json::MessageItem{.role = json::Role::User, .text = "go"}},
	                                .tools = tools, .effort = json::Effort::None});
	auto catalog = openai::GrammarCatalog{};
	auto compiled = openai::compile_output(tools, json::ToolChoiceMode::None, json::TextFormatMode::JsonObject, json::Effort::None, catalog);
	if (!compiled || !*compiled) { return false; }
	auto direct = engine::grammar::Matcher::make(compiled->value(), engine::grammar::engine_layout);
	auto asked = submission(openai::Fresh{.conversation = std::move(conv)}, tools, json::Effort::None, 7);
	asked.grammar = *std::move(compiled);
	auto prepared = front->prepare(tokenizer, std::move(asked));
	if (!prepared.grammar) { return false; }
	auto const started = prepared.grammar->mask(vocab);
	auto const expected = direct.mask(vocab);
	return started && expected && std::ranges::equal(started->tokens, expected->tokens) &&
	       started->allows(output_tokens(tokenizer, "{").front()) && !started->allows(output_tokens(tokenizer, "Hello").front());
}

[[nodiscard]] auto unconstrained_requests_skip_matcher_allocation(tok::Tokenizer const& tokenizer) -> bool {
	auto front = openai::Front::make();
	if (!front) { return false; }
	auto conv = chat::conversation({.instructions = std::nullopt, .items = std::vector<json::InputItem>{json::MessageItem{.role = json::Role::User, .text = "hello"}},
	                                .tools = {}, .effort = json::Effort::High});
	auto asked = submission(openai::Fresh{.conversation = std::move(conv)}, {}, json::Effort::High, 9);
	return !asked.grammar.has_value() && !front->prepare(tokenizer, std::move(asked)).grammar.has_value();
}

struct Heard {
	std::string reasoning;
	std::string content;
	std::vector<openai::CallBegin> begun;
	std::vector<std::string> deltas;
	std::vector<openai::CallEnd> ended;
	std::optional<openai::Finished> finished;
	bool split = false;
};

[[nodiscard]] auto run(tok::Tokenizer const& tokenizer, std::span<tok::Id const> tokens, std::span<json::Tool const> tools,
                       chat::Thinking thinking, openai::Ending ending) -> Heard {
	auto parser = chat::Parser::make(tools, thinking);
	core::invariant(parser.has_value());
	auto reply = openai::Reply{*std::move(parser), tools, thinking};
	auto heard = Heard{};
	auto const hear = [&](std::vector<openai::Output> const& outputs) {
		for (auto const& out : outputs) {
			core::match(
			    out,
			    [&](openai::Reasoning const& r) { heard.split = heard.split || !core::utf8::valid(r.text); heard.reasoning += r.text; },
			    [&](openai::Content const& c) { heard.split = heard.split || !core::utf8::valid(c.text); heard.content += c.text; },
			    [&](openai::CallBegin const& b) { heard.begun.push_back(b); heard.deltas.emplace_back(); },
			    [&](openai::CallDelta const& d) {
				    heard.split = heard.split || !core::utf8::valid(d.text);
				    if (d.index < heard.deltas.size()) { heard.deltas[d.index] += d.text; }
			    },
			    [&](openai::CallEnd const& e) { heard.ended.push_back(e); },
			    [&](openai::Finished const& f) { heard.finished = f; }, [](auto const&) {});
		}
	};
	for (auto const token : tokens) { hear(reply.feed(tokenizer, token)); }
	hear(reply.end(tokenizer, {.ending = std::move(ending), .usage = {.prompt_tokens = 50, .cached_tokens = 20, .generated_tokens = tokens.size() + 1}}));
	return heard;
}

[[nodiscard]] auto replies_say_what_the_parser_says(tok::Tokenizer const& tokenizer) -> bool {
	auto const tools = std::vector<json::Tool>{
	    {.name = "get_weather", .description = std::nullopt, .input = json::FunctionTool{.parameters = object(R"({"type":"object","properties":{"days":{"type":"integer"}}})")}},
	    {.name = "run", .description = std::nullopt, .input = json::CustomTool{.grammar = std::nullopt}},
	};
	auto const thought = std::string_view{"Let me think about 日本語 \"quotes\"."};
	auto const text = std::format("{}\n</think>\n\nThe answer is naïve 😀.\n\n<tool_call>\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n"
	                              "</function>\n</tool_call>\n<tool_call>\n<function=run>\n<parameter=input>\nls -la \"x\\y\"\n</parameter>\n"
	                              "</function>\n</tool_call>", thought);
	auto const tokens = output_tokens(tokenizer, text);
	auto const reasoning_tokens = output_tokens(tokenizer, std::format("{}\n</think>", thought)).size();
	auto const whole = chat::parse(tokenizer, tokens, tools, chat::Thinking::Enabled);
	auto const heard = run(tokenizer, tokens, tools, chat::Thinking::Enabled, sched::Stopped{.sequence = {1, 2, 3}});
	return whole && !heard.split && heard.reasoning == whole->reasoning && heard.content == whole->content && heard.begun.size() == 2 &&
	       heard.ended.size() == 2 &&
	       heard.begun[0] == openai::CallBegin{.index = 0, .name = "get_weather", .callee = openai::Callee::Function} &&
	       heard.begun[1] == openai::CallBegin{.index = 1, .name = "run", .callee = openai::Callee::Custom} &&
	       heard.deltas[0] == whole->calls[0].arguments && heard.deltas[1] == heard.ended[1].text &&
	       heard.ended[0] == openai::CallEnd{.index = 0, .text = whole->calls[0].arguments, .closing = openai::Closing::Closed} &&
	       heard.ended[1] == openai::CallEnd{.index = 1, .text = R"(ls -la "x\y")", .closing = openai::Closing::Closed} && heard.finished &&
	       heard.finished->ending == openai::Ending{sched::Stopped{.sequence = {1, 2, 3}}} &&
	       heard.finished->usage == json::Usage{.input_tokens = 50, .cached_tokens = 20, .output_tokens = tokens.size() + 1, .reasoning_tokens = reasoning_tokens};
}

[[nodiscard]] auto literal_tag_tokens_stay_content_in_reply(tok::Tokenizer const& tokenizer) -> bool {
	auto const prose = std::string_view{"Mentioning <think> and <tool_call>\n<function=x>\n</function>\n</tool_call> in prose."};
	auto const tokens = tokenizer.encode(std::array{tok::Piece{tok::Text{.utf8 = prose, .spelling = tok::Spelling::Characters}}});
	if (!tokens) { return false; }
	auto const heard = run(tokenizer, *tokens, {}, chat::Thinking::Disabled, sched::Stopped{.sequence = {}});
	return !heard.split && heard.reasoning.empty() && heard.content == prose && heard.begun.empty() && heard.ended.empty();
}

[[nodiscard]] auto byte_token(tok::Tokenizer const& tokenizer, char byte) -> tok::Id {
	auto const wanted = std::string(1, byte);
	for (auto id = tok::Id{0}; id < tok::bpe_vocabulary; ++id) {
		if (tokenizer.token(id) == std::string_view{wanted}) { return id; }
	}
	core::invariant(false);
	return 0;
}

[[nodiscard]] auto split_characters_arrive_whole(tok::Tokenizer const& tokenizer) -> bool {
	auto tokens = output_tokens(tokenizer, "word ");
	for (auto const byte : std::string_view{"日本"}) { tokens.push_back(byte_token(tokenizer, byte)); }
	tokens.push_back(byte_token(tokenizer, '\xe6'));
	auto const heard = run(tokenizer, tokens, {}, chat::Thinking::Disabled, sched::Truncated{.sequence = {}});
	return !heard.split && heard.content == "word 日本\xef\xbf\xbd" && heard.finished && heard.finished->usage.reasoning_tokens == 0;
}

[[nodiscard]] auto typecomb_streams_raw_input(tok::Tokenizer const& tokenizer) -> bool {
	auto const tools = std::array{json::Tool{
	    .name = "run", .description = std::nullopt,
	    .input = json::CustomTool{.grammar = json::Grammar{.syntax = json::GrammarSyntax::Typecomb, .definition = std::string(64, 'a')}}}};
	auto parser = chat::Parser::make(tools, chat::Thinking::Disabled);
	if (!parser) { return false; }
	parser->stream_declared_parameters();
	auto reply = openai::Reply{*std::move(parser), tools, chat::Thinking::Disabled};
	auto const opening = output_tokens(tokenizer, "<tool_call>\n<function=run>\n<parameter=input>\n");
	auto const body = std::string_view{" 日😀 \t\n</paramX>\r\n\"\\ "};
	auto streamed = std::string{};
	for (auto const id : opening) {
		for (auto const& output : reply.feed(tokenizer, id)) {
			if (!std::holds_alternative<openai::CallBegin>(output)) { return false; }
		}
	}
	for (auto const byte : body) {
		for (auto const& output : reply.feed(tokenizer, byte_token(tokenizer, byte))) {
			auto const delta = core::alternative<openai::CallDelta>(output);
			if (!delta || !core::utf8::valid(delta->text) || delta->text.empty()) { return false; }
			streamed.append(delta->text);
			if (!body.starts_with(streamed)) { return false; }
		}
	}
	if (streamed != body) { return false; }
	auto const closing = output_tokens(tokenizer, "\n</parameter>\n</function>\n</tool_call>");
	auto ended = std::size_t{0};
	for (auto const id : closing) {
		for (auto const& output : reply.feed(tokenizer, id)) {
			auto const end = core::alternative<openai::CallEnd>(output);
			if (!end || end->text != body || end->closing != openai::Closing::Closed) { return false; }
			++ended;
		}
	}
	return ended == 1;
}

[[nodiscard]] auto cut_calls_are_marked(tok::Tokenizer const& tokenizer) -> bool {
	auto const tools = std::vector<json::Tool>{{.name = "run", .description = std::nullopt, .input = json::CustomTool{.grammar = std::nullopt}}};
	auto const open = output_tokens(tokenizer, "<tool_call>\n<function=run>\n<parameter=input>\nrm\n</parameter>\n");
	auto const cut = run(tokenizer, open, tools, chat::Thinking::Disabled, sched::Truncated{.sequence = {}});
	auto const ended = run(tokenizer, open, tools, chat::Thinking::Disabled, sched::Stopped{.sequence = {}});
	auto const partial = output_tokens(tokenizer, "<tool_call>\n<function=run>\n<parameter=input>\nx\n</para");
	auto const prefix = run(tokenizer, partial, tools, chat::Thinking::Disabled, sched::Truncated{.sequence = {}});
	return prefix.deltas == std::vector<std::string>{"x\n</para"} && prefix.ended.size() == 1 &&
	       prefix.ended[0] == openai::CallEnd{.index = 0, .text = "x\n</para", .closing = openai::Closing::CutOff} &&
	       cut.ended.size() == 1 && cut.ended[0] == openai::CallEnd{.index = 0, .text = "rm", .closing = openai::Closing::CutOff} &&
	       ended.ended.size() == 1 && ended.ended[0].closing == openai::Closing::Closed;
}

[[nodiscard]] auto reply_usage_of_projects_reasoning_for_cancel(tok::Tokenizer const& tokenizer) -> bool {
	auto parser = chat::Parser::make({}, chat::Thinking::Enabled);
	if (!parser) { return false; }
	auto reply = openai::Reply{*std::move(parser), {}, chat::Thinking::Enabled};
	auto const tokens = output_tokens(tokenizer, "brief thought\n</think>\nanswer STOP");
	auto const expected_reasoning = output_tokens(tokenizer, "brief thought\n</think>").size();
	for (auto const id : tokens) { std::ignore = reply.feed(tokenizer, id); }
	return reply.usage_of({.prompt_tokens = 40, .cached_tokens = 12, .generated_tokens = tokens.size()}) ==
	       json::Usage{.input_tokens = 40, .cached_tokens = 12, .output_tokens = tokens.size(), .reasoning_tokens = expected_reasoning};
}

[[nodiscard]] auto the_front_maps_the_engine() -> bool {
	auto front = openai::Front::make();
	if (!front) { return false; }
	auto const batch = std::vector<openai::Addressed>{{.exchange = {}, .output = openai::Accepted{}}};
	auto const snapshot = openai::Snapshot{.slots = {}, .queued = 3, .pool = {}, .counters = {}};
	auto const transient = openai::EngineError<CardFailure>{.cause = CardFailure{.retried = core::Retry::Transient}};
	auto const failed = front->failed(transient);
	auto const batched = front->batch(batch);
	auto const status = front->status(snapshot);
	auto const outputs = core::alternative<openai::Outputs>(batched);
	auto const reported = core::alternative<openai::Snapshot>(status);
	auto const fault = engine::grammar::MatchError{.fault = engine::grammar::MatchFault::RowTooLarge};
	auto const cancel_usage = json::Usage{.input_tokens = 10, .cached_tokens = 2, .output_tokens = 4, .reasoning_tokens = 1};
	return front->accepted() == openai::Output{openai::Accepted{}} &&
	       front->refused({.prompt_tokens = 9}) == openai::Output{openai::PromptTooLong{.prompt_tokens = 9}} &&
	       front->cancelled() == openai::Output{openai::Cancelled{}} &&
	       front->cancelled(cancel_usage) == openai::Output{openai::Cancelled{.usage = cancel_usage}} &&
	       front->overran(fault) == openai::Output{openai::Overran{.fault = fault}} &&
	       outputs && outputs->items == batch && reported && *reported == snapshot &&
	       std::holds_alternative<openai::EngineFailed>(failed) &&
	       std::get<openai::EngineFailed>(failed).reason == openai::describe(transient) &&
	       std::get<openai::EngineFailed>(failed).reason.contains("the cards disagree on ticket 7");
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto loaded = std::optional<tok::Tokenizer>{};
	auto suite = t::Suite{"openai.front"};
	auto const add_tok = [&](std::string_view name, auto fn) {
		suite.add(name, [&, name, fn](t::Context& ctx) {
			if (!loaded) {
				auto res = tok::load();
				if (!ctx.expect(res.has_value(), "tokenizer image loads")) { return; }
				loaded.emplace(std::move(*res));
			}
			ctx.expect(fn(*loaded), name);
		});
	};
	add_tok("fresh_prompts_render_seed_1", [](tok::Tokenizer const& tok) { return fresh_prompts_are_the_render(1, tok); });
	add_tok("fresh_prompts_render_seed_2", [](tok::Tokenizer const& tok) { return fresh_prompts_are_the_render(2, tok); });
	add_tok("continuations_sequence_then_turns_seed_1", [](tok::Tokenizer const& tok) { return continuations_are_the_sequence_then_the_turns(1, tok); });
	add_tok("continuations_sequence_then_turns_seed_2", [](tok::Tokenizer const& tok) { return continuations_are_the_sequence_then_the_turns(2, tok); });
	add_tok("matchers_start_from_compiled_grammar", matchers_start_from_the_compiled_grammar);
	add_tok("unconstrained_requests_skip_matcher_allocation", unconstrained_requests_skip_matcher_allocation);
	add_tok("replies_say_what_parser_says", replies_say_what_the_parser_says);
	add_tok("literal_tag_tokens_stay_content", literal_tag_tokens_stay_content_in_reply);
	add_tok("split_characters_arrive_whole", split_characters_arrive_whole);
	add_tok("typecomb_streams_raw_input", typecomb_streams_raw_input);
	add_tok("cut_calls_are_marked", cut_calls_are_marked);
	add_tok("reply_usage_of_projects_reasoning_for_cancel", reply_usage_of_projects_reasoning_for_cancel);
	suite.add("front_maps_engine_verdicts", [](t::Context& ctx) { ctx.expect(the_front_maps_the_engine(), "front maps verdicts"); });
	return suite.run(argc, argv);
}
