// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.json_model;
import engine.testing;

namespace {

namespace core = engine::core;
namespace json = engine::json;
namespace model = engine::json_model;

using model::array;
using model::boolean;
using model::integer;
using model::Model;
using model::null;
using model::object;
using model::real;
using model::signed_integer;
using model::text;
using Reader = json::Reader<json::request_bounds>;

constexpr auto status_names = std::array<std::string_view, 3>{"in_progress", "completed", "incomplete"};
constexpr auto effort_names = std::array<std::string_view, 4>{"none", "low", "high", "xhigh"};
constexpr auto role_names = std::array<std::string_view, 4>{"user", "assistant", "system", "developer"};
constexpr auto choice_names = std::array<std::string_view, 3>{"none", "auto", "required"};
constexpr auto lifecycle_names = std::array<std::string_view, 4>{"response.created", "response.in_progress", "response.completed", "response.incomplete"};
constexpr auto delta_names = std::array<std::string_view, 4>{
    "response.output_text.delta", "response.reasoning_text.delta", "response.function_call_arguments.delta", "response.custom_tool_call_input.delta",
};
constexpr auto done_names = std::array<std::string_view, 4>{
    "response.output_text.done", "response.reasoning_text.done", "response.function_call_arguments.done", "response.custom_tool_call_input.done",
};
constexpr auto done_members = std::array<std::string_view, 4>{"text", "text", "arguments", "input"};

template<class T, class Wrap>
[[nodiscard]] auto opt_model(std::optional<T> const& opt, Wrap const& wrap) -> Model { return opt ? wrap(*opt) : null(); }

[[nodiscard]] auto parsed(Reader& reader, std::string_view written) -> Model {
	auto read = model::read_model(reader, written);
	core::invariant(read.has_value());
	return *std::move(read);
}

[[nodiscard]] auto agrees(Reader& reader, std::string_view written, Model const& fixture) -> bool {
	auto const read = model::read_model(reader, written);
	if (!read || !model::same(model::canonical(*read), model::canonical(fixture))) {
		std::println("not as documented: {:?}", written);
		return false;
	}
	return true;
}

[[nodiscard]] auto random_output_item(std::mt19937_64& rng) -> json::OutputItem {
	auto constexpr statuses = std::array{json::ItemStatus::InProgress, json::ItemStatus::Completed, json::ItemStatus::Incomplete};
	auto const st = statuses[rng() % statuses.size()];
	switch (rng() % 4) {
	case 0: return json::ReasoningOutput{.id = model::random_id(rng, "rs_"), .text = model::random_text(rng, 30), .status = st};
	case 1: return json::MessageOutput{.id = model::random_id(rng, "msg_"), .text = model::random_text(rng, 30), .status = st};
	case 2: return json::FunctionCallOutput{.id = model::random_id(rng, "fc_"), .call_id = model::random_id(rng, "call_"), .name = model::random_text(rng, 8), .arguments = model::random_text(rng, 30), .status = st};
	default: return json::CustomCallOutput{.id = model::random_id(rng, "ctc_"), .call_id = model::random_id(rng, "call_"), .name = model::random_text(rng, 8), .input = model::random_text(rng, 30)};
	}
}

enum class Shown : std::uint8_t { Opening, Whole };

[[nodiscard]] auto part_fixture(json::PartKind kind, std::string_view written) -> Model {
	return kind == json::PartKind::OutputText
	           ? object({{"type", text("output_text")}, {"text", text(written)}, {"annotations", array({})}, {"logprobs", array({})}})
	           : object({{"type", text("reasoning_text")}, {"text", text(written)}});
}

[[nodiscard]] auto item_fixture(json::OutputItem const& item, Shown shown) -> Model {
	auto const whole = shown == Shown::Whole;
	auto const st = [whole](json::ItemStatus v) { return text(whole ? status_names[std::to_underlying(v)] : "in_progress"); };
	auto const pay = [whole](std::string_view s) { return text(whole ? s : std::string_view{}); };
	return core::match(
	    item,
	    [&](json::ReasoningOutput const& r) {
		    return object({{"id", text(r.id)}, {"type", text("reasoning")}, {"summary", array({})},
		                   {"content", array(whole ? model::Elements{part_fixture(json::PartKind::ReasoningText, r.text)} : model::Elements{})}, {"status", st(r.status)}});
	    },
	    [&](json::MessageOutput const& m) {
		    return object({{"id", text(m.id)}, {"type", text("message")}, {"role", text("assistant")}, {"status", st(m.status)},
		                   {"content", array(whole ? model::Elements{part_fixture(json::PartKind::OutputText, m.text)} : model::Elements{})}});
	    },
	    [&](json::FunctionCallOutput const& c) {
		    return object({{"id", text(c.id)}, {"type", text("function_call")}, {"call_id", text(c.call_id)}, {"name", text(c.name)}, {"arguments", pay(c.arguments)}, {"status", st(c.status)}});
	    },
	    [&](json::CustomCallOutput const& c) {
		    return object({{"id", text(c.id)}, {"type", text("custom_tool_call")}, {"call_id", text(c.call_id)}, {"name", text(c.name)}, {"input", pay(c.input)}});
	    });
}

[[nodiscard]] auto tool_fixture(json::Tool const& tool, Reader& reader) -> Model {
	return core::match(
	    tool.input,
	    [&](json::FunctionTool const& fn) {
		    return object({{"type", text("function")}, {"name", text(tool.name)}, {"description", opt_model(tool.description, text)},
		                   {"parameters", opt_model(fn.parameters, [&](json::JsonText const& p) { return parsed(reader, p.text()); })}, {"strict", boolean(true)}});
	    },
	    [&](json::CustomTool const& custom) {
		    auto m = model::Members{{"type", text("custom")}, {"name", text(tool.name)}};
		    if (tool.description) {
			    m.emplace_back("description", text(*tool.description));
		    }
		    auto const syntax_name = [](json::GrammarSyntax s) -> std::string_view {
			    switch (s) {
			    case json::GrammarSyntax::Lark: return "lark";
			    case json::GrammarSyntax::HadalLark: return "hadal-lark";
			    case json::GrammarSyntax::Regex: return "regex";
			    }
			    std::unreachable();
		    };
		    m.emplace_back("format", custom.grammar ? object({{"type", text("grammar")},
		                                                      {"syntax", text(syntax_name(custom.grammar->syntax))},
		                                                      {"definition", text(custom.grammar->definition)}})
		                                            : object({{"type", text("text")}}));
		    return object(std::move(m));
	    });
}

[[nodiscard]] auto random_response(std::mt19937_64& rng, Reader& scratch) -> json::Response {
	auto constexpr statuses = std::array{json::ResponseStatus::InProgress, json::ResponseStatus::Completed, json::ResponseStatus::Incomplete};
	auto meta_idx = std::size_t{0};
	auto usage = std::optional<json::Usage>{};
	if (model::coin(rng)) {
		auto const in = rng() % 300000;
		auto const out = rng() % 300000;
		usage = json::Usage{.input_tokens = in, .cached_tokens = in == 0 ? 0 : rng() % (in + 1), .output_tokens = out, .reasoning_tokens = out == 0 ? 0 : rng() % (out + 1)};
	}
	return json::Response{
	    .id = model::random_id(rng, "resp_"), .created_at = static_cast<std::int64_t>(rng() % 4000000000),
	    .completed_at = model::maybe(rng, static_cast<std::int64_t>(rng() % 4000000000)), .status = statuses[rng() % statuses.size()],
	    .instructions = model::maybe(rng, model::random_text(rng, 20)),
	    .metadata = model::random_vec(rng, 4, [&] { return json::MetadataPair{.key = std::format("k{}", ++meta_idx), .value = model::random_text(rng, 20)}; }),
	    .model = model::random_text(rng, 8),
	    .output = model::random_vec(rng, 5, [&] { return random_output_item(rng); }),
	    .tools = model::random_vec(rng, 3, [&] { return model::random_tool(rng, scratch); }),
	    .tool_choice = model::random_choice(rng), .temperature = static_cast<double>(rng() % 2001) / 1000.0,
	    .top_p = static_cast<double>(rng() % 1001) / 1000.0, .format = model::random_format(rng, scratch),
	    .effort = model::random_effort(rng), .max_output_tokens = model::maybe(rng, static_cast<std::int64_t>(rng() % 262145)),
	    .previous_response_id = model::maybe(rng, model::random_id(rng, "resp_")),
	    .storage = model::coin(rng) ? json::Storage::Stored : json::Storage::Unstored, .usage = usage,
	};
}

[[nodiscard]] auto response_fixture(json::Response const& resp, Reader& reader) -> Model {
	auto metadata = model::Members{};
	for (auto const& pair : resp.metadata) {
		metadata.emplace_back(pair.key, text(pair.value));
	}
	auto output = model::Elements{};
	for (auto const& item : resp.output) {
		output.push_back(item_fixture(item, Shown::Whole));
	}
	auto tools = model::Elements{};
	for (auto const& tool : resp.tools) {
		tools.push_back(tool_fixture(tool, reader));
	}
	auto choice = core::match(
	    resp.tool_choice,
	    [](json::ToolChoiceMode mode) { return text(choice_names[std::to_underlying(mode)]); },
	    [](json::ForcedFunction const& fn) { return object({{"type", text("function")}, {"name", text(fn.name)}}); },
	    [](json::ForcedCustom const& c) { return object({{"type", text("custom")}, {"name", text(c.name)}}); });
	auto fmt = core::match(
	    resp.format,
	    [](json::TextFormatMode mode) { return object({{"type", text(mode == json::TextFormatMode::Text ? "text" : "json_object")}}); },
	    [&](json::JsonSchemaFormat const& s) {
		    auto m = model::Members{{"type", text("json_schema")}, {"name", text(s.name)}, {"schema", parsed(reader, s.schema.text())}, {"strict", boolean(true)}};
		    if (s.description) {
			    m.emplace_back("description", text(*s.description));
		    }
		    return object(std::move(m));
	    });
	auto usage = opt_model(resp.usage, [](json::Usage const& u) {
		return object({{"input_tokens", integer(u.input_tokens)},
		               {"input_tokens_details", object({{"cached_tokens", integer(u.cached_tokens)}, {"cache_write_tokens", integer(0)}})},
		               {"output_tokens", integer(u.output_tokens)}, {"output_tokens_details", object({{"reasoning_tokens", integer(u.reasoning_tokens)}})},
		               {"total_tokens", integer(u.input_tokens + u.output_tokens)}});
	});
	return object({
	    {"id", text(resp.id)}, {"object", text("response")}, {"created_at", signed_integer(resp.created_at)},
	    {"completed_at", opt_model(resp.completed_at, signed_integer)}, {"status", text(status_names[std::to_underlying(resp.status)])},
	    {"error", null()},
	    {"incomplete_details", resp.status == json::ResponseStatus::Incomplete ? object({{"reason", text("max_output_tokens")}}) : null()},
	    {"instructions", opt_model(resp.instructions, text)}, {"metadata", object(std::move(metadata))}, {"model", text(resp.model)},
	    {"output", array(std::move(output))}, {"parallel_tool_calls", boolean(true)}, {"temperature", real(resp.temperature)},
	    {"tool_choice", std::move(choice)}, {"tools", array(std::move(tools))}, {"top_p", real(resp.top_p)}, {"background", boolean(false)},
	    {"max_output_tokens", opt_model(resp.max_output_tokens, signed_integer)}, {"previous_response_id", opt_model(resp.previous_response_id, text)},
	    {"reasoning", object({{"effort", text(effort_names[std::to_underlying(resp.effort)])}, {"summary", null()}})},
	    {"service_tier", text("default")}, {"store", boolean(resp.storage == json::Storage::Stored)},
	    {"text", object({{"format", std::move(fmt)}, {"verbosity", text("medium")}})},
	    {"top_logprobs", integer(0)}, {"truncation", text("disabled")}, {"usage", std::move(usage)},
	});
}

[[nodiscard]] auto responses_as_documented(std::uint64_t seed, std::size_t count) -> bool {
	auto rng = engine::testing::generator(seed);
	auto reader = model::make_reader();
	auto scratch = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const resp = random_response(rng, *scratch);
		auto const written = json::encode(resp);
		auto buffer = json::Buffer{written.size()};
		if (!json::append(buffer, resp) || buffer.text() != written || !agrees(*reader, written, response_fixture(resp, *reader))) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] auto events_as_documented(std::uint64_t seed, std::size_t count) -> bool {
	auto rng = engine::testing::generator(seed);
	auto reader = model::make_reader();
	auto scratch = model::make_reader();
	auto constexpr streams = std::array{json::Stream::OutputText, json::Stream::ReasoningText, json::Stream::Arguments, json::Stream::CustomInput};
	auto constexpr lifecycles = std::array{json::Lifecycle::Created, json::Lifecycle::InProgress, json::Lifecycle::Completed, json::Lifecycle::Incomplete};
	auto const check_ev = [&](json::StreamEvent const& event, std::uint64_t seq, std::string_view type, model::Members extra) {
		extra.emplace_back("type", text(type));
		extra.emplace_back("sequence_number", integer(seq));
		auto const size = json::measure(event, seq);
		auto buf = json::Buffer{size};
		if (!json::append(buf, event, seq) || buf.text().size() != size || !agrees(*reader, buf.text(), object(std::move(extra)))) {
			return false;
		}
		auto short_buf = json::Buffer{1 + static_cast<std::size_t>(rng() % size)};
		short_buf.put("x");
		auto const refused = json::append(short_buf, event, seq);
		return !refused && short_buf.text() == "x" && refused.error().needed == size;
	};
	auto const text_fields = [](json::Stream s, std::string_view id, std::uint32_t idx, std::string_view key, std::string_view body) {
		auto m = model::Members{{"item_id", text(id)}, {"output_index", integer(idx)}, {std::string{key}, text(body)}};
		if (s == json::Stream::OutputText || s == json::Stream::ReasoningText) {
			m.emplace_back("content_index", integer(0));
		}
		if (s == json::Stream::OutputText) {
			m.emplace_back("logprobs", array({}));
		}
		return m;
	};
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const seq = rng() % 100000;
		auto const idx = static_cast<std::uint32_t>(rng() % 100);
		auto const item_id = model::random_id(rng, "item_");
		auto const piece = model::random_text(rng, 30);
		auto ok = true;
		switch (rng() % 9) {
		case 0:
		case 8: {
			auto const resp = random_response(rng, *scratch);
			auto fix = response_fixture(resp, *reader);
			if (auto const w = rng() % lifecycles.size(); model::coin(rng)) {
				ok = check_ev(json::ResponseEvent{.lifecycle = lifecycles[w], .response = resp}, seq, lifecycle_names[w], {{"response", std::move(fix)}});
			} else {
				auto const code = model::random_text(rng, 10);
				for (auto& [k, v] : std::get<model::Members>(fix.value)) {
					if (k == "status") { v = text("failed"); }
					else if (k == "error") { v = object({{"code", text(code)}, {"message", text(piece)}}); }
					else if (k == "incomplete_details") { v = null(); }
				}
				ok = check_ev(json::FailedEvent{.response = resp, .failure = {.code = code, .message = piece}}, seq, "response.failed", {{"response", std::move(fix)}});
			}
			break;
		}
		case 1:
		case 2: {
			auto const added = model::coin(rng);
			auto const it = random_output_item(rng);
			auto const ev = added ? json::StreamEvent{json::ItemAdded{.output_index = idx, .item = it}} : json::StreamEvent{json::ItemDone{.output_index = idx, .item = it}};
			ok = check_ev(ev, seq, added ? "response.output_item.added" : "response.output_item.done",
			              {{"output_index", integer(idx)}, {"item", item_fixture(it, added ? Shown::Opening : Shown::Whole)}});
			break;
		}
		case 3:
		case 4: {
			auto const kind = model::coin(rng) ? json::PartKind::OutputText : json::PartKind::ReasoningText;
			auto const added = model::coin(rng);
			auto const ev = added ? json::StreamEvent{json::PartAdded{.item_id = item_id, .output_index = idx, .kind = kind}}
			                      : json::StreamEvent{json::PartDone{.item_id = item_id, .output_index = idx, .kind = kind, .text = piece}};
			ok = check_ev(ev, seq, added ? "response.content_part.added" : "response.content_part.done",
			              {{"item_id", text(item_id)}, {"output_index", integer(idx)}, {"content_index", integer(0)},
			               {"part", part_fixture(kind, added ? std::string_view{} : std::string_view{piece})}});
			break;
		}
		case 5:
		case 6: {
			auto const s = streams[rng() % streams.size()];
			auto const si = std::to_underlying(s);
			auto const is_delta = model::coin(rng);
			auto const ev = is_delta ? json::StreamEvent{json::TextDelta{.stream = s, .item_id = item_id, .output_index = idx, .delta = piece}}
			                         : json::StreamEvent{json::TextDone{.stream = s, .item_id = item_id, .output_index = idx, .text = piece}};
			ok = check_ev(ev, seq, is_delta ? delta_names[si] : done_names[si], text_fields(s, item_id, idx, is_delta ? "delta" : done_members[si], piece));
			break;
		}
		default: {
			auto const code = model::random_text(rng, 10);
			auto const param = model::maybe(rng, model::random_text(rng, 10));
			ok = check_ev(json::ErrorEvent{.code = code, .message = piece, .param = param ? std::optional<std::string_view>{*param} : std::nullopt},
			              seq, "error", {{"code", text(code)}, {"message", text(piece)}, {"param", opt_model(param, text)}});
			break;
		}
		}
		if (!ok) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] auto input_items_as_documented(std::uint64_t seed, std::size_t count) -> bool {
	auto rng = engine::testing::generator(seed);
	auto reader = model::make_reader();
	auto scratch = model::make_reader();
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const page = model::random_vec(rng, 5, [&] {
			return json::StoredInput{.id = model::random_id(rng, "item_"), .item = model::random_input_item(rng, *scratch)};
		});
		auto data = model::Elements{};
		for (auto const& stored : page) {
			auto const id = std::pair<std::string, Model>{"id", text(stored.id)};
			data.push_back(core::match(
			    stored.item,
			    [&](json::MessageItem const& m) {
				    auto p = m.role == json::Role::Assistant ? object({{"type", text("output_text")}, {"text", text(m.text)}, {"annotations", array({})}})
				                                             : object({{"type", text("input_text")}, {"text", text(m.text)}});
				    return object({id, {"type", text("message")}, {"role", text(role_names[std::to_underlying(m.role)])}, {"status", text("completed")}, {"content", array({std::move(p)})}});
			    },
			    [&](json::FunctionCallItem const& c) { return object({id, {"type", text("function_call")}, {"call_id", text(c.call_id)}, {"name", text(c.name)}, {"arguments", text(c.arguments.text())}, {"status", text("completed")}}); },
			    [&](json::FunctionOutputItem const& o) { return object({id, {"type", text("function_call_output")}, {"call_id", text(o.call_id)}, {"output", text(o.output)}, {"status", text("completed")}}); },
			    [&](json::CustomCallItem const& c) { return object({id, {"type", text("custom_tool_call")}, {"call_id", text(c.call_id)}, {"name", text(c.name)}, {"input", text(c.input)}}); },
			    [&](json::CustomOutputItem const& o) { return object({id, {"type", text("custom_tool_call_output")}, {"call_id", text(o.call_id)}, {"output", text(o.output)}}); },
			    [&](json::ReasoningItem const& r) { return object({id, {"type", text("reasoning")}, {"summary", array({})}, {"content", array({part_fixture(json::PartKind::ReasoningText, r.text)})}}); }));
		}
		auto const more = model::coin(rng);
		auto const fixture = object({{"object", text("list")}, {"data", array(std::move(data))},
		                             {"first_id", page.empty() ? null() : text(page.front().id)},
		                             {"last_id", page.empty() ? null() : text(page.back().id)}, {"has_more", boolean(more)}});
		if (!agrees(*reader, json::encode_input_items(page, more), fixture)) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] auto deletion_as_documented() -> bool {
	auto reader = model::make_reader();
	return agrees(*reader, json::encode_deleted("resp_0123"), object({{"id", text("resp_0123")}, {"object", text("response.deleted")}, {"deleted", boolean(true)}}));
}

[[nodiscard]] auto chat_completion_and_chunks_as_documented() -> bool {
	auto reader = model::make_reader();
	auto const usage = json::Usage{.input_tokens = 10, .cached_tokens = 3, .output_tokens = 8, .reasoning_tokens = 2};
	auto const usage_model = object({{"prompt_tokens", integer(10)}, {"completion_tokens", integer(8)}, {"total_tokens", integer(18)},
	                                 {"prompt_tokens_details", object({{"cached_tokens", integer(3)}})},
	                                 {"completion_tokens_details", object({{"reasoning_tokens", integer(2)}})}});
	auto const envelope = [](std::string_view obj, Model choices, std::optional<Model> u) {
		auto m = model::Members{{"id", text("chatcmpl_abc")}, {"object", text(obj)}, {"created", signed_integer(1700000000)},
		                        {"model", text("Qwen4-35B-A3B")}, {"choices", std::move(choices)}};
		if (u) {
			m.emplace_back("usage", std::move(*u));
		}
		return object(std::move(m));
	};
	auto const completion = json::ChatCompletion{
	    .id = "chatcmpl_abc", .created = 1700000000, .model = "Qwen4-35B-A3B", .reasoning_content = "step 1", .content = std::nullopt,
	    .tool_calls = {json::ChatCompletionToolCall{.id = "call_1", .name = "get_weather", .arguments = R"({"city": "Oslo"})"}},
	    .finish_reason = json::FinishReason::ToolCalls, .usage = usage,
	};
	auto const whole = envelope(
	    "chat.completion",
	    array({object({{"index", integer(0)},
	                   {"message", object({{"role", text("assistant")}, {"content", null()}, {"reasoning_content", text("step 1")},
	                                       {"tool_calls", array({object({{"id", text("call_1")}, {"type", text("function")},
	                                                                     {"function", object({{"name", text("get_weather")}, {"arguments", text(R"({"city": "Oslo"})")}})}})})}})},
	                   {"logprobs", null()}, {"finish_reason", text("tool_calls")}})}),
	    usage_model);
	auto const encoded = json::encode(completion);
	auto buffer = json::Buffer{encoded.size()};
	if (!json::append(buffer, completion) || buffer.text() != encoded || !agrees(*reader, encoded, whole)) {
		return false;
	}
	auto const check_chunk = [&](json::ChatChunkDelta delta, Model const& expected) {
		auto const chunk = json::ChatCompletionChunk{.id = "chatcmpl_abc", .created = 1700000000, .model = "Qwen4-35B-A3B", .delta = delta};
		auto const size = json::measure(chunk);
		auto buf = json::Buffer{size};
		auto const out = json::encode(chunk);
		return json::append(buf, chunk).has_value() && buf.text() == out && out.size() == size && agrees(*reader, out, expected);
	};
	auto const wrap = [&](Model delta, Model finish) {
		return envelope("chat.completion.chunk", array({object({{"index", integer(0)}, {"delta", std::move(delta)}, {"logprobs", null()}, {"finish_reason", std::move(finish)}})}), std::nullopt);
	};
	return check_chunk(json::ChatRoleDelta{}, wrap(object({{"role", text("assistant")}, {"content", text("")}}), null())) &&
	       check_chunk(json::ChatReasoningDelta{.text = "hmm"}, wrap(object({{"reasoning_content", text("hmm")}}), null())) &&
	       check_chunk(json::ChatContentDelta{.text = "hi"}, wrap(object({{"content", text("hi")}}), null())) &&
	       check_chunk(json::ChatToolCallStartDelta{.index = 0, .id = "call_1", .name = "fn"},
	                   wrap(object({{"tool_calls", array({object({{"index", integer(0)}, {"id", text("call_1")}, {"type", text("function")}, {"function", object({{"name", text("fn")}, {"arguments", text("")}})}})})}}), null())) &&
	       check_chunk(json::ChatToolCallArgumentsDelta{.index = 0, .arguments = R"({"a":)"},
	                   wrap(object({{"tool_calls", array({object({{"index", integer(0)}, {"function", object({{"arguments", text(R"({"a":)")}})}})})}}), null())) &&
	       check_chunk(json::ChatFinishDelta{.finish_reason = json::FinishReason::Stop}, wrap(object({}), text("stop"))) &&
	       check_chunk(json::ChatUsageDelta{.usage = usage}, envelope("chat.completion.chunk", array({}), usage_model)) &&
	       json::chat_stream_done == "[DONE]";
}

[[nodiscard]] auto chat_logprobs_as_documented() -> bool {
	auto reader = model::make_reader();
	auto const usage = json::Usage{.input_tokens = 4, .cached_tokens = 0, .output_tokens = 2, .reasoning_tokens = 0};
	auto const usage_model = object({{"prompt_tokens", integer(4)}, {"completion_tokens", integer(2)}, {"total_tokens", integer(6)},
	                                 {"prompt_tokens_details", object({{"cached_tokens", integer(0)}})},
	                                 {"completion_tokens_details", object({{"reasoning_tokens", integer(0)}})}});
	auto const items = std::vector<json::TokenLogprob>{
	    {.token = "é\n", .logprob = -0.25, .bytes = {0xc3, 0xa9, 0x0a}, .top_logprobs = {
	         {.token = "é\n", .logprob = -0.25, .bytes = {0xc3, 0xa9, 0x0a}, .token_id = 15339},
	         {.token = "e", .logprob = -1.5, .bytes = {0x65}, .token_id = std::nullopt},
	     }},
	    {.token = "ok", .logprob = 0.0, .bytes = {}, .top_logprobs = {}},
	};
	if (items[0] == items[1] || items[0].top_logprobs[0] == items[0].top_logprobs[1]) { return false; }
	auto const lp_model = object({{"content", array({
	    object({{"token", text("é\n")}, {"logprob", real(-0.25)}, {"bytes", array({integer(195), integer(169), integer(10)})},
	            {"top_logprobs", array({
	                object({{"token", text("é\n")}, {"logprob", real(-0.25)}, {"bytes", array({integer(195), integer(169), integer(10)})}, {"token_id", integer(15339)}}),
	                object({{"token", text("e")}, {"logprob", real(-1.5)}, {"bytes", array({integer(101)})}}),
	            })}}),
	    object({{"token", text("ok")}, {"logprob", real(0.0)}, {"bytes", array({})}, {"top_logprobs", array({})}}),
	})}});
	auto const check_whole = [&](std::optional<std::vector<json::TokenLogprob>> lp, Model expected_lp) {
		auto const comp = json::ChatCompletion{
		    .id = "chatcmpl_lp", .created = 1700000001, .model = "Qwen4-35B-A3B", .reasoning_content = std::nullopt,
		    .content = "é\nok", .tool_calls = {}, .finish_reason = json::FinishReason::Stop, .usage = usage, .logprobs = std::move(lp),
		};
		auto const encoded = json::encode(comp);
		auto fit = json::Buffer{encoded.size()};
		auto small = json::Buffer{encoded.size() - 1};
		auto const rejected = json::append(small, comp);
		auto const fixture = object({
		    {"id", text("chatcmpl_lp")}, {"object", text("chat.completion")}, {"created", signed_integer(1700000001)},
		    {"model", text("Qwen4-35B-A3B")}, {"usage", usage_model},
		    {"choices", array({object({{"index", integer(0)}, {"message", object({{"role", text("assistant")}, {"content", text("é\nok")}})},
		                               {"logprobs", std::move(expected_lp)}, {"finish_reason", text("stop")}})})},
		});
		return json::append(fit, comp).has_value() && fit.text() == encoded && !rejected && small.text().empty() &&
		       rejected.error().needed == encoded.size() && agrees(*reader, encoded, fixture);
	};
	auto const check_chunk = [&](std::optional<std::span<json::TokenLogprob const>> lp, Model expected_lp) {
		auto const chunk = json::ChatCompletionChunk{
		    .id = "chatcmpl_lp", .created = 1700000001, .model = "Qwen4-35B-A3B",
		    .delta = json::ChatContentDelta{.text = "é\n"}, .logprobs = lp,
		};
		auto const size = json::measure(chunk);
		auto const out = json::encode(chunk);
		auto fit = json::Buffer{size};
		auto small = json::Buffer{size - 1};
		auto const rejected = json::append(small, chunk);
		auto const fixture = object({
		    {"id", text("chatcmpl_lp")}, {"object", text("chat.completion.chunk")}, {"created", signed_integer(1700000001)},
		    {"model", text("Qwen4-35B-A3B")},
		    {"choices", array({object({{"index", integer(0)}, {"delta", object({{"content", text("é\n")}})},
		                               {"logprobs", std::move(expected_lp)}, {"finish_reason", null()}})})},
		});
		return out.size() == size && json::append(fit, chunk).has_value() && fit.text() == out && !rejected &&
		       small.text().empty() && rejected.error().needed == size && agrees(*reader, out, fixture);
	};
	return check_whole(items, lp_model) && check_whole(std::vector<json::TokenLogprob>{}, object({{"content", array({})}})) &&
	       check_chunk(std::span<json::TokenLogprob const>{items}, lp_model) &&
	       check_chunk(std::span<json::TokenLogprob const>{}, object({{"content", array({})}}));
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	return t::run(argc, argv, "json.response",
	              {
	                  t::test("responses_as_documented_seed_1", [](t::Context& ctx) { ctx.expect(responses_as_documented(1, 2000), "responses match documented schema"); }),
	                  t::test("events_as_documented_seed_2", [](t::Context& ctx) { ctx.expect(events_as_documented(2, 4000), "stream events match documented schema"); }),
	                  t::test("input_items_as_documented_seed_3", [](t::Context& ctx) { ctx.expect(input_items_as_documented(3, 2000), "input item list matches documented schema"); }),
	                  t::test("deletion_as_documented", [](t::Context& ctx) { ctx.expect(deletion_as_documented(), "deletion matches documented schema"); }),
	                  t::test("chat_completion_and_chunks_as_documented", [](t::Context& ctx) { ctx.expect(chat_completion_and_chunks_as_documented(), "chat completion and chunks match documented schemas"); }),
	                  t::test("chat_logprobs_as_documented", [](t::Context& ctx) { ctx.expect(chat_logprobs_as_documented(), "chat completion and chunk logprobs match documented schemas"); }),
	              });
}
