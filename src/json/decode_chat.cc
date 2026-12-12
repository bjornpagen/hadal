// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:decode_chat;

import std;
import engine.core;
import :core;
import :read;
import :schema;
import :decode_common;

namespace engine::json {

inline constexpr auto chat_unsupported_parts = std::to_array<std::string_view>({"image_url", "input_audio", "file", "refusal"});
inline constexpr auto chat_tolerated = std::to_array<Tolerated>({
    {.name = "frequency_penalty", .neutral = Neutral::Zero},   {.name = "presence_penalty", .neutral = Neutral::Zero},
    {.name = "parallel_tool_calls", .neutral = Neutral::True}, {.name = "service_tier", .neutral = Neutral::OrdinaryTier},
    {.name = "store", .neutral = Neutral::False},              {.name = "user", .neutral = Neutral::AnyString},
    {.name = "logit_bias", .neutral = Neutral::Null},          {.name = "prediction", .neutral = Neutral::Null},
    {.name = "audio", .neutral = Neutral::Null},               {.name = "web_search_options", .neutral = Neutral::Null},
    {.name = "metadata", .neutral = Neutral::Null},            {.name = "n", .neutral = Neutral::One},
});

[[nodiscard]] auto chat_content(Body& value) -> Decoded<std::string> {
	return kind_of(value).and_then([&value](Kind kind) -> Decoded<std::string> {
		if (kind == Kind::String) {
			return text(value);
		}
		if (kind != Kind::Array) {
			return refuse(WrongShape{.expected = Expected::Content, .found = kind});
		}
		auto joined = std::string{};
		return each_element(value, [&joined](std::size_t, Body& element) -> Decoded<void> {
			auto body = std::optional<std::string>{};
			auto seen = std::vector<std::string>{};
			return read_typed(element, seen, defer_unknown, field("text", body, read_text)).and_then([&](std::string const& req_type) -> Decoded<void> {
				if (req_type != "text") {
					return refuse_type(chat_unsupported_parts, req_type);
				}
				auto constexpr part_fields = std::to_array<std::string_view>({"type", "text"});
				return check_allowed(seen, part_fields)
				    .and_then([&] { return require(body, "text"); })
				    .transform([&joined](std::string const& req_body) { joined += req_body; });
			});
		}).transform([&joined] { return std::move(joined); });
	});
}

[[nodiscard]] auto chat_tool_call(Body& value, Fragments& fragments) -> Decoded<ChatToolCall> {
	auto call_id = std::optional<std::string>{};
	auto type = std::optional<std::string>{};
	auto fn_name = std::optional<std::string>{};
	auto fn_args = std::optional<JsonText>{};
	if (auto const ok = read_object(
	        value, reject_unknown, field("id", call_id, read_text), field("type", type, read_text),
	        on_field("function", [&](Body& member) {
		        return read_object(
		            member, reject_unknown, field("name", fn_name, read_text),
		            on_field("arguments", [&](Body& inner) { return assign(fn_args, inner, [&](Body& v) { return parse_arguments(v, fragments); }); }));
	        }));
	    !ok) {
		return std::unexpected(ok.error());
	}
	return require(call_id, "id").and_then([&](std::string req_id) {
		return require(type, "type").and_then([&, cid = std::move(req_id)](std::string const& req_type) mutable -> Decoded<ChatToolCall> {
			if (req_type != "function") {
				return refuse_at("type", Violation::UnknownValue);
			}
			if (!fn_name || !fn_args) {
				return refuse_at("function", Violation::MissingField);
			}
			return ChatToolCall{.id = std::move(cid), .name = std::move(*fn_name), .arguments = std::move(*fn_args)};
		});
	});
}

[[nodiscard]] auto chat_message(Body& value, Fragments& fragments) -> Decoded<ChatMessage> {
	auto role = std::optional<std::string>{};
	auto content = std::optional<std::string>{};
	auto reasoning = std::optional<std::string>{};
	auto tool_call_id = std::optional<std::string>{};
	auto tool_calls = std::vector<ChatToolCall>{};
	auto seen = std::vector<std::string>{};
	if (auto const ok = read_deferred(
	        value, seen, defer_unknown, field("role", role, read_text), opt_field("content", content, chat_content),
	        opt_field("reasoning_content", reasoning, read_text), field("tool_call_id", tool_call_id, read_text),
	        opt_list_field("tool_calls", tool_calls, [&](Body& e) { return chat_tool_call(e, fragments); }),
	        on_field("name", [](Body& m) { return neutral(m, Neutral::AnyString); }),
	        on_field("refusal", [](Body& m) { return neutral(m, Neutral::Null); }));
	    !ok) {
		return std::unexpected(ok.error());
	}
	return require(role, "role").and_then([&](std::string const& req_role) -> Decoded<ChatMessage> {
		auto constexpr basic_fields = std::to_array<std::string_view>({"role", "content", "name"});
		auto constexpr asst_fields = std::to_array<std::string_view>({"role", "content", "reasoning_content", "tool_calls", "name", "refusal"});
		auto constexpr tool_fields = std::to_array<std::string_view>({"role", "content", "tool_call_id", "name"});
		if (req_role == "system" || req_role == "developer" || req_role == "user") {
			return check_allowed(seen, basic_fields)
			    .and_then([&] { return require(content, "content"); })
			    .transform([&req_role](std::string req_content) -> ChatMessage {
				    return req_role == "user"
				               ? ChatMessage{ChatUserMessage{.text = std::move(req_content)}}
				               : ChatMessage{ChatSystemMessage{.role = req_role == "system" ? Role::System : Role::Developer, .text = std::move(req_content)}};
			    });
		}
		if (req_role == "assistant") {
			return check_allowed(seen, asst_fields).transform([&] -> ChatMessage {
				return ChatAssistantMessage{.reasoning = std::move(reasoning).value_or(std::string{}),
				                            .content = std::move(content).value_or(std::string{}),
				                            .tool_calls = std::move(tool_calls)};
			});
		}
		if (req_role == "tool") {
			return check_allowed(seen, tool_fields)
			    .and_then([&] { return require(tool_call_id, "tool_call_id"); })
			    .and_then([&](std::string req_id) {
				    return require(content, "content").transform([cid = std::move(req_id)](std::string req_content) mutable -> ChatMessage {
					    return ChatToolMessage{.tool_call_id = std::move(cid), .content = std::move(req_content)};
				    });
			    });
		}
		return refuse_at("role", Violation::UnknownValue);
	});
}

[[nodiscard]] auto chat_tool(Body& value) -> Decoded<Tool> {
	auto type = std::optional<std::string>{};
	auto fn = std::optional<NamedSchemaDraft>{};
	auto const read_fn = [](Body& member) { return decode_named_schema(member, "parameters"); };
	if (auto const ok = read_object(value, reject_unknown, field("type", type, read_text), field("function", fn, read_fn)); !ok) {
		return std::unexpected(ok.error());
	}
	return require(type, "type").and_then([&](std::string const& req_type) -> Decoded<Tool> {
		if (req_type != "function") {
			return refuse_type(unsupported_tool_types, req_type);
		}
		return require(fn, "function").and_then([](NamedSchemaDraft req_fn) -> Decoded<Tool> {
			if (!req_fn.name) {
				return refuse_nested("function", "name", Violation::MissingField);
			}
			return Tool{.name = std::move(*req_fn.name), .description = std::move(req_fn.description), .input = FunctionTool{.parameters = std::move(req_fn.schema)}};
		});
	});
}

[[nodiscard]] auto chat_stop(Body& value) -> Decoded<std::vector<std::string>> {
	auto const non_empty = [](Body& item) -> Decoded<std::string> {
		return text(item).and_then([](std::string read) -> Decoded<std::string> {
			return read.empty() ? refuse(Violation::UnknownValue) : Decoded<std::string>{std::move(read)};
		});
	};
	return kind_of(value).and_then([&](Kind kind) -> Decoded<std::vector<std::string>> {
		if (kind == Kind::String) {
			return non_empty(value).transform([](std::string s) { return std::vector<std::string>{std::move(s)}; });
		}
		if (kind != Kind::Array) {
			return refuse(WrongShape{.expected = Expected::Stop, .found = kind});
		}
		auto sequences = std::vector<std::string>{};
		return clear_too_many(each_element(value, [&](std::size_t, Body& element) -> Decoded<void> {
			if (sequences.size() == max_stop_sequences) {
				return refuse(TooMany{.limit = max_stop_sequences});
			}
			return non_empty(element).transform([&](std::string s) { sequences.push_back(std::move(s)); });
		})).transform([&sequences] { return std::move(sequences); });
	});
}

[[nodiscard]] auto chat_stream_options(Body& value) -> Decoded<IncludeUsage> {
	auto include_flag = std::optional<bool>{};
	return read_object(value, reject_unknown, opt_field("include_usage", include_flag, read_bool),
	                   on_field("include_obfuscation", [](Body& m) { return neutral(m, Neutral::False); }))
	    .transform([&include_flag] { return include_flag.value_or(false) ? IncludeUsage::Yes : IncludeUsage::No; });
}

[[nodiscard]] auto decode_chat_body(Body& root, Fragments& fragments) -> Decoded<ChatCompletionRequest> {
	auto model = std::optional<std::string>{};
	auto messages = std::optional<std::vector<ChatMessage>>{};
	auto tools = std::vector<Tool>{};
	auto choice = std::optional<ToolChoice>{};
	auto format = std::optional<TextFormat>{};
	auto chosen_effort = std::optional<Effort>{};
	auto max_tokens = std::optional<std::int64_t>{};
	auto max_completion_tokens = std::optional<std::int64_t>{};
	auto temperature = std::optional<double>{};
	auto top_p = std::optional<double>{};
	auto seed = std::optional<std::int64_t>{};
	auto stream = std::optional<bool>{};
	auto stream_opts = std::optional<IncludeUsage>{};
	auto stop_sequences = std::optional<std::vector<std::string>>{};
	auto logprobs = std::optional<bool>{};
	auto top_logprobs = std::optional<std::int64_t>{};
	auto const read_choice = [](Body& v) { return decode_tool_choice(v, ApiDialect::Chat); };
	auto const read_format = [](Body& v) { return decode_text_format(v, ApiDialect::Chat); };
	auto const read_effort = [](Body& v) { return decode_effort(v, ApiDialect::Chat); };
	if (auto const ok = read_object(
	        root, tolerated_fallback<UnknownPolicy::Reject>(chat_tolerated), field("model", model, read_text),
	        list_field("messages", messages, [&](Body& e) { return chat_message(e, fragments); }),
	        opt_list_field("tools", tools, chat_tool), opt_field("tool_choice", choice, read_choice),
	        opt_field("response_format", format, read_format), opt_field("reasoning_effort", chosen_effort, read_effort),
	        opt_field("max_tokens", max_tokens, read_int), opt_field("max_completion_tokens", max_completion_tokens, read_int),
	        opt_field("temperature", temperature, read_real), opt_field("top_p", top_p, read_real), opt_field("seed", seed, read_int),
	        opt_field("stop", stop_sequences, chat_stop), opt_field("stream", stream, read_bool),
	        opt_field("stream_options", stream_opts, chat_stream_options), opt_field("logprobs", logprobs, read_bool),
	        opt_field("top_logprobs", top_logprobs, read_int));
	    !ok) {
		return std::unexpected(ok.error());
	}
	return require(messages, "messages").and_then([&](std::vector<ChatMessage> req_messages) -> Decoded<ChatCompletionRequest> {
		if (max_tokens && max_completion_tokens) {
			return refuse_at("max_completion_tokens", Conflict{.other = "max_tokens"});
		}
		if (!stream.value_or(false) && stream_opts) {
			return refuse_at("stream_options", Conflict{.other = "stream"});
		}
		if (!logprobs.value_or(false) && top_logprobs) {
			return refuse_at("top_logprobs", Conflict{.other = "logprobs"});
		}
		auto const delivery = stream.value_or(false) ? Delivery::Stream : Delivery::Whole;
		return ChatCompletionRequest{
		    .model = std::move(model),
		    .messages = std::move(req_messages),
		    .tools = std::move(tools),
		    .tool_choice = std::move(choice).value_or(ToolChoice{ToolChoiceMode::Auto}),
		    .format = std::move(format).value_or(TextFormat{TextFormatMode::Text}),
		    .effort = chosen_effort.value_or(Effort::High),
		    .max_completion_tokens = max_tokens ? max_tokens : max_completion_tokens,
		    .limit_field = max_tokens ? TokenLimitField::MaxTokens : TokenLimitField::MaxCompletionTokens,
		    .temperature = temperature,
		    .top_p = top_p,
		    .seed = seed,
		    .stop = std::move(stop_sequences).value_or(std::vector<std::string>{}),
		    .delivery = delivery,
		    .include_usage = delivery == Delivery::Stream ? stream_opts.value_or(IncludeUsage::No) : IncludeUsage::No,
		    .logprobs = logprobs.value_or(false) ? Logprobs::On : Logprobs::Off,
		    .top_logprobs = top_logprobs,
		};
	});
}

export struct DecodeChatBody {
	[[nodiscard]] auto operator()(Body& root, Fragments& fragments) const -> Decoded<ChatCompletionRequest> { return decode_chat_body(root, fragments); }
};

/** Decodes `POST /v1/chat/completions` JSON bodies into `ChatCompletionRequest`, failing closed at the first fault. */
export using ChatRequestDecoder = BodyDecoder<ChatCompletionRequest, DecodeChatBody>;

}
