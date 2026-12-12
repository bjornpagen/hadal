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
			return read_text(value);
		}
		if (kind != Kind::Array) {
			return refuse(WrongShape{.expected = Expected::Content, .found = kind});
		}
		auto joined = std::string{};
		return each_element(value, [&joined](std::size_t, Body& element) -> Decoded<void> {
			auto body = std::optional<std::string_view>{};
			auto seen = std::vector<std::string_view>{};
			return read_typed(element, seen, defer_unknown, field("text", body, read_view)).and_then([&](std::string_view req_type) -> Decoded<void> {
				if (req_type != "text") {
					return refuse_type(chat_unsupported_parts, req_type);
				}
				auto constexpr part_fields = std::to_array<std::string_view>({"type", "text"});
				return check_allowed(seen, part_fields)
				    .and_then([&] { return require(body, "text"); })
				    .transform([&joined](std::string_view req_body) { joined += req_body; });
			});
		}).transform([&joined] { return std::move(joined); });
	});
}

[[nodiscard]] auto chat_tool_call(Body& value, Fragments& fragments) -> Decoded<ChatToolCall> {
	auto call_id = std::optional<std::string>{};
	auto type = std::optional<std::string_view>{};
	auto fn_name = std::optional<std::string>{};
	auto fn_args = std::optional<JsonText>{};
	if (auto const ok = read_object(
	        value, reject_unknown, field("id", call_id, read_text), field("type", type, read_view),
	        on_field("function", [&](Body& member) {
		        return read_object(
		            member, reject_unknown, field("name", fn_name, read_text),
		            field("arguments", fn_args, [&](Body& inner) { return parse_arguments(inner, fragments); }));
	        }));
	    !ok) {
		return std::unexpected(ok.error());
	}
	return require(call_id, "id").and_then([&](std::string req_id) {
		return require(type, "type").and_then([&, cid = std::move(req_id)](std::string_view req_type) mutable -> Decoded<ChatToolCall> {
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
	auto role = std::optional<std::string_view>{};
	auto content = std::optional<std::string>{};
	auto reasoning = std::optional<std::string>{};
	auto tool_call_id = std::optional<std::string>{};
	auto tool_calls = std::vector<ChatToolCall>{};
	auto seen = std::vector<std::string_view>{};
	if (auto const ok = read_deferred(
	        value, seen, defer_unknown, field("role", role, read_view), opt_field("content", content, chat_content),
	        opt_field("reasoning_content", reasoning, read_text), field("tool_call_id", tool_call_id, read_text),
	        opt_list_field("tool_calls", tool_calls, [&](Body& e) { return chat_tool_call(e, fragments); }),
	        on_field("name", [](Body& m) { return neutral(m, Neutral::AnyString); }),
	        on_field("refusal", [](Body& m) { return neutral(m, Neutral::Null); }));
	    !ok) {
		return std::unexpected(ok.error());
	}
	return require(role, "role").and_then([&](std::string_view req_role) -> Decoded<ChatMessage> {
		auto constexpr basic_fields = std::to_array<std::string_view>({"role", "content", "name"});
		auto constexpr asst_fields = std::to_array<std::string_view>({"role", "content", "reasoning_content", "tool_calls", "name", "refusal"});
		auto constexpr tool_fields = std::to_array<std::string_view>({"role", "content", "tool_call_id", "name"});
		if (req_role == "system" || req_role == "developer" || req_role == "user") {
			return check_allowed(seen, basic_fields)
			    .and_then([&] { return require(content, "content"); })
			    .transform([req_role](std::string req_content) -> ChatMessage {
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
	auto type = std::optional<std::string_view>{};
	auto fn = std::optional<NamedSchemaDraft>{};
	auto const read_fn = [](Body& member) {
		auto draft = NamedSchemaDraft{};
		return each_member(member, named_schema_fallback(draft, "parameters", reject_unknown)).transform([&draft] { return std::move(draft); });
	};
	if (auto const ok = read_object(value, reject_unknown, field("type", type, read_view), field("function", fn, read_fn)); !ok) {
		return std::unexpected(ok.error());
	}
	return require(type, "type").and_then([&](std::string_view req_type) -> Decoded<Tool> {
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
	auto sequences = std::vector<std::string>{};
	auto const append = [&sequences](std::size_t, Body& item) -> Decoded<void> {
		if (sequences.size() == max_stop_sequences) {
			return refuse(TooMany{.limit = max_stop_sequences});
		}
		return read_view(item).and_then([&sequences](std::string_view read) -> Decoded<void> {
			if (read.empty()) {
				return refuse(Violation::UnknownValue);
			}
			sequences.emplace_back(read);
			return {};
		});
	};
	return kind_of(value).and_then([&](Kind kind) -> Decoded<void> {
		if (kind == Kind::String) {
			return append(0, value);
		}
		return kind == Kind::Array ? clear_too_many(each_element(value, append)) : refuse(WrongShape{.expected = Expected::Stop, .found = kind});
	}).transform([&sequences] { return std::move(sequences); });
}

[[nodiscard]] auto decode_chat_body(Body& root, Fragments& fragments) -> Decoded<ChatCompletionRequest> {
	auto request = ChatCompletionRequest{};
	auto messages = std::optional<std::vector<ChatMessage>>{};
	auto max_tokens = std::optional<std::int64_t>{};
	auto const options = read_request<ApiDialect::Chat>(
	    root, request, chat_tool, tolerated_fallback<UnknownPolicy::Reject>(chat_tolerated),
	    list_field("messages", messages, [&](Body& e) { return chat_message(e, fragments); }),
	    opt_field("response_format", request.format, [](Body& m) { return decode_text_format(m, ApiDialect::Chat); }),
	    opt_field("reasoning_effort", request.effort, [](Body& m) { return decode_effort(m, ApiDialect::Chat); }),
	    opt_field("max_tokens", max_tokens, read_int), opt_field("max_completion_tokens", request.max_completion_tokens, read_int),
	    opt_field("seed", request.seed, read_int), opt_field("stop", request.stop, chat_stop),
	    opt_field("logprobs", request.logprobs, read_flag(Logprobs::On, Logprobs::Off)), opt_field("top_logprobs", request.top_logprobs, read_int));
	if (!options) {
		return std::unexpected(options.error());
	}
	if (!messages) {
		return refuse_at("messages", Violation::MissingField);
	}
	if (max_tokens && request.max_completion_tokens) {
		return refuse_at("max_completion_tokens", Conflict{.other = "max_tokens"});
	}
	if (request.delivery == Delivery::Whole && *options) {
		return refuse_at("stream_options", Conflict{.other = "stream"});
	}
	if (request.logprobs == Logprobs::Off && request.top_logprobs) {
		return refuse_at("top_logprobs", Conflict{.other = "logprobs"});
	}
	request.messages = std::move(*messages);
	request.include_usage = options->value_or(IncludeUsage::No);
	request.limit_field = max_tokens ? TokenLimitField::MaxTokens : TokenLimitField::MaxCompletionTokens;
	if (max_tokens) {
		request.max_completion_tokens = max_tokens;
	}
	return request;
}

export struct DecodeChatBody {
	[[nodiscard]] auto operator()(Body& root, Fragments& fragments) const -> Decoded<ChatCompletionRequest> { return decode_chat_body(root, fragments); }
};

/** Decodes `POST /v1/chat/completions` JSON bodies into `ChatCompletionRequest`, failing closed at the first fault. */
export using ChatRequestDecoder = BodyDecoder<ChatCompletionRequest, DecodeChatBody>;

}
