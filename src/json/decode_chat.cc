// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:decode_chat;

import std;
import engine.core;
import :bounds;
import :error;
import :text;
import :value;
import :containers;
import :reader;
import :decode_error;
import :request;
import :chat_request;
import :decode_support;
import :decode_neutral;

namespace engine::json {

struct ChatEffortName {
	std::string_view name;
	Effort effort;
};

inline constexpr auto chat_efforts = std::to_array<ChatEffortName>({
    {.name = "off", .effort = Effort::None},
    {.name = "none", .effort = Effort::None},
    {.name = "low", .effort = Effort::Low},
    {.name = "medium", .effort = Effort::Medium},
    {.name = "high", .effort = Effort::High},
    {.name = "xhigh", .effort = Effort::XHigh},
});

inline constexpr auto chat_unserved_efforts = std::to_array<std::string_view>({"minimal", "max"});

inline constexpr auto chat_unsupported_parts = std::to_array<std::string_view>({"image_url", "input_audio", "file", "refusal"});

inline constexpr auto chat_tolerated = std::to_array<Tolerated>({
    {.name = "frequency_penalty", .neutral = Neutral::Zero},
    {.name = "presence_penalty", .neutral = Neutral::Zero},
    {.name = "logprobs", .neutral = Neutral::False},
    {.name = "top_logprobs", .neutral = Neutral::Zero},
    {.name = "parallel_tool_calls", .neutral = Neutral::True},
    {.name = "service_tier", .neutral = Neutral::OrdinaryTier},
    {.name = "store", .neutral = Neutral::False},
    {.name = "user", .neutral = Neutral::AnyString},
    {.name = "logit_bias", .neutral = Neutral::Null},
    {.name = "prediction", .neutral = Neutral::Null},
    {.name = "audio", .neutral = Neutral::Null},
    {.name = "web_search_options", .neutral = Neutral::Null},
    {.name = "metadata", .neutral = Neutral::Null},
});

template<class T, class F>
[[nodiscard]] auto chat_assign(std::optional<T>& slot, Body& value, F const& read) -> Decoded<void> {
	return nullable<T>(value, read).transform([&slot](std::optional<T> decoded) {
		slot = std::move(decoded);
	});
}

[[nodiscard]] auto chat_effort(Body& value) -> Decoded<Effort> {
	auto const read = text(value);
	if (!read) {
		return std::unexpected(read.error());
	}
	if (auto const served = std::ranges::find(chat_efforts, *read, &ChatEffortName::name); served != chat_efforts.end()) {
		return served->effort;
	}
	if (std::ranges::contains(chat_unserved_efforts, *read)) {
		return refuse(UnsupportedValue{
		    .supported = chat_efforts | std::views::transform([](ChatEffortName const& named) {
			                 return std::string{named.name};
		                 }) |
			             std::ranges::to<std::vector<std::string>>(),
		});
	}
	return refuse(Violation::UnknownValue);
}

[[nodiscard]] auto chat_arguments(Body& value, Fragments& fragments) -> Decoded<JsonText> {
	auto const written = text(value);
	if (!written) {
		return std::unexpected(written.error());
	}
	auto root = lift(fragments.read_copy(*written));
	if (!root) {
		return std::unexpected(root.error());
	}
	auto const kind = kind_of(*root);
	if (!kind) {
		return std::unexpected(kind.error());
	}
	if (*kind != Kind::Object) {
		return refuse(WrongShape{.expected = Expected::Object, .found = *kind});
	}
	auto held = lift(root->capture());
	if (!held) {
		return held;
	}
	if (auto const finished = lift(fragments.finish()); !finished) {
		return std::unexpected(finished.error());
	}
	return held;
}

[[nodiscard]] auto chat_content(Body& value) -> Decoded<std::string> {
	auto const kind = kind_of(value);
	if (!kind) {
		return std::unexpected(kind.error());
	}
	if (*kind == Kind::String) {
		return text(value);
	}
	if (*kind != Kind::Array) {
		return refuse(WrongShape{.expected = Expected::Content, .found = *kind});
	}
	auto joined = std::string{};
	auto const visited = each_element(value, [&joined](std::size_t, Body& element) -> Decoded<void> {
		auto type = std::optional<std::string>{};
		auto body = std::optional<std::string>{};
		auto seen = std::vector<std::string>{};
		auto const read = each_member(element, [&](std::string_view field, Body& member) -> Decoded<void> {
			seen.emplace_back(field);
			if (field == "type") {
				return text(member).transform([&type](std::string decoded) {
					type = std::move(decoded);
				});
			}
			if (field == "text") {
				return text(member).transform([&body](std::string decoded) {
					body = std::move(decoded);
				});
			}
			return {};
		});
		if (!read) {
			return std::unexpected(read.error());
		}
		if (!type) {
			return refuse_at("type", Violation::MissingField);
		}
		if (*type != "text") {
			return refuse_type(chat_unsupported_parts, *type);
		}
		for (auto const& field : seen) {
			if (field != "type" && field != "text") {
				return refuse_at(field, Violation::UnknownField);
			}
		}
		if (!body) {
			return refuse_at("text", Violation::MissingField);
		}
		joined += *body;
		return {};
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	return joined;
}

[[nodiscard]] auto chat_tool_call(Body& value, Fragments& fragments) -> Decoded<ChatToolCall> {
	auto call_id = std::optional<std::string>{};
	auto type = std::optional<std::string>{};
	auto fn_name = std::optional<std::string>{};
	auto fn_args = std::optional<JsonText>{};
	auto const visited = each_member(value, [&](std::string_view field, Body& member) -> Decoded<void> {
		if (field == "id") {
			return text(member).transform([&call_id](std::string decoded) {
				call_id = std::move(decoded);
			});
		}
		if (field == "type") {
			return text(member).transform([&type](std::string decoded) {
				type = std::move(decoded);
			});
		}
		if (field == "function") {
			return each_member(member, [&](std::string_view inner_field, Body& inner) -> Decoded<void> {
				if (inner_field == "name") {
					return text(inner).transform([&fn_name](std::string decoded) {
						fn_name = std::move(decoded);
					});
				}
				if (inner_field == "arguments") {
					return chat_arguments(inner, fragments).transform([&fn_args](JsonText decoded) {
						fn_args = std::move(decoded);
					});
				}
				return refuse(Violation::UnknownField);
			});
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	if (!call_id) {
		return refuse_at("id", Violation::MissingField);
	}
	if (!type) {
		return refuse_at("type", Violation::MissingField);
	}
	if (*type != "function") {
		return refuse_at("type", Violation::UnknownValue);
	}
	if (!fn_name) {
		return refuse_at("function", Violation::MissingField);
	}
	if (!fn_args) {
		return refuse_at("function", Violation::MissingField);
	}
	return ChatToolCall{.id = std::move(*call_id), .name = std::move(*fn_name), .arguments = std::move(*fn_args)};
}

struct ChatMessageDraft {
	std::optional<std::string> role;
	std::optional<std::string> content;
	std::optional<std::string> reasoning;
	std::optional<std::string> tool_call_id;
	std::vector<ChatToolCall> tool_calls;
	std::vector<std::string> seen;
};

[[nodiscard]] auto chat_message(Body& value, Fragments& fragments) -> Decoded<ChatMessage> {
	auto read = ChatMessageDraft{};
	auto const visited = each_member(value, [&](std::string_view field, Body& member) -> Decoded<void> {
		read.seen.emplace_back(field);
		if (field == "role") {
			return text(member).transform([&read](std::string decoded) {
				read.role = std::move(decoded);
			});
		}
		if (field == "content") {
			return nullable<std::string>(member,
			                             [](Body& inner) {
				                             return chat_content(inner);
			                             })
			    .transform([&read](std::optional<std::string> decoded) {
				    read.content = std::move(decoded);
			    });
		}
		if (field == "reasoning_content") {
			return nullable<std::string>(member,
			                             [](Body& inner) {
				                             return text(inner);
			                             })
			    .transform([&read](std::optional<std::string> decoded) {
				    read.reasoning = std::move(decoded);
			    });
		}
		if (field == "tool_call_id") {
			return text(member).transform([&read](std::string decoded) {
				read.tool_call_id = std::move(decoded);
			});
		}
		if (field == "tool_calls") {
			return nullable<bool>(member,
			                      [&](Body& list) -> Decoded<bool> {
				                      return each_element(
				                                 list,
				                                 [&](std::size_t, Body& element) -> Decoded<void> {
					                                 return chat_tool_call(element, fragments).transform([&read](ChatToolCall call) {
						                                 read.tool_calls.push_back(std::move(call));
					                                 });
				                                 })
									      .transform([] {
					                          return true;
				                          });
			                      })
			    .transform([](std::optional<bool>) {});
		}
		if (field == "name") {
			return neutral(member, Neutral::AnyString);
		}
		if (field == "refusal") {
			return neutral(member, Neutral::Null);
		}
		// Which fields belong depends on the role, which may arrive later in the object.
		return {};
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	if (!read.role) {
		return refuse_at("role", Violation::MissingField);
	}
	auto const& role = *read.role;
	auto const check_allowed = [&](std::span<std::string_view const> allowed) -> Decoded<void> {
		for (auto const& field : read.seen) {
			if (std::ranges::find(allowed, field) == allowed.end()) {
				return refuse_at(field, Violation::UnknownField);
			}
		}
		return {};
	};
	if (role == "system" || role == "developer") {
		auto constexpr allowed = std::to_array<std::string_view>({"role", "content", "name"});
		if (auto const checked = check_allowed(allowed); !checked) {
			return std::unexpected(checked.error());
		}
		if (!read.content) {
			return refuse_at("content", Violation::MissingField);
		}
		return ChatSystemMessage{.role = role == "system" ? Role::System : Role::Developer, .text = std::move(*read.content)};
	}
	if (role == "user") {
		auto constexpr allowed = std::to_array<std::string_view>({"role", "content", "name"});
		if (auto const checked = check_allowed(allowed); !checked) {
			return std::unexpected(checked.error());
		}
		if (!read.content) {
			return refuse_at("content", Violation::MissingField);
		}
		return ChatUserMessage{.text = std::move(*read.content)};
	}
	if (role == "assistant") {
		auto constexpr allowed = std::to_array<std::string_view>({"role", "content", "reasoning_content", "tool_calls", "name", "refusal"});
		if (auto const checked = check_allowed(allowed); !checked) {
			return std::unexpected(checked.error());
		}
		return ChatAssistantMessage{
		    .reasoning = std::move(read.reasoning).value_or(std::string{}),
		    .content = std::move(read.content).value_or(std::string{}),
		    .tool_calls = std::move(read.tool_calls),
		};
	}
	if (role == "tool") {
		auto constexpr allowed = std::to_array<std::string_view>({"role", "content", "tool_call_id", "name"});
		if (auto const checked = check_allowed(allowed); !checked) {
			return std::unexpected(checked.error());
		}
		if (!read.tool_call_id) {
			return refuse_at("tool_call_id", Violation::MissingField);
		}
		if (!read.content) {
			return refuse_at("content", Violation::MissingField);
		}
		return ChatToolMessage{.tool_call_id = std::move(*read.tool_call_id), .content = std::move(*read.content)};
	}
	return refuse_at("role", Violation::UnknownValue);
}

struct ChatFunctionDraft {
	std::optional<std::string> name;
	std::optional<std::string> description;
	std::optional<JsonText> parameters;
};

[[nodiscard]] auto chat_function_object(Body& member) -> Decoded<ChatFunctionDraft> {
	auto draft = ChatFunctionDraft{};
	auto const visited = each_member(member, [&draft](std::string_view inner_field, Body& inner) -> Decoded<void> {
		if (inner_field == "name") {
			return text(inner).transform([&draft](std::string decoded) {
				draft.name = std::move(decoded);
			});
		}
		if (inner_field == "description") {
			return chat_assign(draft.description, inner, [](Body& s) {
				return text(s);
			});
		}
		if (inner_field == "parameters") {
			return schema_of(inner).transform([&draft](std::optional<JsonText> schema) {
				draft.parameters = std::move(schema);
			});
		}
		if (inner_field == "strict") {
			return any_boolean(inner);
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	return draft;
}

/** A Chat Completions tool: `{"type": "function", "function": {"name", "description"?, "parameters"?, "strict"?}}`. */
[[nodiscard]] auto chat_tool(Body& value) -> Decoded<Tool> {
	auto type = std::optional<std::string>{};
	auto fn = std::optional<ChatFunctionDraft>{};
	auto const visited = each_member(value, [&](std::string_view field, Body& member) -> Decoded<void> {
		if (field == "type") {
			return text(member).transform([&type](std::string decoded) {
				type = std::move(decoded);
			});
		}
		if (field == "function") {
			return chat_function_object(member).transform([&fn](ChatFunctionDraft decoded) {
				fn = std::move(decoded);
			});
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	if (!type) {
		return refuse_at("type", Violation::MissingField);
	}
	if (*type != "function") {
		return refuse_type(unsupported_tool_types, *type);
	}
	if (!fn) {
		return refuse_at("function", Violation::MissingField);
	}
	if (!fn->name) {
		return std::unexpected(DecodeError{.fault = Violation::MissingField, .path = {std::string{"name"}, std::string{"function"}}});
	}
	return Tool{
	    .name = std::move(*fn->name),
	    .description = std::move(fn->description),
	    .input = FunctionTool{.parameters = std::move(fn->parameters)},
	};
}

[[nodiscard]] auto chat_forced_function_name(Body& member) -> Decoded<std::optional<std::string>> {
	auto fn_name = std::optional<std::string>{};
	auto const visited = each_member(member, [&fn_name](std::string_view inner_field, Body& inner) -> Decoded<void> {
		if (inner_field == "name") {
			return text(inner).transform([&fn_name](std::string decoded) {
				fn_name = std::move(decoded);
			});
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	return fn_name;
}

/** Chat Completions `tool_choice`: `"none"|"auto"|"required"` or `{"type": "function", "function": {"name": "..."}}`. */
[[nodiscard]] auto chat_tool_choice(Body& value) -> Decoded<ToolChoice> {
	auto const kind = kind_of(value);
	if (!kind) {
		return std::unexpected(kind.error());
	}
	if (*kind == Kind::String) {
		auto const mode = text(value);
		if (!mode) {
			return std::unexpected(mode.error());
		}
		if (*mode == "none") {
			return ToolChoiceMode::None;
		}
		if (*mode == "auto") {
			return ToolChoiceMode::Auto;
		}
		if (*mode == "required") {
			return ToolChoiceMode::Required;
		}
		return refuse(Violation::UnknownValue);
	}
	if (*kind != Kind::Object) {
		return refuse(WrongShape{.expected = Expected::ToolChoice, .found = *kind});
	}
	auto type = std::optional<std::string>{};
	auto fn_name = std::optional<std::optional<std::string>>{};
	auto const visited = each_member(value, [&](std::string_view field, Body& member) -> Decoded<void> {
		if (field == "type") {
			return text(member).transform([&type](std::string decoded) {
				type = std::move(decoded);
			});
		}
		if (field == "function") {
			return chat_forced_function_name(member).transform([&fn_name](std::optional<std::string> decoded) {
				fn_name = std::move(decoded);
			});
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	if (!type) {
		return refuse_at("type", Violation::MissingField);
	}
	if (*type != "function") {
		return refuse_type(unsupported_choice_types, *type);
	}
	if (!fn_name) {
		return refuse_at("function", Violation::MissingField);
	}
	if (!*fn_name) {
		return std::unexpected(DecodeError{.fault = Violation::MissingField, .path = {std::string{"name"}, std::string{"function"}}});
	}
	return ForcedFunction{.name = std::move(**fn_name)};
}

struct ChatJsonSchemaDraft {
	std::optional<std::string> name;
	std::optional<std::string> description;
	std::optional<JsonText> schema;
};

[[nodiscard]] auto chat_json_schema_object(Body& member) -> Decoded<ChatJsonSchemaDraft> {
	auto draft = ChatJsonSchemaDraft{};
	auto const visited = each_member(member, [&draft](std::string_view inner_field, Body& inner) -> Decoded<void> {
		if (inner_field == "name") {
			return text(inner).transform([&draft](std::string decoded) {
				draft.name = std::move(decoded);
			});
		}
		if (inner_field == "description") {
			return chat_assign(draft.description, inner, [](Body& s) {
				return text(s);
			});
		}
		if (inner_field == "schema") {
			return schema_of(inner).transform([&draft](std::optional<JsonText> read) {
				draft.schema = std::move(read);
			});
		}
		if (inner_field == "strict") {
			return any_boolean(inner);
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	return draft;
}

/** Chat Completions `response_format`: `text`, `json_object`, or `json_schema` (nested `json_schema` object). */
[[nodiscard]] auto response_format(Body& value) -> Decoded<TextFormat> {
	auto type = std::optional<std::string>{};
	auto schema_obj = std::optional<ChatJsonSchemaDraft>{};
	auto seen = std::vector<std::string>{};
	auto const visited = each_member(value, [&](std::string_view field, Body& member) -> Decoded<void> {
		seen.emplace_back(field);
		if (field == "type") {
			return text(member).transform([&type](std::string decoded) {
				type = std::move(decoded);
			});
		}
		if (field == "json_schema") {
			return chat_json_schema_object(member).transform([&schema_obj](ChatJsonSchemaDraft decoded) {
				schema_obj = std::move(decoded);
			});
		}
		return {};
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	if (!type) {
		return refuse_at("type", Violation::MissingField);
	}
	if (*type != "text" && *type != "json_object" && *type != "json_schema") {
		return refuse_at("type", Violation::UnknownValue);
	}
	auto const takes_schema = *type == "json_schema";
	for (auto const& field : seen) {
		if (field != "type" && !(takes_schema && field == "json_schema")) {
			return refuse_at(field, Violation::UnknownField);
		}
	}
	if (*type == "text") {
		return TextFormatMode::Text;
	}
	if (*type == "json_object") {
		return TextFormatMode::JsonObject;
	}
	if (!schema_obj) {
		return refuse_at("json_schema", Violation::MissingField);
	}
	if (!schema_obj->name) {
		return std::unexpected(DecodeError{.fault = Violation::MissingField, .path = {std::string{"name"}, std::string{"json_schema"}}});
	}
	if (!schema_obj->schema) {
		return std::unexpected(DecodeError{.fault = Violation::MissingField, .path = {std::string{"schema"}, std::string{"json_schema"}}});
	}
	return JsonSchemaFormat{
	    .name = std::move(*schema_obj->name), .description = std::move(schema_obj->description), .schema = std::move(*schema_obj->schema)};
}

[[nodiscard]] auto chat_stop(Body& value) -> Decoded<std::vector<std::string>> {
	auto const kind = kind_of(value);
	if (!kind) {
		return std::unexpected(kind.error());
	}
	if (*kind == Kind::String) {
		auto read = text(value);
		if (!read) {
			return std::unexpected(read.error());
		}
		if (read->empty()) {
			return refuse(Violation::UnknownValue);
		}
		return std::vector<std::string>{*std::move(read)};
	}
	if (*kind != Kind::Array) {
		return refuse(WrongShape{.expected = Expected::Stop, .found = *kind});
	}
	auto sequences = std::vector<std::string>{};
	auto const visited = each_element(value, [&sequences](std::size_t, Body& element) -> Decoded<void> {
		if (sequences.size() == max_stop_sequences) {
			return refuse(TooMany{.limit = max_stop_sequences});
		}
		auto read = text(element);
		if (!read) {
			return std::unexpected(read.error());
		}
		if (read->empty()) {
			return refuse(Violation::UnknownValue);
		}
		sequences.push_back(*std::move(read));
		return {};
	});
	if (!visited) {
		auto error = visited.error();
		if (std::holds_alternative<TooMany>(error.fault)) {
			error.path.clear();
		}
		return std::unexpected(std::move(error));
	}
	return sequences;
}

[[nodiscard]] auto chat_stream_options(Body& value) -> Decoded<IncludeUsage> {
	auto include_flag = std::optional<bool>{};
	auto const visited = each_member(value, [&include_flag](std::string_view field, Body& member) -> Decoded<void> {
		if (field == "include_usage") {
			return chat_assign(include_flag, member, [](Body& inner) {
				return lift(inner.as_boolean());
			});
		}
		if (field == "include_obfuscation") {
			return neutral(member, Neutral::False);
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	return include_flag.value_or(false) ? IncludeUsage::Yes : IncludeUsage::No;
}

[[nodiscard]] auto neutral_one(Body& value) -> Decoded<void> {
	auto const kind = kind_of(value);
	if (!kind) {
		return std::unexpected(kind.error());
	}
	if (*kind == Kind::Null) {
		return lift(value.as_null());
	}
	auto const count = lift(value.as_integer());
	if (!count) {
		return std::unexpected(count.error());
	}
	if (*count != 1) {
		return refuse(Violation::Unsupported);
	}
	return {};
}

[[nodiscard]] auto decode_chat_body(Body& root, Fragments& fragments) -> Decoded<ChatCompletionRequest> {
	auto decoded = ChatCompletionRequest{
	    .model = std::nullopt,
	    .messages = {},
	    .tools = {},
	    .tool_choice = ToolChoiceMode::Auto,
	    .format = TextFormatMode::Text,
	    .effort = Effort::XHigh,
	    .max_completion_tokens = std::nullopt,
	    .limit_field = TokenLimitField::MaxCompletionTokens,
	    .temperature = std::nullopt,
	    .top_p = std::nullopt,
	    .seed = std::nullopt,
	    .stop = {},
	    .delivery = Delivery::Whole,
	    .include_usage = IncludeUsage::No,
	};
	auto messages = std::optional<std::vector<ChatMessage>>{};
	auto choice = std::optional<ToolChoice>{};
	auto format = std::optional<TextFormat>{};
	auto chosen_effort = std::optional<Effort>{};
	auto max_tokens = std::optional<std::int64_t>{};
	auto max_completion_tokens = std::optional<std::int64_t>{};
	auto stream = std::optional<bool>{};
	auto stream_opts = std::optional<IncludeUsage>{};
	auto stop_sequences = std::optional<std::vector<std::string>>{};
	auto const integer = [](Body& value) {
		return lift(value.as_integer());
	};
	auto const real = [](Body& value) {
		return lift(value.as_real());
	};
	auto const boolean = [](Body& value) {
		return lift(value.as_boolean());
	};
	auto const visited = each_member(root, [&](std::string_view name, Body& member) -> Decoded<void> {
		if (name == "model") {
			return text(member).transform([&decoded](std::string&& read) {
				decoded.model = std::move(read);
			});
		}
		if (name == "messages") {
			auto list = std::vector<ChatMessage>{};
			auto const read = each_element(member, [&](std::size_t, Body& element) -> Decoded<void> {
				return chat_message(element, fragments).transform([&list](ChatMessage message) {
					list.push_back(std::move(message));
				});
			});
			if (!read) {
				return std::unexpected(read.error());
			}
			messages = std::move(list);
			return {};
		}
		if (name == "tools") {
			return nullable<bool>(member,
			                      [&](Body& list) -> Decoded<bool> {
				                      return each_element(list,
									                      [&](std::size_t, Body& element) -> Decoded<void> {
					                                          return chat_tool(element).transform([&decoded](Tool tool) {
						                                          decoded.tools.push_back(std::move(tool));
					                                          });
				                                          })
									      .transform([] {
					                          return true;
				                          });
			                      })
			    .transform([](std::optional<bool>) {});
		}
		if (name == "tool_choice") {
			return chat_assign(choice, member, [](Body& value) {
				return chat_tool_choice(value);
			});
		}
		if (name == "response_format") {
			return chat_assign(format, member, [](Body& value) {
				return response_format(value);
			});
		}
		if (name == "reasoning_effort") {
			return chat_assign(chosen_effort, member, [](Body& value) {
				return chat_effort(value);
			});
		}
		if (name == "max_tokens") {
			return chat_assign(max_tokens, member, integer);
		}
		if (name == "max_completion_tokens") {
			return chat_assign(max_completion_tokens, member, integer);
		}
		if (name == "temperature") {
			return chat_assign(decoded.temperature, member, real);
		}
		if (name == "top_p") {
			return chat_assign(decoded.top_p, member, real);
		}
		if (name == "seed") {
			return chat_assign(decoded.seed, member, integer);
		}
		if (name == "stop") {
			return chat_assign(stop_sequences, member, [](Body& value) {
				return chat_stop(value);
			});
		}
		if (name == "stream") {
			return chat_assign(stream, member, boolean);
		}
		if (name == "stream_options") {
			return chat_assign(stream_opts, member, [](Body& value) {
				return chat_stream_options(value);
			});
		}
		if (name == "n") {
			return neutral_one(member);
		}
		if (auto const wanted = tolerated(chat_tolerated, name)) {
			return neutral(member, *wanted);
		}
		return refuse(Violation::UnknownField);
	});
	if (!visited) {
		return std::unexpected(visited.error());
	}
	if (!messages) {
		return refuse_at("messages", Violation::MissingField);
	}
	if (max_tokens && max_completion_tokens) {
		return refuse_at("max_completion_tokens", Conflict{.other = "max_tokens"});
	}
	if (max_tokens) {
		decoded.max_completion_tokens = max_tokens;
		decoded.limit_field = TokenLimitField::MaxTokens;
	} else {
		decoded.max_completion_tokens = max_completion_tokens;
		decoded.limit_field = TokenLimitField::MaxCompletionTokens;
	}
	decoded.messages = std::move(*messages);
	decoded.tool_choice = std::move(choice).value_or(ToolChoice{ToolChoiceMode::Auto});
	decoded.format = std::move(format).value_or(TextFormat{TextFormatMode::Text});
	decoded.effort = chosen_effort.value_or(Effort::XHigh);
	decoded.stop = std::move(stop_sequences).value_or(std::vector<std::string>{});
	if (!stream.value_or(false)) {
		if (stream_opts) {
			return refuse_at("stream_options", Conflict{.other = "stream"});
		}
		decoded.delivery = Delivery::Whole;
		decoded.include_usage = IncludeUsage::No;
	} else {
		decoded.delivery = Delivery::Stream;
		decoded.include_usage = stream_opts.value_or(IncludeUsage::No);
	}
	return decoded;
}

/** Decodes `POST /v1/chat/completions` JSON bodies into `ChatCompletionRequest`, failing closed at the first fault. */
export class ChatRequestDecoder {
public:
	[[nodiscard]] static auto make() -> core::Result<ChatRequestDecoder, ReadError> {
		auto body = Reader<request_bounds>::make();
		if (!body) {
			return std::unexpected(body.error());
		}
		auto fragments = Reader<fragment_bounds>::make();
		if (!fragments) {
			return std::unexpected(fragments.error());
		}
		return ChatRequestDecoder{std::make_unique<Reader<request_bounds>>(std::move(*body)),
		                          std::make_unique<Fragments>(std::move(*fragments))};
	}

	/** Decodes a body whose storage extends `padding` bytes past its end, in place. */
	[[nodiscard]] auto decode(PaddedView text) -> core::Result<ChatCompletionRequest, DecodeError> {
		auto root = lift(body_->read(text));
		if (!root) {
			return std::unexpected(root.error());
		}
		return finish(decode_chat_body(*root, *fragments_));
	}

	/** Copies a body into the decoder's padded buffer, then decodes it. */
	[[nodiscard]] auto decode_copy(std::string_view text) -> core::Result<ChatCompletionRequest, DecodeError> {
		auto root = lift(body_->read_copy(text));
		if (!root) {
			return std::unexpected(root.error());
		}
		return finish(decode_chat_body(*root, *fragments_));
	}

private:
	ChatRequestDecoder(std::unique_ptr<Reader<request_bounds>> body, std::unique_ptr<Fragments> fragments)
	    : body_{std::move(body)}, fragments_{std::move(fragments)} {}

	[[nodiscard]] auto finish(Decoded<ChatCompletionRequest> decoded) -> core::Result<ChatCompletionRequest, DecodeError> {
		if (!decoded) {
			auto error = decoded.error();
			std::ranges::reverse(error.path);
			return std::unexpected(std::move(error));
		}
		if (auto const finished = lift(body_->finish()); !finished) {
			return std::unexpected(finished.error());
		}
		return decoded;
	}

	std::unique_ptr<Reader<request_bounds>> body_;
	std::unique_ptr<Fragments> fragments_;
};

}
