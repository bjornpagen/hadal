// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:decode;

import std;
import engine.core;
import :core;
import :read;
import :schema;
import :decode_common;

namespace engine::json {

inline constexpr auto create_tolerated = std::to_array<Tolerated>({
    {.name = "background", .neutral = Neutral::False},          {.name = "background_options", .neutral = Neutral::Null},
    {.name = "context_management", .neutral = Neutral::Null},   {.name = "include", .neutral = Neutral::EmptyArray},
    {.name = "max_tool_calls", .neutral = Neutral::Null},       {.name = "moderation", .neutral = Neutral::Null},
    {.name = "parallel_tool_calls", .neutral = Neutral::True},  {.name = "prompt_cache_key", .neutral = Neutral::Null},
    {.name = "prompt_cache_options", .neutral = Neutral::Null}, {.name = "prompt_cache_retention", .neutral = Neutral::Deprecated},
    {.name = "safety_identifier", .neutral = Neutral::Null},    {.name = "service_tier", .neutral = Neutral::OrdinaryTier},
    {.name = "top_logprobs", .neutral = Neutral::Zero},         {.name = "truncation", .neutral = Neutral::Disabled},
    {.name = "user", .neutral = Neutral::Deprecated},           {.name = "image", .neutral = Neutral::Null},
    {.name = "access_programs", .neutral = Neutral::Null},      {.name = "conversation", .neutral = Neutral::Null},
    {.name = "prompt", .neutral = Neutral::Null},
});
inline constexpr auto reasoning_tolerated = std::to_array<Tolerated>({
    {.name = "summary", .neutral = Neutral::Null}, {.name = "generate_summary", .neutral = Neutral::Deprecated},
    {.name = "context", .neutral = Neutral::AllTurns}, {.name = "mode", .neutral = Neutral::Standard},
});
inline constexpr auto tool_tolerated = std::to_array<Tolerated>({{.name = "defer_loading", .neutral = Neutral::False}, {.name = "allowed_callers", .neutral = Neutral::DirectCallers}});
inline constexpr auto item_tolerated = std::to_array<Tolerated>({
    {.name = "id", .neutral = Neutral::AnyString}, {.name = "status", .neutral = Neutral::Completed},
    {.name = "caller", .neutral = Neutral::DirectCaller}, {.name = "namespace", .neutral = Neutral::Null}, {.name = "phase", .neutral = Neutral::Null},
});

inline constexpr auto unsupported_part_types = std::to_array<std::string_view>({"input_image", "input_file", "refusal"});
inline constexpr auto unsupported_item_types = std::to_array<std::string_view>({
    "file_search_call", "computer_call", "computer_call_output", "web_search_call", "tool_search_call", "tool_search_output",
    "additional_tools", "configuration_update", "compaction", "compaction_trigger", "image_generation_call", "code_interpreter_call",
    "local_shell_call", "local_shell_call_output", "shell_call", "shell_call_output", "apply_patch_call", "apply_patch_call_output",
    "mcp_list_tools", "mcp_approval_request", "mcp_approval_response", "mcp_call", "item_reference", "program", "program_output",
});

[[nodiscard]] auto custom_format(Body& value) -> Decoded<std::optional<Grammar>> {
	return nullable<std::optional<Grammar>>(value, [](Body& inner) -> Decoded<std::optional<Grammar>> {
		auto syntax = std::optional<std::string>{};
		auto definition = std::optional<std::string>{};
		auto seen = std::vector<std::string>{};
		return read_typed(inner, seen, defer_unknown, field("syntax", syntax, read_text), field("definition", definition, read_text))
		    .and_then([&](std::string const& checked_type) -> Decoded<std::optional<Grammar>> {
			auto const is_grammar = checked_type == "grammar";
			if (!is_grammar && checked_type != "text") {
				return refuse_at("type", Violation::UnknownValue);
			}
			auto constexpr text_fields = std::to_array<std::string_view>({"type"});
			auto constexpr grammar_fields = std::to_array<std::string_view>({"type", "syntax", "definition"});
			if (auto const ok = check_allowed(seen, is_grammar ? std::span<std::string_view const>{grammar_fields}
			                                                   : std::span<std::string_view const>{text_fields});
			    !ok) {
				return std::unexpected(ok.error());
			}
			if (!is_grammar) {
				return std::optional<Grammar>{};
			}
			return require(syntax, "syntax").and_then([&](std::string const& req_syntax) {
				return require(definition, "definition").and_then([&](std::string req_def) -> Decoded<std::optional<Grammar>> {
					auto const parsed = grammar_syntax_names.parse(req_syntax);
					return parsed ? Decoded<std::optional<Grammar>>{Grammar{.syntax = *parsed, .definition = std::move(req_def)}}
					              : refuse_at("syntax", Violation::UnknownValue);
				});
			});
		});
	}).transform([](std::optional<std::optional<Grammar>> outer) { return std::move(outer).value_or(std::nullopt); });
}

[[nodiscard]] auto text_config(Body& value) -> Decoded<TextFormat> {
	auto format = std::optional<TextFormat>{};
	auto const read_fmt = [](Body& inner) { return decode_text_format(inner, ApiDialect::Responses); };
	return read_object(value, reject_unknown, opt_field("format", format, read_fmt),
	                   on_field("verbosity", [](Body& m) { return neutral(m, Neutral::Medium); }))
	    .transform([&format] { return std::move(format).value_or(TextFormat{TextFormatMode::Text}); });
}

[[nodiscard]] auto responses_tool(Body& value) -> Decoded<Tool> {
	auto name = std::optional<std::string>{};
	auto description = std::optional<std::string>{};
	auto parameters = std::optional<std::optional<JsonText>>{};
	auto format = std::optional<std::optional<Grammar>>{};
	auto seen = std::vector<std::string>{};
	return read_typed(
	           value, seen, tolerated_fallback<UnknownPolicy::Defer>(tool_tolerated), field("name", name, read_text),
	           opt_field("description", description, read_text),
	           on_field("parameters", [&](Body& m) { return schema_of(m).transform([&](std::optional<JsonText> s) { parameters = std::move(s); }); }),
	           on_field("strict", any_boolean),
	           on_field("format", [&](Body& m) { return custom_format(m).transform([&](std::optional<Grammar> g) { format = std::move(g); }); }),
	           on_field("output_schema", [](Body& m) { return neutral(m, Neutral::Null); }))
	    .and_then([&](std::string const& checked_type) -> Decoded<Tool> {
		auto const is_fn = checked_type == "function";
		if (!is_fn && checked_type != "custom") {
			return refuse_type(unsupported_tool_types, checked_type);
		}
		auto constexpr fn_members =
		    std::to_array<std::string_view>({"type", "name", "description", "parameters", "strict", "defer_loading", "allowed_callers", "output_schema"});
		auto constexpr custom_members = std::to_array<std::string_view>({"type", "name", "description", "format", "defer_loading", "allowed_callers"});
		if (auto const ok = check_allowed(seen, is_fn ? std::span<std::string_view const>{fn_members} : std::span<std::string_view const>{custom_members});
		    !ok) {
			return std::unexpected(ok.error());
		}
		return require(name, "name").and_then([&](std::string req_name) -> Decoded<Tool> {
			if (is_fn) {
				if (!parameters) {
					return refuse_at("parameters", Violation::MissingField);
				}
				if (!std::ranges::contains(seen, "strict")) {
					return refuse_at("strict", Violation::MissingField);
				}
				return Tool{.name = std::move(req_name), .description = std::move(description), .input = FunctionTool{.parameters = std::move(*parameters)}};
			}
			return Tool{.name = std::move(req_name),
			            .description = std::move(description),
			            .input = CustomTool{.grammar = format ? std::move(*format) : std::nullopt}};
		});
	});
}

enum class Parts : std::uint8_t { Input, Assistant, Reasoning };
struct PartDraft { std::optional<std::string> type; std::optional<std::string> text; std::vector<std::string> seen; };
using ContentDraft = std::variant<std::string, std::vector<PartDraft>>;

[[nodiscard]] auto content_draft(Body& value) -> Decoded<ContentDraft> {
	return kind_of(value).and_then([&value](Kind kind) -> Decoded<ContentDraft> {
		if (kind == Kind::String) {
			return text(value).transform([](std::string read) { return ContentDraft{std::move(read)}; });
		}
		if (kind != Kind::Array) {
			return refuse(WrongShape{.expected = Expected::Content, .found = kind});
		}
		auto parts = std::vector<PartDraft>{};
		return each_element(value, [&parts](std::size_t, Body& part) {
			auto read = PartDraft{};
			return read_deferred(
			           part, read.seen, defer_unknown, field("type", read.type, read_text), field("text", read.text, read_text),
			           on_field("prompt_cache_breakpoint", [](Body& m) { return neutral(m, Neutral::Null); }),
			           on_field("annotations", [](Body& m) { return neutral(m, Neutral::EmptyArray); }),
			           on_field("logprobs", [](Body& m) { return neutral(m, Neutral::EmptyArray); }))
			    .transform([&parts, &read] { parts.push_back(std::move(read)); });
		}).transform([&parts] { return ContentDraft{std::move(parts)}; });
	});
}

[[nodiscard]] auto join_content(ContentDraft draft, Parts parts, std::string_view member) -> Decoded<std::string> {
	auto const refuse_part = [&](std::size_t index, std::string_view field_name, DecodeFault fault) -> std::unexpected<DecodeError> {
		return std::unexpected(DecodeError{.fault = std::move(fault), .path = {std::string{field_name}, index, std::string{member}}});
	};
	if (auto const whole = core::alternative<std::string>(draft)) {
		return parts == Parts::Reasoning ? refuse_at(member, WrongShape{.expected = Expected::Array, .found = Kind::String})
		                                 : Decoded<std::string>{std::move(*whole)};
	}
	auto joined = std::string{};
	for (auto const [index, part] : std::views::enumerate(std::get<std::vector<PartDraft>>(draft))) {
		auto const idx = core::narrow<std::size_t>(index);
		if (!part.type) {
			return refuse_part(idx, "type", Violation::MissingField);
		}
		auto const& type = *part.type;
		auto const fits = (type == "input_text" && parts != Parts::Reasoning) || (type == "output_text" && parts == Parts::Assistant) ||
		                  (type == "reasoning_text" && parts == Parts::Reasoning);
		if (!fits) {
			return refuse_part(idx, "type", std::ranges::contains(unsupported_part_types, type) ? Violation::Unsupported : Violation::UnknownValue);
		}
		for (auto const& name : part.seen) {
			auto const known = name == "type" || name == "text" || (type == "input_text" && name == "prompt_cache_breakpoint") ||
			                   (type == "output_text" && (name == "annotations" || name == "logprobs"));
			if (!known) {
				return refuse_part(idx, name, Violation::UnknownField);
			}
		}
		if (!part.text) {
			return refuse_part(idx, "text", Violation::MissingField);
		}
		joined += *part.text;
	}
	return joined;
}

[[nodiscard]] auto input_item(Body& value, Fragments& fragments) -> Decoded<InputItem> {
	auto type = std::optional<std::string>{};
	auto role = std::optional<std::string>{};
	auto content = std::optional<ContentDraft>{};
	auto call_id = std::optional<std::string>{};
	auto name = std::optional<std::string>{};
	auto args = std::optional<JsonText>{};
	auto input_text = std::optional<std::string>{};
	auto output = std::optional<ContentDraft>{};
	auto seen = std::vector<std::string>{};
	if (auto const ok = read_deferred(
	        value, seen, tolerated_fallback<UnknownPolicy::Defer>(item_tolerated), field("type", type, read_text),
	        field("role", role, read_text), field("call_id", call_id, read_text), opt_field("name", name, read_text),
	        on_field("arguments", [&](Body& m) { return assign(args, m, [&](Body& inner) { return parse_arguments(inner, fragments); }); }),
	        field("input", input_text, read_text), field("output", output, content_draft), field("content", content, content_draft),
	        on_field("summary", [](Body& m) { return neutral(m, Neutral::EmptyArray); }),
	        on_field("encrypted_content", [](Body& m) { return neutral(m, Neutral::Null); }));
	    !ok) {
		return std::unexpected(ok.error());
	}
	auto const kind = type.value_or(role ? "message" : "");
	if (kind.empty()) {
		return refuse_at("type", Violation::MissingField);
	}
	auto constexpr msg_members = std::to_array<std::string_view>({"type", "role", "content", "id", "status", "phase"});
	auto constexpr fc_members = std::to_array<std::string_view>({"type", "call_id", "name", "arguments", "id", "status", "caller", "namespace"});
	auto constexpr cc_members = std::to_array<std::string_view>({"type", "call_id", "name", "input", "id", "caller", "namespace"});
	auto constexpr fco_members = std::to_array<std::string_view>({"type", "call_id", "output", "id", "status", "caller", "name", "namespace"});
	auto constexpr cco_members = std::to_array<std::string_view>({"type", "call_id", "output", "id", "caller"});
	auto constexpr rsn_members = std::to_array<std::string_view>({"type", "id", "summary", "content", "encrypted_content", "status"});
	if (kind == "message") {
		return check_allowed(seen, msg_members)
		    .and_then([&] { return require(role, "role"); })
		    .and_then([](std::string const& r) -> Decoded<Role> {
			    auto const parsed = role_names.parse(r);
			    return parsed ? Decoded<Role>{*parsed} : refuse_at("role", Violation::UnknownValue);
		    })
		    .and_then([&](Role parsed_role) {
			    return require(content, "content").and_then([parsed_role](ContentDraft draft) {
				    return join_content(std::move(draft), parsed_role == Role::Assistant ? Parts::Assistant : Parts::Input, "content")
				        .transform([parsed_role](std::string body) { return InputItem{MessageItem{.role = parsed_role, .text = std::move(body)}}; });
			    });
		    });
	}
	if (kind == "reasoning") {
		return check_allowed(seen, rsn_members).and_then([&] -> Decoded<InputItem> {
			return content ? join_content(std::move(*content), Parts::Reasoning, "content").transform([](std::string body) {
				return InputItem{ReasoningItem{.text = std::move(body)}};
			})
			               : Decoded<InputItem>{ReasoningItem{.text = {}}};
		});
	}
	if (kind == "function_call" || kind == "custom_tool_call") {
		auto const custom = kind == "custom_tool_call";
		return check_allowed(seen, custom ? std::span<std::string_view const>{cc_members} : std::span<std::string_view const>{fc_members})
		    .and_then([&] { return require(call_id, "call_id"); })
		    .and_then([&](std::string req_id) {
			    return require(name, "name").and_then([&, cid = std::move(req_id)](std::string req_name) mutable -> Decoded<InputItem> {
				    if (custom) {
					    return require(input_text, "input").transform([&](std::string req_in) {
						    return InputItem{CustomCallItem{.call_id = std::move(cid), .name = std::move(req_name), .input = std::move(req_in)}};
					    });
				    }
				    return require(args, "arguments").transform([&](JsonText req_args) {
					    return InputItem{FunctionCallItem{.call_id = std::move(cid), .name = std::move(req_name), .arguments = std::move(req_args)}};
				    });
			    });
		    });
	}
	if (kind == "function_call_output" || kind == "custom_tool_call_output") {
		auto const custom = kind == "custom_tool_call_output";
		return check_allowed(seen, custom ? std::span<std::string_view const>{cco_members} : std::span<std::string_view const>{fco_members})
		    .and_then([&] -> Decoded<std::string> { return name ? refuse_at("name", Violation::Unsupported) : require(call_id, "call_id"); })
		    .and_then([&, custom](std::string req_id) {
			    return require(output, "output").and_then([custom, cid = std::move(req_id)](ContentDraft req_out) mutable {
				    return join_content(std::move(req_out), Parts::Input, "output").transform([&, custom](std::string body) -> InputItem {
					    return custom ? InputItem{CustomOutputItem{.call_id = std::move(cid), .output = std::move(body)}}
					                  : InputItem{FunctionOutputItem{.call_id = std::move(cid), .output = std::move(body)}};
				    });
			    });
		    });
	}
	return refuse_type(unsupported_item_types, kind);
}

[[nodiscard]] auto input_items_of(Body& value, Fragments& fragments) -> Decoded<std::vector<InputItem>> {
	return kind_of(value).and_then([&](Kind kind) -> Decoded<std::vector<InputItem>> {
		if (kind == Kind::String) {
			return text(value).transform([](std::string read) { return std::vector<InputItem>{MessageItem{.role = Role::User, .text = std::move(read)}}; });
		}
		if (kind != Kind::Array) {
			return refuse(WrongShape{.expected = Expected::Input, .found = kind});
		}
		auto items = std::vector<InputItem>{};
		return assign_list(items, value, [&](Body& element) { return input_item(element, fragments); })
		    .transform([&items] { return std::move(items); });
	});
}

[[nodiscard]] auto decode_metadata(Body& value) -> Decoded<std::vector<MetadataPair>> {
	auto pairs = std::vector<MetadataPair>{};
	return clear_too_many(each_member(value, [&pairs](std::string_view key, Body& member) -> Decoded<void> {
		if (pairs.size() == max_metadata_pairs) {
			return refuse(TooMany{.limit = max_metadata_pairs});
		}
		if (key.size() > max_metadata_key_bytes) {
			return refuse(TooLong{.limit = max_metadata_key_bytes});
		}
		return text(member).and_then([&pairs, key](std::string read) -> Decoded<void> {
			if (read.size() > max_metadata_value_bytes) {
				return refuse(TooLong{.limit = max_metadata_value_bytes});
			}
			pairs.push_back(MetadataPair{.key = std::string{key}, .value = std::move(read)});
			return {};
		});
	})).transform([&pairs] { return std::move(pairs); });
}

[[nodiscard]] auto decode_responses_body(Body& root, Fragments& fragments) -> Decoded<CreateRequest> {
	auto model = std::optional<std::string>{};
	auto input_items = std::optional<std::vector<InputItem>>{};
	auto instructions = std::optional<std::string>{};
	auto tools = std::vector<Tool>{};
	auto choice = std::optional<ToolChoice>{};
	auto format = std::optional<TextFormat>{};
	auto chosen_effort = std::optional<Effort>{};
	auto max_output_tokens = std::optional<std::int64_t>{};
	auto temperature = std::optional<double>{};
	auto top_p = std::optional<double>{};
	auto stream = std::optional<bool>{};
	auto stream_opts = std::optional<bool>{};
	auto store = std::optional<bool>{};
	auto previous_response_id = std::optional<std::string>{};
	auto pairs = std::optional<std::vector<MetadataPair>>{};
	auto const read_choice = [](Body& v) { return decode_tool_choice(v, ApiDialect::Responses); };
	auto const read_effort = [](Body& v) { return decode_effort(v, ApiDialect::Responses); };
	auto const read_reasoning = [&read_effort](Body& v) -> Decoded<std::optional<Effort>> {
		auto effort_val = std::optional<Effort>{};
		return read_object(v, tolerated_fallback<UnknownPolicy::Reject>(reasoning_tolerated), opt_field("effort", effort_val, read_effort))
		    .transform([&effort_val] { return effort_val; });
	};
	auto const read_stream_opts = [](Body& v) -> Decoded<bool> {
		return read_object(v, reject_unknown, on_field("include_obfuscation", [](Body& m) { return neutral(m, Neutral::False); }))
		    .transform([] { return true; });
	};
	if (auto const ok = read_object(
	        root, tolerated_fallback<UnknownPolicy::Reject>(create_tolerated),
	        on_field("input", [&](Body& m) { return assign(input_items, m, [&](Body& v) { return input_items_of(v, fragments); }); }),
	        field("model", model, read_text), opt_field("instructions", instructions, read_text), opt_list_field("tools", tools, responses_tool),
	        opt_field("tool_choice", choice, read_choice), opt_field("text", format, text_config),
	        on_field("reasoning", [&](Body& m) {
		        return nullable<std::optional<Effort>>(m, read_reasoning)
		            .transform([&](std::optional<std::optional<Effort>> r) { chosen_effort = r.value_or(std::nullopt); });
	        }),
	        opt_field("max_output_tokens", max_output_tokens, read_int), opt_field("temperature", temperature, read_real),
	        opt_field("top_p", top_p, read_real), opt_field("stream", stream, read_bool), opt_field("stream_options", stream_opts, read_stream_opts),
	        opt_field("store", store, read_bool), opt_field("previous_response_id", previous_response_id, read_text),
	        opt_field("metadata", pairs, decode_metadata));
	    !ok) {
		return std::unexpected(ok.error());
	}
	return require(input_items, "input").and_then([&](std::vector<InputItem> req_input) -> Decoded<CreateRequest> {
		if (!stream.value_or(false) && stream_opts) {
			return refuse_at("stream_options", Conflict{.other = "stream"});
		}
		return CreateRequest{
		    .model = std::move(model),
		    .input = std::move(req_input),
		    .instructions = std::move(instructions),
		    .tools = std::move(tools),
		    .tool_choice = std::move(choice).value_or(ToolChoice{ToolChoiceMode::Auto}),
		    .format = std::move(format).value_or(TextFormat{TextFormatMode::Text}),
		    .effort = chosen_effort.value_or(Effort::High),
		    .max_output_tokens = max_output_tokens,
		    .temperature = temperature,
		    .top_p = top_p,
		    .delivery = stream.value_or(false) ? Delivery::Stream : Delivery::Whole,
		    .storage = store.value_or(true) ? Storage::Stored : Storage::Unstored,
		    .previous_response_id = std::move(previous_response_id),
		    .metadata = std::move(pairs).value_or(std::vector<MetadataPair>{}),
		};
	});
}

export struct DecodeResponsesBody {
	[[nodiscard]] auto operator()(Body& root, Fragments& fragments) const -> Decoded<CreateRequest> { return decode_responses_body(root, fragments); }
};

/** Decodes `POST /v1/responses` JSON bodies into `CreateRequest`, refusing every unknown or unsupported member. */
export using RequestDecoder = BodyDecoder<CreateRequest, DecodeResponsesBody>;

}
