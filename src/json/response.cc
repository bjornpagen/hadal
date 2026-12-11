// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:response;

import std;
import engine.core;
import :core;
import :write;
import :schema;

/** OpenAI Responses wire types and bounded writers (whole responses, SSE stream events, input item lists, deletions). */
namespace engine::json {

export enum class ItemStatus : std::uint8_t { InProgress, Completed, Incomplete };
export enum class ResponseStatus : std::uint8_t { InProgress, Completed, Incomplete };
export enum class Lifecycle : std::uint8_t { Created, InProgress, Completed, Incomplete };
export enum class PartKind : std::uint8_t { OutputText, ReasoningText };
export enum class Stream : std::uint8_t { OutputText, ReasoningText, Arguments, CustomInput };

export struct ReasoningOutput { std::string id; std::string text; ItemStatus status; [[nodiscard]] auto operator==(ReasoningOutput const&) const -> bool = default; };
export struct MessageOutput { std::string id; std::string text; ItemStatus status; [[nodiscard]] auto operator==(MessageOutput const&) const -> bool = default; };
export struct FunctionCallOutput { std::string id; std::string call_id; std::string name; std::string arguments; ItemStatus status; [[nodiscard]] auto operator==(FunctionCallOutput const&) const -> bool = default; };
export struct CustomCallOutput { std::string id; std::string call_id; std::string name; std::string input; [[nodiscard]] auto operator==(CustomCallOutput const&) const -> bool = default; };
export using OutputItem = std::variant<ReasoningOutput, MessageOutput, FunctionCallOutput, CustomCallOutput>;

/** Token counts; total is derived on write. Cached counts are part of input, reasoning of output. */
export struct Usage {
	std::uint64_t input_tokens;
	std::uint64_t cached_tokens;
	std::uint64_t output_tokens;
	std::uint64_t reasoning_tokens;
	[[nodiscard]] auto operator==(Usage const&) const -> bool = default;
};

export struct Response {
	std::string id;
	std::int64_t created_at;
	std::optional<std::int64_t> completed_at;
	ResponseStatus status;
	std::optional<std::string> instructions;
	std::vector<MetadataPair> metadata;
	std::string model;
	std::vector<OutputItem> output;
	std::vector<Tool> tools;
	ToolChoice tool_choice;
	double temperature;
	double top_p;
	TextFormat format;
	Effort effort;
	std::optional<std::int64_t> max_output_tokens;
	std::optional<std::string> previous_response_id;
	Storage storage;
	std::optional<Usage> usage;
	[[nodiscard]] auto operator==(Response const&) const -> bool = default;
};

export struct StoredInput { std::string id; InputItem item; [[nodiscard]] auto operator==(StoredInput const&) const -> bool = default; };
export struct Failure { std::string_view code; std::string_view message; };
export struct ResponseEvent { Lifecycle lifecycle; Response const& response; };
export struct FailedEvent { Response const& response; Failure failure; };
export struct ItemAdded { std::uint32_t output_index; OutputItem const& item; };
export struct ItemDone { std::uint32_t output_index; OutputItem const& item; };
export struct PartAdded { std::string_view item_id; std::uint32_t output_index; PartKind kind; };
export struct PartDone { std::string_view item_id; std::uint32_t output_index; PartKind kind; std::string_view text; };
export struct TextDelta { Stream stream; std::string_view item_id; std::uint32_t output_index; std::string_view delta; };
export struct TextDone { Stream stream; std::string_view item_id; std::uint32_t output_index; std::string_view text; };
export struct ErrorEvent { std::string_view code; std::string_view message; std::optional<std::string_view> param; };

export using StreamEvent =
    std::variant<ResponseEvent, FailedEvent, ItemAdded, ItemDone, PartAdded, PartDone, TextDelta, TextDone, ErrorEvent>;

inline constexpr auto item_status_names = core::EnumMap<ItemStatus, 3>{{{
    {"in_progress", ItemStatus::InProgress}, {"completed", ItemStatus::Completed}, {"incomplete", ItemStatus::Incomplete},
}}};
inline constexpr auto response_status_names = core::EnumMap<ResponseStatus, 3>{{{
    {"in_progress", ResponseStatus::InProgress}, {"completed", ResponseStatus::Completed}, {"incomplete", ResponseStatus::Incomplete},
}}};
inline constexpr auto lifecycle_names = core::EnumMap<Lifecycle, 4>{{{
    {"response.created", Lifecycle::Created}, {"response.in_progress", Lifecycle::InProgress},
    {"response.completed", Lifecycle::Completed}, {"response.incomplete", Lifecycle::Incomplete},
}}};

enum class StreamScope : std::uint8_t { Part, Item };
struct StreamMeta { std::string_view delta; std::string_view done; std::string_view member; StreamScope scope; };

inline constexpr auto stream_meta = std::array<StreamMeta, 4>{{
    {.delta = "response.output_text.delta", .done = "response.output_text.done", .member = "text", .scope = StreamScope::Part},
    {.delta = "response.reasoning_text.delta", .done = "response.reasoning_text.done", .member = "text", .scope = StreamScope::Part},
    {.delta = "response.function_call_arguments.delta", .done = "response.function_call_arguments.done", .member = "arguments", .scope = StreamScope::Item},
    {.delta = "response.custom_tool_call_input.delta", .done = "response.custom_tool_call_input.done", .member = "input", .scope = StreamScope::Item},
}};
static_assert(item_status_names.valid_unique() && response_status_names.valid_unique() && lifecycle_names.valid_unique());
static_assert(std::to_underlying(Stream::CustomInput) + 1 == stream_meta.size());

auto check_usage_invariants(Usage const& usage) -> void {
	core::invariant(usage.cached_tokens <= usage.input_tokens && usage.reasoning_tokens <= usage.output_tokens);
	core::invariant(usage.output_tokens <= std::numeric_limits<std::uint64_t>::max() - usage.input_tokens);
}

enum class Shown : std::uint8_t { Opening, Whole };

template<Sink O>
auto put_content_part(Members<O>& part, PartKind kind, std::string_view text) -> void {
	part.string("type", kind == PartKind::OutputText ? "output_text" : "reasoning_text");
	part.string("text", text);
	if (kind == PartKind::OutputText) {
		part.array("annotations", [](Elements<O>&) {});
		part.array("logprobs", [](Elements<O>&) {});
	}
}

template<Sink O>
auto put_call_fields(Members<O>& item, std::string_view type, std::string_view call_id, std::string_view name, std::string_view key,
                     std::string_view payload, std::optional<ItemStatus> status) -> void {
	item.string("type", type);
	item.string("call_id", call_id);
	item.string("name", name);
	item.string(key, payload);
	if (status) {
		item.string("status", item_status_names.name(*status));
	}
}

template<Sink O>
auto put_output_item(Members<O>& item, OutputItem const& output, Shown shown) -> void {
	auto const whole = shown == Shown::Whole;
	auto const status = [whole](ItemStatus s) { return whole ? s : ItemStatus::InProgress; };
	auto const payload = [whole](std::string_view text) { return whole ? text : std::string_view{}; };
	core::match(
	    output,
	    [&](ReasoningOutput const& r) {
		    item.string("id", r.id);
		    item.string("type", "reasoning");
		    item.array("summary", [](Elements<O>&) {});
		    item.array("content", [&](Elements<O>& parts) {
			    if (whole) {
				    parts.object([&](Members<O>& part) { put_content_part(part, PartKind::ReasoningText, r.text); });
			    }
		    });
		    item.string("status", item_status_names.name(status(r.status)));
	    },
	    [&](MessageOutput const& m) {
		    item.string("id", m.id);
		    item.string("type", "message");
		    item.string("role", "assistant");
		    item.string("status", item_status_names.name(status(m.status)));
		    item.array("content", [&](Elements<O>& parts) {
			    if (whole) {
				    parts.object([&](Members<O>& part) { put_content_part(part, PartKind::OutputText, m.text); });
			    }
		    });
	    },
	    [&](FunctionCallOutput const& c) {
		    item.string("id", c.id);
		    put_call_fields(item, "function_call", c.call_id, c.name, "arguments", payload(c.arguments), status(c.status));
	    },
	    [&](CustomCallOutput const& c) {
		    item.string("id", c.id);
		    put_call_fields(item, "custom_tool_call", c.call_id, c.name, "input", payload(c.input), std::nullopt);
	    });
}

template<Sink O>
auto put_tool(Elements<O>& tools, Tool const& tool) -> void {
	tools.object([&tool](Members<O>& written) {
		core::match(
		    tool.input,
		    [&](FunctionTool const& fn) {
			    written.string("type", "function");
			    written.string("name", tool.name);
			    written.nullable("description", tool.description);
			    written.nullable("parameters", fn.parameters);
			    written.boolean("strict", true);
		    },
		    [&](CustomTool const& custom) {
			    written.string("type", "custom");
			    written.string("name", tool.name);
			    if (tool.description) {
				    written.string("description", *tool.description);
			    }
			    written.object("format", [&custom](Members<O>& format) {
				    if (!custom.grammar) {
					    format.string("type", "text");
					    return;
				    }
				    format.string("type", "grammar");
				    format.string("syntax", grammar_syntax_names.name(custom.grammar->syntax));
				    format.string("definition", custom.grammar->definition);
			    });
		    });
	});
}

template<Sink O>
auto put_tool_choice(Members<O>& members, ToolChoice const& choice) -> void {
	auto const put_forced = [&](std::string_view type, std::string_view name) {
		members.object("tool_choice", [type, name](Members<O>& f) { f.string("type", type); f.string("name", name); });
	};
	core::match(
	    choice,
	    [&](ToolChoiceMode mode) { members.string("tool_choice", tool_choice_names.name(mode)); },
	    [&](ForcedFunction const& fn) { put_forced("function", fn.name); },
	    [&](ForcedCustom const& custom) { put_forced("custom", custom.name); });
}

template<Sink O>
auto put_format(Members<O>& text, TextFormat const& format) -> void {
	text.object("format", [&format](Members<O>& written) {
		core::match(
		    format,
		    [&](TextFormatMode mode) { written.string("type", text_format_names.name(mode)); },
		    [&](JsonSchemaFormat const& schema) {
			    written.string("type", "json_schema");
			    written.string("name", schema.name);
			    if (schema.description) {
				    written.string("description", *schema.description);
			    }
			    written.json("schema", schema.schema);
			    written.boolean("strict", true);
		    });
	});
	text.string("verbosity", "medium");
}

template<Sink O>
auto put_response(Members<O>& members, Response const& response, std::optional<Failure> failure) -> void {
	members.string("id", response.id);
	members.string("object", "response");
	members.integer("created_at", response.created_at);
	members.nullable("completed_at", response.completed_at);
	if (failure) {
		members.string("status", "failed");
		members.object("error", [&failure](Members<O>& err) { err.string("code", failure->code); err.string("message", failure->message); });
	} else {
		members.string("status", response_status_names.name(response.status));
		members.null("error");
	}
	if (!failure && response.status == ResponseStatus::Incomplete) {
		members.object("incomplete_details", [](Members<O>& d) { d.string("reason", "max_output_tokens"); });
	} else {
		members.null("incomplete_details");
	}
	members.nullable("instructions", response.instructions);
	members.object("metadata", [&response](Members<O>& pairs) {
		for (auto const& pair : response.metadata) {
			pairs.string(pair.key, pair.value);
		}
	});
	members.string("model", response.model);
	members.array("output", [&response](Elements<O>& items) {
		for (auto const& item : response.output) {
			items.object([&item](Members<O>& written) { put_output_item(written, item, Shown::Whole); });
		}
	});
	members.boolean("parallel_tool_calls", true);
	members.real("temperature", response.temperature);
	put_tool_choice(members, response.tool_choice);
	members.array("tools", [&response](Elements<O>& tools) {
		for (auto const& tool : response.tools) {
			put_tool(tools, tool);
		}
	});
	members.real("top_p", response.top_p);
	members.boolean("background", false);
	members.nullable("max_output_tokens", response.max_output_tokens);
	members.nullable("previous_response_id", response.previous_response_id);
	members.object("reasoning", [&response](Members<O>& r) { r.string("effort", effort_names.name(response.effort)); r.null("summary"); });
	members.string("service_tier", "default");
	members.boolean("store", response.storage == Storage::Stored);
	members.object("text", [&response](Members<O>& text) { put_format(text, response.format); });
	members.integer("top_logprobs", 0);
	members.string("truncation", "disabled");
	if (response.usage) {
		auto const& u = *response.usage;
		check_usage_invariants(u);
		members.object("usage", [&u](Members<O>& inner) {
			inner.integer("input_tokens", u.input_tokens);
			inner.object("input_tokens_details", [&u](Members<O>& d) { d.integer("cached_tokens", u.cached_tokens); d.integer("cache_write_tokens", 0); });
			inner.integer("output_tokens", u.output_tokens);
			inner.object("output_tokens_details", [&u](Members<O>& d) { d.integer("reasoning_tokens", u.reasoning_tokens); });
			inner.integer("total_tokens", u.input_tokens + u.output_tokens);
		});
	} else {
		members.null("usage");
	}
}

template<Sink O>
auto put_event(Members<O>& members, StreamEvent const& event, std::uint64_t sequence) -> void {
	auto const put_resp = [&](std::string_view type, Response const& resp, std::optional<Failure> fail) {
		members.string("type", type);
		members.object("response", [&](Members<O>& r) { put_response(r, resp, fail); });
	};
	auto const put_item = [&](std::string_view type, std::uint32_t idx, OutputItem const& item, Shown shown) {
		members.string("type", type);
		members.integer("output_index", idx);
		members.object("item", [&](Members<O>& written) { put_output_item(written, item, shown); });
	};
	auto const put_part = [&](std::string_view type, std::string_view id, std::uint32_t idx, PartKind kind, std::string_view text) {
		members.string("type", type);
		members.string("item_id", id);
		members.integer("output_index", idx);
		members.integer("content_index", 0);
		members.object("part", [kind, text](Members<O>& part) { put_content_part(part, kind, text); });
	};
	auto const put_text = [&](Stream stream, std::string_view type, std::string_view id, std::uint32_t idx, std::string_view key,
	                          std::string_view text) {
		members.string("type", type);
		members.string("item_id", id);
		members.integer("output_index", idx);
		if (stream_meta[std::to_underlying(stream)].scope == StreamScope::Part) {
			members.integer("content_index", 0);
		}
		members.string(key, text);
		if (stream == Stream::OutputText) {
			members.array("logprobs", [](Elements<O>&) {});
		}
	};
	core::match(
	    event,
	    [&](ResponseEvent const& e) { put_resp(lifecycle_names.name(e.lifecycle), e.response, std::nullopt); },
	    [&](FailedEvent const& e) { put_resp("response.failed", e.response, e.failure); },
	    [&](ItemAdded const& e) { put_item("response.output_item.added", e.output_index, e.item, Shown::Opening); },
	    [&](ItemDone const& e) { put_item("response.output_item.done", e.output_index, e.item, Shown::Whole); },
	    [&](PartAdded const& e) { put_part("response.content_part.added", e.item_id, e.output_index, e.kind, {}); },
	    [&](PartDone const& e) { put_part("response.content_part.done", e.item_id, e.output_index, e.kind, e.text); },
	    [&](TextDelta const& e) { put_text(e.stream, stream_meta[std::to_underlying(e.stream)].delta, e.item_id, e.output_index, "delta", e.delta); },
	    [&](TextDone const& e) {
		    auto const& meta = stream_meta[std::to_underlying(e.stream)];
		    put_text(e.stream, meta.done, e.item_id, e.output_index, meta.member, e.text);
	    },
	    [&](ErrorEvent const& e) {
		    members.string("type", "error");
		    members.string("code", e.code);
		    members.string("message", e.message);
		    members.nullable("param", e.param);
	    });
	members.integer("sequence_number", sequence);
}

template<Sink O>
auto put_stored_input(Members<O>& item, InputItem const& input) -> void {
	auto const put_output = [&](std::string_view type, std::string_view call_id, std::string_view output, std::optional<ItemStatus> status) {
		item.string("type", type);
		item.string("call_id", call_id);
		item.string("output", output);
		if (status) {
			item.string("status", item_status_names.name(*status));
		}
	};
	core::match(
	    input,
	    [&](MessageItem const& m) {
		    item.string("type", "message");
		    item.string("role", role_names.name(m.role));
		    item.string("status", "completed");
		    item.array("content", [&m](Elements<O>& parts) {
			    parts.object([&m](Members<O>& part) {
				    part.string("type", m.role == Role::Assistant ? "output_text" : "input_text");
				    part.string("text", m.text);
				    if (m.role == Role::Assistant) {
					    part.array("annotations", [](Elements<O>&) {});
				    }
			    });
		    });
	    },
	    [&](FunctionCallItem const& c) { put_call_fields(item, "function_call", c.call_id, c.name, "arguments", c.arguments.text(), ItemStatus::Completed); },
	    [&](FunctionOutputItem const& o) { put_output("function_call_output", o.call_id, o.output, ItemStatus::Completed); },
	    [&](CustomCallItem const& c) { put_call_fields(item, "custom_tool_call", c.call_id, c.name, "input", c.input, std::nullopt); },
	    [&](CustomOutputItem const& o) { put_output("custom_tool_call_output", o.call_id, o.output, std::nullopt); },
	    [&](ReasoningItem const& r) {
		    item.string("type", "reasoning");
		    item.array("summary", [](Elements<O>&) {});
		    item.array("content", [&r](Elements<O>& parts) {
			    parts.object([&r](Members<O>& part) { put_content_part(part, PartKind::ReasoningText, r.text); });
		    });
	    });
}

export [[nodiscard]] auto append(Buffer& buffer, Response const& response) -> core::Result<void, Overflow> {
	return append_object(buffer, [&response](auto& members) { put_response(members, response, std::nullopt); });
}
export [[nodiscard]] auto encode(Response const& response) -> std::string {
	return encode_object([&response](auto& members) { put_response(members, response, std::nullopt); });
}
export [[nodiscard]] auto append(Buffer& buffer, StreamEvent const& event, std::uint64_t sequence) -> core::Result<void, Overflow> {
	return append_object(buffer, [&](auto& members) { put_event(members, event, sequence); });
}
export [[nodiscard]] auto measure(StreamEvent const& event, std::uint64_t sequence) -> std::size_t {
	return measure_object([&](auto& members) { put_event(members, event, sequence); });
}

export [[nodiscard]] auto encode_input_items(std::span<StoredInput const> page, bool more) -> std::string {
	return encode_object([&]<class O>(Members<O>& list) {
		list.string("object", "list");
		list.array("data", [&page](Elements<O>& items) {
			for (auto const& stored : page) {
				items.object([&stored](Members<O>& item) { item.string("id", stored.id); put_stored_input(item, stored.item); });
			}
		});
		list.nullable("first_id", page.empty() ? std::nullopt : std::optional<std::string_view>{page.front().id});
		list.nullable("last_id", page.empty() ? std::nullopt : std::optional<std::string_view>{page.back().id});
		list.boolean("has_more", more);
	});
}

export [[nodiscard]] auto encode_deleted(std::string_view id) -> std::string {
	return encode_object([id](auto& d) { d.string("id", id); d.string("object", "response.deleted"); d.boolean("deleted", true); });
}

}
