// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:validate;

import std;
import engine.chat;
import engine.core;
import engine.grammar;
import engine.json;
import engine.model;
import engine.sampling;
import engine.sched;
import engine.store;
import :boundary;
import :error;
import :compile;

/**
 * A decoded request checked whole, once, at the boundary: what the decoder's shapes cannot say (the served model,
 * tool names, the tool choice against the tools, the budget, the sampling ranges, the chat template's rules, the
 * stored response a continuation names) is refused here by name, and what passes becomes the typed submission and
 * the response it will be answered with.
 */
namespace engine::openai {

/**
 * Maximum tool name length in OpenAI Responses and Chat Completions tool definitions (`[a-zA-Z0-9_-]{1,64}`).
 * @limitKind published
 * @owner src/openai/validate.cc
 * @unit bytes
 * @scope `tools[*].name` on `POST /v1/responses` and `POST /v1/chat/completions`
 * @constraint 1 to 64 ASCII characters matching `^[a-zA-Z0-9_-]{1,64}$`
 * @source OpenAI API specification / openai-python v3.59.0 (`FunctionTool.name`)
 * @quote "The name of the function to be called. Must be a-z, A-Z, 0-9, or contain underscores and dashes, with a maximum length of 64."
 * @verified 2026-12-09
 */
inline constexpr std::size_t max_tool_name_bytes = 64;

/** A validated Chat Completions request ready to run, plus its response metadata. */
export struct AdmittedChat {
	Submission submission;
	std::string completion_id;
	std::int64_t created;
	std::optional<std::int64_t> max_tokens;
	json::Delivery delivery;
	json::IncludeUsage include_usage;
	std::vector<std::string> stop;
};

/** A request the engine can run, and everything the service answers it with. */
export struct Admitted {
	Submission submission;
	/** The response as it opens: in progress, its output empty, every member it echoes set. */
	json::Response response;
	/** The request's input items with the ids its input items list shows. */
	std::vector<json::StoredInput> input;
	json::Delivery delivery;
};

[[nodiscard]] auto refuse(Code code, std::string message, std::optional<std::string> param) -> std::unexpected<ApiError> {
	return std::unexpected(ApiError{.code = code, .message = std::move(message), .param = std::move(param)});
}

[[nodiscard]] constexpr auto tool_name_char(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

/** Tool names are the sdk's `[a-zA-Z0-9_-]{1,64}` and distinct; each definition reads back as one JSON fragment. */
[[nodiscard]] auto check_tools(std::span<json::Tool const> tools) -> core::Result<void, ApiError> {
	for (auto const [index, tool] : std::views::enumerate(tools)) {
		auto const param = std::format("tools[{}].name", index);
		if (tool.name.empty() || tool.name.size() > max_tool_name_bytes || !std::ranges::all_of(tool.name, tool_name_char)) {
			return refuse(Code::InvalidToolName, std::format("tool names are 1 to {} letters, digits, '_' or '-'", max_tool_name_bytes),
			              param);
		}
		if (std::ranges::contains(tools.first(core::narrow<std::size_t>(index)), tool.name, &json::Tool::name)) {
			return refuse(Code::DuplicateToolName, std::format("the tool name '{}' is defined twice", tool.name), param);
		}
		// The chat format reads each definition back as one JSON fragment; within the request's other bounds, only
		// its length can exceed that fragment's.
		if (chat::definition(tool).size() > json::fragment_bounds.document_bytes) {
			return refuse(Code::ToolTooLarge,
			              std::format("the tool's definition is longer than {} bytes", json::fragment_bounds.document_bytes),
			              std::format("tools[{}]", index));
		}
	}
	return {};
}

/** A tool choice that demands a call names a tool the request defines, of the kind it says. */
[[nodiscard]] auto check_choice(json::ToolChoice const& choice, std::span<json::Tool const> tools) -> core::Result<void, ApiError> {
	if (auto const mode = core::alternative<json::ToolChoiceMode>(choice)) {
		if (*mode == json::ToolChoiceMode::Required && tools.empty()) {
			return refuse(Code::ToolChoiceWithoutTools, "tool_choice 'required' needs tools to call", "tool_choice");
		}
		return {};
	}
	if (tools.empty()) {
		return refuse(Code::ToolChoiceWithoutTools, "tool_choice names a tool, but the request defines no tools", "tool_choice");
	}
	auto const function = core::alternative<json::ForcedFunction>(choice);
	auto const name = function ? std::string_view{function->name} : std::string_view{std::get<json::ForcedCustom>(choice).name};
	auto const named = std::ranges::any_of(tools, [&](json::Tool const& tool) {
		return tool.name == name && std::holds_alternative<json::FunctionTool>(tool.input) == function.has_value();
	});
	if (!named) {
		return refuse(Code::UnknownTool,
		              std::format("tool_choice names '{}', which is no {} tool of the request", name, function ? "function" : "custom"),
		              "tool_choice.name");
	}
	return {};
}

/** `max_output_tokens` / `max_tokens` / `max_completion_tokens`, as the engine's limit: absent runs until context full. */
[[nodiscard]] auto limit_of(std::optional<std::int64_t> tokens, std::string_view param_name) -> core::Result<sched::Limit, ApiError> {
	if (!tokens) {
		return sched::Limit{sched::UntilContextFull{}};
	}
	if (*tokens < 1) {
		return refuse(Code::MaxOutputTokensBelowOne, std::format("{} must be at least 1", param_name), std::string{param_name});
	}
	if (std::cmp_greater(*tokens, model::max_positions)) {
		return refuse(Code::MaxOutputTokensAboveContext,
		              std::format("{} must be at most the context, {}", param_name, model::max_positions), std::string{param_name});
	}
	return sched::Limit{sched::AtMost{.tokens = core::narrow<sched::Count>(*tokens)}};
}

/** The model's recommended sampling for a reasoning effort: `none` turns thinking off. */
[[nodiscard]] constexpr auto defaults_of(json::Effort effort) -> sampling::Defaults {
	switch (effort) {
	case json::Effort::None:
		return sampling::instruct_defaults;
	case json::Effort::Low:
	case json::Effort::Medium:
	case json::Effort::High:
	case json::Effort::XHigh:
		return sampling::thinking_defaults;
	}
	std::unreachable();
}

[[nodiscard]] auto sampling_of(std::optional<double> temperature, std::optional<double> top_p, json::Effort effort, std::uint64_t seed)
    -> core::Result<sampling::Params, ApiError> {
	auto const params = sampling::parse({.temperature = temperature, .top_p = top_p}, defaults_of(effort), seed);
	if (params) {
		return *params;
	}
	switch (params.error().kind) {
	case sampling::ParamErrorKind::TemperatureOutOfRange:
		return refuse(Code::TemperatureOutOfRange, std::format("temperature must be from 0 to {}", sampling::temperature_maximum),
		              "temperature");
	case sampling::ParamErrorKind::TopPOutOfRange:
		return refuse(Code::TopPOutOfRange, "top_p must be from 0 to 1", "top_p");
	}
	std::unreachable();
}

/** A chat the template would refuse, as the api answers it: the item at fault, when one is. */
[[nodiscard]] auto shape_refusal(chat::ShapeError const& error, std::string_view list_name) -> ApiError {
	auto const param = error.item ? std::format("{}[{}]", list_name, *error.item) : std::string{list_name};
	switch (error.fault) {
	case chat::ShapeFault::MisplacedSystem:
		return ApiError{
		    .code = Code::SystemMessageNotFirst,
		    .message = "a system or developer message may only open the conversation, before every other item",
		    .param = param,
		};
	case chat::ShapeFault::NoUserQuery:
		return ApiError{.code = Code::NoUserQuery, .message = "the input holds no user message to answer", .param = param};
	}
	std::unreachable();
}

/**
 * The prompt of a continuation: the stored response's exact sequence, if it can be continued as this request asks.
 * The stored tokens already hold its instructions, tools and effort, so a request that changes any of them would be
 * a re-render, which a continuation never is.
 */
[[nodiscard]] auto continued(json::CreateRequest const& request, std::optional<store::Stored const&> previous)
    -> core::Result<Prompt, ApiError> {
	auto const& named = request.previous_response_id.value();
	if (!previous) {
		return refuse(Code::ResponseNotFound, std::format("no stored response has the id '{}'", named), "previous_response_id");
	}
	auto const& stored = previous->response;
	if (stored.status != json::ResponseStatus::Completed) {
		return refuse(Code::PreviousResponseIncomplete, "the previous response ended incomplete, so its turn cannot be continued",
		              "previous_response_id");
	}
	auto const mismatch = [](std::string_view member) {
		return refuse(Code::PreviousResponseMismatch, std::format("'{}' must equal the previous response's", member), std::string{member});
	};
	if (request.instructions != stored.instructions) {
		return mismatch("instructions");
	}
	if (request.tools != stored.tools) {
		return mismatch("tools");
	}
	if (request.effort != stored.effort) {
		return mismatch("reasoning.effort");
	}
	auto turns = chat::continuation(request.input);
	if (!turns) {
		return std::unexpected(shape_refusal(turns.error(), "input"));
	}
	return Prompt{Continued{.sequence = previous->sequence, .turns = *std::move(turns), .options = chat::options_of(request.effort)}};
}

[[nodiscard]] auto fresh(json::CreateRequest const& request) -> core::Result<Prompt, ApiError> {
	auto const instructions = request.instructions ? std::optional<std::string_view>{*request.instructions} : std::nullopt;
	auto conversation =
	    chat::conversation({.instructions = instructions, .items = request.input, .tools = request.tools, .effort = request.effort});
	if (!conversation) {
		return std::unexpected(shape_refusal(conversation.error(), "input"));
	}
	return Prompt{Fresh{.conversation = *std::move(conversation)}};
}

/** The prefix an input item's id carries, by its type. */
struct InputPrefix {
	[[nodiscard]] auto operator()(json::MessageItem const& /*item*/) const -> std::string_view {
		return "msg";
	}

	[[nodiscard]] auto operator()(json::FunctionCallItem const& /*item*/) const -> std::string_view {
		return "fc";
	}

	[[nodiscard]] auto operator()(json::FunctionOutputItem const& /*item*/) const -> std::string_view {
		return "fco";
	}

	[[nodiscard]] auto operator()(json::CustomCallItem const& /*item*/) const -> std::string_view {
		return "ctc";
	}

	[[nodiscard]] auto operator()(json::CustomOutputItem const& /*item*/) const -> std::string_view {
		return "ctco";
	}

	[[nodiscard]] auto operator()(json::ReasoningItem const& /*item*/) const -> std::string_view {
		return "rs";
	}
};

/** Where a continuation's stored response comes from: a store of the server's, read by id. */
export template<class L>
concept Lookup = requires(L& lookup, store::ResponseId id) {
	{ lookup.find(id) } -> std::same_as<std::optional<store::Stored const&>>;
};

/** A caller that keeps no stored responses (the cli): a continuation is refused by name, never looked up. */
export struct Storeless {
	[[nodiscard]] constexpr auto operator==(Storeless const&) const -> bool = default;
};

/** The prompt a request continues from, through a store: the stored response its id names, if it is kept. */
template<Lookup L>
[[nodiscard]] auto prompt_of(json::CreateRequest const& request, L& store) -> core::Result<Prompt, ApiError> {
	if (!request.previous_response_id) {
		return fresh(request);
	}
	auto const id = store::ResponseId::parse(*request.previous_response_id);
	return continued(request, id ? store.find(*id) : std::nullopt);
}

[[nodiscard]] inline auto prompt_of(json::CreateRequest const& request, Storeless /*storeless*/) -> core::Result<Prompt, ApiError> {
	if (!request.previous_response_id) {
		return fresh(request);
	}
	return refuse(Code::PreviousResponseUnavailable, "this caller keeps no stored responses to continue", "previous_response_id");
}

/** Where a continuation may come from: a store, or none at all. */
export template<class P>
concept Previous = requires(P& previous, json::CreateRequest const& request) {
	{ prompt_of(request, previous) } -> std::same_as<core::Result<Prompt, ApiError>>;
};

/**
 * Checks a decoded request in the api's order (model, tools, tool choice, the output grammar, budget, sampling, then
 * the chat or the continuation) and admits it, or refuses it with the first fault. The grammar is compiled here, so a
 * feature it does not implement is refused before the engine sees the request.
 */
export template<Sources S, Previous P>
[[nodiscard]] auto admit(json::CreateRequest request, std::string_view tag, S& sources, P& previous) -> core::Result<Admitted, ApiError> {
	if (request.model && *request.model != model_id) {
		return refuse(Code::ModelNotFound, std::format("the model '{}' does not exist; this server serves '{}'", *request.model, model_id),
		              "model");
	}
	if (auto const tools = check_tools(request.tools); !tools) {
		return std::unexpected(tools.error());
	}
	if (auto const choice = check_choice(request.tool_choice, request.tools); !choice) {
		return std::unexpected(choice.error());
	}
	auto compiled = compile_output(output_request(request.tools, request.tool_choice, request.format, request.effort));
	if (!compiled) {
		return std::unexpected(compiled.error());
	}
	auto const limit = limit_of(request.max_output_tokens, "max_output_tokens");
	if (!limit) {
		return std::unexpected(limit.error());
	}
	auto const sampled = sampling_of(request.temperature, request.top_p, request.effort, sources.draw());
	if (!sampled) {
		return std::unexpected(sampled.error());
	}
	auto prompt = prompt_of(request, previous);
	if (!prompt) {
		return std::unexpected(prompt.error());
	}
	auto const defaults = defaults_of(request.effort);
	auto response = json::Response{
	    .id = store::ResponseId{.high = sources.draw(), .low = sources.draw()}.text(),
	    .created_at = sources.unix_seconds(),
	    .completed_at = std::nullopt,
	    .status = json::ResponseStatus::InProgress,
	    .instructions = request.instructions,
	    .metadata = std::move(request.metadata),
	    .model = std::string{model_id},
	    .output = {},
	    .tools = request.tools,
	    .tool_choice = request.tool_choice,
	    .temperature = request.temperature.value_or(defaults.temperature),
	    .top_p = request.top_p.value_or(defaults.top_p),
	    .format = request.format,
	    .effort = request.effort,
	    .max_output_tokens = request.max_output_tokens,
	    .previous_response_id = request.previous_response_id,
	    .storage = request.storage,
	    .usage = std::nullopt,
	};
	auto input = std::vector<json::StoredInput>{};
	input.reserve(request.input.size());
	for (auto& item : request.input) {
		auto id = fresh_id(sources, std::visit(InputPrefix{}, item));
		input.push_back(json::StoredInput{.id = std::move(id), .item = std::move(item)});
	}
	return Admitted{
	    .submission =
	        Submission{
	            .tag = std::string{tag},
	            .prompt = *std::move(prompt),
	            .grammar = *std::move(compiled),
	            .tools = std::move(request.tools),
	            .sampling = *sampled,
	            .limit = *limit,
	        },
	    .response = std::move(response),
	    .input = std::move(input),
	    .delivery = request.delivery,
	};
}

/** Checks a decoded Chat Completions request at the boundary and admits it, or refuses it with the first fault. */
export template<Sources S>
[[nodiscard]] auto admit_chat(json::ChatCompletionRequest request, std::string_view tag, S& sources)
    -> core::Result<AdmittedChat, ApiError> {
	if (request.model && *request.model != model_id) {
		return refuse(Code::ModelNotFound, std::format("the model '{}' does not exist; this server serves '{}'", *request.model, model_id),
		              "model");
	}
	if (auto const tools = check_tools(request.tools); !tools) {
		return std::unexpected(tools.error());
	}
	if (auto const choice = check_choice(request.tool_choice, request.tools); !choice) {
		return std::unexpected(choice.error());
	}
	auto compiled = compile_output(output_request(request.tools, request.tool_choice, request.format, request.effort));
	if (!compiled) {
		return std::unexpected(compiled.error());
	}
	auto const limit_param = request.limit_field == json::TokenLimitField::MaxTokens ? std::string_view{"max_tokens"}
	                                                                                 : std::string_view{"max_completion_tokens"};
	auto const limit = limit_of(request.max_completion_tokens, limit_param);
	if (!limit) {
		return std::unexpected(limit.error());
	}
	auto const seed = request.seed ? std::bit_cast<std::uint64_t>(*request.seed) : sources.draw();
	auto const sampled = sampling_of(request.temperature, request.top_p, request.effort, seed);
	if (!sampled) {
		return std::unexpected(sampled.error());
	}
	auto conversation = chat::chat_conversation({.messages = request.messages, .tools = request.tools, .effort = request.effort});
	if (!conversation) {
		return std::unexpected(shape_refusal(conversation.error(), "messages"));
	}
	return AdmittedChat{
	    .submission =
	        Submission{
	            .tag = std::string{tag},
	            .prompt = Fresh{.conversation = *std::move(conversation)},
	            .grammar = *std::move(compiled),
	            .tools = std::move(request.tools),
	            .sampling = *sampled,
	            .limit = *limit,
	        },
	    .completion_id = fresh_id(sources, "chatcmpl"),
	    .created = sources.unix_seconds(),
	    .max_tokens = request.max_completion_tokens,
	    .delivery = request.delivery,
	    .include_usage = request.include_usage,
	    .stop = std::move(request.stop),
	};
}

/**
 * The boundary as a value: the Responses and Chat Completions decoders and admission after them, the one path from
 * create bodies to validated submissions, for the server and the cli alike.
 */
export class Gate {
public:
	[[nodiscard]] static auto make() -> core::Result<Gate, json::ReadError> {
		auto decoder = json::RequestDecoder::make();
		if (!decoder) {
			return std::unexpected(decoder.error());
		}
		auto chat_decoder = json::ChatRequestDecoder::make();
		if (!chat_decoder) {
			return std::unexpected(chat_decoder.error());
		}
		return Gate{*std::move(decoder), *std::move(chat_decoder)};
	}

	/** A create body whose storage extends `json::padding` bytes past its end, read in place, admitted. */
	template<Sources S, Previous P>
	[[nodiscard]] auto admit_padded(json::PaddedView body, std::string_view tag, S& sources, P& previous)
	    -> core::Result<Admitted, ApiError> {
		auto decoded = decoder_.decode(body);
		if (!decoded) {
			return std::unexpected(refusal(decoded.error()));
		}
		return admit(*std::move(decoded), tag, sources, previous);
	}

	/** A create body, copied into the decoder's padded buffer, admitted. */
	template<Sources S, Previous P>
	[[nodiscard]] auto admit_text(std::string_view body, std::string_view tag, S& sources, P& previous)
	    -> core::Result<Admitted, ApiError> {
		auto decoded = decoder_.decode_copy(body);
		if (!decoded) {
			return std::unexpected(refusal(decoded.error()));
		}
		return admit(*std::move(decoded), tag, sources, previous);
	}

	/** A Chat Completions create body whose storage extends `json::padding` bytes past its end, read in place, admitted. */
	template<Sources S>
	[[nodiscard]] auto admit_chat_padded(json::PaddedView body, std::string_view tag, S& sources) -> core::Result<AdmittedChat, ApiError> {
		auto decoded = chat_decoder_.decode(body);
		if (!decoded) {
			return std::unexpected(refusal(decoded.error()));
		}
		return admit_chat(*std::move(decoded), tag, sources);
	}

	/** A Chat Completions create body, copied into the decoder's padded buffer, admitted. */
	template<Sources S>
	[[nodiscard]] auto admit_chat_text(std::string_view body, std::string_view tag, S& sources) -> core::Result<AdmittedChat, ApiError> {
		auto decoded = chat_decoder_.decode_copy(body);
		if (!decoded) {
			return std::unexpected(refusal(decoded.error()));
		}
		return admit_chat(*std::move(decoded), tag, sources);
	}

private:
	Gate(json::RequestDecoder decoder, json::ChatRequestDecoder chat_decoder)
	    : decoder_{std::move(decoder)}, chat_decoder_{std::move(chat_decoder)} {}

	json::RequestDecoder decoder_;
	json::ChatRequestDecoder chat_decoder_;
};

/**
 * Plain text as a request: one user message with every default the api gives an absent member (thinking at `xhigh`,
 * no tools, free text, the context as the budget), answered whole and not stored. The text must be utf-8.
 */
export template<Sources S>
[[nodiscard]] auto say(std::string text, std::string_view tag, S& sources) -> core::Result<Admitted, ApiError> {
	auto request = json::CreateRequest{
	    .model = std::nullopt,
	    .input = {json::MessageItem{.role = json::Role::User, .text = std::move(text)}},
	    .instructions = std::nullopt,
	    .tools = {},
	    .tool_choice = json::ToolChoiceMode::Auto,
	    .format = json::TextFormatMode::Text,
	    .effort = json::Effort::XHigh,
	    .max_output_tokens = std::nullopt,
	    .temperature = std::nullopt,
	    .top_p = std::nullopt,
	    .delivery = json::Delivery::Whole,
	    .storage = json::Storage::Unstored,
	    .previous_response_id = std::nullopt,
	    .metadata = {},
	};
	auto storeless = Storeless{};
	return admit(std::move(request), tag, sources, storeless);
}

}
