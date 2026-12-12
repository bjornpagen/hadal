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

/** Boundary validation shared by Responses and Chat Completions: refuses invalid requests by name before admission. */
namespace engine::openai {

// @limitKind published: OpenAI Responses/Chat tool name ceiling (`[a-zA-Z0-9_-]{1,64}`, openai-python v3.59.0).
inline constexpr std::size_t max_tool_name_bytes = 64;

export struct AdmittedChat {
	Submission submission;
	std::string completion_id;
	std::int64_t created;
	std::optional<std::int64_t> max_tokens;
	json::Delivery delivery;
	json::IncludeUsage include_usage;
	json::Logprobs logprobs;
	std::vector<std::string> stop;
};

export struct Admitted {
	Submission submission;
	json::Response response;
	std::vector<json::StoredInput> input;
	json::Delivery delivery;
};

[[nodiscard]] auto refuse(Code code, std::string message, std::optional<std::string> param) -> std::unexpected<ApiError> {
	return std::unexpected(ApiError{.code = code, .message = std::move(message), .param = std::move(param)});
}

[[nodiscard]] constexpr auto tool_name_char(char c) -> bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

[[nodiscard]] auto check_tools(std::span<json::Tool const> tools) -> core::Result<void, ApiError> {
	for (auto const [index, tool] : std::views::enumerate(tools)) {
		auto const param = std::format("tools[{}].name", index);
		if (tool.name.empty() || tool.name.size() > max_tool_name_bytes || !std::ranges::all_of(tool.name, tool_name_char)) {
			return refuse(Code::InvalidToolName, std::format("tool names are 1 to {} letters, digits, '_' or '-'", max_tool_name_bytes), param);
		}
		if (std::ranges::contains(tools.first(core::narrow<std::size_t>(index)), tool.name, &json::Tool::name)) {
			return refuse(Code::DuplicateToolName, std::format("the tool name '{}' is defined twice", tool.name), param);
		}
		if (chat::definition(tool).size() > json::fragment_bounds.document_bytes) {
			return refuse(Code::ToolTooLarge, std::format("the tool's definition is longer than {} bytes", json::fragment_bounds.document_bytes),
			              std::format("tools[{}]", index));
		}
	}
	return {};
}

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
	auto const fn = core::alternative<json::ForcedFunction>(choice);
	auto const name = fn ? std::string_view{fn->name} : std::string_view{std::get<json::ForcedCustom>(choice).name};
	auto const named = std::ranges::any_of(tools, [&](json::Tool const& t) {
		return t.name == name && std::holds_alternative<json::FunctionTool>(t.input) == fn.has_value();
	});
	if (!named) {
		return refuse(Code::UnknownTool,
		              std::format("tool_choice names '{}', which is no {} tool of the request", name, fn ? "function" : "custom"),
		              "tool_choice.name");
	}
	return {};
}

[[nodiscard]] auto limit_of(std::optional<std::int64_t> tokens, std::string_view param_name) -> core::Result<sched::Limit, ApiError> {
	if (!tokens) {
		return sched::Limit{sched::UntilContextFull{}};
	}
	if (*tokens < 1) {
		return refuse(Code::MaxOutputTokensBelowOne, std::format("{} must be at least 1", param_name), std::string{param_name});
	}
	if (std::cmp_greater(*tokens, model::max_positions)) {
		return refuse(Code::MaxOutputTokensAboveContext, std::format("{} must be at most the context, {}", param_name, model::max_positions),
		              std::string{param_name});
	}
	return sched::Limit{sched::AtMost{.tokens = core::narrow<sched::Count>(*tokens)}};
}

[[nodiscard]] constexpr auto defaults_of(json::Effort effort) -> sampling::Defaults {
	return effort == json::Effort::None ? sampling::instruct_defaults : sampling::thinking_defaults;
}

[[nodiscard]] auto sampling_of(std::optional<double> temperature, std::optional<double> top_p, json::Effort effort, std::uint64_t seed)
    -> core::Result<sampling::Params, ApiError> {
	return sampling::parse({.temperature = temperature, .top_p = top_p}, defaults_of(effort), seed).transform_error([](sampling::ParamError e) {
		switch (e.kind) {
		case sampling::ParamErrorKind::TemperatureOutOfRange:
			return ApiError{.code = Code::TemperatureOutOfRange,
			                .message = std::format("temperature must be from 0 to {}", sampling::temperature_maximum),
			                .param = "temperature"};
		case sampling::ParamErrorKind::TopPOutOfRange:
			return ApiError{.code = Code::TopPOutOfRange, .message = "top_p must be from 0 to 1", .param = "top_p"};
		}
		std::unreachable();
	});
}

struct CommonChecked {
	std::optional<grammar::Grammar> grammar;
	sched::Limit limit;
	sampling::Params sampling;
};

[[nodiscard]] auto validate_common(std::optional<std::string> const& model, std::span<json::Tool const> tools, json::ToolChoice const& choice,
                                   json::TextFormat const& format, json::Effort effort, std::optional<std::int64_t> max_tokens,
                                   std::string_view limit_param, std::optional<double> temperature, std::optional<double> top_p,
                                   std::uint64_t seed) -> core::Result<CommonChecked, ApiError> {
	if (model && *model != model_id) {
		return refuse(Code::ModelNotFound, std::format("the model '{}' does not exist; this server serves '{}'", *model, model_id), "model");
	}
	return check_tools(tools)
	    .and_then([&] { return check_choice(choice, tools); })
	    .and_then([&] { return compile_output(output_request(tools, choice, format, effort)); })
	    .and_then([&](std::optional<grammar::Grammar> g) {
		    return limit_of(max_tokens, limit_param).and_then([&](sched::Limit lim) {
			    return sampling_of(temperature, top_p, effort, seed).transform([&](sampling::Params s) {
				    return CommonChecked{.grammar = std::move(g), .limit = lim, .sampling = s};
			    });
		    });
	    });
}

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
	auto const mismatch = [](std::string_view m) {
		return refuse(Code::PreviousResponseMismatch, std::format("'{}' must equal the previous response's", m), std::string{m});
	};
	if (request.instructions != stored.instructions) { return mismatch("instructions"); }
	if (request.tools != stored.tools) { return mismatch("tools"); }
	if (request.effort != stored.effort) { return mismatch("reasoning.effort"); }
	return Prompt{Continued{.sequence = previous->sequence, .turns = chat::continuation(request.input), .options = chat::options_of(request.effort)}};
}

[[nodiscard]] auto fresh(json::CreateRequest const& request) -> Prompt {
	auto const instructions = request.instructions ? std::optional<std::string_view>{*request.instructions} : std::nullopt;
	return Prompt{Fresh{.conversation = chat::conversation(
	                        {.instructions = instructions, .items = request.input, .tools = request.tools, .effort = request.effort})}};
}

[[nodiscard]] auto input_prefix(json::InputItem const& item) -> std::string_view {
	return core::match(
	    item, [](json::MessageItem const&) -> std::string_view { return "msg"; },
	    [](json::FunctionCallItem const&) -> std::string_view { return "fc"; },
	    [](json::FunctionOutputItem const&) -> std::string_view { return "fco"; },
	    [](json::CustomCallItem const&) -> std::string_view { return "ctc"; },
	    [](json::CustomOutputItem const&) -> std::string_view { return "ctco"; },
	    [](json::ReasoningItem const&) -> std::string_view { return "rs"; });
}

export template<class L>
concept Lookup = requires(L& lookup, store::ResponseId id) { { lookup.find(id) } -> std::same_as<std::optional<store::Stored const&>>; };

export struct Storeless { [[nodiscard]] constexpr auto operator==(Storeless const&) const -> bool = default; };

template<Lookup L>
[[nodiscard]] auto prompt_of(json::CreateRequest const& request, L& store) -> core::Result<Prompt, ApiError> {
	if (!request.previous_response_id) {
		return fresh(request);
	}
	auto const id = store::ResponseId::parse(*request.previous_response_id);
	return continued(request, id ? store.find(*id) : std::nullopt);
}

[[nodiscard]] inline auto prompt_of(json::CreateRequest const& request, Storeless /*storeless*/) -> core::Result<Prompt, ApiError> {
	return request.previous_response_id
	           ? core::Result<Prompt, ApiError>{refuse(Code::PreviousResponseUnavailable,
	                                                   "this caller keeps no stored responses to continue", "previous_response_id")}
	           : core::Result<Prompt, ApiError>{fresh(request)};
}

export template<class P>
concept Previous = requires(P& previous, json::CreateRequest const& request) {
	{ prompt_of(request, previous) } -> std::same_as<core::Result<Prompt, ApiError>>;
};

export template<Sources S, Previous P>
[[nodiscard]] auto admit(json::CreateRequest request, std::string_view tag, S& sources, P& previous) -> core::Result<Admitted, ApiError> {
	auto common = validate_common(request.model, request.tools, request.tool_choice, request.format, request.effort,
	                              request.max_output_tokens, "max_output_tokens", request.temperature, request.top_p, sources.draw());
	if (!common) { return std::unexpected(common.error()); }
	auto prompt = prompt_of(request, previous);
	if (!prompt) { return std::unexpected(prompt.error()); }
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
	for (auto i = std::size_t{0}; i < request.input.size(); ++i) {
		input.push_back(json::StoredInput{.id = fresh_id(sources, input_prefix(request.input[i])), .item = std::move(request.input[i])});
	}
	return Admitted{
	    .submission = Submission{.tag = std::string{tag}, .prompt = *std::move(prompt), .grammar = std::move(common->grammar),
	                             .tools = std::move(request.tools), .sampling = common->sampling, .limit = common->limit},
	    .response = std::move(response), .input = std::move(input), .delivery = request.delivery,
	};
}

export template<Sources S>
[[nodiscard]] auto admit_chat(json::ChatCompletionRequest request, std::string_view tag, S& sources) -> core::Result<AdmittedChat, ApiError> {
	if (request.top_logprobs && request.logprobs != json::Logprobs::On) {
		return refuse(Code::ConflictingParameters, "'top_logprobs' conflicts with 'logprobs'", "top_logprobs");
	}
	if (request.top_logprobs && (*request.top_logprobs < 0 || std::cmp_greater(*request.top_logprobs, json::max_top_logprobs))) {
		return refuse(Code::InvalidValue, std::format("top_logprobs must be from 0 to {}", json::max_top_logprobs), "top_logprobs");
	}
	auto const top_logprobs = request.top_logprobs ? core::narrow<std::uint8_t>(*request.top_logprobs) : std::uint8_t{0};
	auto const limit_param =
	    request.limit_field == json::TokenLimitField::MaxTokens ? std::string_view{"max_tokens"} : std::string_view{"max_completion_tokens"};
	auto const seed = request.seed ? std::bit_cast<std::uint64_t>(*request.seed) : sources.draw();
	return validate_common(request.model, request.tools, request.tool_choice, request.format, request.effort, request.max_completion_tokens,
	                       limit_param, request.temperature, request.top_p, seed)
	    .transform([&](CommonChecked common) {
		    auto conv = chat::chat_conversation({.messages = request.messages, .tools = request.tools, .effort = request.effort});
		    return AdmittedChat{
		        .submission = Submission{.tag = std::string{tag}, .prompt = Fresh{.conversation = std::move(conv)},
		                                 .grammar = std::move(common.grammar), .tools = std::move(request.tools),
		                                 .sampling = common.sampling, .limit = common.limit,
		                                 .logprobs = request.logprobs, .top_logprobs = top_logprobs},
		        .completion_id = fresh_id(sources, "chatcmpl"),
		        .created = sources.unix_seconds(),
		        .max_tokens = request.max_completion_tokens,
		        .delivery = request.delivery,
		        .include_usage = request.include_usage,
		        .logprobs = request.logprobs,
		        .stop = std::move(request.stop),
		    };
	    });
}

/** Boundary decoders + admission for Responses and Chat Completions bodies. */
export class Gate {
public:
	[[nodiscard]] static auto make() -> core::Result<Gate, json::ReadError> {
		return json::RequestDecoder::make().and_then([](json::RequestDecoder dec) {
			return json::ChatRequestDecoder::make().transform(
			    [d = std::move(dec)](json::ChatRequestDecoder chat_dec) mutable { return Gate{std::move(d), std::move(chat_dec)}; });
		});
	}

	template<Sources S, Previous P>
	[[nodiscard]] auto admit_padded(json::PaddedView body, std::string_view tag, S& sources, P& previous) -> core::Result<Admitted, ApiError> {
		return decoder_.decode(body).transform_error(refusal).and_then(
		    [&](json::CreateRequest req) { return admit(std::move(req), tag, sources, previous); });
	}
	template<Sources S, Previous P>
	[[nodiscard]] auto admit_text(std::string_view body, std::string_view tag, S& sources, P& previous) -> core::Result<Admitted, ApiError> {
		return decoder_.decode_copy(body).transform_error(refusal).and_then(
		    [&](json::CreateRequest req) { return admit(std::move(req), tag, sources, previous); });
	}
	template<Sources S>
	[[nodiscard]] auto admit_chat_padded(json::PaddedView body, std::string_view tag, S& sources) -> core::Result<AdmittedChat, ApiError> {
		return chat_decoder_.decode(body).transform_error(refusal).and_then(
		    [&](json::ChatCompletionRequest req) { return admit_chat(std::move(req), tag, sources); });
	}
	template<Sources S>
	[[nodiscard]] auto admit_chat_text(std::string_view body, std::string_view tag, S& sources) -> core::Result<AdmittedChat, ApiError> {
		return chat_decoder_.decode_copy(body).transform_error(refusal).and_then(
		    [&](json::ChatCompletionRequest req) { return admit_chat(std::move(req), tag, sources); });
	}

private:
	Gate(json::RequestDecoder decoder, json::ChatRequestDecoder chat_decoder)
	    : decoder_{std::move(decoder)}, chat_decoder_{std::move(chat_decoder)} {}
	json::RequestDecoder decoder_;
	json::ChatRequestDecoder chat_decoder_;
};

export template<Sources S>
[[nodiscard]] auto say(std::string text, std::string_view tag, S& sources) -> core::Result<Admitted, ApiError> {
	auto storeless = Storeless{};
	return admit(json::CreateRequest{.model = std::nullopt,
	                                 .input = {json::MessageItem{.role = json::Role::User, .text = std::move(text)}},
	                                 .instructions = std::nullopt, .tools = {}, .tool_choice = json::ToolChoiceMode::Auto,
	                                 .format = json::TextFormatMode::Text, .effort = json::Effort::High,
	                                 .max_output_tokens = std::nullopt, .temperature = std::nullopt, .top_p = std::nullopt,
	                                 .delivery = json::Delivery::Whole, .storage = json::Storage::Unstored,
	                                 .previous_response_id = std::nullopt, .metadata = {}},
	             tag, sources, storeless);
}

}
