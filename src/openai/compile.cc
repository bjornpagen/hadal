// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:compile;

import std;
import engine.core;
import engine.grammar;
import engine.json;
import engine.regex;
import :error;

/** Compiles a validated request's output grammar at the boundary, mapping every refusal by name. */
namespace engine::openai {

[[nodiscard]] auto grammar_tool(json::Tool const& tool) -> grammar::Tool {
	return core::match(
	    tool.input,
	    [&tool](json::FunctionTool const& fn) -> grammar::Tool {
		    return grammar::FunctionTool{.name = tool.name,
		                                 .parameters = fn.parameters.transform([](json::JsonText const& s) { return std::string{s.text()}; })};
	    },
	    [&tool](json::CustomTool const& custom) -> grammar::Tool {
		    auto input = grammar::CustomInput{grammar::TextInput{}};
		    if (custom.grammar) {
			    input = custom.grammar->syntax == json::GrammarSyntax::Regex
			                ? grammar::CustomInput{grammar::RegexInput{.definition = custom.grammar->definition}}
			                : grammar::CustomInput{grammar::LarkInput{.definition = custom.grammar->definition}};
		    }
		    return grammar::CustomTool{.name = tool.name, .input = std::move(input)};
	    });
}

[[nodiscard]] auto choice_of(json::ToolChoice const& choice) -> grammar::ToolChoice {
	return core::match(
	    choice,
	    [](json::ToolChoiceMode mode) -> grammar::ToolChoice {
		    switch (mode) {
		    case json::ToolChoiceMode::None: return grammar::Calls::None;
		    case json::ToolChoiceMode::Auto: return grammar::Calls::Auto;
		    case json::ToolChoiceMode::Required: return grammar::Calls::Required;
		    }
		    std::unreachable();
	    },
	    [](json::ForcedFunction const& fn) -> grammar::ToolChoice { return grammar::ForcedTool{.name = fn.name}; },
	    [](json::ForcedCustom const& custom) -> grammar::ToolChoice { return grammar::ForcedTool{.name = custom.name}; });
}

[[nodiscard]] auto format_of(json::TextFormat const& format) -> grammar::ContentFormat {
	return core::match(
	    format,
	    [](json::TextFormatMode mode) -> grammar::ContentFormat {
		    return mode == json::TextFormatMode::Text ? grammar::ContentFormat{grammar::PlainText{}} : grammar::ContentFormat{grammar::JsonObject{}};
	    },
	    [](json::JsonSchemaFormat const& s) -> grammar::ContentFormat { return grammar::JsonSchema{.schema = std::string{s.schema.text()}}; });
}

export [[nodiscard]] auto output_request(std::span<json::Tool const> tools, json::ToolChoice const& choice, json::TextFormat const& format,
                                         json::Effort effort) -> grammar::OutputRequest {
	return grammar::OutputRequest{
	    .reasoning = effort == json::Effort::None ? grammar::Reasoning::Direct : grammar::Reasoning::Thinking,
	    .tools = tools | std::views::transform(grammar_tool) | std::ranges::to<std::vector<grammar::Tool>>(),
	    .tool_choice = choice_of(choice),
	    .parallel = grammar::Parallel::Many,
	    .format = format_of(format),
	};
}

[[nodiscard]] auto param_of(grammar::GrammarError const& error) -> std::optional<std::string> {
	if (error.refusal == grammar::Refusal::ToolDuplicate) { return "tools"; }
	if (error.refusal == grammar::Refusal::ToolUnknown) { return "tool_choice"; }
	auto const at = std::string_view{error.at};
	if (at.starts_with("tools/")) {
		auto const tail = at.substr(6);
		auto index = std::size_t{0};
		auto const read = std::from_chars(tail.data(), std::to_address(tail.end()), index);
		if (std::make_error_code(read.ec)) { return "tools"; }
		auto const rest = tail.substr(core::narrow<std::size_t>(read.ptr - tail.data()));
		if (rest.starts_with("/parameters")) { return std::format("tools[{}].parameters", index); }
		return error.refusal == grammar::Refusal::ToolName ? std::format("tools[{}].name", index) : std::format("tools[{}].format", index);
	}
	if (at.starts_with("format")) { return at.starts_with("format/schema") ? "text.format.schema" : "text.format"; }
	if (at.starts_with("line")) { return "tools"; }
	return std::nullopt;
}

export [[nodiscard]] auto grammar_refusal(grammar::GrammarError const& error) -> ApiError {
	auto const where = error.at.empty() ? std::string{} : std::format(" (at {})", error.at);
	if (error.refusal == grammar::Refusal::Regex && error.regex) {
		return ApiError{.code = error.regex->fault,
		                .message = std::format("a regular expression is refused at byte {}{}", error.regex->offset, where),
		                .param = param_of(error)};
	}
	return ApiError{.code = error.refusal, .message = std::format("{}{}", meaning(error.refusal), where), .param = param_of(error)};
}

export [[nodiscard]] auto compile_output(grammar::OutputRequest const& request) -> core::Result<std::optional<grammar::Grammar>, ApiError> {
	return grammar::compile(request).transform_error(grammar_refusal);
}

}
