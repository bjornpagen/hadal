// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:compile;

import std;
import engine.core;
import engine.grammar;
import engine.json;
import engine.regex;
import engine.sha256;
import :error;

/** Compiles a validated request's output grammar at the boundary, mapping every refusal by name. */
namespace engine::openai {

/** Immutable entries leave the catalog as owned inputs. No table index or borrow crosses admission. */
export class GrammarCatalog {
public:
	// Bound the entire catalog to one maximum request worth of worst-case wire images.
	static constexpr auto capacity = json::request_bounds.document_bytes / grammar::typecomb_max_bytes;
	static_assert(capacity > 0);

	[[nodiscard]] auto install(std::string_view bytes) -> core::Result<sha256::Digest, grammar::GrammarError> {
		if (bytes.size() > grammar::typecomb_max_bytes) {
			return std::unexpected(grammar::GrammarError{.refusal = grammar::Refusal::GrammarTooLarge, .at = "body", .regex = std::nullopt});
		}
		auto const id = sha256::digest(bytes);
		if (touch(id)) { return id; }
		auto input = grammar::read_typecomb(bytes);
		if (!input) { return std::unexpected(input.error()); }
		if (entries_.size() == capacity) { entries_.pop_back(); }
		entries_.push_front(Entry{.id = id, .plan = *std::move(input)});
		return id;
	}

	[[nodiscard]] auto resolve(std::string_view name, std::size_t& remaining) -> core::Result<grammar::TypecombInput, ApiError> {
		auto const id = sha256::parse(name);
		if (!id || std::ranges::any_of(name, [](char c) { return c >= 'A' && c <= 'F'; })) {
			return std::unexpected(ApiError{.code = Code::InvalidValue, .message = "expected a lowercase SHA-256 grammar id", .param = "tools"});
		}
		if (!touch(*id)) {
			return std::unexpected(ApiError{.code = Code::GrammarNotFound, .message = "register this grammar before submitting the request", .param = "tools"});
		}
		auto const& plan = entries_.front().plan;
		if (plan.wire_bytes() > remaining) {
			return std::unexpected(ApiError{.code = Code::ToolTooLarge, .message = "combined grammar size exceeds the request budget", .param = "tools"});
		}
		remaining -= plan.wire_bytes();
		return plan;
	}

private:
	struct Entry { sha256::Digest id; grammar::TypecombInput plan; };
	std::list<Entry> entries_;

	[[nodiscard]] auto touch(sha256::Digest const& id) -> bool {
		auto const found = std::ranges::find(entries_, id, &Entry::id);
		if (found == entries_.end()) { return false; }
		entries_.splice(entries_.begin(), entries_, found);
		return true;
	}
};

[[nodiscard]] auto custom_input(json::Grammar const& input, GrammarCatalog& catalog, std::size_t& remaining)
    -> core::Result<grammar::CustomInput, ApiError> {
	switch (input.syntax) {
	case json::GrammarSyntax::Lark: return grammar::LarkInput{.definition = input.definition};
	case json::GrammarSyntax::Regex: return grammar::RegexInput{.definition = input.definition};
	case json::GrammarSyntax::Typecomb: return catalog.resolve(input.definition, remaining);
	}
	std::unreachable();
}

[[nodiscard]] auto grammar_tool(json::Tool const& tool, GrammarCatalog& catalog, std::size_t& remaining) -> core::Result<grammar::Tool, ApiError> {
	return core::match(
	    tool.input,
	    [&tool](json::FunctionTool const& fn) -> core::Result<grammar::Tool, ApiError> {
		    return grammar::FunctionTool{.name = tool.name,
		                                 .parameters = fn.parameters.transform([](json::JsonText const& s) { return std::string{s.text()}; })};
	    },
	    [&](json::CustomTool const& custom) -> core::Result<grammar::Tool, ApiError> {
		    if (!custom.grammar) { return grammar::CustomTool{.name = tool.name, .input = grammar::TextInput{}}; }
		    return custom_input(*custom.grammar, catalog, remaining).transform([&](grammar::CustomInput input) -> grammar::Tool {
			    return grammar::CustomTool{.name = tool.name, .input = std::move(input)};
		    });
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

export [[nodiscard]] auto compile_output(std::span<json::Tool const> tools, json::ToolChoice const& choice, json::TextFormat const& format,
                                         json::Effort effort, GrammarCatalog& catalog) -> core::Result<std::optional<grammar::Grammar>, ApiError> {
	auto request = grammar::OutputRequest{
	    .reasoning = effort == json::Effort::None ? grammar::Reasoning::Direct : grammar::Reasoning::Thinking,
	    .tools = {},
	    .tool_choice = choice_of(choice),
	    .parallel = grammar::Parallel::Many,
	    .format = format_of(format),
	};
	auto remaining = grammar::typecomb_max_bytes;
	request.tools.reserve(tools.size());
	for (auto const& tool : tools) {
		auto built = grammar_tool(tool, catalog, remaining);
		if (!built) { return std::unexpected(built.error()); }
		request.tools.push_back(*std::move(built));
	}
	return grammar::compile(request).transform_error(grammar_refusal);
}

}
