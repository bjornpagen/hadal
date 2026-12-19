// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:error;

import std;
import engine.core;
import engine.grammar;
import engine.http;
import engine.json;
import engine.regex;

namespace engine::openai {

/** Every refusal the api answers, one case per condition a client can tell apart; its `code` is stable on the wire. */
export enum class Code : std::uint8_t {
	InvalidJson, OutOfMemory, MissingRequiredParameter, UnknownParameter, UnsupportedParameter, DeprecatedParameter, InvalidValue,
	InvalidType, ConflictingParameters, TooManyItems, StringTooLong, ModelNotFound, InvalidToolName, DuplicateToolName, ToolTooLarge,
	UnknownTool, ToolChoiceWithoutTools, MaxOutputTokensBelowOne, MaxOutputTokensAboveContext, TemperatureOutOfRange, TopPOutOfRange,
	ResponseNotFound, PreviousResponseIncomplete, PreviousResponseMismatch, PreviousResponseUnavailable, ContextLengthExceeded,
	GrammarOverrun, EngineLoading, EngineFailed, ServerError, EngineBusy, ResponseTooLarge, StreamBacklog, GrammarNotFound,
};

struct CodeMeta { Code code; std::string_view spelling; http::StatusCode status; core::Retry retry; };
struct RefusalMeta { grammar::Refusal refusal; std::string_view spelling; std::string_view meaning; };
struct RegexMeta { regex::Fault fault; std::string_view spelling; };

constexpr auto bad = http::StatusCode::BadRequest;
constexpr auto nf = http::StatusCode::NotFound;
constexpr auto unavail = http::StatusCode::ServiceUnavailable;
constexpr auto ise = http::StatusCode::InternalServerError;
constexpr auto perm = core::Retry::Permanent;
constexpr auto tran = core::Retry::Transient;

inline constexpr auto code_table = std::array<CodeMeta, 34>{{
    {.code = Code::InvalidJson, .spelling = "invalid_json", .status = bad, .retry = perm},
    {.code = Code::OutOfMemory, .spelling = "out_of_memory", .status = unavail, .retry = tran},
    {.code = Code::MissingRequiredParameter, .spelling = "missing_required_parameter", .status = bad, .retry = perm},
    {.code = Code::UnknownParameter, .spelling = "unknown_parameter", .status = bad, .retry = perm},
    {.code = Code::UnsupportedParameter, .spelling = "unsupported_parameter", .status = bad, .retry = perm},
    {.code = Code::DeprecatedParameter, .spelling = "deprecated_parameter", .status = bad, .retry = perm},
    {.code = Code::InvalidValue, .spelling = "invalid_value", .status = bad, .retry = perm},
    {.code = Code::InvalidType, .spelling = "invalid_type", .status = bad, .retry = perm},
    {.code = Code::ConflictingParameters, .spelling = "conflicting_parameters", .status = bad, .retry = perm},
    {.code = Code::TooManyItems, .spelling = "too_many_items", .status = bad, .retry = perm},
    {.code = Code::StringTooLong, .spelling = "string_too_long", .status = bad, .retry = perm},
    {.code = Code::ModelNotFound, .spelling = "model_not_found", .status = nf, .retry = perm},
    {.code = Code::InvalidToolName, .spelling = "invalid_tool_name", .status = bad, .retry = perm},
    {.code = Code::DuplicateToolName, .spelling = "duplicate_tool_name", .status = bad, .retry = perm},
    {.code = Code::ToolTooLarge, .spelling = "tool_too_large", .status = bad, .retry = perm},
    {.code = Code::UnknownTool, .spelling = "unknown_tool", .status = bad, .retry = perm},
    {.code = Code::ToolChoiceWithoutTools, .spelling = "tool_choice_without_tools", .status = bad, .retry = perm},
    {.code = Code::MaxOutputTokensBelowOne, .spelling = "max_output_tokens_below_one", .status = bad, .retry = perm},
    {.code = Code::MaxOutputTokensAboveContext, .spelling = "max_output_tokens_above_context", .status = bad, .retry = perm},
    {.code = Code::TemperatureOutOfRange, .spelling = "temperature_out_of_range", .status = bad, .retry = perm},
    {.code = Code::TopPOutOfRange, .spelling = "top_p_out_of_range", .status = bad, .retry = perm},
    {.code = Code::ResponseNotFound, .spelling = "response_not_found", .status = nf, .retry = perm},
    {.code = Code::PreviousResponseIncomplete, .spelling = "previous_response_incomplete", .status = bad, .retry = perm},
    {.code = Code::PreviousResponseMismatch, .spelling = "previous_response_mismatch", .status = bad, .retry = perm},
    {.code = Code::PreviousResponseUnavailable, .spelling = "previous_response_unavailable", .status = bad, .retry = perm},
    {.code = Code::ContextLengthExceeded, .spelling = "context_length_exceeded", .status = bad, .retry = perm},
    {.code = Code::GrammarOverrun, .spelling = "grammar_overrun", .status = bad, .retry = perm},
    {.code = Code::EngineLoading, .spelling = "engine_loading", .status = unavail, .retry = tran},
    {.code = Code::EngineFailed, .spelling = "engine_failed", .status = unavail, .retry = perm},
    {.code = Code::ServerError, .spelling = "server_error", .status = ise, .retry = perm},
    {.code = Code::EngineBusy, .spelling = "engine_busy", .status = unavail, .retry = tran},
    {.code = Code::ResponseTooLarge, .spelling = "response_too_large", .status = ise, .retry = perm},
    {.code = Code::StreamBacklog, .spelling = "stream_backlog", .status = bad, .retry = perm},
    {.code = Code::GrammarNotFound, .spelling = "grammar_not_found", .status = nf, .retry = perm},
}};

inline constexpr auto refusal_table = std::array<RefusalMeta, 34>{{
    {.refusal = grammar::Refusal::SchemaShape, .spelling = "schema_shape", .meaning = "a schema is neither an object nor a boolean"},
    {.refusal = grammar::Refusal::SchemaKeyword, .spelling = "schema_keyword", .meaning = "a schema keyword the engine does not implement"},
    {.refusal = grammar::Refusal::SchemaValue, .spelling = "schema_value", .meaning = "a schema keyword's value has the wrong shape"},
    {.refusal = grammar::Refusal::SchemaType, .spelling = "schema_type", .meaning = "a schema type names no JSON type"},
    {.refusal = grammar::Refusal::SchemaReference, .spelling = "schema_reference", .meaning = "a $ref that is not '#', '#/$defs/<name>' or '#/definitions/<name>', or names no definition"},
    {.refusal = grammar::Refusal::SchemaFormat, .spelling = "schema_format", .meaning = "a string format the engine does not implement"},
    {.refusal = grammar::Refusal::SchemaOneOf, .spelling = "schema_one_of", .meaning = "oneOf whose choices the engine cannot prove disjoint"},
    {.refusal = grammar::Refusal::SchemaMultipleOf, .spelling = "schema_multiple_of", .meaning = "multipleOf, which the engine does not implement"},
    {.refusal = grammar::Refusal::SchemaBound, .spelling = "schema_bound", .meaning = "a numeric bound the engine cannot hold exactly"},
    {.refusal = grammar::Refusal::Empty, .spelling = "grammar_empty", .meaning = "the grammar admits no output at all"},
    {.refusal = grammar::Refusal::SchemaOpenArgument, .spelling = "schema_open_argument", .meaning = "a tool argument may hold an object with additional properties, whose repeated keys the chat format refuses"},
    {.refusal = grammar::Refusal::SchemaStringUnion, .spelling = "schema_string_union", .meaning = "a tool argument's type list mixes string with a type the chat format would read the text as"},
    {.refusal = grammar::Refusal::SchemaRecursiveArgument, .spelling = "schema_recursive_argument", .meaning = "a tool argument's schema is recursive"},
    {.refusal = grammar::Refusal::ToolParameters, .spelling = "tool_parameters", .meaning = "a function tool's parameters is not an object schema"},
    {.refusal = grammar::Refusal::ToolName, .spelling = "tool_name", .meaning = "a tool or parameter name the chat format cannot write"},
    {.refusal = grammar::Refusal::ToolDuplicate, .spelling = "tool_duplicate", .meaning = "two tools share a name"},
    {.refusal = grammar::Refusal::ToolUnknown, .spelling = "tool_unknown", .meaning = "the tool choice names no tool the request defines, or requires a call no tool may make"},
    {.refusal = grammar::Refusal::LarkSyntax, .spelling = "lark_syntax", .meaning = "lark text that does not parse"},
    {.refusal = grammar::Refusal::LarkUndefined, .spelling = "lark_undefined", .meaning = "a lark rule or terminal used but never defined, or defined twice"},
    {.refusal = grammar::Refusal::LarkRecursiveTerminal, .spelling = "lark_recursive_terminal", .meaning = "a lark terminal defined in terms of itself"},
    {.refusal = grammar::Refusal::LarkNoStart, .spelling = "lark_no_start", .meaning = "a lark grammar without a start rule"},
    {.refusal = grammar::Refusal::LarkPriority, .spelling = "lark_priority", .meaning = "lark priorities, which the engine does not implement"},
    {.refusal = grammar::Refusal::LarkTemplate, .spelling = "lark_template", .meaning = "lark templates, which the engine does not implement"},
    {.refusal = grammar::Refusal::LarkDirective, .spelling = "lark_directive", .meaning = "a lark directive the engine does not implement"},
    {.refusal = grammar::Refusal::LarkToken, .spelling = "lark_token", .meaning = "a lark special-token or grammar reference"},
    {.refusal = grammar::Refusal::LarkOption, .spelling = "lark_option", .meaning = "a lark lexeme option the engine does not implement"},
    {.refusal = grammar::Refusal::LarkOperator, .spelling = "lark_operator", .meaning = "a lark '&' or '~' outside a terminal definition"},
    {.refusal = grammar::Refusal::Regex, .spelling = "regex", .meaning = "a regular expression refused"},
    {.refusal = grammar::Refusal::SchemaTooLarge, .spelling = "schema_too_large", .meaning = "a schema too long or too deep, or a string bound past what the engine's automata hold"},
    {.refusal = grammar::Refusal::SchemaTooMany, .spelling = "schema_too_many", .meaning = "more properties, enum values or definitions than the engine's bounds"},
    {.refusal = grammar::Refusal::LarkTooLarge, .spelling = "lark_too_large", .meaning = "a lark grammar or regular expression longer than the engine's bounds"},
    {.refusal = grammar::Refusal::AutomatonTooLarge, .spelling = "automaton_too_large", .meaning = "a pattern whose automaton grows past the engine's bounds"},
    {.refusal = grammar::Refusal::GrammarTooLarge, .spelling = "grammar_too_large", .meaning = "a grammar with more lexemes, rules or symbols than the engine's bounds"},
    {.refusal = grammar::Refusal::Typecomb, .spelling = "typecomb_invalid", .meaning = "invalid Typecomb grammar"},
}};

inline constexpr auto regex_table = std::array<RegexMeta, 19>{{
    {.fault = regex::Fault::UnexpectedEnd, .spelling = "regex_unexpected_end"}, {.fault = regex::Fault::UnbalancedGroup, .spelling = "regex_unbalanced_group"},
    {.fault = regex::Fault::NothingToRepeat, .spelling = "regex_nothing_to_repeat"}, {.fault = regex::Fault::BadRepetition, .spelling = "regex_bad_repetition"},
    {.fault = regex::Fault::RepetitionTooLarge, .spelling = "regex_repetition_too_large"}, {.fault = regex::Fault::BadEscape, .spelling = "regex_bad_escape"},
    {.fault = regex::Fault::BadClass, .spelling = "regex_bad_class"}, {.fault = regex::Fault::BadCharacter, .spelling = "regex_bad_character"},
    {.fault = regex::Fault::TooDeep, .spelling = "regex_too_deep"}, {.fault = regex::Fault::TooLarge, .spelling = "regex_too_large"},
    {.fault = regex::Fault::Lookaround, .spelling = "regex_lookaround"}, {.fault = regex::Fault::LazyQuantifier, .spelling = "regex_lazy_quantifier"},
    {.fault = regex::Fault::Anchor, .spelling = "regex_anchor"}, {.fault = regex::Fault::WordBoundary, .spelling = "regex_word_boundary"},
    {.fault = regex::Fault::Backreference, .spelling = "regex_backreference"}, {.fault = regex::Fault::UnicodeProperty, .spelling = "regex_unicode_property"},
    {.fault = regex::Fault::UnicodeCase, .spelling = "regex_unicode_case"}, {.fault = regex::Fault::ClassSyntax, .spelling = "regex_class_syntax"},
    {.fault = regex::Fault::GroupSyntax, .spelling = "regex_group_syntax"},
}};

template<class Entry, class Key, std::size_t N>
[[nodiscard]] consteval auto table_valid(std::array<Entry, N> const& table, Key Entry::* key) -> bool {
	for (auto i = std::size_t{0}; i < N; ++i) {
		if (std::to_underlying(table[i].*key) != i) { return false; }
		for (auto j = i + 1; j < N; ++j) {
			if (table[i].spelling == table[j].spelling) { return false; }
		}
	}
	return true;
}

// Exhaustive switches without `default` guarantee `-Werror=switch` rejects new enumerators until tabulated.
[[nodiscard]] constexpr auto check_exhaustive(Code c) -> bool {
	switch (c) {
	case Code::InvalidJson: case Code::OutOfMemory: case Code::MissingRequiredParameter: case Code::UnknownParameter:
	case Code::UnsupportedParameter: case Code::DeprecatedParameter: case Code::InvalidValue: case Code::InvalidType:
	case Code::ConflictingParameters: case Code::TooManyItems: case Code::StringTooLong: case Code::ModelNotFound:
	case Code::InvalidToolName: case Code::DuplicateToolName: case Code::ToolTooLarge: case Code::UnknownTool:
	case Code::ToolChoiceWithoutTools: case Code::MaxOutputTokensBelowOne: case Code::MaxOutputTokensAboveContext:
	case Code::TemperatureOutOfRange: case Code::TopPOutOfRange: case Code::ResponseNotFound:
	case Code::PreviousResponseIncomplete: case Code::PreviousResponseMismatch: case Code::PreviousResponseUnavailable:
	case Code::ContextLengthExceeded: case Code::GrammarOverrun: case Code::EngineLoading: case Code::EngineFailed:
	case Code::ServerError: case Code::EngineBusy: case Code::ResponseTooLarge: case Code::StreamBacklog: case Code::GrammarNotFound:
		return std::to_underlying(c) < code_table.size();
	}
	return false;
}

[[nodiscard]] constexpr auto check_exhaustive(grammar::Refusal r) -> bool {
	switch (r) {
	case grammar::Refusal::SchemaShape: case grammar::Refusal::SchemaKeyword: case grammar::Refusal::SchemaValue:
	case grammar::Refusal::SchemaType: case grammar::Refusal::SchemaReference: case grammar::Refusal::SchemaFormat:
	case grammar::Refusal::SchemaOneOf: case grammar::Refusal::SchemaMultipleOf: case grammar::Refusal::SchemaBound:
	case grammar::Refusal::Empty: case grammar::Refusal::SchemaOpenArgument: case grammar::Refusal::SchemaStringUnion:
	case grammar::Refusal::SchemaRecursiveArgument: case grammar::Refusal::ToolParameters: case grammar::Refusal::ToolName:
	case grammar::Refusal::ToolDuplicate: case grammar::Refusal::ToolUnknown: case grammar::Refusal::LarkSyntax:
	case grammar::Refusal::LarkUndefined: case grammar::Refusal::LarkRecursiveTerminal: case grammar::Refusal::LarkNoStart:
	case grammar::Refusal::LarkPriority: case grammar::Refusal::LarkTemplate: case grammar::Refusal::LarkDirective:
	case grammar::Refusal::LarkToken: case grammar::Refusal::LarkOption: case grammar::Refusal::LarkOperator:
	case grammar::Refusal::Regex: case grammar::Refusal::SchemaTooLarge: case grammar::Refusal::SchemaTooMany:
	case grammar::Refusal::LarkTooLarge: case grammar::Refusal::AutomatonTooLarge: case grammar::Refusal::GrammarTooLarge: case grammar::Refusal::Typecomb:
		return std::to_underlying(r) < refusal_table.size();
	}
	return false;
}

[[nodiscard]] constexpr auto check_exhaustive(regex::Fault f) -> bool {
	switch (f) {
	case regex::Fault::UnexpectedEnd: case regex::Fault::UnbalancedGroup: case regex::Fault::NothingToRepeat:
	case regex::Fault::BadRepetition: case regex::Fault::RepetitionTooLarge: case regex::Fault::BadEscape:
	case regex::Fault::BadClass: case regex::Fault::BadCharacter: case regex::Fault::TooDeep: case regex::Fault::TooLarge:
	case regex::Fault::Lookaround: case regex::Fault::LazyQuantifier: case regex::Fault::Anchor:
	case regex::Fault::WordBoundary: case regex::Fault::Backreference: case regex::Fault::UnicodeProperty:
	case regex::Fault::UnicodeCase: case regex::Fault::ClassSyntax: case regex::Fault::GroupSyntax:
		return std::to_underlying(f) < regex_table.size();
	}
	return false;
}

static_assert(table_valid(code_table, &CodeMeta::code) && check_exhaustive(Code::GrammarNotFound));
static_assert(table_valid(refusal_table, &RefusalMeta::refusal) && check_exhaustive(grammar::Refusal::Typecomb));
static_assert(table_valid(regex_table, &RegexMeta::fault) && check_exhaustive(regex::Fault::GroupSyntax));

export [[nodiscard]] constexpr auto spelling(Code code) -> std::string_view { return code_table[std::to_underlying(code)].spelling; }
export [[nodiscard]] constexpr auto status_of(Code code) -> http::StatusCode { return code_table[std::to_underlying(code)].status; }
export [[nodiscard]] constexpr auto retry_of(Code code) -> core::Retry { return code_table[std::to_underlying(code)].retry; }
export [[nodiscard]] constexpr auto spelling(grammar::Refusal refusal) -> std::string_view { return refusal_table[std::to_underlying(refusal)].spelling; }
export [[nodiscard]] constexpr auto spelling(regex::Fault fault) -> std::string_view { return regex_table[std::to_underlying(fault)].spelling; }
[[nodiscard]] constexpr auto meaning(grammar::Refusal refusal) -> std::string_view { return refusal_table[std::to_underlying(refusal)].meaning; }

export using ErrorCode = std::variant<Code, grammar::Refusal, regex::Fault>;

export [[nodiscard]] constexpr auto spelling(ErrorCode const& code) -> std::string_view {
	return std::visit([](auto chosen) { return spelling(chosen); }, code);
}

export [[nodiscard]] constexpr auto status_of(ErrorCode const& code) -> http::StatusCode {
	auto const own = core::alternative<Code>(code);
	return own ? status_of(*own) : http::StatusCode::BadRequest;
}

[[nodiscard]] constexpr auto type_of(ErrorCode const& code) -> std::string_view {
	auto const s = status_of(code);
	return s == http::StatusCode::ServiceUnavailable || s == http::StatusCode::InternalServerError ? "server_error" : "invalid_request_error";
}

/** A refusal: its code, human message, and OpenAI `param` path. */
export struct [[nodiscard]] ApiError {
	ErrorCode code;
	std::string message;
	std::optional<std::string> param;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		auto const own = core::alternative<Code>(code);
		return own ? retry_of(*own) : core::Retry::Permanent;
	}
	[[nodiscard]] auto operator==(ApiError const&) const -> bool = default;
};

export [[nodiscard]] auto error_body(ApiError const& error) -> std::string {
	return json::encode([&error](auto& out) {
		json::write_object(out, [&error]<class O>(json::Members<O>& doc) {
			doc.object("error", [&error](json::Members<O>& inner) {
				inner.string("message", error.message);
				inner.string("type", type_of(error.code));
				inner.nullable("param", error.param);
				inner.string("code", spelling(error.code));
			});
		});
	});
}

export [[nodiscard]] auto error_response(ApiError const& error) -> http::Response {
	return http::Response{.status = status_of(error.code), .content_type = http::ContentType::Json, .body = error_body(error)};
}

[[nodiscard]] constexpr auto code_of(json::Violation v) -> Code {
	switch (v) {
	case json::Violation::MissingField: return Code::MissingRequiredParameter;
	case json::Violation::UnknownField: return Code::UnknownParameter;
	case json::Violation::Unsupported: return Code::UnsupportedParameter;
	case json::Violation::Deprecated: return Code::DeprecatedParameter;
	case json::Violation::UnknownValue: return Code::InvalidValue;
	}
	std::unreachable();
}

export [[nodiscard]] auto refusal(json::DecodeError const& error) -> ApiError {
	auto param = json::param(error);
	auto const code = core::match(
	    error.fault,
	    [](json::ParseError const& p) { return p.fault == json::ParseFault::OutOfMemory ? Code::OutOfMemory : Code::InvalidJson; },
	    [](json::Violation v) { return code_of(v); },
	    [](json::WrongShape const&) { return Code::InvalidType; },
	    [](json::Conflict const&) { return Code::ConflictingParameters; },
	    [](json::TooMany const&) { return Code::TooManyItems; },
	    [](json::TooLong const&) { return Code::StringTooLong; },
	    [](json::UnsupportedValue const&) { return Code::UnsupportedParameter; });
	return ApiError{.code = code, .message = json::describe(error), .param = param.empty() ? std::nullopt : std::optional{std::move(param)}};
}

}
