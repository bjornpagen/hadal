// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:schema;

import std;
import engine.core;
import :core;

/** Decoded OpenAI Responses and Chat Completions request types, wire vocabularies, and `DecodeError` algebra. */
namespace engine::json {

export enum class Role : std::uint8_t { User, Assistant, System, Developer };
export enum class GrammarSyntax : std::uint8_t { Lark, HadalLark, Regex };
export enum class ToolChoiceMode : std::uint8_t { None, Auto, Required };
export enum class TextFormatMode : std::uint8_t { Text, JsonObject };
export enum class Effort : std::uint8_t { None, Low, High, XHigh };
export enum class Delivery : std::uint8_t { Whole, Stream };
export enum class Storage : std::uint8_t { Stored, Unstored };
export enum class IncludeUsage : std::uint8_t { No, Yes };
export enum class TokenLimitField : std::uint8_t { MaxCompletionTokens, MaxTokens };
export enum class Logprobs : std::uint8_t { Off, On };

export struct MessageItem { Role role; std::string text; [[nodiscard]] auto operator==(MessageItem const&) const -> bool = default; };
export struct FunctionCallItem { std::string call_id; std::string name; JsonText arguments; [[nodiscard]] auto operator==(FunctionCallItem const&) const -> bool = default; };
export struct FunctionOutputItem { std::string call_id; std::string output; [[nodiscard]] auto operator==(FunctionOutputItem const&) const -> bool = default; };
export struct CustomCallItem { std::string call_id; std::string name; std::string input; [[nodiscard]] auto operator==(CustomCallItem const&) const -> bool = default; };
export struct CustomOutputItem { std::string call_id; std::string output; [[nodiscard]] auto operator==(CustomOutputItem const&) const -> bool = default; };
export struct ReasoningItem { std::string text; [[nodiscard]] auto operator==(ReasoningItem const&) const -> bool = default; };

export using InputItem = std::variant<MessageItem, FunctionCallItem, FunctionOutputItem, CustomCallItem, CustomOutputItem, ReasoningItem>;

export struct FunctionTool { std::optional<JsonText> parameters; [[nodiscard]] auto operator==(FunctionTool const&) const -> bool = default; };
export struct Grammar { GrammarSyntax syntax; std::string definition; [[nodiscard]] auto operator==(Grammar const&) const -> bool = default; };
export struct CustomTool { std::optional<Grammar> grammar; [[nodiscard]] auto operator==(CustomTool const&) const -> bool = default; };
export using ToolInput = std::variant<FunctionTool, CustomTool>;

export struct Tool {
	std::string name;
	std::optional<std::string> description;
	ToolInput input;
	[[nodiscard]] auto operator==(Tool const&) const -> bool = default;
};

export struct ForcedFunction { std::string name; [[nodiscard]] auto operator==(ForcedFunction const&) const -> bool = default; };
export struct ForcedCustom { std::string name; [[nodiscard]] auto operator==(ForcedCustom const&) const -> bool = default; };
export using ToolChoice = std::variant<ToolChoiceMode, ForcedFunction, ForcedCustom>;

export struct JsonSchemaFormat {
	std::string name;
	std::optional<std::string> description;
	JsonText schema;
	[[nodiscard]] auto operator==(JsonSchemaFormat const&) const -> bool = default;
};
export using TextFormat = std::variant<TextFormatMode, JsonSchemaFormat>;

/** OpenAI published limits on metadata, stop sequences, and top_logprobs. */
export inline constexpr std::size_t max_metadata_pairs = 16;
export inline constexpr std::size_t max_metadata_key_bytes = 64;
export inline constexpr std::size_t max_metadata_value_bytes = 512;
export inline constexpr std::size_t max_stop_sequences = 4;
export inline constexpr std::uint8_t max_top_logprobs = 20;

export struct MetadataPair { std::string key; std::string value; [[nodiscard]] auto operator==(MetadataPair const&) const -> bool = default; };

/** `POST /v1/responses`. */
export struct CreateRequest {
	std::optional<std::string> model;
	std::vector<InputItem> input;
	std::optional<std::string> instructions;
	std::vector<Tool> tools;
	ToolChoice tool_choice;
	TextFormat format;
	Effort effort;
	std::optional<std::int64_t> max_output_tokens;
	std::optional<double> temperature;
	std::optional<double> top_p;
	Delivery delivery;
	Storage storage;
	std::optional<std::string> previous_response_id;
	std::vector<MetadataPair> metadata;
	[[nodiscard]] auto operator==(CreateRequest const&) const -> bool = default;
};

export struct ChatToolCall { std::string id; std::string name; JsonText arguments; [[nodiscard]] auto operator==(ChatToolCall const&) const -> bool = default; };
export struct ChatSystemMessage { Role role; std::string text; [[nodiscard]] auto operator==(ChatSystemMessage const&) const -> bool = default; };
export struct ChatUserMessage { std::string text; [[nodiscard]] auto operator==(ChatUserMessage const&) const -> bool = default; };
export struct ChatAssistantMessage { std::string reasoning; std::string content; std::vector<ChatToolCall> tool_calls; [[nodiscard]] auto operator==(ChatAssistantMessage const&) const -> bool = default; };
export struct ChatToolMessage { std::string tool_call_id; std::string content; [[nodiscard]] auto operator==(ChatToolMessage const&) const -> bool = default; };
export using ChatMessage = std::variant<ChatSystemMessage, ChatUserMessage, ChatAssistantMessage, ChatToolMessage>;

/** `POST /v1/chat/completions`. */
export struct ChatCompletionRequest {
	std::optional<std::string> model;
	std::vector<ChatMessage> messages;
	std::vector<Tool> tools;
	ToolChoice tool_choice;
	TextFormat format;
	Effort effort;
	std::optional<std::int64_t> max_completion_tokens;
	TokenLimitField limit_field;
	std::optional<double> temperature;
	std::optional<double> top_p;
	std::optional<std::int64_t> seed;
	std::vector<std::string> stop;
	Delivery delivery;
	IncludeUsage include_usage;
	Logprobs logprobs = Logprobs::Off;
	std::optional<std::int64_t> top_logprobs = std::nullopt;
	[[nodiscard]] auto operator==(ChatCompletionRequest const&) const -> bool = default;
};

/** Canonical wire vocabularies shared by request decoders and response writers. */
inline constexpr auto role_names = core::EnumMap<Role, 4>{{{
    {"user", Role::User}, {"assistant", Role::Assistant}, {"system", Role::System}, {"developer", Role::Developer},
}}};
inline constexpr auto effort_names = core::EnumMap<Effort, 4>{{{
    {"none", Effort::None}, {"low", Effort::Low}, {"high", Effort::High}, {"xhigh", Effort::XHigh},
}}};
inline constexpr auto tool_choice_names = core::EnumMap<ToolChoiceMode, 3>{{{
    {"none", ToolChoiceMode::None}, {"auto", ToolChoiceMode::Auto}, {"required", ToolChoiceMode::Required},
}}};
inline constexpr auto grammar_syntax_names = core::EnumMap<GrammarSyntax, 3>{{{{"lark", GrammarSyntax::Lark}, {"hadal-lark", GrammarSyntax::HadalLark}, {"regex", GrammarSyntax::Regex}}}};
inline constexpr auto text_format_names = core::EnumMap<TextFormatMode, 2>{{{{"text", TextFormatMode::Text}, {"json_object", TextFormatMode::JsonObject}}}};
static_assert(role_names.valid_unique() && effort_names.valid_unique() && tool_choice_names.valid_unique() &&
              grammar_syntax_names.valid_unique() && text_format_names.valid_unique());

export enum class Violation : std::uint8_t { MissingField, UnknownField, Unsupported, Deprecated, UnknownValue };
export enum class Expected : std::uint8_t { Boolean, Integer, Number, String, Array, Object, Input, Content, ToolChoice, Stop };

export struct WrongShape { Expected expected; Kind found; [[nodiscard]] auto operator==(WrongShape const&) const -> bool = default; };
export struct Conflict { std::string other; [[nodiscard]] auto operator==(Conflict const&) const -> bool = default; };
export struct TooMany { std::size_t limit; [[nodiscard]] auto operator==(TooMany const&) const -> bool = default; };
export struct TooLong { std::size_t limit; [[nodiscard]] auto operator==(TooLong const&) const -> bool = default; };
export struct UnsupportedValue { std::vector<std::string> supported; [[nodiscard]] auto operator==(UnsupportedValue const&) const -> bool = default; };

export using DecodeFault = std::variant<ParseError, Violation, WrongShape, Conflict, TooMany, TooLong, UnsupportedValue>;
export using PathStep = std::variant<std::string, std::size_t>;

export struct [[nodiscard]] DecodeError {
	DecodeFault fault;
	std::vector<PathStep> path;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return std::holds_alternative<ParseError>(fault) ? std::get<ParseError>(fault).retry() : core::Retry::Permanent;
	}
	[[nodiscard]] auto operator==(DecodeError const&) const -> bool = default;
};

/** Formats `error.path` in OpenAI's `param` spelling: `input[2].content[0].type`. */
export [[nodiscard]] auto param(DecodeError const& error) -> std::string {
	auto text = std::string{};
	for (auto const& step : error.path) {
		core::match(
		    step,
		    [&](std::size_t index) { text += std::format("[{}]", index); },
		    [&](std::string const& name) { text += text.empty() ? name : "." + name; });
	}
	return text;
}

inline constexpr auto expected_names = core::EnumMap<Expected, 10>{{{
    {"a boolean", Expected::Boolean},
    {"an integer", Expected::Integer},
    {"a number", Expected::Number},
    {"a string", Expected::String},
    {"an array", Expected::Array},
    {"an object", Expected::Object},
    {"a string or an array of input items", Expected::Input},
    {"a string or an array of content parts", Expected::Content},
    {R"("none", "auto", "required" or a tool to call)", Expected::ToolChoice},
    {"a string or an array of stop strings", Expected::Stop},
}}};

inline constexpr auto violation_names = core::EnumMap<Violation, 5>{{{
    {"is required", Violation::MissingField},
    {"is not a parameter of this api", Violation::UnknownField},
    {"is not supported with this value", Violation::Unsupported},
    {"is deprecated and not accepted", Violation::Deprecated},
    {"has a value outside its vocabulary", Violation::UnknownValue},
}}};
static_assert(expected_names.valid_unique() && violation_names.valid_unique());

export [[nodiscard]] auto describe(DecodeError const& error) -> std::string {
	auto const where = param(error);
	auto const subject = where.empty() ? std::string{"the request body"} : std::format("'{}'", where);
	return core::match(
	    error.fault,
	    [&](ParseError parse) { return std::format("{}: {}", subject, describe(parse.fault)); },
	    [&](Violation violation) { return std::format("{} {}", subject, violation_names.name(violation)); },
	    [&](WrongShape shape) {
		    return std::format("{} must be {}, not {}", subject, expected_names.name(shape.expected), describe(shape.found));
	    },
	    [&](Conflict const& conflict) { return std::format("{} conflicts with '{}'", subject, conflict.other); },
	    [&](TooMany many) { return std::format("{} holds more than {} items", subject, many.limit); },
	    [&](UnsupportedValue const& unsupported) {
		    auto listed = std::string{};
		    for (auto const& value : unsupported.supported) {
			    listed += std::format("{}'{}'", listed.empty() ? "" : ", ", value);
		    }
		    return std::format("{} is not supported with this value; the supported values are {}", subject, listed);
	    },
	    [&](TooLong too_long) { return std::format("{} is longer than {} bytes", subject, too_long.limit); });
}

}
