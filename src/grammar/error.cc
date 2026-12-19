// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:error;

import std;
import engine.core;
import engine.json;
import engine.regex;

namespace engine::grammar {

/** Why a request's grammar was refused: unimplemented feature, malformed input, or compile-time bound exceeded. */
export enum class Refusal : std::uint8_t {
	SchemaShape, SchemaKeyword, SchemaValue, SchemaType, SchemaReference, SchemaFormat, SchemaOneOf, SchemaMultipleOf,
	/** Exclusive real bound past 15 significant digits, where binary64 comparison cannot stay exact. */
	SchemaBound,
	/** The grammar admits no finite output. */
	Empty,
	/** Tool argument allows additionalProperties, which the chat format's reader cannot deduplicate. */
	SchemaOpenArgument,
	/** Tool argument mixes `string` with a type the chat format would cast text into. */
	SchemaStringUnion,
	/** Recursive tool argument schema could exceed the chat format's fixed nesting bound. */
	SchemaRecursiveArgument,
	ToolParameters,
	/** Empty tool/parameter name, or containing `<`, `>`, or `\n`. */
	ToolName,
	ToolDuplicate, ToolUnknown,
	LarkSyntax, LarkUndefined, LarkRecursiveTerminal, LarkNoStart, LarkPriority, LarkTemplate, LarkDirective, LarkToken, LarkOption, LarkOperator,
	Regex,
	SchemaTooLarge, SchemaTooMany, LarkTooLarge, AutomatonTooLarge, GrammarTooLarge, Typecomb,
};

export using RegexDetail = std::optional<regex::RegexError>;

export struct [[nodiscard]] GrammarError {
	Refusal refusal;
	/** Diagnostic location (JSON pointer, Lark line, or tool name); for rendering only, never parsed. */
	std::string at;
	RegexDetail regex;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		// Every refusal is a property of the request itself, so retrying unchanged refuses identically.
		switch (refusal) {
		case Refusal::SchemaShape: case Refusal::SchemaKeyword: case Refusal::SchemaValue: case Refusal::SchemaType:
		case Refusal::SchemaReference: case Refusal::SchemaFormat: case Refusal::SchemaOneOf: case Refusal::SchemaMultipleOf:
		case Refusal::SchemaBound: case Refusal::Empty: case Refusal::SchemaOpenArgument: case Refusal::SchemaStringUnion:
		case Refusal::SchemaRecursiveArgument: case Refusal::ToolParameters: case Refusal::ToolName: case Refusal::ToolDuplicate:
		case Refusal::ToolUnknown: case Refusal::LarkSyntax: case Refusal::LarkUndefined: case Refusal::LarkRecursiveTerminal:
		case Refusal::LarkNoStart: case Refusal::LarkPriority: case Refusal::LarkTemplate: case Refusal::LarkDirective:
		case Refusal::LarkToken: case Refusal::LarkOption: case Refusal::LarkOperator: case Refusal::Regex: case Refusal::Typecomb:
		case Refusal::SchemaTooLarge: case Refusal::SchemaTooMany: case Refusal::LarkTooLarge: case Refusal::AutomatonTooLarge:
		case Refusal::GrammarTooLarge:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] auto operator==(GrammarError const&) const -> bool = default;
};

template<class T>
using Result = core::Result<T, GrammarError>;

[[nodiscard]] inline auto refuse(Refusal refusal, std::string at) -> std::unexpected<GrammarError> {
	return std::unexpected(GrammarError{.refusal = refusal, .at = std::move(at), .regex = std::nullopt});
}

[[nodiscard]] inline auto refuse_regex(regex::RegexError error, std::string at) -> std::unexpected<GrammarError> {
	return std::unexpected(GrammarError{.refusal = Refusal::Regex, .at = std::move(at), .regex = error});
}

[[nodiscard]] inline auto refuse_json(json::ReadError const& /*error*/, std::string at) -> std::unexpected<GrammarError> {
	return refuse(Refusal::SchemaTooLarge, std::move(at));
}

/** Compile-time limits on a request's grammar, enforced before admission. */
export struct Bounds {
	std::size_t schema_bytes;
	std::size_t schema_depth;
	std::size_t properties;
	std::size_t enum_values;
	std::size_t lark_bytes;
	std::size_t lark_rules;
	std::size_t regex_bytes;
	std::size_t expr_nodes;
	std::size_t lexeme_states;
	std::size_t states;
	std::size_t lexemes;
	std::size_t rules;
	std::size_t symbols;
};

/** Production compile limits: accommodate OpenAI's structured-output ceilings while keeping compilation within milliseconds. */
export inline constexpr Bounds request_bounds{
    .schema_bytes = std::size_t{256} << 10U,
    .schema_depth = 32,
    .properties = 5000,
    .enum_values = 2000,
    .lark_bytes = std::size_t{64} << 10U,
    .lark_rules = 1000,
    .regex_bytes = std::size_t{16} << 10U,
    .expr_nodes = std::size_t{1} << 20U,
    .lexeme_states = 10000,
    .states = 120000,
    .lexemes = 20000,
    .rules = 100000,
    .symbols = 400000,
};

}
