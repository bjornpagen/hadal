// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.json;
import engine.regex;
import engine.sha256;

namespace {

namespace core = engine::core;
namespace grammar = engine::grammar;
namespace json = engine::json;
namespace regex = engine::regex;
namespace sha256 = engine::sha256;

inline constexpr json::Bounds oracle_bounds{
    .document_bytes = std::size_t{16} << 20U,
    .depth = 32,
    .string_bytes = std::size_t{4} << 20U,
    .members = 1024,
    .number_chars = 64,
};

inline constexpr grammar::Token byte_end = 256;
inline constexpr grammar::Layout byte_layout{.tokens = 257, .rows = 257};

[[nodiscard]] auto make_byte_vocabulary() -> grammar::Vocabulary {
	auto tokens = std::vector<grammar::TokenBytes>{};
	tokens.reserve(256);
	for (auto byte = 0U; byte < 256U; ++byte) {
		tokens.push_back(
		    grammar::TokenBytes{.token = byte, .bytes = std::string(1, static_cast<char>(static_cast<std::uint8_t>(byte))), .row = byte});
	}
	auto const ends = std::array{grammar::EndToken{.token = byte_end, .row = byte_end}};
	return grammar::Vocabulary::make(tokens, ends, byte_layout);
}

[[nodiscard]] constexpr auto refusal_spelling(grammar::Refusal refusal) -> std::string_view {
	switch (refusal) {
	case grammar::Refusal::SchemaShape:
		return "schema_shape";
	case grammar::Refusal::SchemaKeyword:
		return "schema_keyword";
	case grammar::Refusal::SchemaValue:
		return "schema_value";
	case grammar::Refusal::SchemaType:
		return "schema_type";
	case grammar::Refusal::SchemaReference:
		return "schema_reference";
	case grammar::Refusal::SchemaFormat:
		return "schema_format";
	case grammar::Refusal::SchemaOneOf:
		return "schema_one_of";
	case grammar::Refusal::SchemaMultipleOf:
		return "schema_multiple_of";
	case grammar::Refusal::SchemaBound:
		return "schema_bound";
	case grammar::Refusal::Empty:
		return "grammar_empty";
	case grammar::Refusal::SchemaOpenArgument:
		return "schema_open_argument";
	case grammar::Refusal::SchemaStringUnion:
		return "schema_string_union";
	case grammar::Refusal::SchemaRecursiveArgument:
		return "schema_recursive_argument";
	case grammar::Refusal::ToolParameters:
		return "tool_parameters";
	case grammar::Refusal::ToolName:
		return "tool_name";
	case grammar::Refusal::ToolDuplicate:
		return "tool_duplicate";
	case grammar::Refusal::ToolUnknown:
		return "tool_unknown";
	case grammar::Refusal::LarkSyntax:
		return "lark_syntax";
	case grammar::Refusal::LarkUndefined:
		return "lark_undefined";
	case grammar::Refusal::LarkRecursiveTerminal:
		return "lark_recursive_terminal";
	case grammar::Refusal::LarkNoStart:
		return "lark_no_start";
	case grammar::Refusal::LarkPriority:
		return "lark_priority";
	case grammar::Refusal::LarkTemplate:
		return "lark_template";
	case grammar::Refusal::LarkDirective:
		return "lark_directive";
	case grammar::Refusal::LarkToken:
		return "lark_token";
	case grammar::Refusal::LarkOption:
		return "lark_option";
	case grammar::Refusal::LarkOperator:
		return "lark_operator";
	case grammar::Refusal::Regex:
		return "regex";
	case grammar::Refusal::SchemaTooLarge:
		return "schema_too_large";
	case grammar::Refusal::SchemaTooMany:
		return "schema_too_many";
	case grammar::Refusal::LarkTooLarge:
		return "lark_too_large";
	case grammar::Refusal::AutomatonTooLarge:
		return "automaton_too_large";
	case grammar::Refusal::GrammarTooLarge:
		return "grammar_too_large";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto regex_spelling(regex::Fault fault) -> std::string_view {
	switch (fault) {
	case regex::Fault::UnexpectedEnd:
		return "regex_unexpected_end";
	case regex::Fault::UnbalancedGroup:
		return "regex_unbalanced_group";
	case regex::Fault::NothingToRepeat:
		return "regex_nothing_to_repeat";
	case regex::Fault::BadRepetition:
		return "regex_bad_repetition";
	case regex::Fault::RepetitionTooLarge:
		return "regex_repetition_too_large";
	case regex::Fault::BadEscape:
		return "regex_bad_escape";
	case regex::Fault::BadClass:
		return "regex_bad_class";
	case regex::Fault::BadCharacter:
		return "regex_bad_character";
	case regex::Fault::TooDeep:
		return "regex_too_deep";
	case regex::Fault::TooLarge:
		return "regex_too_large";
	case regex::Fault::Lookaround:
		return "regex_lookaround";
	case regex::Fault::LazyQuantifier:
		return "regex_lazy_quantifier";
	case regex::Fault::Anchor:
		return "regex_anchor";
	case regex::Fault::WordBoundary:
		return "regex_word_boundary";
	case regex::Fault::Backreference:
		return "regex_backreference";
	case regex::Fault::UnicodeProperty:
		return "regex_unicode_property";
	case regex::Fault::UnicodeCase:
		return "regex_unicode_case";
	case regex::Fault::ClassSyntax:
		return "regex_class_syntax";
	case regex::Fault::GroupSyntax:
		return "regex_group_syntax";
	}
	std::unreachable();
}

[[nodiscard]] auto error_code(grammar::GrammarError const& error) -> std::string_view {
	if (error.refusal == grammar::Refusal::Regex && error.regex) {
		return regex_spelling(error.regex->fault);
	}
	return refusal_spelling(error.refusal);
}

[[nodiscard]] auto error_message(grammar::GrammarError const& error) -> std::string {
	auto const code = error_code(error);
	if (error.at.empty()) {
		return std::string{code};
	}
	return std::format("{} ({})", code, error.at);
}

enum class TapeOption : std::uint8_t {
	Omit,
	Include,
};

struct OracleRequest {
	std::string lark;
	std::vector<std::string> inputs;
	TapeOption tape;
};

struct InputOutcome {
	bool accepted;
	std::optional<std::string> tape_base64;
};

[[nodiscard]] auto encode_refusal(std::string_view code, std::string_view message) -> std::string {
	return json::encode([code, message](auto& out) {
		json::write_object(out, [code, message](auto& members) {
			members.boolean("compiled", false);
			members.string("code", code);
			members.string("message", message);
		});
	});
}

[[nodiscard]] auto encode_outcomes(std::string_view sha256_hex, std::span<InputOutcome const> outcomes) -> std::string {
	return json::encode([sha256_hex, outcomes](auto& out) {
		json::write_object(out, [sha256_hex, outcomes]<class O>(json::Members<O>& members) {
			members.boolean("compiled", true);
			members.string("sha256", sha256_hex);
			members.array("results", [outcomes](json::Elements<O>& results) {
				for (auto const& item : outcomes) {
					results.object([&item](json::Members<O>& entry) {
						entry.boolean("accepted", item.accepted);
						if (item.tape_base64) {
							entry.string("tapeBase64", *item.tape_base64);
						}
					});
				}
			});
		});
	});
}

[[nodiscard]] auto parse_request(json::Reader<oracle_bounds>& reader, std::string_view line) -> std::optional<OracleRequest> {
	auto root = reader.read_copy(line);
	if (!root) {
		return std::nullopt;
	}
	auto object = root->as_object();
	if (!object) {
		return std::nullopt;
	}
	auto lark = std::optional<std::string>{};
	auto inputs = std::optional<std::vector<std::string>>{};
	auto tape = TapeOption::Omit;
	while (true) {
		auto member = object->next();
		if (!member) {
			return std::nullopt;
		}
		if (!*member) {
			break;
		}
		auto& [member_name, member_value] = **member;
		if (member_name == "lark") {
			auto text = member_value.as_string();
			if (!text) {
				return std::nullopt;
			}
			lark = std::string{*text};
		} else if (member_name == "inputs") {
			auto array = member_value.as_array();
			if (!array) {
				return std::nullopt;
			}
			auto list = std::vector<std::string>{};
			while (true) {
				auto element = array->next();
				if (!element) {
					return std::nullopt;
				}
				if (!*element) {
					break;
				}
				auto item = (*element)->as_string();
				if (!item) {
					return std::nullopt;
				}
				list.emplace_back(*item);
			}
			inputs = std::move(list);
		} else if (member_name == "tape") {
			auto flag = member_value.as_boolean();
			if (!flag) {
				return std::nullopt;
			}
			tape = *flag ? TapeOption::Include : TapeOption::Omit;
		} else {
			return std::nullopt;
		}
	}
	if (!reader.finish() || !lark || !inputs) {
		return std::nullopt;
	}
	return OracleRequest{.lark = std::move(*lark), .inputs = std::move(*inputs), .tape = tape};
}

[[nodiscard]] auto handle_line(json::Reader<oracle_bounds>& reader, grammar::Vocabulary const& vocab, std::string_view line)
    -> std::string {
	auto const request = parse_request(reader, line);
	if (!request) {
		return encode_refusal("invalid_request", "expected JSON object with 'lark' string, 'inputs' string array, and optional 'tape' bool");
	}
	auto compiled = grammar::compile_lark(request->lark);
	if (!compiled) {
		return encode_refusal(error_code(compiled.error()), error_message(compiled.error()));
	}
	auto const digest = sha256::digest(request->lark);
	auto const hex_chars = sha256::hex(digest.bytes);
	auto const hex_text = std::string_view{hex_chars.data(), hex_chars.size()};
	auto sha_bytes = std::array<std::uint8_t, 32>{};
	std::ranges::transform(digest.bytes, sha_bytes.begin(), [](std::byte b) { return std::to_integer<std::uint8_t>(b); });

	auto outcomes = std::vector<InputOutcome>{};
	outcomes.reserve(request->inputs.size());
	for (auto const& input : request->inputs) {
		auto matcher = grammar::Matcher::make(*compiled, byte_layout);
		auto accepted = true;
		for (auto const letter : input) {
			if (!matcher.advance(vocab, std::bit_cast<std::uint8_t>(letter))) {
				accepted = false;
				break;
			}
		}
		if (accepted) {
			accepted = matcher.accepting();
		}
		auto tape_b64 = std::optional<std::string>{};
		if (accepted && request->tape == TapeOption::Include) {
			auto const tape = matcher.extract_derivation_tape(sha_bytes);
			core::invariant(tape.has_value());
			tape_b64 = grammar::base64_encode(tape.value());
		}
		outcomes.push_back(InputOutcome{.accepted = accepted, .tape_base64 = std::move(tape_b64)});
	}
	return encode_outcomes(hex_text, outcomes);
}

[[nodiscard]] auto read_line(std::string& line) -> bool {
	line.clear();
	auto got_any = false;
	while (true) {
		auto const ch = std::getchar();
		if (ch == std::char_traits<char>::eof()) {
			return got_any;
		}
		got_any = true;
		if (ch == '\n') {
			if (!line.empty() && line.back() == '\r') {
				line.pop_back();
			}
			return true;
		}
		line.push_back(std::bit_cast<char>(core::narrow<std::uint8_t>(ch)));
	}
}

[[nodiscard]] auto is_blank(std::string_view text) -> bool {
	return std::ranges::all_of(text, [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; });
}

}

auto main() -> int {
	auto reader = json::Reader<oracle_bounds>::make();
	if (!reader) {
		return 1;
	}
	auto const vocab = make_byte_vocabulary();
	auto line = std::string{};
	while (read_line(line)) {
		if (is_blank(line)) {
			continue;
		}
		std::println("{}", handle_line(*reader, vocab, line));
		std::ignore = std::fflush(nullptr);
	}
	return 0;
}
