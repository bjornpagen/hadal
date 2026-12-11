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
    .document_bytes = std::size_t{16} << 20U, .depth = 32, .string_bytes = std::size_t{4} << 20U, .members = 1024, .number_chars = 64};
inline constexpr grammar::Token byte_end = 256;
inline constexpr grammar::Layout byte_layout{.tokens = 257, .rows = 257};

[[nodiscard]] auto make_byte_vocabulary() -> grammar::Vocabulary {
	auto tokens = std::vector<grammar::TokenBytes>{};
	tokens.reserve(256);
	for (auto byte = 0U; byte < 256U; ++byte) {
		tokens.push_back(grammar::TokenBytes{.token = byte, .bytes = std::string(1, std::bit_cast<char>(static_cast<std::uint8_t>(byte))), .row = byte});
	}
	return grammar::Vocabulary::make(tokens, std::array{grammar::EndToken{.token = byte_end, .row = byte_end}}, byte_layout);
}

constexpr auto refusal_names = core::EnumMap<grammar::Refusal, 33>{{{
    {"schema_shape", grammar::Refusal::SchemaShape}, {"schema_keyword", grammar::Refusal::SchemaKeyword},
    {"schema_value", grammar::Refusal::SchemaValue}, {"schema_type", grammar::Refusal::SchemaType},
    {"schema_reference", grammar::Refusal::SchemaReference}, {"schema_format", grammar::Refusal::SchemaFormat},
    {"schema_one_of", grammar::Refusal::SchemaOneOf}, {"schema_multiple_of", grammar::Refusal::SchemaMultipleOf},
    {"schema_bound", grammar::Refusal::SchemaBound}, {"grammar_empty", grammar::Refusal::Empty},
    {"schema_open_argument", grammar::Refusal::SchemaOpenArgument}, {"schema_string_union", grammar::Refusal::SchemaStringUnion},
    {"schema_recursive_argument", grammar::Refusal::SchemaRecursiveArgument}, {"tool_parameters", grammar::Refusal::ToolParameters},
    {"tool_name", grammar::Refusal::ToolName}, {"tool_duplicate", grammar::Refusal::ToolDuplicate},
    {"tool_unknown", grammar::Refusal::ToolUnknown}, {"lark_syntax", grammar::Refusal::LarkSyntax},
    {"lark_undefined", grammar::Refusal::LarkUndefined}, {"lark_recursive_terminal", grammar::Refusal::LarkRecursiveTerminal},
    {"lark_no_start", grammar::Refusal::LarkNoStart}, {"lark_priority", grammar::Refusal::LarkPriority},
    {"lark_template", grammar::Refusal::LarkTemplate}, {"lark_directive", grammar::Refusal::LarkDirective},
    {"lark_token", grammar::Refusal::LarkToken}, {"lark_option", grammar::Refusal::LarkOption},
    {"lark_operator", grammar::Refusal::LarkOperator}, {"regex", grammar::Refusal::Regex},
    {"schema_too_large", grammar::Refusal::SchemaTooLarge}, {"schema_too_many", grammar::Refusal::SchemaTooMany},
    {"lark_too_large", grammar::Refusal::LarkTooLarge}, {"automaton_too_large", grammar::Refusal::AutomatonTooLarge},
    {"grammar_too_large", grammar::Refusal::GrammarTooLarge},
}}};
static_assert(refusal_names.valid_unique());

constexpr auto regex_names = core::EnumMap<regex::Fault, 19>{{{
    {"regex_unexpected_end", regex::Fault::UnexpectedEnd}, {"regex_unbalanced_group", regex::Fault::UnbalancedGroup},
    {"regex_nothing_to_repeat", regex::Fault::NothingToRepeat}, {"regex_bad_repetition", regex::Fault::BadRepetition},
    {"regex_repetition_too_large", regex::Fault::RepetitionTooLarge}, {"regex_bad_escape", regex::Fault::BadEscape},
    {"regex_bad_class", regex::Fault::BadClass}, {"regex_bad_character", regex::Fault::BadCharacter},
    {"regex_too_deep", regex::Fault::TooDeep}, {"regex_too_large", regex::Fault::TooLarge},
    {"regex_lookaround", regex::Fault::Lookaround}, {"regex_lazy_quantifier", regex::Fault::LazyQuantifier},
    {"regex_anchor", regex::Fault::Anchor}, {"regex_word_boundary", regex::Fault::WordBoundary},
    {"regex_backreference", regex::Fault::Backreference}, {"regex_unicode_property", regex::Fault::UnicodeProperty},
    {"regex_unicode_case", regex::Fault::UnicodeCase}, {"regex_class_syntax", regex::Fault::ClassSyntax},
    {"regex_group_syntax", regex::Fault::GroupSyntax},
}}};
static_assert(regex_names.valid_unique());

[[nodiscard]] auto error_code(grammar::GrammarError const& error) -> std::string_view {
	return error.refusal == grammar::Refusal::Regex && error.regex ? regex_names.name(error.regex->fault) : refusal_names.name(error.refusal);
}

enum class TapeOption : std::uint8_t { Omit, Include };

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
		json::write_object(out, [code, message](auto& m) { m.boolean("compiled", false); m.string("code", code); m.string("message", message); });
	});
}

[[nodiscard]] auto encode_outcomes(std::string_view sha256_hex, std::span<InputOutcome const> outcomes) -> std::string {
	return json::encode([sha256_hex, outcomes](auto& out) {
		json::write_object(out, [sha256_hex, outcomes]<class O>(json::Members<O>& m) {
			m.boolean("compiled", true);
			m.string("sha256", sha256_hex);
			m.array("results", [outcomes](json::Elements<O>& results) {
				for (auto const& item : outcomes) {
					results.object([&item](json::Members<O>& entry) {
						entry.boolean("accepted", item.accepted);
						if (item.tape_base64) { entry.string("tapeBase64", *item.tape_base64); }
					});
				}
			});
		});
	});
}

[[nodiscard]] auto parse_request(json::Reader<oracle_bounds>& reader, std::string_view line) -> std::optional<OracleRequest> {
	auto doc = json::parse_dom(reader, line, json::RawNumber{});
	if (!doc) { return std::nullopt; }
	auto const obj = core::alternative<json::DomObject>(doc->held);
	if (!obj) { return std::nullopt; }
	auto lark = std::optional<std::string>{};
	auto inputs = std::optional<std::vector<std::string>>{};
	auto tape = TapeOption::Omit;
	for (auto& [name, val] : obj->members) {
		if (name == "lark") {
			auto const s = core::alternative<std::string>(val.held);
			if (!s) { return std::nullopt; }
			lark = std::move(*s);
		} else if (name == "inputs") {
			auto const arr = core::alternative<json::DomArray>(val.held);
			if (!arr) { return std::nullopt; }
			auto list = std::vector<std::string>{};
			list.reserve(arr->size());
			for (auto& elem : *arr) {
				auto const s = core::alternative<std::string>(elem.held);
				if (!s) { return std::nullopt; }
				list.push_back(std::move(*s));
			}
			inputs = std::move(list);
		} else if (name == "tape") {
			auto const flag = core::alternative<bool>(val.held);
			if (!flag) { return std::nullopt; }
			tape = *flag ? TapeOption::Include : TapeOption::Omit;
		} else {
			return std::nullopt;
		}
	}
	if (!lark || !inputs) { return std::nullopt; }
	return OracleRequest{.lark = std::move(*lark), .inputs = std::move(*inputs), .tape = tape};
}

[[nodiscard]] auto handle_line(json::Reader<oracle_bounds>& reader, grammar::Vocabulary const& vocab, std::string_view line) -> std::string {
	auto const request = parse_request(reader, line);
	if (!request) {
		return encode_refusal("invalid_request", "expected JSON object with 'lark' string, 'inputs' string array, and optional 'tape' bool");
	}
	auto compiled = grammar::compile_lark(request->lark);
	if (!compiled) {
		auto const code = error_code(compiled.error());
		auto const msg = compiled.error().at.empty() ? std::string{code} : std::format("{} ({})", code, compiled.error().at);
		return encode_refusal(code, msg);
	}
	auto const digest = sha256::digest(request->lark);
	auto const hex_chars = sha256::hex(digest.bytes);
	auto sha_bytes = std::array<std::uint8_t, 32>{};
	std::ranges::transform(digest.bytes, sha_bytes.begin(), [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
	auto outcomes = std::vector<InputOutcome>{};
	outcomes.reserve(request->inputs.size());
	for (auto const& input : request->inputs) {
		auto matcher = grammar::Matcher::make(*compiled, byte_layout);
		auto const accepted = std::ranges::all_of(input, [&](char ch) { return matcher.advance(vocab, std::bit_cast<std::uint8_t>(ch)).has_value(); }) &&
		                      matcher.accepting();
		auto tape_b64 = std::optional<std::string>{};
		if (accepted && request->tape == TapeOption::Include) {
			auto const tape = matcher.extract_derivation_tape(sha_bytes);
			core::invariant(tape.has_value());
			tape_b64 = grammar::base64_encode(tape.value());
		}
		outcomes.push_back(InputOutcome{.accepted = accepted, .tape_base64 = std::move(tape_b64)});
	}
	return encode_outcomes({hex_chars.data(), hex_chars.size()}, outcomes);
}

[[nodiscard]] auto read_line(std::string& line) -> bool {
	line.clear();
	auto got_any = false;
	while (true) {
		auto const ch = std::getchar();
		if (ch == std::char_traits<char>::eof()) { return got_any; }
		got_any = true;
		if (ch == '\n') {
			if (!line.empty() && line.back() == '\r') { line.pop_back(); }
			return true;
		}
		line.push_back(std::bit_cast<char>(core::narrow<std::uint8_t>(ch)));
	}
}

}

auto main() -> int {
	auto reader = json::Reader<oracle_bounds>::make();
	if (!reader) { return 1; }
	auto const vocab = make_byte_vocabulary();
	auto line = std::string{};
	while (read_line(line)) {
		if (std::ranges::all_of(line, core::ascii_space)) { continue; }
		std::println("{}", handle_line(*reader, vocab, line));
		std::ignore = std::fflush(nullptr);
	}
	return 0;
}
