// SPDX-License-Identifier: AGPL-3.0-only
export module engine_test_chat.fixtures;

import std;
import engine.core;
import engine.json;
import engine.json_model;
import engine.tokenizer;
import engine.chat;
import engine.chat_fixtures;

namespace engine_test_chat {

namespace chat = engine::chat;
namespace core = engine::core;
namespace jm = engine::json_model;
namespace json = engine::json;
using engine::tokenizer::Id;
using Fragments = json::Reader<json::fragment_bounds>;

inline constexpr json::Bounds fixture_bounds{
    .document_bytes = std::size_t{8} << 20U,
    .depth = 16,
    .string_bytes = std::size_t{1} << 20U,
    .members = std::size_t{1} << 20U,
    .number_chars = 32,
};

export struct RenderCase { std::string name; std::string request; std::string text; std::vector<Id> ids; };
export struct ParseCase { std::string name; chat::Thinking thinking; std::vector<std::string> tools; std::string output; chat::Reply expected; };
export struct NumberCase { std::string literal; std::optional<std::string> dumps; };

export template<class Case>
struct Fixture {
	std::string template_sha256;
	std::string tokenizer_config_sha256;
	std::vector<Case> cases;
};

export struct TemplateInput {
	std::vector<chat::Turn> turns;
	std::vector<std::string> tools;
	chat::Options options;
	std::vector<json::Tool> parser_tools;
};

template<class T>
[[nodiscard]] auto as(json::DomValue const& val) -> std::optional<T const&> {
	return core::alternative<T>(val.held);
}

template<class T>
[[nodiscard]] auto field_as(json::DomObject const& obj, std::string_view key) -> std::optional<T const&> {
	auto const v = obj.find(key);
	return v ? core::alternative<T>(v->held) : std::nullopt;
}

[[nodiscard]] auto str_at(jm::Model const& node, std::string_view key) -> std::string { return std::string{node.string_at(key).value_or("")}; }

template<class Case, class F>
[[nodiscard]] auto read_fixture(std::string_view text, F const& read_case) -> std::optional<Fixture<Case>> {
	auto reader = json::Reader<fixture_bounds>::make();
	auto const doc = reader ? jm::read_model(*reader, text) : std::unexpected(reader.error());
	auto const cases = doc ? doc->array_at("cases") : std::nullopt;
	if (!cases) {
		return std::nullopt;
	}
	auto out = Fixture<Case>{
	    .template_sha256 = str_at(*doc, "template_sha256"),
	    .tokenizer_config_sha256 = str_at(*doc, "tokenizer_config_sha256"),
	    .cases = {},
	};
	out.cases.reserve(cases->size());
	for (auto const& node : *cases) {
		out.cases.push_back(read_case(node));
	}
	return out;
}

export [[nodiscard]] auto render_fixture() -> std::optional<Fixture<RenderCase>> {
	return read_fixture<RenderCase>(engine::chat_fixtures::render(), [](jm::Model const& node) {
		auto ids = std::vector<Id>{};
		if (auto const list = node.array_at("ids")) {
			ids.reserve(list->size());
			for (auto const& item : *list) {
				if (auto const id = item.int_at({})) {
					ids.push_back(core::narrow<Id>(*id));
				}
			}
		}
		return RenderCase{.name = str_at(node, "name"), .request = str_at(node, "request"), .text = str_at(node, "text"), .ids = std::move(ids)};
	});
}

export [[nodiscard]] auto parse_fixture() -> std::optional<Fixture<ParseCase>> {
	return read_fixture<ParseCase>(engine::chat_fixtures::parse(), [](jm::Model const& node) {
		auto tools = std::vector<std::string>{};
		for (auto const& t : node.array_at("tools").value_or(jm::Elements{})) {
			tools.emplace_back(t.string_at({}).value_or(""));
		}
		auto calls = std::vector<chat::ParsedCall>{};
		for (auto const& c : node.array_at("calls").value_or(jm::Elements{})) {
			calls.push_back(chat::ParsedCall{.name = str_at(c, "name"), .arguments = str_at(c, "arguments")});
		}
		return ParseCase{
		    .name = str_at(node, "name"),
		    .thinking = node.bool_at("thinking").value_or(false) ? chat::Thinking::Enabled : chat::Thinking::Disabled,
		    .tools = std::move(tools),
		    .output = str_at(node, "output"),
		    .expected = chat::Reply{.reasoning = str_at(node, "reasoning"), .content = str_at(node, "content"), .calls = std::move(calls)},
		};
	});
}

export [[nodiscard]] auto number_fixture() -> std::optional<Fixture<NumberCase>> {
	return read_fixture<NumberCase>(engine::chat_fixtures::numbers(), [](jm::Model const& node) {
		return NumberCase{.literal = str_at(node, "literal"),
		                  .dumps = node.string_at("dumps").transform([](std::string_view s) { return std::string{s}; })};
	});
}

[[nodiscard]] auto content_of(json::DomValue const& value) -> std::optional<std::string> {
	return core::match(
	    value.held,
	    [](json::DomNull) -> std::optional<std::string> { return std::string{}; },
	    [](std::string const& s) -> std::optional<std::string> { return s; },
	    [](json::DomArray const& parts) -> std::optional<std::string> {
		    auto joined = std::string{};
		    for (auto const& part : parts) {
			    auto const obj = as<json::DomObject>(part);
			    auto const str = obj ? field_as<std::string>(*obj, "text") : std::nullopt;
			    if (!str) {
				    return std::nullopt;
			    }
			    joined.append(*str);
		    }
		    return joined;
	    },
	    [](auto const&) -> std::optional<std::string> { return std::nullopt; });
}

[[nodiscard]] auto arguments_of(json::DomValue const& value, Fragments& fragments) -> std::optional<json::JsonText> {
	auto text = std::optional<std::string>{};
	if (std::holds_alternative<json::DomObject>(value.held)) {
		text = json::encode_dom(value, json::DomFormat::Compact);
	} else if (auto const s = as<std::string>(value)) {
		text = s->empty() ? std::string{"{}"} : *s;
	}
	if (!text) {
		return std::nullopt;
	}
	auto held = json::JsonText::from(fragments, *text);
	return held ? std::optional{std::move(*held)} : std::nullopt;
}

[[nodiscard]] auto calls_of(json::DomValue const& value, Fragments& fragments) -> std::optional<std::vector<chat::Call>> {
	if (std::holds_alternative<json::DomNull>(value.held)) {
		return std::vector<chat::Call>{};
	}
	auto const list = as<json::DomArray>(value);
	if (!list) {
		return std::nullopt;
	}
	auto calls = std::vector<chat::Call>{};
	for (auto const& entry : *list) {
		auto const obj = as<json::DomObject>(entry);
		auto const fn = obj ? field_as<json::DomObject>(*obj, "function") : std::nullopt;
		auto const name = fn ? field_as<std::string>(*fn, "name") : std::nullopt;
		if (!name) {
			return std::nullopt;
		}
		auto id = std::optional<std::string>{};
		if (auto const id_val = obj->find("id")) {
			auto const str = as<std::string>(*id_val);
			if (!str) {
				return std::nullopt;
			}
			id = *str;
		}
		auto const arg_val = fn->find("arguments");
		auto args = arg_val ? arguments_of(*arg_val, fragments) : std::optional{json::JsonText::from(fragments, "{}").value()};
		if (!args) {
			return std::nullopt;
		}
		calls.push_back(chat::Call{.id = std::move(id), .name = *name, .arguments = std::move(*args)});
	}
	return calls;
}

[[nodiscard]] auto turn_of(json::DomValue const& value, Fragments& fragments) -> std::optional<chat::Turn> {
	auto const obj = as<json::DomObject>(value);
	auto const role = obj ? field_as<std::string>(*obj, "role") : std::nullopt;
	if (!role) {
		return std::nullopt;
	}
	auto content = std::string{};
	auto reasoning = std::string{};
	auto tool_call_id = std::optional<std::string>{};
	auto calls = std::vector<chat::Call>{};
	auto const load_opt = [&](std::string_view key, auto& target, auto const& decode) -> bool {
		auto const v = obj->find(key);
		if (!v) {
			return true;
		}
		auto read = decode(*v);
		if (!read) {
			return false;
		}
		target = std::move(*read);
		return true;
	};
	if (!load_opt("content", content, content_of) || !load_opt("reasoning_content", reasoning, content_of) ||
	    !load_opt("tool_call_id", tool_call_id, [](json::DomValue const& v) { return as<std::string>(v).transform([](auto const& s) { return std::optional<std::string>{s}; }); }) ||
	    !load_opt("tool_calls", calls, [&](json::DomValue const& v) { return calls_of(v, fragments); })) {
		return std::nullopt;
	}
	if (*role == "system" || *role == "developer") {
		return chat::SystemTurn{.text = std::move(content)};
	}
	if (*role == "user") {
		return chat::UserTurn{.text = std::move(content)};
	}
	if (*role == "assistant") {
		return chat::AssistantTurn{.reasoning = std::move(reasoning), .content = std::move(content), .calls = std::move(calls)};
	}
	if (*role == "tool") {
		return chat::ToolTurn{.call_id = std::move(tool_call_id), .content = std::move(content)};
	}
	return std::nullopt;
}

[[nodiscard]] auto parser_tool_of(json::DomValue const& dom, Fragments& fragments) -> std::optional<json::Tool> {
	auto const root = as<json::DomObject>(dom);
	auto const fn = root ? field_as<json::DomObject>(*root, "function") : std::nullopt;
	auto const name = fn ? field_as<std::string>(*fn, "name") : std::nullopt;
	if (!name) {
		return std::nullopt;
	}
	auto parameters = std::optional<json::JsonText>{};
	if (auto const p = fn->find("parameters"); p && std::holds_alternative<json::DomObject>(p->held)) {
		auto held = json::JsonText::from(fragments, json::encode_dom(*p, json::DomFormat::Compact));
		if (!held) {
			return std::nullopt;
		}
		parameters = std::move(*held);
	}
	return json::Tool{.name = *name, .description = std::nullopt, .input = json::FunctionTool{.parameters = std::move(parameters)}};
}

export [[nodiscard]] auto parser_tool(std::string_view definition, Fragments& fragments) -> std::optional<json::Tool> {
	auto const dom = json::parse_dom(fragments, definition, json::RawNumber{});
	return dom ? parser_tool_of(*dom, fragments) : std::nullopt;
}

inline constexpr auto effort_names = core::EnumMap<chat::Effort, 4>{{{
    {"off", chat::Effort::Off}, {"low", chat::Effort::Low}, {"high", chat::Effort::High}, {"xhigh", chat::Effort::XHigh},
}}};
static_assert(effort_names.valid_unique());

[[nodiscard]] auto options_of(json::DomValue const& value) -> std::optional<chat::Options> {
	auto const obj = as<json::DomObject>(value);
	if (!obj) {
		return std::nullopt;
	}
	auto options = chat::Options{.effort = chat::Effort::High, .past_thinking = chat::PastThinking::Preserved};
	for (auto const& [name, field] : obj->members) {
		if (name == "enable_thinking" || name == "preserve_thinking") {
			auto const flag = as<bool>(field);
			if (!flag) {
				return std::nullopt;
			}
			if (name == "enable_thinking" && !*flag) {
				options.effort = chat::Effort::Off;
			}
			if (name == "preserve_thinking" && !*flag) {
				options.past_thinking = chat::PastThinking::Dropped;
			}
		} else if (name == "reasoning_effort") {
			auto const effort = as<std::string>(field);
			auto const parsed = effort ? effort_names.parse(*effort) : std::nullopt;
			if (!parsed) {
				return std::nullopt;
			}
			options.effort = *parsed;
		}
	}
	return options;
}

export [[nodiscard]] auto template_input(std::string_view body) -> std::optional<TemplateInput> {
	auto reader = json::Reader<fixture_bounds>::make();
	auto fragments = Fragments::make();
	auto const dom = reader && fragments ? json::parse_dom(*reader, body, json::RawNumber{}) : std::unexpected(reader ? fragments.error() : reader.error());
	auto const root = dom ? as<json::DomObject>(*dom) : std::nullopt;
	if (!root) {
		return std::nullopt;
	}
	auto input = TemplateInput{
	    .turns = {}, .tools = {}, .options = {.effort = chat::Effort::High, .past_thinking = chat::PastThinking::Preserved}, .parser_tools = {},
	};
	if (auto const v = root->find("messages")) {
		auto const msgs = as<json::DomArray>(*v);
		if (!msgs) {
			return std::nullopt;
		}
		for (auto const& msg : *msgs) {
			auto turn = turn_of(msg, *fragments);
			if (!turn) {
				return std::nullopt;
			}
			input.turns.push_back(std::move(*turn));
		}
	}
	if (auto const v = root->find("tools")) {
		auto const tools = as<json::DomArray>(*v);
		if (!tools) {
			return std::nullopt;
		}
		for (auto const& tool_dom : *tools) {
			input.tools.push_back(json::encode_dom(tool_dom, json::DomFormat::Compact));
			auto parsed = parser_tool_of(tool_dom, *fragments);
			if (!parsed) {
				return std::nullopt;
			}
			input.parser_tools.push_back(std::move(*parsed));
		}
	}
	if (auto const v = root->find("chat_template_kwargs")) {
		auto options = options_of(*v);
		if (!options) {
			return std::nullopt;
		}
		input.options = *options;
	}
	return input;
}

export [[nodiscard]] auto parser_tools(ParseCase const& parse) -> std::optional<std::vector<json::Tool>> {
	auto fragments = Fragments::make();
	if (!fragments) {
		return std::nullopt;
	}
	auto tools = std::vector<json::Tool>{};
	for (auto const& definition : parse.tools) {
		auto tool = parser_tool(definition, *fragments);
		if (!tool) {
			return std::nullopt;
		}
		tools.push_back(std::move(*tool));
	}
	return tools;
}

}
