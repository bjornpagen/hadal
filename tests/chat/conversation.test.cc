// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.chat;
import engine.testing;

namespace {

namespace chat = engine::chat;
namespace json = engine::json;

[[nodiscard]] auto object(std::string_view text) -> json::JsonText {
	auto reader = json::Reader<json::fragment_bounds>::make();
	engine::core::invariant(reader.has_value());
	auto read = json::JsonText::from(*reader, text);
	engine::core::invariant(read.has_value());
	return *std::move(read);
}

[[nodiscard]] auto msg(json::Role role, std::string text) -> json::InputItem { return json::MessageItem{.role = role, .text = std::move(text)}; }
[[nodiscard]] auto user(std::string text) -> json::InputItem { return msg(json::Role::User, std::move(text)); }
[[nodiscard]] auto said(std::string text) -> json::InputItem { return msg(json::Role::Assistant, std::move(text)); }
[[nodiscard]] auto thought(std::string text) -> json::InputItem { return json::ReasoningItem{.text = std::move(text)}; }
[[nodiscard]] auto called(std::string name) -> json::InputItem {
	return json::FunctionCallItem{.call_id = "c", .name = std::move(name), .arguments = object(R"({"a": 1})")};
}
[[nodiscard]] auto custom(std::string name, std::string input) -> json::InputItem {
	return json::CustomCallItem{.call_id = "c", .name = std::move(name), .input = std::move(input)};
}
[[nodiscard]] auto output(std::string text) -> json::InputItem { return json::FunctionOutputItem{.call_id = "c", .output = std::move(text)}; }
[[nodiscard]] auto fn_call(std::string name) -> chat::Call {
	return chat::Call{.id = "c", .name = std::move(name), .arguments = object(R"({"a": 1})")};
}
[[nodiscard]] auto assistant(std::string reasoning, std::string content, std::vector<chat::Call> calls) -> chat::Turn {
	return chat::AssistantTurn{.reasoning = std::move(reasoning), .content = std::move(content), .calls = std::move(calls)};
}

[[nodiscard]] auto maps_to(std::optional<std::string_view> instructions, std::vector<json::InputItem> const& items,
                           std::vector<chat::Turn> const& turns) -> bool {
	return chat::conversation({.instructions = instructions, .items = items, .tools = {}, .effort = json::Effort::High}).turns == turns;
}

[[nodiscard]] auto items_fold_into_turns() -> bool {
	return maps_to(
	    "be brief", {user("q"), thought("r1"), said("a1"), called("f"), custom("g", "x"), output("o"), thought("r2"), called("h"), user("q2"), said("only")},
	    {chat::SystemTurn{.text = "be brief"}, chat::UserTurn{.text = "q"},
	     assistant("r1", "a1", {fn_call("f"), chat::Call{.id = "c", .name = "g", .arguments = chat::CustomInput{.text = "x"}}}),
	     chat::ToolTurn{.call_id = "c", .content = "o"}, assistant("r2", "", {fn_call("h")}), chat::UserTurn{.text = "q2"},
	     assistant("", "only", {})});
}

[[nodiscard]] auto out_of_order_items_open_turns() -> bool {
	struct Row {
		std::vector<json::InputItem> items;
		std::vector<chat::Turn> turns;
	};
	auto const rows = std::array{
	    Row{.items = {user("q"), said("a"), said("b")}, .turns = {chat::UserTurn{.text = "q"}, assistant("", "a", {}), assistant("", "b", {})}},
	    Row{.items = {user("q"), called("f"), said("a")}, .turns = {chat::UserTurn{.text = "q"}, assistant("", "", {fn_call("f")}), assistant("", "a", {})}},
	    Row{.items = {user("q"), said("a"), thought("r")}, .turns = {chat::UserTurn{.text = "q"}, assistant("", "a", {}), assistant("r", "", {})}},
	    Row{.items = {user("q"), thought("r1"), thought("r2")}, .turns = {chat::UserTurn{.text = "q"}, assistant("r1", "", {}), assistant("r2", "", {})}},
	    Row{.items = {user("q"), said("a"), called("f"), called("g")}, .turns = {chat::UserTurn{.text = "q"}, assistant("", "a", {fn_call("f"), fn_call("g")})}},
	};
	return std::ranges::all_of(rows, [](Row const& r) { return maps_to(std::nullopt, r.items, r.turns); });
}

[[nodiscard]] auto system_and_no_user_turns_accepted() -> bool {
	return maps_to("i", {msg(json::Role::Developer, "d"), user("q"), msg(json::Role::System, "s")},
	               {chat::SystemTurn{.text = "i"}, chat::SystemTurn{.text = "d"}, chat::UserTurn{.text = "q"}, chat::SystemTurn{.text = "s"}}) &&
	       maps_to("i", {}, {chat::SystemTurn{.text = "i"}}) &&
	       maps_to(std::nullopt, {said("a"), output("o")}, {assistant("", "a", {}), chat::ToolTurn{.call_id = "c", .content = "o"}});
}

[[nodiscard]] auto continuations_map_alike() -> bool {
	auto const items = std::vector{output("o"), msg(json::Role::Developer, "d"), user("q")};
	return chat::continuation(items) ==
	           std::vector<chat::Turn>{chat::ToolTurn{.call_id = "c", .content = "o"}, chat::SystemTurn{.text = "d"}, chat::UserTurn{.text = "q"}} &&
	       chat::continuation({}).empty();
}

[[nodiscard]] auto efforts_map_to_options() -> bool {
	struct Row {
		json::Effort in;
		chat::Effort out;
		chat::Thinking thinking;
	};
	constexpr auto rows = std::array{
	    Row{.in = json::Effort::None, .out = chat::Effort::Off, .thinking = chat::Thinking::Disabled},
	    Row{.in = json::Effort::Low, .out = chat::Effort::Low, .thinking = chat::Thinking::Enabled},
	    Row{.in = json::Effort::High, .out = chat::Effort::High, .thinking = chat::Thinking::Enabled},
	    Row{.in = json::Effort::XHigh, .out = chat::Effort::XHigh, .thinking = chat::Thinking::Enabled},
	};
	return std::ranges::all_of(rows, [](Row const& r) {
		auto const opts = chat::options_of(r.in);
		return opts == chat::Options{.effort = r.out, .past_thinking = chat::PastThinking::Preserved} && chat::thinking_of(opts) == r.thinking;
	});
}

[[nodiscard]] auto chat_messages_map_to_turns() -> bool {
	auto const messages = std::vector<json::ChatMessage>{
	    json::ChatSystemMessage{.role = json::Role::System, .text = "sys"},
	    json::ChatUserMessage{.text = "hello"},
	    json::ChatAssistantMessage{.reasoning = "thought", .content = "calling",
	                               .tool_calls = {json::ChatToolCall{.id = "call_1", .name = "f", .arguments = object(R"({"a": 1})")}}},
	    json::ChatToolMessage{.tool_call_id = "call_1", .content = "ok"},
	    json::ChatSystemMessage{.role = json::Role::Developer, .text = "late"},
	};
	auto const made = chat::chat_conversation({.messages = messages, .tools = {}, .effort = json::Effort::High});
	return made.turns.size() == 5 && made.options.effort == chat::Effort::High &&
	       std::get<chat::AssistantTurn>(made.turns[2]).calls.front().id == "call_1" &&
	       std::get<chat::ToolTurn>(made.turns[3]).call_id == "call_1" && std::get<chat::SystemTurn>(made.turns[4]).text == "late";
}

[[nodiscard]] auto tools_become_template_functions() -> bool {
	auto const function = json::Tool{.name = "f", .description = "d", .input = json::FunctionTool{.parameters = object(R"({"type":"object"})")}};
	auto const bare = json::Tool{.name = "b", .description = std::nullopt, .input = json::FunctionTool{.parameters = std::nullopt}};
	auto const free = json::Tool{.name = "g", .description = std::nullopt, .input = json::CustomTool{.grammar = std::nullopt}};
	auto const tools = std::array{function, free};
	auto const items = std::vector{user("q")};
	auto const made = chat::conversation({.instructions = std::nullopt, .items = items, .tools = tools, .effort = json::Effort::Low});
	return chat::definition(function) == R"({"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"}}})" &&
	       chat::definition(bare) == R"({"type":"function","function":{"name":"b"}})" &&
	       chat::definition(free) ==
	           R"({"type":"function","function":{"name":"g","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}})" &&
	       std::ranges::equal(made.tools, std::array{chat::definition(function), chat::definition(free)}) &&
	       made.options == chat::options_of(json::Effort::Low);
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	return t::run(argc, argv, "chat.conversation",
	              {
	                  t::test("items_fold_into_turns", [](t::Context& ctx) { ctx.expect(items_fold_into_turns(), "items fold into turns"); }),
	                  t::test("out_of_order_items_open_turns", [](t::Context& ctx) { ctx.expect(out_of_order_items_open_turns(), "out-of-order items open next turn"); }),
	                  t::test("system_and_no_user_turns_accepted", [](t::Context& ctx) { ctx.expect(system_and_no_user_turns_accepted(), "system anywhere and no-user chats accepted"); }),
	                  t::test("continuations_map_alike", [](t::Context& ctx) { ctx.expect(continuations_map_alike(), "continuations map items directly"); }),
	                  t::test("efforts_map_to_options", [](t::Context& ctx) { ctx.expect(efforts_map_to_options(), "efforts map to protocol options"); }),
	                  t::test("chat_messages_map_to_turns", [](t::Context& ctx) { ctx.expect(chat_messages_map_to_turns(), "chat messages map with call ids"); }),
	                  t::test("tools_become_template_functions", [](t::Context& ctx) { ctx.expect(tools_become_template_functions(), "tools map to protocol functions"); }),
	              });
}
