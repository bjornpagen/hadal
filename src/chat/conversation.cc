// SPDX-License-Identifier: AGPL-3.0-only
export module engine.chat:conversation;

import std;
import engine.core;
import engine.json;

/** Qwen4 protocol conversation representation and mappings from Responses and Chat Completions requests. */
namespace engine::chat {

export enum class Thinking : std::uint8_t { Enabled, Disabled };
export enum class Effort : std::uint8_t { Off, Low, High, XHigh };
export enum class PastThinking : std::uint8_t { Preserved, Dropped };

export struct Options {
	Effort effort;
	PastThinking past_thinking;
	[[nodiscard]] auto operator==(Options const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto thinking_of(Effort effort) -> Thinking {
	switch (effort) {
	case Effort::Off: return Thinking::Disabled;
	case Effort::Low:
	case Effort::High:
	case Effort::XHigh: return Thinking::Enabled;
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto thinking_of(Options options) -> Thinking { return thinking_of(options.effort); }

export struct SystemTurn { std::string text; [[nodiscard]] auto operator==(SystemTurn const&) const -> bool = default; };
export struct UserTurn { std::string text; [[nodiscard]] auto operator==(UserTurn const&) const -> bool = default; };
export struct CustomInput { std::string text; [[nodiscard]] auto operator==(CustomInput const&) const -> bool = default; };
export struct Call {
	std::optional<std::string> id;
	std::string name;
	std::variant<json::JsonText, CustomInput> arguments;
	[[nodiscard]] auto operator==(Call const&) const -> bool = default;
};
export struct AssistantTurn {
	std::string reasoning;
	std::string content;
	std::vector<Call> calls;
	[[nodiscard]] auto operator==(AssistantTurn const&) const -> bool = default;
};
export struct ToolTurn {
	std::optional<std::string> call_id;
	std::string content;
	[[nodiscard]] auto operator==(ToolTurn const&) const -> bool = default;
};

export using Turn = std::variant<SystemTurn, UserTurn, AssistantTurn, ToolTurn>;

export struct Conversation {
	std::vector<Turn> turns;
	std::vector<std::string> tools;
	Options options;
	[[nodiscard]] auto operator==(Conversation const&) const -> bool = default;
};

export struct Input {
	std::optional<std::string_view> instructions;
	std::span<json::InputItem const> items;
	std::span<json::Tool const> tools;
	json::Effort effort;
};

export [[nodiscard]] constexpr auto options_of(json::Effort effort) -> Options {
	auto const mapped = [&] {
		switch (effort) {
		case json::Effort::None: return Effort::Off;
		case json::Effort::Low: return Effort::Low;
		case json::Effort::High: return Effort::High;
		case json::Effort::XHigh: return Effort::XHigh;
		}
		std::unreachable();
	}();
	return {.effort = mapped, .past_thinking = PastThinking::Preserved};
}

/** Renders a Responses tool as a chat-format function; custom tools become a single-string `input` function. */
export [[nodiscard]] auto definition(json::Tool const& tool) -> std::string {
	return json::encode([&](auto& out) {
		json::write_object(out, [&]<class O>(json::Members<O>& element) {
			element.string("type", "function");
			element.object("function", [&](json::Members<O>& written) {
				written.string("name", tool.name);
				if (tool.description) {
					written.string("description", *tool.description);
				}
				core::match(
				    tool.input,
				    [&](json::CustomTool const&) {
					    written.object("parameters", [](json::Members<O>& schema) {
						    schema.string("type", "object");
						    schema.object("properties", [](json::Members<O>& props) {
							    props.object("input", [](json::Members<O>& input) { input.string("type", "string"); });
						    });
						    schema.array("required", [](json::Elements<O>& req) { req.string("input"); });
					    });
				    },
				    [&](json::FunctionTool const& fn) {
					    if (fn.parameters) {
						    written.json("parameters", *fn.parameters);
					    }
				    });
			});
		});
	});
}

[[nodiscard]] auto tool_definitions(std::span<json::Tool const> tools) -> std::vector<std::string> {
	return tools | std::views::transform([](json::Tool const& tool) { return definition(tool); }) |
	       std::ranges::to<std::vector<std::string>>();
}

enum class Stage : std::uint8_t { Reasoning, Content, Calls };

[[nodiscard]] auto map_items(std::vector<Turn> turns, std::span<json::InputItem const> items) -> std::vector<Turn> {
	auto stage = std::optional<Stage>{};
	auto const close = [&](Turn turn) {
		turns.push_back(std::move(turn));
		stage.reset();
	};
	auto const open_turn = [&] -> AssistantTurn& {
		if (!stage) {
			turns.emplace_back(AssistantTurn{});
		}
		return std::get<AssistantTurn>(turns.back());
	};
	auto const add_call = [&](Call call) {
		open_turn().calls.push_back(std::move(call));
		stage = Stage::Calls;
	};
	for (auto const& item : items) {
		core::match(
		    item,
		    [&](json::MessageItem const& m) {
			    switch (m.role) {
			    case json::Role::System:
			    case json::Role::Developer: close(SystemTurn{.text = m.text}); return;
			    case json::Role::User: close(UserTurn{.text = m.text}); return;
			    case json::Role::Assistant:
				    if (stage != Stage::Reasoning) {
					    stage.reset();
				    }
				    open_turn().content = m.text;
				    stage = Stage::Content;
				    return;
			    }
			    std::unreachable();
		    },
		    [&](json::ReasoningItem const& r) {
			    stage.reset();
			    open_turn().reasoning = r.text;
			    stage = Stage::Reasoning;
		    },
		    [&](json::FunctionCallItem const& c) { add_call(Call{.id = c.call_id, .name = c.name, .arguments = c.arguments}); },
		    [&](json::CustomCallItem const& c) { add_call(Call{.id = c.call_id, .name = c.name, .arguments = CustomInput{.text = c.input}}); },
		    [&](json::FunctionOutputItem const& o) { close(ToolTurn{.call_id = o.call_id, .content = o.output}); },
		    [&](json::CustomOutputItem const& o) { close(ToolTurn{.call_id = o.call_id, .content = o.output}); });
	}
	return turns;
}

export [[nodiscard]] auto conversation(Input const& input) -> Conversation {
	auto leading = std::vector<Turn>{};
	if (input.instructions) {
		leading.emplace_back(SystemTurn{.text = std::string{*input.instructions}});
	}
	return Conversation{.turns = map_items(std::move(leading), input.items), .tools = tool_definitions(input.tools), .options = options_of(input.effort)};
}

export [[nodiscard]] auto continuation(std::span<json::InputItem const> items) -> std::vector<Turn> { return map_items({}, items); }

export struct ChatInput {
	std::span<json::ChatMessage const> messages;
	std::span<json::Tool const> tools;
	json::Effort effort;
};

export [[nodiscard]] auto chat_conversation(ChatInput const& input) -> Conversation {
	auto turns = std::vector<Turn>{};
	turns.reserve(input.messages.size());
	for (auto const& message : input.messages) {
		core::match(
		    message,
		    [&](json::ChatSystemMessage const& m) { turns.emplace_back(SystemTurn{.text = m.text}); },
		    [&](json::ChatUserMessage const& m) { turns.emplace_back(UserTurn{.text = m.text}); },
		    [&](json::ChatAssistantMessage const& m) {
			    auto calls = std::vector<Call>{};
			    calls.reserve(m.tool_calls.size());
			    for (auto const& call : m.tool_calls) {
				    calls.push_back(Call{.id = call.id, .name = call.name, .arguments = call.arguments});
			    }
			    turns.emplace_back(AssistantTurn{.reasoning = m.reasoning, .content = m.content, .calls = std::move(calls)});
		    },
		    [&](json::ChatToolMessage const& m) { turns.emplace_back(ToolTurn{.call_id = m.tool_call_id, .content = m.content}); });
	}
	return Conversation{.turns = std::move(turns), .tools = tool_definitions(input.tools), .options = options_of(input.effort)};
}

}
