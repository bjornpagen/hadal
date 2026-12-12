// SPDX-License-Identifier: AGPL-3.0-only
export module engine.chat:render;

import std;
import engine.core;
import engine.json;
import engine.tokenizer;
import :dumps;
import :conversation;

namespace engine::chat {

export enum class RenderFault : std::uint8_t { NotUtf8 };

export struct [[nodiscard]] RenderError {
	std::variant<RenderFault, json::ReadError> cause;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return core::match(
		    cause,
		    [](json::ReadError const& error) { return error.retry(); },
		    [](RenderFault fault) {
			    switch (fault) {
			    case RenderFault::NotUtf8: return core::Retry::Permanent;
			    }
			    std::unreachable();
		    });
	}

	[[nodiscard]] auto operator==(RenderError const&) const -> bool = default;
};

/** Rendered prompt token ids and `<|im_start|>` offsets used as prefix-cache snapshot boundaries. */
export struct Prompt {
	std::vector<tokenizer::Id> ids;
	std::size_t first_turn;
	std::optional<std::size_t> last_query;
	std::size_t generation;
	[[nodiscard]] auto operator==(Prompt const&) const -> bool = default;
};

/** Continuation token ids appended after a stored response's `<|im_end|>`, ending with the generation prompt. */
export struct Continuation {
	std::vector<tokenizer::Id> ids;
	std::size_t generation;
	[[nodiscard]] auto operator==(Continuation const&) const -> bool = default;
};

inline constexpr std::string_view tools_prose_open =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
inline constexpr std::string_view tools_prose_mid = "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
inline constexpr std::string_view tools_example_body =
    "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

[[nodiscard]] constexpr auto reasoning_instructions(Effort effort) -> std::string_view {
	switch (effort) {
	case Effort::Off: return "Reasoning effort is set to off.";
	case Effort::Low: return "Reasoning effort is set to low.";
	case Effort::High: return "Reasoning effort is set to high.";
	case Effort::XHigh: return "Reasoning effort is set to xhigh.";
	}
	std::unreachable();
}

// Only explicit Added pieces carry control tokens. Adjacent text segments must never merge across template boundaries.
static_assert(std::ranges::none_of(tokenizer::added_tokens, [](auto const& added) {
	return tools_prose_open.contains(added.spelling) || tools_prose_mid.contains(added.spelling);
}));

class Pieces {
public:
	auto token(tokenizer::Added added) -> void {
		if (added == tokenizer::Added::im_start) { ++blocks_; }
		pieces_.emplace_back(added);
	}

	auto text(std::string_view value) -> void {
		if (!value.empty()) {
			pieces_.emplace_back(tokenizer::Text{.utf8 = value, .spelling = tokenizer::Spelling::Characters});
			pieces_.emplace_back(tokenizer::Boundary{});
		}
	}

	auto open(tokenizer::Added added, std::string_view tail) -> void {
		token(added);
		text(tail);
	}

	[[nodiscard]] auto blocks() const -> std::size_t { return blocks_; }
	[[nodiscard]] auto pieces() const -> std::span<tokenizer::Piece const> { return pieces_; }

private:
	std::vector<tokenizer::Piece> pieces_;
	std::size_t blocks_ = 0;
};

struct EncodedPrompt {
	std::vector<tokenizer::Id> ids;
	std::vector<std::size_t> starts;
	std::size_t generation_block;
};

[[nodiscard]] auto finalize_prompt(tokenizer::Tokenizer const& tokenizer, Pieces& out, Options options)
    -> core::Result<EncodedPrompt, RenderError> {
	auto const generation_block = out.blocks();
	out.open(tokenizer::Added::im_start, "assistant\n");
	out.token(tokenizer::Added::think);
	if (options.effort == Effort::Off) {
		out.token(tokenizer::Added::think_end);
	}
	auto ids = tokenizer.encode(out.pieces());
	if (!ids) {
		return std::unexpected(RenderError{.cause = RenderFault::NotUtf8});
	}
	auto starts = std::vector<std::size_t>{};
	for (auto const [offset, id] : std::views::enumerate(*ids)) {
		if (id == tokenizer::id(tokenizer::Added::im_start)) {
			starts.push_back(core::narrow<std::size_t>(offset));
		}
	}
	core::invariant(starts.size() == generation_block + 1);
	return EncodedPrompt{.ids = std::move(*ids), .starts = std::move(starts), .generation_block = generation_block};
}

auto emit_tools(Pieces& out, std::span<Turn const> turns, std::span<Call const> calls) -> void {
	auto const emit = [&](ToolTurn const& tool) {
		out.open(tokenizer::Added::im_start, "tool\n");
		out.text(tool.content);
		out.text("\n");
		out.open(tokenizer::Added::im_end, "\n");
	};
	// Duplicate call IDs resolve to the first matching call. One unresolved tool preserves the entire run in input order.
	auto order = std::vector<std::pair<std::size_t, std::size_t>>{};
	if (turns.size() > 1 && !calls.empty()) {
		order.reserve(turns.size());
		for (auto i = 0UZ; i < turns.size(); ++i) {
			auto const& id = std::get<ToolTurn>(turns[i]).call_id;
			if (!id) { break; }
			auto const found = std::ranges::find(calls, id, &Call::id);
			if (found == calls.end()) { break; }
			order.emplace_back(core::narrow<std::size_t>(found - calls.begin()), i);
		}
	}
	if (order.size() == turns.size()) {
		std::ranges::sort(order);
		for (auto const& [_, i] : order) { emit(std::get<ToolTurn>(turns[i])); }
	} else {
		for (auto const& turn : turns) { emit(std::get<ToolTurn>(turn)); }
	}
}

[[nodiscard]] auto last_user_index(std::span<Turn const> turns) -> std::optional<std::size_t> {
	for (auto index = turns.size(); index > 0; --index) {
		if (std::holds_alternative<UserTurn>(turns[index - 1])) {
			return index - 1;
		}
	}
	return std::nullopt;
}

/** Renders chats identically to Qwen4's `Qwen4ChatEncoder` (`encoding_qwen4.py`) into token ids. */
export class Renderer {
public:
	[[nodiscard]] static auto make() -> core::Result<Renderer, json::ReadError> {
		return json::Reader<json::fragment_bounds>::make().transform([](auto reader) { return Renderer{std::move(reader)}; });
	}

	[[nodiscard]] auto render(tokenizer::Tokenizer const& tokenizer, Conversation const& conversation) -> core::Result<Prompt, RenderError> {
		auto const turns = std::span<Turn const>{conversation.turns};
		auto const options = conversation.options;
		auto leading_systems = std::size_t{0};
		while (leading_systems < turns.size() && std::holds_alternative<SystemTurn>(turns[leading_systems])) {
			++leading_systems;
		}
		auto held = std::deque<std::string>{};
		auto out = Pieces{};
		out.open(tokenizer::Added::im_start, "system\n");
		out.text(reasoning_instructions(options.effort));
		if (!conversation.tools.empty()) {
			out.text("\n\n");
			out.text(tools_prose_open);
			for (auto const& def : conversation.tools) {
				auto const value = load(reader_, def);
				if (!value) { return std::unexpected(RenderError{.cause = value.error()}); }
				out.text(held.emplace_back(dumps(*value)));
				out.text("\n");
			}
			out.text(tools_prose_mid);
			out.open(tokenizer::Added::tool_call, "\n");
			out.text(tools_example_body);
			out.token(tokenizer::Added::tool_call_end);
		}
		out.open(tokenizer::Added::im_end, "\n");
		auto const base = out.blocks();
		auto const last_query = last_user_index(turns);
		if (auto const appended = append_turns(out, held, turns, options, last_query); !appended) {
			return std::unexpected(appended.error());
		}
		return finalize_prompt(tokenizer, out, options).transform([&](EncodedPrompt encoded) {
			return Prompt{
			    .ids = std::move(encoded.ids),
			    .first_turn = encoded.starts.at(base + leading_systems),
			    .last_query = last_query ? std::optional{encoded.starts.at(base + *last_query)} : std::nullopt,
			    .generation = encoded.starts.at(encoded.generation_block),
			};
		});
	}

	[[nodiscard]] auto continuation(tokenizer::Tokenizer const& tokenizer, std::span<Turn const> turns, Options options)
	    -> core::Result<Continuation, RenderError> {
		auto held = std::deque<std::string>{};
		auto out = Pieces{};
		// Assistant turns end with `<|im_end|>` followed by a standalone `\n` segment; stored tokens end at `<|im_end|>`.
		out.text("\n");
		if (auto const appended = append_turns(out, held, turns, options, last_user_index(turns)); !appended) {
			return std::unexpected(appended.error());
		}
		return finalize_prompt(tokenizer, out, options).transform([](EncodedPrompt encoded) {
			return Continuation{.ids = std::move(encoded.ids), .generation = encoded.starts.back()};
		});
	}

private:
	explicit Renderer(json::Reader<json::fragment_bounds> reader) : reader_{std::move(reader)} {}

	[[nodiscard]] auto call_body(std::deque<std::string>& held, Call const& call) -> core::Result<std::string_view, json::ReadError> {
		auto& body = held.emplace_back();
		body.append("<function=").append(call.name).append(">\n");
		if (auto const custom = core::alternative<CustomInput>(call.arguments)) {
			body.append("<parameter=input>\n").append(custom->text).append("\n</parameter>\n</function>\n");
			return std::string_view{body};
		}
		auto const loaded = load(reader_, std::get<json::JsonText>(call.arguments).text());
		if (!loaded) {
			return std::unexpected(loaded.error());
		}
		core::invariant(std::holds_alternative<json::DomObject>(loaded->held));
		for (auto const& member : std::get<json::DomObject>(loaded->held).members) {
			body.append("<parameter=").append(member.name).append(">\n");
			if (auto const string = core::alternative<std::string>(member.value.held)) {
				body.append(*string);
			} else {
				dump(body, member.value);
			}
			body.append("\n</parameter>\n");
		}
		body.append("</function>\n");
		return std::string_view{body};
	}

	[[nodiscard]] auto append_turns(Pieces& out, std::deque<std::string>& held, std::span<Turn const> turns, Options options,
	                                std::optional<std::size_t> last_query) -> core::Result<void, RenderError> {
		auto calls = std::span<Call const>{};
		auto const emit_simple = [&out](std::string_view role, std::string_view text) -> core::Result<void, RenderError> {
			out.open(tokenizer::Added::im_start, role);
			out.text(text);
			out.open(tokenizer::Added::im_end, "\n");
			return {};
		};
		for (auto index = 0UZ; index < turns.size(); ++index) {
			auto const ok = core::match(
			    turns[index],
			    [&](SystemTurn const& s) { return emit_simple("system\n", s.text); },
			    [&](UserTurn const& u) { return emit_simple("user\n", u.text); },
			    [&](AssistantTurn const& a) -> core::Result<void, RenderError> {
				    calls = a.calls;
				    out.open(tokenizer::Added::im_start, "assistant\n");
				    auto const keep = options.past_thinking == PastThinking::Preserved || !last_query || index > *last_query;
				    out.token(tokenizer::Added::think);
				    out.text(keep ? strip(a.reasoning) : std::string_view{});
				    out.token(tokenizer::Added::think_end);
				    out.text(strip(a.content));
				    for (auto const& call : a.calls) {
					    auto const body = call_body(held, call);
					    if (!body) {
						    return std::unexpected(RenderError{.cause = body.error()});
					    }
					    out.open(tokenizer::Added::tool_call, "\n");
					    out.text(*body);
					    out.token(tokenizer::Added::tool_call_end);
				    }
				    out.token(tokenizer::Added::im_end);
				    out.text("\n");
				    return {};
			    },
			    [&](ToolTurn const&) -> core::Result<void, RenderError> {
				    auto const first = index;
				    while (index + 1 < turns.size() && std::holds_alternative<ToolTurn>(turns[index + 1])) { ++index; }
				    emit_tools(out, turns.subspan(first, index - first + 1), calls);
				    return {};
			    });
			if (!ok) {
				return std::unexpected(ok.error());
			}
		}
		return {};
	}

	json::Reader<json::fragment_bounds> reader_;
};

}
