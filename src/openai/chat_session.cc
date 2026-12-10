// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:chat_session;

import std;
import engine.core;
import engine.http;
import engine.json;
import engine.sched;
import :boundary;
import :error;
import :stream;
import :validate;

/**
 * One live `POST /v1/chat/completions` exchange: accumulates whole `chat.completion` responses or streams SSE
 * `chat.completion.chunk` events (with `reasoning_content`, live `tool_calls` deltas, optional usage chunk, and
 * `[DONE]`), while enforcing stop sequences and bounded streaming backlogs.
 */
namespace engine::openai {

struct ChatRolePiece {};

struct ChatReasoningPiece {
	std::string text;
};

struct ChatContentPiece {
	std::string text;
};

struct ChatCallStartPiece {
	std::uint32_t index;
	std::string id;
	std::string name;
};

struct ChatCallArgsPiece {
	std::uint32_t index;
	std::string text;
};

struct ChatFinishPiece {
	json::FinishReason reason;
};

struct ChatUsagePiece {
	json::Usage usage;
};

struct ChatErrorPiece {
	ApiError error;
};

struct ChatDonePiece {};

using ChatPiece = std::variant<ChatRolePiece, ChatReasoningPiece, ChatContentPiece, ChatCallStartPiece, ChatCallArgsPiece, ChatFinishPiece,
                               ChatUsagePiece, ChatErrorPiece, ChatDonePiece>;

/**
 * Fixed storage cost charged per queued Chat Completions stream piece beyond its dynamic text payload.
 * @limitKind derived
 * @owner src/openai/chat_session.cc
 * @unit bytes
 * @scope per-element overhead in `ChatBacklog::bytes()`
 * @derivation `sizeof(ChatPiece)`
 * @from src/openai/chat_session.cc engine::openai::ChatPiece
 */
constexpr std::size_t chat_piece_cost = sizeof(ChatPiece);

class ChatBacklog {
public:
	[[nodiscard]] auto empty() const -> bool {
		return pieces_.empty();
	}

	[[nodiscard]] auto bytes() const -> std::size_t {
		return bytes_;
	}

	[[nodiscard]] auto closed() const -> bool {
		return !pieces_.empty() && std::holds_alternative<ChatDonePiece>(pieces_.back());
	}

	auto push(ChatPiece piece) -> void {
		core::invariant(!closed());
		if (auto const reasoning = core::alternative<ChatReasoningPiece>(piece); reasoning && !pieces_.empty()) {
			if (auto const last = core::alternative<ChatReasoningPiece>(pieces_.back())) {
				last->text += reasoning->text;
				bytes_ += reasoning->text.size();
				return;
			}
		} else if (auto const content = core::alternative<ChatContentPiece>(piece); content && !pieces_.empty()) {
			if (auto const last = core::alternative<ChatContentPiece>(pieces_.back())) {
				last->text += content->text;
				bytes_ += content->text.size();
				return;
			}
		} else if (auto const args = core::alternative<ChatCallArgsPiece>(piece); args && !pieces_.empty()) {
			if (auto const last = core::alternative<ChatCallArgsPiece>(pieces_.back()); last && last->index == args->index) {
				last->text += args->text;
				bytes_ += args->text.size();
				return;
			}
		}
		auto const text_size = std::visit(
		    [](auto const& item) -> std::size_t {
			    if constexpr (requires { item.text; }) {
				    return item.text.size();
			    }
			    return 0;
		    },
		    piece);
		bytes_ += chat_piece_cost + text_size;
		pieces_.push_back(std::move(piece));
	}

	auto clear() -> void {
		pieces_.clear();
		bytes_ = 0;
	}

	[[nodiscard]] auto front() const -> ChatPiece const& {
		return pieces_.front();
	}

	auto advance(std::size_t count) -> void {
		auto& item = pieces_.front();
		auto const trim = [&](std::string& text) -> bool {
			if (count < text.size()) {
				text.erase(0, count);
				bytes_ -= count;
				return true;
			}
			bytes_ -= chat_piece_cost + text.size();
			return false;
		};
		if (auto const reasoning = core::alternative<ChatReasoningPiece>(item); reasoning && trim(reasoning->text)) {
			return;
		}
		if (auto const content = core::alternative<ChatContentPiece>(item); content && trim(content->text)) {
			return;
		}
		if (auto const args = core::alternative<ChatCallArgsPiece>(item); args && trim(args->text)) {
			return;
		}
		if (!std::holds_alternative<ChatReasoningPiece>(item) && !std::holds_alternative<ChatContentPiece>(item) &&
		    !std::holds_alternative<ChatCallArgsPiece>(item)) {
			bytes_ -= chat_piece_cost;
		}
		pieces_.pop_front();
	}

private:
	std::deque<ChatPiece> pieces_;
	std::size_t bytes_ = 0;
};

struct ChatRendered {
	std::string data;
	std::size_t taken;
};

[[nodiscard]] auto encode_chunk_fitting(json::ChatCompletionChunk const& chunk) -> std::optional<std::string> {
	auto const size = json::measure(chunk);
	if (size > http::max_event_bytes) {
		return std::nullopt;
	}
	auto buffer = json::Buffer{size};
	auto const appended = json::append(buffer, chunk);
	core::invariant(appended.has_value());
	return std::move(buffer).take();
}

struct RenderChatPiece {
	std::string_view id;
	std::int64_t created;

	[[nodiscard]] auto chunk(json::ChatChunkDelta delta) const -> std::optional<ChatRendered> {
		auto const payload = json::ChatCompletionChunk{.id = id, .created = created, .model = model_id, .delta = delta};
		return encode_chunk_fitting(payload).transform([](std::string data) {
			return ChatRendered{.data = std::move(data), .taken = 0};
		});
	}

	template<class MakeDelta>
	[[nodiscard]] auto split_text(std::string_view text, MakeDelta const& make_delta) const -> ChatRendered {
		if (auto data = encode_chunk_fitting(
		        json::ChatCompletionChunk{.id = id, .created = created, .model = model_id, .delta = make_delta(text)})) {
			return ChatRendered{.data = *std::move(data), .taken = text.size()};
		}
		auto const taken = character_prefix(text, delta_room);
		auto data = encode_chunk_fitting(
		    json::ChatCompletionChunk{.id = id, .created = created, .model = model_id, .delta = make_delta(text.substr(0, taken))});
		core::invariant(data.has_value() && taken > 0);
		return ChatRendered{.data = std::move(data).value(), .taken = taken};
	}

	[[nodiscard]] auto operator()(ChatRolePiece const& /*piece*/) const -> std::optional<ChatRendered> {
		return chunk(json::ChatRoleDelta{});
	}

	[[nodiscard]] auto operator()(ChatReasoningPiece const& piece) const -> std::optional<ChatRendered> {
		return split_text(piece.text, [](std::string_view text) {
			return json::ChatChunkDelta{json::ChatReasoningDelta{.text = text}};
		});
	}

	[[nodiscard]] auto operator()(ChatContentPiece const& piece) const -> std::optional<ChatRendered> {
		return split_text(piece.text, [](std::string_view text) {
			return json::ChatChunkDelta{json::ChatContentDelta{.text = text}};
		});
	}

	[[nodiscard]] auto operator()(ChatCallStartPiece const& piece) const -> std::optional<ChatRendered> {
		return chunk(json::ChatToolCallStartDelta{.index = piece.index, .id = piece.id, .name = piece.name});
	}

	[[nodiscard]] auto operator()(ChatCallArgsPiece const& piece) const -> std::optional<ChatRendered> {
		return split_text(piece.text, [index = piece.index](std::string_view text) {
			return json::ChatChunkDelta{json::ChatToolCallArgumentsDelta{.index = index, .arguments = text}};
		});
	}

	[[nodiscard]] auto operator()(ChatFinishPiece const& piece) const -> std::optional<ChatRendered> {
		return chunk(json::ChatFinishDelta{.finish_reason = piece.reason});
	}

	[[nodiscard]] auto operator()(ChatUsagePiece const& piece) const -> std::optional<ChatRendered> {
		return chunk(json::ChatUsageDelta{.usage = piece.usage});
	}

	[[nodiscard]] auto operator()(ChatErrorPiece const& piece) const -> std::optional<ChatRendered> {
		return ChatRendered{.data = error_body(piece.error), .taken = 0};
	}

	[[nodiscard]] auto operator()(ChatDonePiece const& /*piece*/) const -> std::optional<ChatRendered> {
		return ChatRendered{.data = std::string{json::chat_stream_done}, .taken = 0};
	}
};

struct ChatWaiting {
	json::Delivery delivery;
};

struct ChatGathering {};

struct ChatStreaming {
	ChatBacklog backlog;
	Flowing flowing;
};

using ChatPhase = std::variant<ChatWaiting, ChatGathering, ChatStreaming>;

enum class StopState : std::uint8_t {
	Open,
	Matched,
};

/** One live `POST /v1/chat/completions` exchange owned by `BasicService`. */
struct ChatSession {
	std::string id;
	std::int64_t created;
	std::optional<std::int64_t> max_tokens;
	json::IncludeUsage include_usage;
	std::vector<std::string> stop;
	std::string reasoning;
	std::string content;
	std::string stop_buffer;
	StopState stop_state = StopState::Open;
	std::vector<json::ChatCompletionToolCall> calls;
	std::size_t text_bytes = 0;
	ChatPhase phase;

	[[nodiscard]] static auto from(AdmittedChat admitted) -> ChatSession {
		return ChatSession{
		    .id = std::move(admitted.completion_id),
		    .created = admitted.created,
		    .max_tokens = admitted.max_tokens,
		    .include_usage = admitted.include_usage,
		    .stop = std::move(admitted.stop),
		    .reasoning = {},
		    .content = {},
		    .stop_buffer = {},
		    .stop_state = StopState::Open,
		    .calls = {},
		    .text_bytes = 0,
		    .phase = ChatWaiting{.delivery = admitted.delivery},
		};
	}

	/** Processes incoming content through configured stop sequences, returning text safe to emit now. */
	[[nodiscard]] auto filter_content(std::string_view piece) -> std::string {
		if (stop.empty()) {
			return std::string{piece};
		}
		stop_buffer.append(piece);
		auto earliest = std::string_view::npos;
		for (auto const& seq : stop) {
			if (auto const at = stop_buffer.find(seq); at != std::string::npos) {
				earliest = std::min(earliest, at);
			}
		}
		if (earliest != std::string_view::npos) {
			auto emitted = stop_buffer.substr(0, earliest);
			stop_buffer.clear();
			stop_state = StopState::Matched;
			return emitted;
		}
		auto max_len = std::size_t{0};
		for (auto const& seq : stop) {
			max_len = std::max(max_len, seq.size());
		}
		auto const hold = max_len > 1 ? max_len - 1 : std::size_t{0};
		if (stop_buffer.size() <= hold) {
			return {};
		}
		auto const cut = character_prefix(stop_buffer, stop_buffer.size() - hold);
		auto emitted = stop_buffer.substr(0, cut);
		stop_buffer.erase(0, cut);
		return emitted;
	}

	/** Builds the final whole `json::ChatCompletion` object. */
	[[nodiscard]] auto build_completion(json::FinishReason reason, json::Usage usage) const -> json::ChatCompletion {
		auto out_content = content.empty() && !calls.empty() ? std::optional<std::string>{} : std::optional<std::string>{content};
		auto out_reasoning = reasoning.empty() ? std::optional<std::string>{} : std::optional<std::string>{reasoning};
		return json::ChatCompletion{
		    .id = id,
		    .created = created,
		    .model = std::string{model_id},
		    .reasoning_content = std::move(out_reasoning),
		    .content = std::move(out_content),
		    .tool_calls = calls,
		    .finish_reason = reason,
		    .usage = usage,
		};
	}
};

/** Sends queued chat SSE chunks until idle, blocked, outgrown, ended, or gone. */
template<http::BodyBounds B>
[[nodiscard]] auto pump_chat(ChatSession& session, http::Port<B>& port, http::Exchange exchange) -> Pumped {
	auto& stream = std::get<ChatStreaming>(session.phase);
	if (stream.flowing == Flowing::Blocked) {
		return Pumped::Blocked;
	}
	while (!stream.backlog.empty()) {
		auto const& piece = stream.backlog.front();
		auto const last = std::holds_alternative<ChatDonePiece>(piece);
		auto rendered = std::visit(RenderChatPiece{.id = session.id, .created = session.created}, piece);
		if (!rendered) {
			stream.backlog.clear();
			stream.backlog.push(ChatErrorPiece{.error = ApiError{.code = Code::ResponseTooLarge,
			                                                     .message = "the response grew past what one event may carry",
			                                                     .param = std::nullopt}});
			stream.backlog.push(ChatDonePiece{});
			return Pumped::Outgrown;
		}
		switch (port.send(exchange, http::Event{.data = std::move(rendered->data)})) {
		case http::Flow::Full:
			stream.flowing = Flowing::Blocked;
			return Pumped::Blocked;
		case http::Flow::Gone:
			return Pumped::Gone;
		case http::Flow::Accepted:
			break;
		}
		stream.backlog.advance(rendered->taken);
		if (last) {
			return port.finish(exchange) == http::Delivery::Accepted ? Pumped::Ended : Pumped::Gone;
		}
	}
	return Pumped::Idle;
}

}
