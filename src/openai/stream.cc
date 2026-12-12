// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:stream;

import std;
import engine.core;
import engine.http;
import engine.json;
import :boundary;
import :error;
import :assembly;
import :validate;

namespace engine::openai {

[[nodiscard]] auto event_too_large() -> ApiError {
	return ApiError{.code = Code::ResponseTooLarge, .message = "the response grew past what one event may carry", .param = std::nullopt};
}

export enum class Flowing : std::uint8_t { Moving, Blocked };
enum class Pumped : std::uint8_t { Idle, Blocked, Outgrown, Ended, Gone };
enum class StopState : std::uint8_t { Open, Matched };

[[nodiscard]] auto logprob_cost(std::span<json::TokenLogprob const> items) -> std::size_t {
	auto total = std::size_t{0};
	for (auto const& item : items) {
		total += sizeof(json::TokenLogprob) + item.token.size() + item.bytes.size();
		for (auto const& top : item.top_logprobs) { total += sizeof(json::TopLogprob) + top.token.size() + top.bytes.size(); }
	}
	return total;
}

template<class Measure, class Append>
[[nodiscard]] auto encode_fitting(Measure&& measure, Append&& append) -> std::optional<std::string> {
	auto const size = std::forward<Measure>(measure)();
	if (size > http::max_event_bytes) { return std::nullopt; }
	auto buffer = json::Buffer{size};
	core::invariant(std::forward<Append>(append)(buffer).has_value());
	return std::move(buffer).take();
}

/** Adjacent deltas can share one event while the peer is blocked. */
template<class Wire>
class CoalescingBacklog {
public:
	using Piece = Wire::Piece;
	static constexpr std::size_t piece_cost = sizeof(Piece);

	[[nodiscard]] auto empty() const -> bool { return head_ == pieces_.size(); }
	[[nodiscard]] auto bytes() const -> std::size_t { return bytes_; }
	[[nodiscard]] auto closed() const -> bool { return !empty() && Wire::is_terminal(pieces_.back()); }
	[[nodiscard]] auto front() const -> Piece const& { return pieces_[head_]; }

	auto push(Piece piece) -> void {
		core::invariant(!closed());
		bytes_ += payload_bytes(piece);
		if (!empty() && try_coalesce(pieces_.back(), piece)) { return; }
		bytes_ += piece_cost;
		pieces_.push_back(std::move(piece));
	}

	auto clear() -> void { pieces_.clear(); head_ = 0; bytes_ = 0; }

	// A final stop-prefix flush can exceed one event after escaping. Only deltas are divisible.
	[[nodiscard]] auto split_front() -> bool {
		auto prefix = std::visit([](auto& item) -> std::optional<Piece> {
			if constexpr (requires { item.text; }) {
				auto cut = item.text.size() / 2;
				while (cut > 0 && (std::bit_cast<std::uint8_t>(item.text[cut]) & 0xc0U) == 0x80U) { --cut; }
				if (cut == 0) { return std::nullopt; }
				if constexpr (requires { item.take_prefix(cut, StopState::Open); }) {
					auto part = item.take_prefix(cut, StopState::Open);
					if (part.text.empty()) { return std::nullopt; }
					return part;
				} else {
					auto part = item;
					part.text.resize(cut);
					item.text.erase(0, cut);
					return part;
				}
			}
			return std::nullopt;
		}, pieces_[head_]);
		if (!prefix) { return false; }
		bytes_ += piece_cost;
		pieces_.insert(pieces_.begin() + core::narrow<std::ptrdiff_t>(head_), *std::move(prefix));
		return true;
	}

	auto pop() -> void {
		bytes_ -= piece_cost + payload_bytes(front());
		if (++head_ == pieces_.size()) { pieces_.clear(); head_ = 0; }
		else if (head_ >= 64 && head_ * 2 >= pieces_.size()) { pieces_.erase(pieces_.begin(), pieces_.begin() + core::narrow<std::ptrdiff_t>(head_)); head_ = 0; }
	}

private:
	[[nodiscard]] static auto payload_bytes(Piece const& piece) -> std::size_t {
		return std::visit([](auto const& item) -> std::size_t {
			if constexpr (requires { item.payload_bytes(); }) { return item.payload_bytes(); }
			else if constexpr (requires { item.text; }) { return item.text.size(); }
			else { return 0; }
		}, piece);
	}

	[[nodiscard]] static auto try_coalesce(Piece& back, Piece& incoming) -> bool {
		if (back.index() != incoming.index()) { return false; }
		return std::visit(
		    [&](auto& dst) -> bool {
			    using T = std::remove_cvref_t<decltype(dst)>;
			    if constexpr (requires { dst.text; }) {
				    auto const& src = std::get<T>(incoming);
				    if constexpr (requires { dst.index; }) { if (dst.index != src.index) { return false; } }
				    if constexpr (requires { dst.append(std::get<T>(std::move(incoming))); }) { dst.append(std::get<T>(std::move(incoming))); }
				    else { dst.text += src.text; }
				    return true;
			    }
			    return false;
		    },
		    back);
	}

	// Offset vector avoids per-stream 4 KiB deque blocks and Clang 23 cross-module `__deque_iterator` CodeGen ICEs.
	std::vector<Piece> pieces_;
	std::size_t head_ = 0;
	std::size_t bytes_ = 0;
};

/** Unified SSE stream session over `Wire`: backlog, backpressure flow control, sequence counter, and send loop. */
template<class Wire>
class StreamSession {
public:
	using Piece = Wire::Piece;

	auto push(Piece piece) -> void { backlog_.push(std::move(piece)); }
	auto clear() -> void { backlog_.clear(); }
	auto resume() -> void { flowing_ = Flowing::Moving; }
	[[nodiscard]] auto backlog_bytes() const -> std::size_t { return backlog_.bytes(); }

	template<http::BodyBounds B>
	[[nodiscard]] auto pump(Wire const& wire, http::Port<B>& port, http::Exchange exchange) -> Pumped {
		if (flowing_ == Flowing::Blocked) { return Pumped::Blocked; }
		while (!backlog_.empty()) {
			auto const& piece = backlog_.front();
			auto const last = Wire::is_terminal(piece);
			auto rendered = wire.render(piece, sequence_);
			if (!rendered) {
				if (backlog_.split_front()) { continue; }
				backlog_.clear();
				Wire::push_outgrown(backlog_);
				return Pumped::Outgrown;
			}
			switch (port.send(exchange, *rendered)) {
			case http::Flow::Full: flowing_ = Flowing::Blocked; return Pumped::Blocked;
			case http::Flow::Gone: return Pumped::Gone;
			case http::Flow::Accepted: break;
			}
			++sequence_;
			backlog_.pop();
			if (last) {
				return port.finish(exchange) == http::Delivery::Accepted ? Pumped::Ended : Pumped::Gone;
			}
		}
		return Pumped::Idle;
	}

private:
	CoalescingBacklog<Wire> backlog_;
	std::uint64_t sequence_ = 0;
	Flowing flowing_ = Flowing::Moving;
};

struct Written { std::uint64_t sequence; std::string_view event; std::string data; };
struct Terminal {};
struct Fault { ApiError error; };
struct Failing { std::string reason; };
using ResponsePiece = std::variant<Written, Added, PartOpened, Delta, TextClosed, PartClosed, Done, Terminal, Fault, Failing>;

constexpr auto stream_event_names = std::array<std::pair<std::string_view, std::string_view>, 4>{{
    {"response.output_text.delta", "response.output_text.done"},
    {"response.reasoning_text.delta", "response.reasoning_text.done"},
    {"response.function_call_arguments.delta", "response.function_call_arguments.done"},
    {"response.custom_tool_call_input.delta", "response.custom_tool_call_input.done"},
}};

[[nodiscard]] constexpr auto part_of(json::Stream s) -> json::PartKind {
	return s == json::Stream::ReasoningText ? json::PartKind::ReasoningText : json::PartKind::OutputText;
}

[[nodiscard]] auto written(json::StreamEvent const& event, std::uint64_t sequence) -> std::optional<std::string> {
	return encode_fitting([&] { return json::measure(event, sequence); }, [&](json::Buffer& b) { return json::append(b, event, sequence); });
}

[[nodiscard]] auto opening(Assembly const& assembly) -> std::optional<std::array<Written, 2>> {
	auto const& response = assembly.response();
	core::invariant(response.output.empty() && response.status == json::ResponseStatus::InProgress);
	auto created = written(json::ResponseEvent{.lifecycle = json::Lifecycle::Created, .response = response}, 0);
	auto progressing = written(json::ResponseEvent{.lifecycle = json::Lifecycle::InProgress, .response = response}, 1);
	if (!created || !progressing) { return std::nullopt; }
	return std::array{Written{.sequence = 0, .event = "response.created", .data = *std::move(created)},
	                  Written{.sequence = 1, .event = "response.in_progress", .data = *std::move(progressing)}};
}

/** OpenAI Responses API SSE codec: frames every event with `event: <type>\ndata: <json>\n\n`. */
struct ResponsesWire {
	using Piece = ResponsePiece;
	Assembly const& assembly;

	[[nodiscard]] static auto is_terminal(Piece const& piece) -> bool {
		return std::holds_alternative<Terminal>(piece) || std::holds_alternative<Fault>(piece) || std::holds_alternative<Failing>(piece);
	}
	static auto push_outgrown(CoalescingBacklog<ResponsesWire>& backlog) -> void { backlog.push(Fault{.error = event_too_large()}); }

	[[nodiscard]] auto render(Piece const& piece, std::uint64_t sequence) const -> std::optional<http::Event> {
		auto const whole = [sequence](std::string_view name, json::StreamEvent const& event) -> std::optional<http::Event> {
			return written(event, sequence).transform([name](std::string data) {
				return http::Event{.data = std::move(data), .event = std::string{name}};
			});
		};
		return core::match(
		    piece,
		    [sequence](Written const& w) -> std::optional<http::Event> {
			    core::invariant(w.sequence == sequence);
			    return http::Event{.data = w.data, .event = std::string{w.event}};
		    },
		    [&](Added const& p) { return whole("response.output_item.added", json::ItemAdded{.output_index = p.index, .item = assembly.item(p.index)}); },
		    [&](PartOpened const& p) {
			    auto const [s, id] = assembly.facts(p.index);
			    return whole("response.content_part.added", json::PartAdded{.item_id = id, .output_index = p.index, .kind = part_of(s)});
		    },
		    [&](Delta const& p) {
			    auto const [s, id] = assembly.facts(p.index);
			    return whole(stream_event_names[std::to_underlying(s)].first,
			                 json::TextDelta{.stream = s, .item_id = id, .output_index = p.index, .delta = p.text});
		    },
		    [&](TextClosed const& p) {
			    auto const [s, id] = assembly.facts(p.index);
			    return whole(stream_event_names[std::to_underlying(s)].second,
			                 json::TextDone{.stream = s, .item_id = id, .output_index = p.index, .text = assembly.text_of(p.index)});
		    },
		    [&](PartClosed const& p) {
			    auto const [s, id] = assembly.facts(p.index);
			    return whole("response.content_part.done",
			                 json::PartDone{.item_id = id, .output_index = p.index, .kind = part_of(s), .text = assembly.text_of(p.index)});
		    },
		    [&](Done const& p) { return whole("response.output_item.done", json::ItemDone{.output_index = p.index, .item = assembly.item(p.index)}); },
		    [&](Terminal const&) {
			    auto const& resp = assembly.response();
			    auto const ok = resp.status == json::ResponseStatus::Completed;
			    return whole(ok ? "response.completed" : "response.incomplete",
			                 json::ResponseEvent{.lifecycle = ok ? json::Lifecycle::Completed : json::Lifecycle::Incomplete, .response = resp});
		    },
		    [sequence](Fault const& f) -> std::optional<http::Event> {
			    auto const param = f.error.param ? std::optional<std::string_view>{*f.error.param} : std::nullopt;
			    auto data = written(json::ErrorEvent{.code = spelling(f.error.code), .message = f.error.message, .param = param}, sequence);
			    core::invariant(data.has_value());
			    return http::Event{.data = std::move(data).value(), .event = std::string{"error"}};
		    },
		    [&](Failing const& f) {
			    return whole("response.failed",
			                 json::FailedEvent{.response = assembly.response(), .failure = {.code = spelling(Code::ServerError), .message = f.reason}});
		    });
	}
};

using ResponseStream = StreamSession<ResponsesWire>;

struct ChatRolePiece {};
struct ChatReasoningPiece { std::string text; };
struct ChatContentPiece {
	std::string text;
	std::vector<json::TokenLogprob> logprobs;

	[[nodiscard]] auto payload_bytes() const -> std::size_t { return text.size() + logprob_cost(logprobs); }

	auto append(ChatContentPiece piece) -> void {
		text.append(piece.text);
		logprobs.append_range(std::move(piece.logprobs) | std::views::as_rvalue);
	}

	// A token may end inside a code point and its display label may be a replacement character.
	// Only a confirmed stop can expose part of a token, whose score then belongs to the discarded tail.
	[[nodiscard]] auto take_prefix(std::size_t end, StopState state) -> ChatContentPiece {
		if (end == text.size()) { return std::exchange(*this, {}); }
		auto count = 0UZ, cut = 0UZ;
		auto remaining = std::string_view{text}.substr(0, end);
		for (auto const [index, score] : std::views::enumerate(logprobs)) {
			auto const raw = score.bytes | std::views::transform([](std::uint8_t b) { return std::bit_cast<char>(b); });
			// Split UTF-8 retains the original bytes. A malformed token can instead be displayed as U+FFFD.
			if (!score.bytes.empty() && std::ranges::starts_with(remaining, raw)) { remaining.remove_prefix(score.bytes.size()); }
			else if (!score.token.empty() && remaining.starts_with(score.token)) { remaining.remove_prefix(score.token.size()); }
			else { break; }
			auto const bytes = end - remaining.size();
			if ((std::bit_cast<std::uint8_t>(text[bytes]) & 0xc0U) != 0x80U) {
				count = core::narrow<std::size_t>(index) + 1;
				cut = bytes;
			}
		}
		if (state == StopState::Open && !logprobs.empty()) { end = cut; }
		auto prefix = ChatContentPiece{.text = text.substr(0, end), .logprobs = {}};
		prefix.logprobs.append_range(std::span{logprobs}.first(count) | std::views::as_rvalue);
		text.erase(0, end);
		logprobs.erase(logprobs.begin(), logprobs.begin() + core::narrow<std::ptrdiff_t>(count));
		return prefix;
	}
};

struct ChatCallStartPiece { std::uint32_t index; std::string id; std::string name; };
struct ChatCallArgsPiece { std::uint32_t index; std::string text; };
struct ChatFinishPiece { json::FinishReason reason; };
struct ChatUsagePiece { json::Usage usage; };
struct ChatErrorPiece { ApiError error; };
struct ChatDonePiece {};
using ChatPiece = std::variant<ChatRolePiece, ChatReasoningPiece, ChatContentPiece, ChatCallStartPiece, ChatCallArgsPiece, ChatFinishPiece,
                               ChatUsagePiece, ChatErrorPiece, ChatDonePiece>;

[[nodiscard]] auto encode_chunk(json::ChatCompletionChunk const& chunk) -> std::optional<std::string> {
	return encode_fitting([&] { return json::measure(chunk); }, [&](json::Buffer& b) { return json::append(b, chunk); });
}

/** OpenAI Chat Completions SSE codec: unnamed `data: <json>\n\n` chunks terminated by `data: [DONE]\n\n`. */
struct ChatWire {
	using Piece = ChatPiece;
	std::string_view id;
	std::int64_t created;
	json::Logprobs logprobs = json::Logprobs::Off;

	[[nodiscard]] static auto is_terminal(Piece const& piece) -> bool { return std::holds_alternative<ChatDonePiece>(piece); }
	static auto push_outgrown(CoalescingBacklog<ChatWire>& backlog) -> void {
		backlog.push(ChatErrorPiece{.error = event_too_large()});
		backlog.push(ChatDonePiece{});
	}

	[[nodiscard]] auto render(Piece const& piece, std::uint64_t /*sequence*/) const -> std::optional<http::Event> {
		auto const chunk = [&](json::ChatChunkDelta delta, std::optional<std::span<json::TokenLogprob const>> scores) {
			return encode_chunk({.id = id, .created = created, .model = model_id, .delta = delta, .logprobs = scores})
			    .transform([](std::string data) { return http::Event{.data = std::move(data), .event = std::nullopt}; });
		};
		return core::match(
		    piece,
		    [&](ChatRolePiece const&) { return chunk(json::ChatRoleDelta{}, std::nullopt); },
		    [&](ChatReasoningPiece const& p) { return chunk(json::ChatReasoningDelta{.text = p.text}, std::nullopt); },
		    [&](ChatContentPiece const& p) {
			    auto const scores = logprobs == json::Logprobs::On ? std::optional{std::span{p.logprobs}} : std::nullopt;
			    return chunk(json::ChatContentDelta{.text = p.text}, scores);
		    },
		    [&](ChatCallStartPiece const& p) {
			    return chunk(json::ChatToolCallStartDelta{.index = p.index, .id = p.id, .name = p.name}, std::nullopt);
		    },
		    [&](ChatCallArgsPiece const& p) { return chunk(json::ChatToolCallArgumentsDelta{.index = p.index, .arguments = p.text}, std::nullopt); },
		    [&](ChatFinishPiece const& p) { return chunk(json::ChatFinishDelta{.finish_reason = p.reason}, std::nullopt); },
		    [&](ChatUsagePiece const& p) { return chunk(json::ChatUsageDelta{.usage = p.usage}, std::nullopt); },
		    [](ChatErrorPiece const& p) -> std::optional<http::Event> { return http::Event{.data = error_body(p.error), .event = std::nullopt}; },
		    [](ChatDonePiece const&) -> std::optional<http::Event> { return http::Event{.data = std::string{json::chat_stream_done}, .event = std::nullopt}; });
	}
};

using ChatStream = StreamSession<ChatWire>;
struct Waiting { json::Delivery delivery; };
struct Gathering {};
template<class Wire> using PhaseOf = std::variant<Waiting, Gathering, StreamSession<Wire>>;
struct Filtered { ChatContentPiece content; StopState state; };

/** One live `POST /v1/chat/completions` exchange with stop-sequence filtering and whole/streamed assembly. */
struct ChatSession {
	std::string id;
	std::int64_t created;
	std::optional<std::int64_t> max_tokens;
	json::IncludeUsage include_usage;
	json::Logprobs logprobs;
	std::vector<std::string> stop;
	std::string reasoning;
	ChatContentPiece content;
	ChatContentPiece pending;
	std::vector<json::ChatCompletionToolCall> calls;
	std::size_t text_bytes = 0;
	PhaseOf<ChatWire> phase;

	[[nodiscard]] static auto from(AdmittedChat a) -> ChatSession {
		return ChatSession{.id = std::move(a.completion_id), .created = a.created, .max_tokens = a.max_tokens, .include_usage = a.include_usage,
		                   .logprobs = a.logprobs, .stop = std::move(a.stop), .reasoning = {}, .content = {}, .pending = {},
		                   .calls = {}, .text_bytes = 0, .phase = Waiting{.delivery = a.delivery}};
	}

	[[nodiscard]] auto filter_content(Content incoming) -> Filtered {
		auto piece = ChatContentPiece{.text = std::move(incoming.text), .logprobs = {}};
		if (logprobs == json::Logprobs::On && incoming.logprobs) { piece.logprobs = *std::move(incoming.logprobs); }
		// A long unresolved stop prefix already owns its scores, even if the reply ends before it can be released.
		text_bytes += piece.payload_bytes();
		if (stop.empty()) { return {.content = std::move(piece), .state = StopState::Open}; }
		if (pending.text.empty()) { pending = std::move(piece); }
		else { pending.append(std::move(piece)); }

		auto const text = std::string_view{pending.text};
		auto match = std::string_view::npos, safe = text.size();
		for (auto const& seq : stop) {
			match = std::min(match, text.find(seq));
			// Only a suffix that starts a stop sequence can depend on a future token.
			auto const start = text.size() - std::min(text.size(), seq.size() - 1);
			for (auto at = start; at < safe; ++at) {
				if (seq.starts_with(text.substr(at))) { safe = at; }
			}
		}
		if (match == std::string_view::npos) { return {.content = pending.take_prefix(safe, StopState::Open), .state = StopState::Open}; }
		auto visible = pending.take_prefix(match, StopState::Matched);
		text_bytes -= pending.payload_bytes();
		pending = {};
		return {.content = std::move(visible), .state = StopState::Matched};
	}

	[[nodiscard]] auto build_completion(json::FinishReason reason, json::Usage usage) && -> json::ChatCompletion {
		return json::ChatCompletion{
		    .id = id, .created = created, .model = std::string{model_id},
		    .reasoning_content = reasoning.empty() ? std::optional<std::string>{} : std::optional{std::move(reasoning)},
		    .content = content.text.empty() && !calls.empty() ? std::nullopt : std::optional{std::move(content.text)},
		    .tool_calls = std::move(calls), .finish_reason = reason, .usage = usage,
		    .logprobs = logprobs == json::Logprobs::On ? std::optional{std::move(content.logprobs)} : std::nullopt,
		};
	}
};

}
