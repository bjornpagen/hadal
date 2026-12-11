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

/**
 * Unified SSE streaming for Responses and Chat Completions: `CoalescingBacklog<Wire>` merges adjacent text deltas
 * under backpressure, and `StreamSession<Wire>` drives UTF-8-safe delta splitting and SSE framing (`event: <type>`
 * for Responses, unnamed chunks + `[DONE]` for Chat).
 */
namespace engine::openai {

// @limitKind published: RFC 8259 §7 worst-case JSON string escape expansion (`\u00XX` = 6 bytes per input byte).
constexpr std::size_t max_json_escape_bytes = 6;

[[nodiscard]] consteval auto decimal_digits(std::uint64_t value) -> std::size_t {
	auto digits = std::size_t{1};
	for (; value >= 10; value /= 10) { ++digits; }
	return digits;
}

// @limitKind derived: exact max empty-delta JSON envelope across Responses `TextDelta` and Chat `ChatCompletionChunk`.
export inline constexpr std::size_t max_delta_envelope_bytes = [] {
	constexpr auto hex_id = sizeof(std::uint64_t) * 4;
	constexpr auto u32_w = decimal_digits(std::numeric_limits<std::uint32_t>::max());
	constexpr auto u64_w = decimal_digits(std::numeric_limits<std::uint64_t>::max());
	constexpr auto i64_w = 1 + decimal_digits(std::uint64_t{1} << 63U);
	constexpr auto r_base = std::string_view{"ctc_"}.size() + hex_id + u32_w + u64_w;
	constexpr auto c_base = std::string_view{"chatcmpl_"}.size() + hex_id + i64_w + model_id.size();
	return std::max({
	    std::string_view{R"({"type":"response.output_text.delta","item_id":"","output_index":,"content_index":0,"delta":"","logprobs":[],"sequence_number":})"}.size() + r_base,
	    std::string_view{R"({"type":"response.reasoning_text.delta","item_id":"","output_index":,"content_index":0,"delta":"","sequence_number":})"}.size() + r_base,
	    std::string_view{R"({"type":"response.function_call_arguments.delta","item_id":"","output_index":,"delta":"","sequence_number":})"}.size() + r_base,
	    std::string_view{R"({"type":"response.custom_tool_call_input.delta","item_id":"","output_index":,"delta":"","sequence_number":})"}.size() + r_base,
	    std::string_view{R"({"id":"","object":"chat.completion.chunk","created":,"model":"","choices":[{"index":0,"delta":{"tool_calls":[{"index":,"function":{"arguments":""}}]},"logprobs":null,"finish_reason":null}]})"}.size() + c_base + u32_w,
	    std::string_view{R"({"id":"","object":"chat.completion.chunk","created":,"model":"","choices":[{"index":0,"delta":{"reasoning_content":""},"logprobs":null,"finish_reason":null}]})"}.size() + c_base,
	    std::string_view{R"({"id":"","object":"chat.completion.chunk","created":,"model":"","choices":[{"index":0,"delta":{"content":""},"logprobs":null,"finish_reason":null}]})"}.size() + c_base,
	});
}();

// @limitKind derived: unescaped UTF-8 bytes guaranteed to fit in one SSE delta event under worst-case `\u00XX` escaping.
export inline constexpr std::size_t delta_room = (http::max_event_bytes - max_delta_envelope_bytes) / max_json_escape_bytes;
static_assert(max_delta_envelope_bytes < http::max_event_bytes);
static_assert(delta_room > 0 && (delta_room * max_json_escape_bytes) + max_delta_envelope_bytes <= http::max_event_bytes);

[[nodiscard]] auto character_prefix(std::string_view text, std::size_t bytes) -> std::size_t {
	if (bytes >= text.size()) { return text.size(); }
	while (bytes > 0 && (std::bit_cast<std::uint8_t>(text[bytes]) & 0xc0U) == 0x80U) { bytes -= 1; }
	return bytes;
}

[[nodiscard]] auto event_too_large() -> ApiError {
	return ApiError{.code = Code::ResponseTooLarge, .message = "the response grew past what one event may carry", .param = std::nullopt};
}

export enum class Flowing : std::uint8_t { Moving, Blocked };
enum class Pumped : std::uint8_t { Idle, Blocked, Outgrown, Ended, Gone };
struct Rendered { http::Event event; std::size_t taken; };

template<class Measure, class Append>
[[nodiscard]] auto encode_fitting(Measure&& measure, Append&& append) -> std::optional<std::string> {
	auto const size = std::forward<Measure>(measure)();
	if (size > http::max_event_bytes) { return std::nullopt; }
	auto buffer = json::Buffer{size};
	core::invariant(std::forward<Append>(append)(buffer).has_value());
	return std::move(buffer).take();
}

template<class Encode>
[[nodiscard]] auto render_split(std::string_view text, std::optional<std::string_view> event_name, Encode const& encode) -> Rendered {
	auto const make = [&](std::string data, std::size_t taken) {
		return Rendered{.event = {.data = std::move(data), .event = event_name ? std::optional{std::string{*event_name}} : std::nullopt},
		                .taken = taken};
	};
	if (auto data = encode(text)) { return make(*std::move(data), text.size()); }
	auto const taken = character_prefix(text, delta_room);
	auto data = encode(text.substr(0, taken));
	core::invariant(data.has_value() && taken > 0);
	return make(std::move(data).value(), taken);
}

/** Bounded-accounted FIFO of pending stream pieces that coalesces adjacent splittable text deltas in place. */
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
		if (!empty() && try_coalesce(pieces_.back(), piece)) { return; }
		bytes_ += piece_cost + text_bytes(piece);
		pieces_.push_back(std::move(piece));
	}

	auto clear() -> void { pieces_.clear(); head_ = 0; bytes_ = 0; }

	auto advance(std::size_t count) -> void {
		auto const consumed = std::visit(
		    [&](auto& item) -> bool {
			    if constexpr (requires { item.text; }) {
				    if (count < item.text.size()) {
					    item.text.erase(0, count);
					    bytes_ -= count;
					    return false;
				    }
				    bytes_ -= piece_cost + item.text.size();
				    return true;
			    }
			    bytes_ -= piece_cost;
			    return true;
		    },
		    pieces_[head_]);
		if (!consumed) { return; }
		if (++head_ == pieces_.size()) {
			pieces_.clear();
			head_ = 0;
		} else if (head_ >= 64 && head_ * 2 >= pieces_.size()) {
			pieces_.erase(pieces_.begin(), pieces_.begin() + core::narrow<std::ptrdiff_t>(head_));
			head_ = 0;
		}
	}

private:
	[[nodiscard]] static auto text_bytes(Piece const& piece) -> std::size_t {
		return std::visit([](auto const& item) -> std::size_t {
			if constexpr (requires { item.text; }) { return item.text.size(); }
			return 0;
		}, piece);
	}

	[[nodiscard]] auto try_coalesce(Piece& back, Piece const& incoming) -> bool {
		if (back.index() != incoming.index()) { return false; }
		return std::visit(
		    [&](auto& dst) -> bool {
			    using T = std::remove_cvref_t<decltype(dst)>;
			    if constexpr (requires { dst.text; }) {
				    auto const& src = std::get<T>(incoming);
				    if constexpr (requires { dst.index; }) {
					    if (dst.index != src.index) { return false; }
				    }
				    dst.text += src.text;
				    bytes_ += src.text.size();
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
				backlog_.clear();
				Wire::push_outgrown(backlog_);
				return Pumped::Outgrown;
			}
			switch (port.send(exchange, std::move(rendered->event))) {
			case http::Flow::Full: flowing_ = Flowing::Blocked; return Pumped::Blocked;
			case http::Flow::Gone: return Pumped::Gone;
			case http::Flow::Accepted: break;
			}
			++sequence_;
			backlog_.advance(rendered->taken);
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

	[[nodiscard]] auto render(Piece const& piece, std::uint64_t sequence) const -> std::optional<Rendered> {
		auto const whole = [sequence](std::string_view name, json::StreamEvent const& event) -> std::optional<Rendered> {
			return written(event, sequence).transform([name](std::string data) {
				return Rendered{.event = {.data = std::move(data), .event = std::string{name}}, .taken = 0};
			});
		};
		return core::match(
		    piece,
		    [sequence](Written const& w) -> std::optional<Rendered> {
			    core::invariant(w.sequence == sequence);
			    return Rendered{.event = {.data = w.data, .event = std::string{w.event}}, .taken = 0};
		    },
		    [&](Added const& p) { return whole("response.output_item.added", json::ItemAdded{.output_index = p.index, .item = assembly.item(p.index)}); },
		    [&](PartOpened const& p) {
			    auto const [s, id] = assembly.facts(p.index);
			    return whole("response.content_part.added", json::PartAdded{.item_id = id, .output_index = p.index, .kind = part_of(s)});
		    },
		    [&](Delta const& p) -> std::optional<Rendered> {
			    auto const [s, id] = assembly.facts(p.index);
			    return render_split(p.text, stream_event_names[std::to_underlying(s)].first, [&](std::string_view slice) {
				    return written(json::TextDelta{.stream = s, .item_id = id, .output_index = p.index, .delta = slice}, sequence);
			    });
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
		    [sequence](Fault const& f) -> std::optional<Rendered> {
			    auto const param = f.error.param ? std::optional<std::string_view>{*f.error.param} : std::nullopt;
			    auto data = written(json::ErrorEvent{.code = spelling(f.error.code), .message = f.error.message, .param = param}, sequence);
			    core::invariant(data.has_value());
			    return Rendered{.event = {.data = std::move(data).value(), .event = std::string{"error"}}, .taken = 0};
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
struct ChatContentPiece { std::string text; };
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

	[[nodiscard]] static auto is_terminal(Piece const& piece) -> bool { return std::holds_alternative<ChatDonePiece>(piece); }
	static auto push_outgrown(CoalescingBacklog<ChatWire>& backlog) -> void {
		backlog.push(ChatErrorPiece{.error = event_too_large()});
		backlog.push(ChatDonePiece{});
	}

	[[nodiscard]] auto render(Piece const& piece, std::uint64_t /*sequence*/) const -> std::optional<Rendered> {
		auto const chunk = [&](json::ChatChunkDelta delta) -> std::optional<Rendered> {
			return encode_chunk({.id = id, .created = created, .model = model_id, .delta = delta}).transform([](std::string data) {
				return Rendered{.event = {.data = std::move(data), .event = std::nullopt}, .taken = 0};
			});
		};
		auto const split = [&](std::string_view text, auto const& make) -> std::optional<Rendered> {
			return render_split(text, std::nullopt, [&](std::string_view s) {
				return encode_chunk({.id = id, .created = created, .model = model_id, .delta = make(s)});
			});
		};
		return core::match(
		    piece,
		    [&](ChatRolePiece const&) { return chunk(json::ChatRoleDelta{}); },
		    [&](ChatReasoningPiece const& p) { return split(p.text, [](std::string_view s) { return json::ChatChunkDelta{json::ChatReasoningDelta{.text = s}}; }); },
		    [&](ChatContentPiece const& p) { return split(p.text, [](std::string_view s) { return json::ChatChunkDelta{json::ChatContentDelta{.text = s}}; }); },
		    [&](ChatCallStartPiece const& p) { return chunk(json::ChatToolCallStartDelta{.index = p.index, .id = p.id, .name = p.name}); },
		    [&](ChatCallArgsPiece const& p) {
			    return split(p.text, [idx = p.index](std::string_view s) { return json::ChatChunkDelta{json::ChatToolCallArgumentsDelta{.index = idx, .arguments = s}}; });
		    },
		    [&](ChatFinishPiece const& p) { return chunk(json::ChatFinishDelta{.finish_reason = p.reason}); },
		    [&](ChatUsagePiece const& p) { return chunk(json::ChatUsageDelta{.usage = p.usage}); },
		    [](ChatErrorPiece const& p) -> std::optional<Rendered> { return Rendered{.event = {.data = error_body(p.error), .event = std::nullopt}, .taken = 0}; },
		    [](ChatDonePiece const&) -> std::optional<Rendered> { return Rendered{.event = {.data = std::string{json::chat_stream_done}, .event = std::nullopt}, .taken = 0}; });
	}
};

using ChatStream = StreamSession<ChatWire>;
struct Waiting { json::Delivery delivery; };
struct Gathering {};
template<class Wire> using PhaseOf = std::variant<Waiting, Gathering, StreamSession<Wire>>;
enum class StopState : std::uint8_t { Open, Matched };

/** One live `POST /v1/chat/completions` exchange with stop-sequence filtering and whole/streamed assembly. */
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
	PhaseOf<ChatWire> phase;

	[[nodiscard]] static auto from(AdmittedChat a) -> ChatSession {
		return ChatSession{.id = std::move(a.completion_id), .created = a.created, .max_tokens = a.max_tokens, .include_usage = a.include_usage,
		                   .stop = std::move(a.stop), .reasoning = {}, .content = {}, .stop_buffer = {}, .stop_state = StopState::Open,
		                   .calls = {}, .text_bytes = 0, .phase = Waiting{.delivery = a.delivery}};
	}

	[[nodiscard]] auto filter_content(std::string_view piece) -> std::string {
		if (stop.empty()) { return std::string{piece}; }
		stop_buffer.append(piece);
		auto earliest = std::string_view::npos;
		auto max_len = std::size_t{0};
		for (auto const& seq : stop) {
			max_len = std::max(max_len, seq.size());
			if (auto const at = stop_buffer.find(seq); at != std::string::npos) { earliest = std::min(earliest, at); }
		}
		if (earliest != std::string_view::npos) {
			auto emitted = stop_buffer.substr(0, earliest);
			stop_buffer.clear();
			stop_state = StopState::Matched;
			return emitted;
		}
		auto const hold = max_len > 1 ? max_len - 1 : std::size_t{0};
		if (stop_buffer.size() <= hold) { return {}; }
		auto const cut = character_prefix(stop_buffer, stop_buffer.size() - hold);
		auto emitted = stop_buffer.substr(0, cut);
		stop_buffer.erase(0, cut);
		return emitted;
	}

	[[nodiscard]] auto build_completion(json::FinishReason reason, json::Usage usage) const -> json::ChatCompletion {
		return json::ChatCompletion{
		    .id = id, .created = created, .model = std::string{model_id},
		    .reasoning_content = reasoning.empty() ? std::optional<std::string>{} : std::optional<std::string>{reasoning},
		    .content = content.empty() && !calls.empty() ? std::optional<std::string>{} : std::optional<std::string>{content},
		    .tool_calls = calls, .finish_reason = reason, .usage = usage,
		};
	}
};

}
