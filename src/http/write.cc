// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:write;

import std;
import engine.core;
import engine.model;
import :error;
import :method;
import :outbound;
import :request;
import :status;

namespace engine::http {

/**
 * Worst-case serialized response bytes budgeted per context token (room for a full 1M-token reply with JSON escaping
 * plus echoed tool definitions, instructions, and metadata).
 * @limitKind provisional
 * @owner src/http/write.cc
 * @unit bytes per token
 * @scope whole HTTP response body budget multiplier over `model::max_positions`
 * @guards Single-response memory while preventing premature `response_too_large` refusals across full 1M-context replies.
 * @measure Peak serialized whole-response size per generated token across 1M-context multilingual and tool-call turns.
 * @origin pre-existing per-token response budget re-derived from `model::max_positions`
 * @recorded 2026-12-09
 */
inline constexpr std::size_t response_bytes_per_token = 64;

/**
 * Maximum whole (non-streamed) HTTP response body size, derived from `model::max_positions` (`64 MiB`).
 * @limitKind derived
 * @owner src/http/write.cc
 * @unit bytes
 * @scope single non-streamed HTTP response body
 * @derivation `model::max_positions * response_bytes_per_token` (`1,048,576 * 64 = 67,108,864`)
 * @from device/model.h engine::model::max_positions
 */
export inline constexpr std::size_t max_response_body_bytes = model::max_positions * response_bytes_per_token;

/**
 * Maximum unframed payload bytes of one server-sent event; a terminal event embeds a whole response body.
 * @limitKind derived
 * @owner src/http/write.cc
 * @unit bytes
 * @scope single SSE `data:` payload
 * @derivation `max_response_body_bytes`
 * @from src/http/write.cc engine::http::max_response_body_bytes
 */
export inline constexpr std::size_t max_event_bytes = max_response_body_bytes;

static_assert(max_response_body_bytes == std::size_t{64} << 20U, "64 MiB response body bound for 1M context");

/**
 * A whole response. The writer owns its framing: the status line, Content-Type, Content-Length, Connection and
 * X-Request-Id are derived, so a handler cannot frame a response wrongly or inject a field.
 */
export struct Response {
	StatusCode status;
	ContentType content_type;
	std::string body;
	/** Optional base64-encoded HDT1 derivation tape attached as `X-Hadal-Derivation-Tape` when opted in. */
	std::optional<std::string> derivation_tape = std::nullopt;
};

/** One server-sent event. Its data may hold line breaks; each line becomes one `data:` field. */
export struct Event {
	std::string data;
};

constexpr std::string_view interim_continue = "HTTP/1.1 100 Continue\r\n\r\n";
constexpr std::string_view stream_end = "0\r\n\r\n";

[[nodiscard]] constexpr auto connection_value(Persistence persistence) -> std::string_view {
	switch (persistence) {
	case Persistence::KeepAlive:
		return "keep-alive";
	case Persistence::Close:
		return "close";
	}
	return "close";
}

[[nodiscard]] constexpr auto is_base64_char(char c) -> bool {
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/' || c == '=';
}

[[nodiscard]] auto encode_whole(StatusCode status, std::string_view type, std::string_view body, std::optional<Methods> allow,
                                std::optional<std::string_view> derivation_tape, Persistence persistence, RequestId const& id)
    -> std::string {
	auto text = std::format("HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\nX-Request-Id: {}\r\n",
	                        std::to_underlying(status), reason(status), type, body.size(), connection_value(persistence), id.text());
	if (derivation_tape) {
		core::invariant(std::ranges::all_of(*derivation_tape, is_base64_char));
		text += std::format("X-Hadal-Derivation-Tape: {}\r\n", *derivation_tape);
	}
	if (allow) {
		text += std::format("Allow: {}\r\n", allow_value(*allow));
	}
	text += "\r\n";
	text += body;
	return text;
}

/** The bytes of a whole response; the caller has checked the body against max_response_body_bytes. */
[[nodiscard]] auto encode_response(Response const& response, Persistence persistence, RequestId const& id) -> std::string {
	core::invariant(response.body.size() <= max_response_body_bytes);
	auto const tape = response.derivation_tape ? std::optional<std::string_view>{*response.derivation_tape} : std::nullopt;
	return encode_whole(response.status, media_type(response.content_type), response.body, std::nullopt, tape, persistence, id);
}

/**
 * OpenAI's error object, `{"error": {"message", "type", "param", "code"}}`: every client of this server is an
 * OpenAI client. The parts are JsonText, checked at compile time, so the document is valid JSON by construction.
 */
[[nodiscard]] auto error_document(JsonText message, JsonText type, JsonText code) -> std::string {
	return std::format(R"({{"error":{{"message":"{}","type":"{}","param":null,"code":"{}"}}}})", message.text, type.text, code.text);
}

/** A refused request's response. Its connection always closes: the bytes after a refused head cannot be framed. */
[[nodiscard]] auto encode_refusal(HttpError const& error, RequestId const& id) -> std::string {
	auto const body = error_document(explanation(error), JsonText{"invalid_request_error"}, code_text(error));
	return encode_whole(status_of(error), media_type(ContentType::Json), body, allowed_methods(error), std::nullopt, Persistence::Close,
	                    id);
}

/** The 500 that replaces a whole response longer than max_response_body_bytes. */
[[nodiscard]] auto encode_oversized(Persistence persistence, RequestId const& id) -> std::string {
	auto const body =
	    error_document(JsonText{"the response is too large to send whole"}, JsonText{"server_error"}, JsonText{"response_too_large"});
	return encode_whole(StatusCode::InternalServerError, media_type(ContentType::Json), body, std::nullopt, std::nullopt, persistence, id);
}

[[nodiscard]] auto encode_stream_head(Persistence persistence, RequestId const& id) -> std::string {
	return std::format("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: "
	                   "chunked\r\nConnection: {}\r\nX-Request-Id: {}\r\n\r\n",
	                   connection_value(persistence), id.text());
}

/** Folds `step` over the lines of `data`, split at CRLF, CR or LF as an event stream reader splits them. */
template<class T, class F>
[[nodiscard]] auto fold_lines(std::string_view data, T total, F step) -> T {
	for (;;) {
		auto const end = data.find_first_of("\r\n");
		if (end == std::string_view::npos) {
			return step(std::move(total), data);
		}
		total = step(std::move(total), data.substr(0, end));
		auto const width = data.substr(end).starts_with("\r\n") ? std::size_t{2} : std::size_t{1};
		data.remove_prefix(end + width);
	}
}

constexpr std::string_view data_field = "data: ";

[[nodiscard]] constexpr auto hex_width(std::size_t value) -> std::size_t {
	auto width = std::size_t{1};
	while (value >= 16) {
		value /= 16;
		++width;
	}
	return width;
}

[[nodiscard]] auto event_payload_size(Event const& event) -> std::size_t {
	return fold_lines(event.data, std::size_t{1}, [](std::size_t size, std::string_view line) {
		return size + data_field.size() + line.size() + 1;
	});
}

/** The framed size of an event: one chunk holding its `data:` lines and the blank line that ends it. */
[[nodiscard]] auto encoded_size(Event const& event) -> std::size_t {
	auto const payload = event_payload_size(event);
	return hex_width(payload) + 2 + payload + 2;
}

/**
 * The framed size of the longest event: every data byte a line break, each costing one `data: ` field and its
 * newline, plus the blank line and the chunk's framing.
 */
constexpr std::size_t max_encoded_event_bytes = [] {
	constexpr auto payload = (7 * max_event_bytes) + 1;
	return hex_width(payload) + 2 + payload + 2;
}();

/**
 * The framed size up to which an event joins the buffer; a longer one is held alone after it. Half the buffer, so
 * a stream refused for room resumes once half of it has drained, not only once it is empty.
 */
constexpr std::size_t max_buffered_event_bytes = max_stream_buffer_bytes / 2;

// The terminal events carry a whole response, so the longest event is as long as the longest whole body; it is held
// alone, never buffered, and the stream's end is appended to it.
static_assert(max_event_bytes >= max_response_body_bytes);
static_assert(max_encoded_event_bytes > max_buffered_event_bytes);
// A buffered event fits beside the stream's end in an emptied buffer, so a send always proceeds once the client reads.
static_assert(max_buffered_event_bytes + stream_end.size() <= max_stream_buffer_bytes);

/** Writes the framed event into `into`, which is exactly `encoded_size(event)` bytes. */
auto encode_event(Event const& event, std::span<char> into) -> void {
	auto cursor =
	    fold_lines(event.data, std::format_to(into.begin(), "{:x}\r\n", event_payload_size(event)), [](auto out, std::string_view line) {
		    out = std::ranges::copy(data_field, out).out;
		    out = std::ranges::copy(line, out).out;
		    *out++ = '\n';
		    return out;
	    });
	*cursor++ = '\n';
	*cursor++ = '\r';
	*cursor++ = '\n';
	core::invariant(cursor == into.end());
}

/** The framed event as a piece of its own, `size` bytes, with room after it for the stream's end. */
[[nodiscard]] auto encode_alone(Event const& event, std::size_t size) -> std::string {
	auto framed = std::string{};
	framed.reserve(size + stream_end.size());
	framed.resize(size);
	encode_event(event, framed);
	return framed;
}

}
