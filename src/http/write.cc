// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:write;

import std;
import engine.core;
import engine.model;
import :types;

namespace engine::http {

// @limitKind provisional: 64 KiB fixed per-connection outbound buffer for small framed stream pieces before backpressure.
export inline constexpr std::size_t max_stream_buffer_bytes = std::size_t{64} << 10U;
// @limitKind provisional: worst-case serialized response bytes per context token (1M-token reply + escaping/metadata).
inline constexpr std::size_t response_bytes_per_token = 64;
// @limitKind derived: `model::max_positions * response_bytes_per_token` (64 MiB whole response bound).
export inline constexpr std::size_t max_response_body_bytes = model::max_positions * response_bytes_per_token;
// @limitKind derived: equals `max_response_body_bytes` so terminal SSE events can embed a full response.
export inline constexpr std::size_t max_event_bytes = max_response_body_bytes;
static_assert(max_response_body_bytes == std::size_t{64} << 20U);

/** Bounded per-connection outbound buffer plus at most one owned trailing piece (whole response or oversized event). */
class Outbound {
public:
	[[nodiscard]] auto empty() const -> bool { return begin_ == end_ && !holding(); }
	[[nodiscard]] auto queued() const -> std::size_t { return end_ - begin_; }
	[[nodiscard]] auto room() const -> std::size_t { return buffer_.size() - queued(); }
	[[nodiscard]] auto holding() const -> bool { return held_sent_ != held_.size(); }

	template<std::invocable<std::span<char>> F>
	auto emplace(std::size_t count, F write) -> void {
		core::invariant(!holding() && count <= room());
		if (buffer_.size() - end_ < count) {
			std::ranges::copy(std::span{buffer_}.subspan(begin_, queued()), buffer_.begin());
			end_ = queued();
			begin_ = 0;
		}
		write(std::span{buffer_}.subspan(end_, count));
		end_ += count;
	}

	auto append(std::string_view bytes) -> void {
		emplace(bytes.size(), [bytes](std::span<char> into) { std::ranges::copy(bytes, into.begin()); });
	}

	auto hold(std::string piece) -> void {
		core::invariant(!holding());
		held_ = std::move(piece);
		held_sent_ = 0;
	}

	auto append_last(std::string_view bytes) -> void {
		if (holding()) {
			held_ += bytes;
			return;
		}
		append(bytes);
	}

	[[nodiscard]] auto front() const -> std::span<char const> {
		return begin_ != end_ ? std::span{buffer_}.subspan(begin_, queued()) : std::span{held_}.subspan(held_sent_);
	}

	auto consume(std::size_t count) -> void {
		if (begin_ != end_) {
			core::invariant(count <= queued());
			begin_ += count;
			if (begin_ == end_) {
				begin_ = end_ = 0;
			}
			return;
		}
		core::invariant(count <= held_.size() - held_sent_);
		held_sent_ += count;
		if (held_sent_ == held_.size()) {
			held_ = std::string{};
			held_sent_ = 0;
		}
	}

private:
	std::array<char, max_stream_buffer_bytes> buffer_{};
	std::size_t begin_ = 0;
	std::size_t end_ = 0;
	std::string held_;
	std::size_t held_sent_ = 0;
};

export struct Response {
	StatusCode status;
	ContentType content_type;
	std::string body;
};

/** One server-sent event: emits `event: <name>\n` when `event` is present, followed by `data:` line(s) and blank line. */
export struct Event {
	std::string data;
	std::optional<std::string> event = std::nullopt;
};

constexpr std::string_view interim_continue = "HTTP/1.1 100 Continue\r\n\r\n";
constexpr std::string_view stream_end = "0\r\n\r\n";
constexpr std::string_view event_field = "event: ";
constexpr std::string_view data_field = "data: ";

[[nodiscard]] constexpr auto connection_value(Persistence persistence) -> std::string_view {
	return persistence == Persistence::KeepAlive ? "keep-alive" : "close";
}

[[nodiscard]] auto encode_whole(StatusCode status, std::string_view type, std::string_view body, std::optional<Methods> allow,
                                Persistence persistence, RequestId const& id) -> std::string {
	auto text = std::format("HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: {}\r\nX-Request-Id: {}\r\n",
	                        std::to_underlying(status), reason(status), type, body.size(), connection_value(persistence), id.text());
	if (allow) {
		text += std::format("Allow: {}\r\n", allow_value(*allow));
	}
	text += "\r\n";
	text += body;
	return text;
}

[[nodiscard]] auto encode_response(Response const& response, Persistence persistence, RequestId const& id) -> std::string {
	core::invariant(response.body.size() <= max_response_body_bytes);
	return encode_whole(response.status, media_type(response.content_type), response.body, std::nullopt, persistence, id);
}

[[nodiscard]] auto error_document(JsonText message, JsonText type, JsonText code) -> std::string {
	return std::format(R"({{"error":{{"message":"{}","type":"{}","param":null,"code":"{}"}}}})", message.text, type.text, code.text);
}

[[nodiscard]] auto encode_refusal(HttpError const& error, RequestId const& id) -> std::string {
	auto const body = error_document(explanation(error), JsonText{"invalid_request_error"}, code_text(error));
	return encode_whole(status_of(error), media_type(ContentType::Json), body, allowed_methods(error), Persistence::Close, id);
}

[[nodiscard]] auto encode_oversized(Persistence persistence, RequestId const& id) -> std::string {
	auto const body =
	    error_document(JsonText{"the response is too large to send whole"}, JsonText{"server_error"}, JsonText{"response_too_large"});
	return encode_whole(StatusCode::InternalServerError, media_type(ContentType::Json), body, std::nullopt, persistence, id);
}

[[nodiscard]] auto encode_stream_head(Persistence persistence, RequestId const& id) -> std::string {
	return std::format("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: "
	                   "chunked\r\nConnection: {}\r\nX-Request-Id: {}\r\n\r\n",
	                   connection_value(persistence), id.text());
}

template<class T, class F>
[[nodiscard]] auto fold_lines(std::string_view data, T total, F step) -> T {
	for (;;) {
		auto const br = std::ranges::find_if(data, [](char c) { return c == '\r' || c == '\n'; });
		if (br == data.end()) { return step(std::move(total), data); }
		auto const end = core::narrow<std::size_t>(br - data.begin());
		total = step(std::move(total), data.substr(0, end));
		data.remove_prefix(end + (data.substr(end).starts_with("\r\n") ? std::size_t{2} : std::size_t{1}));
	}
}

[[nodiscard]] constexpr auto hex_width(std::size_t value) -> std::size_t {
	auto width = std::size_t{1};
	for (; value >= 16; value /= 16) {
		++width;
	}
	return width;
}

[[nodiscard]] auto event_payload_size(Event const& event) -> std::size_t {
	auto base = std::size_t{1};
	if (event.event) {
		core::invariant(!event.event->empty() && event.event->find_first_of("\r\n") == std::string::npos);
		base += event_field.size() + event.event->size() + 1;
	}
	return fold_lines(event.data, base, [](std::size_t size, std::string_view line) { return size + data_field.size() + line.size() + 1; });
}

struct EventSize {
	std::size_t payload;
	[[nodiscard]] constexpr auto framed() const -> std::size_t { return hex_width(payload) + 2 + payload + 2; }
};

constexpr std::size_t max_encoded_event_bytes = [] {
	constexpr auto payload = (7 * max_event_bytes) + 1;
	return EventSize{.payload = payload}.framed();
}();

// Half the buffer so a backpressured stream resumes once half drains, not only when empty.
constexpr std::size_t max_buffered_event_bytes = max_stream_buffer_bytes / 2;

static_assert(max_event_bytes >= max_response_body_bytes && max_encoded_event_bytes > max_buffered_event_bytes);
static_assert(max_buffered_event_bytes + stream_end.size() <= max_stream_buffer_bytes);

auto encode_event(Event const& event, EventSize size, std::span<char> into) -> void {
	auto cursor = std::format_to(into.begin(), "{:x}\r\n", size.payload);
	if (event.event) {
		cursor = std::ranges::copy(event_field, cursor).out;
		cursor = std::ranges::copy(*event.event, cursor).out;
		*cursor++ = '\n';
	}
	cursor = fold_lines(event.data, cursor, [](auto out, std::string_view line) {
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

[[nodiscard]] auto encode_alone(Event const& event, EventSize size) -> std::string {
	auto framed = std::string{};
	framed.reserve(size.framed() + stream_end.size());
	framed.resize(size.framed());
	encode_event(event, size, framed);
	return framed;
}

}
