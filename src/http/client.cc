// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:client;

import std;
import engine.core;
import engine.net;
import :inbound;
import :parse;
import :types;
import :write;

namespace engine::http {

export enum class ClientFault : std::uint8_t { Network, Disconnected, Timeout, Protocol, BodyTooLarge, UnexpectedStatus };
export enum class BodyExtent : std::uint8_t { Open, Complete };
export enum class StreamControl : std::uint8_t { Continue, Stop };

export struct [[nodiscard]] ClientError {
	ClientFault fault;
	std::uint16_t http_status = 0;
	std::optional<net::NetError> net_error = std::nullopt;
	std::string detail;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case ClientFault::Network: return net_error ? net_error->retry() : core::Retry::Transient;
		case ClientFault::Disconnected:
		case ClientFault::Timeout: return core::Retry::Transient;
		case ClientFault::UnexpectedStatus:
			return http_status == std::to_underlying(StatusCode::TooManyRequests) ||
			               http_status == std::to_underlying(StatusCode::ServiceUnavailable)
			           ? core::Retry::Transient
			           : core::Retry::Permanent;
		case ClientFault::Protocol:
		case ClientFault::BodyTooLarge: return core::Retry::Permanent;
		}
		std::unreachable();
	}
	[[nodiscard]] auto operator==(ClientError const&) const -> bool = default;
};
static_assert(core::Classified<ClientError>);

[[nodiscard]] auto fail_client(ClientFault fault, std::string detail) -> std::unexpected<ClientError> {
	return std::unexpected(ClientError{.fault = fault, .detail = std::move(detail)});
}
[[nodiscard]] auto fail_client_net(net::NetError error) -> std::unexpected<ClientError> {
	return std::unexpected(ClientError{.fault = ClientFault::Network, .net_error = error, .detail = net::describe(error)});
}

export struct ContentLengthFraming { std::uint64_t length; [[nodiscard]] constexpr auto operator==(ContentLengthFraming const&) const -> bool = default; };
export struct ChunkedFraming { [[nodiscard]] constexpr auto operator==(ChunkedFraming const&) const -> bool = default; };
export struct CloseDelimitedFraming { [[nodiscard]] constexpr auto operator==(CloseDelimitedFraming const&) const -> bool = default; };
export using BodyFraming = std::variant<ContentLengthFraming, ChunkedFraming, CloseDelimitedFraming>;

export struct ClientRequest {
	Method method;
	std::string path;
	std::string host;
	std::string content_type;
	std::string accept;
	std::string body;
	Persistence persistence = Persistence::Close;

	[[nodiscard]] static auto get(std::string path) -> ClientRequest {
		return {.method = Method::Get, .path = std::move(path), .host = "", .content_type = "", .accept = "", .body = ""};
	}
	[[nodiscard]] static auto post_json(std::string path, std::string body) -> ClientRequest {
		return {.method = Method::Post, .path = std::move(path), .host = "", .content_type = "application/json", .accept = "", .body = std::move(body)};
	}
};

[[nodiscard]] auto starts_fold(std::string_view text, std::string_view prefix) -> bool {
	return text.size() >= prefix.size() && core::equal_ascii_fold(text.substr(0, prefix.size()), prefix);
}

export struct ClientResponseHead {
	std::uint16_t status;
	BodyFraming framing;
	std::string content_type;

	[[nodiscard]] constexpr auto is_chunked() const -> bool { return std::holds_alternative<ChunkedFraming>(framing); }
	[[nodiscard]] constexpr auto content_length() const -> std::optional<std::uint64_t> {
		auto const sized = core::alternative<ContentLengthFraming>(framing);
		return sized ? std::optional<std::uint64_t>{sized->length} : std::nullopt;
	}
	[[nodiscard]] auto is_sse() const -> bool { return starts_fold(content_type, "text/event-stream"); }
	[[nodiscard]] auto is_json() const -> bool { return starts_fold(content_type, "application/json"); }
	[[nodiscard]] auto operator==(ClientResponseHead const&) const -> bool = default;
};

export struct ClientResponse { ClientResponseHead head; std::string body; };
export struct SseMessage { std::string event; std::string data; [[nodiscard]] auto operator==(SseMessage const&) const -> bool = default; };

export [[nodiscard]] auto format_endpoint(net::Endpoint ep) -> std::string {
	auto const a = ep.address;
	return std::format("{}.{}.{}.{}:{}", a[0], a[1], a[2], a[3], ep.port);
}

[[nodiscard]] constexpr auto single_line(std::string_view text) -> bool { return text.find_first_of("\r\n") == std::string_view::npos; }

export [[nodiscard]] auto format_http_request(ClientRequest const& req) -> std::string {
	core::invariant(!req.path.empty() && !req.host.empty() && single_line(req.path) && single_line(req.host) &&
	                single_line(req.content_type) && single_line(req.accept));
	auto wire = std::format("{} {} HTTP/1.1\r\nHost: {}\r\n", method_name(req.method), req.path, req.host);
	if (!req.content_type.empty()) { wire += std::format("Content-Type: {}\r\n", req.content_type); }
	if (!req.accept.empty()) { wire += std::format("Accept: {}\r\n", req.accept); }
	if (req.method == Method::Post || !req.body.empty()) { wire += std::format("Content-Length: {}\r\n", req.body.size()); }
	return wire + std::format("Connection: {}\r\n\r\n", connection_value(req.persistence)) + req.body;
}

/** Incremental HTTP/1.1 `Transfer-Encoding: chunked` decoder. */
export class ChunkDecoder {
public:
	struct Output { std::string data; std::size_t consumed; BodyExtent extent; };
	[[nodiscard]] auto complete() const -> bool { return state_ == State::Done; }

	[[nodiscard]] auto feed(std::string_view bytes) -> core::Result<Output, ClientError> {
		auto out = Output{.data = {}, .consumed = 0, .extent = BodyExtent::Open};
		while (out.consumed < bytes.size() && state_ != State::Done) {
			if (state_ == State::Data) {
				auto const take = std::min(remaining_, bytes.size() - out.consumed);
				out.data.append(bytes.substr(out.consumed, take));
				out.consumed += take;
				remaining_ -= take;
				if (remaining_ == 0) { state_ = State::DataCrlf; }
				continue;
			}
			auto const ch = bytes[out.consumed++];
			buf_.push_back(ch);
			if (state_ == State::SizeLine) {
				if (buf_.size() > max_head_bytes) { return fail_client(ClientFault::Protocol, "chunk header exceeded bound"); }
				if (ch != '\n') { continue; }
				if (buf_.size() < 3 || buf_[buf_.size() - 2] != '\r') { return fail_client(ClientFault::Protocol, "malformed chunk size line"); }
				auto const raw = std::string_view{buf_}.substr(0, buf_.size() - 2);
				auto const size = raw.contains('\r') ? std::nullopt : core::parse_hex<std::size_t>(raw.substr(0, raw.find(';')));
				buf_.clear();
				if (!size) { return fail_client(ClientFault::Protocol, "invalid HTTP chunk size"); }
				remaining_ = *size;
				state_ = *size == 0 ? State::TrailerCrlf : State::Data;
			} else if (buf_.size() == 2) {
				auto const ok = buf_ == crlf;
				buf_.clear();
				if (!ok) { return fail_client(ClientFault::Protocol, "expected CRLF in chunked body"); }
				state_ = state_ == State::DataCrlf ? State::SizeLine : State::Done;
			}
		}
		out.extent = state_ == State::Done ? BodyExtent::Complete : BodyExtent::Open;
		return out;
	}

private:
	enum class State : std::uint8_t { SizeLine, Data, DataCrlf, TrailerCrlf, Done };
	State state_ = State::SizeLine;
	std::string buf_;
	std::size_t remaining_ = 0;
};

/** Incremental WHATWG Server-Sent Events decoder bounded by `max_event_bytes`. */
export class SseDecoder {
public:
	[[nodiscard]] auto feed(std::string_view bytes) -> core::Result<std::vector<SseMessage>, ClientError> {
		constexpr std::size_t max_line_bytes = max_event_bytes + 8;
		auto events = std::vector<SseMessage>{};
		while (!bytes.empty()) {
			if (std::exchange(after_cr_, CrState::None) == CrState::SawCr && bytes.front() == '\n') {
				bytes.remove_prefix(1);
				continue;
			}
			auto const end = bytes.find_first_of("\r\n");
			auto const piece = bytes.substr(0, end);
			if (line_.size() + piece.size() > max_line_bytes) { return fail_client(ClientFault::Protocol, "SSE line exceeded max_event_bytes"); }
			line_.append(piece);
			if (end == std::string_view::npos) { break; }
			after_cr_ = bytes[end] == '\r' ? CrState::SawCr : CrState::None;
			bytes.remove_prefix(end + 1);
			if (line_.empty()) {
				if (!data_.empty()) {
					data_.pop_back();
					events.push_back(SseMessage{.event = std::exchange(event_, {}), .data = std::exchange(data_, {})});
				} else {
					event_.clear();
				}
				continue;
			}
			auto const view = std::string_view{line_};
			auto const colon = view.find(':');
			auto const field = view.substr(0, colon);
			auto value = colon == std::string_view::npos ? std::string_view{} : view.substr(colon + 1);
			if (value.starts_with(' ')) { value.remove_prefix(1); }
			if (field == "event") {
				event_.assign(value);
			} else if (field == "data") {
				if (data_.size() + value.size() > max_event_bytes) { return fail_client(ClientFault::Protocol, "SSE data exceeded max_event_bytes"); }
				data_.append(value);
				data_.push_back('\n');
			}
			line_.clear();
		}
		return events;
	}

private:
	enum class CrState : std::uint8_t { None, SawCr };
	std::string line_;
	std::string event_;
	std::string data_;
	CrState after_cr_ = CrState::None;
};

[[nodiscard]] auto parse_response_head(std::string_view text) -> core::Result<ClientResponseHead, ClientError> {
	constexpr std::string_view prefix = "HTTP/1.1 ";
	if (text.empty()) { return fail_client(ClientFault::Protocol, "empty HTTP response head"); }
	auto const status_line = next_line(text);
	if (!status_line.starts_with(prefix) || status_line.size() < prefix.size() + 3 ||
	    (status_line.size() > prefix.size() + 3 && status_line[prefix.size() + 3] != ' ')) {
		return fail_client(ClientFault::Protocol, "malformed HTTP status line");
	}
	auto const code = parse_decimal_size(status_line.substr(prefix.size(), 3));
	if (!code || *code < 100 || *code > 599) { return fail_client(ClientFault::Protocol, "unsupported HTTP status code"); }
	auto lengths = std::size_t{0};
	auto length_str = std::string_view{};
	auto transfer = std::optional<std::string_view>{};
	auto content_type = std::string{};
	while (!text.empty()) {
		auto const line = next_line(text);
		auto const colon = line.find(':');
		if (colon == std::string_view::npos || colon == 0) { return fail_client(ClientFault::Protocol, "malformed HTTP response header"); }
		auto const name = line.substr(0, colon);
		auto const value = trim_ows(line.substr(colon + 1));
		if (core::equal_ascii_fold(name, "Content-Length")) { ++lengths; length_str = value; }
		else if (core::equal_ascii_fold(name, "Transfer-Encoding")) { transfer = last_element(value); }
		else if (core::equal_ascii_fold(name, "Content-Type")) { content_type.assign(value); }
	}
	auto const status = core::narrow<std::uint16_t>(*code);
	if (transfer) {
		if (lengths != 0 || !core::equal_ascii_fold(*transfer, "chunked")) { return fail_client(ClientFault::Protocol, "unsupported Transfer-Encoding"); }
		return ClientResponseHead{.status = status, .framing = ChunkedFraming{}, .content_type = std::move(content_type)};
	}
	if (lengths > 1) { return fail_client(ClientFault::Protocol, "duplicate Content-Length headers"); }
	if (lengths == 1) {
		auto const len = parse_decimal_size(length_str);
		if (!len) { return fail_client(ClientFault::Protocol, "invalid Content-Length header"); }
		return ClientResponseHead{.status = status, .framing = ContentLengthFraming{.length = *len}, .content_type = std::move(content_type)};
	}
	return ClientResponseHead{.status = status, .framing = CloseDelimitedFraming{}, .content_type = std::move(content_type)};
}

/** Incremental nonblocking HTTP/1.1 response parser yielding unframed body slices as bytes arrive. */
export class HttpResponseParser {
public:
	struct Fed { std::string body; BodyExtent extent; };
	[[nodiscard]] auto head() const -> std::optional<ClientResponseHead const&> {
		return head_ ? std::optional<ClientResponseHead const&>{*head_} : std::nullopt;
	}

	[[nodiscard]] auto feed(std::string_view bytes) -> core::Result<Fed, ClientError> {
		while (auto const heading = core::alternative<Heading>(stage_)) {
			heading->held.append(bytes);
			bytes = {};
			auto const end = heading->held.find("\r\n\r\n");
			if (end == std::string::npos) {
				if (heading->held.size() >= max_head_bytes) { return fail_client(ClientFault::Protocol, "HTTP response head exceeded bound"); }
				return Fed{.body = {}, .extent = BodyExtent::Open};
			}
			if (end + 4 > max_head_bytes) { return fail_client(ClientFault::Protocol, "HTTP response head exceeded bound"); }
			auto parsed = parse_response_head(std::string_view{heading->held}.substr(0, end));
			if (!parsed) { return std::unexpected(parsed.error()); }
			if (parsed->status < 200) { heading->held.erase(0, end + 4); continue; }
			auto const rest = heading->held.substr(end + 4);
			head_ = std::move(*parsed);
			stage_ = core::match(
			    head_->framing,
			    [](ContentLengthFraming s) -> Stage { return s.length == 0 ? Stage{Done{}} : Stage{Counting{.remaining = s.length}}; },
			    [](ChunkedFraming const&) -> Stage { return Chunking{.decoder = {}}; },
			    [](CloseDelimitedFraming const&) -> Stage { return UntilClose{}; });
			return feed_body(rest);
		}
		return feed_body(bytes);
	}

	[[nodiscard]] auto on_eof() -> core::Result<BodyExtent, ClientError> {
		if (std::holds_alternative<Done>(stage_)) { return BodyExtent::Complete; }
		if (std::holds_alternative<UntilClose>(stage_)) { stage_ = Done{}; return BodyExtent::Complete; }
		return fail_client(ClientFault::Disconnected, "server closed connection before response completed");
	}

private:
	struct Heading { std::string held; };
	struct Counting { std::uint64_t remaining; };
	struct Chunking { ChunkDecoder decoder; };
	struct UntilClose {};
	struct Done {};
	using Stage = std::variant<Heading, Counting, Chunking, UntilClose, Done>;

	[[nodiscard]] auto feed_body(std::string_view bytes) -> core::Result<Fed, ClientError> {
		return core::match(
		    stage_,
		    [this, bytes](Counting& c) -> core::Result<Fed, ClientError> {
			    auto const take = core::narrow<std::size_t>(std::min<std::uint64_t>(c.remaining, bytes.size()));
			    auto body = std::string{bytes.substr(0, take)};
			    c.remaining -= take;
			    if (c.remaining == 0) { stage_ = Done{}; }
			    if (take != bytes.size()) { return fail_client(ClientFault::Protocol, "trailing bytes after Content-Length response"); }
			    return Fed{.body = std::move(body), .extent = std::holds_alternative<Done>(stage_) ? BodyExtent::Complete : BodyExtent::Open};
		    },
		    [this, bytes](Chunking& c) -> core::Result<Fed, ClientError> {
			    auto decoded = c.decoder.feed(bytes);
			    if (!decoded) { return std::unexpected(decoded.error()); }
			    if (decoded->consumed != bytes.size()) { return fail_client(ClientFault::Protocol, "trailing bytes after chunked response"); }
			    if (decoded->extent == BodyExtent::Complete) { stage_ = Done{}; }
			    return Fed{.body = std::move(decoded->data), .extent = decoded->extent};
		    },
		    [bytes](UntilClose const&) -> core::Result<Fed, ClientError> { return Fed{.body = std::string{bytes}, .extent = BodyExtent::Open}; },
		    [bytes](auto const&) -> core::Result<Fed, ClientError> {
			    if (!bytes.empty()) { return fail_client(ClientFault::Protocol, "trailing bytes after completed HTTP response"); }
			    return Fed{.body = {}, .extent = BodyExtent::Complete};
		    });
	}

	std::optional<ClientResponseHead> head_;
	Stage stage_ = Heading{.held = {}};
};

enum class DeadlineMode : std::uint8_t { Fixed, Rolling };
enum class StepOutcome : std::uint8_t { Continue, Finished };

template<class OnPiece>
[[nodiscard]] auto drive_client(net::Endpoint endpoint, ClientRequest const& request, std::chrono::milliseconds timeout,
                                DeadlineMode deadline_mode, OnPiece on_piece) -> core::Result<ClientResponseHead, ClientError> {
	core::invariant(timeout > std::chrono::milliseconds::zero());
	auto poller = net::Poller::open();
	if (!poller) { return fail_client_net(poller.error()); }
	auto sock = net::Socket::connect(endpoint);
	if (!sock) { return fail_client_net(sock.error()); }
	auto req = request;
	if (req.host.empty()) { req.host = format_endpoint(endpoint); }
	auto const wire = format_http_request(req);
	auto sent = std::size_t{0};
	auto parser = HttpResponseParser{};
	auto recv_buf = std::make_unique<std::array<char, max_stream_buffer_bytes>>();
	auto deadline = net::Clock::now() + timeout;
	auto const touch = [&] { if (deadline_mode == DeadlineMode::Rolling) { deadline = net::Clock::now() + timeout; } };

	for (;;) {
		while (sent < wire.size()) {
			auto const res = sock->send(std::string_view{wire}.substr(sent));
			if (auto const xfer = core::alternative<net::Transferred>(res)) { sent += xfer->count; touch(); continue; }
			if (std::holds_alternative<net::WouldBlock>(res)) { break; }
			return fail_client(ClientFault::Disconnected, "connection closed while sending HTTP request");
		}
		for (;;) {
			auto const recv = sock->receive(*recv_buf);
			if (auto const xfer = core::alternative<net::Transferred>(recv)) {
				touch();
				auto fed = parser.feed(std::string_view{recv_buf->data(), xfer->count});
				if (!fed) { return std::unexpected(fed.error()); }
				if (auto const head = parser.head()) {
					auto const step = on_piece(*head, std::string_view{fed->body}, fed->extent);
					if (!step) { return std::unexpected(step.error()); }
					if (*step == StepOutcome::Finished) { return *head; }
				}
				continue;
			}
			if (std::holds_alternative<net::EndOfStream>(recv)) {
				if (auto const eof = parser.on_eof(); !eof) { return std::unexpected(eof.error()); }
				auto const& head = parser.head().value();
				if (auto const step = on_piece(head, std::string_view{}, BodyExtent::Complete); !step) { return std::unexpected(step.error()); }
				return head;
			}
			if (std::holds_alternative<net::Broken>(recv)) { return fail_client(ClientFault::Disconnected, "connection reset"); }
			break;
		}
		if (net::Clock::now() >= deadline) { return fail_client(ClientFault::Timeout, std::format("HTTP timed out after {} ms", timeout.count())); }
		auto const interest = sent < wire.size() ? net::Interest::ReadWrite : net::Interest::Read;
		if (auto const w = poller->watch(*sock, 1, interest); !w) { return fail_client_net(w.error()); }
		if (auto const f = poller->wait_until(deadline); !f) { return fail_client_net(f.error()); }
	}
}

/** Sends one HTTP/1.1 request and collects the complete unframed response body (up to `max_response_body_bytes`). */
export [[nodiscard]] auto send_request(net::Endpoint endpoint, ClientRequest const& request, std::chrono::milliseconds timeout)
    -> core::Result<ClientResponse, ClientError> {
	auto body = std::string{};
	auto head = drive_client(endpoint, request, timeout, DeadlineMode::Fixed,
	                         [&body](ClientResponseHead const&, std::string_view piece, BodyExtent extent) -> core::Result<StepOutcome, ClientError> {
		                         if (body.size() + piece.size() > max_response_body_bytes) {
			                         return fail_client(ClientFault::BodyTooLarge, "HTTP response body exceeded max_response_body_bytes");
		                         }
		                         body.append(piece);
		                         return extent == BodyExtent::Complete ? StepOutcome::Finished : StepOutcome::Continue;
	                         });
	if (!head) { return std::unexpected(head.error()); }
	return ClientResponse{.head = std::move(*head), .body = std::move(body)};
}

export template<class Fn>
concept SseHandler = std::invocable<Fn&, SseMessage const&> &&
                     (std::is_void_v<std::invoke_result_t<Fn&, SseMessage const&>> ||
                      std::same_as<std::invoke_result_t<Fn&, SseMessage const&>, StreamControl>);

/** Streams an HTTP/1.1 SSE response, invoking `on_event` per dispatched `SseMessage` (including `[DONE]`). */
export template<SseHandler Fn>
[[nodiscard]] auto stream_sse(net::Endpoint endpoint, ClientRequest const& request, std::chrono::milliseconds timeout, Fn on_event)
    -> core::Result<ClientResponseHead, ClientError> {
	auto sse = SseDecoder{};
	auto error_body = std::string{};
	return drive_client(
	    endpoint, request, timeout, DeadlineMode::Rolling,
	    [&](ClientResponseHead const& head, std::string_view piece, BodyExtent extent) -> core::Result<StepOutcome, ClientError> {
		    if (head.status != std::to_underlying(StatusCode::Ok)) {
			    if (error_body.size() + piece.size() > max_response_body_bytes) {
				    return fail_client(ClientFault::BodyTooLarge, "HTTP error body exceeded max_response_body_bytes");
			    }
			    error_body.append(piece);
			    if (extent == BodyExtent::Complete) {
				    return std::unexpected(
				        ClientError{.fault = ClientFault::UnexpectedStatus, .http_status = head.status, .detail = std::move(error_body)});
			    }
			    return StepOutcome::Continue;
		    }
		    if (!head.is_sse()) { return fail_client(ClientFault::Protocol, "expected text/event-stream response"); }
		    if (!piece.empty()) {
			    auto events = sse.feed(piece);
			    if (!events) { return std::unexpected(events.error()); }
			    for (auto const& msg : *events) {
				    if constexpr (std::is_void_v<std::invoke_result_t<Fn&, SseMessage const&>>) {
					    std::invoke(on_event, msg);
				    } else if (std::invoke(on_event, msg) == StreamControl::Stop) {
					    return StepOutcome::Finished;
				    }
			    }
		    }
		    return extent == BodyExtent::Complete ? StepOutcome::Finished : StepOutcome::Continue;
	    });
}

}
