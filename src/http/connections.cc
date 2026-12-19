// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:connections;

import std;
import engine.core;
import engine.handle;
import engine.net;
import :exchange;
import :inbound;
import :types;
import :write;

namespace engine::http {

// @limitKind provisional: 128 concurrent TCP connections (~9 MiB static slot buffers; headroom above c=64 bar).
export inline constexpr std::size_t max_connections = 128;
// @limitKind provisional: 2s lingering-close drain window after `shutdown(SHUT_WR)` to avoid TCP RST (RFC 9112 §9.6).
export inline constexpr auto linger_duration = std::chrono::seconds{2};

enum class Backpressure : std::uint8_t { Clear, Owed };
enum class Queued : std::uint8_t { No, Yes };
enum class Mode : std::uint8_t { Serving, Stopping };
enum class Listening : std::uint8_t { Unwatched, Watched };
enum class Flush : std::uint8_t { Open, Broken };
enum class Intake : std::uint8_t { Quiet, Progressed, Ended };

struct Idle { net::Deadline read_by; };
struct Awaiting { std::uint32_t sequence; RequestId id; Persistence persistence; };
struct Streaming { std::uint32_t sequence; Persistence persistence; Backpressure backpressure; };
struct Flushing { Persistence persistence; };
struct Lingering { net::Deadline until; };
using Phase = std::variant<Idle, Awaiting, Streaming, Flushing, Lingering>;

template<BodyBounds B>
struct Connection {
	net::Socket socket;
	Inbound<B> inbound;
	Outbound outbound;
	Phase phase;
	std::optional<net::Deadline> write_by;
	std::uint32_t sequence;
	Queued queued;
};

template<BodyBounds B> struct Arrived { Exchange exchange; Request<B> request; };
struct Abandoned { Exchange exchange; };
struct Drained { Exchange exchange; };
template<BodyBounds B> using Notice = std::variant<Arrived<B>, Abandoned, Drained>;

constexpr std::uint64_t listener_token = 0;
// @limitKind derived: fills every remaining owner-token bit below `net::token_limit` beyond slot index bits (63 - 7 = 56).
constexpr std::uint8_t generation_bits =
    core::narrow<std::uint8_t>(std::bit_width(net::token_limit - 1) - std::bit_width(max_connections - 1));
// @limitKind provisional: 100ms listener re-arm backoff on transient `accept(2)` exhaustion.
constexpr auto accept_backoff = std::chrono::milliseconds{100};
constexpr std::size_t drain_mark = max_stream_buffer_bytes - max_buffered_event_bytes - stream_end.size();

template<BodyBounds B>
using Table = handle::Table<Connection<B>, ConnectionHandle, max_connections, generation_bits>;

static_assert(std::bit_width(max_connections - 1) + generation_bits == 63);
static_assert(((Table<BodyBounds{.bytes = 1, .padding = 0}>::generation_limit << Table<BodyBounds{.bytes = 1, .padding = 0}>::index_bits) |
               (max_connections - 1)) < net::token_limit);

template<BodyBounds B>
[[nodiscard]] auto deadline_of(Connection<B> const& conn) -> std::optional<net::Deadline> {
	auto const phase = core::match(
	    conn.phase,
	    [](Idle const& s) -> std::optional<net::Deadline> { return s.read_by; },
	    [](Lingering const& s) -> std::optional<net::Deadline> { return s.until; },
	    [](auto const&) -> std::optional<net::Deadline> { return std::nullopt; });
	return phase && conn.write_by ? std::optional{std::min(*phase, *conn.write_by)} : (phase ? phase : conn.write_by);
}

template<BodyBounds B>
[[nodiscard]] auto reads(Connection<B> const& conn) -> bool {
	return !std::holds_alternative<Flushing>(conn.phase) && !conn.inbound.full();
}

[[nodiscard]] auto abandonment(ConnectionHandle handle, Phase const& phase) -> std::optional<Exchange> {
	return core::match(
	    phase,
	    [handle](Awaiting const& s) -> std::optional<Exchange> { return Exchange{.connection = handle, .sequence = s.sequence}; },
	    [handle](Streaming const& s) -> std::optional<Exchange> { return Exchange{.connection = handle, .sequence = s.sequence}; },
	    [](auto const&) -> std::optional<Exchange> { return std::nullopt; });
}

/** Single-threaded owner-driven connection table and protocol state machine. */
template<BodyBounds B>
class Connections {
public:
	[[nodiscard]] static auto open(ServerConfig config) -> core::Result<Connections, net::NetError> {
		core::invariant(config.read_timeout > std::chrono::milliseconds::zero());
		core::invariant(config.write_timeout > std::chrono::milliseconds::zero());
		auto poller = net::Poller::open();
		if (!poller) {
			return std::unexpected(poller.error());
		}
		auto listener = net::Listener::open(config.endpoint);
		if (!listener) {
			return std::unexpected(listener.error());
		}
		if (auto watched = poller->watch(*listener, listener_token); !watched) {
			return std::unexpected(watched.error());
		}
		return Connections{config, std::move(*poller), std::move(*listener)};
	}

	[[nodiscard]] auto port() const -> std::uint16_t { return port_; }
	[[nodiscard]] auto waker() const -> net::Waker { return poller_.waker(); }
	[[nodiscard]] auto stop_on_signals() -> core::Result<void, net::NetError> { return poller_.stop_on_signals(); }
	[[nodiscard]] auto stopping() const -> bool { return mode_ == Mode::Stopping; }
	[[nodiscard]] auto idle() const -> bool { return table_->live_count() == 0; }

	[[nodiscard]] auto wait(std::optional<net::Deadline> until) -> core::Result<net::Facts, net::NetError> {
		auto deadline = until;
		auto const consider = [&deadline](std::optional<net::Deadline> c) {
			if (c && (!deadline || *c < *deadline)) {
				deadline = c;
			}
		};
		for (auto const handle : table_->handles()) {
			consider(deadline_of(slot(handle)));
		}
		consider(accept_after_);
		return poller_.wait_until(deadline);
	}

	auto expire(net::Deadline now) -> void {
		for (auto const handle : table_->handles()) {
			if (auto const deadline = deadline_of(slot(handle)); deadline && *deadline <= now) {
				enqueue(handle);
			}
		}
		if (accept_after_ && *accept_after_ <= now) {
			accept_after_.reset();
		}
	}

	[[nodiscard]] auto ready(net::Ready fact, net::Deadline now) -> core::Result<void, net::NetError> {
		if (fact.token == listener_token) {
			listening_ = Listening::Unwatched;
			return accept_all(now);
		}
		auto const handle = ConnectionHandle{.bits = fact.token};
		if (table_->try_get(handle)) {
			enqueue(handle);
		}
		return {};
	}

	[[nodiscard]] auto next_notice(net::Deadline now) -> std::optional<Notice<B>> {
		while (pending_count_ > 0) {
			auto const handle = pending_[pending_head_];
			pending_head_ = (pending_head_ + 1) % pending_.size();
			--pending_count_;
			if (auto found = table_->try_get(handle)) {
				found->queued = Queued::No;
				if (auto notice = advance(handle, now)) {
					return notice;
				}
			}
		}
		return std::nullopt;
	}

	[[nodiscard]] auto listen() -> core::Result<void, net::NetError> {
		if (mode_ == Mode::Stopping || !listener_ || listening_ == Listening::Watched || accept_after_ ||
		    table_->live_count() == max_connections) {
			return {};
		}
		if (auto watched = poller_.watch(*listener_, listener_token); !watched) {
			return std::unexpected(watched.error());
		}
		listening_ = Listening::Watched;
		return {};
	}

	auto begin_stop() -> void {
		mode_ = Mode::Stopping;
		listener_.reset();
		// Collect handles first because closing mutates the live table.
		auto const idle_handles =
		    table_->handles() | std::views::filter([this](ConnectionHandle h) { return std::holds_alternative<Idle>(slot(h).phase); }) |
		    std::ranges::to<std::vector>();
		for (auto const handle : idle_handles) {
			std::ignore = close(handle);
		}
	}

	[[nodiscard]] auto close_any() -> std::optional<Exchange> {
		auto handles = table_->handles();
		core::invariant(!std::ranges::empty(handles));
		return close(*handles.begin());
	}

	auto answer(Exchange exchange, Answer reply) -> void {
		core::match(
		    reply,
		    [this, exchange](Response const& response) { core::invariant(respond(exchange, response) == Delivery::Accepted); },
		    [this, exchange](OpenStream const&) { core::invariant(open_stream(exchange) == Delivery::Accepted); },
		    [](Deferred const&) {});
	}

	[[nodiscard]] auto respond(Exchange exchange, Response const& response) -> Delivery {
		auto found = find(exchange);
		if (!found) {
			return Delivery::Gone;
		}
		auto const awaiting = core::alternative<Awaiting>(found->phase);
		core::invariant(awaiting.has_value());
		auto const persistence = awaiting->persistence;
		found->outbound.hold(response.body.size() <= max_response_body_bytes ? encode_response(response, persistence, awaiting->id)
		                                                                     : encode_oversized(persistence, awaiting->id));
		found->phase = Flushing{.persistence = persistence};
		enqueue(exchange.connection);
		return Delivery::Accepted;
	}

	[[nodiscard]] auto open_stream(Exchange exchange) -> Delivery {
		auto found = find(exchange);
		if (!found) {
			return Delivery::Gone;
		}
		auto const awaiting = core::alternative<Awaiting>(found->phase);
		core::invariant(awaiting.has_value());
		auto const persistence = awaiting->persistence;
		found->outbound.append(encode_stream_head(persistence, awaiting->id));
		found->phase = Streaming{.sequence = exchange.sequence, .persistence = persistence, .backpressure = Backpressure::Clear};
		enqueue(exchange.connection);
		return Delivery::Accepted;
	}

	[[nodiscard]] auto send(Exchange exchange, Event const& event) -> Flow {
		auto found = find(exchange);
		if (!found) {
			return Flow::Gone;
		}
		auto const streaming = core::alternative<Streaming>(found->phase);
		core::invariant(streaming.has_value() && event.data.size() <= max_event_bytes);
		auto& outbound = found->outbound;
		auto const full = [&] {
			streaming->backpressure = Backpressure::Owed;
			return Flow::Full;
		};
		if (outbound.holding()) { return full(); }
		auto const size = EventSize{.payload = event_payload_size(event)};
		if (size.framed() <= max_buffered_event_bytes) {
			if (size.framed() + stream_end.size() > outbound.room()) { return full(); }
			outbound.emplace(size.framed(), [&event, size](std::span<char> into) { encode_event(event, size, into); });
		} else {
			outbound.hold(encode_alone(event, size));
		}
		enqueue(exchange.connection);
		return Flow::Accepted;
	}

	[[nodiscard]] auto finish(Exchange exchange) -> Delivery {
		auto found = find(exchange);
		if (!found) {
			return Delivery::Gone;
		}
		auto const streaming = core::alternative<Streaming>(found->phase);
		core::invariant(streaming.has_value());
		found->outbound.append_last(stream_end);
		found->phase = Flushing{.persistence = streaming->persistence};
		enqueue(exchange.connection);
		return Delivery::Accepted;
	}

private:
	Connections(ServerConfig config, net::Poller poller, net::Listener listener)
	    : config_{config}, poller_{std::move(poller)}, port_{listener.port()}, listener_{std::move(listener)},
	      table_{std::make_unique<Table<B>>()}, ids_{config.id_seed} {}

	[[nodiscard]] auto slot(ConnectionHandle handle) -> Connection<B>& { return table_->get(handle); }

	[[nodiscard]] auto find(Exchange exchange) -> std::optional<Connection<B>&> {
		auto found = table_->try_get(exchange.connection);
		return found && found->sequence == exchange.sequence ? found : std::nullopt;
	}

	auto enqueue(ConnectionHandle handle) -> void {
		auto& conn = slot(handle);
		if (conn.queued == Queued::Yes) {
			return;
		}
		core::invariant(pending_count_ < pending_.size());
		conn.queued = Queued::Yes;
		pending_[(pending_head_ + pending_count_++) % pending_.size()] = handle;
	}

	[[nodiscard]] auto close(ConnectionHandle handle) -> std::optional<Exchange> {
		auto const abandoned = abandonment(handle, slot(handle).phase);
		table_->release(handle);
		return abandoned;
	}

	[[nodiscard]] auto closed(ConnectionHandle handle) -> std::optional<Notice<B>> {
		auto const abandoned = close(handle);
		return abandoned ? std::optional<Notice<B>>{Abandoned{.exchange = *abandoned}} : std::nullopt;
	}

	[[nodiscard]] auto accept_all(net::Deadline now) -> core::Result<void, net::NetError> {
		while (mode_ == Mode::Serving && listener_ && table_->live_count() < max_connections) {
			auto accepted = listener_->accept();
			if (!accepted) {
				if (accepted.error().retry() == core::Retry::Transient) {
					accept_after_ = now + accept_backoff;
					return {};
				}
				return std::unexpected(accepted.error());
			}
			if (!*accepted) {
				return {};
			}
			if (auto const inserted = table_->insert(Connection<B>{.socket = std::move(**accepted),
			                                                       .inbound = {},
			                                                       .outbound = {},
			                                                       .phase = Idle{.read_by = now + config_.read_timeout},
			                                                       .write_by = std::nullopt,
			                                                       .sequence = 0,
			                                                       .queued = Queued::No})) {
				enqueue(*inserted);
			}
		}
		return {};
	}

	[[nodiscard]] auto receive(Connection<B>& conn) -> Intake {
		auto progressed = false;
		while (reads(conn)) {
			auto const received = conn.socket.receive(conn.inbound.space());
			if (auto const moved = core::alternative<net::Transferred>(received)) {
				conn.inbound.commit(moved->count);
				if (std::holds_alternative<Lingering>(conn.phase)) {
					conn.inbound.discard();
				}
				progressed = true;
				continue;
			}
			if (std::holds_alternative<net::WouldBlock>(received)) {
				break;
			}
			return Intake::Ended;
		}
		return progressed ? Intake::Progressed : Intake::Quiet;
	}

	[[nodiscard]] auto flush(Connection<B>& conn) const -> Flush {
		auto progressed = false;
		while (!conn.outbound.empty()) {
			auto const sent = conn.socket.send(conn.outbound.front());
			if (auto const moved = core::alternative<net::Transferred>(sent)) {
				conn.outbound.consume(moved->count);
				progressed = true;
				continue;
			}
			if (std::holds_alternative<net::WouldBlock>(sent)) {
				break;
			}
			return Flush::Broken;
		}
		if (conn.outbound.empty()) {
			conn.write_by.reset();
		} else if (progressed || !conn.write_by) {
			// A large event can take time to encode before its first send. Count stalls from actual progress.
			conn.write_by = net::Clock::now() + config_.write_timeout;
		}
		return Flush::Open;
	}

	[[nodiscard]] auto advance(ConnectionHandle handle, net::Deadline now) -> std::optional<Notice<B>> {
		for (;;) {
			auto& conn = slot(handle);
			if (auto const deadline = deadline_of(conn); deadline && *deadline <= now) {
				return closed(handle);
			}
			if (!conn.outbound.empty() && flush(conn) == Flush::Broken) {
				return closed(handle);
			}
			if (auto const streaming = core::alternative<Streaming>(conn.phase);
			    streaming && streaming->backpressure == Backpressure::Owed && !conn.outbound.holding() &&
			    conn.outbound.queued() <= drain_mark) {
				streaming->backpressure = Backpressure::Clear;
				enqueue(handle);
				return Drained{.exchange = Exchange{.connection = handle, .sequence = streaming->sequence}};
			}
			if (auto const flushing = core::alternative<Flushing>(conn.phase); flushing && conn.outbound.empty()) {
				if (flushing->persistence == Persistence::KeepAlive && mode_ == Mode::Serving) {
					conn.phase = Idle{.read_by = now + config_.read_timeout};
				} else {
					conn.socket.shut_write();
					conn.inbound.discard();
					conn.phase = Lingering{.until = now + linger_duration};
				}
				continue;
			}
			auto const intake = receive(conn);
			if (intake == Intake::Ended) {
				return closed(handle);
			}
			if (std::holds_alternative<Idle>(conn.phase)) {
				auto assembly = conn.inbound.assemble();
				if (auto const assembled = core::alternative<Assembled<B>>(assembly)) {
					++conn.sequence;
					auto id = assembled->client_id ? std::move(*assembled->client_id) : ids_.issue();
					auto const persistence = mode_ == Mode::Serving ? assembled->persistence : Persistence::Close;
					conn.phase = Awaiting{.sequence = conn.sequence, .id = id, .persistence = persistence};
					enqueue(handle);
					return Arrived<B>{.exchange = Exchange{.connection = handle, .sequence = conn.sequence},
					                  .request = Request<B>{.id = std::move(id), .route = std::move(assembled->route)}};
				}
				if (std::holds_alternative<Continue>(assembly)) {
					conn.outbound.append(interim_continue);
					continue;
				}
				if (auto const refused = core::alternative<Refused>(assembly)) {
					conn.outbound.hold(encode_refusal(refused->error, ids_.issue()));
					conn.phase = Flushing{.persistence = Persistence::Close};
					continue;
				}
			}
			if (intake == Intake::Quiet) {
				auto const read = reads(conn);
				auto const write = !conn.outbound.empty();
				if (!read && !write) {
					return std::nullopt;
				}
				auto const interest = read && write ? net::Interest::ReadWrite : (read ? net::Interest::Read : net::Interest::Write);
				return poller_.watch(conn.socket, handle.bits, interest) ? std::nullopt : closed(handle);
			}
		}
	}

	ServerConfig config_;
	net::Poller poller_;
	std::uint16_t port_;
	std::optional<net::Listener> listener_;
	Listening listening_ = Listening::Watched;
	std::optional<net::Deadline> accept_after_;
	std::unique_ptr<Table<B>> table_;
	std::array<ConnectionHandle, max_connections> pending_{};
	std::size_t pending_head_ = 0;
	std::size_t pending_count_ = 0;
	IdIssuer ids_;
	Mode mode_ = Mode::Serving;
};

}
