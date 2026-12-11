// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:server;

import std;
import engine.core;
import engine.net;
import :connections;
import :exchange;
import :types;
import :write;

namespace engine::http {

// @limitKind derived: `2 * max_connections` (one submit/update and one cancel per open connection).
export inline constexpr std::size_t max_posted_messages = 2 * max_connections;
static_assert(max_posted_messages == 256);

export template<std::movable Message, BodyBounds B>
class Server;

/** Owner-thread reply capability handed to a `Service` during `deliver` and `drained`. */
export template<BodyBounds B>
class Port {
public:
	Port(Port const&) = delete;
	auto operator=(Port const&) -> Port& = delete;
	Port(Port&&) = delete;
	auto operator=(Port&&) -> Port& = delete;
	~Port() = default;

	[[nodiscard]] auto respond(Exchange exchange, Response const& response) -> Delivery { return connections_.respond(exchange, response); }
	[[nodiscard]] auto open_stream(Exchange exchange) -> Delivery { return connections_.open_stream(exchange); }
	[[nodiscard]] auto send(Exchange exchange, Event const& event) -> Flow { return connections_.send(exchange, event); }
	[[nodiscard]] auto finish(Exchange exchange) -> Delivery { return connections_.finish(exchange); }

private:
	explicit Port(Connections<B>& connections) : connections_{connections} {}
	Connections<B>& connections_;
	template<std::movable, BodyBounds>
	friend class Server;
};

/** Bounded nonblocking application callbacks invoked on the server's owner thread. */
export template<class S, class Message, BodyBounds B>
concept Service = requires(S& service, Exchange exchange, Request<B> request, Message message, Port<B>& port) {
	{ service.serve(exchange, std::move(request)) } -> std::same_as<Answer>;
	{ service.deliver(std::move(message), port) } -> std::same_as<void>;
	{ service.drained(exchange, port) } -> std::same_as<void>;
	{ service.abandoned(exchange) } -> std::same_as<void>;
};

export enum class Turn : std::uint8_t { Running, Stopped };

export template<class Message>
using Poster = net::Poster<Message, max_posted_messages>;

/** Owner-driven HTTP/1.1 server: first stop drains in-flight exchanges, second stop closes everything immediately. */
export template<std::movable Message, BodyBounds B>
class Server {
public:
	using Mailbox = net::Mailbox<Message, max_posted_messages>;

	[[nodiscard]] static auto open(ServerConfig config) -> core::Result<Server, net::NetError> {
		auto connections = Connections<B>::open(config);
		if (!connections) {
			return std::unexpected(connections.error());
		}
		auto mailbox = std::make_unique<Mailbox>(connections->waker());
		return Server{std::move(*connections), std::move(mailbox)};
	}

	[[nodiscard]] auto port() const -> std::uint16_t { return connections_.port(); }
	[[nodiscard]] auto poster() -> Poster<Message> { return Poster<Message>{*mailbox_}; }
	[[nodiscard]] auto stop_on_signals() -> core::Result<void, net::NetError> { return connections_.stop_on_signals(); }

	auto stop() -> void {
		if (!connections_.stopping()) {
			connections_.begin_stop();
		}
	}

	template<Service<Message, B> S>
	[[nodiscard]] auto run(S& service) -> core::Result<void, net::NetError> {
		for (;;) {
			auto const turned = turn(service, std::nullopt);
			if (!turned) {
				return std::unexpected(turned.error());
			}
			if (*turned == Turn::Stopped) {
				return {};
			}
		}
	}

	template<Service<Message, B> S>
	[[nodiscard]] auto turn(S& service, std::optional<net::Deadline> until) -> core::Result<Turn, net::NetError> {
		if (connections_.stopping() && connections_.idle()) {
			return Turn::Stopped;
		}
		auto const facts = connections_.wait(until);
		if (!facts) {
			return std::unexpected(facts.error());
		}
		auto const view = facts->view();
		auto const stops =
		    std::ranges::count_if(view, [](net::Fact const& fact) { return std::holds_alternative<net::StopRequested>(fact); });
		if (stops > 0) {
			if (connections_.stopping() || stops > 1) {
				while (!connections_.idle()) {
					if (auto const abandoned = connections_.close_any()) {
						service.abandoned(*abandoned);
					}
				}
				return Turn::Stopped;
			}
			connections_.begin_stop();
		}

		auto const now = net::Clock::now();
		connections_.expire(now);
		auto port = Port<B>{connections_};
		for (auto const& fact : view) {
			if (std::holds_alternative<net::Woken>(fact)) {
				mailbox_->drain([&service, &port](Message&& message) { service.deliver(std::move(message), port); });
			} else if (auto const ready = core::alternative<net::Ready>(fact)) {
				if (auto accepted = connections_.ready(*ready, now); !accepted) {
					return std::unexpected(accepted.error());
				}
			}
		}
		while (auto notice = connections_.next_notice(now)) {
			core::match(
			    *notice,
			    [&](Arrived<B>& arrived) { connections_.answer(arrived.exchange, service.serve(arrived.exchange, std::move(arrived.request))); },
			    [&](Abandoned const& abandoned) { service.abandoned(abandoned.exchange); },
			    [&](Drained const& drained) { service.drained(drained.exchange, port); });
		}
		if (connections_.stopping() && connections_.idle()) {
			return Turn::Stopped;
		}
		if (auto listening = connections_.listen(); !listening) {
			return std::unexpected(listening.error());
		}
		return Turn::Running;
	}

private:
	Server(Connections<B> connections, std::unique_ptr<Mailbox> mailbox)
	    : connections_{std::move(connections)}, mailbox_{std::move(mailbox)} {}

	Connections<B> connections_;
	std::unique_ptr<Mailbox> mailbox_;
};

}
