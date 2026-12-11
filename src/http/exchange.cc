// SPDX-License-Identifier: AGPL-3.0-only
export module engine.http:exchange;

import std;
import engine.net;
import :types;
import :write;

namespace engine::http {

/** Generational handle to one connection slot in the server's table. */
export struct ConnectionHandle { std::uint64_t bits; [[nodiscard]] constexpr auto operator<=>(ConnectionHandle const&) const = default; };

/** Value-type identity of one request/response exchange on a connection; safe to pass across threads. */
export struct Exchange {
	ConnectionHandle connection;
	std::uint32_t sequence;
	[[nodiscard]] constexpr auto operator<=>(Exchange const&) const = default;
};

export struct OpenStream { [[nodiscard]] constexpr auto operator==(OpenStream const&) const -> bool = default; };
export struct Deferred { [[nodiscard]] constexpr auto operator==(Deferred const&) const -> bool = default; };
export using Answer = std::variant<Response, OpenStream, Deferred>;

export enum class Delivery : std::uint8_t { Accepted, Gone };
export enum class Flow : std::uint8_t { Accepted, Full, Gone };

export struct ServerConfig {
	net::Endpoint endpoint;
	std::chrono::milliseconds read_timeout;
	std::chrono::milliseconds write_timeout;
	std::uint64_t id_seed;
};

}
