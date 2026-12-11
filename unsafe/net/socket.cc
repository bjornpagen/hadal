// SPDX-License-Identifier: AGPL-3.0-only
module;

// Portable Berkeley socket calls; platform-specific spellings live in `:wait`.
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

export module engine.net:socket;

import std;
import engine.core;
import engine.posix;
import :error;
import :wait;

namespace engine::net {

/** An IPv4 address in network order, most significant byte first. */
export using Address = std::array<std::uint8_t, 4>;
export inline constexpr Address loopback{127, 0, 0, 1};

export struct Endpoint {
	Address address;
	/** Zero asks the kernel for an ephemeral port; `Listener::port` reports the chosen one. */
	std::uint16_t port;
};

export struct Transferred {
	std::size_t count;
	[[nodiscard]] constexpr auto operator==(Transferred const&) const -> bool = default;
};

export struct WouldBlock {
	[[nodiscard]] constexpr auto operator==(WouldBlock const&) const -> bool = default;
};

export struct EndOfStream {
	[[nodiscard]] constexpr auto operator==(EndOfStream const&) const -> bool = default;
};

export struct Broken {
	std::int32_t code;
	[[nodiscard]] constexpr auto operator==(Broken const&) const -> bool = default;
};

export using Received = std::variant<Transferred, WouldBlock, EndOfStream, Broken>;
export using Sent = std::variant<Transferred, WouldBlock, Broken>;

/**
 * Listening socket accept-queue depth delegated to the kernel's published ceiling.
 * @limitKind published
 * @owner unsafe/net/socket.cc
 * @unit pending connections
 * @scope `listen(2)` backlog on the server's listening TCP socket
 * @constraint POSIX/BSD maximum listen backlog hint (`SOMAXCONN`, clamped by the kernel's `net.core.somaxconn`)
 * @source POSIX.1-2024 `<sys/socket.h>` `SOMAXCONN` / `listen(2)`
 * @quote "SOMAXCONN — The maximum backlog queue length."
 * @verified 2026-12-09
 */
constexpr int listen_backlog = SOMAXCONN;

[[nodiscard]] auto set_int_opt(int fd, int level, int option, int value) -> int {
	return ::setsockopt(fd, level, option, &value, sizeof value) < 0 ? errno : 0;
}

[[nodiscard]] auto configure_connection(int fd) -> int {
	if (auto const code = posix::set_nonblocking(fd); code != 0) {
		return code;
	}
	// Token streams are many small writes: Nagle's algorithm would delay each write for the previous ack.
	if (auto const code = set_int_opt(fd, IPPROTO_TCP, TCP_NODELAY, 1); code != 0) {
		return code;
	}
	return prepare_connection(fd);
}

[[nodiscard]] auto socket_address(Endpoint endpoint) -> ::sockaddr_in {
	auto address = ::sockaddr_in{};
	address.sin_family = AF_INET;
	address.sin_port = htons(endpoint.port);
	address.sin_addr.s_addr = std::bit_cast<std::uint32_t>(endpoint.address);
	return address;
}

export class Poller;

/** Connected, nonblocking stream socket with unique ownership. */
export class Socket {
public:
	Socket(Socket&&) noexcept = default;
	auto operator=(Socket&&) noexcept -> Socket& = default;
	Socket(Socket const&) = delete;
	auto operator=(Socket const&) -> Socket& = delete;
	~Socket() = default;

	[[nodiscard]] static auto connect(Endpoint endpoint) -> core::Result<Socket, NetError> {
		auto fd = posix::OwnedFd{open_stream_socket()};
		if (!fd.valid()) {
			return failed(Stage::Socket, errno);
		}
		auto const address = socket_address(endpoint);
		/* SAFETY: sockaddr_in -> sockaddr is the connect(2) ABI's aliasing rule */
		if (::connect(fd.get(), reinterpret_cast<::sockaddr const*>(&address), sizeof address) < 0) {
			return failed(Stage::Connect, errno);
		}
		if (auto const code = configure_connection(fd.get()); code != 0) {
			return failed(Stage::Option, code);
		}
		return Socket{std::move(fd)};
	}

	[[nodiscard]] auto receive(std::span<char> into) -> Received {
		// A zero-byte read returns zero, colliding with the kernel's end-of-stream spelling.
		core::invariant(!into.empty());
		for (;;) {
			auto const count = ::recv(fd_.get(), into.data(), into.size(), 0);
			if (count > 0) {
				return Transferred{.count = core::narrow<std::size_t>(count)};
			}
			if (count == 0) {
				return EndOfStream{};
			}
			if (errno == EINTR) {
				continue;
			}
			if (errno == EAGAIN || errno == EWOULDBLOCK) {
				return WouldBlock{};
			}
			return Broken{.code = errno};
		}
	}

	[[nodiscard]] auto send(std::span<char const> bytes) -> Sent {
		core::invariant(!bytes.empty());
		for (;;) {
			auto const count = send_some(fd_.get(), bytes);
			if (count > 0) {
				return Transferred{.count = core::narrow<std::size_t>(count)};
			}
			if (count < 0 && errno == EINTR) {
				continue;
			}
			if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
				return WouldBlock{};
			}
			return Broken{.code = count < 0 ? errno : 0};
		}
	}

	auto shut_write() -> void {
		std::ignore = ::shutdown(fd_.get(), SHUT_WR);
	}

	/** Closes with RST instead of orderly FIN. */
	auto abort() && -> void {
		auto const linger = ::linger{.l_onoff = 1, .l_linger = 0};
		std::ignore = ::setsockopt(fd_.get(), SOL_SOCKET, SO_LINGER, &linger, sizeof linger);
		fd_.reset();
	}

private:
	explicit Socket(posix::OwnedFd fd) : fd_{std::move(fd)} {}

	posix::OwnedFd fd_;
	friend class Listener;
	friend class Poller;
};

/** Nonblocking listening socket with unique ownership. */
export class Listener {
public:
	[[nodiscard]] static auto open(Endpoint endpoint) -> core::Result<Listener, NetError> {
		auto fd = posix::OwnedFd{open_stream_socket()};
		if (!fd.valid()) {
			return failed(Stage::Socket, errno);
		}
		if (auto const code = set_int_opt(fd.get(), SOL_SOCKET, SO_REUSEADDR, 1); code != 0) {
			return failed(Stage::Option, code);
		}
		auto address = socket_address(endpoint);
		/* SAFETY: sockaddr_in -> sockaddr is the bind(2) ABI's aliasing rule */
		if (::bind(fd.get(), reinterpret_cast<::sockaddr const*>(&address), sizeof address) < 0) {
			return failed(Stage::Bind, errno);
		}
		if (auto const code = posix::set_nonblocking(fd.get()); code != 0) {
			return failed(Stage::Option, code);
		}
		if (::listen(fd.get(), listen_backlog) < 0) {
			return failed(Stage::Listen, errno);
		}
		auto length = ::socklen_t{sizeof address};
		/* SAFETY: sockaddr_in -> sockaddr is the getsockname(2) ABI's aliasing rule */
		if (::getsockname(fd.get(), reinterpret_cast<::sockaddr*>(&address), &length) < 0) {
			return failed(Stage::Resolve, errno);
		}
		return Listener{std::move(fd), ntohs(address.sin_port)};
	}

	Listener(Listener&&) noexcept = default;
	auto operator=(Listener&&) noexcept -> Listener& = default;
	Listener(Listener const&) = delete;
	auto operator=(Listener const&) -> Listener& = delete;
	~Listener() = default;

	[[nodiscard]] auto port() const -> std::uint16_t {
		return port_;
	}

	[[nodiscard]] auto accept() -> core::Result<std::optional<Socket>, NetError> {
		for (;;) {
			auto fd = posix::OwnedFd{accept_from(fd_.get())};
			if (!fd.valid()) {
				// Peer aborted before accept, or a signal interrupted the syscall.
				if (errno == EINTR || errno == ECONNABORTED) {
					continue;
				}
				if (errno == EAGAIN || errno == EWOULDBLOCK) {
					return std::nullopt;
				}
				return failed(Stage::Accept, errno);
			}
			// Drop an unconfigurable connection without breaking the listener.
			if (configure_connection(fd.get()) != 0) {
				continue;
			}
			return Socket{std::move(fd)};
		}
	}

private:
	Listener(posix::OwnedFd fd, std::uint16_t port) : fd_{std::move(fd)}, port_{port} {}

	posix::OwnedFd fd_;
	std::uint16_t port_;
	friend class Poller;
};

}
