// SPDX-License-Identifier: AGPL-3.0-only
module;

// Darwin kqueue wait backend (one-shot socket filters, EVFILT_USER wake, EVFILT_SIGNAL stop) and Darwin socket spellings.
#include <cerrno>
#include <csignal>
#include <ctime>
#include <sys/event.h>
#include <sys/socket.h>

export module engine.net:wait;

import std;
import engine.core;
import engine.posix;
import :error;
import :fact;

namespace engine::net {

using SignalAction = void (*)(int);

struct SavedSignals {
	SignalAction interrupt;
	SignalAction terminate;
};

// User-event identifier in EVFILT_USER's namespace, disjoint from file descriptors.
constexpr std::uint64_t wake_ident = 1;

[[nodiscard]] auto change(std::uint64_t ident, std::int16_t filter, std::uint16_t flags, std::uint32_t fflags, std::uint64_t token)
    -> ::kevent64_s {
	return ::kevent64_s{.ident = ident, .filter = filter, .flags = flags, .fflags = fflags, .data = 0, .udata = token, .ext = {0, 0}};
}

[[nodiscard]] auto submit(int queue, std::span<::kevent64_s const> changes) -> int {
	return ::kevent64(queue, changes.data(), core::narrow<int>(changes.size()), nullptr, 0, 0, nullptr) < 0 ? errno : 0;
}

auto wake(int target) noexcept -> void {
	std::ignore = submit(target, std::array{change(wake_ident, EVFILT_USER, 0, NOTE_TRIGGER, 0)});
}

class Queue {
public:
	[[nodiscard]] static auto open() -> core::Result<Queue, NetError> {
		auto queue = posix::OwnedFd{::kqueue()};
		if (!queue.valid()) {
			return failed(Stage::Queue, errno);
		}
		if (auto const code = posix::set_cloexec(queue.get()); code != 0) {
			return failed(Stage::Queue, code);
		}
		// EV_CLEAR coalesces multiple wakes between two waits into one fact.
		if (auto const code = submit(queue.get(), std::array{change(wake_ident, EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0)}); code != 0) {
			return failed(Stage::Queue, code);
		}
		return Queue{std::move(queue)};
	}

	Queue(Queue&& other) noexcept : queue_{std::move(other.queue_)}, saved_{std::exchange(other.saved_, std::nullopt)} {}
	auto operator=(Queue&&) -> Queue& = delete;
	Queue(Queue const&) = delete;
	auto operator=(Queue const&) -> Queue& = delete;

	~Queue() {
		if (saved_) {
			std::ignore = std::signal(SIGINT, saved_->interrupt);
			std::ignore = std::signal(SIGTERM, saved_->terminate);
		}
	}

	[[nodiscard]] auto watch(int fd, std::uint64_t token, Interest interest) -> core::Result<void, NetError> {
		auto const ident = core::narrow<std::uint64_t>(fd);
		auto const changes = std::array{
		    change(ident, EVFILT_READ, EV_ADD | EV_ONESHOT, 0, token),
		    change(ident, EVFILT_WRITE, EV_ADD | EV_ONESHOT, 0, token),
		};
		auto const slice = [&]() -> std::span<::kevent64_s const> {
			switch (interest) {
			case Interest::Read:
				return std::span{changes}.first(1);
			case Interest::Write:
				return std::span{changes}.last(1);
			case Interest::ReadWrite:
				return changes;
			}
			std::unreachable();
		}();
		if (auto const code = submit(queue_.get(), slice); code != 0) {
			return failed(Stage::Watch, code);
		}
		return {};
	}

	/** Subscribes SIGINT and SIGTERM as stop facts; rolls back dispositions atomically if filter registration fails. */
	[[nodiscard]] auto subscribe_stop() -> core::Result<void, NetError> {
		if (saved_) {
			return {};
		}
		/* SAFETY: darwin's EVFILT_SIGNAL records every delivery attempt even under SIG_IGN, which only suppresses default termination */
		auto const interrupt = std::signal(SIGINT, SIG_IGN);
		if (interrupt == SIG_ERR) {
			return failed(Stage::Signal, errno);
		}
		auto const terminate = std::signal(SIGTERM, SIG_IGN);
		if (terminate == SIG_ERR) {
			auto const code = errno;
			std::ignore = std::signal(SIGINT, interrupt);
			return failed(Stage::Signal, code);
		}
		auto const filters = std::array{
		    change(core::narrow<std::uint64_t>(SIGINT), EVFILT_SIGNAL, EV_ADD | EV_CLEAR, 0, 0),
		    change(core::narrow<std::uint64_t>(SIGTERM), EVFILT_SIGNAL, EV_ADD | EV_CLEAR, 0, 0),
		};
		if (auto const code = submit(queue_.get(), filters); code != 0) {
			std::ignore = std::signal(SIGINT, interrupt);
			std::ignore = std::signal(SIGTERM, terminate);
			return failed(Stage::Signal, code);
		}
		saved_ = SavedSignals{.interrupt = interrupt, .terminate = terminate};
		return {};
	}

	[[nodiscard]] auto wait_until(std::optional<Deadline> deadline) -> core::Result<Facts, NetError> {
		auto events = std::array<::kevent64_s, max_facts>{};
		auto count = 0;
		do {
			auto const timeout = deadline.transform(posix::remaining_timespec<::timespec>);
			count = ::kevent64(queue_.get(), nullptr, 0, events.data(), core::narrow<int>(events.size()), 0, timeout ? &*timeout : nullptr);
		} while (count < 0 && errno == EINTR);
		if (count < 0) {
			return failed(Stage::Wait, errno);
		}
		auto facts = Facts{.items = {}, .count = 0};
		for (auto const& event : std::span{events}.first(core::narrow<std::size_t>(count))) {
			facts.items[facts.count++] = translate(event);
		}
		return facts;
	}

	[[nodiscard]] auto wake_target() const -> int {
		return queue_.get();
	}

private:
	explicit Queue(posix::OwnedFd queue) : queue_{std::move(queue)}, saved_{std::nullopt} {}

	[[nodiscard]] static auto translate(::kevent64_s const& event) -> Fact {
		switch (event.filter) {
		case EVFILT_USER:
			return Woken{};
		case EVFILT_SIGNAL:
			return StopRequested{};
		case EVFILT_WRITE:
			return Ready{.token = event.udata, .direction = Direction::Writable};
		default:
			return Ready{.token = event.udata, .direction = Direction::Readable};
		}
	}

	posix::OwnedFd queue_;
	std::optional<SavedSignals> saved_;
};

[[nodiscard]] auto open_stream_socket() -> int {
	auto fd = posix::OwnedFd{::socket(AF_INET, SOCK_STREAM, 0)};
	if (!fd.valid()) {
		return -1;
	}
	if (auto const code = posix::set_cloexec(fd.get()); code != 0) {
		fd.reset();
		errno = code;
		return -1;
	}
	return fd.release();
}

[[nodiscard]] auto accept_from(int listener) -> int {
	return ::accept(listener, nullptr, nullptr);
}

[[nodiscard]] auto prepare_connection(int fd) -> int {
	if (auto const code = posix::set_cloexec(fd); code != 0) {
		return code;
	}
	auto const one = 1;
	return ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one) < 0 ? errno : 0;
}

[[nodiscard]] auto send_some(int fd, std::span<char const> bytes) -> std::ptrdiff_t {
	return ::send(fd, bytes.data(), bytes.size(), 0);
}

}
