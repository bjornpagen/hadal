// SPDX-License-Identifier: AGPL-3.0-only
module;

// The darwin exit wait backend: kqueue EVFILT_PROC + NOTE_EXIT with an absolute steady-clock deadline converted to a
// relative timespec, replacing sleep-based polling with kernel exit delivery.
#include <cerrno>
#include <ctime>
#include <fcntl.h>
#include <sys/event.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

export module engine.process:wait;

import std;
import engine.core;
import :error;

namespace engine::process {

using WaitClock = std::chrono::steady_clock;

class WaitFd {
public:
	explicit WaitFd(int value) noexcept : value_{value} {}
	WaitFd(WaitFd const&) = delete;
	auto operator=(WaitFd const&) -> WaitFd& = delete;
	WaitFd(WaitFd&&) = delete;
	auto operator=(WaitFd&&) -> WaitFd& = delete;

	~WaitFd() {
		if (value_ >= 0) {
			std::ignore = ::close(value_);
		}
	}

	[[nodiscard]] auto get() const noexcept -> int {
		return value_;
	}

	[[nodiscard]] auto valid() const noexcept -> bool {
		return value_ >= 0;
	}

private:
	int value_;
};

[[nodiscard]] auto try_reap(::pid_t pid) -> core::Result<std::optional<int>, ProcessError> {
	for (;;) {
		auto status = 0;
		auto const reaped = ::waitpid(pid, &status, WNOHANG);
		if (reaped == pid) {
			return status;
		}
		if (reaped == 0) {
			return std::nullopt;
		}
		if (errno == EINTR) {
			continue;
		}
		return failed(Stage::Wait, errno);
	}
}

[[nodiscard]] auto reap_exiting(::pid_t pid) -> core::Result<std::optional<int>, ProcessError> {
	for (;;) {
		auto status = 0;
		auto const reaped = ::waitpid(pid, &status, 0);
		if (reaped == pid) {
			return status;
		}
		if (errno == EINTR) {
			continue;
		}
		return failed(Stage::Wait, errno);
	}
}

[[nodiscard]] auto remaining_timeout(WaitClock::time_point deadline) -> ::timespec {
	auto const remaining = std::max(deadline - WaitClock::now(), WaitClock::duration::zero());
	auto const seconds = std::chrono::floor<std::chrono::seconds>(remaining);
	auto const nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(remaining - seconds);
	return ::timespec{.tv_sec = core::narrow<::time_t>(seconds.count()), .tv_nsec = core::narrow<long>(nanoseconds.count())};
}

/** Waits for `pid` to exit until `deadline` via kqueue `EVFILT_PROC`/`NOTE_EXIT`, with zero polling sleeps. */
[[nodiscard]] auto wait_status_until(::pid_t pid, WaitClock::time_point deadline) -> core::Result<std::optional<int>, ProcessError> {
	if (auto reaped = try_reap(pid); !reaped || reaped->has_value()) {
		return reaped;
	}
	if (WaitClock::now() >= deadline) {
		return std::nullopt;
	}

	auto const queue = WaitFd{::kqueue()};
	if (!queue.valid()) {
		return failed(Stage::Wait, errno);
	}
	if (::fcntl(queue.get(), F_SETFD, FD_CLOEXEC) != 0) {
		return failed(Stage::Wait, errno);
	}

	auto const change = ::kevent64_s{
	    .ident = core::narrow<std::uint64_t>(pid),
	    .filter = EVFILT_PROC,
	    .flags = static_cast<std::uint16_t>(EV_ADD | EV_ONESHOT),
	    .fflags = static_cast<std::uint32_t>(NOTE_EXIT),
	    .data = 0,
	    .udata = 0,
	    .ext = {0, 0},
	};
	if (::kevent64(queue.get(), &change, 1, nullptr, 0, 0, nullptr) < 0) {
		// The child entered exit1() or became a zombie between try_reap and EV_ADD; reap it directly.
		if (errno == ESRCH) {
			return reap_exiting(pid);
		}
		return failed(Stage::Wait, errno);
	}

	// Re-check once after arming in case the child exited concurrently with EV_ADD.
	if (auto reaped = try_reap(pid); !reaped || reaped->has_value()) {
		return reaped;
	}

	for (;;) {
		if (WaitClock::now() >= deadline) {
			return try_reap(pid);
		}
		auto event = ::kevent64_s{};
		auto const timeout = remaining_timeout(deadline);
		auto const count = ::kevent64(queue.get(), nullptr, 0, &event, 1, 0, &timeout);
		if (count < 0) {
			if (errno == EINTR) {
				continue;
			}
			return failed(Stage::Wait, errno);
		}
		if (count == 0) {
			return try_reap(pid);
		}
		// NOTE_EXIT fires inside XNU exit1() before SZOMB is visible to WNOHANG; blocking waitpid finishes immediately.
		return reap_exiting(pid);
	}
}

}
