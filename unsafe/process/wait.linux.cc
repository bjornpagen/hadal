// SPDX-License-Identifier: AGPL-3.0-only
module;

// The linux exit wait backend: pidfd_open(2) + ppoll(2) with the remaining timespec until the caller's absolute
// steady-clock deadline, replacing sleep-based polling with kernel exit delivery.
#include <cerrno>
#include <ctime>
#include <poll.h>
#include <sys/syscall.h>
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

/** Waits for `pid` to exit until `deadline` via `pidfd_open(2)` + `ppoll(2)`, with zero polling sleeps. */
[[nodiscard]] auto wait_status_until(::pid_t pid, WaitClock::time_point deadline) -> core::Result<std::optional<int>, ProcessError> {
	if (auto reaped = try_reap(pid); !reaped || reaped->has_value()) {
		return reaped;
	}
	if (WaitClock::now() >= deadline) {
		return std::nullopt;
	}

	// pidfd_open(2) returns a close-on-exec descriptor that becomes POLLIN-readable once `pid` exits.
	auto const pidfd = WaitFd{core::narrow<int>(::syscall(__NR_pidfd_open, pid, 0U))};
	if (!pidfd.valid()) {
		if (errno == ESRCH) {
			return reap_exiting(pid);
		}
		return failed(Stage::Wait, errno);
	}

	for (;;) {
		if (auto reaped = try_reap(pid); !reaped || reaped->has_value()) {
			return reaped;
		}
		if (WaitClock::now() >= deadline) {
			return std::nullopt;
		}
		auto ready = ::pollfd{.fd = pidfd.get(), .events = POLLIN, .revents = 0};
		auto const timeout = remaining_timeout(deadline);
		auto const polled = ::ppoll(&ready, 1, &timeout, nullptr);
		if (polled < 0) {
			if (errno == EINTR) {
				continue;
			}
			return failed(Stage::Wait, errno);
		}
		if (polled == 0) {
			return try_reap(pid);
		}
		// Linux signals POLLIN on a pidfd only once the child is in EXIT_ZOMBIE/EXIT_DEAD and immediately reapable.
		return reap_exiting(pid);
	}
}

}
