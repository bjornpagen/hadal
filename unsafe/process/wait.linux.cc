// SPDX-License-Identifier: AGPL-3.0-only
module;

// The linux exit wait backend: pidfd_open(2) + ppoll(2) with the remaining timespec until the caller's absolute
// steady-clock deadline, replacing sleep-based polling with kernel exit delivery.
#include <cerrno>
#include <ctime>
#include <poll.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>

export module engine.process:wait;

import std;
import engine.core;
import engine.posix;
import :error;
import :reap;

namespace engine::process {

/** Waits for `pid` to exit until `deadline` via `pidfd_open(2)` + `ppoll(2)`, with zero polling sleeps. */
[[nodiscard]] auto wait_status_until(::pid_t pid, std::chrono::steady_clock::time_point deadline)
    -> core::Result<std::optional<int>, ProcessError> {
	if (auto reaped = try_reap(pid); !reaped || reaped->has_value()) {
		return reaped;
	}
	if (std::chrono::steady_clock::now() >= deadline) {
		return std::nullopt;
	}

	// pidfd_open(2) returns a close-on-exec descriptor that becomes POLLIN-readable once `pid` exits.
	auto const pidfd = posix::OwnedFd{core::narrow<int>(::syscall(__NR_pidfd_open, pid, 0U))};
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
		if (std::chrono::steady_clock::now() >= deadline) {
			return std::nullopt;
		}
		auto ready = ::pollfd{.fd = pidfd.get(), .events = POLLIN, .revents = 0};
		auto const timeout = posix::remaining_timespec<::timespec>(deadline);
		auto const polled = ::ppoll(&ready, 1, &timeout, nullptr);
		if (polled < 0) {
			if (errno == EINTR) {
				continue;
			}
			auto const code = errno;
			return failed(Stage::Wait, code);
		}
		if (polled == 0) {
			return try_reap(pid);
		}
		// Linux signals POLLIN on a pidfd only once the child is in EXIT_ZOMBIE/EXIT_DEAD and immediately reapable.
		return reap_exiting(pid);
	}
}

}
