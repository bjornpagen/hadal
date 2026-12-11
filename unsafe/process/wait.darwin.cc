// SPDX-License-Identifier: AGPL-3.0-only
module;

// The darwin exit wait backend: kqueue EVFILT_PROC + NOTE_EXIT with an absolute steady-clock deadline converted to a
// relative timespec, replacing sleep-based polling with kernel exit delivery.
#include <cerrno>
#include <ctime>
#include <sys/event.h>
#include <sys/types.h>

export module engine.process:wait;

import std;
import engine.core;
import engine.posix;
import :error;
import :reap;

namespace engine::process {

/** Waits for `pid` to exit until `deadline` via kqueue `EVFILT_PROC`/`NOTE_EXIT`, with zero polling sleeps. */
[[nodiscard]] auto wait_status_until(::pid_t pid, std::chrono::steady_clock::time_point deadline)
    -> core::Result<std::optional<int>, ProcessError> {
	if (auto reaped = try_reap(pid); !reaped || reaped->has_value()) {
		return reaped;
	}
	if (std::chrono::steady_clock::now() >= deadline) {
		return std::nullopt;
	}

	auto const queue = posix::OwnedFd{::kqueue()};
	if (!queue.valid()) {
		return failed(Stage::Wait, errno);
	}
	if (auto const code = posix::set_cloexec(queue.get()); code != 0) {
		return failed(Stage::Wait, code);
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
		auto const code = errno;
		return failed(Stage::Wait, code);
	}

	// Re-check once after arming in case the child exited concurrently with EV_ADD.
	if (auto reaped = try_reap(pid); !reaped || reaped->has_value()) {
		return reaped;
	}

	for (;;) {
		if (std::chrono::steady_clock::now() >= deadline) {
			return try_reap(pid);
		}
		auto event = ::kevent64_s{};
		auto const timeout = posix::remaining_timespec<::timespec>(deadline);
		auto const count = ::kevent64(queue.get(), nullptr, 0, &event, 1, 0, &timeout);
		if (count < 0) {
			if (errno == EINTR) {
				continue;
			}
			auto const code = errno;
			return failed(Stage::Wait, code);
		}
		if (count == 0) {
			return try_reap(pid);
		}
		// NOTE_EXIT fires inside XNU exit1() before SZOMB is visible to WNOHANG; blocking waitpid finishes immediately.
		return reap_exiting(pid);
	}
}

}
