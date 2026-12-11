// SPDX-License-Identifier: AGPL-3.0-only
module;

// Shared waitpid(2) reaping helpers used by both the darwin and linux exit-wait backends.
#include <cerrno>
#include <sys/types.h>
#include <sys/wait.h>

export module engine.process:reap;

import std;
import engine.core;
import :error;

namespace engine::process {

[[nodiscard]] auto reap_pid(::pid_t pid, int options) -> core::Result<std::optional<int>, ProcessError> {
	for (;;) {
		auto status = 0;
		auto const reaped = ::waitpid(pid, &status, options);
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

[[nodiscard]] auto try_reap(::pid_t pid) -> core::Result<std::optional<int>, ProcessError> {
	return reap_pid(pid, WNOHANG);
}

[[nodiscard]] auto reap_exiting(::pid_t pid) -> core::Result<std::optional<int>, ProcessError> {
	return reap_pid(pid, 0);
}

}
