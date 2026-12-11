// SPDX-License-Identifier: AGPL-3.0-only
module;

// posix_spawn is thread-safe unlike fork; stdout reads use poll(2) and exit waits use `:wait`.
#include <cerrno>
#include <csignal>
#include <poll.h>
#include <spawn.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

export module engine.process:child;

import std;
import engine.core;
import engine.posix;
import :error;
import :spawn;
import :wait;

namespace engine::process {

export inline constexpr int termination_signal = SIGTERM;

/**
 * Maximum line length read from a child process's stdout pipe: matches the production Linux atomic pipe write
 * guarantee (`PIPE_BUF = 4096`), so any single-line protocol message up to this bound writes atomically without
 * interleaving and fails closed if exceeded rather than growing the read buffer without bound.
 * @limitKind published
 * @owner unsafe/process/child.cc
 * @unit bytes
 * @scope maximum single-line payload read from `Child::read_line_until`
 * @constraint Linux kernel `PIPE_BUF = 4096` atomic pipe write size (POSIX.1-2024 write(2) pipe atomicity)
 * @source Linux kernel `include/uapi/linux/limits.h` (`PIPE_BUF`) and POSIX.1-2024 `write(2)`
 * @quote "#define PIPE_BUF 4096" (bytes in atomic write to a pipe)
 * @verified 2026-12-09
 */
export inline constexpr std::size_t max_line_bytes = 4096;

export struct Exited {
	int status;
	[[nodiscard]] constexpr auto operator==(Exited const&) const -> bool = default;
};

export struct Signalled {
	int signal;
	[[nodiscard]] constexpr auto operator==(Signalled const&) const -> bool = default;
};

export using Exit = std::variant<Exited, Signalled>;

export struct Line {
	std::string text;
	[[nodiscard]] auto operator==(Line const&) const -> bool = default;
};

export struct Closed {
	[[nodiscard]] constexpr auto operator==(Closed const&) const -> bool = default;
};

export struct Quiet {
	[[nodiscard]] constexpr auto operator==(Quiet const&) const -> bool = default;
};

export using Read = std::variant<Line, Closed, Quiet>;

/** RAII wrapper for a POSIX spawn descriptor (`posix_spawn_file_actions_t` or `posix_spawnattr_t`). */
template<class T, auto Init, auto Destroy>
class SpawnObject {
public:
	SpawnObject() = default;
	SpawnObject(SpawnObject const&) = delete;
	auto operator=(SpawnObject const&) -> SpawnObject& = delete;
	SpawnObject(SpawnObject&&) = delete;
	auto operator=(SpawnObject&&) -> SpawnObject& = delete;

	~SpawnObject() {
		if (live_) {
			std::ignore = Destroy(&object_);
		}
	}

	[[nodiscard]] auto init() -> int {
		auto const error = Init(&object_);
		live_ = error == 0;
		return error;
	}

	[[nodiscard]] auto get() -> T& {
		return object_;
	}

private:
	T object_{};
	bool live_ = false;
};

using Actions = SpawnObject<::posix_spawn_file_actions_t, &::posix_spawn_file_actions_init, &::posix_spawn_file_actions_destroy>;
using Attributes = SpawnObject<::posix_spawnattr_t, &::posix_spawnattr_init, &::posix_spawnattr_destroy>;

/** Resets child signal mask and stop-signal dispositions regardless of what the spawning reactor thread blocked. */
[[nodiscard]] auto plain_signals(posix_spawnattr_t& attributes, std::uint32_t flags) -> int {
	sigset_t none{};
	sigset_t defaults{};
	sigemptyset(&none);
	sigemptyset(&defaults);
	for (auto const signal : {SIGINT, SIGTERM, SIGHUP, SIGPIPE}) {
		sigaddset(&defaults, signal);
	}
	if (auto const error = ::posix_spawnattr_setsigmask(&attributes, &none); error != 0) {
		return error;
	}
	if (auto const error = ::posix_spawnattr_setsigdefault(&attributes, &defaults); error != 0) {
		return error;
	}
	auto const all = flags | std::uint32_t{POSIX_SPAWN_SETSIGMASK} | std::uint32_t{POSIX_SPAWN_SETSIGDEF};
	return ::posix_spawnattr_setflags(&attributes, core::narrow<short>(all));
}

[[nodiscard]] auto exit_of(int status) -> Exit {
	if (WIFEXITED(status)) {
		return Exited{.status = WEXITSTATUS(status)};
	}
	core::invariant(WIFSIGNALED(status));
	return Signalled{.signal = WTERMSIG(status)};
}

/** Owned child process and stdout pipe; dropping an unreaped child sends SIGKILL and reaps it. */
export class Child {
public:
	[[nodiscard]] static auto spawn(std::filesystem::path const& program, std::span<std::string const> arguments)
	    -> core::Result<Child, ProcessError> {
		auto storage = std::vector<std::string>{program.string()};
		storage.append_range(arguments);
		auto argv = std::vector<char*>{};
		argv.reserve(storage.size() + 1);
		for (auto& argument : storage) {
			argv.push_back(argument.data());
		}
		argv.push_back(nullptr);

		auto ends = open_pipe();
		if (!ends) {
			return std::unexpected(ends.error());
		}
		auto [read_end, write_end] = std::move(*ends);

		auto actions = Actions{};
		auto attributes = Attributes{};
		auto flags = std::uint32_t{0};
		auto prepared = actions.init();
		prepared = prepared != 0 ? prepared : attributes.init();
		prepared = prepared != 0 ? prepared : ::posix_spawn_file_actions_adddup2(&actions.get(), write_end.get(), STDOUT_FILENO);
		prepared = prepared != 0 ? prepared : keep_only_standard(actions.get(), flags);
		prepared = prepared != 0 ? prepared : plain_signals(attributes.get(), flags);
		if (prepared != 0) {
			return failed(Stage::Spawn, prepared);
		}
		auto pid = pid_t{0};
		/* SAFETY: argv and environment are null-terminated arrays outliving posix_spawn. */
		if (auto const err = ::posix_spawn(&pid, storage.front().c_str(), &actions.get(), &attributes.get(), argv.data(), environment());
		    err != 0) {
			return failed(Stage::Spawn, err);
		}
		// Close parent's copy of the write end so EOF reaches `read_end` once the child closes stdout.
		write_end.reset();
		return Child{pid, std::move(read_end)};
	}

	Child(Child&& other) noexcept
	    : pid_{std::exchange(other.pid_, 0)},
	      out_{std::move(other.out_)},
	      buffer_{std::move(other.buffer_)},
	      exit_{std::exchange(other.exit_, std::nullopt)} {}

	auto operator=(Child&&) -> Child& = delete;
	Child(Child const&) = delete;
	auto operator=(Child const&) -> Child& = delete;

	~Child() {
		if (pid_ <= 0 || exit_) {
			return;
		}
		std::ignore = ::kill(pid_, SIGKILL);
		auto status = 0;
		while (::waitpid(pid_, &status, 0) < 0 && errno == EINTR) {
		}
	}

	[[nodiscard]] auto read_line_until(std::chrono::steady_clock::time_point deadline) -> core::Result<Read, ProcessError> {
		core::invariant(pid_ > 0);
		for (;;) {
			auto const end = buffer_.find('\n');
			if (std::min(end, buffer_.size()) > max_line_bytes) {
				return std::unexpected(ProcessError{.stage = Stage::Read, .cause = Cause::LineTooLong, .code = 0});
			}
			if (end != std::string::npos) {
				auto line = Line{.text = buffer_.substr(0, end)};
				buffer_.erase(0, end + 1);
				return line;
			}
			if (!out_.valid()) {
				return buffer_.empty() ? Read{Closed{}} : Read{Line{.text = std::exchange(buffer_, {})}};
			}
			auto const now = std::chrono::steady_clock::now();
			if (now >= deadline) {
				return Quiet{};
			}
			auto const left = std::chrono::ceil<std::chrono::milliseconds>(deadline - now).count();
			auto ready = ::pollfd{.fd = out_.get(), .events = POLLIN, .revents = 0};
			auto const polled = ::poll(&ready, 1, core::narrow<int>(std::min<std::int64_t>(left, std::numeric_limits<int>::max())));
			if (polled < 0 && errno != EINTR) {
				return failed(Stage::Read, errno);
			}
			if (polled <= 0) {
				continue;
			}
			auto chunk = std::array<char, max_line_bytes>{};
			auto const got = ::read(out_.get(), chunk.data(), chunk.size());
			if (got < 0) {
				if (errno == EINTR || errno == EAGAIN) {
					continue;
				}
				return failed(Stage::Read, errno);
			}
			if (got == 0) {
				out_.reset();
				continue;
			}
			buffer_.append(chunk.data(), core::narrow<std::size_t>(got));
		}
	}

	/** Sends SIGTERM to the child; a child already reaped is left alone. */
	[[nodiscard]] auto terminate() -> core::Result<void, ProcessError> {
		// Guard against moved-from pid_ == 0: kill(0, SIGTERM) would signal the entire process group.
		core::invariant(pid_ > 0);
		if (!exit_ && ::kill(pid_, SIGTERM) != 0) {
			return failed(Stage::Signal, errno);
		}
		return {};
	}

	/** Waits for exit until `deadline`; once reaped, repeats the same exit on later calls. */
	[[nodiscard]] auto wait_until(std::chrono::steady_clock::time_point deadline) -> core::Result<std::optional<Exit>, ProcessError> {
		core::invariant(pid_ > 0);
		if (!exit_) {
			auto const status = wait_status_until(pid_, deadline);
			if (!status) {
				return std::unexpected(status.error());
			}
			if (*status) {
				exit_ = exit_of(**status);
			}
		}
		return exit_;
	}

private:
	Child(pid_t pid, posix::OwnedFd out) : pid_{pid}, out_{std::move(out)} {}

	pid_t pid_;
	posix::OwnedFd out_;
	std::string buffer_;
	std::optional<Exit> exit_;
};

}
