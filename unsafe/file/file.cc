// SPDX-License-Identifier: AGPL-3.0-only
module;

// POSIX file and mapping calls for whole-file mmaps and bounded small-file reads.
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

export module engine.file;

import std;
import engine.core;
import engine.posix;

namespace engine::file {

/** Why a file could not be mapped or read. */
export enum class Failure : std::uint8_t {
	NotFound,
	Permission,
	NotRegular,
	Empty,
	Exhausted,
	MapFailed,
	Unreadable,
};

export struct [[nodiscard]] FileError {
	Failure failure;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::Exhausted:
			return core::Retry::Transient;
		case Failure::NotFound:
		case Failure::Permission:
		case Failure::NotRegular:
		case Failure::Empty:
		case Failure::MapFailed:
		case Failure::Unreadable:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(FileError const&) const -> bool = default;
};

constexpr auto descriptions = std::array<std::string_view, 7>{
    "no file exists at its path, or a component of the path is not a directory",
    "the process may not read the file",
    "the path names a directory, device, fifo or socket, not a regular file",
    "the file is empty",
    "the process ran out of descriptors or address space mapping the file (retrying later may succeed)",
    "the kernel refused to map the file",
    "the file cannot be opened or inspected (an i/o error, a symlink loop or an overlong name)",
};
static_assert(std::to_underlying(Failure::Unreadable) + 1 == descriptions.size());

/** Operator-facing clause for why a file could not be mapped or read. */
export [[nodiscard]] auto describe(FileError const& error) -> std::string {
	return std::string{descriptions.at(std::to_underlying(error.failure))};
}

[[nodiscard]] constexpr auto fail(Failure failure) -> std::unexpected<FileError> {
	return std::unexpected(FileError{.failure = failure});
}

[[nodiscard]] auto open_failure(int error) -> Failure {
	switch (error) {
	case ENOENT:
	case ENOTDIR:
		return Failure::NotFound;
	case EACCES:
	case EPERM:
		return Failure::Permission;
	case EISDIR:
		return Failure::NotRegular;
	case EMFILE:
	case ENFILE:
	case ENOMEM:
		return Failure::Exhausted;
	default:
		return Failure::Unreadable;
	}
}

struct OpenRegular {
	posix::OwnedFd fd;
	::off_t size;
};

[[nodiscard]] auto open_regular(std::filesystem::path const& path) -> core::Result<OpenRegular, FileError> {
	// O_NONBLOCK keeps opening a fifo from blocking for a writer before the regular-file check refuses it.
	auto fd = posix::OwnedFd{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
	if (!fd.valid()) {
		return fail(open_failure(errno));
	}
	struct stat status{};
	if (::fstat(fd.get(), &status) != 0) {
		return fail(open_failure(errno));
	}
	if (!S_ISREG(status.st_mode)) {
		return fail(Failure::NotRegular);
	}
	return OpenRegular{.fd = std::move(fd), .size = status.st_size};
}

/**
 * Whole regular file mapped read-only (`MAP_PRIVATE`). Keeps multi-GB checkpoints out of the heap; the file must not
 * be truncated concurrently while mapped (which would raise SIGBUS).
 */
export class Mapping {
public:
	[[nodiscard]] static auto open(std::filesystem::path const& path) -> core::Result<Mapping, FileError> {
		auto opened = open_regular(path);
		if (!opened) {
			return std::unexpected(opened.error());
		}
		if (opened->size <= 0) {
			return fail(Failure::Empty);
		}
		auto const size = core::narrow<std::size_t>(opened->size);
		auto* const base = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, opened->fd.get(), 0);
		if (base == MAP_FAILED) {
			return fail(errno == ENOMEM ? Failure::Exhausted : Failure::MapFailed);
		}
		return Mapping{posix::Mmap::adopt(base, size)};
	}

	Mapping(Mapping const&) = delete;
	auto operator=(Mapping const&) -> Mapping& = delete;
	Mapping(Mapping&&) noexcept = default;
	auto operator=(Mapping&&) noexcept -> Mapping& = default;
	~Mapping() = default;

	[[nodiscard]] auto bytes() const -> std::span<std::byte const> {
		return mapping_.bytes();
	}

private:
	explicit Mapping(posix::Mmap mapping) noexcept : mapping_{std::move(mapping)} {}

	posix::Mmap mapping_;
};

/**
 * Reads up to `max_bytes` via `open`/`read`/`close` (`O_CLOEXEC`), for small files and Linux sysfs/procfs attributes
 * whose virtual files reject `mmap(2)` with `ENODEV`. Refuses empty files and files exceeding `max_bytes`.
 */
export [[nodiscard]] auto read_small_file(std::filesystem::path const& path, std::size_t max_bytes)
    -> core::Result<std::string, FileError> {
	auto opened = open_regular(path);
	if (!opened) {
		return std::unexpected(opened.error());
	}
	auto out = std::string{};
	auto chunk = std::array<char, 4096>{};
	for (;;) {
		// Read one byte past `max_bytes` when near the cap so an oversized file is refused rather than truncated.
		auto const remaining = max_bytes - out.size();
		auto const want = remaining >= chunk.size() ? chunk.size() : remaining + 1;
		auto const got = ::read(opened->fd.get(), chunk.data(), want);
		if (got < 0) {
			if (errno == EINTR) {
				continue;
			}
			return fail(open_failure(errno));
		}
		if (got == 0) {
			break;
		}
		auto const count = core::narrow<std::size_t>(got);
		if (count > remaining) {
			return fail(Failure::Unreadable);
		}
		out.append(chunk.data(), count);
	}
	return out.empty() ? fail(Failure::Empty) : core::Result<std::string, FileError>{std::move(out)};
}

}
