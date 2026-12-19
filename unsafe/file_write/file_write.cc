// SPDX-License-Identifier: AGPL-3.0-only
module;

// POSIX calls for atomic positional writes: create beside destination, size, pwrite, fsync, rename.
#include <cerrno>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

export module engine.file_write;

import std;
import engine.core;
import engine.posix;

namespace engine::file_write {

/** Why a file could not be written into place. */
export enum class Failure : std::uint8_t {
	NotFound,
	Permission,
	NoSpace,
	Exhausted,
	IsDirectory,
	Exists,
	Io,
};

constexpr auto write_failure_names = core::EnumMap<Failure, 7>{{{
    {"destination parent directory does not exist", Failure::NotFound},
    {"permission denied writing destination", Failure::Permission},
    {"no space left on device", Failure::NoSpace},
    {"process descriptor limit exhausted", Failure::Exhausted},
    {"destination path is an existing directory", Failure::IsDirectory},
    {"destination already exists", Failure::Exists},
    {"filesystem I/O error", Failure::Io},
}}};
static_assert(write_failure_names.valid_unique());
export [[nodiscard]] constexpr auto describe(Failure f) -> std::string_view { return write_failure_names.name(f); }

export struct [[nodiscard]] WriteError {
	Failure failure;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::NoSpace:
		case Failure::Exhausted:
			return core::Retry::Transient;
		case Failure::NotFound:
		case Failure::Permission:
		case Failure::IsDirectory:
		case Failure::Exists:
		case Failure::Io:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(WriteError const&) const -> bool = default;
};

[[nodiscard]] auto failure_of(int error) -> Failure {
	switch (error) {
	case ENOENT:
	case ENOTDIR:
		return Failure::NotFound;
	case EACCES:
	case EPERM:
		return Failure::Permission;
	case ENOSPC:
	case EDQUOT:
	case EFBIG:
		return Failure::NoSpace;
	case EMFILE:
	case ENFILE:
		return Failure::Exhausted;
	case EEXIST:
		return Failure::Exists;
	case EISDIR:
		return Failure::IsDirectory;
	default:
		return Failure::Io;
	}
}

[[nodiscard]] auto fail(int error) -> std::unexpected<WriteError> {
	return std::unexpected(WriteError{.failure = failure_of(error)});
}

/** Flushes the directory at `path`, so a rename into it survives a crash. */
[[nodiscard]] auto sync_directory(std::filesystem::path const& path) -> core::Result<void, WriteError> {
	auto const fd = posix::OwnedFd{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY)};
	if (!fd.valid()) {
		return fail(errno);
	}
	if (::fsync(fd.get()) != 0) {
		auto const code = errno;
		return fail(code);
	}
	return {};
}

/**
 * Atomic positional writer: creates a pre-sized temporary file beside `destination`, writes slices by offset, and
 * `commit()` fsyncs and renames it into place. Any uncommitted drop unlinks the temporary file.
 */
export class Output {
public:
	[[nodiscard]] static auto create(std::filesystem::path const& destination, std::uint64_t bytes) -> core::Result<Output, WriteError> {
		auto const length = core::try_narrow<::off_t>(bytes);
		if (!length) {
			return std::unexpected(WriteError{.failure = Failure::NoSpace});
		}
		auto pattern = destination.string() + ".partial-XXXXXX";
		auto fd = posix::OwnedFd{::mkstemp(pattern.data())};
		if (!fd.valid()) {
			return fail(errno);
		}
		auto output = Output{std::move(fd), std::filesystem::path{pattern}, destination, bytes};
		// mkstemp(3) leaves the descriptor inheritable across exec; mark close-on-exec before any other step.
		if (auto const code = posix::set_cloexec(output.fd_.get()); code != 0) {
			return fail(code);
		}
		if (::fchmod(output.fd_.get(), 0644) != 0 || ::ftruncate(output.fd_.get(), *length) != 0) {
			auto const code = errno;
			return fail(code);
		}
		return output;
	}

	Output(Output const&) = delete;
	auto operator=(Output const&) -> Output& = delete;
	Output(Output&&) noexcept = default;

	auto operator=(Output&& other) noexcept -> Output& {
		if (this != &other) {
			discard();
			fd_ = std::move(other.fd_);
			temporary_ = std::move(other.temporary_);
			destination_ = std::move(other.destination_);
			bytes_ = other.bytes_;
		}
		return *this;
	}

	~Output() {
		discard();
	}

	/** Writes all of `bytes` at `offset` within the file's size. */
	[[nodiscard]] auto write(std::uint64_t offset, std::span<std::byte const> bytes) -> core::Result<void, WriteError> {
		core::invariant(fd_.valid() && offset <= bytes_ && bytes.size() <= bytes_ - offset);
		auto constexpr max_pwrite_chunk = std::size_t{64} << 20U;
		while (!bytes.empty()) {
			auto const chunk = std::min(bytes.size(), max_pwrite_chunk);
			/* SAFETY: the span is live for the call and pwrite reads at most chunk <= bytes.size() from it. */
			auto const written = ::pwrite(fd_.get(), bytes.data(), chunk, core::narrow<::off_t>(offset));
			if (written < 0) {
				if (errno == EINTR) {
					continue;
				}
				return fail(errno);
			}
			// A zero-byte write on a non-empty chunk would spin forever; POSIX guarantees progress or an error.
			core::invariant(written > 0);
			auto const count = core::narrow<std::size_t>(written);
			bytes = bytes.subspan(count);
			offset += count;
		}
		return {};
	}

	/** Linking the complete, adjacent inode makes a fresh destination a single atomic filesystem decision. */
	[[nodiscard]] auto install() && -> core::Result<void, WriteError> {
		core::invariant(fd_.valid());
		if (::fsync(fd_.get()) != 0 || ::link(temporary_.c_str(), destination_.c_str()) != 0) {
			auto const error = errno;
			discard();
			return fail(error);
		}
		discard();
		return sync_directory(destination_.has_parent_path() ? destination_.parent_path() : std::filesystem::path{"."});
	}

	/** Flushes, atomically renames over `destination`, and syncs its parent directory. */
	[[nodiscard]] auto commit() && -> core::Result<void, WriteError> {
		core::invariant(fd_.valid());
		if (::fsync(fd_.get()) != 0 || ::rename(temporary_.c_str(), destination_.c_str()) != 0) {
			auto const error = errno;
			discard();
			return fail(error);
		}
		fd_.reset();
		return sync_directory(destination_.has_parent_path() ? destination_.parent_path() : std::filesystem::path{"."});
	}

private:
	Output(posix::OwnedFd fd, std::filesystem::path temporary, std::filesystem::path destination, std::uint64_t bytes)
	    : fd_{std::move(fd)}, temporary_{std::move(temporary)}, destination_{std::move(destination)}, bytes_{bytes} {}

	auto discard() -> void {
		if (fd_.valid()) {
			fd_.reset();
			std::ignore = ::unlink(temporary_.c_str());
		}
	}

	posix::OwnedFd fd_;
	std::filesystem::path temporary_;
	std::filesystem::path destination_;
	std::uint64_t bytes_;
};

}
