// SPDX-License-Identifier: AGPL-3.0-only
module;

// Shared POSIX descriptor, memory-mapping, and absolute-deadline primitives confined to unsafe quarantine.
#include <cerrno>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

export module engine.posix;

import std;
import engine.core;

namespace engine::posix {

/** Unique RAII owner of one POSIX file descriptor; closed on destruction unless released. */
export class OwnedFd {
public:
	constexpr OwnedFd() noexcept = default;
	explicit constexpr OwnedFd(int fd) noexcept : fd_{fd} {}

	OwnedFd(OwnedFd&& other) noexcept : fd_{std::exchange(other.fd_, -1)} {}

	auto operator=(OwnedFd&& other) noexcept -> OwnedFd& {
		if (this != &other) {
			reset();
			fd_ = std::exchange(other.fd_, -1);
		}
		return *this;
	}

	OwnedFd(OwnedFd const&) = delete;
	auto operator=(OwnedFd const&) -> OwnedFd& = delete;

	~OwnedFd() {
		reset();
	}

	[[nodiscard]] constexpr auto get() const noexcept -> int {
		return fd_;
	}

	[[nodiscard]] constexpr auto valid() const noexcept -> bool {
		return fd_ >= 0;
	}

	auto reset() noexcept -> void {
		if (fd_ >= 0) {
			std::ignore = ::close(std::exchange(fd_, -1));
		}
	}

	[[nodiscard]] auto release() noexcept -> int {
		return std::exchange(fd_, -1);
	}

private:
	int fd_ = -1;
};

/** Marks `fd` close-on-exec; returns 0 or the errno of failure. */
export [[nodiscard]] auto set_cloexec(int fd) noexcept -> int {
	return ::fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 ? errno : 0;
}

/** Adds `O_NONBLOCK` to `fd`'s status flags; returns 0 or the errno of failure. */
export [[nodiscard]] auto set_nonblocking(int fd) noexcept -> int {
	auto const flags = ::fcntl(fd, F_GETFL, 0);
	if (flags < 0) {
		return errno;
	}
	auto const added = static_cast<unsigned>(flags) | static_cast<unsigned>(O_NONBLOCK);
	return ::fcntl(fd, F_SETFL, static_cast<int>(added)) < 0 ? errno : 0;
}

/** Unique RAII owner of a `mmap(2)` region; unmapped on destruction. */
export class Mmap {
public:
	constexpr Mmap() noexcept = default;

	[[nodiscard]] static auto adopt(void* address, std::size_t bytes) noexcept -> Mmap {
		return Mmap{address, bytes};
	}

	Mmap(Mmap&& other) noexcept : address_{std::exchange(other.address_, nullptr)}, bytes_{std::exchange(other.bytes_, 0)} {}

	auto operator=(Mmap&& other) noexcept -> Mmap& {
		if (this != &other) {
			reset();
			address_ = std::exchange(other.address_, nullptr);
			bytes_ = std::exchange(other.bytes_, 0);
		}
		return *this;
	}

	Mmap(Mmap const&) = delete;
	auto operator=(Mmap const&) -> Mmap& = delete;

	~Mmap() {
		reset();
	}

	[[nodiscard]] auto data() noexcept -> std::byte* {
		/* SAFETY: adopted from a live mmap(2) region of `bytes_` bytes. */
		return static_cast<std::byte*>(address_);
	}

	[[nodiscard]] auto data() const noexcept -> std::byte const* {
		/* SAFETY: adopted from a live mmap(2) region of `bytes_` bytes. */
		return static_cast<std::byte const*>(address_);
	}

	[[nodiscard]] auto size() const noexcept -> std::size_t {
		return bytes_;
	}

	[[nodiscard]] auto empty() const noexcept -> bool {
		return bytes_ == 0;
	}

	[[nodiscard]] auto bytes() noexcept -> std::span<std::byte> {
		return {data(), bytes_};
	}

	[[nodiscard]] auto bytes() const noexcept -> std::span<std::byte const> {
		return {data(), bytes_};
	}

	auto reset() noexcept -> void {
		if (address_ != nullptr && bytes_ > 0) {
			std::ignore = ::munmap(address_, bytes_);
		}
		address_ = nullptr;
		bytes_ = 0;
	}

private:
	Mmap(void* address, std::size_t bytes) noexcept : address_{address}, bytes_{bytes} {}

	void* address_ = nullptr;
	std::size_t bytes_ = 0;
};

/** Converts an absolute `steady_clock` deadline into a non-negative relative `timespec`-shaped struct `Ts`. */
export template<class Ts = ::timespec>
[[nodiscard]] auto remaining_timespec(std::chrono::steady_clock::time_point deadline) -> Ts {
	auto const remaining = std::max(deadline - std::chrono::steady_clock::now(), std::chrono::steady_clock::duration::zero());
	auto const seconds = std::chrono::floor<std::chrono::seconds>(remaining);
	auto const nanos = std::chrono::duration_cast<std::chrono::nanoseconds>(remaining - seconds);
	return Ts{.tv_sec = core::narrow<decltype(Ts{}.tv_sec)>(seconds.count()),
	          .tv_nsec = core::narrow<decltype(Ts{}.tv_nsec)>(nanos.count())};
}

}
