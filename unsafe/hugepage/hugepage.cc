// SPDX-License-Identifier: AGPL-3.0-only
module;

// ENOMEM distinguishes pool exhaustion from permanent kernel refusal across both page backends.
#include <cerrno>

export module engine.hugepage;

import std;
import engine.core;
import engine.posix;
import :pages;

namespace engine::hugepage {

export enum class Failure : std::uint8_t { Exhausted, Refused };

export struct [[nodiscard]] HugepageError {
	Failure failure;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::Exhausted:
			return core::Retry::Transient;
		case Failure::Refused:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(HugepageError const&) const -> bool = default;
};

export inline constexpr std::size_t page_bytes = std::size_t{2} << 20U;
export inline constexpr std::size_t page_bytes_1gib = std::size_t{1} << 30U;

export enum class PageSize : std::uint8_t { Size2MiB, Size1GiB };
export enum class NumaPolicy : std::uint8_t { Any, Node0 };
export enum class MemoryLock : std::uint8_t { None, LockAll };

/** Physical placement and `mlock(2)` locking policy for a hugepage region. */
export struct AllocationPolicy {
	PageSize page_size;
	NumaPolicy numa;
	MemoryLock lock;

	[[nodiscard]] constexpr auto operator==(AllocationPolicy const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto page_bytes_for(PageSize size) -> std::size_t {
	switch (size) {
	case PageSize::Size2MiB:
		return page_bytes;
	case PageSize::Size1GiB:
		return page_bytes_1gib;
	}
	std::unreachable();
}

/** Zeroed, writable, hugepage-backed host memory rounded up to `policy.page_size` granules. */
export class Region {
public:
	[[nodiscard]] static auto allocate(std::size_t bytes, AllocationPolicy policy) -> core::Result<Region, HugepageError> {
		auto const granule = page_bytes_for(policy.page_size);
		core::invariant(bytes > 0);
		core::invariant(bytes <= std::numeric_limits<std::size_t>::max() - (granule - 1));
		auto const rounded = (bytes + granule - 1) / granule * granule;
		auto const numa_node = policy.numa == NumaPolicy::Node0 ? std::optional<unsigned>{0U} : std::nullopt;
		auto const lock_bytes = policy.lock == MemoryLock::LockAll ? std::optional<std::size_t>{rounded} : std::nullopt;
		auto mapped = map_pages(rounded, granule, numa_node, lock_bytes);
		if (!mapped) {
			return std::unexpected(HugepageError{.failure = mapped.error() == ENOMEM ? Failure::Exhausted : Failure::Refused});
		}
		return Region{std::move(*mapped), policy};
	}

	Region(Region const&) = delete;
	auto operator=(Region const&) -> Region& = delete;
	Region(Region&&) noexcept = default;
	auto operator=(Region&&) noexcept -> Region& = default;
	~Region() = default;

	[[nodiscard]] auto bytes() -> std::span<std::byte> {
		return mapping_.bytes();
	}

	[[nodiscard]] auto bytes() const -> std::span<std::byte const> {
		return mapping_.bytes();
	}

	[[nodiscard]] auto policy() const -> AllocationPolicy {
		return policy_;
	}

private:
	Region(posix::Mmap mapping, AllocationPolicy policy) noexcept : mapping_{std::move(mapping)}, policy_{policy} {}

	posix::Mmap mapping_;
	AllocationPolicy policy_;
};

}
