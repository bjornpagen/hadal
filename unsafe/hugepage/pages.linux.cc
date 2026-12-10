// SPDX-License-Identifier: AGPL-3.0-only
module;

// The linux page backend: explicit 2 MiB or 1 GiB hugetlb anonymous mappings, raw mbind(2) to NUMA node 0 without
// libnuma, optional mlockall(2), and sequential page-fault pre-warm at setup time.
#include <cerrno>
#include <linux/mempolicy.h>
#include <linux/mman.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21U << MAP_HUGE_SHIFT)
#endif
#ifndef MAP_HUGE_1GB
#define MAP_HUGE_1GB (30U << MAP_HUGE_SHIFT)
#endif
#ifndef MPOL_BIND
#define MPOL_BIND 2
#endif
#ifndef MPOL_MF_STRICT
#define MPOL_MF_STRICT (1U << 0U)
#endif
#ifndef MPOL_MF_MOVE
#define MPOL_MF_MOVE (1U << 1U)
#endif

export module engine.hugepage:pages;

import std;
import engine.core;
import :error;
import :policy;

namespace engine::hugepage {

[[nodiscard]] auto huge_flag_for(PageSize size) -> unsigned {
	switch (size) {
	case PageSize::Size2MiB:
		return static_cast<unsigned>(MAP_HUGE_2MB);
	case PageSize::Size1GiB:
		return static_cast<unsigned>(MAP_HUGE_1GB);
	}
	std::unreachable();
}

[[nodiscard]] auto failure_from_errno(int code) -> HugepageError {
	return HugepageError{.failure = code == ENOMEM ? Failure::Exhausted : Failure::Refused};
}

/**
 * Maps `bytes` (a multiple of `page_bytes_for(policy.page_size)`) of zeroed memory from the reserved hugetlb pool,
 * optionally binds the VMA strictly to NUMA node 0 and locks process memory, then sequentially pre-warms every
 * hugepage so the serving path never takes a page fault.
 */
[[nodiscard]] auto map_pages(std::size_t bytes, AllocationPolicy policy) -> core::Result<std::span<std::byte>, HugepageError> {
	auto const mmap_flags = static_cast<int>(static_cast<unsigned>(MAP_PRIVATE) | static_cast<unsigned>(MAP_ANONYMOUS) |
	                                         static_cast<unsigned>(MAP_HUGETLB) | huge_flag_for(policy.page_size));
	auto* const base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, mmap_flags, -1, 0);
	if (base == MAP_FAILED) {
		return std::unexpected(failure_from_errno(errno));
	}

	if (policy.numa == NumaPolicy::Node0) {
		// Linux get_nodes() examines (maxnode - 1) bits of nodemask, so maxnode = 2 binds strictly to bit 0 (node 0).
		auto const nodemask = 1UL;
		auto const maxnode = 2UL;
		auto const mbind_flags = static_cast<unsigned long>(MPOL_MF_STRICT) | static_cast<unsigned long>(MPOL_MF_MOVE);
		if (::syscall(__NR_mbind, base, bytes, static_cast<unsigned long>(MPOL_BIND), &nodemask, maxnode, mbind_flags) < 0) {
			auto const code = errno;
			std::ignore = ::munmap(base, bytes);
			return std::unexpected(failure_from_errno(code));
		}
	}

	if (policy.lock == MemoryLock::LockAll) {
		auto const lock_flags = static_cast<int>(static_cast<unsigned>(MCL_CURRENT) | static_cast<unsigned>(MCL_FUTURE));
		if (::mlockall(lock_flags) < 0) {
			auto const code = errno;
			std::ignore = ::munmap(base, bytes);
			return std::unexpected(failure_from_errno(code));
		}
	}

	// Sequential pre-warm faults every hugepage on the bound NUMA node now rather than on the first token.
	auto const stride = page_bytes_for(policy.page_size);
	auto* const raw = static_cast<std::byte*>(base);
	for (auto offset = std::size_t{0}; offset < bytes; offset += stride) {
		/* SAFETY: `offset < bytes` lies inside the mapped writable region; volatile prevents eliding the fault store. */
		*static_cast<std::byte volatile*>(raw + offset) = std::byte{0};
	}

	/* SAFETY: the kernel mapped `bytes` writable bytes at `base`; the span lives until `unmap_pages`. */
	return std::span{raw, bytes};
}

auto unmap_pages(std::span<std::byte> pages) -> void {
	// Unmapping a whole mapping this unit made cannot fail.
	std::ignore = ::munmap(pages.data(), pages.size());
}

}
