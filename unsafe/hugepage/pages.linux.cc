// SPDX-License-Identifier: AGPL-3.0-only
module;

// The linux page backend: explicit 2 MiB or 1 GiB hugetlb anonymous mappings, raw mbind(2) to NUMA node 0 without
// libnuma, targeted mlock(2) on the mapped region only, and sequential page-fault pre-warm at setup time.
#include <cerrno>
#include <linux/mempolicy.h>
#include <linux/mman.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

export module engine.hugepage:pages;

import std;
import engine.core;
import engine.posix;

namespace engine::hugepage {

[[nodiscard]] auto huge_flag_for(std::size_t granule) -> unsigned {
	if (granule == (std::size_t{1} << 30U)) {
		return static_cast<unsigned>(MAP_HUGE_1GB);
	}
	core::invariant(granule == (std::size_t{2} << 20U));
	return static_cast<unsigned>(MAP_HUGE_2MB);
}

/**
 * Maps `bytes` (a multiple of `granule`) of zeroed memory from the reserved hugetlb pool, optionally binds the VMA
 * strictly to `numa_node` and locks the region with `mlock(2)`, then pre-warms every hugepage so serving never faults.
 */
[[nodiscard]] auto map_pages(std::size_t bytes, std::size_t granule, std::optional<unsigned> numa_node,
                             std::optional<std::size_t> lock_bytes) -> std::expected<posix::Mmap, int> {
	auto const mmap_flags = static_cast<int>(static_cast<unsigned>(MAP_PRIVATE) | static_cast<unsigned>(MAP_ANONYMOUS) |
	                                         static_cast<unsigned>(MAP_HUGETLB) | huge_flag_for(granule));
	auto* const base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, mmap_flags, -1, 0);
	if (base == MAP_FAILED) {
		return std::unexpected(errno);
	}
	auto mapping = posix::Mmap::adopt(base, bytes);

	if (numa_node) {
		auto const node = *numa_node;
		core::invariant(node < static_cast<unsigned>(std::numeric_limits<unsigned long>::digits));
		// Linux get_nodes() examines (maxnode - 1) bits of nodemask, so maxnode = node + 2 binds strictly to `node`.
		auto const nodemask = 1UL << node;
		auto const maxnode = static_cast<unsigned long>(node) + 2UL;
		auto const mbind_flags = static_cast<unsigned long>(MPOL_MF_STRICT) | static_cast<unsigned long>(MPOL_MF_MOVE);
		if (::syscall(__NR_mbind, mapping.data(), bytes, static_cast<unsigned long>(MPOL_BIND), &nodemask, maxnode, mbind_flags) < 0) {
			auto const code = errno;
			return std::unexpected(code);
		}
	}

	if (lock_bytes) {
		// Lock only this region, never process-wide mlockall() which would pin unrelated multi-GB mmap()ed files.
		if (::mlock(mapping.data(), *lock_bytes) < 0) {
			auto const code = errno;
			return std::unexpected(code);
		}
	}

	// Sequential pre-warm faults every hugepage on the bound NUMA node now rather than on the first token.
	auto* const raw = mapping.data();
	for (auto offset = std::size_t{0}; offset < bytes; offset += granule) {
		/* SAFETY: `offset < bytes` lies inside the mapped writable region; volatile prevents eliding the fault store. */
		*static_cast<std::byte volatile*>(raw + offset) = std::byte{0};
	}

	return mapping;
}

}
