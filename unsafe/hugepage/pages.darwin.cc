// SPDX-License-Identifier: AGPL-3.0-only
module;

// The darwin page backend: ordinary anonymous mappings. Darwin on arm64 has no hugetlb or NUMA mbind, and locking
// virtual memory fails under sanitizers; the region records the same policy surface so host tests match production.
#include <cerrno>
#include <sys/mman.h>

export module engine.hugepage:pages;

import std;
import engine.posix;

namespace engine::hugepage {

/** Maps `bytes` of zeroed memory in ordinary anonymous pages; returns errno on failure. */
[[nodiscard]] auto map_pages(std::size_t bytes, std::size_t /*granule*/, std::optional<unsigned> /*numa_node*/,
                             std::optional<std::size_t> /*lock_bytes*/) -> std::expected<posix::Mmap, int> {
	auto* const base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (base == MAP_FAILED) {
		return std::unexpected(errno);
	}
	return posix::Mmap::adopt(base, bytes);
}

}
