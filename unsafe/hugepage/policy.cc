// SPDX-License-Identifier: AGPL-3.0-only
export module engine.hugepage:policy;

import std;

namespace engine::hugepage {

/** The default 2 MiB hugepage size and granule. */
export inline constexpr std::size_t page_bytes = std::size_t{2} << 20U;

/** The 1 GiB hugepage size and granule for large host tables (PLE, embeddings). */
export inline constexpr std::size_t page_bytes_1gib = std::size_t{1} << 30U;

/** Which hugetlb page size backs a region on Linux. */
export enum class PageSize : std::uint8_t {
	Size2MiB,
	Size1GiB,
};

/** Whether a region's physical pages are bound strictly to NUMA node 0 (the GPUs' root complex). */
export enum class NumaPolicy : std::uint8_t {
	Any,
	Node0,
};

/** Whether mapping locks the process's resident and future mappings in RAM so no swap or reclaim stalls occur. */
export enum class MemoryLock : std::uint8_t {
	None,
	LockAll,
};

/** Explicit physical placement and locking policy for a hugepage region. */
export struct AllocationPolicy {
	PageSize page_size;
	NumaPolicy numa;
	MemoryLock lock;

	[[nodiscard]] constexpr auto operator==(AllocationPolicy const&) const -> bool = default;
};

/** The granule in bytes that a region's length rounds up to for `size`. */
export [[nodiscard]] constexpr auto page_bytes_for(PageSize size) -> std::size_t {
	switch (size) {
	case PageSize::Size2MiB:
		return page_bytes;
	case PageSize::Size1GiB:
		return page_bytes_1gib;
	}
	std::unreachable();
}

}
