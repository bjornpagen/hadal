// SPDX-License-Identifier: AGPL-3.0-only
export module engine.hugepage:region;

import std;
import engine.core;
import :error;
import :policy;
import :pages;

namespace engine::hugepage {

/**
 * Zeroed, writable, page-aligned host memory in hugepages, unmapped when its owner dies: what the driver pins and maps
 * into the cards for the embedding table, PLE table, and rings, so the cards' pcie reads and host lookups walk few,
 * large pages. Its size is the requested size rounded up to whole pages of `policy.page_size`; a moved-from region
 * holds no bytes.
 */
export class Region {
public:
	[[nodiscard]] static auto allocate(std::size_t bytes, AllocationPolicy policy) -> core::Result<Region, HugepageError> {
		auto const granule = page_bytes_for(policy.page_size);
		core::invariant(bytes > 0);
		core::invariant(bytes <= std::numeric_limits<std::size_t>::max() - (granule - 1));
		auto const rounded = (bytes + granule - 1) / granule * granule;
		return map_pages(rounded, policy).transform([policy](std::span<std::byte> pages) {
			return Region{pages, policy};
		});
	}

	Region(Region const&) = delete;
	auto operator=(Region const&) -> Region& = delete;

	Region(Region&& other) noexcept : pages_{std::exchange(other.pages_, {})}, policy_{other.policy_} {}

	auto operator=(Region&& other) noexcept -> Region& {
		std::swap(pages_, other.pages_);
		std::swap(policy_, other.policy_);
		return *this;
	}

	~Region() {
		// A moved-from region holds no bytes.
		if (!pages_.empty()) {
			unmap_pages(pages_);
		}
	}

	[[nodiscard]] auto bytes() -> std::span<std::byte> {
		return pages_;
	}

	[[nodiscard]] auto bytes() const -> std::span<std::byte const> {
		return pages_;
	}

	[[nodiscard]] auto policy() const -> AllocationPolicy {
		return policy_;
	}

private:
	Region(std::span<std::byte> pages, AllocationPolicy policy) : pages_{pages}, policy_{policy} {}

	std::span<std::byte> pages_;
	AllocationPolicy policy_;
};

}
