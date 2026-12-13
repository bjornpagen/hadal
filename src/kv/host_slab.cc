// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:host_slab;

import std;
import engine.core;
import engine.handle;
import :geometry;
import :snapshot;

namespace engine::kv {

export struct [[nodiscard]] HostSlabFull {
	Count capacity;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Transient; }
	[[nodiscard]] constexpr auto operator==(HostSlabFull const&) const -> bool = default;
};

export struct HostSlotInfo {
	std::vector<HostBlockIndex> pages;
	SnapshotState state;
	std::uint64_t stamp;
	[[nodiscard]] constexpr auto operator==(HostSlotInfo const&) const -> bool = default;
};

// Both cards share the page order. The first snapshot_blocks pages carry recurrent state, the rest the prefix.
export template<Geometry G>
class BasicHostSlab {
	static_assert(sound(G) && host_dma_blocks <= std::numeric_limits<HostBlockIndex>::max());
	static constexpr auto slot_count = G.host_slab_capacity;
	using Slots = handle::Table<HostSlotInfo, HostSnapshotHandle, slot_count, handle::generation_bits_for(slot_count)>;

public:
	BasicHostSlab() : free_(host_dma_blocks) { std::ranges::iota(free_, HostBlockIndex{0}); }
	BasicHostSlab(BasicHostSlab const&) = delete;
	auto operator=(BasicHostSlab const&) -> BasicHostSlab& = delete;
	BasicHostSlab(BasicHostSlab&&) noexcept = default;
	auto operator=(BasicHostSlab&&) noexcept -> BasicHostSlab& = default;
	~BasicHostSlab() = default;

	[[nodiscard]] static constexpr auto capacity() -> Count { return slot_count; }
	[[nodiscard]] auto live_count() const -> Count { return slots_.live_count(); }
	[[nodiscard]] auto used_blocks() const -> Count { return host_dma_blocks - free_.size(); }

	[[nodiscard]] auto reserve(SnapshotState state) -> core::Result<HostSnapshotHandle, HostSlabFull> {
		auto const needed = state.kv_blocks(G.block_tokens) + G.snapshot_blocks;
		// Free pages need never be adjacent, even when a pending restore holds a disjoint set.
		if (slots_.free_count() == 0 || needed > free_.size()) { return std::unexpected(HostSlabFull{.capacity = slot_count}); }
		auto const pages = std::span{free_}.last(needed);
		auto const handle = slots_.insert(HostSlotInfo{.pages = {pages.begin(), pages.end()}, .state = state, .stamp = ++clock_});
		core::invariant(handle.has_value());
		free_.resize(free_.size() - needed);
		return *handle;
	}

	[[nodiscard]] auto get(HostSnapshotHandle handle) const -> HostSlotInfo const& { return slots_.get(handle); }
	auto touch(HostSnapshotHandle handle) -> void { slots_.get(handle).stamp = ++clock_; }
	auto release(HostSnapshotHandle handle) -> void {
		auto const& pages = get(handle).pages;
		core::invariant(pages.size() <= used_blocks());
		free_.append_range(pages);
		slots_.release(handle);
	}

	[[nodiscard]] auto oldest(std::optional<HostSnapshotHandle> protected_handle) const -> std::optional<HostSnapshotHandle> {
		auto best = std::optional<HostSnapshotHandle>{};
		auto best_stamp = std::uint64_t{0};
		for (auto const handle : slots_.handles()) {
			if (handle == protected_handle) { continue; }
			auto const stamp = slots_.get(handle).stamp;
			if (!best || stamp < best_stamp) {
				best = handle;
				best_stamp = stamp;
			}
		}
		return best;
	}

private:
	std::vector<HostBlockIndex> free_;
	Slots slots_;
	std::uint64_t clock_ = 0;
};

export using HostSlab = BasicHostSlab<model_geometry>;

}
