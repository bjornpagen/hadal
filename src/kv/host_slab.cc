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
	HostSlotIndex slot;
	SnapshotState state;
	std::uint64_t stamp;
	[[nodiscard]] constexpr auto operator==(HostSlotInfo const&) const -> bool = default;
};

/** Each live handle owns one contiguous run of host blocks, starting at `slot`. Releasing it frees the entire run. */
export template<Geometry G>
class BasicHostSlab {
	static_assert(sound(G) && host_dma_blocks(G) <= std::numeric_limits<HostSlotIndex>::max());
	static constexpr auto slot_count = G.host_slab_capacity;
	using Slots = handle::Table<HostSlotInfo, HostSnapshotHandle, slot_count, handle::generation_bits_for(slot_count)>;

public:
	BasicHostSlab() = default;
	BasicHostSlab(BasicHostSlab const&) = delete;
	auto operator=(BasicHostSlab const&) -> BasicHostSlab& = delete;
	BasicHostSlab(BasicHostSlab&&) noexcept = default;
	auto operator=(BasicHostSlab&&) noexcept -> BasicHostSlab& = default;
	~BasicHostSlab() = default;

	[[nodiscard]] static constexpr auto capacity() -> Count { return slot_count; }
	[[nodiscard]] auto live_count() const -> Count { return slots_.live_count(); }
	[[nodiscard]] auto free_slots() const -> Count { return slots_.free_count(); }
	[[nodiscard]] auto full() const -> bool { return free_slots() == 0; }

	[[nodiscard]] auto reserve(SnapshotState const& state) -> core::Result<HostSnapshotHandle, HostSlabFull> {
		auto const pages = state.kv_blocks(G.block_tokens);
		if (full() || pages > host_dma_blocks(G) - G.snapshot_blocks) { return std::unexpected(HostSlabFull{.capacity = slot_count}); }
		// Derive runs once per live handle. Releasing it leaves no second allocation behind.
		auto live = slots_.handles() | std::views::transform([&](auto h) { return run(h); }) | std::ranges::to<std::vector>();
		std::ranges::sort(live);
		auto const needed = pages + G.snapshot_blocks;
		auto start = Count{0};
		for (auto const& [first, end] : live) {
			if (start + needed <= first) { break; }
			start = end;
		}
		if (start + needed > host_dma_blocks(G)) { return std::unexpected(HostSlabFull{.capacity = slot_count}); }
		auto const handle = slots_.insert(HostSlotInfo{.slot = core::narrow<HostSlotIndex>(start), .state = state, .stamp = ++clock_});
		core::invariant(handle.has_value());
		return *handle;
	}

	[[nodiscard]] auto try_get(HostSnapshotHandle handle) const -> std::optional<HostSlotInfo> { return slots_.try_get(handle); }
	[[nodiscard]] auto get(HostSnapshotHandle handle) const -> HostSlotInfo { return slots_.get(handle); }

	// A protected run splits the largest span even after every other host snapshot is evicted.
	[[nodiscard]] auto largest_after_eviction(std::optional<HostSnapshotHandle> held) const -> Count {
		if (!held) { return host_dma_blocks(G); }
		auto const [first, end] = run(*held);
		return std::max<Count>(first, host_dma_blocks(G) - end);
	}

	auto touch(HostSnapshotHandle handle) -> void { slots_.get(handle).stamp = ++clock_; }
	auto release(HostSnapshotHandle handle) -> void { slots_.release(handle); }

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

	[[nodiscard]] auto handles() const { return slots_.handles(); }

private:
	[[nodiscard]] auto run(HostSnapshotHandle handle) const -> std::pair<HostSlotIndex, HostSlotIndex> {
		auto const& entry = slots_.get(handle);
		return {entry.slot, core::narrow<HostSlotIndex>(entry.slot + entry.state.kv_blocks(G.block_tokens) + G.snapshot_blocks)};
	}

	Slots slots_;
	std::uint64_t clock_ = 0;
};

export using HostSlab = BasicHostSlab<model_geometry>;

}
