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
export template<Count Capacity>
class BasicHostSlab {
	static_assert(Capacity > 0 && Capacity <= std::numeric_limits<std::uint32_t>::max());
	using Slots = handle::Table<HostSlotInfo, HostSnapshotHandle, Capacity, handle::generation_bits_for(Capacity)>;

public:
	BasicHostSlab() = default;
	BasicHostSlab(BasicHostSlab const&) = delete;
	auto operator=(BasicHostSlab const&) -> BasicHostSlab& = delete;
	BasicHostSlab(BasicHostSlab&&) noexcept = default;
	auto operator=(BasicHostSlab&&) noexcept -> BasicHostSlab& = default;
	~BasicHostSlab() = default;

	[[nodiscard]] static constexpr auto capacity() -> Count { return Capacity; }
	[[nodiscard]] auto live_count() const -> Count { return slots_.live_count(); }
	[[nodiscard]] auto free_slots() const -> Count { return Capacity - slots_.live_count() - slots_.retired_count(); }
	[[nodiscard]] auto full() const -> bool { return free_slots() == 0; }

	template<Geometry G>
	[[nodiscard]] auto reserve(SnapshotState const& state) -> core::Result<HostSnapshotHandle, HostSlabFull> {
		static_assert(Capacity == G.host_slab_capacity && host_dma_blocks(G) <= std::numeric_limits<HostSlotIndex>::max());
		// A released or restored snapshot must leave no allocation behind in a second owner.
		auto live = slots_.handles() | std::ranges::to<std::vector>();
		std::ranges::sort(live, {}, [&](auto h) { return slots_.get(h).slot; });
		auto const needed = state.kv_blocks(G.block_tokens) + G.snapshot_blocks;
		auto start = Count{0};
		for (auto h : live) {
			auto const& entry = slots_.get(h);
			if (start + needed <= entry.slot) { break; }
			start = entry.slot + entry.state.kv_blocks(G.block_tokens) + G.snapshot_blocks;
		}
		if (full() || start + needed > host_dma_blocks(G)) {
			return std::unexpected(HostSlabFull{.capacity = Capacity});
		}
		auto const handle = slots_.insert(HostSlotInfo{.slot = core::narrow<HostSlotIndex>(start), .state = state, .stamp = ++clock_});
		core::invariant(handle.has_value());
		return *handle;
	}

	[[nodiscard]] auto try_get(HostSnapshotHandle handle) const -> std::optional<HostSlotInfo> {
		return slots_.try_get(handle).transform([](HostSlotInfo const& e) { return e; });
	}

	auto touch(HostSnapshotHandle handle) -> void { slots_.get(handle).stamp = ++clock_; }
	auto release(HostSnapshotHandle handle) -> void { slots_.release(handle); }

	[[nodiscard]] auto oldest(std::optional<HostSnapshotHandle> protected_handle) const -> std::optional<HostSnapshotHandle> {
		auto best = std::optional<HostSnapshotHandle>{};
		auto best_stamp = std::uint64_t{0};
		for (auto const handle : slots_.handles()) {
			if (protected_handle && handle == *protected_handle) {
				continue;
			}
			if (auto const entry = slots_.try_get(handle); entry && (!best || entry->stamp < best_stamp)) {
				best = handle;
				best_stamp = entry->stamp;
			}
		}
		return best;
	}

	[[nodiscard]] auto handles() const { return slots_.handles(); }

private:
	Slots slots_;
	std::uint64_t clock_ = 0;
};

export using HostSlab = BasicHostSlab<model_host_slab_capacity>;

}
