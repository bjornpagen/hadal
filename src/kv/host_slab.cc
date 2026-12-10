// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:host_slab;

import std;
import engine.core;
import engine.handle;
import :geometry;
import :snapshot;

namespace engine::kv {

/** The pinned host-RAM LRU slab has no free slot; the caller may evict the oldest entry and retry. */
export struct [[nodiscard]] HostSlabFull {
	Count capacity;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return core::Retry::Transient;
	}

	[[nodiscard]] constexpr auto operator==(HostSlabFull const&) const -> bool = default;
};

/** Metadata for one 4-state session snapshot currently parked in pinned host RAM (`HostSlab`). */
export struct HostSlotInfo {
	HostSlotIndex slot;
	SnapshotState state;
	std::uint64_t stamp;

	[[nodiscard]] constexpr auto operator==(HostSlotInfo const&) const -> bool = default;
};

struct HostEntry {
	SnapshotState state;
	std::uint64_t stamp;
};

/**
 * Pinned host-RAM LRU tier descriptor holding demoted 4-state Qwen4 session snapshots (`QSA KV + Indexer K + GDN +
 * PLE + DFlash2`) so resting VRAM snapshots spill cleanly to host RAM instead of dropping to cold prefill.
 *
 * Owns only host-side bookkeeping and generational handles; the pinned 1 GiB/2 MiB hugetlbfs DMA buffers are keyed by
 * `HostSlotIndex` and driven asynchronously via `ParkSnapshot` / `RestoreSnapshot` device commands.
 */
export template<Count Capacity>
class BasicHostSlab {
	static_assert(Capacity > 0 && Capacity <= std::numeric_limits<std::uint32_t>::max());

	static constexpr std::uint8_t generation_bits = generation_bits_for(Capacity);
	using Slots = handle::Table<HostEntry, HostSnapshotHandle, Capacity, generation_bits>;

public:
	BasicHostSlab() = default;
	BasicHostSlab(BasicHostSlab const&) = delete;
	auto operator=(BasicHostSlab const&) -> BasicHostSlab& = delete;
	BasicHostSlab(BasicHostSlab&&) noexcept = default;
	auto operator=(BasicHostSlab&&) noexcept -> BasicHostSlab& = default;
	~BasicHostSlab() = default;

	[[nodiscard]] static constexpr auto capacity() -> Count {
		return Capacity;
	}

	[[nodiscard]] auto live_count() const -> Count {
		return slots_.live_count();
	}

	[[nodiscard]] auto free_slots() const -> Count {
		return Capacity - slots_.live_count() - slots_.retired_count();
	}

	[[nodiscard]] auto full() const -> bool {
		return free_slots() == 0;
	}

	/** Reserves a pinned host-RAM slot for `state`, stamped as most recently used; returns `HostSlabFull` when full. */
	[[nodiscard]] auto reserve(SnapshotState const& state) -> core::Result<HostSnapshotHandle, HostSlabFull> {
		if (full()) {
			return std::unexpected(HostSlabFull{.capacity = Capacity});
		}
		clock_ += 1;
		auto const handle = slots_.insert(HostEntry{.state = state, .stamp = clock_});
		core::invariant(handle.has_value());
		return *handle;
	}

	/** Looks up a live parked snapshot by handle; nullopt if stale or released. */
	[[nodiscard]] auto try_get(HostSnapshotHandle handle) const -> std::optional<HostSlotInfo> {
		auto const entry = slots_.try_get(handle);
		if (!entry) {
			return std::nullopt;
		}
		return HostSlotInfo{
		    .slot = core::narrow<HostSlotIndex>(Slots::index(handle)),
		    .state = entry->state,
		    .stamp = entry->stamp,
		};
	}

	/** The pinned host-RAM slot index for a live handle. */
	[[nodiscard]] auto slot_index(HostSnapshotHandle handle) const -> HostSlotIndex {
		core::invariant(slots_.try_get(handle).has_value());
		return core::narrow<HostSlotIndex>(Slots::index(handle));
	}

	/** Marks a live parked snapshot as most recently accessed on the LRU clock. */
	auto touch(HostSnapshotHandle handle) -> void {
		auto& entry = slots_.get(handle);
		clock_ += 1;
		entry.stamp = clock_;
	}

	/** Releases a parked host-RAM slot and invalidates its handle. */
	auto release(HostSnapshotHandle handle) -> void {
		slots_.release(handle);
	}

	/** The least recently used live parked snapshot (optionally excluding `protected_handle`), or nullopt if none. */
	[[nodiscard]] auto oldest(std::optional<HostSnapshotHandle> protected_handle) const -> std::optional<HostSnapshotHandle> {
		auto best = std::optional<HostSnapshotHandle>{};
		auto best_stamp = std::uint64_t{0};
		for (auto const handle : slots_.handles()) {
			if (protected_handle && handle == *protected_handle) {
				continue;
			}
			auto const entry = slots_.try_get(handle);
			if (!entry) {
				continue;
			}
			if (!best || entry->stamp < best_stamp) {
				best = handle;
				best_stamp = entry->stamp;
			}
		}
		return best;
	}

	/** Every live parked handle in slot order; valid while nothing is reserved or released. */
	[[nodiscard]] auto handles() const {
		return slots_.handles();
	}

private:
	Slots slots_;
	std::uint64_t clock_ = 0;
};

/** The engine's pinned host-RAM LRU slab, sized to `model_host_slab_capacity`. */
export using HostSlab = BasicHostSlab<model_host_slab_capacity>;

}
