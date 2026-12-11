// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:geometry;

import std;
import engine.core;
import engine.handle;
import engine.model;

namespace engine::kv {

export using handle::generation_bits_for;
export using model::Count;

// @limitKind provisional
// @guards Pinned host-RAM LRU slab slot count for parked 4-state snapshots on >= 128 GiB DDR4 dual-EPYC host.
// @measure Measure warm TTFT hit rate and 1 GiB/2 MiB hugetlbfs footprint across coding-agent multi-turn traces on Linux.
export inline constexpr Count model_host_slab_capacity = 256;

export struct Geometry {
	Count block_tokens;
	Count pool_blocks;
	Count table_blocks;
	Count snapshot_blocks;
	Count snapshot_capacity;
	Count host_slab_capacity = model_host_slab_capacity;
};

export [[nodiscard]] constexpr auto sound(Geometry g) -> bool {
	return g.block_tokens > 0 && g.pool_blocks > 0 && g.table_blocks > 0 && g.snapshot_blocks > 0 && g.snapshot_capacity > 0 &&
	       g.host_slab_capacity > 0 && g.snapshot_capacity * g.snapshot_blocks <= g.pool_blocks &&
	       g.pool_blocks <= std::numeric_limits<std::uint32_t>::max() && g.host_slab_capacity <= std::numeric_limits<std::uint32_t>::max();
}

export [[nodiscard]] constexpr auto table_positions(Geometry g) -> Count { return g.table_blocks * g.block_tokens; }

export inline constexpr Geometry model_geometry = {
    .block_tokens = model::kv_block_tokens,
    .pool_blocks = model::pool_blocks,
    .table_blocks = model::kv_table_blocks,
    .snapshot_blocks = model::snapshot_blocks,
    .snapshot_capacity = model::snapshot_capacity,
    .host_slab_capacity = model_host_slab_capacity,
};

static_assert(sound(model_geometry) && table_positions(model_geometry) >= model::max_positions);

export using BlockIndex = std::uint32_t;
export using HostSlotIndex = std::uint32_t;

export struct BlockHandle {
	std::uint64_t bits;
	[[nodiscard]] constexpr auto operator==(BlockHandle const&) const -> bool = default;
};

export struct SnapshotHandle {
	std::uint64_t bits;
	[[nodiscard]] constexpr auto operator==(SnapshotHandle const&) const -> bool = default;
};

export struct HostSnapshotHandle {
	std::uint64_t bits;
	[[nodiscard]] constexpr auto operator==(HostSnapshotHandle const&) const -> bool = default;
};

/** One of the engine's fixed slots: an index below `model::slots`, by construction. */
export class Slot {
public:
	[[nodiscard]] static constexpr auto at(Count index) -> Slot {
		core::invariant(index < model::slots);
		return Slot{core::narrow<std::uint8_t>(index)};
	}
	[[nodiscard]] constexpr auto index() const -> Count { return index_; }
	[[nodiscard]] constexpr auto operator==(Slot const&) const -> bool = default;

private:
	constexpr explicit Slot(std::uint8_t index) : index_{index} {}
	std::uint8_t index_;
};

}
