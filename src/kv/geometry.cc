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

	[[nodiscard]] constexpr auto operator==(Geometry const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto sound(Geometry g) -> bool {
	// The position and snapshot spans must fit before a pool can multiply their dimensions.
	return g.block_tokens > 0 && g.table_blocks > 0 && g.snapshot_blocks > 0 && g.snapshot_capacity > 0 &&
	       g.host_slab_capacity > 0 && g.snapshot_capacity <= g.pool_blocks / g.snapshot_blocks &&
	       g.table_blocks <= std::numeric_limits<Count>::max() / g.block_tokens &&
	       g.pool_blocks <= std::numeric_limits<std::uint32_t>::max() && g.host_slab_capacity <= std::numeric_limits<std::uint32_t>::max();
}

export [[nodiscard]] constexpr auto table_positions(Geometry g) -> Count { return g.table_blocks * g.block_tokens; }

// One independent prefix per live slot can cover the entire device pool. Each also has its own recurrent state.
export [[nodiscard]] consteval auto host_dma_blocks(Geometry g) -> Count {
	return g.pool_blocks + std::min(model::slots, g.host_slab_capacity) * g.snapshot_blocks;
}

export [[nodiscard]] consteval auto host_dma_bytes(Geometry g) -> Count {
	return model::cards * host_dma_blocks(g) * model::tier_a_budget.kv_block_bytes;
}

export [[nodiscard]] constexpr auto geometry_for(model::VramBudget const& budget) -> Geometry {
	return {.block_tokens = model::kv_block_tokens,
	        .pool_blocks = budget.pool_blocks,
	        .table_blocks = std::min(model::kv_table_blocks, budget.pool_blocks),
	        .snapshot_blocks = budget.snapshot_blocks,
	        .snapshot_capacity = budget.snapshot_capacity};
}

export inline constexpr auto model_geometry = geometry_for(model::tier_a_budget);

static_assert(sound(model_geometry) && table_positions(model_geometry) >= model::max_positions);
static_assert(host_dma_blocks(model_geometry) >= model_geometry.table_blocks + model_geometry.snapshot_blocks);
static_assert(model_geometry.host_slab_capacity >= model::slots);
static_assert(host_dma_blocks(model_geometry) >= model_geometry.pool_blocks + model::slots * model_geometry.snapshot_blocks);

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
