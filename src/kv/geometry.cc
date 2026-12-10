// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:geometry;

import std;
import engine.core;
import engine.model;

namespace engine::kv {

export using model::Count;

/**
 * Maximum generational tag width fitting alongside `capacity` slot indices inside a 64-bit `handle::Table` key:
 * `64 - std::bit_width(capacity - 1)` for every `capacity >= 2`, capped at 63 for `capacity == 1` because
 * `handle::Table` forms `(1ULL << GenerationBits) - 1`.
 */
// @limitKind derived: exact remaining bits of a 64-bit generational handle after indexing `capacity` slots.
export [[nodiscard]] consteval auto generation_bits_for(Count capacity) -> std::uint8_t {
	core::invariant(capacity > 0);
	auto const index_bits = std::max<Count>(1, static_cast<Count>(std::bit_width(capacity - 1)));
	return core::narrow<std::uint8_t>(64 - index_bits);
}

static_assert(generation_bits_for(1) == 63);
static_assert(generation_bits_for(2) == 63);
static_assert(generation_bits_for(8) == 61);
static_assert(generation_bits_for(128) == 57);

// @limitKind provisional
// @guards Pinned host-RAM LRU slab slot count for parked 4-state snapshots on >= 128 GiB DDR4 dual-EPYC host.
// @measure Measure warm TTFT hit rate and 1 GiB/2 MiB hugetlbfs footprint across coding-agent multi-turn traces on Linux.
export inline constexpr Count model_host_slab_capacity = 256;

/**
 * The shape of a block pool and its pinned host-RAM spill tier. The engine has one, `model_geometry`; the pool is a
 * template over it so tests can also run it at sizes where exhaustion, sharing, HostSlab spill, and the snapshot cap
 * happen within a few dozen operations.
 */
export struct Geometry {
	/** Positions per block. */
	Count block_tokens;
	/** Blocks of the one VRAM pool that kv and snapshots share. */
	Count pool_blocks;
	/** Entries of one slot's block table. */
	Count table_blocks;
	/** Blocks one 4-state session snapshot occupies in VRAM. */
	Count snapshot_blocks;
	/** Snapshots the VRAM pool holds at most: the cap on the blocks snapshots may take, by construction. */
	Count snapshot_capacity;
	/** Resting 4-state snapshots the pinned host-RAM LRU slab holds before discarding to cold prefill. */
	Count host_slab_capacity = model_host_slab_capacity;
};

/** Whether a geometry describes a pool the bookkeeping can run: every quantity present, and the cap within the pool. */
export [[nodiscard]] constexpr auto sound(Geometry geometry) -> bool {
	return geometry.block_tokens > 0 && geometry.pool_blocks > 0 && geometry.table_blocks > 0 && geometry.snapshot_blocks > 0 &&
	       geometry.snapshot_capacity > 0 && geometry.host_slab_capacity > 0 &&
	       geometry.snapshot_capacity * geometry.snapshot_blocks <= geometry.pool_blocks &&
	       geometry.pool_blocks <= std::numeric_limits<std::uint32_t>::max() &&
	       geometry.host_slab_capacity <= std::numeric_limits<std::uint32_t>::max();
}

/** The most positions one slot's table addresses. */
export [[nodiscard]] constexpr auto table_positions(Geometry geometry) -> Count {
	return geometry.table_blocks * geometry.block_tokens;
}

export inline constexpr Geometry model_geometry = {
    .block_tokens = model::kv_block_tokens,
    .pool_blocks = model::pool_blocks,
    .table_blocks = model::kv_table_blocks,
    .snapshot_blocks = model::snapshot_blocks,
    .snapshot_capacity = model::snapshot_capacity,
    .host_slab_capacity = model_host_slab_capacity,
};

static_assert(sound(model_geometry));
static_assert(table_positions(model_geometry) >= model::max_positions, "a slot's table addresses its longest sequence");

/** A block's index in the VRAM pool. The same index names the same block on both cards, each holding its own kv heads. */
export using BlockIndex = std::uint32_t;

/** A pinned host-RAM slab slot index for async DMA park/restore transfers. */
export using HostSlotIndex = std::uint32_t;

/** A generational reference to a live block of the VRAM pool. */
export struct BlockHandle {
	std::uint64_t bits;

	[[nodiscard]] constexpr auto operator==(BlockHandle const&) const -> bool = default;
};

/** A generational reference to a live 4-state snapshot in the VRAM pool. */
export struct SnapshotHandle {
	std::uint64_t bits;

	[[nodiscard]] constexpr auto operator==(SnapshotHandle const&) const -> bool = default;
};

/** A generational reference to a parked 4-state snapshot in pinned host RAM (`HostSlab`). */
export struct HostSnapshotHandle {
	std::uint64_t bits;

	[[nodiscard]] constexpr auto operator==(HostSnapshotHandle const&) const -> bool = default;
};

/** One of the engine's fixed slots: an index below `model::slots`, by construction. */
export class Slot {
public:
	/** The slot at a program-guaranteed index. */
	[[nodiscard]] static constexpr auto at(Count index) -> Slot {
		core::invariant(index < model::slots);
		return Slot{core::narrow<std::uint8_t>(index)};
	}

	[[nodiscard]] constexpr auto index() const -> Count {
		return index_;
	}

	[[nodiscard]] constexpr auto operator==(Slot const&) const -> bool = default;

private:
	constexpr explicit Slot(std::uint8_t index) : index_{index} {}

	std::uint8_t index_;
};

}
