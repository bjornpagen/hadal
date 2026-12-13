// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:geometry;

import std;
import engine.core;
import engine.handle;
import engine.hugepage;
import engine.model;

namespace engine::kv {

export using handle::generation_bits_for;
export using model::Count;

// Both PCIe roots are on socket 0. Leave 64 GiB local for the file-backed PLE table, staging and the OS.
export inline constexpr Count host_snapshot_pages_1g = 192;
constexpr Count host_reservation = host_snapshot_pages_1g * hugepage::page_bytes_1gib;
constexpr Count paired_bytes = model::cards * model::kv_block_bytes;
export inline constexpr Count host_dma_blocks = host_reservation / paired_bytes;
export inline constexpr Count host_dma_bytes = host_dma_blocks * paired_bytes;
export inline constexpr Count host_ple_bytes = model::prefill_max_chunk_tokens * model::hidden;
export inline constexpr Count host_pred_bytes = model::vocab * model::df2_sel_rank * 2;
export inline constexpr Count host_control_pages = 2, host_result_pages = 1;
export inline constexpr Count host_aux_pages_2m = model::divide_up(model::embed_host_bytes, hugepage::page_bytes) +
    model::divide_up(host_pred_bytes, hugepage::page_bytes) + model::divide_up(host_ple_bytes, hugepage::page_bytes) +
    host_control_pages + host_result_pages;
static_assert(host_dma_bytes <= host_reservation && host_reservation - host_dma_bytes < paired_bytes);
static_assert(model::divide_up(host_dma_bytes, hugepage::page_bytes_1gib) == host_snapshot_pages_1g);

export struct Geometry {
	Count block_tokens;
	Count pool_blocks;
	Count table_blocks;
	Count snapshot_blocks;
	Count snapshot_capacity;
	Count host_slab_capacity = 256;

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

export [[nodiscard]] constexpr auto geometry_for(model::VramBudget const& budget) -> Geometry {
	return {.block_tokens = model::kv_block_tokens,
	        .pool_blocks = budget.pool_blocks,
	        .table_blocks = std::min(model::kv_table_blocks, budget.pool_blocks),
	        .snapshot_blocks = budget.snapshot_blocks,
	        .snapshot_capacity = budget.snapshot_capacity};
}

export inline constexpr auto model_geometry = geometry_for(model::tier_a_budget);

static_assert(sound(model_geometry) && table_positions(model_geometry) >= model::max_positions);
// A protected restore can coexist with a full-depth checkpoint for every execution slot.
static_assert(model_geometry.host_slab_capacity > model::slots);
static_assert(host_dma_blocks >= (model::slots + 1) * (model_geometry.table_blocks + model_geometry.snapshot_blocks));

export using BlockIndex = std::uint32_t;
export using HostBlockIndex = std::uint32_t;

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
