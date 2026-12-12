// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:device;

import std;
import :geometry;
import :snapshot;

namespace engine::kv {

/** Zeroes every position of `block` on both cards so masked attention rows never multiply by NaN. */
export struct ZeroBlock {
	BlockIndex block;
};

/** Copies positions `[0, positions)` of `source` into `target` and zeroes the remainder (copy-on-write). */
export struct CopyPrefix {
	BlockIndex source;
	BlockIndex target;
	Count positions;
};

/** Publishes a contiguous range after its pages are ready on each card's transfer stream. */
export struct SetTableRows {
	Slot slot;
	Count first;
	std::vector<BlockIndex> blocks;
};

/** Atomically saves `slot`'s 4-state session state into `state_blocks`. */
export struct SaveSnapshot {
	Slot slot;
	std::vector<BlockIndex> state_blocks;
	SnapshotState state;
};

/** Atomically restores `slot`'s 4-state session state from `state_blocks`. */
export struct LoadSnapshot {
	Slot slot;
	std::vector<BlockIndex> state_blocks;
	SnapshotState state;
};

/** Demotes a 4-state VRAM snapshot (`kv_blocks` + `state_blocks`) into pinned host-RAM `host_slot`. */
export struct ParkSnapshot {
	std::vector<BlockIndex> kv_blocks;
	std::vector<BlockIndex> state_blocks;
	HostSlotIndex host_slot;
	SnapshotState state;
};

/** Promotes a parked 4-state snapshot from pinned host-RAM `host_slot` back into VRAM `kv_blocks` + `state_blocks`. */
export struct RestoreSnapshot {
	HostSlotIndex host_slot;
	std::vector<BlockIndex> kv_blocks;
	std::vector<BlockIndex> state_blocks;
	SnapshotState state;
};

/** Geometry-independent pool command sequence applied in order before any kernel reads touched blocks or tables. */
export using Command = std::variant<ZeroBlock, CopyPrefix, SetTableRows, SaveSnapshot, LoadSnapshot, ParkSnapshot, RestoreSnapshot>;

/** A device the pool can drive: it accepts the pool's commands in order. */
export template<class D>
concept Device = requires(D& device, Command const& command) { device.apply(command); };

}
