// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:device;

import std;
import :geometry;
import :snapshot;

namespace engine::kv {

/** Copies only committed positions and complete index groups. The next writer owns the suffix. */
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

// The last live page may belong to the victim. Its recurrent state already has a home in the slot.
export struct ParkSnapshot {
	std::vector<BlockIndex> kv_blocks;
	std::variant<Slot, std::vector<BlockIndex>> source;
	std::vector<HostBlockIndex> host_pages;
	SnapshotState state;
};

// Restoring into the live slot needs only the prefix pages, even when the cache cannot retain a copy.
export struct RestoreSnapshot {
	std::vector<HostBlockIndex> host_pages;
	std::vector<BlockIndex> kv_blocks;
	Slot slot;
	SnapshotState state;
};

/** Geometry-independent pool command sequence applied in order before any kernel reads touched blocks or tables. */
export using Command = std::variant<CopyPrefix, SetTableRows, SaveSnapshot, LoadSnapshot, ParkSnapshot, RestoreSnapshot>;

/** A device the pool can drive: it accepts the pool's commands in order. */
export template<class D>
concept Device = requires(D& device, Command const& command) { device.apply(command); };

}
