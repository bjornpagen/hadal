// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:device;

import std;
import :geometry;
import :snapshot;

namespace engine::kv {

/**
 * Every position of `block` reads zero, on both cards. The pool zeroes each block it adds to a table, so attention,
 * which masks scores past a slot's length but still multiplies those rows of v by zero, never meets a NaN left by a
 * former snapshot or by memory never written.
 */
export struct ZeroBlock {
	BlockIndex block;
};

/**
 * Positions [0, positions) of `target` become those of `source`, and the rest of `target` reads zero, on both cards:
 * the copy in copy-on-write, which keeps exactly the positions the writing slot holds.
 */
export struct CopyPrefix {
	BlockIndex source;
	BlockIndex target;
	Count positions;
};

/** Entry `entry` of `slot`'s block table on the device names `block`. */
export struct SetTableEntry {
	Slot slot;
	Count entry;
	BlockIndex block;
};

/**
 * Atomically saves `slot`'s 4-state Qwen4 session state (30-layer GDN recurrent + conv1d, Layer-2 PLE dilated conv +
 * 2-token EOS-reset history, compact DFlash2 W=2,048 KV ring, plus QSA KV + compressed Indexer metadata) into `blocks`.
 */
export template<Geometry G>
struct SaveSnapshot {
	Slot slot;
	std::array<BlockIndex, G.snapshot_blocks> blocks;
	SnapshotState state;
};

/** Atomically restores `slot`'s 4-state Qwen4 session state from `blocks`. */
export template<Geometry G>
struct LoadSnapshot {
	Slot slot;
	std::array<BlockIndex, G.snapshot_blocks> blocks;
	SnapshotState state;
};

/**
 * Demotes a resting 4-state VRAM snapshot (its QSA KV + Indexer K `kv_blocks` and its GDN/PLE/DFlash2 `state_blocks`)
 * into pinned host-RAM slot `host_slot`. Owning so a host runtime can dispatch it via `stdexec` async DMA without
 * stalling active decode cycles.
 */
export template<Geometry G>
struct ParkSnapshot {
	std::vector<BlockIndex> kv_blocks;
	std::array<BlockIndex, G.snapshot_blocks> state_blocks;
	HostSlotIndex host_slot;
	SnapshotState state;
};

/**
 * Promotes a parked 4-state snapshot from pinned host-RAM slot `host_slot` back into freshly allocated VRAM
 * `kv_blocks` and `state_blocks`. Owning so a host runtime can execute it on an async `stdexec` DMA stream before the
 * resuming slot begins execution.
 */
export template<Geometry G>
struct RestoreSnapshot {
	HostSlotIndex host_slot;
	std::vector<BlockIndex> kv_blocks;
	std::array<BlockIndex, G.snapshot_blocks> state_blocks;
	SnapshotState state;
};

/**
 * What the pool asks of the device. The pool owns no device memory: it decides which block holds what, and the device
 * applies these in the order given, before any kernel that reads the blocks or tables they touch.
 */
export template<Geometry G>
using Command = std::variant<ZeroBlock, CopyPrefix, SetTableEntry, SaveSnapshot<G>, LoadSnapshot<G>, ParkSnapshot<G>, RestoreSnapshot<G>>;

/** A device the pool can drive: it accepts the pool's commands in order. */
export template<class D, Geometry G>
concept Device = requires(D& device, Command<G> const& command) { device.apply(command); };

}
