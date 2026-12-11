// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:pool;

import std;
import engine.core;
import engine.handle;
import engine.model;
import :device;
import :geometry;
import :host_slab;
import :snapshot;

namespace engine::kv {

/** The pool has fewer free blocks than requested; `needed - free` is the shortfall eviction or preemption must cover. */
export struct [[nodiscard]] Exhausted {
	Count needed;
	Count free;

	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Transient; }
	[[nodiscard]] constexpr auto operator==(Exhausted const&) const -> bool = default;
};

/** Why a VRAM snapshot was refused; the prefix cache can demote or evict and retry. */
export enum class SnapshotShortage : std::uint8_t { Capacity, Blocks };

[[nodiscard]] constexpr auto retry_of(SnapshotShortage shortage) -> core::Retry {
	switch (shortage) {
	case SnapshotShortage::Capacity:
	case SnapshotShortage::Blocks:
		return core::Retry::Transient;
	}
	std::unreachable();
}

export struct [[nodiscard]] SnapshotRefused {
	SnapshotShortage shortage;

	[[nodiscard]] constexpr auto retry() const -> core::Retry { return retry_of(shortage); }
	[[nodiscard]] constexpr auto operator==(SnapshotRefused const&) const -> bool = default;
};

/** Why promoting a parked 4-state snapshot from `HostSlab` back into VRAM was refused. */
export struct [[nodiscard]] RestoreRefused {
	SnapshotShortage shortage;
	Count needed_blocks;
	Count free_blocks;

	[[nodiscard]] constexpr auto retry() const -> core::Retry { return retry_of(shortage); }
	[[nodiscard]] constexpr auto operator==(RestoreRefused const&) const -> bool = default;
};

export struct References {
	Count tables;
	Count held;

	[[nodiscard]] constexpr auto operator==(References const&) const -> bool = default;
};

/** `slot` holds `[0, length)` and is about to write `[length, until)`; CoW copies keep only positions below `length`. */
export struct Extend {
	Slot slot;
	Count length;
	Count until;
};

export struct RestoredSnapshot {
	SnapshotHandle snapshot;
	std::vector<BlockHandle> kv_blocks;
	SnapshotState state;
};

struct KvBlock {
	References references;
};

struct SnapshotPart {
	Count part;
};

using BlockUse = std::variant<KvBlock, SnapshotPart>;
enum class Holder : std::uint8_t { Table, Reference };

template<Geometry G>
struct SnapshotRecord {
	std::array<BlockHandle, G.snapshot_blocks> parts;
	SnapshotState state;
};

/**
 * Host-side bookkeeping of the unified VRAM pool shared by QSA KV + compressed Indexer K blocks and atomic 4-state
 * Qwen4 snapshots, backed by `HostSlab` spill/restore. Shared kv blocks are copy-on-write before mutation; snapshots
 * draw from the same free list under a compile-time `snapshot_capacity` cap.
 */
export template<Geometry G>
class BasicPool {
	static_assert(sound(G));

	using Blocks = handle::Table<BlockUse, BlockHandle, G.pool_blocks, handle::generation_bits_for(G.pool_blocks)>;
	using Snapshots = handle::Table<SnapshotRecord<G>, SnapshotHandle, G.snapshot_capacity, handle::generation_bits_for(G.snapshot_capacity)>;

public:
	using SnapshotBlocks = std::array<BlockIndex, G.snapshot_blocks>;

	BasicPool() = default;
	BasicPool(BasicPool const&) = delete;
	auto operator=(BasicPool const&) -> BasicPool& = delete;
	BasicPool(BasicPool&&) noexcept = default;
	auto operator=(BasicPool&&) noexcept -> BasicPool& = default;
	~BasicPool() = default;

	[[nodiscard]] auto free_blocks() const -> Count { return G.pool_blocks - blocks_.live_count() - blocks_.retired_count(); }
	[[nodiscard]] auto held_only_blocks() const -> Count { return held_only_; }
	[[nodiscard]] auto snapshots() const -> Count { return snapshots_.live_count(); }
	[[nodiscard]] auto table_size(Slot slot) const -> Count { return tables_[slot.index()].size; }

	[[nodiscard]] auto entry(Slot slot, Count entry_idx) const -> BlockHandle {
		core::invariant(entry_idx < table_size(slot));
		return tables_[slot.index()].entries[entry_idx];
	}

	[[nodiscard]] auto index(BlockHandle block) const -> BlockIndex {
		core::invariant(blocks_.try_get(block).has_value());
		return index_of(block);
	}

	[[nodiscard]] auto references(BlockHandle block) const -> std::optional<References> {
		return blocks_.try_get(block).transform([](BlockUse const& use) {
			core::invariant(std::holds_alternative<KvBlock>(use));
			return std::get<KvBlock>(use).references;
		});
	}

	[[nodiscard]] auto snapshot_blocks(SnapshotHandle snapshot) const -> std::optional<SnapshotBlocks> {
		return snapshots_.try_get(snapshot).transform([](SnapshotRecord<G> const& rec) { return indices(rec.parts); });
	}

	[[nodiscard]] auto snapshot_state(SnapshotHandle snapshot) const -> std::optional<SnapshotState> {
		return snapshots_.try_get(snapshot).transform([](SnapshotRecord<G> const& rec) { return rec.state; });
	}

	/**
	 * Blocks `ensure` would take from the free list for `extends`: tail growth plus CoW copies of shared blocks,
	 * minus one when every holder of a block is writing it in this batch so the last writer mutates in place.
	 */
	[[nodiscard]] auto need(std::span<Extend const> extends) const -> Count {
		auto const writes = [&](Extend const& e, BlockHandle b) { return std::ranges::contains(written(e), b); };
		auto needed = Count{0};
		for (auto const [position, extend] : std::views::enumerate(extends)) {
			auto const& blocks = tables_[extend.slot.index()];
			core::invariant(extend.length <= extend.until && extend.until <= table_positions(G));
			core::invariant(extend.length <= blocks.size * G.block_tokens);
			auto const want = model::divide_up(extend.until, G.block_tokens);
			needed += want - std::min(want, blocks.size);
			auto const earlier = extends.first(core::narrow<std::size_t>(position));
			for (auto const block : written(extend)) {
				auto const holders = kv(block).references;
				if (holders.tables + holders.held <= 1) {
					continue;
				}
				needed += 1;
				// Counted once at its first writer: a block every holder writes needs one copy fewer.
				auto const first = std::ranges::none_of(earlier, [&](Extend const& o) { return writes(o, block); });
				auto const writers = core::narrow<Count>(std::ranges::count_if(extends, [&](Extend const& o) { return writes(o, block); }));
				if (first && holders.held == 0 && writers == holders.tables) {
					needed -= 1;
				}
			}
		}
		return needed;
	}

	/** Makes `[length, until)` of every listed slot writable, all or nothing (failure-transparent on `Exhausted`). */
	template<Device D>
	[[nodiscard]] auto ensure(D& device, std::span<Extend const> extends) -> core::Result<void, Exhausted> {
		for (auto const [position, extend] : std::views::enumerate(extends)) {
			core::invariant(std::ranges::none_of(extends.first(core::narrow<std::size_t>(position)),
			                                     [&](Extend const& other) { return other.slot == extend.slot; }));
		}
		auto const needed = need(extends);
		auto const free = free_blocks();
		if (needed > free) {
			return std::unexpected(Exhausted{.needed = needed, .free = free});
		}
		for (auto const& extend : extends) {
			auto& blocks = tables_[extend.slot.index()];
			auto const want = model::divide_up(extend.until, G.block_tokens);
			for (auto idx = extend.length / G.block_tokens; idx < std::min(blocks.size, want); ++idx) {
				auto const shared = blocks.entries[idx];
				auto const holders = kv(shared).references;
				if (holders.tables + holders.held <= 1) {
					continue;
				}
				auto const copy = allocate_kv({.tables = 1, .held = 0});
				device.apply(Command{CopyPrefix{
				    .source = index_of(shared),
				    .target = index_of(copy),
				    .positions = extend.length - std::min(extend.length, idx * G.block_tokens),
				}});
				remove(shared, Holder::Table);
				place(device, extend.slot, idx, copy);
			}
			for (auto idx = blocks.size; idx < want; ++idx) {
				auto const fresh = allocate_kv({.tables = 1, .held = 0});
				device.apply(Command{ZeroBlock{.block = index_of(fresh)}});
				place(device, extend.slot, idx, fresh);
			}
			blocks.size = std::max(blocks.size, want);
		}
		return {};
	}

	auto trim(Slot slot, Count length) -> void {
		auto& blocks = tables_[slot.index()];
		auto const keep = model::divide_up(length, G.block_tokens);
		while (blocks.size > keep) {
			remove(blocks.entries[--blocks.size], Holder::Table);
		}
	}

	template<Device D>
	auto attach(D& device, Slot slot, std::span<BlockHandle const> prefix) -> void {
		auto& blocks = tables_[slot.index()];
		core::invariant(blocks.size == 0 && prefix.size() <= G.table_blocks);
		for (auto const [idx, block] : std::views::enumerate(prefix)) {
			add(block, Holder::Table);
			place(device, slot, core::narrow<Count>(idx), block);
		}
		blocks.size = prefix.size();
	}

	template<Device D>
	auto fork(D& device, Slot from, Slot to, Count length) -> void {
		core::invariant(from != to && tables_[to.index()].size == 0);
		auto const keep = model::divide_up(length, G.block_tokens);
		core::invariant(keep <= tables_[from.index()].size);
		attach(device, to, std::span{tables_[from.index()].entries}.first(keep));
	}

	[[nodiscard]] auto retain(Slot slot, Count entry_idx) -> BlockHandle {
		auto const block = entry(slot, entry_idx);
		add(block, Holder::Reference);
		return block;
	}

	auto release(BlockHandle block) -> void { remove(block, Holder::Reference); }

	template<Device D>
	[[nodiscard]] auto save_snapshot(D& device, Slot slot, SnapshotState const& state)
	    -> core::Result<SnapshotHandle, SnapshotRefused> {
		if (auto const shortage = snapshot_shortage(G.snapshot_blocks)) {
			return std::unexpected(SnapshotRefused{.shortage = *shortage});
		}
		auto [snapshot, state_blocks] = allocate_snapshot(state);
		device.apply(Command{SaveSnapshot{.slot = slot, .state_blocks = std::move(state_blocks), .state = state}});
		return snapshot;
	}

	template<Device D>
	auto load_snapshot(D& device, SnapshotHandle snapshot, Slot slot) -> void {
		auto const record = snapshots_.try_get(snapshot);
		core::invariant(record.has_value());
		device.apply(Command{LoadSnapshot{.slot = slot, .state_blocks = indices_vec(record->parts), .state = record->state}});
	}

	auto drop_snapshot(SnapshotHandle snapshot) -> void {
		auto const record = snapshots_.try_get(snapshot);
		core::invariant(record.has_value());
		for (auto const part : record->parts) {
			blocks_.release(part);
		}
		snapshots_.release(snapshot);
	}

	template<Device D, Count HostCap>
	[[nodiscard]] auto park_snapshot(D& device, BasicHostSlab<HostCap>& slab, SnapshotHandle snapshot,
	                                 std::span<BlockHandle const> kv_blocks) -> core::Result<HostSnapshotHandle, HostSlabFull> {
		auto const record = snapshots_.try_get(snapshot);
		core::invariant(record.has_value() && kv_blocks.size() == record->state.kv_blocks(G.block_tokens));
		auto kv_indices = std::vector<BlockIndex>{};
		kv_indices.reserve(kv_blocks.size());
		for (auto const block : kv_blocks) {
			std::ignore = kv(block);
			kv_indices.push_back(index_of(block));
		}
		auto const host_handle = slab.reserve(record->state);
		if (!host_handle) {
			return std::unexpected(host_handle.error());
		}
		auto const state = record->state;
		device.apply(Command{ParkSnapshot{
		    .kv_blocks = std::move(kv_indices),
		    .state_blocks = indices_vec(record->parts),
		    .host_slot = slab.slot_index(*host_handle),
		    .state = state,
		}});
		drop_snapshot(snapshot);
		return *host_handle;
	}

	template<Device D, Count HostCap>
	[[nodiscard]] auto restore_snapshot(D& device, BasicHostSlab<HostCap>& slab, HostSnapshotHandle host_handle)
	    -> core::Result<RestoredSnapshot, RestoreRefused> {
		auto const info = slab.try_get(host_handle);
		core::invariant(info.has_value());
		auto const kv_count = info->state.kv_blocks(G.block_tokens);
		auto const needed = kv_count + G.snapshot_blocks;
		if (auto const shortage = snapshot_shortage(needed)) {
			return std::unexpected(RestoreRefused{.shortage = *shortage, .needed_blocks = needed, .free_blocks = free_blocks()});
		}
		auto kv_handles = std::vector<BlockHandle>{};
		kv_handles.reserve(kv_count);
		for (auto block = Count{0}; block < kv_count; ++block) {
			kv_handles.push_back(allocate_kv({.tables = 0, .held = 1}));
		}
		auto kv_indices = kv_handles | std::views::transform(index_of) | std::ranges::to<std::vector>();
		auto [snapshot, state_blocks] = allocate_snapshot(info->state);
		device.apply(Command{RestoreSnapshot{
		    .host_slot = info->slot,
		    .kv_blocks = std::move(kv_indices),
		    .state_blocks = std::move(state_blocks),
		    .state = info->state,
		}});
		slab.release(host_handle);
		return RestoredSnapshot{.snapshot = snapshot, .kv_blocks = std::move(kv_handles), .state = info->state};
	}

private:
	struct SlotBlocks {
		std::array<BlockHandle, G.table_blocks> entries;
		Count size;
	};

	[[nodiscard]] static auto index_of(BlockHandle block) -> BlockIndex { return core::narrow<BlockIndex>(Blocks::index(block)); }
	[[nodiscard]] static constexpr auto held_only(References h) -> bool { return h.tables == 0 && h.held > 0; }

	[[nodiscard]] static auto indices(std::array<BlockHandle, G.snapshot_blocks> const& parts) -> SnapshotBlocks {
		auto result = SnapshotBlocks{};
		std::ranges::transform(parts, result.begin(), index_of);
		return result;
	}

	[[nodiscard]] static auto indices_vec(std::array<BlockHandle, G.snapshot_blocks> const& parts) -> std::vector<BlockIndex> {
		return parts | std::views::transform(index_of) | std::ranges::to<std::vector>();
	}

	[[nodiscard]] auto kv(BlockHandle block) const -> KvBlock const& {
		auto const use = blocks_.try_get(block);
		core::invariant(use.has_value() && std::holds_alternative<KvBlock>(*use));
		return std::get<KvBlock>(*use);
	}

	[[nodiscard]] auto kv(BlockHandle block) -> KvBlock& {
		auto& use = blocks_.get(block);
		core::invariant(std::holds_alternative<KvBlock>(use));
		return std::get<KvBlock>(use);
	}

	[[nodiscard]] auto written(Extend const& extend) const -> std::span<BlockHandle const> {
		auto const& blocks = tables_[extend.slot.index()];
		auto const entries = std::span{blocks.entries}.first(blocks.size);
		auto const first = std::min(extend.length / G.block_tokens, entries.size());
		auto const last = std::min(entries.size(), model::divide_up(extend.until, G.block_tokens));
		return entries.subspan(first, std::max(first, last) - first);
	}

	[[nodiscard]] auto snapshot_shortage(Count needed) const -> std::optional<SnapshotShortage> {
		if (snapshots_.live_count() + snapshots_.retired_count() == G.snapshot_capacity) {
			return SnapshotShortage::Capacity;
		}
		return free_blocks() < needed ? std::optional{SnapshotShortage::Blocks} : std::nullopt;
	}

	[[nodiscard]] auto allocate_kv(References refs) -> BlockHandle {
		auto const block = blocks_.insert(KvBlock{.references = refs});
		core::invariant(block.has_value());
		held_only_ += held_only(refs) ? 1 : 0;
		return *block;
	}

	[[nodiscard]] auto allocate_snapshot(SnapshotState const& state) -> std::pair<SnapshotHandle, std::vector<BlockIndex>> {
		auto record = SnapshotRecord<G>{.parts = {}, .state = state};
		for (auto part = Count{0}; part < G.snapshot_blocks; ++part) {
			auto const taken = blocks_.insert(SnapshotPart{.part = part});
			core::invariant(taken.has_value());
			record.parts[part] = *taken;
		}
		auto state_blocks = indices_vec(record.parts);
		auto const snapshot = snapshots_.insert(record);
		core::invariant(snapshot.has_value());
		return {*snapshot, std::move(state_blocks)};
	}

	template<Device D>
	auto place(D& device, Slot slot, Count entry_idx, BlockHandle block) -> void {
		tables_[slot.index()].entries[entry_idx] = block;
		device.apply(Command{SetTableEntry{.slot = slot, .entry = entry_idx, .block = index_of(block)}});
	}

	auto touch_ref(BlockHandle block, Holder holder, auto mutate) -> void {
		auto& holders = kv(block).references;
		auto const before = held_only(holders);
		mutate(holder == Holder::Table ? holders.tables : holders.held);
		held_only_ = held_only_ - (before ? 1 : 0) + (held_only(holders) ? 1 : 0);
		if (holders.tables == 0 && holders.held == 0) {
			blocks_.release(block);
		}
	}

	auto add(BlockHandle block, Holder holder) -> void {
		touch_ref(block, holder, [](Count& count) { count += 1; });
	}

	auto remove(BlockHandle block, Holder holder) -> void {
		touch_ref(block, holder, [](Count& count) {
			core::invariant(count > 0);
			count -= 1;
		});
	}

	Blocks blocks_;
	Snapshots snapshots_;
	std::array<SlotBlocks, model::slots> tables_{};
	Count held_only_ = 0;
};

export using Pool = BasicPool<model_geometry>;

}
