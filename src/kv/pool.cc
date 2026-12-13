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

export struct [[nodiscard]] SnapshotRefused {
	SnapshotShortage shortage;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (shortage) {
		case SnapshotShortage::Capacity:
		case SnapshotShortage::Blocks: return core::Retry::Transient;
		}
		std::unreachable();
	}
	[[nodiscard]] constexpr auto operator==(SnapshotRefused const&) const -> bool = default;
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

// The snapshot record already owns the page order. Only ordinary KV pages carry independent references.
using BlockUse = std::variant<References, std::monostate>;
enum class Holder : std::uint8_t { Table, Reference };

template<Geometry G>
struct SnapshotRecord {
	std::array<BlockHandle, G.snapshot_blocks> parts;
	SnapshotState state;
};

/** Cached state and copy-on-write KV pages compete for one free list. Live state stays in its slot. */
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

	[[nodiscard]] auto free_blocks() const -> Count { return blocks_.free_count(); }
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
			core::invariant(std::holds_alternative<References>(use));
			return std::get<References>(use);
		});
	}

	[[nodiscard]] auto snapshot_blocks(SnapshotHandle snapshot) const -> std::optional<SnapshotBlocks> {
		return snapshots_.try_get(snapshot).transform([](SnapshotRecord<G> const& rec) {
			auto result = SnapshotBlocks{};
			std::ranges::transform(rec.parts, result.begin(), index_of);
			return result;
		});
	}

	[[nodiscard]] auto snapshot_state(SnapshotHandle snapshot) const -> std::optional<SnapshotState> {
		return snapshots_.try_get(snapshot).transform([](SnapshotRecord<G> const& rec) { return rec.state; });
	}

	/** Count table growth and the copies each writer will still owe after earlier writers detach. */
	[[nodiscard]] auto need(std::span<Extend const> extends) const -> Count {
		auto const written = [&](Extend e) { return tables_[e.slot.index()].written(e); };
		auto needed = Count{0};
		for (auto const [position, extend] : std::views::enumerate(extends)) {
			auto const earlier = extends.first(core::narrow<std::size_t>(position));
			core::invariant(std::ranges::none_of(earlier, [&](Extend other) { return other.slot == extend.slot; }));
			auto const& blocks = tables_[extend.slot.index()];
			core::invariant(extend.length <= extend.until && extend.until <= table_positions(G));
			core::invariant(extend.length <= blocks.size * G.block_tokens);
			auto const want = model::divide_up(extend.until, G.block_tokens);
			needed += want - std::min(want, blocks.size);
			auto const row = blocks.written(extend);
			for (auto const [index, block] : std::views::enumerate(row)) {
				auto const [tables, held] = kv(block);
				// A snapshot never detaches during this reservation. Otherwise the last writer keeps the page.
				if (held != 0) {
					++needed;
				} else if (tables > 1) {
					// A handle can occur more than once even in a single attached table.
					auto prior = std::views::concat(
					    earlier | std::views::transform(written) | std::views::join, row.first(core::narrow<Count>(index)));
					if (std::cmp_less(std::ranges::count(prior, block), tables - 1)) { ++needed; }
				}
			}
		}
		return needed;
	}

	/** Makes `[length, until)` of every listed slot writable, all or nothing (failure-transparent on `Exhausted`). */
	template<Device D>
	[[nodiscard]] auto ensure(D& device, std::span<Extend const> extends) -> core::Result<void, Exhausted> {
		auto const needed = need(extends);
		auto const free = free_blocks();
		if (needed > free) {
			return std::unexpected(Exhausted{.needed = needed, .free = free});
		}
		for (auto const& extend : extends) {
			auto& blocks = tables_[extend.slot.index()];
			auto const want = model::divide_up(extend.until, G.block_tokens);
			auto first = blocks.size;
			for (auto [offset, shared] : std::views::enumerate(blocks.written(extend))) {
				auto const holders = kv(shared);
				if (holders.tables + holders.held <= 1) {
					continue;
				}
				auto const idx = extend.length / G.block_tokens + core::narrow<Count>(offset);
				auto const copy = allocate_kv();
				device.apply(Command{CopyPrefix{
				    .source = index_of(shared),
				    .target = index_of(copy),
				    .positions = extend.length - std::min(extend.length, idx * G.block_tokens),
				}});
				remove(shared, Holder::Table);
				shared = copy;
				first = std::min(first, idx);
			}
			// Both attention schedules publish every new row before reading it, even on a partial page.
			grow(blocks, want);
			publish(device, extend.slot, first, want);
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
		for (auto const block : prefix) {
			add(block, Holder::Table);
			blocks.entries[blocks.size++] = block;
		}
		publish(device, slot, 0, blocks.size);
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
		if (snapshots_.free_count() == 0) { return std::unexpected(SnapshotRefused{.shortage = SnapshotShortage::Capacity}); }
		if (free_blocks() < G.snapshot_blocks) { return std::unexpected(SnapshotRefused{.shortage = SnapshotShortage::Blocks}); }
		auto record = SnapshotRecord<G>{.parts = {}, .state = state};
		for (auto& part : record.parts) {
			auto const taken = blocks_.insert(std::monostate{});
			core::invariant(taken.has_value());
			part = *taken;
		}
		auto const snapshot = snapshots_.insert(record);
		core::invariant(snapshot.has_value());
		device.apply(Command{SaveSnapshot{.slot = slot, .state_blocks = indices_vec(record.parts), .state = state}});
		return *snapshot;
	}

	template<Device D>
	auto load_snapshot(D& device, SnapshotHandle snapshot, Slot slot) -> void {
		auto const& record = snapshots_.get(snapshot);
		device.apply(Command{LoadSnapshot{.slot = slot, .state_blocks = indices_vec(record.parts), .state = record.state}});
	}

	auto drop_snapshot(SnapshotHandle snapshot) -> void {
		for (auto const part : snapshots_.get(snapshot).parts) {
			blocks_.release(part);
		}
		snapshots_.release(snapshot);
	}

	[[nodiscard]] auto prefix_indices(Slot slot, SnapshotState state) const -> std::vector<BlockIndex> {
		auto const pages = state.kv_blocks(G.block_tokens);
		core::invariant(pages <= table_size(slot));
		return indices_vec(std::span{tables_[slot.index()].entries}.first(pages));
	}

	template<Device D>
	auto park_snapshot(D& device, HostSlotInfo const& host, SnapshotHandle snapshot, std::span<BlockHandle const> blocks) -> void {
		auto const& record = snapshots_.get(snapshot);
		core::invariant(host.state == record.state && blocks.size() == host.state.kv_blocks(G.block_tokens));
		for (auto block : blocks) { std::ignore = kv(block); }
		device.apply(Command{ParkSnapshot{.kv_blocks = indices_vec(blocks), .source = indices_vec(record.parts),
		                                  .host_pages = host.pages, .state = host.state}});
		drop_snapshot(snapshot);
	}

	template<Device D>
	[[nodiscard]] auto restore_snapshot(D& device, Slot slot, HostSlotInfo const& host) -> core::Result<void, Exhausted> {
		auto& table = tables_[slot.index()];
		core::invariant(table.size == 0);
		auto const pages = host.state.kv_blocks(G.block_tokens);
		if (pages > free_blocks()) { return std::unexpected(Exhausted{.needed = pages, .free = free_blocks()}); }
		grow(table, pages);
		device.apply(Command{RestoreSnapshot{.host_pages = host.pages, .kv_blocks = prefix_indices(slot, host.state),
		                                     .slot = slot, .state = host.state}});
		publish(device, slot, 0, pages);
		return {};
	}

private:
	struct SlotBlocks {
		std::array<BlockHandle, G.table_blocks> entries;
		Count size;

		[[nodiscard]] auto written(this auto& table, Extend e) {
			auto const pages = std::span{table.entries}.first(std::min(table.size, model::divide_up(e.until, G.block_tokens)));
			// An empty interval inside a shared partial page does not write the page.
			return pages.subspan(e.length == e.until ? pages.size() : e.length / G.block_tokens);
		}
	};

	[[nodiscard]] static auto index_of(BlockHandle block) -> BlockIndex { return core::narrow<BlockIndex>(Blocks::index(block)); }
	[[nodiscard]] static constexpr auto held_only(References h) -> bool { return h.tables == 0 && h.held > 0; }

	[[nodiscard]] static auto indices_vec(std::span<BlockHandle const> parts) -> std::vector<BlockIndex> {
		return parts | std::views::transform(index_of) | std::ranges::to<std::vector>();
	}

	[[nodiscard]] auto kv(this auto& self, BlockHandle block) -> auto& {
		auto& use = self.blocks_.get(block);
		core::invariant(std::holds_alternative<References>(use));
		return std::get<References>(use);
	}

	// Every new page starts in one live table. Cache ownership can arise only by retaining that page.
	[[nodiscard]] auto allocate_kv() -> BlockHandle {
		auto const block = blocks_.insert(References{.tables = 1, .held = 0});
		core::invariant(block.has_value());
		return *block;
	}

	auto grow(SlotBlocks& table, Count pages) -> void {
		core::invariant(pages <= G.table_blocks);
		while (table.size < pages) { table.entries[table.size++] = allocate_kv(); }
	}

	template<Device D>
	auto publish(D& device, Slot slot, Count first, Count end) const -> void {
		// An unchanged speculative reservation needs no transfer.
		if (first >= end) { return; }
		auto const rows = std::span{tables_[slot.index()].entries}.subspan(first, end - first);
		device.apply(Command{SetTableRows{.slot = slot, .first = first, .blocks = indices_vec(rows)}});
	}

	auto touch_ref(BlockHandle block, Holder holder, auto mutate) -> void {
		auto& holders = kv(block);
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
