// SPDX-License-Identifier: AGPL-3.0-only
export module engine.prefix:cache;

import std;
import engine.core;
import engine.kv;
import engine.model;
import :points;
import :tree;

namespace engine::prefix {

export struct Hit {
	Count length;
	std::vector<kv::BlockHandle> blocks;
	kv::SnapshotHandle snapshot;
	Mark mark;
	NodeHandle node;
};

export struct HostHit {
	Count length;
	kv::HostSnapshotHandle snapshot;
	kv::SnapshotState state;
	Mark mark;

	[[nodiscard]] constexpr auto operator==(HostHit const&) const -> bool = default;
};

export struct Match {
	std::optional<Hit> hit;
	std::optional<HostHit> host_hit;
	std::optional<Wait> wait;
};

export enum class Insertion : std::uint8_t { Saved, Present };

export struct Evicted {
	Count blocks;
	Count snapshots;
	Count parked;

	[[nodiscard]] constexpr auto operator==(Evicted const&) const -> bool = default;
};

export struct Entry {
	std::vector<Token> tokens;
	std::vector<kv::BlockHandle> blocks;
	kv::SnapshotHandle snapshot;
	Mark mark;
};

export struct HostEntryView {
	std::vector<Token> tokens;
	kv::HostSnapshotHandle snapshot;
	kv::SnapshotState state;
	Mark mark;
	std::uint64_t stamp;

	[[nodiscard]] auto operator==(HostEntryView const&) const -> bool = default;
};

/**
 * Two-tier Qwen4 hybrid prefix cache: a VRAM radix tree holding counted KV block references and atomic 4-state
 * snapshots in `kv_format_` precision, backed by a pinned host-RAM LRU slab (`HostSlab`). VRAM leaves demote
 * to `HostSlab` on eviction.
 */
export template<kv::Geometry G>
class BasicCache {
public:
	using HostSlabType = kv::BasicHostSlab<G.host_slab_capacity>;

	explicit BasicCache(model::KvFormat kv_format) : kv_format_{kv_format} {}
	BasicCache(BasicCache const&) = delete;
	auto operator=(BasicCache const&) -> BasicCache& = delete;
	BasicCache(BasicCache&&) noexcept = default;
	auto operator=(BasicCache&&) noexcept -> BasicCache& = default;
	~BasicCache() = default;

	[[nodiscard]] auto kv_format() const -> model::KvFormat { return kv_format_; }
	[[nodiscard]] auto pending(Wait wait) const -> bool { return prefills_.pending(wait); }
	[[nodiscard]] auto host_slab() const -> HostSlabType const& { return host_slab_; }
	[[nodiscard]] auto nodes() const -> Count { return tree_.size(); }

	/** Prefill must still read the last prompt token to sample a reply. */
	[[nodiscard]] auto lookup(std::span<Token const> tokens) const -> Match {
		core::invariant(!tokens.empty());
		auto const limit = tokens.size() - 1;
		auto hit = tree_.deepest(tokens, limit).transform([&](NodeHandle node) {
			auto const& found = tree_.get(node);
			return Hit{.length = found.end(), .blocks = tree_.path(node), .snapshot = found.snapshot->handle, .mark = found.snapshot->mark, .node = node};
		});
		auto const vram_len = hit ? hit->length : Count{0};
		auto host_hit = deepest_host(tokens, vram_len, limit);
		auto const above = host_hit ? host_hit->length : vram_len;
		return {.hit = std::move(hit), .host_hit = std::move(host_hit), .wait = prefills_.deepest(tokens, above, limit)};
	}

	template<kv::Device D>
	auto resume(D& device, kv::BasicPool<G>& pool, kv::Slot slot, Hit const& hit) -> void {
		auto const& node = tree_.get(hit.node);
		core::invariant(node.end() == hit.length && node.snapshot && node.snapshot->handle == hit.snapshot);
		touch(hit.node);
		bind_slot(device, pool, slot, hit.blocks, hit.snapshot);
	}

	/** Promotes a parked snapshot into VRAM and loads its state into the slot. */
	template<kv::Device D>
	[[nodiscard]] auto restore(D& device, kv::BasicPool<G>& pool, kv::Slot slot, HostHit const& host_hit)
	    -> core::Result<Count, kv::RestoreRefused> {
		core::invariant(host_slab_.try_get(host_hit.snapshot).has_value());
		auto const needed = host_hit.state.kv_blocks(G.block_tokens) + G.snapshot_blocks;
		while (pool.free_blocks() < needed || pool.snapshots() == G.snapshot_capacity) {
			if (!evict_one(device, pool, host_hit.snapshot)) {
				break;
			}
		}
		auto restored = pool.restore_snapshot(device, host_slab_, host_hit.snapshot);
		if (!restored) {
			return std::unexpected(restored.error());
		}
		auto const entry = extract_host_entry(host_hit.snapshot);
		core::invariant(model::divide_up(entry.tokens.size(), G.block_tokens) == restored->kv_blocks.size());
		auto const leaf = mount(
		    entry.tokens, restored->snapshot, entry.mark,
		    [&](Count i) { pool.release(restored->kv_blocks[i]); },
		    [&](Count i) { return restored->kv_blocks[i]; });
		bind_slot(device, pool, slot, tree_.path(leaf), restored->snapshot);
		return entry.tokens.size();
	}

	auto announce(kv::Slot slot, std::span<Token const> prompt, Points const& points, Count from) -> void {
		prefills_.announce(slot, prompt, points, from);
	}

	/** Caches `sequence` at its end in `kv_format_`, demoting VRAM leaves to `HostSlab` if needed. */
	template<kv::Device D>
	[[nodiscard]] auto insert(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence, Mark mark)
	    -> core::Result<Insertion, kv::SnapshotRefused> {
		core::invariant(!sequence.empty() && model::divide_up(sequence.size(), G.block_tokens) <= pool.table_size(slot));
		prefills_.reached(slot, sequence.size());
		if (auto const present = tree_.find(sequence); present && tree_.get(*present).snapshot) {
			touch(*present);
			return Insertion::Present;
		}
		auto const state = kv::SnapshotState::for_tokens(sequence, kv_format_, model::GdnStateFormat::Fp32);
		auto saved = pool.save_snapshot(device, slot, state);
		while (!saved) {
			if (!evict_one(device, pool, std::nullopt)) {
				return std::unexpected(saved.error());
			}
			saved = pool.save_snapshot(device, slot, state);
		}
		// Keep a newly VRAM-resident sequence unique across VRAM and HostSlab, built post-eviction.
		erase_host_sequence(sequence);
		std::ignore = mount(sequence, *saved, mark, [](Count) {}, [&](Count i) { return pool.retain(slot, i); });
		return Insertion::Saved;
	}

	template<kv::Device D>
	[[nodiscard]] auto close(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence)
	    -> core::Result<Insertion, kv::SnapshotRefused> {
		auto const kept = insert(device, pool, slot, sequence, SequenceEnd{});
		abandon(pool, slot);
		return kept;
	}

	auto abandon(kv::BasicPool<G>& pool, kv::Slot slot) -> void {
		prefills_.withdraw(slot);
		pool.trim(slot, 0);
	}

	template<kv::Device D>
	[[nodiscard]] auto make_room(D& device, kv::BasicPool<G>& pool, Count free) -> Evicted {
		auto const before = pool.free_blocks();
		auto dropped = Count{0};
		auto parked = Count{0};
		while (pool.free_blocks() < free) {
			auto const outcome = evict_one(device, pool, std::nullopt);
			if (!outcome) {
				break;
			}
			dropped += 1;
			parked += *outcome == EvictOutcome::ParkedToHost ? 1 : 0;
		}
		return {.blocks = pool.free_blocks() - before, .snapshots = dropped, .parked = parked};
	}

	[[nodiscard]] auto entries() const -> std::vector<Entry> {
		auto out = std::vector<Entry>{};
		for (auto const handle : recency_) {
			auto const& node = tree_.get(handle);
			out.push_back({.tokens = tree_.sequence(handle), .blocks = tree_.path(handle), .snapshot = node.snapshot->handle, .mark = node.snapshot->mark});
		}
		return out;
	}

	[[nodiscard]] auto host_entries() const -> std::vector<HostEntryView> {
		auto views = std::vector<HostEntryView>{};
		views.reserve(host_entries_.size());
		for (auto const& each : host_entries_) {
			auto const info = host_slab_.try_get(each.handle);
			core::invariant(info.has_value());
			views.push_back({.tokens = each.tokens, .snapshot = each.handle, .state = each.state, .mark = each.mark, .stamp = info->stamp});
		}
		return views;
	}

	auto clear_host() -> void {
		for (auto const& each : host_entries_) {
			host_slab_.release(each.handle);
		}
		host_entries_.clear();
	}

private:
	enum class EvictOutcome : std::uint8_t { ParkedToHost, Discarded };

	struct ParkedRecord {
		std::vector<Token> tokens;
		kv::HostSnapshotHandle handle;
		kv::SnapshotState state;
		Mark mark;
	};

	template<kv::Device D>
	static auto bind_slot(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<kv::BlockHandle const> blocks,
	                      kv::SnapshotHandle snap) -> void {
		// The table owns its KV references. Each card's transfer stream loads slot state before any reuse of the
		// snapshot pages and orders compute after both operations, so the cache can evict this leaf immediately.
		pool.attach(device, slot, blocks);
		pool.load_snapshot(device, snap, slot);
	}

	template<class OnExisting, class OnMissing>
	[[nodiscard]] auto mount(std::span<Token const> sequence, kv::SnapshotHandle snap_handle, Mark mark, OnExisting on_existing,
	                         OnMissing on_missing) -> NodeHandle {
		auto node = std::optional<NodeHandle>{};
		for (auto start = Count{0}; start < sequence.size(); start += G.block_tokens) {
			auto const block_idx = start / G.block_tokens;
			auto const piece = sequence.subspan(start, std::min(G.block_tokens, sequence.size() - start));
			if (auto const existing = tree_.child(node, piece)) {
				on_existing(block_idx);
				node = *existing;
			} else {
				node = tree_.add(node, piece, on_missing(block_idx));
			}
		}
		auto& snap = tree_.get(*node).snapshot;
		core::invariant(!snap.has_value());
		snap = Snapshot{.handle = snap_handle, .mark = mark};
		recency_.push_back(*node);
		return *node;
	}

	[[nodiscard]] auto extract_host_entry(kv::HostSnapshotHandle handle) -> ParkedRecord {
		auto const found = std::ranges::find(host_entries_, handle, &ParkedRecord::handle);
		core::invariant(found != host_entries_.end());
		auto entry = std::move(*found);
		host_entries_.erase(found);
		return entry;
	}

	auto erase_host_sequence(std::span<Token const> sequence) -> void {
		auto const found = std::ranges::find_if(host_entries_, [&](ParkedRecord const& r) { return std::ranges::equal(r.tokens, sequence); });
		if (found != host_entries_.end()) {
			host_slab_.release(found->handle);
			host_entries_.erase(found);
		}
	}

	[[nodiscard]] auto deepest_host(std::span<Token const> tokens, Count above, Count limit) const -> std::optional<HostHit> {
		auto best = std::optional<HostHit>{};
		auto best_len = above;
		for (auto const& each : host_entries_) {
			if (each.tokens.size() > best_len && each.tokens.size() <= limit &&
			    std::ranges::equal(each.tokens, tokens.first(each.tokens.size()))) {
				best_len = each.tokens.size();
				best = HostHit{.length = each.tokens.size(), .snapshot = each.handle, .state = each.state, .mark = each.mark};
			}
		}
		return best;
	}

	auto touch(NodeHandle node) -> void {
		auto const found = std::ranges::find(recency_, node);
		core::invariant(found != recency_.end());
		std::ranges::rotate(found, std::next(found), recency_.end());
	}

	template<kv::Device D>
	[[nodiscard]] auto evict_one(D& device, kv::BasicPool<G>& pool, std::optional<kv::HostSnapshotHandle> protected_host)
	    -> std::optional<EvictOutcome> {
		auto const found = std::ranges::find_if(recency_, [&](NodeHandle h) { return tree_.get(h).children.empty(); });
		if (found == recency_.end()) {
			return std::nullopt;
		}
		auto const leaf = *found;
		recency_.erase(found);
		auto& snapshot = tree_.get(leaf).snapshot;
		auto const snap_handle = snapshot->handle;
		auto const mark = snapshot->mark;
		auto const tokens = tree_.sequence(leaf);
		auto const kv_blocks = tree_.path(leaf);
		auto const state = pool.snapshot_state(snap_handle);
		core::invariant(state.has_value());
		erase_host_sequence(tokens);
		auto parked = pool.park_snapshot(device, host_slab_, snap_handle, kv_blocks);
		// Eviction cannot make room across the host run being restored.
		auto largest = kv::host_dma_blocks(G);
		if (protected_host) {
			auto const held = host_slab_.try_get(*protected_host);
			core::invariant(held.has_value());
			auto const end = held->slot + held->state.kv_blocks(G.block_tokens) + G.snapshot_blocks;
			largest = std::max<Count>(held->slot, largest - end);
		}
		while (!parked && kv_blocks.size() + G.snapshot_blocks <= largest) {
			auto const lru = host_slab_.oldest(protected_host);
			if (!lru) { break; }
			std::ignore = extract_host_entry(*lru);
			host_slab_.release(*lru);
			parked = pool.park_snapshot(device, host_slab_, snap_handle, kv_blocks);
		}
		auto outcome = EvictOutcome::Discarded;
		if (parked) {
			host_entries_.push_back({.tokens = tokens, .handle = *parked, .state = *state, .mark = mark});
			outcome = EvictOutcome::ParkedToHost;
		} else {
			pool.drop_snapshot(snap_handle);
		}
		snapshot.reset();
		for (auto bare = std::optional{leaf}; bare && !tree_.get(*bare).snapshot && tree_.get(*bare).children.empty();) {
			auto const parent = tree_.get(*bare).parent;
			pool.release(tree_.remove(*bare));
			bare = parent;
		}
		return outcome;
	}

	model::KvFormat kv_format_;
	Tree<G> tree_;
	Prefills prefills_;
	HostSlabType host_slab_;
	std::vector<ParkedRecord> host_entries_;
	std::vector<NodeHandle> recency_;
};

export using Cache = BasicCache<kv::model_geometry>;

}
