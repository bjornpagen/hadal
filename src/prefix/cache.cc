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
	using HostSlabType = kv::BasicHostSlab<G>;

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
			return Hit{.length = found.end(), .snapshot = found.snapshot->handle, .mark = found.snapshot->mark, .node = node};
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
		// The table holds its own references before the cache can reclaim this leaf.
		pool.attach(device, slot, node.snapshot->blocks);
		pool.load_snapshot(device, node.snapshot->handle, slot);
	}

	template<kv::Device D>
	[[nodiscard]] auto restore(D& device, kv::BasicPool<G>& pool, kv::Slot slot, HostHit const& hit)
	    -> core::Result<Count, kv::Exhausted> {
		auto const host = host_slab_.get(hit.snapshot);
		core::invariant(host.state == hit.state && host.state.positions == hit.length);
		auto restored = pool.restore_snapshot(device, slot, host);
		while (!restored && evict_one(device, pool, hit.snapshot)) {
			restored = pool.restore_snapshot(device, slot, host);
		}
		if (!restored) { return std::unexpected(restored.error()); }
		// Cache promotion is optional. A live reader never owes the extra pages for a second copy of its state.
		if (auto saved = pool.save_snapshot(device, slot, host.state)) {
			auto const entry = extract_host_entry(hit.snapshot);
			mount(pool, slot, entry.tokens, *saved, entry.mark);
		} else {
			host_slab_.touch(hit.snapshot);
		}
		return host.state.positions;
	}

	auto announce(kv::Slot slot, std::span<Token const> prompt, Points const& points, Count from) -> void {
		prefills_.announce(slot, prompt, points, from);
	}

	/** Caches `sequence` at its end in `kv_format_`, demoting VRAM leaves to `HostSlab` if needed. */
	template<kv::Device D>
	[[nodiscard]] auto insert(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence, Mark mark)
	    -> core::Result<Insertion, kv::SnapshotRefused> {
		auto const state = kv::SnapshotState{.positions = sequence.size(), .kv_format = kv_format_};
		core::invariant(!sequence.empty() && state.kv_blocks(G.block_tokens) <= pool.table_size(slot));
		prefills_.reached(slot, sequence.size());
		if (auto const present = tree_.find(sequence); present && tree_.get(*present).snapshot) {
			touch(*present);
			return Insertion::Present;
		}
		auto saved = pool.save_snapshot(device, slot, state);
		while (!saved) {
			if (!evict_one(device, pool, std::nullopt)) {
				return std::unexpected(saved.error());
			}
			saved = pool.save_snapshot(device, slot, state);
		}
		erase_host_sequence(sequence);
		mount(pool, slot, sequence, *saved, mark);
		return Insertion::Saved;
	}

	template<kv::Device D>
	[[nodiscard]] auto close(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence)
	    -> core::Result<Insertion, kv::SnapshotRefused> {
		auto kept = insert(device, pool, slot, sequence, SequenceEnd{});
		// Under pressure the outgoing slot itself is the only complete state left on the device.
		if (!kept) {
			auto const state = kv::SnapshotState{.positions = sequence.size(), .kv_format = kv_format_};
			erase_host_sequence(sequence);
			if (auto handle = reserve_host(state, std::nullopt)) {
				device.apply(kv::Command{kv::ParkSnapshot{.kv_blocks = pool.prefix_indices(slot, state), .source = slot,
				                                         .host_slot = host_slab_.get(*handle).slot, .state = state}});
				host_entries_.push_back({.tokens = {sequence.begin(), sequence.end()}, .handle = *handle, .mark = SequenceEnd{}});
				kept = Insertion::Saved;
			}
		}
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
			out.push_back({.tokens = tree_.sequence(handle), .blocks = node.snapshot->blocks, .snapshot = node.snapshot->handle, .mark = node.snapshot->mark});
		}
		return out;
	}

	[[nodiscard]] auto host_entries() const -> std::vector<HostEntryView> {
		auto views = std::vector<HostEntryView>{};
		views.reserve(host_entries_.size());
		for (auto const& each : host_entries_) {
			auto const info = host_slab_.get(each.handle);
			views.push_back({.tokens = each.tokens, .snapshot = each.handle, .state = info.state, .mark = each.mark, .stamp = info.stamp});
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
		Mark mark;
	};

	auto mount(kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence, kv::SnapshotHandle saved, Mark mark) -> void {
		auto blocks = std::vector<kv::BlockHandle>{};
		blocks.reserve(model::divide_up(sequence.size(), G.block_tokens));
		auto node = std::optional<NodeHandle>{};
		for (auto start = Count{0}; start < sequence.size(); start += G.block_tokens) {
			blocks.push_back(pool.retain(slot, start / G.block_tokens));
			auto const piece = sequence.subspan(start, std::min(G.block_tokens, sequence.size() - start));
			node = tree_.child(node, piece).or_else([&] { return std::optional{tree_.add(node, piece)}; });
		}
		auto& snap = tree_.get(*node).snapshot;
		core::invariant(!snap.has_value());
		snap = Snapshot{.handle = saved, .mark = mark, .blocks = std::move(blocks)};
		recency_.push_back(*node);
	}

	[[nodiscard]] auto extract_host_entry(kv::HostSnapshotHandle handle) -> ParkedRecord {
		auto const found = std::ranges::find(host_entries_, handle, &ParkedRecord::handle);
		core::invariant(found != host_entries_.end());
		host_slab_.release(handle);
		auto entry = std::move(*found);
		host_entries_.erase(found);
		return entry;
	}

	auto erase_host_sequence(std::span<Token const> sequence) -> void {
		auto const found = std::ranges::find_if(host_entries_, [&](ParkedRecord const& r) { return std::ranges::equal(r.tokens, sequence); });
		if (found != host_entries_.end()) { std::ignore = extract_host_entry(found->handle); }
	}

	[[nodiscard]] auto reserve_host(kv::SnapshotState state, std::optional<kv::HostSnapshotHandle> held)
	    -> core::Result<kv::HostSnapshotHandle, kv::HostSlabFull> {
		auto handle = host_slab_.reserve(state);
		// A protected restore can split the slab. Evicting smaller entries cannot join the two spans.
		auto const largest = host_slab_.largest_after_eviction(held);
		while (!handle && state.kv_blocks(G.block_tokens) + G.snapshot_blocks <= largest) {
			auto const oldest = host_slab_.oldest(held);
			if (!oldest) { break; }
			std::ignore = extract_host_entry(*oldest);
			handle = host_slab_.reserve(state);
		}
		return handle;
	}

	[[nodiscard]] auto deepest_host(std::span<Token const> tokens, Count above, Count limit) const -> std::optional<HostHit> {
		auto best = std::optional<ParkedRecord const&>{};
		for (auto const& each : host_entries_) {
			if (each.tokens.size() > above && each.tokens.size() <= limit &&
			    std::ranges::equal(each.tokens, tokens.first(each.tokens.size()))) {
				above = each.tokens.size();
				best = each;
			}
		}
		return best.transform([&](ParkedRecord const& entry) {
			return HostHit{.length = above, .snapshot = entry.handle, .state = host_slab_.get(entry.handle).state, .mark = entry.mark};
		});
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
		auto const& [snap_handle, mark, kv_blocks] = *snapshot;
		auto const state = pool.snapshot_state(snap_handle);
		core::invariant(state.has_value());
		auto outcome = EvictOutcome::Discarded;
		if (auto parked = reserve_host(*state, protected_host)) {
			pool.park_snapshot(device, host_slab_.get(*parked), snap_handle, kv_blocks);
			host_entries_.push_back({.tokens = tree_.sequence(leaf), .handle = *parked, .mark = mark});
			outcome = EvictOutcome::ParkedToHost;
		} else {
			pool.drop_snapshot(snap_handle);
		}
		for (auto const block : kv_blocks) { pool.release(block); }
		snapshot.reset();
		for (auto bare = std::optional{leaf}; bare && !tree_.get(*bare).snapshot && tree_.get(*bare).children.empty();) {
			auto const parent = tree_.get(*bare).parent;
			tree_.remove(*bare);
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
