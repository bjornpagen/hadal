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
	Count pins;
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
 * snapshots in `kv_format_` precision, backed by a pinned host-RAM LRU slab (`HostSlab`). Resting VRAM leaves demote
 * to `HostSlab` on eviction and `lookup_before(tokens, X)` recovers the deepest valid snapshot strictly before `X`.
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

	/** Deepest valid 4-state snapshot prefixing `tokens` strictly below `min(tokens.size(), ceiling_token_idx)`. */
	[[nodiscard]] auto lookup_before(std::span<Token const> tokens, std::size_t ceiling_token_idx) const -> Match {
		core::invariant(!tokens.empty());
		if (ceiling_token_idx <= 1 || tokens.size() <= 1) {
			return {};
		}
		auto const limit = std::min(tokens.size() - 1, ceiling_token_idx - 1);
		auto hit = tree_.deepest(tokens, limit).transform([&](NodeHandle node) {
			auto const& found = tree_.get(node);
			return Hit{.length = found.end(), .blocks = tree_.path(node), .snapshot = found.snapshot->handle, .mark = found.snapshot->mark, .node = node};
		});
		auto const vram_len = hit ? hit->length : Count{0};
		auto host_hit = deepest_host(tokens, vram_len, limit);
		auto const above = host_hit ? host_hit->length : vram_len;
		return {.hit = std::move(hit), .host_hit = std::move(host_hit), .wait = prefills_.deepest(tokens, above, limit)};
	}

	[[nodiscard]] auto lookup(std::span<Token const> prompt) const -> Match { return lookup_before(prompt, prompt.size()); }

	template<kv::Device D>
	auto resume(D& device, kv::BasicPool<G>& pool, kv::Slot slot, Hit const& hit) -> void {
		core::invariant(tree_.live(hit.node) && !pins_[slot.index()]);
		core::invariant(tree_.get(hit.node).end() == hit.length && tree_.get(hit.node).snapshot->handle == hit.snapshot);
		bind_slot(device, pool, slot, hit.node, hit.blocks, hit.snapshot);
	}

	/** Promotes a `HostSlab`-parked 4-state snapshot back into VRAM, mounts it in the radix tree, and pins `slot`. */
	template<kv::Device D>
	[[nodiscard]] auto restore(D& device, kv::BasicPool<G>& pool, kv::Slot slot, HostHit const& host_hit)
	    -> core::Result<Count, kv::RestoreRefused> {
		core::invariant(!pins_[slot.index()] && host_slab_.try_get(host_hit.snapshot).has_value());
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
		bind_slot(device, pool, slot, leaf, tree_.path(leaf), restored->snapshot);
		return entry.tokens.size();
	}

	auto announce(kv::Slot slot, std::span<Token const> prompt, Points const& points, Count from) -> void {
		prefills_.announce(slot, prompt, points, from);
	}

	/** Caches `sequence` at its end in `kv_format_`, demoting resting VRAM leaves to `HostSlab` if needed. */
	template<kv::Device D>
	[[nodiscard]] auto insert(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence, Mark mark)
	    -> core::Result<Insertion, kv::SnapshotRefused> {
		core::invariant(!sequence.empty() && model::divide_up(sequence.size(), G.block_tokens) <= pool.table_size(slot));
		prefills_.reached(slot, sequence.size());
		if (auto const present = tree_.find(sequence); present && tree_.get(*present).snapshot) {
			pin(slot, *present);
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
		pin(slot, mount(sequence, *saved, mark, [](Count) {}, [&](Count i) { return pool.retain(slot, i); }));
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
		if (auto const pinned = std::exchange(pins_[slot.index()], std::nullopt)) {
			unpin(*pinned);
		}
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
		for (auto const handle : tree_.handles()) {
			auto const& node = tree_.get(handle);
			if (!node.snapshot) {
				continue;
			}
			auto const pins = core::alternative<Pinned>(node.snapshot->use).transform([](Pinned const& p) { return p.slots; }).value_or(0);
			out.push_back({.tokens = tree_.sequence(handle), .blocks = tree_.path(handle), .snapshot = node.snapshot->handle, .mark = node.snapshot->mark, .pins = pins});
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
	using Recency = std::pair<std::uint64_t, std::uint64_t>;
	enum class EvictOutcome : std::uint8_t { ParkedToHost, Discarded };

	struct ParkedRecord {
		std::vector<Token> tokens;
		kv::HostSnapshotHandle handle;
		kv::SnapshotState state;
		Mark mark;
	};

	template<kv::Device D>
	auto bind_slot(D& device, kv::BasicPool<G>& pool, kv::Slot slot, NodeHandle leaf, std::span<kv::BlockHandle const> blocks,
	               kv::SnapshotHandle snap) -> void {
		pool.attach(device, slot, blocks);
		pool.load_snapshot(device, snap, slot);
		pin(slot, leaf);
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
		snap = Snapshot{.handle = snap_handle, .mark = mark, .use = Pinned{.slots = 0}};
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

	auto pin(kv::Slot slot, NodeHandle node) -> void {
		auto const previous = pins_[slot.index()];
		if (previous == node) {
			return;
		}
		auto& use = tree_.get(node).snapshot->use;
		if (auto const resting = core::alternative<Resting>(use)) {
			resting_.erase({resting->stamp, node.bits});
			use = Pinned{.slots = 1};
		} else {
			std::get<Pinned>(use).slots += 1;
		}
		pins_[slot.index()] = node;
		if (previous) {
			unpin(*previous);
		}
	}

	auto unpin(NodeHandle node) -> void {
		auto& use = tree_.get(node).snapshot->use;
		core::invariant(std::holds_alternative<Pinned>(use));
		if (--std::get<Pinned>(use).slots == 0) {
			use = Resting{.stamp = ++clock_};
			resting_.insert({clock_, node.bits});
		}
	}

	[[nodiscard]] auto victim() const -> std::optional<NodeHandle> {
		auto const found = std::ranges::find_if(
		    resting_, [&](Recency const& r) { return tree_.get(NodeHandle{r.second}).children.empty(); });
		return found == resting_.end() ? std::nullopt : std::optional{NodeHandle{found->second}};
	}

	template<kv::Device D>
	[[nodiscard]] auto evict_one(D& device, kv::BasicPool<G>& pool, std::optional<kv::HostSnapshotHandle> protected_host)
	    -> std::optional<EvictOutcome> {
		auto const leaf = victim();
		if (!leaf) {
			return std::nullopt;
		}
		auto& snapshot = tree_.get(*leaf).snapshot;
		auto const snap_handle = snapshot->handle;
		auto const mark = snapshot->mark;
		resting_.erase({std::get<Resting>(snapshot->use).stamp, leaf->bits});
		auto const tokens = tree_.sequence(*leaf);
		auto const kv_blocks = tree_.path(*leaf);
		auto const state = pool.snapshot_state(snap_handle);
		core::invariant(state.has_value());
		erase_host_sequence(tokens);
		if (host_slab_.full()) {
			if (auto const lru = host_slab_.oldest(protected_host)) {
				std::ignore = extract_host_entry(*lru);
				host_slab_.release(*lru);
			}
		}
		auto outcome = EvictOutcome::Discarded;
		if (!host_slab_.full()) {
			auto parked = pool.park_snapshot(device, host_slab_, snap_handle, kv_blocks);
			core::invariant(parked.has_value());
			host_entries_.push_back({.tokens = tokens, .handle = *parked, .state = *state, .mark = mark});
			outcome = EvictOutcome::ParkedToHost;
		} else {
			pool.drop_snapshot(snap_handle);
		}
		snapshot.reset();
		for (auto bare = std::optional{*leaf}; bare && !tree_.get(*bare).snapshot && tree_.get(*bare).children.empty();) {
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
	std::array<std::optional<NodeHandle>, model::slots> pins_{};
	std::set<Recency> resting_;
	std::uint64_t clock_ = 0;
};

export using Cache = BasicCache<kv::model_geometry>;

}
