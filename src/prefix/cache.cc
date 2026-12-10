// SPDX-License-Identifier: AGPL-3.0-only
export module engine.prefix:cache;

import std;
import engine.core;
import engine.kv;
import engine.model;
import :pending;
import :point;
import :tree;

namespace engine::prefix {

/**
 * A VRAM-resident cached prefix a prompt can resume from immediately: positions [0, length) are in `blocks` and the
 * 4-state Qwen4 session state after them is in `snapshot`. `length` is a snapshot point, never just where the match
 * ends, because hybrid recurrent/PLE state cannot be cut back. Valid until the cache next evicts; `resume` takes it at
 * once.
 */
export struct Hit {
	Count length;
	std::vector<kv::BlockHandle> blocks;
	kv::SnapshotHandle snapshot;
	Mark mark;
	NodeHandle node;
};

/**
 * A 4-state Qwen4 session snapshot parked in pinned host RAM (`HostSlab`) that prefixes the prompt more deeply than
 * any VRAM-resident hit. Promoting it via `restore` issues an async-DMA-ready `RestoreSnapshot` command back into VRAM
 * instead of falling back to cold prefill.
 */
export struct HostHit {
	Count length;
	kv::HostSnapshotHandle snapshot;
	kv::SnapshotState state;
	Mark mark;

	[[nodiscard]] constexpr auto operator==(HostHit const&) const -> bool = default;
};

/**
 * What the cache offers a prompt: the deepest VRAM-resident prefix (`hit`), the deepest `HostSlab`-parked prefix
 * strictly deeper than `hit` (`host_hit`), and the deepest point beyond both that another slot's prefill will cache
 * soon (`wait`). All three are absent for a prompt nothing shares.
 */
export struct Match {
	std::optional<Hit> hit;
	std::optional<HostHit> host_hit;
	std::optional<Wait> wait;
};

export enum class Insertion : std::uint8_t {
	/** The slot's 4-state session snapshot was saved as a new VRAM snapshot. */
	Saved,
	/** The cache already held a VRAM snapshot at that sequence; the slot now uses it. */
	Present,
};

/** What an eviction gave back to the VRAM pool, and how many resting snapshots demoted cleanly to `HostSlab`. */
export struct Evicted {
	/** Blocks that returned to the VRAM pool's free list, kv and snapshot. */
	Count blocks;
	/** Cached VRAM snapshot points evicted from VRAM. */
	Count snapshots;
	/** Evicted VRAM snapshots parked in pinned host RAM (`HostSlab`) instead of discarded. */
	Count parked;

	[[nodiscard]] constexpr auto operator==(Evicted const&) const -> bool = default;
};

/** One VRAM-resident cached snapshot point, as the cache holds it. */
export struct Entry {
	std::vector<Token> tokens;
	std::vector<kv::BlockHandle> blocks;
	kv::SnapshotHandle snapshot;
	Mark mark;
	/** Live slots using it; zero means it may be demoted/evicted once it is a leaf. */
	Count pins;
};

/** One pinned host-RAM (`HostSlab`) parked snapshot point. */
export struct HostEntryView {
	std::vector<Token> tokens;
	kv::HostSnapshotHandle snapshot;
	kv::SnapshotState state;
	Mark mark;
	std::uint64_t stamp;

	[[nodiscard]] auto operator==(HostEntryView const&) const -> bool = default;
};

/**
 * The two-tier Qwen4 hybrid prefix cache: a VRAM radix tree over token blocks whose nodes hold counted references to
 * their QSA KV + compressed Indexer K blocks and atomic 4-state snapshots (QSA + GDN + PLE + DFlash2), backed by a
 * pinned host-RAM LRU slab (`HostSlab`). Resting VRAM leaves demote cleanly to `HostSlab` on eviction rather than
 * dropping straight to cold prefill, and `lookup_before(tokens, X)` recovers the deepest valid 4-state snapshot
 * strictly before a BPE re-tokenization divergence boundary `X`.
 *
 * Large (a node table sized by the pool): the owner keeps it behind a `std::unique_ptr`.
 */
export template<kv::Geometry G>
class BasicCache {
public:
	using HostSlabType = kv::BasicHostSlab<G.host_slab_capacity>;

	BasicCache() = default;
	BasicCache(BasicCache const&) = delete;
	auto operator=(BasicCache const&) -> BasicCache& = delete;
	BasicCache(BasicCache&&) noexcept = default;
	auto operator=(BasicCache&&) noexcept -> BasicCache& = default;
	~BasicCache() = default;

	/**
	 * Exact-token divergence fallback: recovers the deepest valid 4-state (`QSA + Indexer + GDN + PLE + DFlash2`)
	 * snapshot whose prefix `tokens` starts with and whose length is strictly less than `ceiling_token_idx` (and short
	 * of `tokens.size()`, since the final prompt token is always read to produce logits).
	 */
	[[nodiscard]] auto lookup_before(std::span<Token const> tokens, std::size_t ceiling_token_idx) const -> Match {
		core::invariant(!tokens.empty());
		if (ceiling_token_idx <= 1 || tokens.size() <= 1) {
			return {};
		}
		auto const limit = std::min(tokens.size() - 1, ceiling_token_idx - 1);
		auto hit = tree_.deepest(tokens, limit).transform([&](NodeHandle node) {
			auto const& found = tree_.get(node);
			return Hit{
			    .length = found.end(),
			    .blocks = tree_.path(node),
			    .snapshot = found.snapshot->handle,
			    .mark = found.snapshot->mark,
			    .node = node,
			};
		});
		auto const vram_len = hit ? hit->length : Count{0};
		auto host_hit = deepest_host(tokens, vram_len, limit);
		auto const above = host_hit ? host_hit->length : vram_len;
		return {.hit = std::move(hit), .host_hit = std::move(host_hit), .wait = prefills_.deepest(tokens, above, limit)};
	}

	/**
	 * The deepest cached snapshot point whose prefix `prompt` starts with, short of its last token, across VRAM and
	 * `HostSlab`; and the deepest point beyond both that an announced prefill of another slot shares with `prompt`.
	 */
	[[nodiscard]] auto lookup(std::span<Token const> prompt) const -> Match {
		return lookup_before(prompt, prompt.size());
	}

	/** Gives the empty slot the VRAM hit's blocks and 4-state snapshot, and pins the hit for it. */
	template<kv::Device<G> D>
	auto resume(D& device, kv::BasicPool<G>& pool, kv::Slot slot, Hit const& hit) -> void {
		core::invariant(tree_.live(hit.node) && !pins_[slot.index()]);
		core::invariant(tree_.get(hit.node).end() == hit.length && tree_.get(hit.node).snapshot->handle == hit.snapshot);
		pool.attach(device, slot, hit.blocks);
		pool.load_snapshot(device, hit.snapshot, slot);
		pin(slot, hit.node);
	}

	/**
	 * Promotes a `HostSlab`-parked 4-state snapshot back into VRAM via `RestoreSnapshot`, inserts its blocks into the
	 * VRAM radix tree (reusing any shared prefix already in VRAM), attaches the prefix to empty `slot`, loads its
	 * 4-state snapshot into `slot`, and pins it. Failure-transparent on `RestoreRefused`.
	 */
	template<kv::Device<G> D>
	[[nodiscard]] auto restore(D& device, kv::BasicPool<G>& pool, kv::Slot slot, HostHit const& host_hit)
	    -> core::Result<Count, kv::RestoreRefused> {
		core::invariant(!pins_[slot.index()]);
		auto const idx = find_host_entry(host_hit.snapshot);
		core::invariant(idx.has_value());
		auto const needed = host_entries_[*idx].state.qsa.kv_blocks + G.snapshot_blocks;
		while (pool.free_blocks() < needed || pool.snapshots() == G.snapshot_capacity) {
			if (!evict_one(device, pool, host_hit.snapshot)) {
				break;
			}
		}
		auto restored = pool.restore_snapshot(device, host_slab_, host_hit.snapshot);
		if (!restored) {
			return std::unexpected(restored.error());
		}
		auto const found_idx = find_host_entry(host_hit.snapshot);
		core::invariant(found_idx.has_value());
		auto entry = std::move(host_entries_[*found_idx]);
		host_entries_.erase(host_entries_.begin() + core::narrow<std::ptrdiff_t>(*found_idx));

		auto node = std::optional<NodeHandle>{};
		auto block_idx = Count{0};
		for (auto start = Count{0}; start < entry.tokens.size(); start += G.block_tokens) {
			auto const piece = std::span<Token const>{entry.tokens}.subspan(start, std::min(G.block_tokens, entry.tokens.size() - start));
			if (auto const existing = tree_.child(node, piece)) {
				pool.release(restored->kv_blocks[block_idx]);
				node = *existing;
			} else {
				node = tree_.add(node, piece, restored->kv_blocks[block_idx]);
			}
			block_idx += 1;
		}
		core::invariant(block_idx == restored->kv_blocks.size());
		auto& snap = tree_.get(*node).snapshot;
		core::invariant(!snap.has_value());
		snap = Snapshot{.handle = restored->snapshot, .mark = entry.mark, .use = Pinned{.slots = 0}};
		pool.attach(device, slot, tree_.path(*node));
		pool.load_snapshot(device, restored->snapshot, slot);
		pin(slot, *node);
		return entry.tokens.size();
	}

	/**
	 * The slot prefills `prompt` from `from`: its points past `from` become pending, so a prompt sharing one can wait
	 * for it. A slot announces at most one prompt; announcing again replaces it.
	 */
	auto announce(kv::Slot slot, std::span<Token const> prompt, Points const& points, Count from) -> void {
		prefills_.announce(slot, prompt, points, from);
	}

	/**
	 * Caches `sequence` at its end with explicit 4-state descriptor `state`: blocks the tree lacks are retained from
	 * the slot's table, and `state` is saved atomically as a VRAM snapshot unless one is already resident. When the
	 * VRAM pool refuses the snapshot, resting VRAM leaves are demoted to `HostSlab` (oldest first) until it fits;
	 * refused only when none is left.
	 */
	template<kv::Device<G> D>
	[[nodiscard]] auto insert(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence, Mark mark,
	                          kv::SnapshotState const& state) -> core::Result<Insertion, kv::SnapshotRefused> {
		core::invariant(!sequence.empty() && model::divide_up(sequence.size(), G.block_tokens) <= pool.table_size(slot));
		core::invariant(state.qsa.positions == sequence.size() && state.valid(G.block_tokens));
		prefills_.reached(slot, sequence.size());
		if (auto const present = tree_.find(sequence); present && tree_.get(*present).snapshot) {
			pin(slot, *present);
			return Insertion::Present;
		}
		auto saved = pool.save_snapshot(device, slot, state);
		while (!saved) {
			if (!evict_one(device, pool, std::nullopt)) {
				return std::unexpected(saved.error());
			}
			saved = pool.save_snapshot(device, slot, state);
		}
		// Ensure a newly VRAM-resident sequence does not remain duplicated in `HostSlab`.
		erase_host_sequence(sequence);
		// Built after any eviction, so it is built against the tree as it now stands.
		auto node = std::optional<NodeHandle>{};
		for (auto start = Count{0}; start < sequence.size(); start += G.block_tokens) {
			auto const piece = sequence.subspan(start, std::min(G.block_tokens, sequence.size() - start));
			auto const found = tree_.child(node, piece);
			node = found ? *found : tree_.add(node, piece, pool.retain(slot, start / G.block_tokens));
		}
		auto& snapshot = tree_.get(*node).snapshot;
		core::invariant(!snapshot.has_value());
		snapshot = Snapshot{.handle = *saved, .mark = mark, .use = Pinned{.slots = 0}};
		pin(slot, *node);
		return Insertion::Saved;
	}

	/** Caches `sequence` at its end using Tier A default formats (`Bf16` KV, `Fp32` GDN) and exact `PleHistory`. */
	template<kv::Device<G> D>
	[[nodiscard]] auto insert(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence, Mark mark)
	    -> core::Result<Insertion, kv::SnapshotRefused> {
		auto const state = kv::SnapshotState::for_tokens(sequence, model::KvFormat::Bf16, model::GdnStateFormat::Fp32, G.block_tokens);
		return insert(device, pool, slot, sequence, mark, state);
	}

	/**
	 * The slot's request ends, finished or preempted, and `sequence` is everything its state has read: it is cached at
	 * its end, so the conversation's next turn resumes there. Then the slot leaves as in `abandon`.
	 */
	template<kv::Device<G> D>
	[[nodiscard]] auto close(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence,
	                         kv::SnapshotState const& state) -> core::Result<Insertion, kv::SnapshotRefused> {
		auto const kept = insert(device, pool, slot, sequence, SequenceEnd{}, state);
		abandon(pool, slot);
		return kept;
	}

	template<kv::Device<G> D>
	[[nodiscard]] auto close(D& device, kv::BasicPool<G>& pool, kv::Slot slot, std::span<Token const> sequence)
	    -> core::Result<Insertion, kv::SnapshotRefused> {
		auto const state = kv::SnapshotState::for_tokens(sequence, model::KvFormat::Bf16, model::GdnStateFormat::Fp32, G.block_tokens);
		return close(device, pool, slot, sequence, state);
	}

	/** The slot leaves without caching anything more: its point rests, its prefill is withdrawn, its table emptied. */
	auto abandon(kv::BasicPool<G>& pool, kv::Slot slot) -> void {
		prefills_.withdraw(slot);
		if (auto const pinned = std::exchange(pins_[slot.index()], std::nullopt)) {
			unpin(*pinned);
		}
		pool.trim(slot, 0);
	}

	/**
	 * Demotes resting VRAM leaves into `HostSlab` (oldest first) until the VRAM pool has `free` free blocks or no
	 * evictable leaf remains. A pinned point and every prefix of one stay in VRAM.
	 */
	template<kv::Device<G> D>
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

	/** Whether the point a lookup offered to wait for is still to come. */
	[[nodiscard]] auto pending(Wait wait) const -> bool {
		return prefills_.pending(wait);
	}

	/** Every VRAM-resident cached snapshot point. */
	[[nodiscard]] auto entries() const -> std::vector<Entry> {
		auto entries = std::vector<Entry>{};
		for (auto const handle : tree_.handles()) {
			auto const& node = tree_.get(handle);
			if (!node.snapshot) {
				continue;
			}
			auto const pins = core::alternative<Pinned>(node.snapshot->use)
			                      .transform([](Pinned const& pinned) {
				                      return pinned.slots;
			                      })
			                      .value_or(0);
			entries.push_back({
			    .tokens = tree_.sequence(handle),
			    .blocks = tree_.path(handle),
			    .snapshot = node.snapshot->handle,
			    .mark = node.snapshot->mark,
			    .pins = pins,
			});
		}
		return entries;
	}

	/** Every pinned host-RAM (`HostSlab`) parked snapshot point. */
	[[nodiscard]] auto host_entries() const -> std::vector<HostEntryView> {
		auto views = std::vector<HostEntryView>{};
		views.reserve(host_entries_.size());
		for (auto const& each : host_entries_) {
			auto const info = host_slab_.try_get(each.handle);
			core::invariant(info.has_value());
			views.push_back(HostEntryView{
			    .tokens = each.tokens,
			    .snapshot = each.handle,
			    .state = each.state,
			    .mark = each.mark,
			    .stamp = info->stamp,
			});
		}
		return views;
	}

	[[nodiscard]] auto host_slab() const -> HostSlabType const& {
		return host_slab_;
	}

	/** Discards all parked entries from `HostSlab`. */
	auto clear_host() -> void {
		for (auto const& each : host_entries_) {
			host_slab_.release(each.handle);
		}
		host_entries_.clear();
	}

	/** Blocks of the VRAM radix tree: each holds one reference to its block. */
	[[nodiscard]] auto nodes() const -> Count {
		return tree_.size();
	}

private:
	/** A resting point's place in the eviction order: its stamp, then its node. */
	using Recency = std::pair<std::uint64_t, std::uint64_t>;

	enum class EvictOutcome : std::uint8_t {
		ParkedToHost,
		Discarded,
	};

	struct ParkedRecord {
		std::vector<Token> tokens;
		kv::HostSnapshotHandle handle;
		kv::SnapshotState state;
		Mark mark;
	};

	[[nodiscard]] auto find_host_entry(kv::HostSnapshotHandle handle) const -> std::optional<std::size_t> {
		auto const found = std::ranges::find(host_entries_, handle, &ParkedRecord::handle);
		if (found == host_entries_.end()) {
			return std::nullopt;
		}
		return core::narrow<std::size_t>(found - host_entries_.begin());
	}

	auto erase_host_sequence(std::span<Token const> sequence) -> void {
		auto const found = std::ranges::find_if(host_entries_, [&](ParkedRecord const& record) {
			return std::ranges::equal(record.tokens, sequence);
		});
		if (found != host_entries_.end()) {
			host_slab_.release(found->handle);
			host_entries_.erase(found);
		}
	}

	[[nodiscard]] auto deepest_host(std::span<Token const> tokens, Count above, Count limit) const -> std::optional<HostHit> {
		auto best = std::optional<HostHit>{};
		auto best_len = above;
		for (auto const& each : host_entries_) {
			if (each.tokens.size() <= best_len || each.tokens.size() > limit) {
				continue;
			}
			if (std::ranges::equal(each.tokens, tokens.first(each.tokens.size()))) {
				best_len = each.tokens.size();
				best = HostHit{
				    .length = each.tokens.size(),
				    .snapshot = each.handle,
				    .state = each.state,
				    .mark = each.mark,
				};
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
		auto& pinned = std::get<Pinned>(use);
		pinned.slots -= 1;
		if (pinned.slots == 0) {
			clock_ += 1;
			use = Resting{.stamp = clock_};
			resting_.insert({clock_, node.bits});
		}
	}

	/** The oldest resting point that is a leaf. */
	[[nodiscard]] auto victim() const -> std::optional<NodeHandle> {
		auto const found = std::ranges::find_if(resting_, [&](Recency const& recency) {
			return tree_.get(NodeHandle{recency.second}).children.empty();
		});
		return found == resting_.end() ? std::nullopt : std::optional{NodeHandle{found->second}};
	}

	/**
	 * Evicts the oldest resting VRAM leaf, demoting its 4-state snapshot into `HostSlab` before releasing its VRAM
	 * blocks. When `HostSlab` is full, evicts its LRU entry (never displacing `protected_host`) to make room.
	 */
	template<kv::Device<G> D>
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
				auto const lru_idx = find_host_entry(*lru);
				core::invariant(lru_idx.has_value());
				host_slab_.release(*lru);
				host_entries_.erase(host_entries_.begin() + core::narrow<std::ptrdiff_t>(*lru_idx));
			}
		}

		auto outcome = EvictOutcome::Discarded;
		if (!host_slab_.full()) {
			auto parked = pool.park_snapshot(device, host_slab_, snap_handle, kv_blocks);
			core::invariant(parked.has_value());
			host_entries_.push_back(ParkedRecord{
			    .tokens = tokens,
			    .handle = *parked,
			    .state = *state,
			    .mark = mark,
			});
			outcome = EvictOutcome::ParkedToHost;
		} else {
			pool.drop_snapshot(snap_handle);
		}

		snapshot.reset();
		auto bare = std::optional{*leaf};
		while (bare && !tree_.get(*bare).snapshot && tree_.get(*bare).children.empty()) {
			auto const parent = tree_.get(*bare).parent;
			pool.release(tree_.remove(*bare));
			bare = parent;
		}
		return outcome;
	}

	Tree<G> tree_;
	Prefills prefills_;
	HostSlabType host_slab_;
	std::vector<ParkedRecord> host_entries_;
	std::array<std::optional<NodeHandle>, model::slots> pins_{};
	std::set<Recency> resting_;
	std::uint64_t clock_ = 0;
};

/** The engine's prefix cache, in the model's pool geometry. */
export using Cache = BasicCache<kv::model_geometry>;

}
