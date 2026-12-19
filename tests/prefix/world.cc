// SPDX-License-Identifier: AGPL-3.0-only
export module engine.prefix_world;

import std;
import engine.core;
import engine.kv;
import engine.kv_fake;
import engine.model;
import engine.prefix;

/** Oracle harness around `BasicCache<G>`, `BasicPool<G>`, and `FakeDevice<G>` checking VRAM + `HostSlab` invariants. */
namespace engine::prefix_world {

using kv::BlockHandle;
using kv::Count;
using kv::Geometry;
using kv::Slot;
using prefix::Token;

export using kv_fake::chain_of;

export enum class Phase : std::uint8_t { Free, Reading, Generating };
export enum class OpenMode : std::uint8_t { VramOnly, PromoteHost };
export enum class Progress : std::uint8_t { Advanced, Read, Stalled };

export struct Reached {
	Count hits; Count tail_hits; Count waits; Count saved; Count present; Count direct_host; Count evicted; Count stalls;

	constexpr auto operator+=(Reached const& r) -> Reached& {
		hits += r.hits; tail_hits += r.tail_hits; waits += r.waits; saved += r.saved;
		present += r.present; direct_host += r.direct_host; evicted += r.evicted; stalls += r.stalls;
		return *this;
	}
};

[[nodiscard]] auto starts_with(std::span<Token const> seq, std::span<Token const> pre) -> bool {
	return pre.size() <= seq.size() && std::ranges::equal(seq.first(pre.size()), pre);
}

export template<Geometry G>
class World {
public:
	World() : World{model::KvFormat::Bf16} {}

	explicit World(model::KvFormat kv_format)
	    : kv_format_{kv_format}, pool_{std::make_unique<kv::BasicPool<G>>()}, device_{std::make_unique<kv_fake::FakeDevice<G>>()},
	      cache_{std::make_unique<prefix::BasicCache<G>>(kv_format)} {}

	[[nodiscard]] auto peek(std::span<Token const> prompt) -> prefix::Match {
		auto match = cache_->lookup(prompt);
		auto const limit = prompt.size() - 1;
		auto const expected = deepest_in(cached_, prompt, 0, limit);
		expect(match.hit.has_value() == expected.has_value(), "lookup hits VRAM iff a cached sequence prefixes prompt");
		if (match.hit && expected) {
			auto const& h = *match.hit;
			auto const entries = cache_->entries();
			auto const entry = std::ranges::find(entries, h.snapshot, &prefix::Entry::snapshot);
			auto const& e = cached_[*expected];
			reached_.hits += 1;
			reached_.tail_hits += h.length % G.block_tokens == 0 ? 0 : 1;
			auto const pre = prompt.first(h.length);
			expect(h.length == e.tokens.size() && h.mark == e.mark && entry != entries.end() &&
			           entry->blocks.size() == model::divide_up(h.length, G.block_tokens) &&
			           device_->reads_chain(*pool_, entry->blocks, pre) &&
			           device_->snapshot_matches(*pool_, h.snapshot, kv_fake::chain_of(pre), state_of(pre)),
			       "VRAM hit matches deepest prefix, blocks, and 4-state snapshot");
		}
		auto const vram_len = match.hit ? match.hit->length : Count{0};
		auto const expected_host = deepest_in(host_cached_, prompt, vram_len, limit);
		expect(match.host_hit.has_value() == expected_host.has_value(), "HostSlab hit iff parked prefix deeper than VRAM");
		if (match.host_hit && expected_host) {
			expect(match.host_hit->length == host_cached_[*expected_host].tokens.size() &&
			           match.host_hit->mark == host_cached_[*expected_host].mark,
			       "host_hit matches deepest parked sequence");
		}
		auto const above = match.host_hit ? match.host_hit->length : vram_len;
		expect(match.wait.transform([](prefix::Wait const& w) { return w.position; }) == pending_point(prompt, above, limit),
		       "lookup offers deepest shared pending prefill point");
		if (match.wait) { reached_.waits += 1; expect(cache_->pending(*match.wait), "offered wait is pending"); }
		check();
		return match;
	}

	[[nodiscard]] auto open(Count index, std::vector<Token> prompt, std::span<prefix::Point const> marked, OpenMode mode) -> Count {
		core::invariant(!live_[index] && !prompt.empty());
		auto const slot = Slot::at(index);
		auto match = peek(prompt);
		auto const points = prefix::Points::of(prompt.size(), marked);
		auto seq = std::vector<Token>{};
		if (mode == OpenMode::PromoteHost && match.host_hit) {
			auto const restored = cache_->restore(*device_, *pool_, slot, *match.host_hit);
			std::ignore = evicted();
			if (restored) {
				auto const h_it = std::ranges::find_if(
				    host_cached_, [&](Parked const& h) { return h.tokens.size() == *restored && starts_with(prompt, h.tokens); });
				core::invariant(h_it != host_cached_.end());
				seq = h_it->tokens;
				auto blocks = kv_fake::table_of(*pool_, slot);
				if (fits_snapshot(blocks)) {
					cached_.push_back({.tokens = seq, .mark = h_it->mark, .stamp = ++clock_, .blocks = std::move(blocks)});
					host_cached_.erase(h_it);
				} else {
					h_it->stamp = ++host_clock_;
				}
			} else {
				match = cache_->lookup(prompt);
			}
		}
		if (seq.empty() && match.hit) {
			cache_->resume(*device_, *pool_, slot, *match.hit);
			seq = kv_fake::subvec<Token>(prompt, 0, match.hit->length);
			cached_[find_cached(seq).value()].stamp = ++clock_;
		} else if (seq.empty()) {
			device_->set_state(slot, kv_fake::empty_chain);
		}
		auto const from = seq.size();
		cache_->announce(slot, prompt, points, from);
		auto const ahead = points.after(from);
		live_[index] = {.sequence = std::move(seq), .prompt = std::move(prompt), .ahead = {ahead.begin(), ahead.end()}};
		check();
		return from;
	}

	[[nodiscard]] auto prefill(Count index, Count chunk) -> Progress {
		core::invariant(phase(index) == Phase::Reading && chunk > 0);
		auto& slot = *live_[index];
		auto const fed = slot.sequence.size();
		auto const stop = std::min(fed + chunk, slot.ahead.empty() ? slot.prompt.size() : slot.ahead.front().position);
		if (!grow(index, std::span{slot.prompt}.subspan(fed, stop - fed), 0)) { return Progress::Stalled; }
		auto& grown = *live_[index];
		if (!grown.ahead.empty() && grown.ahead.front().position == stop) {
			auto const kind = grown.ahead.front().kind;
			insert(index, kind,
			       [&] { return cache_->insert(*device_, *pool_, Slot::at(index), grown.sequence, prefix::Mark{kind}); });
		}
		check();
		return stop == grown.prompt.size() ? Progress::Read : Progress::Advanced;
	}

	[[nodiscard]] auto generate(Count index, Count count, Count drafts, std::uint64_t seed) -> bool {
		core::invariant(phase(index) == Phase::Generating);
		auto rng = std::mt19937_64{seed};
		auto tokens = std::vector<Token>(count);
		std::ranges::generate(tokens, [&] { return core::narrow<Token>(rng() % 3); });
		auto const grown = grow(index, tokens, drafts);
		check();
		return grown;
	}

	auto close(Count index) -> void {
		core::invariant(live_[index].has_value());
		auto const seq = live_[index]->sequence;
		if (seq.empty()) { return abandon(index); }
		insert(index, prefix::SequenceEnd{}, [&] { return cache_->close(*device_, *pool_, Slot::at(index), seq); });
		live_[index].reset();
		history_.push_back(seq);
		check();
	}

	auto abandon(Count index) -> void {
		core::invariant(live_[index].has_value());
		cache_->abandon(*pool_, Slot::at(index));
		live_[index].reset();
		check();
	}

	[[nodiscard]] auto evict(Count more) -> prefix::Evicted { auto const done = make_room(pool_->free_blocks() + more); check(); return done; }

	auto finish() -> void {
		for (auto i = Count{0}; i < model::slots; ++i) { if (live_[i]) { abandon(i); } }
		std::ignore = evict(G.pool_blocks);
		expect(cached_.empty() && cache_->nodes() == 0 && pool_->free_blocks() == G.pool_blocks &&
		           pool_->snapshots() == 0 && pool_->held_only_blocks() == 0,
		       "cache and pool return to empty");
	}

	[[nodiscard]] auto phase(Count i) const -> Phase { return !live_[i] ? Phase::Free : (live_[i]->sequence.size() < live_[i]->prompt.size() ? Phase::Reading : Phase::Generating); }
	[[nodiscard]] auto sequence(Count i) const -> std::span<Token const> { core::invariant(live_[i].has_value()); return live_[i]->sequence; }
	[[nodiscard]] auto history() const -> std::span<std::vector<Token> const> { return history_; }
	[[nodiscard]] auto cache() const -> prefix::BasicCache<G> const& { return *cache_; }
	[[nodiscard]] auto pool() const -> kv::BasicPool<G> const& { return *pool_; }
	[[nodiscard]] auto failure() const -> std::optional<std::string> const& { return failure_; }
	[[nodiscard]] auto reached() const -> Reached { return reached_; }

private:
	struct Live { std::vector<Token> sequence; std::vector<Token> prompt; std::vector<prefix::Point> ahead; };
	struct Cached { std::vector<Token> tokens; prefix::Mark mark; std::uint64_t stamp; std::vector<BlockHandle> blocks; };
	struct Parked { std::vector<Token> tokens; prefix::Mark mark; std::uint64_t stamp; };

	auto expect(bool holds, std::string_view what) -> void { if (!holds && !failure_) { failure_ = std::string{what}; } }
	[[nodiscard]] auto state_of(std::span<Token const> tokens) const -> kv::SnapshotState {
		return kv::SnapshotState{.positions = tokens.size(), .kv_format = kv_format_};
	}

	[[nodiscard]] auto find_cached(std::span<Token const> tokens) const -> std::optional<std::size_t> {
		auto const found = std::ranges::find_if(cached_, [&](Cached const& e) { return std::ranges::equal(e.tokens, tokens); });
		return found == cached_.end() ? std::nullopt : std::optional{core::narrow<std::size_t>(found - cached_.begin())};
	}

	template<class EntryList>
	[[nodiscard]] static auto deepest_in(EntryList const& entries, std::span<Token const> prompt, Count above, Count limit) -> std::optional<std::size_t> {
		auto best = std::optional<std::size_t>{};
		auto best_len = above;
		for (auto const [at, e] : std::views::enumerate(entries)) {
			if (e.tokens.size() > best_len && e.tokens.size() <= limit && starts_with(prompt, e.tokens)) {
				best = core::narrow<std::size_t>(at);
				best_len = e.tokens.size();
			}
		}
		return best;
	}

	[[nodiscard]] auto pending_point(std::span<Token const> prompt, Count above, Count limit) const -> std::optional<Count> {
		auto best = std::optional<Count>{};
		for (auto const& slot : live_) {
			if (!slot) { continue; }
			for (auto const& pt : slot->ahead) {
				if (pt.position > std::max(above, best.value_or(0)) && pt.position <= limit &&
				    std::ranges::equal(prompt.first(pt.position), std::span{slot->prompt}.first(pt.position))) {
					best = pt.position;
				}
			}
		}
		return best;
	}

	[[nodiscard]] static auto candidates(std::span<Cached const> cached) -> std::vector<std::size_t> {
		auto found = std::vector<std::size_t>{};
		for (auto const [at, e] : std::views::enumerate(cached)) {
			auto const extended = std::ranges::any_of(cached, [&](Cached const& o) {
				return e.tokens.size() % G.block_tokens == 0 && o.tokens.size() > e.tokens.size() && starts_with(o.tokens, e.tokens);
			});
			if (!extended) { found.push_back(core::narrow<std::size_t>(at)); }
		}
		std::ranges::sort(found, {}, [&](std::size_t at) { return cached[at].stamp; });
		return found;
	}

	[[nodiscard]] auto evicted() -> Count {
		auto const entries = cache_->entries();
		auto removed = std::vector<std::vector<Token>>{};
		for (auto const& e : cached_) {
			if (std::ranges::none_of(entries, [&](prefix::Entry const& x) { return std::ranges::equal(x.tokens, e.tokens); })) {
				removed.push_back(e.tokens);
			}
		}
		auto simulated = cached_;
		auto order = std::vector<std::vector<Token>>{};
		auto parked = std::vector<Cached>{};
		for (auto step = std::size_t{0}; step < removed.size(); ++step) {
			auto const next = candidates(simulated);
			if (next.empty()) { break; }
			order.push_back(simulated[next.front()].tokens);
			parked.push_back(simulated[next.front()]);
			simulated.erase(simulated.begin() + core::narrow<std::ptrdiff_t>(next.front()));
		}
		std::ranges::sort(removed);
		std::ranges::sort(order);
		expect(removed == order, "eviction takes leaves, oldest first");
		std::erase_if(cached_, [&](Cached const& e) { return std::ranges::binary_search(removed, e.tokens); });
		for (auto const& v : parked) { park(v.tokens, v.mark); }
		reached_.evicted += removed.size();
		return removed.size();
	}

	auto park(std::vector<Token> const& seq, prefix::Mark mark) -> void {
		if (host_cached_.size() == G.host_slab_capacity) { host_cached_.erase(std::ranges::min_element(host_cached_, {}, &Parked::stamp)); }
		host_cached_.push_back({.tokens = seq, .mark = mark, .stamp = ++host_clock_});
	}

	// Close releases its slot after attempting the save. Count those pages at the instant of the decision.
	[[nodiscard]] auto fits_snapshot(std::span<BlockHandle const> candidate) const -> bool {
		auto owned = std::set<std::uint64_t>{};
		for (auto const block : candidate) { owned.insert(block.bits); }
		for (auto const& saved : cached_) {
			for (auto const block : saved.blocks) { owned.insert(block.bits); }
		}
		for (auto i = Count{0}; i < model::slots; ++i) {
			for (auto const block : kv_fake::table_of(*pool_, Slot::at(i))) { owned.insert(block.bits); }
		}
		return cached_.size() < G.snapshot_capacity && owned.size() + (cached_.size() + 1) * G.snapshot_blocks <= G.pool_blocks;
	}

	[[nodiscard]] auto make_room(Count free) -> prefix::Evicted {
		auto const before = pool_->free_blocks();
		auto const done = cache_->make_room(*device_, *pool_, free);
		auto const removed = evicted();
		expect(done.snapshots == removed && done.blocks == pool_->free_blocks() - before && done.parked == removed &&
		           (pool_->free_blocks() >= free || candidates(cached_).empty()) && (removed == 0 || before < free),
		       "eviction reports freed blocks/parks and respects stopping rule");
		return done;
	}

	template<class Call>
	auto insert(Count index, prefix::Mark mark, Call call) -> void {
		auto const seq = live_[index]->sequence;
		auto blocks = kv_fake::table_of(*pool_, Slot::at(index));
		auto const present = find_cached(seq);
		auto const room_before = fits_snapshot(blocks);
		auto const done = call();
		auto const removed = evicted();
		std::erase_if(live_[index]->ahead, [&](prefix::Point const& p) { return p.position <= seq.size(); });
		static_assert(G.snapshot_blocks + G.table_blocks <= kv::host_dma_blocks);
		if (!done) { return expect(false, "even a full VRAM pool can park one checkpoint directly on the host"); }
		if (*done == prefix::Insertion::Present) {
			reached_.present += 1;
			expect(present && removed == 0, "present sequence reused without eviction");
			cached_[present.value()].stamp = ++clock_;
		} else {
			expect(!present && (removed == 0 || !room_before), "new sequence saved, evicting only on shortage");
			std::erase_if(host_cached_, [&](Parked const& h) { return h.tokens == seq; });
			if (fits_snapshot(blocks)) {
				++reached_.saved;
				cached_.push_back({.tokens = seq, .mark = mark, .stamp = ++clock_, .blocks = std::move(blocks)});
			} else {
				expect(candidates(cached_).empty(), "direct host save only after exhausting evictable snapshots");
				++reached_.direct_host;
				park(seq, mark);
			}
		}
	}

	[[nodiscard]] auto grow(Count index, std::span<Token const> tokens, Count drafts) -> bool {
		auto const slot = Slot::at(index);
		auto& live = *live_[index];
		auto const len = live.sequence.size();
		auto const extend = std::array{kv::Extend{.slot = slot, .length = len, .until = len + tokens.size() + drafts}};
		core::invariant(extend[0].until <= kv::table_positions(G));
		auto done = pool_->ensure(*device_, extend);
		if (!done) { std::ignore = make_room(done.error().needed); done = pool_->ensure(*device_, extend); }
		if (!done) { reached_.stalls += 1; return false; }
		auto const chain = device_->write_chain(slot, len, tokens, kv_fake::chain_of(live.sequence));
		live.sequence.append_range(tokens);
		device_->scribble_drafts(slot, live.sequence.size(), extend[0].until, chain);
		pool_->trim(slot, live.sequence.size());
		device_->set_state(slot, chain);
		return true;
	}

	auto check() -> void {
		expect(device_->violations().empty(), "device sees only well-formed commands");
		auto const entries = cache_->entries();
		auto const host_views = cache_->host_entries();
		expect(entries.size() == cached_.size() && host_views.size() == host_cached_.size(), "VRAM and HostSlab counts match");
		for (auto const& hv : host_views) {
			expect(std::ranges::any_of(host_cached_, [&](Parked const& hc) { return hc.tokens == hv.tokens && hc.mark == hv.mark && hc.stamp == hv.stamp; }) &&
			           hv.state == state_of(hv.tokens),
			       "HostSlab entry matches reference and 4-state metadata");
		}
		auto nodes = std::set<std::vector<Token>>{};
		auto holders = std::map<std::uint64_t, kv::References>{};
		for (auto const& e : entries) {
			auto const at = find_cached(e.tokens);
			expect(at.has_value() && e.mark == cached_[*at].mark && e.blocks == cached_[*at].blocks, "snapshot retains its exact original pages");
			if (e.blocks.size() != model::divide_up(e.tokens.size(), G.block_tokens)) { return expect(false, "entry blocks cover sequence"); }
			for (auto const [block, handle] : std::views::enumerate(e.blocks)) {
				auto const last = std::min(e.tokens.size(), (core::narrow<Count>(block) + 1) * G.block_tokens);
				// Equal token paths can have distinct execution histories. Each snapshot owns each page it saved.
				nodes.insert(kv_fake::subvec<Token>(e.tokens, 0, last));
				expect(pool_->references(handle).has_value(), "every cached page is live");
				++holders[handle.bits].held;
			}
			expect(device_->reads_chain(*pool_, e.blocks, e.tokens) &&
			           device_->snapshot_matches(*pool_, e.snapshot, kv_fake::chain_of(e.tokens), state_of(e.tokens)),
			       "cached prefix and 4-state snapshot read back");
		}
		expect(nodes.size() == cache_->nodes(), "every node leads to a cached point");
		for (auto i = Count{0}; i < model::slots; ++i) {
			auto const slot = Slot::at(i);
			auto const table = kv_fake::table_of(*pool_, slot);
			if (!live_[i]) { expect(table.empty(), "free slot holds no blocks"); continue; }
			for (auto const h : table) { holders[h.bits].tables += 1; }
			auto const& seq = live_[i]->sequence;
			expect(table.size() * G.block_tokens >= seq.size() && device_->table_matches(*pool_, slot) &&
			           device_->reads_chain(*pool_, table, seq) && device_->state(slot) == kv_fake::chain_of(seq),
			       "live slot table, kv, and state match");
		}
		auto held_only = Count{0};
		for (auto const& [bits, expected] : holders) {
			expect(pool_->references(BlockHandle{bits}) == expected, "block counts equal holders");
			held_only += expected.tables == 0 ? 1 : 0;
		}
		expect(pool_->held_only_blocks() == held_only && pool_->snapshots() == entries.size() &&
		           pool_->free_blocks() + holders.size() + entries.size() * G.snapshot_blocks == G.pool_blocks,
		       "pool counts and blocks conserved");
	}

	model::KvFormat kv_format_;
	std::unique_ptr<kv::BasicPool<G>> pool_;
	std::unique_ptr<kv_fake::FakeDevice<G>> device_;
	std::unique_ptr<prefix::BasicCache<G>> cache_;
	std::array<std::optional<Live>, model::slots> live_{};
	std::vector<Cached> cached_;
	std::vector<Parked> host_cached_;
	std::uint64_t clock_ = 0;
	std::uint64_t host_clock_ = 0;
	std::vector<std::vector<Token>> history_;
	std::optional<std::string> failure_;
	Reached reached_{};
};

}
