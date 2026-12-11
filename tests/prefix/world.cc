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
enum class Afterwards : std::uint8_t { Stays, Leaves };
export enum class Progress : std::uint8_t { Advanced, Read, Stalled };

export struct Reached {
	Count hits; Count tail_hits; Count waits; Count saved; Count present; Count refused; Count evicted; Count stalls;

	constexpr auto operator+=(Reached const& r) -> Reached& {
		hits += r.hits; tail_hits += r.tail_hits; waits += r.waits; saved += r.saved;
		present += r.present; refused += r.refused; evicted += r.evicted; stalls += r.stalls;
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

	[[nodiscard]] auto peek(std::span<Token const> prompt) -> prefix::Match { return peek_before(prompt, prompt.size()); }

	[[nodiscard]] auto peek_before(std::span<Token const> prompt, Count ceiling) -> prefix::Match {
		auto match = ceiling == prompt.size() ? cache_->lookup(prompt) : cache_->lookup_before(prompt, ceiling);
		auto const limit = (ceiling <= 1 || prompt.size() <= 1) ? Count{0} : std::min(prompt.size() - 1, ceiling - 1);
		auto const expected = deepest_in(cached_, prompt, 0, limit);
		expect(match.hit.has_value() == expected.has_value(), "lookup hits VRAM iff a cached sequence prefixes prompt");
		if (match.hit && expected) {
			auto const& h = *match.hit;
			auto const& e = cached_[*expected];
			reached_.hits += 1;
			reached_.tail_hits += h.length % G.block_tokens == 0 ? 0 : 1;
			auto const pre = prompt.first(h.length);
			expect(h.length == e.tokens.size() && h.mark == e.mark && h.blocks.size() == model::divide_up(h.length, G.block_tokens) &&
			           device_->reads_chain(*pool_, h.blocks, pre) &&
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
		auto const match = peek(prompt);
		auto const points = prefix::Points::of(prompt.size(), marked);
		auto seq = std::vector<Token>{};
		if (mode == OpenMode::PromoteHost && match.host_hit) {
			auto const restored = cache_->restore(*device_, *pool_, slot, *match.host_hit);
			std::ignore = evicted();
			if (restored) {
				auto const h_it = std::ranges::find_if(
				    host_cached_, [&](HostCached const& h) { return h.tokens.size() == *restored && starts_with(prompt, h.tokens); });
				core::invariant(h_it != host_cached_.end());
				seq = h_it->tokens;
				cached_.push_back({.tokens = seq, .mark = h_it->mark, .pins = 0, .stamp = 0});
				host_cached_.erase(h_it);
				reference_pin(slot, seq);
			}
		}
		if (seq.empty() && match.hit) {
			cache_->resume(*device_, *pool_, slot, *match.hit);
			seq = kv_fake::subvec<Token>(prompt, 0, match.hit->length);
			reference_pin(slot, seq);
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
			insert(index, kind, Afterwards::Stays,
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
		insert(index, prefix::SequenceEnd{}, Afterwards::Leaves, [&] { return cache_->close(*device_, *pool_, Slot::at(index), seq); });
		reference_leave(index);
		history_.push_back(seq);
		check();
	}

	auto abandon(Count index) -> void {
		core::invariant(live_[index].has_value());
		cache_->abandon(*pool_, Slot::at(index));
		reference_leave(index);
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
	struct Cached { std::vector<Token> tokens; prefix::Mark mark; Count pins; std::uint64_t stamp; };
	struct HostCached { std::vector<Token> tokens; prefix::Mark mark; std::uint64_t stamp; };

	auto expect(bool holds, std::string_view what) -> void { if (!holds && !failure_) { failure_ = std::string{what}; } }
	[[nodiscard]] auto state_of(std::span<Token const> tokens) const -> kv::SnapshotState {
		return kv::SnapshotState::for_tokens(tokens, kv_format_, model::GdnStateFormat::Fp32);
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
			if (e.pins == 0 && !extended) { found.push_back(core::narrow<std::size_t>(at)); }
		}
		std::ranges::sort(found, {}, [&](std::size_t at) { return cached[at].stamp; });
		return found;
	}

	auto reference_pin(Slot slot, std::span<Token const> tokens) -> void {
		auto& pinned = pinned_[slot.index()];
		if (pinned && std::ranges::equal(*pinned, tokens)) { return; }
		auto const at = find_cached(tokens);
		core::invariant(at.has_value());
		cached_[*at].pins += 1;
		if (auto const prev = std::exchange(pinned, std::vector<Token>{tokens.begin(), tokens.end()})) { reference_unpin(*prev); }
	}

	auto reference_unpin(std::span<Token const> tokens) -> void {
		auto const at = find_cached(tokens);
		core::invariant(at.has_value() && cached_[*at].pins > 0);
		if (--cached_[*at].pins == 0) { cached_[*at].stamp = ++clock_; }
	}

	auto reference_leave(Count index) -> void {
		if (auto const pinned = std::exchange(pinned_[index], std::nullopt)) { reference_unpin(*pinned); }
		live_[index].reset();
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
		expect(removed == order, "eviction takes unused leaves, oldest first");
		std::erase_if(cached_, [&](Cached const& e) { return std::ranges::binary_search(removed, e.tokens); });
		for (auto const& v : parked) {
			std::erase_if(host_cached_, [&](HostCached const& h) { return std::ranges::equal(h.tokens, v.tokens); });
			if (host_cached_.size() == G.host_slab_capacity) { host_cached_.erase(std::ranges::min_element(host_cached_, {}, &HostCached::stamp)); }
			host_cached_.push_back({.tokens = v.tokens, .mark = v.mark, .stamp = ++host_clock_});
		}
		reached_.evicted += removed.size();
		return removed.size();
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

	[[nodiscard]] auto snapshot_would_be_refused() const -> std::optional<kv::SnapshotShortage> {
		if (pool_->snapshots() == G.snapshot_capacity) { return kv::SnapshotShortage::Capacity; }
		return pool_->free_blocks() < G.snapshot_blocks ? std::optional{kv::SnapshotShortage::Blocks} : std::nullopt;
	}

	template<class Call>
	auto insert(Count index, prefix::Mark mark, Afterwards afterwards, Call call) -> void {
		auto const slot = Slot::at(index);
		auto const seq = live_[index]->sequence;
		auto const present = find_cached(seq).has_value();
		auto const refused_before = snapshot_would_be_refused();
		auto const done = call();
		auto const removed = evicted();
		std::erase_if(live_[index]->ahead, [&](prefix::Point const& p) { return p.position <= seq.size(); });
		if (!done) {
			reached_.refused += 1;
			expect(!present && candidates(cached_).empty() &&
			           (done.error().shortage == kv::SnapshotShortage::Capacity) == (pool_->snapshots() == G.snapshot_capacity) &&
			           (afterwards == Afterwards::Leaves || snapshot_would_be_refused() == done.error().shortage),
			       "insertion refused iff nothing evictable and shortage matches");
			return;
		}
		if (*done == prefix::Insertion::Present) {
			reached_.present += 1;
			expect(present && removed == 0, "present sequence reused without eviction");
		} else {
			reached_.saved += 1;
			expect(!present && (removed == 0 || refused_before.has_value()), "new sequence saved, evicting only on shortage");
			std::erase_if(host_cached_, [&](HostCached const& h) { return std::ranges::equal(h.tokens, seq); });
			cached_.push_back({.tokens = seq, .mark = mark, .pins = 0, .stamp = 0});
		}
		reference_pin(slot, seq);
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
			expect(std::ranges::any_of(host_cached_, [&](HostCached const& hc) { return std::ranges::equal(hc.tokens, hv.tokens) && hc.mark == hv.mark; }) &&
			           hv.state == state_of(hv.tokens),
			       "HostSlab entry matches reference and 4-state metadata");
		}
		auto nodes = std::map<std::vector<Token>, std::uint64_t>{};
		auto holders = std::map<std::uint64_t, kv::References>{};
		for (auto const& e : entries) {
			auto const at = find_cached(e.tokens);
			expect(at.has_value() && e.mark == cached_[*at].mark && e.pins == cached_[*at].pins, "entry matches reference");
			if (e.blocks.size() != model::divide_up(e.tokens.size(), G.block_tokens)) { return expect(false, "entry blocks cover sequence"); }
			for (auto const [block, handle] : std::views::enumerate(e.blocks)) {
				auto const last = std::min(e.tokens.size(), (core::narrow<Count>(block) + 1) * G.block_tokens);
				auto const [node, fresh] = nodes.emplace(kv_fake::subvec<Token>(e.tokens, 0, last), handle.bits);
				expect(node->second == handle.bits && pool_->references(handle).has_value(), "one live block per prefix node");
				holders[handle.bits].held += fresh ? 1 : 0;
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
	std::vector<HostCached> host_cached_;
	std::array<std::optional<std::vector<Token>>, model::slots> pinned_{};
	std::uint64_t clock_ = 0;
	std::uint64_t host_clock_ = 0;
	std::vector<std::vector<Token>> history_;
	std::optional<std::string> failure_;
	Reached reached_{};
};

}
