// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv_harness;

import std;
import engine.core;
import engine.kv;
import engine.kv_fake;
import engine.model;

/** Oracle harness driving `BasicPool<G>` through `FakeDevice<G>` and checking all pool, CoW, and snapshot invariants. */
namespace engine::kv_harness {

using kv::BlockHandle;
using kv::BlockIndex;
using kv::Count;
using kv::Geometry;
using kv::Slot;

export using kv_fake::Token;

export enum class Source : std::uint8_t { Fresh, Cached, Fork };

export struct Open { Count slot; Source source; Count pick; Count length; };
export struct Grow { std::uint8_t slots; Count tokens; Count drafts; std::uint64_t seed; };
export struct Truncate { Count slot; Count length; Count keep; };
export struct Publish { Count slot; Count length; };
export struct Evict { Count entry; };
export struct Close { Count slot; };
export struct Save { Count slot; };
export struct Load { Count snapshot; Count slot; };
export struct Drop { Count snapshot; };

export using Op = std::variant<Open, Grow, Truncate, Publish, Evict, Close, Save, Load, Drop>;
inline constexpr Count op_kinds = std::variant_size_v<Op>;
export using Weights = std::array<Count, op_kinds>;
export struct Scale { Count tokens; Count drafts; };

export struct Reached {
	Count grown; Count exhausted; Count copies; Count snapshots; Count refused; Count loads;

	constexpr auto operator+=(Reached const& r) -> Reached& {
		grown += r.grown; exhausted += r.exhausted; copies += r.copies;
		snapshots += r.snapshots; refused += r.refused; loads += r.loads;
		return *this;
	}
};

export template<Geometry G>
class Harness {
public:
	Harness() : pool_{std::make_unique<kv::BasicPool<G>>()}, device_{std::make_unique<kv_fake::FakeDevice<G>>()} {}

	auto run(Op const& op) -> void {
		if (failure_) { return; }
		std::visit([&](auto const& each) { apply(each); }, op);
		check();
	}

	auto finish() -> void {
		for (auto slot = Count{0}; slot < model::slots; ++slot) { run(Close{.slot = slot}); }
		while (!cache_.empty() && !failure_) { run(Evict{.entry = 0}); }
		while (!saved_.empty() && !failure_) { run(Drop{.snapshot = 0}); }
		expect(pool_->free_blocks() == G.pool_blocks && pool_->held_only_blocks() == 0 && pool_->snapshots() == 0,
		       "the pool returns to empty");
	}

	[[nodiscard]] auto failure() const -> std::optional<std::string> const& { return failure_; }
	[[nodiscard]] auto reached() const -> Reached { return reached_; }

	[[nodiscard]] auto draw(std::mt19937_64& rng, Weights const& weights, Scale scale) const -> Op {
		auto const below = [&](Count bound) -> Count { return bound == 0 ? 0 : rng() % bound; };
		auto const kind = kv_fake::weighted_pick(rng, weights);
		auto const slot = below(model::slots);
		switch (kind) {
		case 0: {
			auto const source = std::array{Source::Fresh, Source::Cached, Source::Fork}[below(3)];
			auto const origin = source == Source::Cached ? below(cache_.size()) : below(model::slots);
			return Open{.slot = slot, .source = source, .pick = origin, .length = below(length_of(origin) + 2)};
		}
		case 1: {
			auto mask = std::uint8_t{0};
			for (auto s = Count{0}; s < model::slots; ++s) { mask |= rng() % 2 == 0 ? std::uint8_t{0} : core_bit(s); }
			return Grow{.slots = mask, .tokens = 1 + below(scale.tokens), .drafts = below(scale.drafts + 1), .seed = rng()};
		}
		case 2: return Truncate{.slot = slot, .length = below(length_of(slot) + 1), .keep = below(2 * G.block_tokens)};
		case 3: return Publish{.slot = slot, .length = 1 + below(length_of(slot) + 1)};
		case 4: return Evict{.entry = below(cache_.size())};
		case 5: return Close{.slot = slot};
		case 6: return Save{.slot = slot};
		case 7: return Load{.snapshot = below(saved_.size()), .slot = slot};
		default: return Drop{.snapshot = below(saved_.size())};
		}
	}

private:
	struct Cached { std::vector<BlockHandle> blocks; std::vector<Token> tokens; };
	struct Saved { kv::SnapshotHandle handle; std::uint64_t state; kv::SnapshotState snapshot_state; };

	[[nodiscard]] static constexpr auto core_bit(Count slot) -> std::uint8_t { return core::narrow<std::uint8_t>(1U << slot); }
	[[nodiscard]] auto length_of(Count slot) const -> Count { return slot < model::slots && live_[slot] ? live_[slot]->size() : 0; }
	auto expect(bool holds, std::string_view what) -> void { if (!holds && !failure_) { failure_ = std::string{what}; } }
	auto settle(Slot slot) -> void { device_->set_state(slot, kv_fake::chain_of(*live_[slot.index()])); }

	auto apply(Open const& open) -> void {
		if (open.slot >= model::slots || live_[open.slot]) { return; }
		auto const slot = Slot::at(open.slot);
		switch (open.source) {
		case Source::Fresh: live_[open.slot] = std::vector<Token>{}; break;
		case Source::Cached:
			if (open.pick >= cache_.size()) { return; }
			pool_->attach(*device_, slot, cache_[open.pick].blocks);
			live_[open.slot] = cache_[open.pick].tokens;
			break;
		case Source::Fork:
			if (open.pick >= model::slots || open.pick == open.slot || !live_[open.pick]) { return; }
			auto const len = std::min(open.length, live_[open.pick]->size());
			pool_->fork(*device_, Slot::at(open.pick), slot, len);
			live_[open.slot] = kv_fake::subvec<Token>(*live_[open.pick], 0, len);
			break;
		}
		settle(slot);
	}

	auto apply(Grow const& grow) -> void {
		auto extends = std::vector<kv::Extend>{};
		for (auto s = Count{0}; s < model::slots; ++s) {
			auto const until = length_of(s) + grow.tokens + grow.drafts;
			if ((grow.slots & core_bit(s)) != 0 && live_[s] && until <= kv::table_positions(G)) {
				extends.push_back({.slot = Slot::at(s), .length = length_of(s), .until = until});
			}
		}
		if (extends.empty()) { return; }
		auto const tables = tables_now();
		auto const needed = pool_->need(extends);
		auto const free = pool_->free_blocks();
		std::ignore = device_->take_log();
		auto const done = pool_->ensure(*device_, extends);
		auto const log = device_->take_log();
		if (!done) {
			reached_.exhausted += 1;
			expect(needed > free && done.error() == kv::Exhausted{.needed = needed, .free = free} &&
			           tables == tables_now() && pool_->free_blocks() == free && log.empty(),
			       "refused ensure reports exact exhaustion and changes nothing");
			return;
		}
		reached_.grown += 1;
		expect(needed <= free && pool_->free_blocks() == free - needed, "ensure takes exactly need() blocks");
		auto fills = Count{0};
		for (auto const& command : log) {
			core::match(
			    command,
			    [&](kv::CopyPrefix const& copy) {
				    fills += 1;
				    reached_.copies += 1;
				    expect(holders_by_index().contains(copy.source) && copy.positions == kept_by_copy(extends, copy.target),
				           "CoW copies live shared block keeping writer's held positions");
			    },
			    [&](kv::ZeroBlock const&) { fills += 1; },
			    [](auto const&) {});
		}
		expect(fills == needed, "every block ensure takes is filled once");
		auto const by_index = holders_by_index();
		auto rng = std::mt19937_64{grow.seed};
		for (auto const& extend : extends) {
			auto& tokens = *live_[extend.slot.index()];
			for (auto pos = extend.length; pos < extend.until; ++pos) { expect_exclusive(by_index, extend.slot, pos); }
			auto added = std::vector<Token>(grow.tokens);
			std::ranges::generate(added, [&] { return core::narrow<Token>(rng() % 3); });
			auto const chain = device_->write_chain(extend.slot, extend.length, added, kv_fake::chain_of(tokens));
			tokens.append_range(added);
			device_->scribble_drafts(extend.slot, tokens.size(), extend.until, chain);
			settle(extend.slot);
		}
	}

	auto apply(Truncate const& truncate) -> void {
		if (truncate.slot >= model::slots || !live_[truncate.slot]) { return; }
		live_[truncate.slot]->resize(std::min(truncate.length, live_[truncate.slot]->size()));
		pool_->trim(Slot::at(truncate.slot), live_[truncate.slot]->size() + truncate.keep);
		settle(Slot::at(truncate.slot));
	}

	auto apply(Publish const& publish) -> void {
		if (publish.slot >= model::slots || !live_[publish.slot] || live_[publish.slot]->empty()) { return; }
		auto const len = std::clamp(publish.length, Count{1}, live_[publish.slot]->size());
		auto entry = Cached{.blocks = {}, .tokens = kv_fake::subvec<Token>(*live_[publish.slot], 0, len)};
		for (auto b = Count{0}; b < model::divide_up(len, G.block_tokens); ++b) { entry.blocks.push_back(pool_->retain(Slot::at(publish.slot), b)); }
		cache_.push_back(std::move(entry));
	}

	auto apply(Evict const& evict) -> void {
		if (evict.entry >= cache_.size()) { return; }
		for (auto const block : cache_[evict.entry].blocks) { pool_->release(block); }
		cache_.erase(cache_.begin() + core::narrow<std::ptrdiff_t>(evict.entry));
	}

	auto apply(Close const& close) -> void {
		if (close.slot >= model::slots || !live_[close.slot]) { return; }
		pool_->trim(Slot::at(close.slot), 0);
		live_[close.slot].reset();
	}

	auto apply(Save const& save) -> void {
		if (save.slot >= model::slots || !live_[save.slot]) { return; }
		auto const slot = Slot::at(save.slot);
		auto const expected = saved_.size() == G.snapshot_capacity  ? std::optional{kv::SnapshotShortage::Capacity}
		                      : model_free() < G.snapshot_blocks ? std::optional{kv::SnapshotShortage::Blocks}
		                                                            : std::nullopt;
		auto const state = kv::SnapshotState::for_tokens(*live_[save.slot], model::KvFormat::Bf16, model::GdnStateFormat::Fp32);
		std::ignore = device_->take_log();
		auto const taken = pool_->save_snapshot(*device_, slot, state);
		auto const log = device_->take_log();
		if (!taken) {
			reached_.refused += 1;
			expect(expected == taken.error().shortage && log.empty(), "snapshot refused iff cap or pool full");
			return;
		}
		reached_.snapshots += 1;
		expect(!expected.has_value(), "snapshot taken whenever cap and pool allow");
		saved_.push_back({.handle = *taken, .state = device_->state(slot), .snapshot_state = state});
	}

	auto apply(Load const& load) -> void {
		if (load.snapshot >= saved_.size() || load.slot >= model::slots) { return; }
		auto const slot = Slot::at(load.slot);
		reached_.loads += 1;
		pool_->load_snapshot(*device_, saved_[load.snapshot].handle, slot);
		expect(device_->state(slot) == saved_[load.snapshot].state, "loaded snapshot restores saved state");
		if (live_[load.slot]) { settle(slot); }
	}

	auto apply(Drop const& drop) -> void {
		if (drop.snapshot >= saved_.size()) { return; }
		pool_->drop_snapshot(saved_[drop.snapshot].handle);
		saved_.erase(saved_.begin() + core::narrow<std::ptrdiff_t>(drop.snapshot));
	}

	[[nodiscard]] auto tables_now() const -> std::vector<std::vector<BlockHandle>> {
		auto tables = std::vector<std::vector<BlockHandle>>{};
		for (auto s = Count{0}; s < model::slots; ++s) { tables.push_back(kv_fake::table_of(*pool_, Slot::at(s))); }
		return tables;
	}

	[[nodiscard]] auto holders() const -> std::map<std::uint64_t, kv::References> {
		auto counts = std::map<std::uint64_t, kv::References>{};
		for (auto s = Count{0}; s < model::slots; ++s) {
			for (auto const b : kv_fake::table_of(*pool_, Slot::at(s))) { counts[b.bits].tables += 1; }
		}
		for (auto const& e : cache_) {
			for (auto const b : e.blocks) { counts[b.bits].held += 1; }
		}
		return counts;
	}

	[[nodiscard]] auto kept_by_copy(std::span<kv::Extend const> extends, BlockIndex target) const -> std::optional<Count> {
		for (auto const& extend : extends) {
			for (auto const [entry, block] : std::views::enumerate(kv_fake::table_of(*pool_, extend.slot))) {
				if (pool_->index(block) == target) { return extend.length - std::min(extend.length, core::narrow<Count>(entry) * G.block_tokens); }
			}
		}
		return std::nullopt;
	}

	[[nodiscard]] auto holders_by_index() const -> std::map<BlockIndex, Count> {
		auto counts = std::map<BlockIndex, Count>{};
		for (auto const& [bits, refs] : holders()) { counts[pool_->index(BlockHandle{bits})] += refs.tables + refs.held; }
		return counts;
	}

	[[nodiscard]] auto model_free() const -> Count { return G.pool_blocks - holders().size() - saved_.size() * G.snapshot_blocks; }

	auto expect_exclusive(std::map<BlockIndex, Count> const& by_index, Slot slot, Count position) -> void {
		auto const entry = position / G.block_tokens;
		if (entry >= pool_->table_size(slot)) { return expect(false, "slot writes past its table"); }
		auto const index = pool_->index(pool_->entry(slot, entry));
		auto const found = by_index.find(index);
		expect(device_->entry(slot, entry) == index && found != by_index.end() && found->second == 1,
		       "write hits exclusive block matching device table");
	}

	auto check() -> void {
		expect(device_->violations().empty(), "device sees only well-formed commands");
		auto indices = std::set<BlockIndex>{};
		auto held_only = Count{0};
		for (auto const& [bits, expected] : holders()) {
			auto const block = BlockHandle{bits};
			auto const refs = pool_->references(block);
			if (!refs) { return expect(false, "no table or reference names a freed block"); }
			held_only += expected.tables == 0 ? 1 : 0;
			auto const index = pool_->index(block);
			expect(*refs == expected && index < G.pool_blocks && indices.insert(index).second, "live block counts and indices match");
		}
		for (auto const& entry : saved_) {
			auto const blocks = pool_->snapshot_blocks(entry.handle);
			if (!blocks) { return expect(false, "held snapshot stays live"); }
			for (auto const index : *blocks) { expect(index < G.pool_blocks && indices.insert(index).second, "unique snapshot block"); }
			expect(device_->snapshot_matches(*pool_, entry.handle, entry.state, entry.snapshot_state), "snapshot blocks intact");
		}
		expect(pool_->free_blocks() + indices.size() == G.pool_blocks && pool_->held_only_blocks() == held_only &&
		           pool_->snapshots() == saved_.size(),
		       "blocks and pool counts match model");
		for (auto s = Count{0}; s < model::slots; ++s) {
			auto const slot = Slot::at(s);
			auto const table = kv_fake::table_of(*pool_, slot);
			if (!live_[s]) { expect(table.empty(), "closed slot holds no blocks"); continue; }
			auto distinct = std::set<std::uint64_t>{};
			for (auto const b : table) { expect(distinct.insert(b.bits).second && device_->block_is_clean_kv(pool_->index(b)), "distinct clean kv"); }
			expect(device_->table_matches(*pool_, slot) && table.size() * G.block_tokens >= live_[s]->size() &&
			           device_->reads_chain(*pool_, table, *live_[s]),
			       "slot table matches device and reads back sequence");
		}
		for (auto const& e : cache_) { expect(device_->reads_chain(*pool_, e.blocks, e.tokens), "cached prefix never mutated"); }
	}

	std::unique_ptr<kv::BasicPool<G>> pool_;
	std::unique_ptr<kv_fake::FakeDevice<G>> device_;
	std::array<std::optional<std::vector<Token>>, model::slots> live_{};
	std::vector<Cached> cache_;
	std::vector<Saved> saved_;
	std::optional<std::string> failure_;
	Reached reached_{};
};

}
