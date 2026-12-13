// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv_fake;

import std;
import engine.core;
import engine.kv;
import engine.model;

/** Content-checking fake device + shared chain-hash oracle helpers for kv, prefix, and scheduler test worlds. */
namespace engine::kv_fake {

using kv::BlockHandle;
using kv::BlockIndex;
using kv::Count;
using kv::Geometry;
using kv::HostSlotIndex;
using kv::Slot;
using kv::SnapshotState;

export using Token = std::uint32_t;
export inline constexpr std::uint64_t empty_chain = 1469598103934665603ULL;
export inline constexpr std::uint64_t draft_mark = 0x9e37'79b9'7f4a'7c15ULL;

export [[nodiscard]] constexpr auto chain_step(std::uint64_t chain, Token token) -> std::uint64_t {
	return (chain ^ (std::uint64_t{token} + 7)) * 1099511628211ULL;
}

export [[nodiscard]] auto chain_of(std::span<Token const> tokens) -> std::uint64_t {
	return std::ranges::fold_left(tokens, empty_chain, chain_step);
}

export [[nodiscard]] auto weighted_pick(std::mt19937_64& rng, std::span<Count const> weights) -> Count {
	auto const total = std::ranges::fold_left(weights, Count{0}, std::plus{});
	auto pick = total == 0 ? Count{0} : core::narrow<Count>(rng() % total);
	auto kind = Count{0};
	while (pick >= weights[kind]) { pick -= weights[kind++]; }
	return kind;
}

export template<class T>
[[nodiscard]] auto subvec(std::span<T const> s, Count from, Count len) -> std::vector<T> {
	auto const part = s.subspan(from, len);
	return {part.begin(), part.end()};
}

export template<Geometry G>
[[nodiscard]] auto table_of(kv::BasicPool<G> const& pool, Slot slot) -> std::vector<BlockHandle> {
	auto table = std::vector<BlockHandle>{};
	table.reserve(pool.table_size(slot));
	for (auto i = Count{0}; i < pool.table_size(slot); ++i) { table.push_back(pool.entry(slot, i)); }
	return table;
}

export struct Garbage { [[nodiscard]] constexpr auto operator==(Garbage const&) const -> bool = default; };
export struct Kv { std::uint64_t chain; [[nodiscard]] constexpr auto operator==(Kv const&) const -> bool = default; };
export using Cell = std::variant<Garbage, Kv>;

export struct Part {
	std::uint64_t state;
	SnapshotState snapshot_state;
	Count part;
	[[nodiscard]] constexpr auto operator==(Part const&) const -> bool = default;
};
export using Content = std::variant<std::vector<Cell>, Part>;

struct ParkedHostData { std::uint64_t state; SnapshotState snapshot_state; std::vector<std::vector<Cell>> kv_blocks; };

export template<Geometry G>
class FakeDevice {
public:
	FakeDevice()
	    : blocks_(G.pool_blocks, Content{std::vector<Cell>(G.block_tokens, Cell{Garbage{}})}),
	      tables_(model::slots, std::vector<std::optional<BlockIndex>>(G.table_blocks)),
	      states_(model::slots, 0), loaded_states_(model::slots) {}

	auto apply(kv::Command const& command) -> void {
		log_.push_back(command);
		core::match(
		    command,
		    [&](kv::CopyPrefix const& copy) {
			    auto const source = core::alternative<std::vector<Cell>>(block(copy.source));
			    if (!source || copy.positions > G.block_tokens || copy.source == copy.target) {
				    return violation(std::format("copy of block {} into {} is not a kv prefix copy", copy.source, copy.target));
			    }
			    auto cells = std::vector<Cell>(G.block_tokens, Cell{Garbage{}});
			    std::ranges::copy(std::span{*source}.first(copy.positions), cells.begin());
			    block(copy.target) = std::move(cells);
		    },
		    [&](kv::SetTableRows const& set) {
			    auto row = set.first;
			    for (auto const id : set.blocks) {
				    if (row >= G.table_blocks || id >= G.pool_blocks) { return violation(std::format("table entry {} names block {}", row, id)); }
				    // A recycled snapshot part becomes an unwritten page on publication.
				    if (std::holds_alternative<Part>(block(id))) { block(id) = std::vector<Cell>(G.block_tokens, Cell{Garbage{}}); }
				    tables_[set.slot.index()][row++] = id;
			    }
		    },
		    [&](kv::SaveSnapshot const& save) {
			    if (save.state_blocks.size() != G.snapshot_blocks) {
				    return violation(std::format("save snapshot on slot {} wrong state block count", save.slot.index()));
			    }
			    for (auto part = Count{0}; part < G.snapshot_blocks; ++part) {
				    block(save.state_blocks[part]) = Part{.state = states_[save.slot.index()], .snapshot_state = save.state, .part = part};
			    }
		    },
		    [&](kv::LoadSnapshot const& load) {
			    auto const state_hash = snapshot_intact(load.state_blocks, load.state);
			    if (!state_hash) { return violation(std::format("4-state snapshot loaded into slot {} not intact", load.slot.index())); }
			    states_[load.slot.index()] = *state_hash;
			    loaded_states_[load.slot.index()] = load.state;
		    },
		    [&](kv::ParkSnapshot const& park) {
			    auto const state_hash = core::match(park.source,
			        [&](Slot slot) { return std::optional{states_[slot.index()]}; },
			        [&](std::vector<BlockIndex> const& parts) { return snapshot_intact(parts, park.state); });
			    if (park.kv_blocks.size() != park.state.kv_blocks(G.block_tokens) || !state_hash) {
				    return violation(std::format("park snapshot to host slot {} invalid or not intact", park.host_slot));
			    }
			    auto copied_kv = std::vector<std::vector<Cell>>{};
			    copied_kv.reserve(park.kv_blocks.size());
			    for (auto const kv_idx : park.kv_blocks) {
				    auto const cells = core::alternative<std::vector<Cell>>(block(kv_idx));
				    if (!cells) { return violation(std::format("park snapshot tried to DMA non-kv block {}", kv_idx)); }
				    copied_kv.push_back(*cells);
			    }
			    host_slots_[park.host_slot] = {.state = *state_hash, .snapshot_state = park.state, .kv_blocks = std::move(copied_kv)};
		    },
		    [&](kv::RestoreSnapshot const& restore) {
			    auto const found = host_slots_.find(restore.host_slot);
			    if (found == host_slots_.end() ||
			        found->second.snapshot_state != restore.state || found->second.kv_blocks.size() != restore.kv_blocks.size()) {
				    return violation(std::format("restore snapshot from host slot {} invalid or mismatched", restore.host_slot));
			    }
			    for (auto i = Count{0}; i < restore.kv_blocks.size(); ++i) { block(restore.kv_blocks[i]) = found->second.kv_blocks[i]; }
			    states_[restore.slot.index()] = found->second.state;
			    loaded_states_[restore.slot.index()] = restore.state;
		    });
	}

	auto write(Slot slot, Count position, Cell cell) -> void {
		auto const entry = tables_[slot.index()][position / G.block_tokens];
		if (!entry) { return violation(std::format("slot {} writes pos {} via unset table entry", slot.index(), position)); }
		auto cells = core::alternative<std::vector<Cell>>(block(*entry));
		if (!cells) { return violation(std::format("slot {} writes kv into snapshot block {}", slot.index(), *entry)); }
		(*cells)[position % G.block_tokens] = cell;
	}

	auto write_chain(Slot slot, Count from, std::span<Token const> tokens, std::uint64_t chain) -> std::uint64_t {
		for (auto const [offset, token] : std::views::enumerate(tokens)) {
			chain = chain_step(chain, token);
			write(slot, from + core::narrow<Count>(offset), Cell{Kv{.chain = chain}});
		}
		return chain;
	}

	auto scribble_drafts(Slot slot, Count from, Count until, std::uint64_t chain) -> void {
		for (auto pos = from; pos < until; ++pos) { write(slot, pos, Cell{Kv{.chain = chain ^ draft_mark}}); }
	}

	[[nodiscard]] auto reads_back(BlockIndex index, Count offset, std::uint64_t chain) const -> bool {
		auto const cells = core::alternative<std::vector<Cell>>(blocks_[index]);
		return cells.has_value() && (*cells)[offset] == Cell{Kv{.chain = chain}};
	}

	[[nodiscard]] auto reads_chain(kv::BasicPool<G> const& pool, std::span<BlockHandle const> blocks, std::span<Token const> tokens) const -> bool {
		auto chain = empty_chain;
		for (auto pos = Count{0}; pos < tokens.size() && pos < blocks.size() * G.block_tokens; ++pos) {
			chain = chain_step(chain, tokens[pos]);
			if (!reads_back(pool.index(blocks[pos / G.block_tokens]), pos % G.block_tokens, chain)) { return false; }
		}
		return true;
	}

	[[nodiscard]] auto table_matches(kv::BasicPool<G> const& pool, Slot slot) const -> bool {
		for (auto i = Count{0}; i < pool.table_size(slot); ++i) {
			if (tables_[slot.index()][i] != pool.index(pool.entry(slot, i))) { return false; }
		}
		return true;
	}

	[[nodiscard]] auto block_is_clean_kv(BlockIndex index) const -> bool {
		auto const cells = core::alternative<std::vector<Cell>>(blocks_[index]);
		return cells.has_value() && std::ranges::none_of(*cells, [](Cell const& c) { return std::holds_alternative<Garbage>(c); });
	}

	[[nodiscard]] auto snapshot_intact(std::span<BlockIndex const> blocks, SnapshotState const& state) const -> std::optional<std::uint64_t> {
		if (blocks.size() != G.snapshot_blocks) { return std::nullopt; }
		auto const first = core::alternative<Part>(blocks_[blocks[0]]);
		if (!first || first->snapshot_state != state) { return std::nullopt; }
		auto const ok = std::ranges::all_of(std::views::iota(Count{0}, G.snapshot_blocks), [&](Count part) {
			return blocks_[blocks[part]] == Content{Part{.state = first->state, .snapshot_state = state, .part = part}};
		});
		return ok ? std::optional{first->state} : std::nullopt;
	}

	[[nodiscard]] auto snapshot_matches(kv::BasicPool<G> const& pool, kv::SnapshotHandle snapshot, std::uint64_t expected_hash,
	                                    SnapshotState const& expected_state) const -> bool {
		auto const parts = pool.snapshot_blocks(snapshot);
		return parts && pool.snapshot_state(snapshot) == std::optional{expected_state} &&
		       snapshot_intact(*parts, expected_state) == std::optional{expected_hash};
	}

	[[nodiscard]] auto entry(Slot slot, Count idx) const -> std::optional<BlockIndex> { return tables_[slot.index()][idx]; }
	[[nodiscard]] auto content(BlockIndex index) const -> Content const& { return blocks_[index]; }
	[[nodiscard]] auto state(Slot slot) const -> std::uint64_t { return states_[slot.index()]; }
	[[nodiscard]] auto last_loaded_state(Slot slot) const -> std::optional<SnapshotState> { return loaded_states_[slot.index()]; }
	[[nodiscard]] auto host_slot_present(HostSlotIndex host_slot) const -> bool { return host_slots_.contains(host_slot); }
	auto set_state(Slot slot, std::uint64_t hash) -> void { states_[slot.index()] = hash; }
	[[nodiscard]] auto take_log() -> std::vector<kv::Command> { return std::exchange(log_, {}); }
	[[nodiscard]] auto violations() const -> std::vector<std::string> { return violations_; }

private:
	[[nodiscard]] auto block(BlockIndex index) -> Content& { return blocks_.at(index); }
	auto violation(std::string what) -> void { violations_.push_back(std::move(what)); }

	std::vector<Content> blocks_;
	std::vector<std::vector<std::optional<BlockIndex>>> tables_;
	std::vector<std::uint64_t> states_;
	std::vector<std::optional<SnapshotState>> loaded_states_;
	std::map<HostSlotIndex, ParkedHostData> host_slots_;
	std::vector<kv::Command> log_;
	std::vector<std::string> violations_;
};

}
