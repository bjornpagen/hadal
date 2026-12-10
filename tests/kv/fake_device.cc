// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv_fake;

import std;
import engine.kv;
import engine.model;

/**
 * The test double of the cards + pinned host-RAM DMA tier: a content-checking fake device. It applies all 7 pool
 * commands (`ZeroBlock`, `CopyPrefix`, `SetTableEntry`, `SaveSnapshot`, `LoadSnapshot`, `ParkSnapshot`,
 * `RestoreSnapshot`) to an exact model of VRAM blocks and pinned host-RAM slots, checking every KV cell and every
 * 4-state Qwen4 session snapshot component on save, load, park, and restore.
 */
namespace engine::kv_fake {

using kv::BlockIndex;
using kv::Count;
using kv::Geometry;
using kv::HostSlotIndex;
using kv::Slot;
using kv::SnapshotState;

/** Memory never written, or a snapshot's bytes read as kv: what attention must never meet. */
export struct Garbage {
	[[nodiscard]] constexpr auto operator==(Garbage const&) const -> bool = default;
};

export struct Zero {
	[[nodiscard]] constexpr auto operator==(Zero const&) const -> bool = default;
};

/** The kv of the last position of the sequence whose tokens hash to `chain`. */
export struct Kv {
	std::uint64_t chain;

	[[nodiscard]] constexpr auto operator==(Kv const&) const -> bool = default;
};

export using Cell = std::variant<Garbage, Zero, Kv>;

/** Part `part` of one 4-state Qwen4 session snapshot (`state` hash + exact 4-component `SnapshotState`). */
export struct Part {
	std::uint64_t state;
	SnapshotState snapshot_state;
	Count part;

	[[nodiscard]] constexpr auto operator==(Part const&) const -> bool = default;
};

export using Content = std::variant<std::vector<Cell>, Part>;

struct ParkedHostData {
	std::uint64_t state;
	SnapshotState snapshot_state;
	std::vector<std::vector<Cell>> kv_blocks;
};

template<class... F>
struct Overloaded : F... {
	using F::operator()...;
};

export template<Geometry G>
class FakeDevice {
public:
	FakeDevice()
	    : blocks_(G.pool_blocks, Content{std::vector<Cell>(G.block_tokens, Cell{Garbage{}})}),
	      tables_(model::slots, std::vector<std::optional<BlockIndex>>(G.table_blocks)),
	      states_(model::slots, 0),
	      loaded_states_(model::slots) {}

	auto apply(kv::Command<G> const& command) -> void {
		log_.push_back(command);
		std::visit(
		    Overloaded{
		        [&](kv::ZeroBlock const& zero) {
			        block(zero.block) = std::vector<Cell>(G.block_tokens, Cell{Zero{}});
		        },
		        [&](kv::CopyPrefix const& copy) {
			        if (!std::holds_alternative<std::vector<Cell>>(block(copy.source)) || copy.positions > G.block_tokens ||
			            copy.source == copy.target) {
				        violation(std::format("copy of block {} into {} is not a kv prefix copy", copy.source, copy.target));
				        return;
			        }
			        auto const& source = std::get<std::vector<Cell>>(block(copy.source));
			        auto cells = std::vector<Cell>(G.block_tokens, Cell{Zero{}});
			        std::ranges::copy(std::span{source}.first(copy.positions), cells.begin());
			        block(copy.target) = std::move(cells);
		        },
		        [&](kv::SetTableEntry const& set) {
			        if (set.entry >= G.table_blocks || set.block >= G.pool_blocks) {
				        violation(std::format("table entry {} names block {}", set.entry, set.block));
				        return;
			        }
			        tables_[set.slot.index()][set.entry] = set.block;
		        },
		        [&](kv::SaveSnapshot<G> const& save) {
			        if (!save.state.valid(G.block_tokens)) {
				        violation(std::format("save snapshot on slot {} carries invalid 4-state metadata", save.slot.index()));
				        return;
			        }
			        for (auto part = Count{0}; part < G.snapshot_blocks; ++part) {
				        block(save.blocks[part]) = Part{.state = states_[save.slot.index()], .snapshot_state = save.state, .part = part};
			        }
		        },
		        [&](kv::LoadSnapshot<G> const& load) {
			        auto const first = std::holds_alternative<Part>(block(load.blocks[0]))
			                               ? std::optional{std::get<Part>(block(load.blocks[0]))}
			                               : std::nullopt;
			        auto const intact = first.has_value() && first->snapshot_state == load.state &&
			                            std::ranges::all_of(std::views::iota(Count{0}, G.snapshot_blocks), [&](Count part) {
				                            return block(load.blocks[part]) ==
				                                   Content{Part{.state = first->state, .snapshot_state = load.state, .part = part}};
			                            });
			        if (!intact) {
				        violation(std::format("4-state snapshot loaded into slot {} is not intact", load.slot.index()));
				        return;
			        }
			        states_[load.slot.index()] = first->state;
			        loaded_states_[load.slot.index()] = load.state;
		        },
		        [&](kv::ParkSnapshot<G> const& park) {
			        if (!park.state.valid(G.block_tokens) || park.kv_blocks.size() != park.state.qsa.kv_blocks) {
				        violation(std::format("park snapshot to host slot {} has inconsistent block count", park.host_slot));
				        return;
			        }
			        auto const first = std::holds_alternative<Part>(block(park.state_blocks[0]))
			                               ? std::optional{std::get<Part>(block(park.state_blocks[0]))}
			                               : std::nullopt;
			        auto const intact = first.has_value() && first->snapshot_state == park.state &&
			                            std::ranges::all_of(std::views::iota(Count{0}, G.snapshot_blocks), [&](Count part) {
				                            return block(park.state_blocks[part]) ==
				                                   Content{Part{.state = first->state, .snapshot_state = park.state, .part = part}};
			                            });
			        if (!intact) {
				        violation(std::format("parked 4-state snapshot for host slot {} is not intact", park.host_slot));
				        return;
			        }
			        auto copied_kv = std::vector<std::vector<Cell>>{};
			        copied_kv.reserve(park.kv_blocks.size());
			        for (auto const kv_idx : park.kv_blocks) {
				        if (!std::holds_alternative<std::vector<Cell>>(block(kv_idx))) {
					        violation(std::format("park snapshot tried to DMA non-kv block {}", kv_idx));
					        return;
				        }
				        copied_kv.push_back(std::get<std::vector<Cell>>(block(kv_idx)));
			        }
			        host_slots_[park.host_slot] =
			            ParkedHostData{.state = first->state, .snapshot_state = park.state, .kv_blocks = std::move(copied_kv)};
		        },
		        [&](kv::RestoreSnapshot<G> const& restore) {
			        auto const found = host_slots_.find(restore.host_slot);
			        if (found == host_slots_.end()) {
				        violation(std::format("restore snapshot from empty host slot {}", restore.host_slot));
				        return;
			        }
			        auto const& parked = found->second;
			        if (parked.snapshot_state != restore.state || parked.kv_blocks.size() != restore.kv_blocks.size()) {
				        violation(std::format("restore snapshot from host slot {} metadata mismatch", restore.host_slot));
				        return;
			        }
			        for (auto i = Count{0}; i < restore.kv_blocks.size(); ++i) {
				        block(restore.kv_blocks[i]) = parked.kv_blocks[i];
			        }
			        for (auto part = Count{0}; part < G.snapshot_blocks; ++part) {
				        block(restore.state_blocks[part]) =
				            Part{.state = parked.state, .snapshot_state = restore.state, .part = part};
			        }
		        },
		    },
		    command);
	}

	/** What a kernel writing position `position` of the slot's sequence does: the device table picks the block. */
	auto write(Slot slot, Count position, Cell cell) -> void {
		auto const entry = tables_[slot.index()][position / G.block_tokens];
		if (!entry) {
			violation(std::format("slot {} writes position {} through an unset table entry", slot.index(), position));
			return;
		}
		if (!std::holds_alternative<std::vector<Cell>>(block(*entry))) {
			violation(std::format("slot {} writes kv into snapshot block {}", slot.index(), *entry));
			return;
		}
		std::get<std::vector<Cell>>(block(*entry))[position % G.block_tokens] = cell;
	}

	/** The device table entry the kernels would read; nullopt when it was never set. */
	[[nodiscard]] auto entry(Slot slot, Count entry) const -> std::optional<BlockIndex> {
		return tables_[slot.index()][entry];
	}

	[[nodiscard]] auto content(BlockIndex index) const -> Content const& {
		return blocks_[index];
	}

	[[nodiscard]] auto state(Slot slot) const -> std::uint64_t {
		return states_[slot.index()];
	}

	[[nodiscard]] auto last_loaded_state(Slot slot) const -> std::optional<SnapshotState> {
		return loaded_states_[slot.index()];
	}

	[[nodiscard]] auto host_slot_present(HostSlotIndex host_slot) const -> bool {
		return host_slots_.contains(host_slot);
	}

	/** The slot's 4-state session hash as the decode kernels would leave it; the harness names it by its sequence. */
	auto set_state(Slot slot, std::uint64_t state) -> void {
		states_[slot.index()] = state;
	}

	/** Every command applied since the last call, in order. */
	[[nodiscard]] auto take_log() -> std::vector<kv::Command<G>> {
		return std::exchange(log_, {});
	}

	[[nodiscard]] auto violations() const -> std::vector<std::string> {
		return violations_;
	}

private:
	[[nodiscard]] auto block(BlockIndex index) -> Content& {
		return blocks_.at(index);
	}

	auto violation(std::string what) -> void {
		violations_.push_back(std::move(what));
	}

	std::vector<Content> blocks_;
	std::vector<std::vector<std::optional<BlockIndex>>> tables_;
	std::vector<std::uint64_t> states_;
	std::vector<std::optional<SnapshotState>> loaded_states_;
	std::map<HostSlotIndex, ParkedHostData> host_slots_;
	std::vector<kv::Command<G>> log_;
	std::vector<std::string> violations_;
};

}
