// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.kv;
import engine.kv_fake;
import engine.model;
import engine.testing;

namespace {

namespace kv = engine::kv;
namespace model = engine::model;
namespace t = engine::testing;

using kv::Count;
using kv::Geometry;
using kv::Slot;

constexpr auto tiny = Geometry{.block_tokens = 4, .pool_blocks = 40, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 5};

constexpr auto sample_bf16 = kv::SnapshotState{
    .positions = 2503, .ple_history = {.prev1 = 77, .prev2 = 77}, .kv_format = model::KvFormat::Bf16, .gdn_format = model::GdnStateFormat::Fp32};
static_assert(sample_bf16.kv_blocks(model::kv_block_tokens) == model::divide_up(2503, model::kv_block_tokens));
static_assert(sample_bf16.indexer_blocks() == 2503 / 4 && sample_bf16.indexer_tail_tokens() == 2503 % 4);
static_assert(sample_bf16.dflash2_window_tokens() == model::df2_window && sample_bf16.dflash2_write_pos() == 2503 % model::df2_window);
static_assert(sample_bf16.state_bytes_per_card() == model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32));

template<Geometry G>
[[nodiscard]] auto table_indices(kv::BasicPool<G> const& pool) -> std::vector<kv::BlockIndex> {
	auto indices = std::vector<kv::BlockIndex>{};
	for (auto slot = Count{0}; slot < model::slots; ++slot) {
		for (auto const h : engine::kv_fake::table_of(pool, Slot::at(slot))) {
			indices.push_back(pool.index(h));
		}
	}
	return indices;
}

auto drains_to_every_block_once(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto pool = std::make_unique<kv::BasicPool<tiny>>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<tiny>>();
	auto lengths = std::array<Count, model::slots>{};
	for (auto round = 0; round < 40; ++round) {
		while (true) {
			auto const slot = engine::core::narrow<Count>(rng() % model::slots);
			auto const until = std::min(lengths[slot] + 1 + engine::core::narrow<Count>(rng() % 9), kv::table_positions(tiny));
			auto const before = table_indices(*pool);
			auto const done = pool->ensure(*device, std::array{kv::Extend{.slot = Slot::at(slot), .length = lengths[slot], .until = until}});
			if (!done) {
				auto indices = table_indices(*pool);
				std::ranges::sort(indices);
				ctx.expect(before == table_indices(*pool) && std::ranges::adjacent_find(indices) == indices.end() &&
				               done.error().free == pool->free_blocks() && indices.size() + pool->free_blocks() == tiny.pool_blocks &&
				               done.error().needed > done.error().free,
				           "refused ensure is transparent and accounts for every block once");
				break;
			}
			lengths[slot] = until;
		}
		for (auto slot = Count{0}; slot < model::slots; ++slot) {
			if (rng() % 2 == 0) {
				lengths[slot] = lengths[slot] == 0 ? 0 : engine::core::narrow<Count>(rng() % lengths[slot]);
				pool->trim(Slot::at(slot), lengths[slot]);
			}
		}
	}
	for (auto slot = Count{0}; slot < model::slots; ++slot) {
		pool->trim(Slot::at(slot), 0);
	}
	ctx.expect(pool->free_blocks() == tiny.pool_blocks && device->violations().empty(), "pool returns empty cleanly");
}

auto longest_sequence_fits_model_pool(t::Context& ctx) -> void {
	auto pool = std::make_unique<kv::Pool>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<kv::model_geometry>>();
	auto const slot = Slot::at(0);
	auto const done = pool->ensure(*device, std::array{kv::Extend{.slot = slot, .length = 0, .until = model::max_positions}});
	auto const taken = pool->table_size(slot);
	auto const free = pool->free_blocks();
	pool->trim(slot, 0);
	ctx.expect(done.has_value() && taken == model::kv_table_blocks && free == model::pool_blocks - model::kv_table_blocks &&
	               pool->free_blocks() == model::pool_blocks && device->violations().empty(),
	           "1M context fits and returns cleanly");
}

auto snapshot_cap_holds_in_model_pool(t::Context& ctx) -> void {
	auto pool = std::make_unique<kv::Pool>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<kv::model_geometry>>();
	auto const empty_state = kv::SnapshotState{
	    .positions = 0, .ple_history = {}, .kv_format = model::KvFormat::Bf16, .gdn_format = model::GdnStateFormat::Fp32};
	auto taken = std::vector<kv::SnapshotHandle>{};
	while (auto const s = pool->save_snapshot(*device, Slot::at(taken.size() % model::slots), empty_state)) {
		taken.push_back(*s);
	}
	auto const refused = pool->save_snapshot(*device, Slot::at(0), empty_state);
	auto const held = model::pool_blocks - pool->free_blocks();
	for (auto const s : taken) { pool->drop_snapshot(s); }
	ctx.expect(taken.size() == model::snapshot_capacity && !refused &&
	               refused.error() == kv::SnapshotRefused{.shortage = kv::SnapshotShortage::Capacity} &&
	               held == model::snapshot_cap_blocks && pool->free_blocks() == model::pool_blocks,
	           "snapshot cap holds and returns cleanly");
}

auto four_state_snapshot_components_and_ple_history(t::Context& ctx) -> void {
	auto rng = t::generator(42);
	auto const eos = kv::PleHistory::eos;
	for (auto round = 0; round < 200; ++round) {
		auto seq = std::vector<std::uint32_t>(static_cast<std::size_t>(rng() % 40));
		auto seq_hist = kv::PleHistory{};
		for (auto& tok : seq) {
			tok = (rng() % 5 == 0) ? eos : static_cast<std::uint32_t>(rng() % 1000);
			seq_hist.advance(tok);
		}
		if (!ctx.expect(kv::PleHistory::from_tokens(seq) == seq_hist, "O(1) PleHistory::from_tokens matches advance")) {
			return;
		}
	}
	auto const tokens = std::vector<std::uint32_t>(2503, 77);
	auto const bf16 = kv::SnapshotState::for_tokens(tokens, model::KvFormat::Bf16, model::GdnStateFormat::Fp32);
	auto const fp8 = kv::SnapshotState::for_tokens(tokens, model::KvFormat::Fp8E4m3, model::GdnStateFormat::Fp16);
	ctx.expect(bf16 == sample_bf16 && bf16.gdn_state_bytes_per_card() == Count{30} * 1024 * 1024 &&
	               fp8.gdn_state_bytes_per_card() == Count{15} * 1024 * 1024 &&
	               bf16.gdn_conv_bytes_per_card() == model::gdn_conv_bytes_per_slot() &&
	               bf16.ple_conv_bytes_per_card() == model::ple_conv_bytes_per_slot() &&
	               bf16.dflash2_bytes_per_card() == model::df2_ring_bytes_per_slot() &&
	               fp8.total_bytes_per_card() < bf16.total_bytes_per_card(),
	           "4-state snapshot derived metrics match model constants");
}

auto host_slab_park_and_restore_roundtrip(t::Context& ctx) -> void {
	constexpr auto geom =
	    Geometry{.block_tokens = 4, .pool_blocks = 12, .table_blocks = 8, .snapshot_blocks = 2, .snapshot_capacity = 2, .host_slab_capacity = 2};
	auto pool = std::make_unique<kv::BasicPool<geom>>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<geom>>();
	auto slab = kv::BasicHostSlab<geom.host_slab_capacity>{};
	auto const seq = std::vector<std::uint32_t>{10, 20, 30, 40, 50, 60};
	auto const state = kv::SnapshotState::for_tokens(seq, model::KvFormat::Fp8E4m3, model::GdnStateFormat::Fp32);

	ctx.expect(pool->ensure(*device, std::array{kv::Extend{.slot = Slot::at(0), .length = 0, .until = seq.size()}}).has_value(),
	           "ensure allocates 2 KV blocks");
	auto const chain = device->write_chain(Slot::at(0), 0, seq, engine::kv_fake::empty_chain);
	device->set_state(Slot::at(0), chain);
	auto const snap = pool->save_snapshot(*device, Slot::at(0), state);
	if (!ctx.expect(snap.has_value(), "save_snapshot succeeds")) { return; }
	auto const kv_handles = std::array{pool->retain(Slot::at(0), 0), pool->retain(Slot::at(0), 1)};
	auto const parked = pool->park_snapshot(*device, slab, *snap, kv_handles);
	if (!ctx.expect(parked.has_value(), "park_snapshot succeeds")) { return; }
	pool->trim(Slot::at(0), 0);
	for (auto const h : kv_handles) { pool->release(h); }
	ctx.expect(pool->free_blocks() == geom.pool_blocks && pool->snapshots() == 0 && slab.live_count() == 1, "parked cleanly");

	ctx.expect(pool->ensure(*device, std::array{kv::Extend{.slot = Slot::at(1), .length = 0, .until = 20},
	                                            kv::Extend{.slot = Slot::at(3), .length = 0, .until = 20}})
	               .has_value(),
	           "clobber allocates 10 of 12 VRAM blocks");
	device->scribble_drafts(Slot::at(1), 0, 20, 0x9999ULL);
	device->scribble_drafts(Slot::at(3), 0, 20, 0x8888ULL);
	auto const refused = pool->restore_snapshot(*device, slab, *parked);
	ctx.expect(!refused && refused.error().shortage == kv::SnapshotShortage::Blocks &&
	               refused.error().retry() == engine::core::Retry::Transient && slab.live_count() == 1,
	           "restore fails transparently when VRAM short");
	pool->trim(Slot::at(1), 0);
	pool->trim(Slot::at(3), 0);

	auto const restored = pool->restore_snapshot(*device, slab, *parked);
	if (!ctx.expect(restored.has_value(), "restore_snapshot succeeds once VRAM is free")) { return; }
	pool->attach(*device, Slot::at(2), restored->kv_blocks);
	pool->load_snapshot(*device, restored->snapshot, Slot::at(2));
	ctx.expect(slab.live_count() == 0 && restored->state == state && restored->kv_blocks.size() == 2 &&
	               device->state(Slot::at(2)) == chain && device->last_loaded_state(Slot::at(2)) == std::optional{state} &&
	               device->reads_chain(*pool, restored->kv_blocks, seq),
	           "restored 4-state snapshot and KV blocks match bit-for-bit");
	pool->trim(Slot::at(2), 0);
	for (auto const h : restored->kv_blocks) { pool->release(h); }
	pool->drop_snapshot(restored->snapshot);
	ctx.expect(pool->free_blocks() == geom.pool_blocks && device->violations().empty(), "pool returns empty cleanly");
}

}

auto main(int argc, char** argv) -> int {
	auto suite = t::Suite{"kv.properties"};
	suite.add("drains_to_every_block_once_seeds_1_to_20", [](t::Context& ctx) {
		for (auto seed = std::uint64_t{1}; seed <= 20; ++seed) { drains_to_every_block_once(ctx, seed); }
	});
	suite.add("longest_sequence_fits_model_pool", longest_sequence_fits_model_pool);
	suite.add("snapshot_cap_holds_in_model_pool", snapshot_cap_holds_in_model_pool);
	suite.add("four_state_snapshot_components_and_ple_history", four_state_snapshot_components_and_ple_history);
	suite.add("host_slab_park_and_restore_roundtrip", host_slab_park_and_restore_roundtrip);
	return suite.run(argc, argv);
}
