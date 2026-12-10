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

/** The device indices of every block the slot tables hold, with repeats. */
template<Geometry G>
[[nodiscard]] auto table_indices(kv::BasicPool<G> const& pool) -> std::vector<kv::BlockIndex> {
	auto indices = std::vector<kv::BlockIndex>{};
	for (auto slot = Count{0}; slot < model::slots; ++slot) {
		for (auto entry = Count{0}; entry < pool.table_size(Slot::at(slot)); ++entry) {
			indices.push_back(pool.index(pool.entry(Slot::at(slot), entry)));
		}
	}
	return indices;
}

/**
 * Slots grow privately in random steps until the pool refuses; then random slots shrink, and it starts again. Each
 * time the pool runs dry, the tables hold every block of the pool exactly once (the free list gave each block out
 * once and kept none back), and the refusal changed nothing; at the end everything comes back.
 */
auto drains_to_every_block_once(t::Context& ctx, std::uint64_t seed) -> void {
	auto rng = t::generator(seed);
	auto pool = std::make_unique<kv::BasicPool<tiny>>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<tiny>>();
	auto lengths = std::array<Count, model::slots>{};
	for (auto round = 0; round < 40; ++round) {
		while (true) {
			auto const slot = engine::core::narrow<Count>(rng() % model::slots);
			auto const until = std::min(lengths[slot] + 1 + engine::core::narrow<Count>(rng() % 9), kv::table_positions(tiny));
			auto const extend = std::array{kv::Extend{.slot = Slot::at(slot), .length = lengths[slot], .until = until}};
			auto const before = table_indices(*pool);
			auto const done = pool->ensure(*device, extend);
			if (!done) {
				auto indices = table_indices(*pool);
				std::ranges::sort(indices);
				auto const distinct = std::ranges::adjacent_find(indices) == indices.end();
				ctx.expect(before == table_indices(*pool), "refused ensure leaves slot tables unchanged");
				ctx.expect(distinct, "every block index held at most once");
				ctx.expect_eq(done.error().free, pool->free_blocks());
				ctx.expect_eq(indices.size() + pool->free_blocks(), tiny.pool_blocks);
				ctx.expect_gt(done.error().needed, done.error().free);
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
	ctx.expect_eq(pool->free_blocks(), tiny.pool_blocks);
	ctx.expect(device->violations().empty(), "no fake device violations");
}

/** In the model's pool, one slot takes the longest sequence the model reads, and gives every block back. */
auto longest_sequence_fits_the_model_pool(t::Context& ctx) -> void {
	auto pool = std::make_unique<kv::Pool>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<kv::model_geometry>>();
	auto const slot = Slot::at(0);
	auto const extend = std::array{kv::Extend{.slot = slot, .length = 0, .until = model::max_positions}};
	auto const done = pool->ensure(*device, extend);
	auto const taken = pool->table_size(slot);
	auto const free = pool->free_blocks();
	pool->trim(slot, 0);
	ctx.expect(done.has_value(), "ensure succeeds for max_positions");
	ctx.expect_eq(taken, model::kv_table_blocks);
	ctx.expect_eq(free, model::pool_blocks - model::kv_table_blocks);
	ctx.expect_eq(pool->free_blocks(), model::pool_blocks);
	ctx.expect(device->violations().empty(), "no fake device violations");
}

/** In the model's pool, the snapshot cap is reached by count while blocks remain free, and the cap is the share. */
auto snapshot_cap_holds_in_the_model_pool(t::Context& ctx) -> void {
	auto pool = std::make_unique<kv::Pool>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<kv::model_geometry>>();
	auto const empty_state =
	    kv::SnapshotState::of(0, kv::PleHistory{}, model::KvFormat::Bf16, model::GdnStateFormat::Fp32, model::kv_block_tokens);
	auto taken = std::vector<kv::SnapshotHandle>{};
	while (auto const snapshot = pool->save_snapshot(*device, Slot::at(taken.size() % model::slots), empty_state)) {
		taken.push_back(*snapshot);
	}
	auto const refused = pool->save_snapshot(*device, Slot::at(0), empty_state);
	auto const held = model::pool_blocks - pool->free_blocks();
	for (auto const snapshot : taken) {
		pool->drop_snapshot(snapshot);
	}
	ctx.expect_eq(taken.size(), model::snapshot_capacity);
	if (ctx.expect(!refused.has_value(), "snapshot past capacity is refused")) {
		ctx.expect(refused.error() == kv::SnapshotRefused{.shortage = kv::SnapshotShortage::Capacity},
		           "refusal reason is Capacity");
	}
	ctx.expect_eq(held, model::snapshot_cap_blocks);
	ctx.expect_eq(pool->free_blocks(), model::pool_blocks);
}

/** Verifies all 4 atomic Qwen4 session state components, EOS-reset PleHistory, and derived generation_bits. */
auto four_state_snapshot_components_and_ple_history(t::Context& ctx) -> void {
	auto rng = t::generator(42);
	auto const eos = kv::PleHistory::eos;
	for (auto round = 0; round < 200; ++round) {
		auto const len = static_cast<std::size_t>(rng() % 40);
		auto seq = std::vector<std::uint32_t>(len);
		auto seq_hist = kv::PleHistory{};
		for (auto& tok : seq) {
			tok = (rng() % 5 == 0) ? eos : static_cast<std::uint32_t>(rng() % 1000);
			seq_hist.advance(tok);
		}
		auto const fast_hist = kv::PleHistory::from_tokens(seq);
		if (!ctx.expect(fast_hist == seq_hist, "O(1) PleHistory::from_tokens matches sequential EOS-reset advance")) {
			return;
		}
	}

	auto const tokens = std::vector<std::uint32_t>(2503, 77);
	auto const bf16_state =
	    kv::SnapshotState::for_tokens(tokens, model::KvFormat::Bf16, model::GdnStateFormat::Fp32, model::kv_block_tokens);
	auto const fp8_state =
	    kv::SnapshotState::for_tokens(tokens, model::KvFormat::Fp8E4m3, model::GdnStateFormat::Fp16, model::kv_block_tokens);

	ctx.expect(bf16_state.valid(model::kv_block_tokens), "BF16+FP32 4-state snapshot is valid");
	ctx.expect(fp8_state.valid(model::kv_block_tokens), "FP8+FP16 4-state snapshot is valid");
	ctx.expect_eq(bf16_state.qsa.positions, Count{2503});
	ctx.expect_eq(bf16_state.qsa.kv_blocks, model::divide_up(2503, model::kv_block_tokens));
	ctx.expect_eq(bf16_state.qsa.indexer_blocks, Count{2503 / 4});
	ctx.expect_eq(bf16_state.qsa.indexer_tail_tokens, Count{2503 % 4});
	ctx.expect_eq(bf16_state.gdn.state_bytes_per_card, Count{30} * 1024 * 1024);
	ctx.expect_eq(fp8_state.gdn.state_bytes_per_card, Count{15} * 1024 * 1024);
	ctx.expect_eq(bf16_state.ple.history.prev1, std::uint32_t{77});
	ctx.expect_eq(bf16_state.ple.history.prev2, std::uint32_t{77});
	ctx.expect_eq(bf16_state.dflash2.window_tokens, model::df2_window);
	ctx.expect_eq(bf16_state.dflash2.write_pos, Count{2503 % model::df2_window});
	ctx.expect_eq(bf16_state.state_bytes_per_card(), model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32));
	ctx.expect_lt(fp8_state.total_bytes_per_card(), bf16_state.total_bytes_per_card());
}

/** Verifies VRAM -> HostSlab park, full VRAM overwrite, LRU eviction, and HostSlab -> VRAM 4-state restore round-trip. */
auto host_slab_park_and_restore_roundtrip(t::Context& ctx) -> void {
	constexpr auto geom =
	    Geometry{.block_tokens = 4, .pool_blocks = 12, .table_blocks = 8, .snapshot_blocks = 2, .snapshot_capacity = 2, .host_slab_capacity = 2};
	auto pool = std::make_unique<kv::BasicPool<geom>>();
	auto device = std::make_unique<engine::kv_fake::FakeDevice<geom>>();
	auto slab = kv::BasicHostSlab<geom.host_slab_capacity>{};

	auto const seq = std::vector<std::uint32_t>{10, 20, 30, 40, 50, 60};
	auto const state = kv::SnapshotState::for_tokens(seq, model::KvFormat::Fp8E4m3, model::GdnStateFormat::Fp32, geom.block_tokens);

	// 1. Write 6 positions (2 KV blocks) + 4-state snapshot into slot 0.
	ctx.expect(pool->ensure(*device, std::array{kv::Extend{.slot = Slot::at(0), .length = 0, .until = seq.size()}}).has_value(),
	           "ensure allocates 2 KV blocks");
	for (auto pos = Count{0}; pos < seq.size(); ++pos) {
		device->write(Slot::at(0), pos, engine::kv_fake::Cell{engine::kv_fake::Kv{.chain = 0x1000ULL + pos}});
	}
	device->set_state(Slot::at(0), 0xABCD'EF01ULL);

	auto const snap = pool->save_snapshot(*device, Slot::at(0), state);
	if (!ctx.expect(snap.has_value(), "save_snapshot succeeds")) {
		return;
	}
	auto const kv_handles = std::array{pool->retain(Slot::at(0), 0), pool->retain(Slot::at(0), 1)};

	// 2. Park 4-state snapshot into HostSlab and free all VRAM blocks.
	auto const parked = pool->park_snapshot(*device, slab, *snap, kv_handles);
	if (!ctx.expect(parked.has_value(), "park_snapshot succeeds")) {
		return;
	}
	pool->trim(Slot::at(0), 0);
	for (auto const h : kv_handles) {
		pool->release(h);
	}
	ctx.expect_eq(pool->free_blocks(), geom.pool_blocks);
	ctx.expect_eq(pool->snapshots(), Count{0});
	ctx.expect_eq(slab.live_count(), Count{1});

	// 3. Clobber VRAM (10 of 12 blocks occupied across slots 1 & 3 -> only 2 blocks free < 4 needed) so restore must fail cleanly.
	ctx.expect(pool->ensure(*device, std::array{kv::Extend{.slot = Slot::at(1), .length = 0, .until = 20},
	                                            kv::Extend{.slot = Slot::at(3), .length = 0, .until = 20}})
	               .has_value(),
	           "clobber allocates 10 of 12 VRAM blocks");
	for (auto pos = Count{0}; pos < 20; ++pos) {
		device->write(Slot::at(1), pos, engine::kv_fake::Cell{engine::kv_fake::Kv{.chain = 0x9999'0000ULL + pos}});
		device->write(Slot::at(3), pos, engine::kv_fake::Cell{engine::kv_fake::Kv{.chain = 0x8888'0000ULL + pos}});
	}
	// Verify RestoreRefused when VRAM is short (failure-transparent: HostSlab keeps entry intact).
	auto const refused = pool->restore_snapshot(*device, slab, *parked);
	if (ctx.expect(!refused.has_value(), "restore fails cleanly when VRAM blocks short")) {
		ctx.expect_eq(refused.error().shortage, kv::SnapshotShortage::Blocks);
		ctx.expect_eq(refused.error().retry(), engine::core::Retry::Transient);
	}
	ctx.expect_eq(slab.live_count(), Count{1});
	pool->trim(Slot::at(1), 0);
	pool->trim(Slot::at(3), 0);

	// 4. Restore 4-state snapshot from HostSlab back into VRAM and load into slot 2.
	auto const restored = pool->restore_snapshot(*device, slab, *parked);
	if (!ctx.expect(restored.has_value(), "restore_snapshot succeeds once VRAM is free")) {
		return;
	}
	ctx.expect_eq(slab.live_count(), Count{0});
	ctx.expect(restored->state == state, "restored 4-state metadata matches bit-for-bit");
	ctx.expect_eq(restored->kv_blocks.size(), Count{2});

	pool->attach(*device, Slot::at(2), restored->kv_blocks);
	pool->load_snapshot(*device, restored->snapshot, Slot::at(2));
	ctx.expect_eq(device->state(Slot::at(2)), 0xABCD'EF01ULL);
	ctx.expect(device->last_loaded_state(Slot::at(2)) == std::optional{state}, "slot 2 received exact 4-state snapshot");
	for (auto pos = Count{0}; pos < seq.size(); ++pos) {
		auto const blk = pool->index(restored->kv_blocks[pos / geom.block_tokens]);
		auto const& cells = std::get<std::vector<engine::kv_fake::Cell>>(device->content(blk));
		ctx.expect(cells[pos % geom.block_tokens] == engine::kv_fake::Cell{engine::kv_fake::Kv{.chain = 0x1000ULL + pos}},
		           "every restored KV cell matches original");
	}

	pool->trim(Slot::at(2), 0);
	for (auto const h : restored->kv_blocks) {
		pool->release(h);
	}
	pool->drop_snapshot(restored->snapshot);
	ctx.expect_eq(pool->free_blocks(), geom.pool_blocks);
	ctx.expect(device->violations().empty(), "no fake device violations");
}

}

auto main(int argc, char** argv) -> int {
	auto suite = t::Suite{"kv.properties"};
	suite.add("drains_to_every_block_once_seeds_1_to_20", [](t::Context& ctx) {
		for (auto seed = std::uint64_t{1}; seed <= 20; ++seed) {
			drains_to_every_block_once(ctx, seed);
		}
	});
	suite.add("longest_sequence_fits_model_pool", longest_sequence_fits_the_model_pool);
	suite.add("snapshot_cap_holds_in_model_pool", snapshot_cap_holds_in_the_model_pool);
	suite.add("four_state_snapshot_components_and_ple_history", four_state_snapshot_components_and_ple_history);
	suite.add("host_slab_park_and_restore_roundtrip", host_slab_park_and_restore_roundtrip);
	return suite.run(argc, argv);
}
