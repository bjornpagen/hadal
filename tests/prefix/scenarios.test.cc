// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.kv;
import engine.model;
import engine.prefix;
import engine.prefix_world;
import engine.testing;

namespace {

namespace kv = engine::kv;
namespace model = engine::model;
namespace prefix = engine::prefix;
namespace t = engine::testing;

using engine::prefix_world::OpenMode;
using engine::prefix_world::Progress;
using engine::prefix_world::World;
using kv::Count;
using kv::Geometry;
using kv::Slot;
using prefix::Point;
using prefix::PointKind;
using prefix::Token;

constexpr auto tiny = Geometry{.block_tokens = 4, .pool_blocks = 40, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 5};
constexpr auto churn = Geometry{.block_tokens = 4, .pool_blocks = 64, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 8};
constexpr auto capped = Geometry{.block_tokens = 4, .pool_blocks = 40, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 2};
constexpr auto roomy = Geometry{.block_tokens = 4, .pool_blocks = 80, .table_blocks = 32, .snapshot_blocks = 2, .snapshot_capacity = 16};
constexpr auto no_points = std::span<Point const>{};

[[nodiscard]] auto join(std::span<Token const> head, std::span<Token const> tail) -> std::vector<Token> {
	auto joined = std::vector<Token>{head.begin(), head.end()};
	joined.append_range(tail);
	return joined;
}

[[nodiscard]] auto first(std::span<Token const> tokens, Count count) -> std::vector<Token> {
	return {tokens.begin(), tokens.begin() + engine::core::narrow<std::ptrdiff_t>(count)};
}

template<Geometry G>
[[nodiscard]] auto read_all(World<G>& world, Count slot, Count chunk) -> Progress {
	auto progress = Progress::Advanced;
	while (progress == Progress::Advanced) { progress = world.prefill(slot, chunk); }
	return progress;
}

template<Geometry G>
auto run_and_close(World<G>& world, Count slot, std::vector<Token> prompt, std::span<Point const> points, Count chunk) -> void {
	std::ignore = world.open(slot, std::move(prompt), points, OpenMode::VramOnly);
	std::ignore = read_all(world, slot, chunk);
	world.close(slot);
}

template<Geometry G>
[[nodiscard]] auto cached(World<G> const& world) -> std::vector<std::vector<Token>> {
	auto seqs = std::vector<std::vector<Token>>{};
	for (auto const& e : world.cache().entries()) { seqs.push_back(e.tokens); }
	std::ranges::sort(seqs);
	return seqs;
}

template<Geometry G>
[[nodiscard]] auto holds(World<G> const& world, std::span<Token const> seq) -> bool {
	return std::ranges::contains(cached(world), std::vector<Token>{seq.begin(), seq.end()});
}

template<Geometry G>
auto expect_clean(t::Context& ctx, World<G>& world) -> void {
	world.finish();
	if (world.failure()) { ctx.fail(*world.failure()); }
}

[[nodiscard]] auto hits_at(prefix::Match const& m, Count len) -> bool { return m.hit && m.hit->length == len; }
[[nodiscard]] auto mark_of(prefix::Match const& m) -> std::optional<prefix::Mark> {
	return m.hit.transform([](prefix::Hit const& h) { return h.mark; });
}

auto hit_and_miss(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const prompt = std::vector<Token>{0, 1, 2, 0, 1, 2, 1, 1, 0, 2};
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 6}, Point{.kind = PointKind::PromptEnd, .position = 9}};
	ctx.expect(world.open(0, prompt, points, OpenMode::VramOnly) == 0 && read_all(world, 0, 3) == Progress::Read, "reads prompt");
	world.close(0);
	auto const cont = world.peek(join(prompt, std::array<Token, 2>{1, 2}));
	auto const branch = world.peek(join(first(prompt, 7), std::array<Token, 3>{2, 2, 2}));
	ctx.expect(hits_at(cont, 10) && mark_of(cont) == prefix::Mark{prefix::SequenceEnd{}} &&
	               hits_at(branch, 6) && mark_of(branch) == prefix::Mark{PointKind::SystemEnd} &&
	               hits_at(world.peek(prompt), 9) && !world.peek(std::array<Token, 5>{2, 2, 2, 2, 2}).hit,
	           "continuation, branch, resend, and unrelated lookups behave per contract");
	expect_clean(ctx, world);
}

auto partial_block_is_shared(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const sys = std::vector<Token>{0, 1, 2, 0, 1, 2};
	auto const at_sys = std::array{Point{.kind = PointKind::SystemEnd, .position = 6}};
	run_and_close(world, 0, join(sys, std::array<Token, 2>{2, 2}), at_sys, 8);
	ctx.expect(world.open(1, join(sys, std::array<Token, 2>{1, 1}), at_sys, OpenMode::VramOnly) == 6 &&
	               world.open(2, join(sys, std::array<Token, 2>{0, 0}), at_sys, OpenMode::VramOnly) == 6 &&
	               world.pool().entry(Slot::at(1), 1) == world.pool().entry(Slot::at(2), 1),
	           "diverging slots initially share partial block at 6");
	std::ignore = read_all(world, 1, 8);
	std::ignore = read_all(world, 2, 8);
	ctx.expect(world.pool().entry(Slot::at(1), 1) != world.pool().entry(Slot::at(2), 1) &&
	               world.generate(1, 5, 2, 11) && world.generate(2, 5, 2, 12),
	           "CoW splits partial block before writes");
	world.close(1);
	world.close(2);
	expect_clean(ctx, world);
}

auto match_is_cut_back_to_point(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const seq = std::vector<Token>{0, 1, 2, 0, 1, 2, 2, 2, 1, 0, 1, 2, 0, 1, 1, 1, 2, 0, 2, 1};
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 6},
	                               Point{.kind = PointKind::LastUserStart, .position = 13},
	                               Point{.kind = PointKind::PromptEnd, .position = 19}};
	std::ignore = world.open(0, seq, points, OpenMode::VramOnly);
	std::ignore = read_all(world, 0, 5);
	world.abandon(0);
	ctx.expect(hits_at(world.peek(join(first(seq, 17), std::array<Token, 3>{2, 2, 2})), 13) && hits_at(world.peek(seq), 19) &&
	               hits_at(world.peek(first(seq, 19)), 13) && hits_at(world.peek(join(first(seq, 10), std::array<Token, 2>{2, 2})), 6),
	           "every lookup cuts back strictly to a cached snapshot point");
	expect_clean(ctx, world);
}

auto eviction_takes_oldest_leaves_first(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const sys = std::vector<Token>{0, 1, 2, 0, 1, 2, 0, 1};
	auto const at_sys = std::array{Point{.kind = PointKind::SystemEnd, .position = 8}};
	auto const one = join(sys, std::array<Token, 4>{1, 1, 1, 1});
	auto const two = join(sys, std::array<Token, 4>{2, 2, 2, 2});
	std::ignore = world.open(0, join(sys, std::array<Token, 1>{0}), at_sys, OpenMode::VramOnly);
	std::ignore = read_all(world, 0, 16);
	world.abandon(0);
	run_and_close(world, 1, one, at_sys, 16);
	run_and_close(world, 1, two, at_sys, 16);
	ctx.expect(world.open(3, join(sys, std::array<Token, 5>{0, 1, 2, 0, 1}), at_sys, OpenMode::VramOnly) == 8 &&
	               cached(world) == std::vector<std::vector<Token>>{sys, one, two},
	           "all three cached and sys pinned");
	auto const out = world.evict(1);
	ctx.expect(out.snapshots == 1 && out.blocks == 1 + tiny.snapshot_blocks &&
	               cached(world) == std::vector<std::vector<Token>>{sys, two},
	           "oldest leaf evicted first");
	std::ignore = world.evict(1);
	ctx.expect(cached(world) == std::vector<std::vector<Token>>{sys} && world.evict(tiny.pool_blocks).snapshots == 0,
	           "pinned prefix survives eviction");
	world.abandon(3);
	std::ignore = world.evict(1);
	ctx.expect(cached(world).empty(), "unpinned prefix evicts once slot leaves");
	expect_clean(ctx, world);
}

auto turns_resume_at_previous_turn(t::Context& ctx) -> void {
	auto world = World<roomy>{};
	auto const sys = std::vector<Token>{0, 1, 2, 0, 1, 2, 0, 1, 2, 0};
	auto conv = sys;
	for (auto turn = Count{0}; turn < 4; ++turn) {
		auto const user = std::array<Token, 5>{1, engine::core::narrow<Token>(turn % 3), 2, 1, 0};
		auto const prompt = join(join(conv, user), std::array<Token, 3>{2, 1, 1});
		auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = sys.size()},
		                               Point{.kind = PointKind::LastUserStart, .position = conv.size()},
		                               Point{.kind = PointKind::GenerationStart, .position = conv.size() + user.size()},
		                               Point{.kind = PointKind::PromptEnd, .position = prompt.size() - 1}};
		ctx.expect_eq(world.open(0, prompt, points, OpenMode::VramOnly), turn == 0 ? Count{0} : conv.size());
		std::ignore = read_all(world, 0, 7);
		std::ignore = world.generate(0, 6, 2, 100 + turn);
		world.close(0);
		conv = world.history().back();
	}
	ctx.expect_eq(world.open(1, join(sys, std::array<Token, 4>{2, 2, 2, 1}), no_points, OpenMode::VramOnly), sys.size());
	expect_clean(ctx, world);
}

auto shared_point_is_prefilled_once(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const sys = std::vector<Token>{0, 1, 2, 0, 1, 2, 0, 1, 2};
	auto const a = join(sys, std::array<Token, 3>{0, 0, 1});
	auto const b = join(sys, std::array<Token, 3>{1, 2, 2});
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 9}, Point{.kind = PointKind::PromptEnd, .position = 11}};
	std::ignore = world.open(0, a, points, OpenMode::VramOnly);
	auto const before = world.peek(b);
	std::ignore = world.prefill(0, 5);
	auto const midway = world.peek(b);
	auto const still = before.wait && world.cache().pending(*before.wait);
	std::ignore = world.prefill(0, 10);
	auto const settled = before.wait && !world.cache().pending(*before.wait);
	auto const after = world.peek(b);
	auto const resumed = world.open(1, b, std::array{points[0]}, OpenMode::VramOnly);
	auto const c = join(first(a, 11), std::array<Token, 2>{2, 2});
	auto const deeper = world.peek(c);
	world.abandon(0);
	auto const withdrawn = world.peek(c);
	auto const waits_at = [](prefix::Match const& m, Count pos) { return m.wait && m.wait->position == pos; };
	ctx.expect(!before.hit && waits_at(before, 9) && waits_at(midway, 9) && still && settled && hits_at(after, 9) && !after.wait &&
	               resumed == 9 && hits_at(deeper, 9) && waits_at(deeper, 11) && !withdrawn.wait && deeper.wait &&
	               !world.cache().pending(*deeper.wait),
	           "shared pending points deduplicate prefill and withdraw on abandon");
	expect_clean(ctx, world);
}

auto busy_slot_point_survives_churn(t::Context& ctx) -> void {
	auto world = World<churn>{};
	auto const prompt = std::vector<Token>{1, 1, 1, 1, 1, 2};
	auto const guarded = first(prompt, 5);
	std::ignore = world.open(0, prompt, std::array{Point{.kind = PointKind::PromptEnd, .position = 5}}, OpenMode::VramOnly);
	std::ignore = read_all(world, 0, 8);
	for (auto turn = Count{0}; turn < 40; ++turn) {
		auto const other = std::vector<Token>{2, engine::core::narrow<Token>(turn % 3), engine::core::narrow<Token>(turn / 3 % 3),
		                                      engine::core::narrow<Token>(turn / 9 % 3), 0, 1, 2};
		run_and_close(world, 1, other, std::array{Point{.kind = PointKind::LastUserStart, .position = 3}}, 8);
		if (!ctx.expect(holds(world, guarded), "busy slot's point survives churn")) { return; }
	}
	ctx.expect_gt(world.reached().evicted, Count{0});
	world.abandon(0);
	for (auto turn = Count{0}; turn < 40; ++turn) {
		auto const other = std::vector<Token>{0, engine::core::narrow<Token>(turn % 3), engine::core::narrow<Token>(turn / 3 % 3),
		                                      engine::core::narrow<Token>(turn / 9 % 3), 2, 1, 0};
		run_and_close(world, 1, other, std::array{Point{.kind = PointKind::LastUserStart, .position = 3}}, 8);
	}
	ctx.expect(!holds(world, guarded), "abandoned slot's point evicts under churn");
	expect_clean(ctx, world);
}

auto snapshot_cap_evicts_oldest(t::Context& ctx) -> void {
	auto world = World<capped>{};
	auto const a = std::vector<Token>{0, 0, 1, 1, 2};
	auto const b = std::vector<Token>{1, 1, 2, 2, 0};
	auto const c = std::vector<Token>{2, 2, 0, 0, 1};
	for (auto const [slot, seq] : std::views::enumerate(std::array{a, b, c})) {
		auto const s = engine::core::narrow<Count>(slot);
		std::ignore = world.open(s, seq, std::array{Point{.kind = PointKind::PromptEnd, .position = seq.size() - 1}}, OpenMode::VramOnly);
		std::ignore = read_all(world, s, 8);
	}
	ctx.expect(world.reached().refused == 1 && !holds(world, first(c, 4)), "refused while all snapshots pinned");
	world.abandon(0);
	world.close(2);
	ctx.expect(!holds(world, first(a, 4)) && holds(world, first(b, 4)) && holds(world, c), "oldest resting evicted, in-use kept");
	world.close(1);
	expect_clean(ctx, world);
}

auto long_turn_in_model_pool(t::Context& ctx) -> void {
	auto world = World<kv::model_geometry>{};
	auto rng = t::generator(7);
	auto prompt = std::vector<Token>(3000);
	std::ranges::generate(prompt, [&] { return engine::core::narrow<Token>(rng() % 5); });
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 700},
	                               Point{.kind = PointKind::LastUserStart, .position = 2500},
	                               Point{.kind = PointKind::GenerationStart, .position = 2996},
	                               Point{.kind = PointKind::PromptEnd, .position = 2999}};
	std::ignore = world.open(0, prompt, points, OpenMode::VramOnly);
	std::ignore = read_all(world, 0, 1024);
	std::ignore = world.generate(0, 200, 4, 3);
	world.close(0);
	auto const turn = world.history().back();
	ctx.expect_eq(world.open(1, join(turn, std::array<Token, 6>{4, 4, 3, 2, 1, 0}), no_points, OpenMode::VramOnly), turn.size());
	expect_clean(ctx, world);
}

auto host_slab_demotes_and_restores_four_state_snapshots(t::Context& ctx) -> void {
	for (auto const fmt : {model::KvFormat::Bf16, model::KvFormat::Fp8E4m3}) {
		auto world = World<tiny>{fmt};
		auto const prompt = std::vector<Token>{0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0};
		auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 6}, Point{.kind = PointKind::PromptEnd, .position = 11}};
		run_and_close(world, 0, prompt, points, 16);
		auto const out = world.evict(tiny.pool_blocks);
		ctx.expect(out.snapshots > 0 && out.parked == out.snapshots && world.cache().entries().empty() &&
		               world.cache().host_entries().size() == out.parked,
		           "all evicted leaves park cleanly to HostSlab");
		auto const next = join(prompt, std::array<Token, 3>{2, 2, 1});
		auto const match = world.peek(next);
		ctx.expect(!match.hit && match.host_hit && match.host_hit->length == prompt.size() &&
		               match.host_hit->mark == prefix::Mark{prefix::SequenceEnd{}} &&
		               match.host_hit->state.positions == prompt.size() && match.host_hit->state.kv_format == fmt &&
		               match.host_hit->state.ple_history == kv::PleHistory::from_tokens(prompt),
		           "HostSlab hit preserves 4-state metadata and active KvFormat");
		ctx.expect_eq(world.open(1, next, no_points, OpenMode::PromoteHost), prompt.size());
		std::ignore = read_all(world, 1, 8);
		world.close(1);
		expect_clean(ctx, world);
	}
}

auto host_slab_lru_evicts_oldest_when_full(t::Context& ctx) -> void {
	constexpr auto small_host =
	    Geometry{.block_tokens = 4, .pool_blocks = 40, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 4, .host_slab_capacity = 2};
	auto world = World<small_host>{};
	auto const s1 = std::vector<Token>{0, 0, 0, 1, 2};
	auto const s2 = std::vector<Token>{1, 1, 1, 2, 0};
	auto const s3 = std::vector<Token>{2, 2, 2, 0, 1};
	for (auto const& seq : std::array{s1, s2, s3}) {
		run_and_close(world, 0, seq, no_points, 8);
		std::ignore = world.evict(small_host.pool_blocks);
	}
	ctx.expect(world.cache().host_entries().size() == 2 && !world.peek(join(s1, std::array<Token, 1>{0})).host_hit &&
	               world.peek(join(s2, std::array<Token, 1>{0})).host_hit && world.peek(join(s3, std::array<Token, 1>{0})).host_hit,
	           "HostSlab LRU evicts oldest entry s1 and retains s2, s3");
	expect_clean(ctx, world);
}

auto lookup_before_exact_token_divergence_fallback(t::Context& ctx) -> void {
	auto world = World<roomy>{};
	auto const prompt = std::vector<Token>{0, 1, 2, 0, 1, 2, 1, 0, 2, 1, 0, 2, 2, 1, 1, 0, 2, 0, 1, 2, 0, 1, 1, 2};
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 6},
	                               Point{.kind = PointKind::LastUserStart, .position = 13},
	                               Point{.kind = PointKind::GenerationStart, .position = 18},
	                               Point{.kind = PointKind::PromptEnd, .position = 23}};
	std::ignore = world.open(0, prompt, points, OpenMode::VramOnly);
	std::ignore = read_all(world, 0, 6);
	std::ignore = world.generate(0, 6, 0, 77);
	world.close(0);
	auto const full_turn = world.history().back();
	ctx.expect_eq(full_turn.size(), Count{30});
	auto const continued = join(full_turn, std::array<Token, 4>{2, 1, 0, 2});
	for (auto ceiling = Count{0}; ceiling <= continued.size(); ++ceiling) {
		auto const match = world.peek_before(continued, ceiling);
		auto const exp = ceiling > 30 ? Count{30} : ceiling > 23 ? Count{23} : ceiling > 18 ? Count{18}
		                                          : ceiling > 13 ? Count{13} : ceiling > 6  ? Count{6} : Count{0};
		ctx.expect(exp == 0 ? (!match.hit && !match.host_hit) : (match.hit && match.hit->length == exp && match.hit->length < ceiling),
		           "lookup_before recovers deepest snapshot strictly < ceiling");
	}
	auto bpe_split = join(first(full_turn, 25), std::array<Token, 6>{2, 2, 2, 0, 0, 1});
	auto const fallback = world.peek_before(bpe_split, 25);
	ctx.expect(fallback.hit && fallback.hit->length == 23 && fallback.hit->mark == prefix::Mark{PointKind::PromptEnd},
	           "BPE split at 25 recovers PromptEnd (23) from VRAM");
	std::ignore = world.evict(roomy.pool_blocks);
	auto const host_fb = world.peek_before(bpe_split, 25);
	ctx.expect(!host_fb.hit && host_fb.host_hit && host_fb.host_hit->length == 23, "HostSlab fallback recovers PromptEnd (23) < 25");
	expect_clean(ctx, world);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prefix.scenarios",
	              {
	                  t::test("hit_and_miss", hit_and_miss),
	                  t::test("partial_block_is_shared", partial_block_is_shared),
	                  t::test("match_is_cut_back_to_point", match_is_cut_back_to_point),
	                  t::test("eviction_takes_oldest_leaves_first", eviction_takes_oldest_leaves_first),
	                  t::test("turns_resume_at_previous_turn", turns_resume_at_previous_turn),
	                  t::test("shared_point_is_prefilled_once", shared_point_is_prefilled_once),
	                  t::test("busy_slot_point_survives_churn", busy_slot_point_survives_churn),
	                  t::test("snapshot_cap_evicts_oldest", snapshot_cap_evicts_oldest),
	                  t::test("long_turn_in_model_pool", long_turn_in_model_pool),
	                  t::test("host_slab_demotes_and_restores_four_state_snapshots", host_slab_demotes_and_restores_four_state_snapshots),
	                  t::test("host_slab_lru_evicts_oldest_when_full", host_slab_lru_evicts_oldest_when_full),
	                  t::test("lookup_before_exact_token_divergence_fallback", lookup_before_exact_token_divergence_fallback),
	              });
}
