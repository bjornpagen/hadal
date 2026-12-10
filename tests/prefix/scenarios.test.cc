// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.kv;
import engine.prefix;
import engine.prefix_world;
import engine.testing;

namespace {

namespace kv = engine::kv;
namespace prefix = engine::prefix;
namespace t = engine::testing;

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

[[nodiscard]] auto join(std::span<Token const> head, std::span<Token const> tail) -> std::vector<Token> {
	auto joined = std::vector<Token>{head.begin(), head.end()};
	joined.append_range(tail);
	return joined;
}

[[nodiscard]] auto first(std::span<Token const> tokens, Count count) -> std::vector<Token> {
	return {tokens.begin(), tokens.begin() + engine::core::narrow<std::ptrdiff_t>(count)};
}

/** Reads the slot's whole prompt in chunks of `chunk`. */
template<Geometry G>
[[nodiscard]] auto read_all(World<G>& world, Count slot, Count chunk) -> Progress {
	auto progress = Progress::Advanced;
	while (progress == Progress::Advanced) {
		progress = world.prefill(slot, chunk);
	}
	return progress;
}

template<Geometry G>
[[nodiscard]] auto cached(World<G> const& world) -> std::vector<std::vector<Token>> {
	auto sequences = std::vector<std::vector<Token>>{};
	for (auto const& entry : world.cache().entries()) {
		sequences.push_back(entry.tokens);
	}
	std::ranges::sort(sequences);
	return sequences;
}

template<Geometry G>
[[nodiscard]] auto holds(World<G> const& world, std::span<Token const> sequence) -> bool {
	return std::ranges::contains(cached(world), std::vector<Token>{sequence.begin(), sequence.end()});
}

template<Geometry G>
auto expect_clean(t::Context& ctx, World<G>& world) -> void {
	world.finish();
	if (world.failure()) {
		ctx.fail(*world.failure());
	}
}

[[nodiscard]] auto hits_at(prefix::Match const& match, Count length) -> bool {
	return match.hit.has_value() && match.hit->length == length;
}

[[nodiscard]] auto mark_of(prefix::Match const& match) -> std::optional<prefix::Mark> {
	return match.hit.transform([](prefix::Hit const& hit) { return hit.mark; });
}

/**
 * A closed sequence is hit by a prompt that continues it, at its end; a prompt that branches off is hit at the deepest
 * point before the branch; the same prompt sent again reads its last token; an unrelated prompt misses.
 */
auto hit_and_miss(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const prompt = std::vector<Token>{0, 1, 2, 0, 1, 2, 1, 1, 0, 2};
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 6}, Point{.kind = PointKind::PromptEnd, .position = 9}};
	auto const resumed = world.open(0, prompt, points);
	auto const read = read_all(world, 0, 3);
	world.close(0);
	auto const continued = world.peek(join(prompt, std::array<Token, 2>{1, 2}));
	auto const branched = world.peek(join(first(prompt, 7), std::array<Token, 3>{2, 2, 2}));
	auto const again = world.peek(prompt);
	auto const unrelated = world.peek(std::array<Token, 5>{2, 2, 2, 2, 2});
	ctx.expect_eq(resumed, Count{0});
	ctx.expect_eq(read, Progress::Read);
	ctx.expect(hits_at(continued, 10), "continuation hits at closed end");
	ctx.expect(mark_of(continued) == prefix::Mark{prefix::SequenceEnd{}}, "continuation mark is SequenceEnd");
	ctx.expect(hits_at(branched, 6), "branch hits at SystemEnd");
	ctx.expect(mark_of(branched) == prefix::Mark{PointKind::SystemEnd}, "branch mark is SystemEnd");
	ctx.expect(hits_at(again, 9), "exact resend hits short of last token");
	ctx.expect(!unrelated.hit.has_value(), "unrelated prompt misses");
	expect_clean(ctx, world);
}

/**
 * A snapshot point inside a block caches the block's first positions: two prompts that diverge right after it both
 * resume there sharing that partial block, and each copies it before writing its own continuation.
 */
auto partial_block_is_shared(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const system = std::vector<Token>{0, 1, 2, 0, 1, 2};
	auto const at_system = std::array{Point{.kind = PointKind::SystemEnd, .position = 6}};
	std::ignore = world.open(0, join(system, std::array<Token, 2>{2, 2}), at_system);
	std::ignore = read_all(world, 0, 8);
	world.close(0);
	auto const a = world.open(1, join(system, std::array<Token, 2>{1, 1}), at_system);
	auto const b = world.open(2, join(system, std::array<Token, 2>{0, 0}), at_system);
	auto const shared = world.pool().entry(Slot::at(1), 1) == world.pool().entry(Slot::at(2), 1);
	std::ignore = read_all(world, 1, 8);
	std::ignore = read_all(world, 2, 8);
	auto const copied = world.pool().entry(Slot::at(1), 1) != world.pool().entry(Slot::at(2), 1);
	auto const grew = world.generate(1, 5, 2, 11) && world.generate(2, 5, 2, 12);
	world.close(1);
	world.close(2);
	ctx.expect_eq(a, Count{6});
	ctx.expect_eq(b, Count{6});
	ctx.expect(shared, "diverging slots initially share partial block");
	ctx.expect(copied, "slots copy partial block before writing");
	ctx.expect(grew, "both slots generate cleanly after copy-on-write");
	expect_clean(ctx, world);
}

/**
 * The deltanet state is not positional, so a prompt matching a cached sequence deeper than its deepest point resumes
 * at that point; a prompt equal to a cached sequence still reads its own last token.
 */
auto match_is_cut_back_to_a_point(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const sequence = std::vector<Token>{0, 1, 2, 0, 1, 2, 2, 2, 1, 0, 1, 2, 0, 1, 1, 1, 2, 0, 2, 1};
	auto const points = std::array{
	    Point{.kind = PointKind::SystemEnd, .position = 6},
	    Point{.kind = PointKind::LastUserStart, .position = 13},
	    Point{.kind = PointKind::PromptEnd, .position = 19},
	};
	std::ignore = world.open(0, sequence, points);
	std::ignore = read_all(world, 0, 5);
	world.abandon(0);
	auto const inside = world.peek(join(first(sequence, 17), std::array<Token, 3>{2, 2, 2}));
	auto const whole = world.peek(sequence);
	auto const short_of_end = world.peek(first(sequence, 19));
	auto const early = world.peek(join(first(sequence, 10), std::array<Token, 2>{2, 2}));
	ctx.expect(hits_at(inside, 13), "match inside cuts back to LastUserStart (13)");
	ctx.expect(hits_at(whole, 19), "whole prompt hits at PromptEnd (19)");
	ctx.expect(hits_at(short_of_end, 13), "prefix of length 19 cuts back to 13");
	ctx.expect(hits_at(early, 6), "early divergence cuts back to SystemEnd (6)");
	expect_clean(ctx, world);
}

/**
 * Eviction takes resting leaves, oldest first: two branches go before the prefix they share, and a point a live slot
 * resumed from stays however much is asked for, until the slot leaves.
 */
auto eviction_takes_oldest_leaves_first(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const system = std::vector<Token>{0, 1, 2, 0, 1, 2, 0, 1};
	auto const at_system = std::array{Point{.kind = PointKind::SystemEnd, .position = 8}};
	auto const one = join(system, std::array<Token, 4>{1, 1, 1, 1});
	auto const two = join(system, std::array<Token, 4>{2, 2, 2, 2});
	std::ignore = world.open(0, join(system, std::array<Token, 1>{0}), at_system);
	std::ignore = read_all(world, 0, 16);
	world.abandon(0);
	std::ignore = world.open(1, one, at_system);
	std::ignore = read_all(world, 1, 16);
	world.close(1);
	std::ignore = world.open(1, two, at_system);
	std::ignore = read_all(world, 1, 16);
	world.close(1);
	auto const pinned = world.open(3, join(system, std::array<Token, 5>{0, 1, 2, 0, 1}), at_system);
	ctx.expect_eq(pinned, Count{8});
	ctx.expect(cached(world) == std::vector<std::vector<Token>>{system, one, two}, "all three entries cached");
	auto const first_out = world.evict(1);
	ctx.expect_eq(first_out.snapshots, Count{1});
	ctx.expect_eq(first_out.blocks, Count{1} + tiny.snapshot_blocks);
	ctx.expect(cached(world) == std::vector<std::vector<Token>>{system, two}, "oldest leaf evicted first");
	std::ignore = world.evict(1);
	ctx.expect(cached(world) == std::vector<std::vector<Token>>{system}, "second leaf evicted next");
	auto const everything = world.evict(tiny.pool_blocks);
	ctx.expect(cached(world) == std::vector<std::vector<Token>>{system}, "pinned prefix survives eviction");
	ctx.expect_eq(everything.snapshots, Count{0});
	world.abandon(3);
	std::ignore = world.evict(1);
	ctx.expect(cached(world).empty(), "unpinned prefix evicts once slot leaves");
	expect_clean(ctx, world);
}

/**
 * Turn replay: each turn's prompt is the previous turn's prompt and reply plus a user message and the generation
 * prompt. Closing a turn caches it at its end, so every next turn resumes there and reads only what is new; another
 * conversation under the same system prompt resumes at the system prompt's end.
 */
auto turns_resume_at_the_previous_turn(t::Context& ctx) -> void {
	auto world = World<roomy>{};
	auto const system = std::vector<Token>{0, 1, 2, 0, 1, 2, 0, 1, 2, 0};
	auto conversation = system;
	for (auto turn = Count{0}; turn < 4; ++turn) {
		auto const user = std::array<Token, 5>{1, engine::core::narrow<Token>(turn % 3), 2, 1, 0};
		auto const generation = std::array<Token, 3>{2, 1, 1};
		auto const prompt = join(join(conversation, user), generation);
		auto const points = std::array{
		    Point{.kind = PointKind::SystemEnd, .position = system.size()},
		    Point{.kind = PointKind::LastUserStart, .position = conversation.size()},
		    Point{.kind = PointKind::GenerationStart, .position = conversation.size() + user.size()},
		    Point{.kind = PointKind::PromptEnd, .position = prompt.size() - 1},
		};
		auto const resumed = world.open(0, prompt, points);
		ctx.expect_eq(resumed, turn == 0 ? Count{0} : conversation.size());
		std::ignore = read_all(world, 0, 7);
		std::ignore = world.generate(0, 6, 2, 100 + turn);
		world.close(0);
		conversation = world.history().back();
	}
	auto const other = world.open(1, join(system, std::array<Token, 4>{2, 2, 2, 1}), std::array<Point, 0>{});
	ctx.expect_eq(other, system.size());
	expect_clean(ctx, world);
}

/**
 * Prompts that share an uncached point are prefilled once: while one slot reads toward its system prompt's end, a
 * prompt sharing it is offered that point to wait for; once the point is cached, the prompt resumes there instead. A
 * slot that leaves withdraws the points it had not reached.
 */
auto shared_point_is_prefilled_once(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const system = std::vector<Token>{0, 1, 2, 0, 1, 2, 0, 1, 2};
	auto const a = join(system, std::array<Token, 3>{0, 0, 1});
	auto const b = join(system, std::array<Token, 3>{1, 2, 2});
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 9}, Point{.kind = PointKind::PromptEnd, .position = 11}};
	std::ignore = world.open(0, a, points);
	auto const before = world.peek(b);
	std::ignore = world.prefill(0, 5);
	auto const midway = world.peek(b);
	auto const still = before.wait && world.cache().pending(*before.wait);
	std::ignore = world.prefill(0, 10);
	auto const settled = before.wait && !world.cache().pending(*before.wait);
	auto const after = world.peek(b);
	auto const resumed = world.open(1, b, std::array{points[0]});
	auto const c = join(first(a, 11), std::array<Token, 2>{2, 2});
	auto const deeper = world.peek(c);
	world.abandon(0);
	auto const withdrawn = world.peek(c);
	auto const gone = deeper.wait && !world.cache().pending(*deeper.wait);
	auto const waits_at = [](prefix::Match const& match, Count position) {
		return match.wait && match.wait->position == position;
	};
	ctx.expect(!before.hit.has_value(), "uncached point does not hit yet");
	ctx.expect(waits_at(before, 9), "peer waits on position 9");
	ctx.expect(waits_at(midway, 9), "peer still waits midway");
	ctx.expect(still, "pending wait remains pending before point reached");
	ctx.expect(settled, "wait settles once point cached");
	ctx.expect(hits_at(after, 9), "peer hits at 9 after cached");
	ctx.expect(!after.wait.has_value(), "no wait needed after cached");
	ctx.expect_eq(resumed, Count{9});
	ctx.expect(hits_at(deeper, 9), "deeper prompt hits at 9");
	ctx.expect(waits_at(deeper, 11), "deeper prompt waits on 11");
	ctx.expect(!withdrawn.wait.has_value(), "abandoning slot withdraws unreached wait");
	ctx.expect(gone, "withdrawn wait is no longer pending");
	expect_clean(ctx, world);
}

/**
 * A long generation outlives the other conversations' turns: the point its slot resumed from or saved last stays while
 * their turns churn through the snapshot cap, and is evicted like any other once the slot leaves.
 */
auto busy_slot_point_survives_churn(t::Context& ctx) -> void {
	auto world = World<churn>{};
	auto const prompt = std::vector<Token>{1, 1, 1, 1, 1, 2};
	auto const guarded = first(prompt, 5);
	std::ignore = world.open(0, prompt, std::array{Point{.kind = PointKind::PromptEnd, .position = 5}});
	std::ignore = read_all(world, 0, 8);
	for (auto turn = Count{0}; turn < 40; ++turn) {
		auto const other = std::vector<Token>{2, engine::core::narrow<Token>(turn % 3), engine::core::narrow<Token>(turn / 3 % 3),
		                                      engine::core::narrow<Token>(turn / 9 % 3), 0, 1, 2};
		std::ignore = world.open(1, other, std::array{Point{.kind = PointKind::LastUserStart, .position = 3}});
		std::ignore = read_all(world, 1, 8);
		world.close(1);
		if (!ctx.expect(holds(world, guarded), "busy slot's point survives churn")) {
			return;
		}
	}
	ctx.expect_gt(world.reached().evicted, Count{0});
	world.abandon(0);
	for (auto turn = Count{0}; turn < 40; ++turn) {
		auto const other = std::vector<Token>{0, engine::core::narrow<Token>(turn % 3), engine::core::narrow<Token>(turn / 3 % 3),
		                                      engine::core::narrow<Token>(turn / 9 % 3), 2, 1, 0};
		std::ignore = world.open(1, other, std::array{Point{.kind = PointKind::LastUserStart, .position = 3}});
		std::ignore = read_all(world, 1, 8);
		world.close(1);
	}
	ctx.expect(!holds(world, guarded), "abandoned slot's point evicts under churn");
	expect_clean(ctx, world);
}

/**
 * At the snapshot cap, a point every snapshot of which is in use is refused; once one rests, the next insertion evicts
 * it, the oldest, and is saved.
 */
auto snapshot_cap_evicts_the_oldest(t::Context& ctx) -> void {
	auto world = World<capped>{};
	auto const end_of = [](Count length) {
		return std::array{Point{.kind = PointKind::PromptEnd, .position = length - 1}};
	};
	auto const a = std::vector<Token>{0, 0, 1, 1, 2};
	auto const b = std::vector<Token>{1, 1, 2, 2, 0};
	auto const c = std::vector<Token>{2, 2, 0, 0, 1};
	std::ignore = world.open(0, a, end_of(a.size()));
	std::ignore = read_all(world, 0, 8);
	std::ignore = world.open(1, b, end_of(b.size()));
	std::ignore = read_all(world, 1, 8);
	std::ignore = world.open(2, c, end_of(c.size()));
	std::ignore = read_all(world, 2, 8);
	ctx.expect_eq(world.reached().refused, Count{1});
	ctx.expect(!holds(world, first(c, 4)), "point refused while all snapshots in use");
	world.abandon(0);
	world.close(2);
	ctx.expect(!holds(world, first(a, 4)), "oldest resting snapshot evicted");
	ctx.expect(holds(world, first(b, 4)), "in-use snapshot retained");
	ctx.expect(holds(world, c), "new closed sequence saved");
	world.close(1);
	expect_clean(ctx, world);
}

/** In the model's pool, a long first turn is cached and its next turn resumes at its end. */
auto long_turn_in_the_model_pool(t::Context& ctx) -> void {
	auto world = World<kv::model_geometry>{};
	auto rng = t::generator(7);
	auto prompt = std::vector<Token>(3000);
	std::ranges::generate(prompt, [&] { return engine::core::narrow<Token>(rng() % 5); });
	auto const points = std::array{
	    Point{.kind = PointKind::SystemEnd, .position = 700},
	    Point{.kind = PointKind::LastUserStart, .position = 2500},
	    Point{.kind = PointKind::GenerationStart, .position = 2996},
	    Point{.kind = PointKind::PromptEnd, .position = 2999},
	};
	std::ignore = world.open(0, prompt, points);
	std::ignore = read_all(world, 0, 1024);
	std::ignore = world.generate(0, 200, 4, 3);
	world.close(0);
	auto const turn = world.history().back();
	auto const next = join(turn, std::array<Token, 6>{4, 4, 3, 2, 1, 0});
	auto const resumed = world.open(1, next, std::array<Point, 0>{});
	ctx.expect_eq(resumed, turn.size());
	expect_clean(ctx, world);
}

/**
 * Resting VRAM snapshots demote cleanly to `HostSlab` under eviction pressure and restore back into VRAM with all 4
 * Qwen4 state components intact instead of falling back to cold prefill.
 */
auto host_slab_demotes_and_restores_four_state_snapshots(t::Context& ctx) -> void {
	auto world = World<tiny>{};
	auto const prompt = std::vector<Token>{0, 1, 2, 0, 1, 2, 2, 1, 0, 1, 2, 0};
	auto const points = std::array{Point{.kind = PointKind::SystemEnd, .position = 6}, Point{.kind = PointKind::PromptEnd, .position = 11}};
	std::ignore = world.open(0, prompt, points);
	std::ignore = read_all(world, 0, 16);
	world.close(0);

	// Evict everything from VRAM: resting leaves demote cleanly to HostSlab.
	auto const out = world.evict(tiny.pool_blocks);
	ctx.expect_gt(out.snapshots, Count{0});
	ctx.expect_eq(out.parked, out.snapshots);
	ctx.expect(world.cache().entries().empty(), "VRAM prefix cache is empty after full eviction");
	ctx.expect_eq(world.cache().host_entries().size(), out.parked);

	// Lookup sees a HostSlab hit at the full 12-token SequenceEnd, and open_restoring promotes it back into VRAM.
	auto const next = join(prompt, std::array<Token, 3>{2, 2, 1});
	auto const match = world.peek(next);
	ctx.expect(!match.hit.has_value(), "no VRAM hit while parked in HostSlab");
	ctx.expect(match.host_hit.has_value(), "HostSlab hit recovers parked 4-state snapshot");
	if (match.host_hit) {
		ctx.expect_eq(match.host_hit->length, prompt.size());
		ctx.expect(match.host_hit->mark == prefix::Mark{prefix::SequenceEnd{}}, "HostHit preserves SequenceEnd mark");
		ctx.expect_eq(match.host_hit->state.qsa.positions, prompt.size());
		ctx.expect_eq(match.host_hit->state.ple.history, kv::PleHistory::from_tokens(prompt));
	}
	auto const resumed = world.open_restoring(1, next, std::array<Point, 0>{});
	ctx.expect_eq(resumed, prompt.size());
	std::ignore = read_all(world, 1, 8);
	world.close(1);
	expect_clean(ctx, world);
}

/** When `HostSlab` reaches capacity, newly demoted resting VRAM leaves evict the oldest LRU host entry. */
auto host_slab_lru_evicts_oldest_when_full(t::Context& ctx) -> void {
	constexpr auto small_host =
	    Geometry{.block_tokens = 4, .pool_blocks = 40, .table_blocks = 16, .snapshot_blocks = 2, .snapshot_capacity = 4, .host_slab_capacity = 2};
	auto world = World<small_host>{};
	auto const s1 = std::vector<Token>{0, 0, 0, 1, 2};
	auto const s2 = std::vector<Token>{1, 1, 1, 2, 0};
	auto const s3 = std::vector<Token>{2, 2, 2, 0, 1};
	for (auto const* seq : {&s1, &s2, &s3}) {
		std::ignore = world.open(0, *seq, std::array<Point, 0>{});
		std::ignore = read_all(world, 0, 8);
		world.close(0);
		// Evict immediately so each parks into HostSlab in strict chronological order s1 -> s2 -> s3.
		std::ignore = world.evict(small_host.pool_blocks);
	}
	auto const host = world.cache().host_entries();
	ctx.expect_eq(host.size(), Count{2});
	ctx.expect(!world.peek(join(s1, std::array<Token, 1>{0})).host_hit.has_value(), "oldest parked entry s1 evicted from HostSlab");
	ctx.expect(world.peek(join(s2, std::array<Token, 1>{0})).host_hit.has_value(), "second entry s2 retained in HostSlab");
	ctx.expect(world.peek(join(s3, std::array<Token, 1>{0})).host_hit.has_value(), "newest entry s3 retained in HostSlab");
	expect_clean(ctx, world);
}

/**
 * Exact-token divergence fallback (`lookup_before`): when a replayed turn encounters a BPE re-tokenization boundary
 * mismatch at token `X`, `lookup_before(tokens, X)` recovers the deepest valid 4-state snapshot strictly `< X` across
 * both VRAM and `HostSlab` instead of falling back to cold prefill from token 0.
 */
auto lookup_before_exact_token_divergence_fallback(t::Context& ctx) -> void {
	auto world = World<roomy>{};
	auto const prompt =
	    std::vector<Token>{0, 1, 2, 0, 1, 2, 1, 0, 2, 1, 0, 2, 2, 1, 1, 0, 2, 0, 1, 2, 0, 1, 1, 2};
	auto const points = std::array{
	    Point{.kind = PointKind::SystemEnd, .position = 6},
	    Point{.kind = PointKind::LastUserStart, .position = 13},
	    Point{.kind = PointKind::GenerationStart, .position = 18},
	    Point{.kind = PointKind::PromptEnd, .position = 23},
	};
	std::ignore = world.open(0, prompt, points);
	std::ignore = read_all(world, 0, 6);
	std::ignore = world.generate(0, 6, 0, 77);
	world.close(0);
	auto const full_turn = world.history().back();
	ctx.expect_eq(full_turn.size(), Count{30});

	auto const continued = join(full_turn, std::array<Token, 4>{2, 1, 0, 2});
	// Sweep every possible BPE divergence boundary X in [0, 34]: snapshot recovered must ALWAYS be strictly < X.
	for (auto ceiling = Count{0}; ceiling <= continued.size(); ++ceiling) {
		auto const match = world.peek_before(continued, ceiling);
		auto const expected_len = ceiling > 30 ? Count{30}
		                          : ceiling > 23 ? Count{23}
		                          : ceiling > 18 ? Count{18}
		                          : ceiling > 13 ? Count{13}
		                          : ceiling > 6  ? Count{6}
		                                         : Count{0};
		if (expected_len == 0) {
			ctx.expect(!match.hit.has_value() && !match.host_hit.has_value(), "ceiling <= earliest snapshot returns empty match");
		} else {
			ctx.expect(match.hit.has_value(), "recovers deepest valid 4-state snapshot strictly < X");
			if (match.hit) {
				ctx.expect_eq(match.hit->length, expected_len);
				ctx.expect_lt(match.hit->length, ceiling);
			}
		}
	}

	// Adversarial BPE split at X = 25 (tokens 25..29 split differently while 0..24 match): recovers PromptEnd (23)!
	auto bpe_split = first(full_turn, 25);
	bpe_split.append_range(std::array<Token, 6>{2, 2, 2, 0, 0, 1});
	auto const fallback = world.peek_before(bpe_split, 25);
	ctx.expect(fallback.hit.has_value(), "BPE boundary split at 25 recovers PromptEnd (23) instead of 0");
	if (fallback.hit) {
		ctx.expect_eq(fallback.hit->length, Count{23});
		ctx.expect(fallback.hit->mark == prefix::Mark{PointKind::PromptEnd}, "recovered mark is PromptEnd");
	}

	// Same divergence fallback works seamlessly when the deepest snapshot `< X` was demoted to HostSlab!
	std::ignore = world.evict(roomy.pool_blocks);
	auto const host_fallback = world.peek_before(bpe_split, 25);
	ctx.expect(!host_fallback.hit.has_value(), "VRAM is empty after full eviction");
	ctx.expect(host_fallback.host_hit.has_value(), "HostSlab fallback recovers PromptEnd (23) strictly < 25");
	if (host_fallback.host_hit) {
		ctx.expect_eq(host_fallback.host_hit->length, Count{23});
	}
	expect_clean(ctx, world);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "prefix.scenarios",
	              {
	                  t::test("hit_and_miss", hit_and_miss),
	                  t::test("partial_block_is_shared", partial_block_is_shared),
	                  t::test("match_is_cut_back_to_point", match_is_cut_back_to_a_point),
	                  t::test("eviction_takes_oldest_leaves_first", eviction_takes_oldest_leaves_first),
	                  t::test("turns_resume_at_previous_turn", turns_resume_at_the_previous_turn),
	                  t::test("shared_point_is_prefilled_once", shared_point_is_prefilled_once),
	                  t::test("busy_slot_point_survives_churn", busy_slot_point_survives_churn),
	                  t::test("snapshot_cap_evicts_oldest", snapshot_cap_evicts_the_oldest),
	                  t::test("long_turn_in_model_pool", long_turn_in_the_model_pool),
	                  t::test("host_slab_demotes_and_restores_four_state_snapshots", host_slab_demotes_and_restores_four_state_snapshots),
	                  t::test("host_slab_lru_evicts_oldest_when_full", host_slab_lru_evicts_oldest_when_full),
	                  t::test("lookup_before_exact_token_divergence_fallback", lookup_before_exact_token_divergence_fallback),
	              });
}
