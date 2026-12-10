// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.kv;
import engine.model;
import engine.sched;
import engine.sched_world;
import engine.testing;
import engine.tokenizer;

namespace {

namespace kv = engine::kv;
namespace model = engine::model;
namespace sched = engine::sched;
namespace t = engine::testing;
namespace tokenizer = engine::tokenizer;
namespace world = engine::sched_world;

using engine::core::narrow;
using kv::Count;
using kv::Geometry;
using sched::Token;

constexpr auto roomy = Geometry{.block_tokens = 4, .pool_blocks = 400, .table_blocks = 96, .snapshot_blocks = 2, .snapshot_capacity = 24};
constexpr auto snug = Geometry{.block_tokens = 4, .pool_blocks = 56, .table_blocks = 96, .snapshot_blocks = 2, .snapshot_capacity = 12};
constexpr auto small = sched::Tuning{.chunk_tokens = 16, .share = {.numerator = 1, .denominator = 4}};

// A stream that never ends its turn within any limit used here.
inline constexpr std::uint64_t endless = std::uint64_t{1} << 62U;

template<Geometry G>
using World = world::World<G, sched::max_verify_rows, small>;

[[nodiscard]] auto distinct(Count first, Count count) -> std::vector<Token> {
	auto tokens = std::vector<Token>(count);
	std::ranges::generate(tokens, [&] { return narrow<Token>(first++ % world::token_range); });
	return tokens;
}

[[nodiscard]] auto script(std::vector<Token> prompt, sched::Marks marks, Count limit, std::uint64_t stream) -> world::Script {
	return {.prompt = std::move(prompt), .marks = marks, .limit = sched::AtMost{.tokens = limit}, .stream = stream, .rarity = endless};
}

/** Runs rounds until the scheduler has nothing left; false on a hang. */
template<class W>
[[nodiscard]] auto drain(W& run) -> bool {
	for (auto round = 0; round < 10'000; ++round) {
		if (!run.step()) {
			return true;
		}
	}
	return false;
}

template<class W>
[[nodiscard]] auto admissions(W const& run) -> std::vector<sched::Admitted> {
	auto found = std::vector<sched::Admitted>{};
	for (auto const& event : run.events()) {
		if (std::holds_alternative<sched::Admitted>(event)) {
			found.push_back(std::get<sched::Admitted>(event));
		}
	}
	return found;
}

template<class W>
[[nodiscard]] auto pauses(W const& run) -> Count {
	return narrow<Count>(
	    std::ranges::count_if(run.events(), [](sched::Event const& event) { return std::holds_alternative<sched::Paused>(event); }));
}

/** Positions below `limit` each chunk of the run read from its `first` cycle on, summed. */
template<class W>
[[nodiscard]] auto prefilled_below(W const& run, Count limit, Count first) -> Count {
	auto total = Count{0};
	for (auto const& cycle : run.cycles().subspan(first)) {
		auto const chunk = std::visit(
		    [](auto const& each) -> std::optional<sched::Chunk> {
			    if constexpr (requires { each.chunk; }) {
				    return each.chunk;
			    } else if constexpr (requires { each.from; }) {
				    return each;
			    } else {
				    return std::nullopt;
			    }
		    },
		    cycle);
		if (chunk) {
			auto const end = chunk->from + chunk->tokens.size();
			total += chunk->from < limit ? std::min(end, limit) - chunk->from : 0;
		}
	}
	return total;
}

/** Three prompts that share a 40-token system block arrive together: the block is read once and the others resume. */
auto shared_prefix_prefills_once(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{1, world::Waits::Possible};
	auto const system = distinct(100, 40);
	for (auto index = Count{0}; index < 3; ++index) {
		auto prompt = system;
		prompt.append_range(distinct(500 + (index * 50), 10));
		if (!ctx.expect(run.submit(tokens, script(std::move(prompt),
		                                          {.system_end = 40, .last_user_start = std::nullopt, .generation_start = std::nullopt}, 5,
		                                          index))
		                    .has_value(),
		                "submit shared-prefix prompt")) {
			return;
		}
	}
	ctx.expect(drain(run), "scheduler drains");
	ctx.expect(!run.failure().has_value(), "no world failure");
	auto const admitted = admissions(run);
	if (ctx.expect_eq(admitted.size(), std::size_t{3})) {
		ctx.expect_eq(admitted[0].cached, Count{0});
		ctx.expect_eq(admitted[1].cached, Count{40});
		ctx.expect_eq(admitted[2].cached, Count{40});
	}
	ctx.expect_eq(prefilled_below(run, 40, 0), Count{40});
}

/** The same, without the dedup wait, reads the block three times: the check above can fail. */
auto unshared_prompts_prefill_separately(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{2, world::Waits::Possible};
	for (auto index = Count{0}; index < 3; ++index) {
		auto prompt = distinct(100 + (index * 7), 40);
		prompt.append_range(distinct(500 + (index * 50), 10));
		if (!ctx.expect(run.submit(tokens, script(std::move(prompt),
		                                          {.system_end = 40, .last_user_start = std::nullopt, .generation_start = std::nullopt}, 5,
		                                          index))
		                    .has_value(),
		                "submit unshared prompt")) {
			return;
		}
	}
	ctx.expect(drain(run), "scheduler drains");
	ctx.expect(!run.failure().has_value(), "no world failure");
	ctx.expect_eq(prefilled_below(run, 40, 0), Count{120});
}

/**
 * Cached conversations fill the pool; new requests that need their room take it from the cache, and nothing running is
 * paused while the cache can give.
 */
auto cache_gives_way_before_requests(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<snug>{3, world::Waits::Possible};
	for (auto index = Count{0}; index < 4; ++index) {
		if (!ctx.expect(run.submit(tokens, script(distinct(200 + (index * 60), 30), {}, 4, index)).has_value() && drain(run),
		                "cached conversation finishes")) {
			return;
		}
	}
	auto const cached = run.scheduler().cache().entries().size();
	auto const free = run.scheduler().pool().free_blocks();
	for (auto index = Count{0}; index < 2; ++index) {
		if (!ctx.expect(run.submit(tokens, script(distinct(600 + (index * 80), 40), {}, 30, 10 + index)).has_value(),
		                "new request submitted")) {
			return;
		}
	}
	// Each needs ~18 blocks: more than were free, less than the pool.
	auto const needed = 2 * model::divide_up(40 + 30 + 1, snug.block_tokens);
	ctx.expect(drain(run), "scheduler drains");
	ctx.expect(!run.failure().has_value(), "no world failure");
	ctx.expect_lt(free, needed);
	ctx.expect_gt(cached, std::size_t{0});
	ctx.expect_eq(pauses(run), Count{0});
}

/** Requests outgrow a pool that holds one at full length: the later pauses, resumes first, and all report their streams. */
auto latest_request_pauses_and_resumes(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<snug>{4, world::Waits::Impossible};
	for (auto index = Count{0}; index < 3; ++index) {
		auto const sub = run.submit(tokens, script(distinct(100 + (index * 90), 24), {}, 130, 20 + index));
		if (!ctx.expect(sub.has_value(), "submit request")) {
			return;
		}
		// Keep decode pace moderate so all 3 requests stay live concurrently and force genuine pool preemption.
		run.set_draft_depth(sub->request, 4);
	}
	ctx.expect(drain(run), "scheduler drains");
	ctx.expect(!run.failure().has_value(), "no world failure");
	auto finished = Count{0};
	for (auto const& event : run.events()) {
		if (std::holds_alternative<sched::Finished>(event)) {
			finished += std::get<sched::Finished>(event).usage.generated_tokens == 130 ? 1 : 0;
		}
	}
	ctx.expect_gt(pauses(run), Count{0});
	ctx.expect_eq(finished, Count{3});
}

/** A queued request cancelled before it runs leaves at the next plan, never admitted. */
auto queued_cancel_leaves(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{5, world::Waits::Impossible};
	auto handles = std::vector<sched::RequestHandle>{};
	for (auto index = Count{0}; index <= model::slots; ++index) {
		auto const submitted = run.submit(tokens, script(distinct(100 + (index * 37), 8), {}, 50, index));
		if (!ctx.expect(submitted.has_value(), "submit queued request")) {
			return;
		}
		handles.push_back(submitted->request);
	}
	if (!ctx.expect(run.step(), "first step executes")) {
		return;
	}
	auto const last = handles.back();
	run.cancel(last);
	if (!ctx.expect(run.step(), "step after cancel executes")) {
		return;
	}
	auto const ended = run.finished(last);
	auto const admitted = std::ranges::any_of(admissions(run), [&](sched::Admitted const& each) { return each.request == last; });
	ctx.expect(ended.has_value() && std::holds_alternative<sched::Cancelled>(ended->ending), "cancelled request ends as Cancelled");
	ctx.expect(!admitted, "cancelled queued request was never admitted");
	ctx.expect(drain(run), "remaining requests drain");
	ctx.expect(!run.failure().has_value(), "no world failure");
}

/**
 * A request cancelled while its cycle runs keeps its slot until that cycle settles, then leaves with its state cached:
 * the cycle's tokens are reported, and the state after every token but the last is in the cache.
 */
auto running_cancel_releases_at_boundary(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{6, world::Waits::Possible};
	auto const prompt = distinct(300, 20);
	auto const submitted = run.submit(tokens, script(prompt, {}, 60, 7));
	if (!ctx.expect(submitted.has_value(), "submit running request")) {
		return;
	}
	for (auto round = 0; round < 6; ++round) {
		if (!ctx.expect(run.step(), "step progresses")) {
			return;
		}
	}
	if (!ctx.expect(run.plan(), "plan starts next cycle")) {
		return;
	}
	run.cancel(submitted->request);
	auto const finishing = std::ranges::any_of(run.scheduler().facts().slots,
	                                           [](sched::SlotFacts const& slot) { return std::holds_alternative<sched::Finishing>(slot); });
	auto const before = run.finished(submitted->request).has_value();
	run.settle();
	auto const ended = run.finished(submitted->request);
	auto const vacant = std::ranges::all_of(run.scheduler().facts().slots,
	                                        [](sched::SlotFacts const& slot) { return std::holds_alternative<sched::Vacant>(slot); });
	auto reported = prompt;
	reported.append_range(run.delivered(submitted->request));
	// The cycle it was cancelled in reported its tokens too, and the state after all of them but the last is cached.
	reported.pop_back();
	auto const kept = ended.and_then([](sched::Finished const& finished) -> std::optional<sched::Kept> {
		auto const cancelled = engine::core::alternative<sched::Cancelled>(finished.ending);
		return cancelled.and_then([](sched::Cancelled const& each) {
			return engine::core::alternative<sched::Kept>(each.state).transform([](sched::Kept const& state) { return state; });
		});
	});
	auto const cached =
	    std::ranges::any_of(run.scheduler().cache().entries(), [&](auto const& entry) { return entry.tokens == reported; });
	ctx.expect(finishing, "slot transitions to Finishing during in-flight cancel");
	ctx.expect(!before, "request not finished before settle");
	ctx.expect(kept.has_value(), "cancelled request keeps state");
	if (kept) {
		ctx.expect_eq(kept->sequence, reported);
	}
	ctx.expect(vacant, "all slots vacant after settle");
	ctx.expect(cached, "reported state is cached");
	ctx.expect(!run.failure().has_value(), "no world failure");
}

/**
 * Forks of one stored response: a finished request leaves its sequence, the cache holds the state after all of it but
 * its last token, and many requests whose prompts continue that sequence all resume there, sharing its kv blocks
 * (one table reference per fork, beside the cache's own) and reading none of the shared part again.
 */
auto forks_share_a_stored_response(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{10, world::Waits::Possible};
	if (!ctx.expect(run.submit(tokens, script(distinct(40, 30), {}, 7, 99)).has_value() && drain(run), "initial request drains")) {
		return;
	}
	auto const ended = run.events().back();
	if (!ctx.expect(std::holds_alternative<sched::Finished>(ended) &&
	                    std::holds_alternative<sched::Truncated>(std::get<sched::Finished>(ended).ending),
	                "initial request finishes as Truncated")) {
		return;
	}
	auto const stored = std::get<sched::Truncated>(std::get<sched::Finished>(ended).ending).sequence;
	auto const closed = std::vector<Token>{stored.begin(), stored.end() - 1};
	ctx.expect(std::ranges::any_of(run.scheduler().cache().entries(), [&](auto const& entry) { return entry.tokens == closed; }),
	           "closed prefix is cached");
	constexpr auto forks = model::slots - 2;
	auto const first = run.cycles().size();
	auto const before = admissions(run).size();
	for (auto index = Count{0}; index < forks; ++index) {
		auto prompt = stored;
		prompt.append_range(distinct(700 + (index * 11), 5));
		if (!ctx.expect(run.submit(tokens, script(std::move(prompt), {}, 3, 200 + index)).has_value(), "submit fork")) {
			return;
		}
	}
	if (!ctx.expect(run.plan(), "plan admits forks")) {
		return;
	}
	// Every fork holds the stored sequence's whole blocks in its table: the same blocks, referenced once per fork.
	auto const& pool = run.scheduler().pool();
	auto const whole = closed.size() / roomy.block_tokens;
	auto slots = std::vector<kv::Slot>{};
	for (auto index = Count{0}; index < model::slots; ++index) {
		if (pool.table_size(kv::Slot::at(index)) > 0) {
			slots.push_back(kv::Slot::at(index));
		}
	}
	if (ctx.expect_eq(slots.size(), forks)) {
		for (auto entry = Count{0}; entry < whole; ++entry) {
			auto const block = pool.entry(slots.front(), entry);
			ctx.expect(std::ranges::all_of(slots, [&](kv::Slot slot) { return pool.entry(slot, entry) == block; }),
			           "all forks share the same KV block");
			ctx.expect(pool.references(block) == kv::References{.tables = forks, .held = 1},
			           "shared block reference count matches fork count + cache");
		}
	}
	run.settle();
	ctx.expect(drain(run), "forks drain");
	ctx.expect(!run.failure().has_value(), "no world failure");
	auto const resumed = admissions(run);
	ctx.expect_eq(resumed.size(), before + forks);
	ctx.expect(std::ranges::all_of(resumed | std::views::drop(before),
	                               [&](sched::Admitted const& each) { return each.cached == closed.size(); }),
	           "every fork resumed at closed sequence length");
	ctx.expect_eq(prefilled_below(run, closed.size(), first), Count{0});
}

/** A request that ends its turn leaves the turn for replay; one cut off by its limit does not. */
auto stopped_turn_kept_for_replay(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{9, world::Waits::Possible};
	auto prompt = std::vector<Token>{tokenizer::id(tokenizer::Added::im_start)};
	prompt.append_range(distinct(10, 12));
	// A stream that ends its turn at once: every value is a multiple of one.
	auto stopping = world::Script{.prompt = prompt, .marks = {}, .limit = sched::AtMost{.tokens = 10}, .stream = 3, .rarity = 1};
	if (!ctx.expect(run.submit(tokens, std::move(stopping)).has_value() && run.submit(tokens, script(prompt, {}, 2, 4)).has_value(),
	                "both requests submitted")) {
		return;
	}
	ctx.expect(drain(run), "scheduler drains");
	ctx.expect_eq(run.scheduler().replay().pending(), std::size_t{1});
	ctx.expect(!run.failure().has_value(), "no world failure");
}

auto refusals(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	using Scheduler = sched::BasicScheduler<roomy, sched::max_verify_rows, small>;
	auto scheduler = std::make_unique<Scheduler>();
	auto const most = sched::room<roomy>(1);
	auto const submit = [&](Count length, sched::Limit limit) {
		return scheduler->submit(tokens, {.prompt = distinct(0, length), .marks = {}, .sampling = {}, .limit = limit});
	};
	auto const too_long = submit(most + 1, sched::UntilContextFull{});
	auto const too_many = submit(1, sched::AtMost{.tokens = most + 1});
	auto const exactly = submit(1, sched::AtMost{.tokens = most});
	auto const whole = submit(most, sched::UntilContextFull{});
	auto taken = Count{2};
	auto full = std::optional<sched::SubmitError>{};
	while (!full && taken <= sched::max_requests) {
		auto const more = submit(1, sched::AtMost{.tokens = 1});
		if (!more) {
			full = more.error();
		}
		taken += more ? 1 : 0;
	}
	ctx.expect(!too_long.has_value() && std::holds_alternative<sched::PromptTooLong>(too_long.error().cause),
	           "overlong prompt refused as PromptTooLong");
	ctx.expect(!too_many.has_value() && std::holds_alternative<sched::PromptTooLong>(too_many.error().cause),
	           "overlong limit refused as PromptTooLong");
	ctx.expect(exactly.has_value(), "exact room limit accepted");
	ctx.expect(whole.has_value(), "exact context prompt accepted");
	ctx.expect(full.has_value(), "full table refuses further submissions");
	if (full) {
		ctx.expect(std::holds_alternative<sched::Full>(full->cause), "refusal cause is Full");
		ctx.expect_eq(full->retry(), engine::core::Retry::Transient);
	}
	ctx.expect_eq(taken, sched::max_requests);
	ctx.expect_eq(sched::max_requests, Count{128});
}

/** Verifies Solo Wide-64 (64 verify rows / 63 drafts) and per-step adaptive draft depth (0..63) across solo & c=4. */
auto solo_wide64_and_adaptive_draft_depths(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	constexpr auto wide_geom =
	    Geometry{.block_tokens = 4, .pool_blocks = 512, .table_blocks = 128, .snapshot_blocks = 2, .snapshot_capacity = 24};
	auto run = World<wide_geom>{42, world::Waits::Impossible};
	auto const solo = run.submit(tokens, script(distinct(10, 8), {}, 200, 1));
	if (!ctx.expect(solo.has_value(), "solo request submitted")) {
		return;
	}
	// Run prompt prefill chunk(s) until solo enters decoding.
	while (run.plan()) {
		auto const& flight = run.in_flight();
		if (flight && std::holds_alternative<sched::Batch>(*flight)) {
			auto const& batch = std::get<sched::Batch>(*flight);
			ctx.expect_eq(batch.rows.size(), std::size_t{1});
			ctx.expect_eq(batch.verify_rows, Count{64});
			ctx.expect_eq(batch.max_depth, Count{63});
			ctx.expect_eq(batch.rows[0].draft_depth, Count{63});
			run.settle();
			break;
		}
		run.settle();
	}

	// Step through adaptive per-step draft depths cleanly matching engine.spec DraftPlan tiers: 0, 6, 7, 31.
	for (auto const want_depth : std::array<Count, 4>{0, 6, 7, 31}) {
		run.set_draft_depth(solo->request, want_depth);
		if (!ctx.expect(run.plan(), "plan adaptive decode batch")) {
			return;
		}
		auto const& flight = run.in_flight();
		if (flight && ctx.expect(std::holds_alternative<sched::Batch>(*flight), "solo cycle is Batch")) {
			auto const& batch = std::get<sched::Batch>(*flight);
			ctx.expect_eq(batch.rows[0].draft_depth, want_depth);
			ctx.expect_eq(batch.verify_rows, 1 + want_depth);
			ctx.expect_eq(batch.max_depth, want_depth);
		}
		run.settle();
	}

	// Multi-stream c=4 with heterogeneous adaptive draft depths {0, 6, 7, 63 (clamped to fair=15)}.
	run.set_draft_depth(solo->request, 0);
	auto others = std::vector<sched::RequestHandle>{};
	auto constexpr wanted = std::array<Count, 3>{6, 7, 63};
	for (auto i = Count{0}; i < 3; ++i) {
		auto const sub = run.submit(tokens, script(distinct(100 + (i * 50), 8), {}, 150, 10 + i));
		if (!ctx.expect(sub.has_value(), "multi-stream request submitted")) {
			return;
		}
		run.set_draft_depth(sub->request, wanted[i]);
		others.push_back(sub->request);
	}
	auto saw_four = false;
	for (auto step = 0; step < 30 && !saw_four; ++step) {
		if (!run.plan()) {
			break;
		}
		auto const& flight = run.in_flight();
		if (flight) {
			if (auto const* batch = std::get_if<sched::Batch>(&*flight); batch != nullptr && batch->rows.size() == 4) {
				saw_four = true;
				ctx.expect_eq(batch->rows[0].draft_depth, Count{0});
				ctx.expect_eq(batch->rows[1].draft_depth, Count{6});
				ctx.expect_eq(batch->rows[2].draft_depth, Count{7});
				ctx.expect_eq(batch->rows[3].draft_depth, Count{15});
				ctx.expect_eq(batch->verify_rows, Count{1 + 7 + 8 + 16});
				ctx.expect_le(batch->verify_rows, sched::max_verify_rows);
			}
		}
		run.settle();
	}
	ctx.expect(saw_four, "observed 4-stream batch with heterogeneous adaptive depths");
	ctx.expect(drain(run), "wide64 world drains cleanly");
	ctx.expect(!run.failure().has_value(), "no world failure");
}

/**
 * End-to-end `Replay` + `lookup_before`: when Turn 2's replayed assistant turn diverges at token `X` (e.g. a BPE
 * boundary mismatch or client edit), `BasicScheduler::admit` calls `lookup_before(context, X)` and recovers the
 * deepest valid 4-state snapshot strictly `< X` instead of cold prefilling from token 0.
 */
auto replay_divergence_recovers_snapshot_before_mismatch(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{99, world::Waits::Possible};
	auto const im_start = tokenizer::id(tokenizer::Added::im_start);
	auto const im_end = tokenizer::id(tokenizer::Added::im_end);

	auto turn1_prompt = distinct(10, 20);
	turn1_prompt.push_back(im_start);
	turn1_prompt.append_range(distinct(60, 5));
	// Turn 1 runs with SystemEnd at 16 and PromptEnd at 25; its stream stops immediately on im_end.
	auto turn1 = world::Script{
	    .prompt = turn1_prompt,
	    .marks = {.system_end = 16, .last_user_start = std::nullopt, .generation_start = 20},
	    .limit = sched::AtMost{.tokens = 10},
	    .stream = 3,
	    .rarity = 1,
	};
	if (!ctx.expect(run.submit(tokens, std::move(turn1)).has_value() && drain(run), "Turn 1 completes and caches 4-state snapshots")) {
		return;
	}
	ctx.expect_eq(run.scheduler().replay().pending(), std::size_t{1});

	// Turn 2 continues Turn 1's prompt, then has a diverging rendered turn (mismatch at X = turn1_prompt.size()).
	auto turn2_prompt = turn1_prompt;
	turn2_prompt.append_range(distinct(300, 4));
	turn2_prompt.push_back(im_end);
	turn2_prompt.append_range(distinct(400, 5));
	auto const sub2 = run.submit(
	    tokens, script(std::move(turn2_prompt), {.system_end = 16, .last_user_start = std::nullopt, .generation_start = 20}, 4, 88));
	if (!ctx.expect(sub2.has_value() && drain(run), "Turn 2 drains cleanly")) {
		return;
	}
	auto const admitted = admissions(run);
	if (ctx.expect_eq(admitted.size(), std::size_t{2})) {
		// Recovered PromptEnd (turn1_prompt.size() - 1 == 25), strictly < X == 26, instead of cold prefill from 0!
		ctx.expect_eq(admitted[1].cached, turn1_prompt.size() - 1);
	}
	ctx.expect(!run.failure().has_value(), "no world failure");
}

}

auto main(int argc, char** argv) -> int {
	auto loaded = std::optional<tokenizer::Tokenizer>{};
	auto const with_tokens = [&](t::Context& ctx, auto fn) {
		if (!loaded) {
			auto res = tokenizer::load();
			if (!ctx.expect(res.has_value(), "tokenizer image loads")) {
				return;
			}
			loaded.emplace(std::move(*res));
		}
		fn(ctx, *loaded);
	};
	auto suite = t::Suite{"sched.scenarios"};
	suite.add("shared_prefix_prefills_once", [&](t::Context& ctx) { with_tokens(ctx, shared_prefix_prefills_once); });
	suite.add("unshared_prompts_prefill_separately", [&](t::Context& ctx) { with_tokens(ctx, unshared_prompts_prefill_separately); });
	suite.add("cache_gives_way_before_requests", [&](t::Context& ctx) { with_tokens(ctx, cache_gives_way_before_requests); });
	suite.add("latest_request_pauses_and_resumes", [&](t::Context& ctx) { with_tokens(ctx, latest_request_pauses_and_resumes); });
	suite.add("queued_cancel_leaves", [&](t::Context& ctx) { with_tokens(ctx, queued_cancel_leaves); });
	suite.add("running_cancel_releases_at_boundary", [&](t::Context& ctx) { with_tokens(ctx, running_cancel_releases_at_boundary); });
	suite.add("forks_share_stored_response", [&](t::Context& ctx) { with_tokens(ctx, forks_share_a_stored_response); });
	suite.add("stopped_turn_kept_for_replay", [&](t::Context& ctx) { with_tokens(ctx, stopped_turn_kept_for_replay); });
	suite.add("refusals_by_kind", [&](t::Context& ctx) { with_tokens(ctx, refusals); });
	suite.add("solo_wide64_and_adaptive_draft_depths", [&](t::Context& ctx) { with_tokens(ctx, solo_wide64_and_adaptive_draft_depths); });
	suite.add("replay_divergence_recovers_snapshot_before_mismatch",
	          [&](t::Context& ctx) { with_tokens(ctx, replay_divergence_recovers_snapshot_before_mismatch); });
	return suite.run(argc, argv);
}
