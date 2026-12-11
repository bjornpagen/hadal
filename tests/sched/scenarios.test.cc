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

namespace core = engine::core;
namespace kv = engine::kv;
namespace model = engine::model;
namespace sched = engine::sched;
namespace t = engine::testing;
namespace tokenizer = engine::tokenizer;
namespace world = engine::sched_world;

using core::narrow;
using kv::Count;
using kv::Geometry;
using sched::Token;

constexpr auto roomy = Geometry{.block_tokens = 4, .pool_blocks = 400, .table_blocks = 96, .snapshot_blocks = 2, .snapshot_capacity = 24};
constexpr auto snug = Geometry{.block_tokens = 4, .pool_blocks = 56, .table_blocks = 96, .snapshot_blocks = 2, .snapshot_capacity = 12};
constexpr auto small = sched::Tuning{.chunk_tokens = 16, .share = {.numerator = 1, .denominator = 4}};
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

template<class W>
[[nodiscard]] auto drain(W& run) -> bool {
	for (auto round = 0; round < 10'000; ++round) {
		if (!run.step()) { return true; }
	}
	return false;
}

template<class W>
[[nodiscard]] auto admissions(W const& run) -> std::vector<sched::Admitted> {
	auto found = std::vector<sched::Admitted>{};
	for (auto const& e : run.events()) {
		if (auto const a = core::alternative<sched::Admitted>(e)) { found.push_back(*a); }
	}
	return found;
}

template<class W>
[[nodiscard]] auto pauses(W const& run) -> Count {
	return narrow<Count>(std::ranges::count_if(run.events(), [](sched::Event const& e) { return std::holds_alternative<sched::Paused>(e); }));
}

template<class W>
[[nodiscard]] auto prefilled_below(W const& run, Count limit, Count first) -> Count {
	auto total = Count{0};
	for (auto const& cycle : run.cycles().subspan(first)) {
		auto const chunk = core::match(
		    cycle,
		    [](sched::Both const& both) -> std::optional<sched::Chunk> { return both.chunk; },
		    [](sched::Chunk const& c) -> std::optional<sched::Chunk> { return c; },
		    [](sched::Batch const&) -> std::optional<sched::Chunk> { return std::nullopt; });
		if (chunk && chunk->from < limit) { total += std::min(chunk->from + chunk->tokens.size(), limit) - chunk->from; }
	}
	return total;
}

auto shared_prefix_prefills_once(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{1, world::Waits::Possible};
	auto const sys = distinct(100, 40);
	for (auto i = Count{0}; i < 3; ++i) {
		auto prompt = sys;
		prompt.append_range(distinct(500 + (i * 50), 10));
		if (!ctx.expect(run.submit(tokens, script(std::move(prompt), {.system_end = 40}, 5, i)).has_value(), "submit")) { return; }
	}
	ctx.expect(drain(run) && !run.failure(), "drains cleanly");
	auto const adm = admissions(run);
	ctx.expect(adm.size() == 3 && adm[0].cached == 0 && adm[1].cached == 40 && adm[2].cached == 40 && prefilled_below(run, 40, 0) == 40,
	           "shared 40-token prefix prefilled once");
}

auto unshared_prompts_prefill_separately(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{2, world::Waits::Possible};
	for (auto i = Count{0}; i < 3; ++i) {
		auto prompt = distinct(100 + (i * 7), 40);
		prompt.append_range(distinct(500 + (i * 50), 10));
		if (!ctx.expect(run.submit(tokens, script(std::move(prompt), {.system_end = 40}, 5, i)).has_value(), "submit")) { return; }
	}
	ctx.expect(drain(run) && !run.failure() && prefilled_below(run, 40, 0) == 120, "unshared prompts prefill separately");
}

auto cache_gives_way_before_requests(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<snug>{3, world::Waits::Possible};
	for (auto i = Count{0}; i < 4; ++i) {
		if (!ctx.expect(run.submit(tokens, script(distinct(200 + (i * 60), 30), {}, 4, i)).has_value() && drain(run), "seed")) { return; }
	}
	auto const cached = run.scheduler().cache().entries().size();
	auto const free = run.scheduler().pool().free_blocks();
	for (auto i = Count{0}; i < 2; ++i) {
		if (!ctx.expect(run.submit(tokens, script(distinct(600 + (i * 80), 40), {}, 30, 10 + i)).has_value(), "submit")) { return; }
	}
	ctx.expect(drain(run) && !run.failure() && free < 2 * model::divide_up(71, snug.block_tokens) && cached > 0 && pauses(run) == 0,
	           "cache yields blocks before any running request pauses");
}

auto latest_request_pauses_and_resumes(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<snug>{4, world::Waits::Impossible};
	for (auto i = Count{0}; i < 3; ++i) {
		auto const sub = run.submit(tokens, script(distinct(100 + (i * 90), 24), {}, 130, 20 + i));
		if (!ctx.expect(sub.has_value(), "submit")) { return; }
		run.set_draft_depth(sub->request, 4);
	}
	ctx.expect(drain(run) && !run.failure(), "drains cleanly");
	auto const finished = narrow<Count>(std::ranges::count_if(run.events(), [](sched::Event const& e) {
		auto const f = core::alternative<sched::Finished>(e);
		return f && f->usage.generated_tokens == 130;
	}));
	ctx.expect(pauses(run) > 0 && finished == 3, "preempted request pauses and all 3 finish");
}

auto queued_cancel_leaves(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{5, world::Waits::Impossible};
	auto last = sched::RequestHandle{};
	for (auto i = Count{0}; i <= model::slots; ++i) {
		auto const sub = run.submit(tokens, script(distinct(100 + (i * 37), 8), {}, 50, i));
		if (!ctx.expect(sub.has_value(), "submit")) { return; }
		last = sub->request;
	}
	if (!ctx.expect(run.step(), "step 1")) { return; }
	run.cancel(last);
	if (!ctx.expect(run.step(), "step 2")) { return; }
	auto const ended = run.finished(last);
	ctx.expect(ended && std::holds_alternative<sched::Cancelled>(ended->ending) &&
	               std::ranges::none_of(admissions(run), [&](sched::Admitted const& a) { return a.request == last; }) &&
	               drain(run) && !run.failure(),
	           "queued cancelled request leaves never admitted");
}

auto running_cancel_releases_at_boundary(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{6, world::Waits::Possible};
	auto const prompt = distinct(300, 20);
	auto const sub = run.submit(tokens, script(prompt, {}, 60, 7));
	if (!ctx.expect(sub.has_value(), "submit")) { return; }
	for (auto r = 0; r < 6; ++r) { if (!ctx.expect(run.step(), "step")) { return; } }
	if (!ctx.expect(run.plan(), "plan")) { return; }
	run.cancel(sub->request);
	auto const finishing = std::ranges::any_of(run.scheduler().facts().slots, [](sched::SlotFacts const& s) { return std::holds_alternative<sched::Finishing>(s); });
	auto const before = run.finished(sub->request).has_value();
	run.settle();
	auto const ended = run.finished(sub->request);
	auto const vacant = std::ranges::all_of(run.scheduler().facts().slots, [](sched::SlotFacts const& s) { return std::holds_alternative<sched::Vacant>(s); });
	auto reported = prompt;
	reported.append_range(run.delivered(sub->request));
	reported.pop_back();
	auto const kept = ended.and_then([](sched::Finished const& f) -> std::optional<sched::Kept> {
		return core::alternative<sched::Cancelled>(f.ending).and_then([](sched::Cancelled const& c) {
			return core::alternative<sched::Kept>(c.state).transform([](sched::Kept const& k) { return k; });
		});
	});
	ctx.expect(finishing && !before && vacant && kept && kept->sequence == reported &&
	               std::ranges::any_of(run.scheduler().cache().entries(), [&](auto const& e) { return e.tokens == reported; }) && !run.failure(),
	           "in-flight cancel settles to Vacant and caches reported prefix");
}

auto forks_share_stored_response(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{10, world::Waits::Possible};
	if (!ctx.expect(run.submit(tokens, script(distinct(40, 30), {}, 7, 99)).has_value() && drain(run), "initial")) { return; }
	auto const ended = core::alternative<sched::Finished>(run.events().back());
	auto const trunc = ended ? core::alternative<sched::Truncated>(ended->ending) : std::nullopt;
	if (!trunc) { ctx.expect(false, "Truncated"); return; }
	auto const stored = trunc->sequence;
	auto const closed = std::vector<Token>{stored.begin(), stored.end() - 1};
	ctx.expect(std::ranges::any_of(run.scheduler().cache().entries(), [&](auto const& e) { return e.tokens == closed; }), "closed cached");
	constexpr auto forks = model::slots - 2;
	auto const first = run.cycles().size();
	auto const before = admissions(run).size();
	for (auto i = Count{0}; i < forks; ++i) {
		auto prompt = stored;
		prompt.append_range(distinct(700 + (i * 11), 5));
		if (!ctx.expect(run.submit(tokens, script(std::move(prompt), {}, 3, 200 + i)).has_value(), "submit fork")) { return; }
	}
	if (!ctx.expect(run.plan(), "plan forks")) { return; }
	auto const& pool = run.scheduler().pool();
	auto slots = std::vector<kv::Slot>{};
	for (auto i = Count{0}; i < model::slots; ++i) {
		if (pool.table_size(kv::Slot::at(i)) > 0) { slots.push_back(kv::Slot::at(i)); }
	}
	if (ctx.expect_eq(slots.size(), forks)) {
		for (auto e = Count{0}; e < closed.size() / roomy.block_tokens; ++e) {
			auto const block = pool.entry(slots.front(), e);
			ctx.expect(std::ranges::all_of(slots, [&](kv::Slot s) { return pool.entry(s, e) == block; }) &&
			               pool.references(block) == kv::References{.tables = forks, .held = 1},
			           "all forks share exact KV block with refcount == forks + cache");
		}
	}
	run.settle();
	auto const resumed = admissions(run);
	ctx.expect(drain(run) && !run.failure() && resumed.size() == before + forks &&
	               std::ranges::all_of(resumed | std::views::drop(before), [&](sched::Admitted const& a) { return a.cached == closed.size(); }) &&
	               prefilled_below(run, closed.size(), first) == 0,
	           "all forks resume at closed length with zero re-prefill");
}

auto stopped_turn_kept_for_replay(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto run = World<roomy>{9, world::Waits::Possible};
	auto prompt = std::vector<Token>{tokenizer::id(tokenizer::Added::im_start)};
	prompt.append_range(distinct(10, 12));
	auto stopping = world::Script{.prompt = prompt, .marks = {}, .limit = sched::AtMost{.tokens = 10}, .stream = 3, .rarity = 1};
	ctx.expect(run.submit(tokens, std::move(stopping)).has_value() && run.submit(tokens, script(prompt, {}, 2, 4)).has_value() &&
	               drain(run) && !run.failure() && run.scheduler().replay().pending() == 1,
	           "stopped turn kept for replay, truncated not");
}

auto refusals(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	auto scheduler = std::make_unique<sched::BasicScheduler<roomy, sched::max_verify_rows, small>>(model::KvFormat::Bf16);
	auto const most = sched::room<roomy>(1);
	auto const submit = [&](Count len, sched::Limit lim) {
		return scheduler->submit(tokens, {.prompt = distinct(0, len), .marks = {}, .sampling = {}, .limit = lim});
	};
	auto const too_long = submit(most + 1, sched::UntilContextFull{});
	auto const too_many = submit(1, sched::AtMost{.tokens = most + 1});
	ctx.expect(!too_long && std::holds_alternative<sched::PromptTooLong>(too_long.error().cause) && !too_many &&
	               std::holds_alternative<sched::PromptTooLong>(too_many.error().cause) &&
	               submit(1, sched::AtMost{.tokens = most}).has_value() && submit(most, sched::UntilContextFull{}).has_value(),
	           "prompt room boundary enforced exactly");
	auto taken = Count{2};
	auto full = std::optional<sched::SubmitError>{};
	while (!full && taken <= sched::max_requests) {
		if (auto const more = submit(1, sched::AtMost{.tokens = 1}); !more) { full = more.error(); } else { taken += 1; }
	}
	ctx.expect(full && std::holds_alternative<sched::Full>(full->cause) && full->retry() == core::Retry::Transient &&
	               taken == sched::max_requests && sched::max_requests == 128,
	           "full request table refuses with Transient Full at 128");
}

auto solo_wide64_and_adaptive_draft_depths(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	constexpr auto wide_geom =
	    Geometry{.block_tokens = 4, .pool_blocks = 512, .table_blocks = 128, .snapshot_blocks = 2, .snapshot_capacity = 24};
	auto run = World<wide_geom>{42, world::Waits::Impossible};
	auto const solo = run.submit(tokens, script(distinct(10, 8), {}, 200, 1));
	if (!ctx.expect(solo.has_value(), "solo submit")) { return; }
	while (run.plan()) {
		if (auto const& f = run.in_flight(); f) {
			if (auto const b = core::alternative<sched::Batch>(*f)) {
				ctx.expect(b->rows.size() == 1 && b->verify_rows == 64 && b->max_depth == 63 && b->rows[0].draft_depth == 63, "Solo Wide-64");
				run.settle();
				break;
			}
		}
		run.settle();
	}
	for (auto const want : std::array<Count, 4>{0, 6, 7, 31}) {
		run.set_draft_depth(solo->request, want);
		if (!ctx.expect(run.plan(), "plan")) { return; }
		if (auto const& f = run.in_flight(); f) {
			auto const b = core::alternative<sched::Batch>(*f);
			ctx.expect(b && b->rows[0].draft_depth == want && b->verify_rows == 1 + want && b->max_depth == want, "adaptive depth honored");
		}
		run.settle();
	}
	run.set_draft_depth(solo->request, 0);
	for (auto const [i, want] : std::views::enumerate(std::array<Count, 3>{6, 7, 63})) {
		auto const sub = run.submit(tokens, script(distinct(100 + (narrow<Count>(i) * 50), 8), {}, 150, 10 + narrow<Count>(i)));
		if (!ctx.expect(sub.has_value(), "submit")) { return; }
		run.set_draft_depth(sub->request, want);
	}
	auto saw_four = false;
	for (auto step = 0; step < 30 && !saw_four && run.plan(); ++step) {
		if (auto const& f = run.in_flight(); f) {
			if (auto const b = core::alternative<sched::Batch>(*f); b && b->rows.size() == 4) {
				saw_four = true;
				ctx.expect(b->rows[0].draft_depth == 0 && b->rows[1].draft_depth == 6 && b->rows[2].draft_depth == 7 &&
				               b->rows[3].draft_depth == 15 && b->verify_rows == 32 && b->verify_rows <= sched::max_verify_rows,
				           "c=4 heterogeneous adaptive depths clamped to fair share");
			}
		}
		run.settle();
	}
	ctx.expect(saw_four && drain(run) && !run.failure(), "c=4 Wide-64 drained cleanly");
}

auto replay_divergence_recovers_snapshot_before_mismatch(t::Context& ctx, tokenizer::Tokenizer const& tokens) -> void {
	for (auto const fmt : {model::KvFormat::Bf16, model::KvFormat::Fp8E4m3}) {
		auto run = World<roomy>{99, world::Waits::Possible, fmt};
		auto turn1_prompt = distinct(10, 20);
		turn1_prompt.push_back(tokenizer::id(tokenizer::Added::im_start));
		turn1_prompt.append_range(distinct(60, 5));
		auto turn1 = world::Script{.prompt = turn1_prompt, .marks = {.system_end = 16, .generation_start = 20}, .limit = sched::AtMost{.tokens = 10}, .stream = 3, .rarity = 1};
		if (!ctx.expect(run.submit(tokens, std::move(turn1)).has_value() && drain(run), "Turn 1")) { return; }
		ctx.expect(run.scheduler().replay().pending() == 1 && run.scheduler().cache().kv_format() == fmt, "pending replay + active KvFormat");
		auto turn2 = turn1_prompt;
		turn2.append_range(distinct(300, 4));
		turn2.push_back(tokenizer::id(tokenizer::Added::im_end));
		turn2.append_range(distinct(400, 5));
		if (!ctx.expect(run.submit(tokens, script(std::move(turn2), {.system_end = 16, .generation_start = 20}, 4, 88)).has_value() && drain(run), "Turn 2")) { return; }
		auto const adm = admissions(run);
		ctx.expect(adm.size() == 2 && adm[1].cached == turn1_prompt.size() - 1 && !run.failure(), "recovers PromptEnd strictly < divergence X");
	}
}

}

auto main(int argc, char** argv) -> int {
	auto loaded = std::optional<tokenizer::Tokenizer>{};
	auto suite = t::Suite{"sched.scenarios"};
	auto const add = [&](std::string_view name, auto fn) {
		suite.add(name, [&, fn](t::Context& ctx) {
			if (!loaded) {
				auto res = tokenizer::load();
				if (!ctx.expect(res.has_value(), "tokenizer loads")) { return; }
				loaded.emplace(std::move(*res));
			}
			fn(ctx, *loaded);
		});
	};
	add("shared_prefix_prefills_once", shared_prefix_prefills_once);
	add("unshared_prompts_prefill_separately", unshared_prompts_prefill_separately);
	add("cache_gives_way_before_requests", cache_gives_way_before_requests);
	add("latest_request_pauses_and_resumes", latest_request_pauses_and_resumes);
	add("queued_cancel_leaves", queued_cancel_leaves);
	add("running_cancel_releases_at_boundary", running_cancel_releases_at_boundary);
	add("forks_share_stored_response", forks_share_stored_response);
	add("stopped_turn_kept_for_replay", stopped_turn_kept_for_replay);
	add("refusals_by_kind", refusals);
	add("solo_wide64_and_adaptive_draft_depths", solo_wide64_and_adaptive_draft_depths);
	add("replay_divergence_recovers_snapshot_before_mismatch", replay_divergence_recovers_snapshot_before_mismatch);
	return suite.run(argc, argv);
}
