// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sched_world;

import std;
import engine.core;
import engine.kv;
import engine.kv_fake;
import engine.model;
import engine.prefix;
import engine.sampling;
import engine.sched;
import engine.tokenizer;

/** Oracle harness around `BasicScheduler<G, VerifyRows, T>` and `FakeDevice<G>` checking cycle, event, and pool invariants. */
namespace engine::sched_world {

using kv::Count;
using kv::Geometry;
using kv::Slot;
using sched::RequestHandle;
using sched::Token;

export using kv_fake::chain_of;

inline constexpr Token end_of_turn = tokenizer::id(tokenizer::Added::im_end);
export inline constexpr Token token_range = 1000;

[[nodiscard]] constexpr auto mix(std::uint64_t value) -> std::uint64_t { return core::splitmix64(value + 0x9e37'79b9'7f4a'7c15ULL); }

export struct Script { std::vector<Token> prompt; sched::Marks marks; sched::Limit limit; std::uint64_t stream; std::uint64_t rarity; };

export [[nodiscard]] auto generated(Script const& script, Count index) -> Token {
	auto const value = mix(script.stream ^ mix(index));
	return value % script.rarity == 0 ? end_of_turn : core::narrow<Token>(value % token_range);
}

export struct Reached {
	Count cycles; Count batches; Count chunks; Count shared_cycles; Count hits; Count pauses;
	Count stops; Count lengths; Count cancels; Count out_of_pool; Count most_live; Count chunk_positions;

	constexpr auto operator+=(Reached const& r) -> Reached& {
		cycles += r.cycles; batches += r.batches; chunks += r.chunks; shared_cycles += r.shared_cycles;
		hits += r.hits; pauses += r.pauses; stops += r.stops; lengths += r.lengths;
		cancels += r.cancels; out_of_pool += r.out_of_pool; most_live = std::max(most_live, r.most_live);
		chunk_positions += r.chunk_positions;
		return *this;
	}
};

enum class Fate : std::uint8_t { Running, Cancelled };

struct Tracked {
	Script script; Count prompt_tokens; Count limit; std::uint64_t arrival;
	std::vector<Token> delivered; std::optional<sched::Finished> finished; Fate fate;
};

struct Round { bool earliest; };
export enum class Waits : std::uint8_t { Possible, Impossible };

export template<Geometry G, Count VerifyRows, sched::Tuning T>
class World {
public:
	using Scheduler = sched::BasicScheduler<G, VerifyRows, T>;

	World(std::uint64_t seed, Waits waits) : World{seed, waits, model::KvFormat::Bf16} {}

	World(std::uint64_t seed, Waits waits, model::KvFormat kv_format)
	    : kv_format_{kv_format}, waits_{waits}, scheduler_{std::make_unique<Scheduler>(kv_format)},
	      device_{std::make_unique<kv_fake::FakeDevice<G>>()}, rng_{seed} {}

	auto set_draft_depth(RequestHandle request, Count depth) -> void { scheduler_->set_draft_depth(request, depth); }

	auto submit(Script script) -> core::Result<sched::Submitted, sched::SubmitError> {
		auto submitted = scheduler_->submit(
		    {.prompt = script.prompt, .marks = script.marks, .sampling = sampling::Params{sampling::Greedy{}}, .limit = script.limit});
		if (!submitted) { return submitted; }
		expect(submitted->prompt_tokens == script.prompt.size(), "prompt keeps its length");
		auto const limit = core::match(
		    script.limit, [&](sched::UntilContextFull) { return sched::room<G>(script.prompt.size()); },
		    [](sched::AtMost m) { return m.tokens; });
		tracked_.emplace(submitted->request.bits, Tracked{.script = std::move(script), .prompt_tokens = submitted->prompt_tokens, .limit = limit, .arrival = ++arrivals_, .delivered = {}, .finished = std::nullopt, .fate = Fate::Running});
		return submitted;
	}

	auto cancel(RequestHandle request) -> void {
		if (auto const found = tracked_.find(request.bits); found != tracked_.end() && !found->second.finished) { found->second.fate = Fate::Cancelled; }
		scheduler_->cancel(request);
	}

	[[nodiscard]] auto plan() -> bool {
		auto planned = scheduler_->plan(*device_);
		observe(planned.events);
		if (!planned.cycle) { expect(live_.empty(), "no cycle only when no request is live"); return false; }
		check_cycle(*planned.cycle);
		flight_ = std::move(planned.cycle);
		return true;
	}

	auto settle() -> void {
		core::invariant(flight_.has_value());
		auto const done = run(*flight_);
		account(done);
		flight_.reset();
		observe(scheduler_->settle(*device_, done));
		check_state();
	}

	[[nodiscard]] auto step() -> bool { if (!plan()) { return false; } settle(); return true; }
	[[nodiscard]] auto in_flight() const -> std::optional<sched::Cycle> const& { return flight_; }
	[[nodiscard]] auto finished(RequestHandle req) const -> std::optional<sched::Finished> { return tracked(req).finished; }
	[[nodiscard]] auto delivered(RequestHandle req) const -> std::span<Token const> { return tracked(req).delivered; }
	[[nodiscard]] auto all_finished() const -> bool { return std::ranges::all_of(tracked_, [](auto const& e) { return e.second.finished.has_value(); }); }
	[[nodiscard]] auto events() const -> std::span<sched::Event const> { return events_; }
	[[nodiscard]] auto cycles() const -> std::span<sched::Cycle const> { return cycles_; }
	[[nodiscard]] auto scheduler() const -> Scheduler const& { return *scheduler_; }
	[[nodiscard]] auto failure() const -> std::optional<std::string> const& { return failure_; }
	[[nodiscard]] auto reached() const -> Reached { return reached_; }

	auto check_outcomes() -> void {
		for (auto const& [bits, e] : tracked_) {
			expect(e.finished && (e.fate == Fate::Cancelled || !std::holds_alternative<sched::Cancelled>(e.finished->ending)),
			       "every request finishes and only cancelled requests end Cancelled");
		}
		expect(scheduler_->facts().queued == 0, "nothing is left queued");
	}

private:
	struct Live { std::uint64_t bits; std::uint64_t stamp; };

	auto expect(bool holds, std::string_view what) -> void { if (!holds && !failure_) { failure_ = std::string{what}; } }

	[[nodiscard]] auto tracked(this auto&& self, RequestHandle req) -> auto& {
		auto const found = self.tracked_.find(req.bits);
		core::invariant(found != self.tracked_.end());
		return found->second;
	}

	[[nodiscard]] auto expected(RequestHandle req, Count pos) const -> Token {
		auto const& e = tracked(req);
		return pos < e.prompt_tokens ? e.script.prompt[pos] : generated(e.script, pos - e.prompt_tokens);
	}

	[[nodiscard]] auto expected_prefix(RequestHandle req, Count len) const -> std::vector<Token> {
		auto seq = std::vector<Token>(len);
		for (auto pos = Count{0}; pos < len; ++pos) { seq[pos] = expected(req, pos); }
		return seq;
	}

	[[nodiscard]] auto points(RequestHandle req) const -> std::vector<Count> {
		auto const& e = tracked(req);
		auto out = std::vector<Count>{e.prompt_tokens - 1};
		for (auto const m : {e.script.marks.system_end, e.script.marks.last_user_start, e.script.marks.generation_start}) {
			if (m && *m > 0) { out.push_back(*m); }
		}
		return out;
	}

	auto observe(std::span<sched::Event const> events) -> void {
		for (auto const& event : events) {
			events_.push_back(event);
			core::match(
			    event,
			    [&](sched::Admitted const& a) {
				    auto& e = tracked(a.request);
				    expect(!e.finished && !std::ranges::contains(live_, a.request.bits, &Live::bits), "admitted queued & unfinished");
				    live_.push_back({.bits = a.request.bits, .stamp = ++admissions_});
				    if (waits_ == Waits::Impossible && resumes_) { expect(*resumes_ == a.request.bits, "paused resumes first"); }
				    resumes_.reset();
				    reached_.hits += a.cached > 0 ? 1 : 0;
				    reached_.most_live = std::max(reached_.most_live, live_.size());
				    expect(live_.size() <= model::slots, "at most one request per slot");
			    },
			    [&](sched::Generated const& g) {
				    auto& e = tracked(g.request);
				    expect(!e.finished && !g.tokens.empty(), "unfinished request reports tokens");
				    for (auto const tok : g.tokens) {
					    expect(tok == generated(e.script, e.delivered.size()) && !sched::ends_turn(tok), "exact non-terminal stream");
					    e.delivered.push_back(tok);
				    }
				    expect(e.delivered.size() <= e.limit, "delivered within limit");
			    },
			    [&](sched::Paused const& p) {
				    auto const found = std::ranges::find(live_, p.request.bits, &Live::bits);
				    if (found == live_.end()) { return expect(false, "paused request was running"); }
				    expect(std::ranges::all_of(live_, [&](Live const& o) { return o.stamp <= found->stamp; }), "pauses latest-admitted");
				    live_.erase(found);
				    reached_.pauses += 1;
				    resumes_ = p.request.bits;
			    },
			    [&](sched::Finished const& fin) {
				    auto& e = tracked(fin.request);
				    expect(!e.finished && fin.usage.prompt_tokens == e.prompt_tokens, "finishes once with prompt_tokens");
				    auto const found = std::ranges::find(live_, fin.request.bits, &Live::bits);
				    auto const alone = found != live_.end() && live_.size() == 1;
				    if (found != live_.end()) { live_.erase(found); }
				    e.finished = fin;
				    if (resumes_ == fin.request.bits) { resumes_.reset(); }
				    auto const n = e.delivered.size();
				    auto seq = e.script.prompt;
				    seq.append_range(e.delivered);
				    core::match(
				        fin.ending,
				        [&](sched::Stopped const& s) {
					        reached_.stops += 1;
					        seq.push_back(end_of_turn);
					        expect(fin.usage.generated_tokens == n + 1 && generated(e.script, n) == end_of_turn &&
					                   fin.usage.generated_tokens <= e.limit && s.sequence == seq,
					               "stopped matches stream");
				        },
				        [&](sched::Truncated const& tr) {
					        reached_.lengths += 1;
					        expect(fin.usage.generated_tokens == n && tr.sequence == seq, "truncated matches delivered");
					        if (n < e.limit) { reached_.out_of_pool += 1; expect(alone, "ends short only when alone"); }
				        },
				        [&](sched::Cancelled const& c) {
					        reached_.cancels += 1;
					        expect(e.fate == Fate::Cancelled && fin.usage.generated_tokens == n, "cancelled matches fate");
					        if (auto const k = core::alternative<sched::Kept>(c.state)) {
						        expect(!k->sequence.empty() && k->sequence.size() < seq.size() && std::ranges::starts_with(seq, k->sequence),
						               "cancelled keeps proper prefix");
					        }
				        });
			    });
		}
	}

	auto check_cycle(sched::Cycle const& cycle) -> void {
		cycles_.push_back(cycle);
		auto const facts = scheduler_->facts();
		auto const check_batch = [&](sched::Batch const& batch) {
			auto const rows = batch.rows.size();
			auto const fair = sched::max_drafts_per_slot(rows, VerifyRows);
			auto const decoding = core::narrow<Count>(
			    std::ranges::count_if(facts.slots, [](sched::SlotFacts const& s) { return std::holds_alternative<sched::Decoding>(s); }));
			expect(rows >= 1 && batch.verify_rows <= VerifyRows && decoding == rows, "batch covers decoding slots within budget");
			auto sum_rows = Count{0};
			auto seen_max = Count{0};
			auto prev = std::optional<Count>{};
			for (auto const& row : batch.rows) {
				auto const state = core::alternative<sched::Decoding>(facts.slots[row.slot.index()]);
				expect((!prev || *prev < row.slot.index()) && row.draft_depth <= fair && row.draft_depth <= sched::max_draft_depth &&
				           state && state->request == row.request &&
				           row.position + 1 == state->prompt_tokens + state->generated_tokens && row.token == expected(row.request, row.position),
				       "row matches decoding slot, order, draft cap, and token");
				prev = row.slot.index();
				sum_rows += 1 + row.draft_depth;
				seen_max = std::max(seen_max, row.draft_depth);
			}
			expect(sum_rows == batch.verify_rows && seen_max == batch.max_depth, "batch totals match rows");
		};
		auto const check_chunk = [&](sched::Chunk const& chunk) {
			auto const state = core::alternative<sched::Prefilling>(facts.slots[chunk.slot.index()]);
			if (!state || state->request != chunk.request) { return expect(false, "chunk belongs to prefilling slot"); }
			auto const end = chunk.from + chunk.tokens.size();
			expect(!chunk.tokens.empty() && chunk.tokens.size() <= T.chunk_tokens && chunk.from == state->prefilled_tokens &&
			           end <= state->prompt_tokens && (chunk.read == sched::Read::Last) == (end == state->prompt_tokens),
			       "chunk bounds and Read::Last match");
			for (auto const pt : points(chunk.request)) { expect(pt <= chunk.from || pt >= end, "chunk stops at snapshot points"); }
			for (auto const [off, tok] : std::views::enumerate(chunk.tokens)) {
				expect(tok == expected(chunk.request, chunk.from + core::narrow<Count>(off)), "chunk feeds sequence tokens");
			}
			reached_.chunk_positions += chunk.tokens.size();
			auto earliest = true;
			for (auto const& slot : facts.slots) {
				if (auto const pref = core::alternative<sched::Prefilling>(slot)) {
					earliest = earliest && tracked(pref->request).arrival >= tracked(chunk.request).arrival;
				}
			}
			if (last_round_ && !last_round_->earliest) { expect(earliest, "every second round picks longest-waiting"); }
			last_round_ = {.earliest = earliest};
		};
		core::match(
		    cycle, [&](sched::Batch const& b) { check_batch(b); },
		    [&](sched::Chunk const& c) {
			    expect(std::ranges::none_of(facts.slots, [](sched::SlotFacts const& s) { return std::holds_alternative<sched::Decoding>(s); }),
			           "chunk runs alone only when nothing decodes");
			    check_chunk(c);
		    },
		    [&](sched::Both const& both) {
			    check_batch(both.batch);
			    check_chunk(both.chunk);
			    expect(std::ranges::none_of(both.batch.rows, [&](sched::Row const& r) { return r.slot == both.chunk.slot; }) &&
			               core::narrow<std::int64_t>(T.share.denominator - T.share.numerator) * window_prefill.count() <=
			                   core::narrow<std::int64_t>(T.share.numerator) * window_decode.count(),
			           "chunk slot not decoding and respects share");
		    });
	}

	[[nodiscard]] auto run_batch(sched::Batch const& batch) -> sched::BatchDone {
		auto done = sched::BatchDone{.rows = {}, .took = std::chrono::milliseconds{20}};
		for (auto const& row : batch.rows) {
			auto const& e = tracked(row.request);
			expect(device_->state(row.slot) == kv_fake::chain_of(expected_prefix(row.request, row.position)) &&
			           row.most >= 1 && row.most <= 1 + row.draft_depth &&
			           row.most == std::min(1 + row.draft_depth, e.limit - (row.position + 1 - e.prompt_tokens)),
			       "decoding state and row.most match");
			auto const drawn = 1 + core::narrow<Count>(rng_() % (1 + std::min(row.draft_depth, sched::max_draft_depth)));
			auto res = sched::Accepted{.tokens = {}, .drafted_count = row.draft_depth, .accepted_drafts = 0};
			auto read = std::vector<Token>{row.token};
			while (res.tokens.size() < std::min(drawn, row.most)) {
				auto const tok = generated(e.script, row.position + 1 + res.tokens.size() - e.prompt_tokens);
				res.tokens.push_back(tok);
				if (sched::ends_turn(tok)) { break; }
			}
			res.accepted_drafts = std::min(drawn - 1, res.tokens.size());
			read.append_range(std::span{res.tokens}.first(res.tokens.size() - 1));
			auto const chain = device_->write_chain(row.slot, row.position, read, device_->state(row.slot));
			device_->scribble_drafts(row.slot, row.position + res.tokens.size(), sched::verify_extent(row.position, row.draft_depth), chain);
			device_->set_state(row.slot, chain);
			done.rows.push_back(std::move(res));
		}
		return done;
	}

	[[nodiscard]] auto run_chunk(sched::Chunk const& chunk) -> sched::ChunkDone {
		auto const start = chunk.from == 0 ? kv_fake::empty_chain : device_->state(chunk.slot);
		expect(start == kv_fake::chain_of(expected_prefix(chunk.request, chunk.from)), "prefilling state matches");
		device_->set_state(chunk.slot, device_->write_chain(chunk.slot, chunk.from, chunk.tokens, start));
		auto const end = chunk.from + chunk.tokens.size();
		auto const sampled = chunk.read == sched::Read::Last
		                         ? std::optional{generated(tracked(chunk.request).script, end - tracked(chunk.request).prompt_tokens)}
		                         : std::nullopt;
		return {.sampled = sampled, .took = std::chrono::microseconds{625} * core::narrow<std::int64_t>(chunk.tokens.size())};
	}

	[[nodiscard]] auto run(sched::Cycle const& cycle) -> sched::Done {
		return core::match(
		    cycle, [&](sched::Batch const& b) -> sched::Done { return run_batch(b); },
		    [&](sched::Chunk const& c) -> sched::Done { return run_chunk(c); },
		    [&](sched::Both const& both) -> sched::Done {
			    auto b = run_batch(both.batch);
			    return sched::BothDone{.batch = std::move(b), .chunk = run_chunk(both.chunk)};
		    });
	}

	auto account(sched::Done const& done) -> void {
		reached_.cycles += 1;
		core::match(
		    done, [&](sched::BatchDone const& b) { reached_.batches += 1; window_decode += b.took; },
		    [&](sched::ChunkDone const&) { reached_.chunks += 1; window_prefill = {}; window_decode = {}; },
		    [&](sched::BothDone const& both) {
			    reached_.batches += 1; reached_.chunks += 1; reached_.shared_cycles += 1;
			    window_prefill += both.chunk.took; window_decode += both.batch.took;
		    });
	}

	auto check_state() -> void {
		expect(device_->violations().empty(), "device sees only well-formed commands");
		auto const& pool = scheduler_->pool();
		auto const facts = scheduler_->facts();
		auto blocks = std::set<std::uint64_t>{};
		for (auto i = Count{0}; i < model::slots; ++i) {
			auto const slot = Slot::at(i);
			auto const table = kv_fake::table_of(pool, slot);
			for (auto const h : table) { blocks.insert(h.bits); }
			auto const live = core::match(
			    facts.slots[i],
			    [](sched::Prefilling const& r) -> std::optional<std::pair<RequestHandle, Count>> { return std::pair{r.request, r.prefilled_tokens}; },
			    [](sched::Decoding const& w) -> std::optional<std::pair<RequestHandle, Count>> { return std::pair{w.request, w.prompt_tokens + w.generated_tokens - 1}; },
			    [](auto const&) -> std::optional<std::pair<RequestHandle, Count>> { return std::nullopt; });
			if (!live) { expect(std::holds_alternative<sched::Finishing>(facts.slots[i]) || table.empty(), "vacant slot empty"); continue; }
			auto const [req, read] = *live;
			auto const seq = expected_prefix(req, read);
			expect(table.size() * G.block_tokens >= read && device_->table_matches(pool, slot) &&
			           device_->reads_chain(pool, table, seq) && (read == 0 || device_->state(slot) == kv_fake::chain_of(seq)),
			       "live slot table, kv, and state match");
		}
		auto const entries = scheduler_->cache().entries();
		for (auto const& e : entries) {
			for (auto const h : e.blocks) { blocks.insert(h.bits); }
			auto const meta = kv::SnapshotState::for_tokens(e.tokens, kv_format_, model::GdnStateFormat::Fp32);
			expect(device_->reads_chain(pool, e.blocks, e.tokens) &&
			           device_->snapshot_matches(pool, e.snapshot, kv_fake::chain_of(e.tokens), meta),
			       "cached prefix and 4-state snapshot intact");
		}
		expect(pool.snapshots() == entries.size() && pool.free_blocks() + blocks.size() + entries.size() * G.snapshot_blocks == G.pool_blocks &&
		           facts.pool.used_blocks + facts.pool.cached_blocks + pool.free_blocks() == G.pool_blocks,
		       "blocks and status are conserved");
	}

	model::KvFormat kv_format_;
	Waits waits_;
	std::optional<std::uint64_t> resumes_;
	std::unique_ptr<Scheduler> scheduler_;
	std::unique_ptr<kv_fake::FakeDevice<G>> device_;
	std::mt19937_64 rng_;
	std::map<std::uint64_t, Tracked> tracked_;
	std::vector<Live> live_;
	std::optional<sched::Cycle> flight_;
	std::vector<sched::Event> events_;
	std::vector<sched::Cycle> cycles_;
	std::optional<Round> last_round_;
	std::chrono::nanoseconds window_prefill{0};
	std::chrono::nanoseconds window_decode{0};
	std::uint64_t arrivals_ = 0;
	std::uint64_t admissions_ = 0;
	std::optional<std::string> failure_;
	Reached reached_{};
};

}
