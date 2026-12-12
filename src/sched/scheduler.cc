// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sched:scheduler;

import std;
import engine.core;
import engine.handle;
import engine.kv;
import engine.model;
import engine.prefix;
import engine.sampling;
import :types;

namespace engine::sched {

export template<kv::Geometry G>
[[nodiscard]] constexpr auto room(Count prompt) -> Count {
	auto const longest = kv::table_positions(G);
	return prompt < longest ? longest - prompt : 0;
}

export struct Planned {
	std::optional<Cycle> cycle;
	std::vector<Event> events;
};

enum class Wanted : std::uint8_t { Run, End };
enum class Reason : std::uint8_t { Stop, Length, Cancelled };

struct Request {
	std::vector<Token> context;
	Count prompt_tokens;
	prefix::Points points;
	sampling::Rule rule;
	Count draft_depth;
	Count limit;
	std::optional<Count> parked;
	std::optional<Count> cached;
	std::uint64_t arrival;
	std::optional<std::uint64_t> admitted;
	Wanted wanted;
};

struct Idle {};
struct Reading {
	RequestHandle request;
	Count read;
};
struct Writing {
	RequestHandle request;
};
struct Leaving {
	RequestHandle request;
	Count read;
};

using Occupancy = std::variant<Idle, Reading, Writing, Leaving>;

[[nodiscard]] auto generated(Request const& req) -> Count { return req.context.size() - req.prompt_tokens; }

/**
 * Solo Wide-64 adaptive scheduler over `model::slots` slots, one unified Qwen4 4-state hybrid kv pool, and its
 * two-tier (VRAM + `HostSlab`) prefix cache configured for the active `model::KvFormat`.
 */
export template<kv::Geometry G, Count VerifyRows, Tuning T>
class BasicScheduler {
	static_assert(VerifyRows >= model::slots && VerifyRows <= max_verify_rows,
	              "VerifyRows must fit all slots (plain M=1 each) up to Solo Wide-64 (64)");
	static_assert(sound(T) && room<G>(1) > 0);

	static constexpr auto repaid = core::narrow<std::int64_t>(T.share.denominator - T.share.numerator);
	static constexpr auto given = core::narrow<std::int64_t>(T.share.numerator);

public:
	static constexpr Count verify_row_budget = VerifyRows;

	explicit BasicScheduler(model::KvFormat kv_format)
	    : pool_{std::make_unique<kv::BasicPool<G>>()}, cache_{std::make_unique<prefix::BasicCache<G>>(kv_format)} {}

	BasicScheduler(BasicScheduler const&) = delete;
	auto operator=(BasicScheduler const&) -> BasicScheduler& = delete;
	BasicScheduler(BasicScheduler&&) noexcept = default;
	auto operator=(BasicScheduler&&) noexcept -> BasicScheduler& = default;
	~BasicScheduler() = default;

	[[nodiscard]] auto submit(Submission submission) -> core::Result<Submitted, SubmitError> {
		core::invariant(!submission.prompt.empty());
		auto const length = submission.prompt.size();
		auto const most = room<G>(length);
		auto const limit = core::match(
		    submission.limit,
		    [&](UntilContextFull) { return most; },
		    [&](AtMost at_most) {
			    core::invariant(at_most.tokens > 0);
			    return at_most.tokens <= most ? at_most.tokens : Count{0};
		    });
		if (limit == 0) {
			return std::unexpected(SubmitError{.cause = PromptTooLong{.prompt_tokens = length}});
		}
		auto marked = std::vector<prefix::Point>{{.kind = prefix::PointKind::PromptEnd, .position = length - 1}};
		for (auto const [pos, kind] : std::array{std::pair{submission.marks.system_end, prefix::PointKind::SystemEnd},
		                                         std::pair{submission.marks.last_user_start, prefix::PointKind::LastUserStart},
		                                         std::pair{submission.marks.generation_start, prefix::PointKind::GenerationStart}}) {
			if (pos) {
				marked.push_back({.kind = kind, .position = *pos});
			}
		}
		auto const handle = requests_.insert(Request{
		    .context = std::move(submission.prompt),
		    .prompt_tokens = length,
		    .points = prefix::Points::of(length, marked),
		    .rule = sampling::rule(submission.sampling, 0),
		    .draft_depth = VerifyRows - 1,
		    .limit = limit,
		    .parked = std::nullopt,
		    .cached = std::nullopt,
		    .arrival = ++arrivals_,
		    .admitted = std::nullopt,
		    .wanted = Wanted::Run,
		});
		if (!handle) {
			return std::unexpected(SubmitError{.cause = Full{}});
		}
		queue_.push_back(*handle);
		return Submitted{.request = *handle, .prompt_tokens = length};
	}

	auto set_draft_depth(RequestHandle handle, Count depth) -> void {
		core::invariant(depth <= max_draft_depth);
		if (auto req = requests_.try_get(handle)) {
			req->draft_depth = depth;
		}
	}

	auto cancel(RequestHandle handle) -> void {
		auto req = requests_.try_get(handle);
		if (!req) {
			return;
		}
		req->wanted = Wanted::End;
		if (auto const slot = slot_of(handle)) {
			slots_[slot->index()] = Leaving{.request = handle, .read = read_of(slots_[slot->index()])};
		}
	}

	template<kv::Device D>
	[[nodiscard]] auto plan(D& device) -> Planned {
		core::invariant(!flight_.has_value());
		auto events = std::vector<Event>{};
		release_ended(device, events);
		auto cycle = std::optional<Cycle>{};
		while (true) {
			admit(device, events);
			cycle = build(device, events);
			// No cycle means no live slot remains, so try admitting the next queued request.
			if (cycle || queue_.empty()) {
				break;
			}
		}
		if (cycle && !std::holds_alternative<Batch>(*cycle)) {
			rounds_ += 1;
		}
		flight_ = cycle;
		return {.cycle = std::move(cycle), .events = std::move(events)};
	}

	template<kv::Device D>
	[[nodiscard]] auto settle(D& device, Done const& done) -> std::vector<Event> {
		core::invariant(flight_.has_value());
		auto const cycle = *std::exchange(flight_, std::nullopt);
		auto events = std::vector<Event>{};
		core::match(
		    cycle,
		    [&](Batch const& batch) {
			    auto const& out = expect_done<BatchDone>(done);
			    settle_batch(device, batch, out, events);
			    owed_ = std::max(std::chrono::nanoseconds{0}, owed_ - out.took);
		    },
		    [&](Chunk const& chunk) {
			    settle_chunk(device, chunk, expect_done<ChunkDone>(done), events);
			    owed_ = std::chrono::nanoseconds{0};
		    },
		    [&](Both const& both) {
			    auto const& out = expect_done<BothDone>(done);
			    settle_batch(device, both.batch, out.batch, events);
			    settle_chunk(device, both.chunk, out.chunk, events);
			    owed_ = std::max(std::chrono::nanoseconds{0}, owed_ + out.chunk.took * repaid / given - out.batch.took);
		    });
		return events;
	}

	[[nodiscard]] auto facts() const -> Facts {
		auto out = Facts{.slots = {}, .queued = queue_.size(), .pool = {}, .counters = counters_};
		for_each_slot([&](kv::Slot slot, Occupancy const& occ) {
			out.slots[slot.index()] = core::match(
			    occ,
			    [](Idle) -> SlotFacts { return Vacant{}; },
			    [&](Reading const& r) -> SlotFacts {
				    auto const& req = look(r.request);
				    return Prefilling{.request = r.request, .prompt_tokens = req.context.size(), .cached_tokens = req.cached.value_or(0), .prefilled_tokens = r.read};
			    },
			    [&](Writing const& w) -> SlotFacts {
				    auto const& req = look(w.request);
				    return Decoding{.request = w.request, .prompt_tokens = req.prompt_tokens, .cached_tokens = req.cached.value_or(0), .generated_tokens = generated(req)};
			    },
			    [](Leaving const& l) -> SlotFacts { return Finishing{.request = l.request}; });
		});
		auto const cached = cached_blocks();
		out.pool = {.blocks = G.pool_blocks, .used_blocks = G.pool_blocks - pool_->free_blocks() - cached, .cached_blocks = cached};
		return out;
	}

	[[nodiscard]] auto pool() const -> kv::BasicPool<G> const& { return *pool_; }
	[[nodiscard]] auto cache() const -> prefix::BasicCache<G> const& { return *cache_; }
	[[nodiscard]] auto context(RequestHandle request) const -> std::span<Token const> { return look(request).context; }
	[[nodiscard]] auto contains(RequestHandle request) const -> bool { return requests_.try_get(request).has_value(); }

private:
	using Requests = handle::Table<Request, RequestHandle, max_requests, handle::generation_bits_for(max_requests)>;

	template<class Expect>
	[[nodiscard]] static auto expect_done(Done const& done) -> Expect const& {
		core::invariant(std::holds_alternative<Expect>(done));
		return std::get<Expect>(done);
	}

	[[nodiscard]] auto look(RequestHandle handle) const -> Request const& {
		auto const found = requests_.try_get(handle);
		core::invariant(found.has_value());
		return *found;
	}

	[[nodiscard]] auto look(RequestHandle handle) -> Request& { return requests_.get(handle); }

	template<class Fn>
	auto for_each_slot(Fn fn) const -> void {
		for (auto index = Count{0}; index < model::slots; ++index) {
			fn(kv::Slot::at(index), slots_[index]);
		}
	}

	[[nodiscard]] static auto occupant(Occupancy const& occ) -> std::optional<RequestHandle> {
		return core::match(
		    occ,
		    [](Idle) -> std::optional<RequestHandle> { return std::nullopt; },
		    [](auto const& held) -> std::optional<RequestHandle> { return held.request; });
	}

	[[nodiscard]] auto read_of(Occupancy const& occ) const -> Count {
		return core::match(
		    occ,
		    [](Idle) { return Count{0}; },
		    [&](Writing const& w) { return look(w.request).context.size() - 1; },
		    [](auto const& state) { return state.read; });
	}

	[[nodiscard]] auto slot_of(RequestHandle handle) const -> std::optional<kv::Slot> {
		auto found = std::optional<kv::Slot>{};
		for_each_slot([&](kv::Slot slot, Occupancy const& occ) {
			if (occupant(occ) == handle) {
				found = slot;
			}
		});
		return found;
	}

	[[nodiscard]] auto live() const -> Count {
		return core::narrow<Count>(std::ranges::count_if(slots_, [](Occupancy const& o) { return !std::holds_alternative<Idle>(o); }));
	}

	[[nodiscard]] auto newest() const -> kv::Slot {
		auto best = std::optional<kv::Slot>{};
		auto stamp = std::uint64_t{0};
		for_each_slot([&](kv::Slot slot, Occupancy const& occ) {
			if (auto const handle = occupant(occ)) {
				auto const admitted = look(*handle).admitted;
				core::invariant(admitted.has_value());
				if (!best || *admitted > stamp) {
					best = slot;
					stamp = *admitted;
				}
			}
		});
		core::invariant(best.has_value());
		return *best;
	}

	template<kv::Device D>
	[[nodiscard]] auto vacate(D& device, kv::Slot slot) -> std::optional<Count> {
		auto const occ = slots_[slot.index()];
		auto const read = read_of(occ);
		auto const handle = occupant(occ);
		core::invariant(handle.has_value());
		auto const& req = look(*handle);
		slots_[slot.index()] = Idle{};
		if (read == 0) {
			cache_->abandon(*pool_, slot);
			return std::nullopt;
		}
		if (!cache_->close(device, *pool_, slot, std::span{req.context}.first(read))) {
			counters_.snapshots_refused += 1;
			return std::nullopt;
		}
		return read;
	}

	[[nodiscard]] static auto usage(Request const& req) -> Usage {
		return {.prompt_tokens = req.prompt_tokens, .cached_tokens = req.cached.value_or(0), .generated_tokens = generated(req)};
	}

	[[nodiscard]] static auto cancelled(Request const& req, std::optional<Count> cached) -> Ending {
		if (!cached) {
			return Cancelled{.state = Dropped{}};
		}
		return Cancelled{.state = Kept{.sequence = {req.context.begin(), req.context.begin() + core::narrow<std::ptrdiff_t>(*cached)}}};
	}

	template<kv::Device D>
	auto finish(D& device, kv::Slot slot, Reason reason, std::vector<Event>& events) -> void {
		auto const handle = occupant(slots_[slot.index()]);
		core::invariant(handle.has_value());
		auto const cached = vacate(device, slot);
		auto& req = look(*handle);
		auto const counts = usage(req);
		auto ending = [&] -> Ending {
			switch (reason) {
			case Reason::Stop:
				return Stopped{.sequence = std::move(req.context)};
			case Reason::Length:
				return Truncated{.sequence = std::move(req.context)};
			case Reason::Cancelled:
				return cancelled(req, cached);
			}
			std::unreachable();
		}();
		events.emplace_back(Finished{.request = *handle, .ending = std::move(ending), .usage = counts});
		requests_.release(*handle);
	}

	template<kv::Device D>
	auto release_ended(D& device, std::vector<Event>& events) -> void {
		for_each_slot([&](kv::Slot slot, Occupancy const& occ) {
			if (std::holds_alternative<Leaving>(occ)) {
				finish(device, slot, Reason::Cancelled, events);
			}
		});
		std::erase_if(queue_, [&](RequestHandle handle) {
			auto const& req = look(handle);
			if (req.wanted == Wanted::Run) {
				return false;
			}
			events.emplace_back(Finished{.request = handle, .ending = cancelled(req, req.parked), .usage = usage(req)});
			requests_.release(handle);
			return true;
		});
	}

	[[nodiscard]] auto cached_blocks() const -> Count {
		return pool_->held_only_blocks() + pool_->snapshots() * G.snapshot_blocks;
	}

	[[nodiscard]] auto fits(Request const& req) const -> bool {
		// Reserve each outstanding prefill and one growth page per slot. A paused table owns no blocks, and
		// ignoring another reader's unallocated suffix would readmit the same victim before that reader advances.
		auto needed = model::divide_up(req.context.size(), G.block_tokens) + 1;
		for_each_slot([&](kv::Slot slot, Occupancy const& occ) {
			if (auto const handle = occupant(occ)) {
				auto const blocks = model::divide_up(look(*handle).context.size(), G.block_tokens);
				needed += blocks - std::min(blocks, pool_->table_size(slot)) + 1;
			}
		});
		return needed <= pool_->free_blocks() + cached_blocks();
	}

	template<kv::Device D>
	auto admit(D& device, std::vector<Event>& events) -> void {
		for (auto pos = Count{0}; pos < queue_.size() && live() < model::slots;) {
			auto const handle = queue_[pos];
			auto& req = look(handle);
			auto match = cache_->lookup(req.context);
			if (match.wait) {
				pos += 1;
				continue;
			}
			if (live() > 0 && !fits(req)) {
				return;
			}
			queue_.erase(queue_.begin() + core::narrow<std::ptrdiff_t>(pos));
			auto const free_it = std::ranges::find_if(slots_, [](Occupancy const& o) { return std::holds_alternative<Idle>(o); });
			auto const slot = kv::Slot::at(core::narrow<Count>(free_it - slots_.begin()));
			auto from = Count{0};
			if (match.host_hit) {
				if (auto restored = cache_->restore(device, *pool_, slot, *match.host_hit)) {
					from = *restored;
				} else {
					// A failed promotion can still have evicted the original VRAM hit.
					match = cache_->lookup(req.context);
				}
			}
			if (from == 0 && match.hit) {
				cache_->resume(device, *pool_, slot, *match.hit);
				from = match.hit->length;
			}
			cache_->announce(slot, req.context, req.points, from);
			req.admitted = ++admissions_;
			req.cached = req.cached.value_or(from);
			slots_[slot.index()] = Reading{.request = handle, .read = from};
			events.emplace_back(Admitted{.request = handle, .slot = slot, .cached = from});
		}
	}

	template<kv::Device D>
	auto pause(D& device, kv::Slot slot, std::vector<Event>& events) -> void {
		auto const handle = occupant(slots_[slot.index()]);
		core::invariant(handle.has_value());
		auto& req = look(*handle);
		req.parked = vacate(device, slot);
		queue_.push_front(*handle);
		counters_.preemptions += 1;
		events.emplace_back(Paused{.request = *handle});
	}

	[[nodiscard]] auto select_chunk(Count decoding) const -> std::optional<Chunk> {
		if (decoding > 0 && owed_ > std::chrono::nanoseconds{0}) {
			return std::nullopt;
		}
		auto best = std::optional<kv::Slot>{};
		auto const key = [&](kv::Slot slot) {
			auto const& r = std::get<Reading>(slots_[slot.index()]);
			auto const& req = look(r.request);
			return std::pair{(rounds_ + 1) % 2 == 1 ? (req.context.size() - r.read) : req.arrival, *req.admitted};
		};
		for_each_slot([&](kv::Slot slot, Occupancy const& occ) {
			if (std::holds_alternative<Reading>(occ) && (!best || key(slot) < key(*best))) {
				best = slot;
			}
		});
		if (!best) {
			return std::nullopt;
		}
		auto const& r = std::get<Reading>(slots_[best->index()]);
		auto const& req = look(r.request);
		auto const ahead = req.points.after(r.read);
		auto end = std::min(req.context.size(), r.read + T.chunk_tokens);
		if (!ahead.empty()) {
			end = std::min(end, ahead.front().position);
		}
		return Chunk{
		    .slot = *best,
		    .request = r.request,
		    .from = r.read,
		    .tokens = {req.context.begin() + core::narrow<std::ptrdiff_t>(r.read), req.context.begin() + core::narrow<std::ptrdiff_t>(end)},
		    .read = end == req.context.size() ? Read::Last : Read::Part,
		    .rule = req.rule,
		};
	}

	template<kv::Device D>
	[[nodiscard]] auto ensured(D& device, std::span<kv::Extend const> extends) -> bool {
		auto done = pool_->ensure(device, extends);
		if (done) {
			return true;
		}
		std::ignore = cache_->make_room(device, *pool_, done.error().needed);
		return pool_->ensure(device, extends).has_value();
	}

	template<kv::Device D>
	[[nodiscard]] auto build(D& device, std::vector<Event>& events) -> std::optional<Cycle> {
		while (true) {
			auto decoding = std::vector<kv::Slot>{};
			for_each_slot([&](kv::Slot slot, Occupancy const& occ) {
				if (std::holds_alternative<Writing>(occ)) {
					decoding.push_back(slot);
				}
			});
			auto chunk = select_chunk(decoding.size());
			if (decoding.empty() && !chunk) {
				return std::nullopt;
			}
			auto const try_plan = [&](Count depth_cap) -> std::optional<Cycle> {
				auto rows = std::vector<Row>{};
				auto extends = std::vector<kv::Extend>{};
				auto total_verify_rows = Count{0};
				auto max_depth = Count{0};
				if (!decoding.empty()) {
					auto const fair = std::min(max_drafts_per_slot(decoding.size(), VerifyRows), depth_cap);
					rows.reserve(decoding.size());
					extends.reserve(decoding.size() + 1);
					for (auto const slot : decoding) {
						auto const handle = std::get<Writing>(slots_[slot.index()]).request;
						auto const& req = look(handle);
						auto const pos = req.context.size() - 1;
						auto const rem = req.limit - generated(req);
						core::invariant(rem >= 1);
						auto const depth = std::min({req.draft_depth, fair, rem - 1, kv::table_positions(G) - (pos + 1)});
						rows.push_back({.slot = slot, .request = handle, .position = pos, .token = req.context.back(), .rule = req.rule, .draft_depth = depth, .most = std::min(rem, 1 + depth)});
						extends.push_back({.slot = slot, .length = pos, .until = verify_extent(pos, depth)});
						total_verify_rows += 1 + depth;
						max_depth = std::max(max_depth, depth);
					}
				}
				if (chunk) {
					extends.push_back({.slot = chunk->slot, .length = chunk->from, .until = chunk->from + chunk->tokens.size()});
				}
				if (!ensured(device, extends)) {
					return std::nullopt;
				}
				if (rows.empty()) {
					return Cycle{*chunk};
				}
				core::invariant(total_verify_rows <= VerifyRows);
				auto batch = Batch{.verify_rows = total_verify_rows, .max_depth = max_depth, .rows = std::move(rows)};
				return chunk ? Cycle{Both{.batch = std::move(batch), .chunk = *chunk}} : Cycle{std::move(batch)};
			};
			if (auto planned = try_plan(max_draft_depth)) {
				return planned;
			}
			// Degrade speculative lookahead to plain M=1 before preempting or ending a request.
			if (!decoding.empty()) {
				if (auto planned = try_plan(0)) {
					return planned;
				}
			}
			if (live() == 1) {
				finish(device, newest(), Reason::Length, events);
				continue;
			}
			pause(device, newest(), events);
		}
	}

	template<kv::Device D>
	auto commit(D& device, kv::Slot slot, RequestHandle handle, std::span<Token const> tokens, std::vector<Event>& events) -> void {
		auto const& req = look(handle);
		core::invariant(generated(req) <= req.limit && std::ranges::none_of(tokens.first(tokens.size() - 1), ends_turn));
		auto const stops = ends_turn(tokens.back());
		if (auto reported = std::vector<Token>{tokens.begin(), tokens.end() - (stops ? 1 : 0)}; !reported.empty()) {
			events.emplace_back(Generated{.request = handle, .tokens = std::move(reported)});
		}
		auto const reason = stops ? std::optional{Reason::Stop}
		                          : (generated(req) == req.limit ? std::optional{Reason::Length} : std::nullopt);
		if (std::holds_alternative<Leaving>(slots_[slot.index()])) {
			finish(device, slot, reason.value_or(Reason::Cancelled), events);
		} else if (reason) {
			finish(device, slot, *reason, events);
		}
	}

	template<kv::Device D>
	auto settle_batch(D& device, Batch const& batch, BatchDone const& done, std::vector<Event>& events) -> void {
		core::invariant(done.rows.size() == batch.rows.size());
		counters_.cycles += 1;
		for (auto const [row, accepted] : std::views::zip(batch.rows, done.rows)) {
			core::invariant(!accepted.tokens.empty() && accepted.tokens.size() <= row.most);
			core::invariant(accepted.accepted_drafts <= accepted.drafted_count && accepted.drafted_count <= row.draft_depth);
			// The scheduler reserves headroom. Only the verifier knows the proposal count and whether EOS omitted the bonus.
			counters_.drafted_tokens += accepted.drafted_count;
			counters_.accepted_tokens += accepted.accepted_drafts;
			auto& req = look(row.request);
			core::invariant(req.context.size() == row.position + 1);
			req.context.append_range(accepted.tokens);
			if (auto leaving = core::alternative<Leaving>(slots_[row.slot.index()])) {
				leaving->read = req.context.size() - 1;
			}
			commit(device, row.slot, row.request, accepted.tokens, events);
		}
	}

	template<kv::Device D>
	auto settle_chunk(D& device, Chunk const& chunk, ChunkDone const& done, std::vector<Event>& events) -> void {
		core::invariant(done.sampled.has_value() == (chunk.read == Read::Last));
		counters_.prefill_chunks += 1;
		counters_.prefill_tokens += chunk.tokens.size();
		auto const read = chunk.from + chunk.tokens.size();
		auto& req = look(chunk.request);
		auto leaving = core::alternative<Leaving>(slots_[chunk.slot.index()]);
		if (leaving) {
			leaving->read = read;
		} else if (auto const ahead = req.points.after(chunk.from); !ahead.empty() && ahead.front().position == read) {
			auto const saved =
			    cache_->insert(device, *pool_, chunk.slot, std::span{req.context}.first(read), prefix::Mark{ahead.front().kind});
			counters_.snapshots_refused += saved ? 0 : 1;
		}
		if (chunk.read == Read::Part) {
			if (leaving) {
				finish(device, chunk.slot, Reason::Cancelled, events);
			} else {
				slots_[chunk.slot.index()] = Reading{.request = chunk.request, .read = read};
			}
			return;
		}
		req.context.push_back(*done.sampled);
		if (!leaving) {
			slots_[chunk.slot.index()] = Writing{.request = chunk.request};
		}
		commit(device, chunk.slot, chunk.request, std::span{req.context}.last(1), events);
	}

	std::unique_ptr<kv::BasicPool<G>> pool_;
	std::unique_ptr<prefix::BasicCache<G>> cache_;
	Requests requests_;
	std::deque<RequestHandle> queue_;
	std::array<Occupancy, model::slots> slots_{};
	std::optional<Cycle> flight_;
	std::chrono::nanoseconds owed_{0};
	std::uint64_t rounds_ = 0;
	std::uint64_t arrivals_ = 0;
	std::uint64_t admissions_ = 0;
	Counters counters_{};
};

export using Scheduler = BasicScheduler<kv::model_geometry, max_verify_rows, tuning>;

}
