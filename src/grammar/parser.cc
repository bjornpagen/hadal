// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:parser;

import std;
import engine.core;
import engine.regex;
import :builder;
import :compiled;

namespace engine::grammar {

using LexerState = std::uint32_t;
inline constexpr LexerState dead_lexer = 0;

/** Maximum lazy product lexer states per matcher (16 MiB of transitions). */
export inline constexpr std::size_t max_lexer_states = 16384;

struct Guard {
	Region region;
	regex::State text;
	regex::State closed;
	[[nodiscard]] constexpr auto operator==(Guard const&) const -> bool = default;
};

struct Entry {
	Lexeme lexeme;
	regex::State state;
	[[nodiscard]] constexpr auto operator==(Entry const&) const -> bool = default;
	[[nodiscard]] constexpr auto operator<=>(Entry const&) const -> auto = default;
};

struct Key {
	std::vector<Entry> entries;
	std::optional<Guard> guard;
	std::optional<regex::State> unit;
	[[nodiscard]] auto operator==(Key const&) const -> bool = default;
};

struct KeyHash {
	[[nodiscard]] auto operator()(Key const& key) const -> std::size_t {
		auto h = std::uint64_t{0xcbf2'9ce4'8422'2325ULL};
		auto const mix = [&h](std::uint64_t w) { h = (h ^ w) * 0x100'0000'01b3ULL; };
		for (auto const& e : key.entries) { mix((std::uint64_t{e.lexeme.index} << 32U) | e.state); }
		if (key.guard) { mix((std::uint64_t{key.guard->region.index} << 32U) | key.guard->text | (std::uint64_t{1} << 63U)); mix(key.guard->closed); }
		if (key.unit) { mix((std::uint64_t{2} << 62U) | *key.unit); }
		return static_cast<std::size_t>(h);
	}
};

enum class Ending : std::uint8_t { Open, Lazy };
enum class Exhaustion : std::uint8_t { Within, Exhausted };

struct Info {
	std::vector<Lexeme> greedy;
	std::vector<Lexeme> lazy;
	std::optional<Guard> guard;
	std::size_t entries;
	std::vector<Entry> counted;
	std::optional<regex::State> unit;
	std::optional<Unit> counted_unit;
};

struct LexerStep {
	LexerState state;
	std::uint32_t tick;
};

[[nodiscard]] auto region_of(Placement const& placement) -> std::optional<Region> {
	return core::match(placement, [](Free) -> std::optional<Region> { return std::nullopt; },
	                   [](Inside const& i) -> std::optional<Region> { return i.region; },
	                   [](Closing const& c) -> std::optional<Region> { return c.region; });
}

/** Lazily-memoized product lexer over active lexeme DFAs, region guards, and unit counters. */
class Lexer {
public:
	static constexpr std::uint32_t tick_shift = 31U;
	static constexpr std::uint32_t tick_bit = std::uint32_t{1} << tick_shift;
	static constexpr std::uint32_t state_mask = tick_bit - 1;
	static_assert(max_lexer_states < tick_bit, "LexerState fits in 31 bits leaving bit 31 for unit tick");

	static constexpr std::uint32_t flag_lazy = 1U << 0U;
	static constexpr std::uint32_t flag_all_counted = 1U << 1U;
	static constexpr std::uint32_t flag_has_greedy = 1U << 2U;
	static constexpr std::uint32_t flag_greedy_counted = 1U << 3U;
	static constexpr std::uint32_t flag_lazy_counted = 1U << 4U;

	Lexer() {
		keys_.push_back({});
		info_.push_back({.greedy = {}, .lazy = {}, .guard = std::nullopt, .entries = 0, .counted = {}, .unit = std::nullopt, .counted_unit = std::nullopt});
		flags_.push_back(0);
		clear_budget_.push_back(std::numeric_limits<std::uint64_t>::max());
		table_.resize(256, dead_lexer);
	}

	[[nodiscard]] auto start(Grammar const& grammar, std::span<Lexeme const> lexemes, std::span<Lexeme const> closings,
	                         std::optional<Guard> carried) -> LexerState {
		scratch_key_.entries.clear();
		scratch_key_.guard = std::nullopt;
		scratch_key_.unit = std::nullopt;
		auto const add = [&](Lexeme lexeme) {
			// Greedy rollback can retry the delimiter separately after a fused close failed.
			if (carried && grammar.guard(carried->region).close == lexeme.index &&
			    !grammar.guard(carried->region).text.accepting(carried->text)) { return; }
			auto const& compiled = grammar.lexeme(lexeme);
			scratch_key_.entries.push_back({.lexeme = lexeme, .state = compiled.automaton.start()});
			if (compiled.counting) { scratch_key_.unit = grammar.unit(compiled.counting->unit).start(); }
			if (auto const region = region_of(compiled.placement); region && !scratch_key_.guard) {
				auto const& g = grammar.guard(*region);
				scratch_key_.guard = carried && carried->region == *region ? *carried : Guard{.region = *region, .text = g.text.start(), .closed = g.closed.start()};
			}
		};
		std::ranges::for_each(lexemes, add);
		std::ranges::for_each(closings, add);
		std::ranges::sort(scratch_key_.entries);
		return intern(grammar, scratch_key_);
	}

	[[nodiscard]] auto step_tick(Grammar const& grammar, LexerState state, std::uint8_t byte) -> LexerStep {
		auto const at = (std::size_t{state} << 8U) | byte;
		if (auto const known = table_[at]; known != unknown) [[likely]] {
			return {.state = known & state_mask, .tick = known >> tick_shift};
		}
		auto const packed = compute(grammar, state, byte);
		table_[at] = packed;
		return {.state = packed & state_mask, .tick = packed >> tick_shift};
	}

	[[nodiscard]] auto step(Grammar const& grammar, LexerState state, std::uint8_t byte) -> LexerState {
		return step_tick(grammar, state, byte).state;
	}

	[[nodiscard]] auto flags(LexerState s) const noexcept -> std::uint32_t { return flags_[s]; }
	[[nodiscard]] auto ending(LexerState s) const noexcept -> Ending { return (flags(s) & flag_lazy) != 0 ? Ending::Lazy : Ending::Open; }
	[[nodiscard]] auto clear_budget(LexerState s) const noexcept -> std::uint64_t { return clear_budget_[s]; }
	[[nodiscard]] auto info(LexerState s) const -> Info const& { return info_[s]; }
	[[nodiscard]] auto exhaustion() const -> Exhaustion { return exhaustion_; }
	[[nodiscard]] auto states() const -> std::size_t { return keys_.size(); }

private:
	static constexpr std::uint32_t unknown = std::numeric_limits<std::uint32_t>::max();

	[[nodiscard]] auto compute(Grammar const& grammar, LexerState state, std::uint8_t byte) -> std::uint32_t {
		auto const& from = keys_[state];
		auto const& from_info = info_[state];
		scratch_key_.entries.clear();
		scratch_key_.guard = std::nullopt;
		scratch_key_.unit = std::nullopt;
		auto tick = std::uint32_t{0};
		auto unit_alive = true;
		if (from.unit) {
			auto const& unit = grammar.unit(from_info.counted_unit.value());
			auto next = unit.step(*from.unit, byte);
			unit_alive = next != regex::dead;
			if (unit.accepting(next)) { next = unit.start(); tick = tick_bit; }
			scratch_key_.unit = next;
		}
		if (from.guard) {
			auto const& g = grammar.guard(from.guard->region);
			scratch_key_.guard = {.region = from.guard->region, .text = g.text.step(from.guard->text, byte), .closed = g.closed.step(from.guard->closed, byte)};
		}
		auto has_region = false;
		auto has_counted = false;
		for (auto const entry : from.entries) {
			auto const& compiled = grammar.lexeme(entry.lexeme);
			if ((std::holds_alternative<Inside>(compiled.placement) && scratch_key_.guard.value().text == regex::dead) ||
			    (std::holds_alternative<Closing>(compiled.placement) && scratch_key_.guard.value().closed == regex::dead) ||
			    (compiled.counting && !unit_alive)) {
				continue;
			}
			if (auto const next = compiled.automaton.step(entry.state, byte); next != regex::dead) {
				scratch_key_.entries.push_back({.lexeme = entry.lexeme, .state = next});
				has_region = has_region || !std::holds_alternative<Free>(compiled.placement);
				has_counted = has_counted || compiled.counting.has_value();
			}
		}
		if (!has_region) { scratch_key_.guard = std::nullopt; }
		if (!has_counted) { scratch_key_.unit = std::nullopt; tick = 0; }
		auto const next_state = intern(grammar, scratch_key_);
		return next_state == dead_lexer ? dead_lexer : (next_state | tick);
	}

	[[nodiscard]] auto intern(Grammar const& grammar, Key const& key) -> LexerState {
		if (key.entries.empty()) { return dead_lexer; }
		if (auto const found = index_.find(key)) { return *found; }
		if (keys_.size() >= max_lexer_states) { exhaustion_ = Exhaustion::Exhausted; return dead_lexer; }
		auto info = Info{.greedy = {}, .lazy = {}, .guard = key.guard, .entries = key.entries.size(), .counted = {}, .unit = key.unit, .counted_unit = std::nullopt};
		auto f = std::uint32_t{0};
		auto budget = std::numeric_limits<std::uint64_t>::max();
		for (auto const e : key.entries) {
			auto const& compiled = grammar.lexeme(e.lexeme);
			if (compiled.counting) {
				auto const& c = *compiled.counting;
				core::invariant(!info.counted_unit || *info.counted_unit == c.unit);
				info.counted_unit = c.unit;
				info.counted.push_back(e);
				auto const slack = grammar.remainders(c).slack;
				budget = std::min(budget, c.max >= slack ? std::uint64_t{c.max - slack} + 1 : std::uint64_t{0});
			}
			if (compiled.automaton.accepting(e.state)) {
				if (compiled.mode == Mode::Lazy) {
					info.lazy.push_back(e.lexeme);
					f |= flag_lazy | (compiled.counting ? flag_lazy_counted : 0U);
				} else {
					info.greedy.push_back(e.lexeme);
					f |= flag_has_greedy | (compiled.counting ? flag_greedy_counted : 0U);
				}
			}
		}
		if (!info.counted.empty() && info.counted.size() == info.entries) { f |= flag_all_counted; }
		auto const state = core::narrow<LexerState>(keys_.size());
		flags_.push_back(static_cast<std::uint8_t>(f));
		clear_budget_.push_back(budget);
		info_.push_back(std::move(info));
		auto owned = key;
		index_.insert_or_assign(owned, state);
		keys_.push_back(std::move(owned));
		table_.resize(table_.size() + 256, unknown);
		return state;
	}

	std::vector<Key> keys_;
	core::FlatMap<Key, LexerState, KeyHash> index_;
	std::vector<Info> info_;
	std::vector<std::uint8_t> flags_;
	std::vector<std::uint64_t> clear_budget_;
	std::vector<std::uint32_t> table_;
	Key scratch_key_{};
	Exhaustion exhaustion_ = Exhaustion::Within;
};

/** Generation-stamped flat open-addressed uint64 set: O(1) clear and zero steady-state allocations. */
class SeenSet {
public:
	SeenSet() : slots_(64, {.key = 0, .stamp = 0}) {}

	auto clear() noexcept -> void {
		if (++generation_ == 0) {
			for (auto& slot : slots_) { slot.stamp = 0; }
			generation_ = 1;
		}
		count_ = 0;
	}

	[[nodiscard]] auto insert(std::uint64_t key) -> bool {
		if ((count_ + 1) * 2 >= slots_.size()) { grow(); }
		auto const mask = slots_.size() - 1;
		auto idx = static_cast<std::size_t>(core::splitmix64(key)) & mask;
		while (slots_[idx].stamp == generation_) {
			if (slots_[idx].key == key) { return false; }
			idx = (idx + 1) & mask;
		}
		slots_[idx] = {.key = key, .stamp = generation_};
		++count_;
		return true;
	}

private:
	struct Slot { std::uint64_t key; std::uint64_t stamp; };

	auto grow() -> void {
		auto next = std::vector<Slot>(slots_.size() * 2, {.key = 0, .stamp = 0});
		auto const mask = next.size() - 1;
		for (auto const& slot : slots_) {
			if (slot.stamp != generation_) { continue; }
			auto idx = static_cast<std::size_t>(core::splitmix64(slot.key)) & mask;
			while (next[idx].stamp == generation_) { idx = (idx + 1) & mask; }
			next[idx] = slot;
		}
		slots_ = std::move(next);
	}

	std::vector<Slot> slots_;
	std::uint64_t generation_ = 1;
	std::size_t count_ = 0;
};

struct Item { std::uint32_t slot; std::uint32_t origin; [[nodiscard]] constexpr auto operator==(Item const&) const -> bool = default; };
struct Wait { Nonterminal nonterminal; Item item; };
struct Leo { Nonterminal nonterminal; Item item; };
struct SpanRange { std::uint32_t begin; std::uint32_t end; };

template<class T>
[[nodiscard]] auto slice(std::vector<T> const& s, SpanRange r) -> std::span<T const> { return std::span{s}.subspan(r.begin, r.end - r.begin); }

enum class Scan : std::uint8_t { Greedy, Lazy, Close };
struct ScanKey { LexerState lexer; Scan scan; [[nodiscard]] constexpr auto operator==(ScanKey const&) const -> bool = default; };
enum class Completion : std::uint8_t { Open, Complete };
enum class Boundary : std::uint8_t { Between, Inside };
enum class Health : std::uint8_t { Within, RowTooLarge };

struct Row {
	SpanRange items;
	SpanRange waits;
	SpanRange leos;
	SpanRange scanned;
	std::uint32_t byte_offset;
	LexerState lexer_start;
	Completion completion;
	std::uint64_t stamp;
	std::uint64_t parent;
	ScanKey key;
};

export inline constexpr std::size_t max_rollback_bytes = 64;
export inline constexpr std::size_t max_row_items = std::size_t{1} << 16U;

struct AcceptPoint { LexerState lexer; std::uint32_t units; [[nodiscard]] constexpr auto operator==(AcceptPoint const&) const -> bool = default; };

struct RollbackTail {
	std::optional<AcceptPoint> accept;
	std::uint8_t length;
	std::array<std::uint8_t, max_rollback_bytes> bytes;

	[[nodiscard]] constexpr auto span() const -> std::span<std::uint8_t const> { return std::span<std::uint8_t const>{bytes}.first(length); }
	[[nodiscard]] constexpr auto operator==(RollbackTail const& o) const -> bool { return accept == o.accept && length == o.length && std::ranges::equal(span(), o.span()); }
};

export struct Position {
	LexerState lexer;
	std::uint32_t top;
	Boundary boundary;
	std::uint32_t units;
	std::uint32_t byte_offset;
	std::uint32_t lexeme_start;
	RollbackTail rollback;
	[[nodiscard]] constexpr auto operator==(Position const&) const -> bool = default;
};

static_assert(std::is_trivially_copyable_v<Position>, "Position stays trivially copyable for trie walks and rollback");

/** Incremental byte-by-byte Earley parser with Leo right-recursion compression and bounded lexer rollback. */
class Parser {
public:
	explicit Parser(Grammar const& grammar) : predicted_(grammar.nonterminal_count(), 0), scanned_(grammar.lexeme_count(), 0) {}

	[[nodiscard]] auto begin(Grammar const& grammar) -> Position {
		rows_.clear(); items_.clear(); waits_.clear(); leos_.clear(); scanned_lexemes_.clear();
		peak_row_items_ = 0;
		return between(compute(grammar, std::nullopt, {.lexer = dead_lexer, .scan = Scan::Greedy}, {}, std::nullopt, 0), 0);
	}

	[[nodiscard]] auto advance(Grammar const& grammar, Position const& from, std::uint8_t byte) -> std::optional<Position> {
		auto [next, tick] = lexer_.step_tick(grammar, from.lexer, byte);
		if (next == dead_lexer && from.boundary == Boundary::Between) { return std::nullopt; }
		auto top = from.top;
		auto units = from.units;
		auto lexeme_start = from.boundary == Boundary::Between ? from.byte_offset : from.lexeme_start;
		auto source = from.boundary;
		if (next == dead_lexer) {
			auto const& info = lexer_.info(from.lexer);
			auto const ending = greedy_ending(grammar, from.lexer, from.units);
			if (ending.empty()) { return from.rollback.accept ? rollback_and_replay(grammar, from, *from.rollback.accept, byte) : std::nullopt; }
			top = push(grammar, top, {.lexer = from.lexer, .scan = Scan::Greedy}, ending, info.guard, from.byte_offset) + 1;
			auto const start = rows_[top - 1].lexer_start;
			auto const stepped = lexer_.step_tick(grammar, start, byte);
			if (stepped.state == dead_lexer) { return std::nullopt; }
			next = stepped.state;
			units = stepped.tick;
			lexeme_start = from.byte_offset;
			source = Boundary::Between;
		} else {
			units += tick;
		}
		auto const next_offset = from.byte_offset + 1;
		auto const f = lexer_.flags(next);
		if ((f & (Lexer::flag_lazy | Lexer::flag_all_counted)) != 0) [[unlikely]] {
			auto const& info = lexer_.info(next);
			if ((f & Lexer::flag_all_counted) != 0 && !feasible(grammar, info, units)) { return std::nullopt; }
			if ((f & Lexer::flag_lazy) != 0) {
				if (auto const ending = lazy_ending(grammar, next, units); !ending.empty()) {
					lazy_inner_.clear();
					auto close = std::optional<Lexeme>{};
					auto close_bytes = std::uint32_t{0};
					for (auto const lex : ending) {
						if (auto const c = core::alternative<Closing>(grammar.lexeme(lex).placement)) {
							lazy_inner_.push_back(c->inner); close = c->close; close_bytes = c->close_bytes;
						}
					}
					if (close) {
						std::ranges::sort(lazy_inner_);
						core::invariant(next_offset >= close_bytes);
						top = push(grammar, top, {.lexer = next, .scan = Scan::Lazy}, lazy_inner_, info.guard, next_offset - close_bytes) + 1;
						if (empty(top - 1)) { return std::nullopt; }
						top = push(grammar, top, {.lexer = next, .scan = Scan::Close}, std::array{*close}, std::nullopt, next_offset) + 1;
					} else {
						top = push(grammar, top, {.lexer = next, .scan = Scan::Lazy}, ending, info.guard, next_offset) + 1;
					}
					return empty(top - 1) ? std::nullopt : std::optional{between(top - 1, next_offset)};
				}
			}
		}
		auto rollback = RollbackTail{};
		if (greedy_accepts(grammar, next, units)) {
			rollback.accept = {.lexer = next, .units = units};
		} else if (source == Boundary::Inside && from.rollback.accept && from.rollback.length < max_rollback_bytes) {
			rollback = from.rollback;
			rollback.bytes.at(rollback.length++) = byte;
		}
		return Position{.lexer = next, .top = top, .boundary = Boundary::Inside, .units = units, .byte_offset = next_offset,
		                .lexeme_start = lexeme_start, .rollback = rollback};
	}

	[[nodiscard]] auto finalize(Grammar const& grammar, Position const& at) -> std::optional<std::uint32_t> {
		if (at.boundary == Boundary::Between) {
			return rows_[at.top - 1].completion == Completion::Complete ? std::optional{at.top - 1} : std::nullopt;
		}
		auto const& info = lexer_.info(at.lexer);
		auto const ending = greedy_ending(grammar, at.lexer, at.units);
		if (ending.empty()) {
			auto const replayed = at.rollback.accept ? rollback_and_replay(grammar, at, *at.rollback.accept, std::nullopt) : std::nullopt;
			return replayed ? finalize(grammar, *replayed) : std::nullopt;
		}
		auto const index = push(grammar, at.top, {.lexer = at.lexer, .scan = Scan::Greedy}, ending, info.guard, at.byte_offset);
		return rows_[index].completion == Completion::Complete ? std::optional{index} : std::nullopt;
	}

	[[nodiscard]] auto accepting(Grammar const& grammar, Position const& at) -> bool { return finalize(grammar, at).has_value(); }

	[[nodiscard]] auto greedy_accepts(Grammar const& grammar, LexerState state, std::uint32_t units) const -> bool {
		auto const flags = lexer_.flags(state);
		return (flags & Lexer::flag_has_greedy) != 0 && ((flags & Lexer::flag_greedy_counted) == 0 ||
		       std::ranges::any_of(lexer_.info(state).greedy, [&](Lexeme lex) { return accepts(grammar, lex, units); }));
	}

	[[nodiscard]] auto greedy_ending(Grammar const& grammar, LexerState state, std::uint32_t units) -> std::span<Lexeme const> {
		auto const& list = lexer_.info(state).greedy;
		return (lexer_.flags(state) & Lexer::flag_greedy_counted) == 0 ? std::span{list} : filter_counted(grammar, list, units);
	}

	[[nodiscard]] auto lazy_ending(Grammar const& grammar, LexerState state, std::uint32_t units) -> std::span<Lexeme const> {
		auto const& list = lexer_.info(state).lazy;
		return (lexer_.flags(state) & Lexer::flag_lazy_counted) == 0 ? std::span{list} : filter_counted(grammar, list, units);
	}

	[[nodiscard]] static auto feasible(Grammar const& grammar, Info const& info, std::uint32_t units) -> bool {
		return std::ranges::any_of(info.counted, [&](Entry const& e) {
			auto const& c = grammar.lexeme(e.lexeme).counting.value();
			return c.feasible(grammar.remainders(c), e.state, info.unit.value(), units);
		});
	}

	auto truncate(std::uint32_t top) -> void {
		if (rows_.size() <= top) { return; }
		items_.resize(rows_[top].items.begin);
		waits_.resize(rows_[top].waits.begin);
		leos_.resize(rows_[top].leos.begin);
		scanned_lexemes_.resize(rows_[top].scanned.begin);
		rows_.resize(top);
	}

	[[nodiscard]] auto find_leo(std::uint32_t row_idx, Nonterminal nt) const -> std::optional<Item> {
		auto const leos = row_leos(row_idx);
		auto const found = std::ranges::lower_bound(leos, nt, {}, &Leo::nonterminal);
		return found != leos.end() && found->nonterminal == nt ? std::optional{found->item} : std::nullopt;
	}

	[[nodiscard]] auto empty(std::uint32_t r) const -> bool { return rows_[r].items.begin == rows_[r].items.end; }
	[[nodiscard]] auto lexer() -> Lexer& { return lexer_; }
	[[nodiscard]] auto lexer() const -> Lexer const& { return lexer_; }
	[[nodiscard]] auto lexer_states() const -> std::size_t { return lexer_.states(); }
	[[nodiscard]] auto health() const -> Health { return health_; }
	[[nodiscard]] auto rows() const -> std::size_t { return rows_.size(); }
	[[nodiscard]] auto peak_row_items() const -> std::size_t { return peak_row_items_; }
	[[nodiscard]] auto row(std::uint32_t i) const -> Row const& { return rows_[i]; }
	[[nodiscard]] auto row_items(std::uint32_t i) const -> std::span<Item const> { return slice(items_, rows_[i].items); }
	[[nodiscard]] auto row_waits(std::uint32_t i) const -> std::span<Wait const> { return slice(waits_, rows_[i].waits); }
	[[nodiscard]] auto row_leos(std::uint32_t i) const -> std::span<Leo const> { return slice(leos_, rows_[i].leos); }
	[[nodiscard]] auto row_scanned(std::uint32_t i) const -> std::span<Lexeme const> { return slice(scanned_lexemes_, rows_[i].scanned); }

private:
	[[nodiscard]] static auto accepts(Grammar const& grammar, Lexeme lex, std::uint32_t units) -> bool {
		auto const& count = grammar.lexeme(lex).counting;
		return !count || count->accepts(units);
	}

	[[nodiscard]] auto filter_counted(Grammar const& grammar, std::span<Lexeme const> list, std::uint32_t units) -> std::span<Lexeme const> {
		ending_.clear();
		for (auto const lex : list) { if (accepts(grammar, lex, units)) { ending_.push_back(lex); } }
		return ending_;
	}

	[[nodiscard]] auto between(std::uint32_t row_idx, std::uint32_t byte_offset) const -> Position {
		return {.lexer = rows_[row_idx].lexer_start, .top = row_idx + 1, .boundary = Boundary::Between, .units = 0,
		        .byte_offset = byte_offset, .lexeme_start = byte_offset, .rollback = RollbackTail{}};
	}

	[[nodiscard]] auto rollback_and_replay(Grammar const& grammar, Position const& from, AcceptPoint accept,
	                                       std::optional<std::uint8_t> extra_byte) -> std::optional<Position> {
		auto const tail_length = from.rollback.length;
		core::invariant(tail_length > 0 && tail_length <= max_rollback_bytes);
		auto const tail_bytes = from.rollback.bytes;
		auto const accept_end = from.byte_offset - std::uint32_t{tail_length};
		auto const& accept_info = lexer_.info(accept.lexer);
		auto const accept_ending = greedy_ending(grammar, accept.lexer, accept.units);
		core::invariant(!accept_ending.empty());
		auto const pushed = push(grammar, from.top, {.lexer = accept.lexer, .scan = Scan::Greedy},
		                         accept_ending, accept_info.guard, accept_end);
		if (empty(pushed)) { return std::nullopt; }
		auto pos = between(pushed, accept_end);
		for (auto i = std::uint8_t{0}; i < tail_length; ++i) {
			auto const replayed = advance(grammar, pos, tail_bytes.at(i));
			if (!replayed) { return std::nullopt; }
			pos = *replayed;
		}
		return extra_byte ? advance(grammar, pos, *extra_byte) : std::optional{pos};
	}

	[[nodiscard]] auto push(Grammar const& grammar, std::uint32_t top, ScanKey key, std::span<Lexeme const> lexemes,
	                        std::optional<Guard> guard, std::uint32_t end_byte) -> std::uint32_t {
		// Counted endings can select different subsets at the same DFA state. The row already owns the exact scan.
		auto const counted = (lexer_.flags(key.lexer) & (Lexer::flag_greedy_counted | Lexer::flag_lazy_counted)) != 0;
		if (rows_.size() > top && rows_[top].parent == rows_[top - 1].stamp && rows_[top].key == key &&
		    (!counted || std::ranges::equal(row_scanned(top), lexemes))) {
			rows_[top].byte_offset = end_byte;
			return top;
		}
		truncate(top);
		return compute(grammar, top - 1, key, lexemes, guard, end_byte);
	}

	auto add(Item item) -> void {
		if (seen_.insert((std::uint64_t{item.slot} << 32U) | item.origin)) { items_.push_back(item); }
	}

	auto kernel(Grammar const& grammar, std::optional<std::uint32_t> parent, std::span<Lexeme const> lexemes, std::uint32_t current) -> void {
		++generation_;
		seen_.clear();
		if (!parent) { predict(grammar, grammar.start(), current); return; }
		for (auto const lex : lexemes) { scanned_[lex.index] = generation_; }
		// Index loop because `add()` may reallocate `items_`.
		auto const range = rows_[*parent].items;
		for (auto at = range.begin; at < range.end; ++at) {
			auto const item = items_[at];
			if (auto const lex = core::alternative<Lexeme>(grammar.slot(item.slot)); lex && scanned_[lex->index] == generation_) {
				add({.slot = item.slot + 1, .origin = item.origin});
			}
		}
	}

	auto complete(Grammar const& grammar, std::size_t items_begin, std::uint32_t current) -> void {
		for (auto at = items_begin; at < items_.size(); ++at) {
			if (items_.size() - items_begin > max_row_items) { health_ = Health::RowTooLarge; break; }
			auto const item = items_[at];
			auto const& slot = grammar.slot(item.slot);
			if (auto const end = core::alternative<End>(slot)) {
				if (item.origin == current) { continue; }
				auto const lhs = grammar.rule(end->rule).lhs;
				if (auto const leo = find_leo(item.origin, lhs)) { add(*leo); continue; }
				auto const waits = row_waits(item.origin);
				for (auto w = std::ranges::lower_bound(waits, lhs, {}, &Wait::nonterminal); w != waits.end() && w->nonterminal == lhs; ++w) {
					add({.slot = w->item.slot + 1, .origin = w->item.origin});
				}
			} else if (auto const nt = core::alternative<Nonterminal>(slot)) {
				predict(grammar, *nt, current);
				if (grammar.nullable(*nt)) { add({.slot = item.slot + 1, .origin = item.origin}); }
			}
		}
	}

	[[nodiscard]] auto closes_after(Grammar const& grammar, std::uint32_t row, Lexeme inner, Lexeme close) -> bool {
		auto const mark = items_.size();
		kernel(grammar, row, std::array{inner}, row + 1);
		complete(grammar, mark, row + 1);
		auto const expects = std::ranges::any_of(std::span{items_}.subspan(mark), [&](Item const& item) {
			auto const lex = core::alternative<Lexeme>(grammar.slot(item.slot));
			return lex && *lex == close;
		});
		items_.resize(mark);
		return expects;
	}

	auto compute_leos(Grammar const& grammar, std::uint32_t current, SpanRange waits) -> void {
		leo_local_.clear();
		for (auto at = waits.begin; at < waits.end;) {
			auto const nt = waits_[at].nonterminal;
			auto end = at + 1;
			while (end < waits.end && waits_[end].nonterminal == nt) { ++end; }
			// Row 0's start carries an implicit accept waiter, so collapsing it would skip Completion::Complete.
			if (end - at == 1 && (current != 0 || nt != grammar.start()) && std::holds_alternative<End>(grammar.slot(waits_[at].item.slot + 1))) {
				leo_local_.push_back(waits_[at]);
			}
			at = end;
		}
		if (leo_local_.empty()) { return; }
		leo_state_.assign(leo_local_.size(), LeoVisit::Unvisited);
		leo_resolved_.resize(leo_local_.size());
		for (auto i = std::size_t{0}; i < leo_local_.size(); ++i) {
			if (leo_state_[i] != LeoVisit::Unvisited) { continue; }
			leo_path_.clear();
			auto cur = i;
			auto target = std::optional<Item>{};
			while (true) {
				leo_state_[cur] = LeoVisit::Visiting;
				leo_path_.push_back(cur);
				auto const& w = leo_local_[cur];
				auto const end_slot = w.item.slot + 1;
				auto const lhs = grammar.rule(std::get<End>(grammar.slot(end_slot)).rule).lhs;
				if (w.item.origin < current) { target = find_leo(w.item.origin, lhs).value_or(Item{.slot = end_slot, .origin = w.item.origin}); break; }
				auto const next_it = std::ranges::lower_bound(leo_local_, lhs, {}, &Wait::nonterminal);
				if (next_it == leo_local_.end() || next_it->nonterminal != lhs) { target = Item{.slot = end_slot, .origin = current}; break; }
				auto const next_idx = core::narrow<std::size_t>(next_it - leo_local_.begin());
				if (leo_state_[next_idx] == LeoVisit::Visiting || leo_state_[next_idx] == LeoVisit::Cyclic) { break; }
				if (leo_state_[next_idx] == LeoVisit::Done) { target = leo_resolved_[next_idx]; break; }
				cur = next_idx;
			}
			for (auto const step : leo_path_) { leo_state_[step] = target ? LeoVisit::Done : LeoVisit::Cyclic; if (target) { leo_resolved_[step] = *target; } }
		}
		for (auto i = std::size_t{0}; i < leo_local_.size(); ++i) {
			if (leo_state_[i] == LeoVisit::Done) { leos_.push_back({.nonterminal = leo_local_[i].nonterminal, .item = leo_resolved_[i]}); }
		}
	}

	[[nodiscard]] auto compute(Grammar const& grammar, std::optional<std::uint32_t> parent, ScanKey key, std::span<Lexeme const> lexemes,
	                           std::optional<Guard> guard, std::uint32_t end_byte) -> std::uint32_t {
		auto const current = core::narrow<std::uint32_t>(rows_.size());
		auto const items_begin = core::narrow<std::uint32_t>(items_.size());
		kernel(grammar, parent, lexemes, current);
		complete(grammar, items_begin, current);
		auto const items_end = core::narrow<std::uint32_t>(items_.size());
		peak_row_items_ = std::max(peak_row_items_, std::size_t{items_end - items_begin});

		auto const waits_begin = core::narrow<std::uint32_t>(waits_.size());
		expected_.clear();
		auto completion = Completion::Open;
		for (auto at = items_begin; at < items_end; ++at) {
			auto const item = items_[at];
			auto const& slot = grammar.slot(item.slot);
			if (auto const nt = core::alternative<Nonterminal>(slot)) {
				waits_.push_back({.nonterminal = *nt, .item = item});
			} else if (auto const lex = core::alternative<Lexeme>(slot)) {
				expected_.push_back(*lex);
			} else if (item.origin == 0 && grammar.rule(std::get<End>(slot).rule).lhs == grammar.start()) {
				completion = Completion::Complete;
			}
		}
		auto const waits_range = SpanRange{.begin = waits_begin, .end = core::narrow<std::uint32_t>(waits_.size())};
		std::ranges::sort(std::span{waits_}.subspan(waits_range.begin, waits_range.end - waits_range.begin), {}, &Wait::nonterminal);
		auto const leos_begin = core::narrow<std::uint32_t>(leos_.size());
		compute_leos(grammar, current, waits_range);
		auto const scanned_begin = core::narrow<std::uint32_t>(scanned_lexemes_.size());
		scanned_lexemes_.insert(scanned_lexemes_.end(), lexemes.begin(), lexemes.end());
		std::ranges::sort(expected_);
		auto const [first, last] = std::ranges::unique(expected_);
		expected_.erase(first, last);

		rows_.push_back({.items = {.begin = items_begin, .end = items_end}, .waits = waits_range,
		                 .leos = {.begin = leos_begin, .end = core::narrow<std::uint32_t>(leos_.size())},
		                 .scanned = {.begin = scanned_begin, .end = core::narrow<std::uint32_t>(scanned_lexemes_.size())},
		                 .byte_offset = end_byte, .lexer_start = dead_lexer, .completion = completion, .stamp = ++stamps_,
		                 .parent = parent ? rows_[*parent].stamp : 0, .key = key});
		closings_.clear();
		for (auto const lex : expected_) {
			if (auto const closing = grammar.closing(lex);
			    closing && closes_after(grammar, current, lex, std::get<Closing>(grammar.lexeme(*closing).placement).close)) {
				closings_.push_back(*closing);
			}
		}
		rows_.back().lexer_start = lexer_.start(grammar, expected_, closings_, guard);
		return current;
	}

	auto predict(Grammar const& grammar, Nonterminal nt, std::uint32_t current) -> void {
		if (predicted_[nt.index] == generation_) { return; }
		predicted_[nt.index] = generation_;
		for (auto const first : grammar.predictions(nt)) { add({.slot = first, .origin = current}); }
	}

	enum class LeoVisit : std::uint8_t { Unvisited, Visiting, Done, Cyclic };

	Lexer lexer_;
	std::vector<Row> rows_;
	std::vector<Item> items_;
	std::vector<Wait> waits_;
	std::vector<Leo> leos_;
	std::vector<Lexeme> scanned_lexemes_;
	SeenSet seen_;
	std::vector<std::uint64_t> predicted_;
	std::vector<std::uint64_t> scanned_;
	std::vector<Lexeme> ending_;
	std::vector<Lexeme> lazy_inner_;
	std::vector<Lexeme> expected_;
	std::vector<Lexeme> closings_;
	std::vector<Wait> leo_local_;
	std::vector<LeoVisit> leo_state_;
	std::vector<Item> leo_resolved_;
	std::vector<std::size_t> leo_path_;
	std::uint64_t generation_ = 0;
	std::uint64_t stamps_ = 0;
	std::size_t peak_row_items_ = 0;
	Health health_ = Health::Within;
};

}
