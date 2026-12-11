// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:parser;

import std;
import engine.core;
import :builder;
import :compiled;
import :lexer;

namespace engine::grammar {

/** An Earley item: a rule's slot after the dot, and the row where the rule began. */
struct Item {
	std::uint32_t slot;
	std::uint32_t origin;

	[[nodiscard]] constexpr auto operator==(Item const&) const -> bool = default;
};

/** An item of a row whose dot stands before a nonterminal: what completing that nonterminal advances. */
struct Wait {
	Nonterminal nonterminal;
	Item item;
};

/** A deterministic right-final Earley chain cached at a row: completing `nonterminal` jumps straight to `item`. */
struct Leo {
	Nonterminal nonterminal;
	Item item;
};

/** How a row's lexemes were scanned: at a greedy end, a lazy end, or as the closing after a joined lexeme. */
enum class Scan : std::uint8_t {
	Greedy,
	Lazy,
	Close,
};

/** What scanning produced a row: the lexer state its lexemes ended in, and how. */
struct ScanKey {
	LexerState lexer;
	Scan scan;
	/** Which of the state's ending lexemes the count let end: a row from the same state can differ by it. */
	std::uint64_t kept;

	[[nodiscard]] constexpr auto operator==(ScanKey const&) const -> bool = default;
};

/** Whether the output may end at a row. */
enum class Completion : std::uint8_t {
	Open,
	Complete,
};

/**
 * One Earley set. Rows live on a stack; a row's items, waits, Leo entries and scanned lexemes are ranges of the
 * parser's flat arrays. Rows past the stack's top stay in place after a mask walk moves on, so the next walk or
 * advance that scans the same lexemes from the same parent reuses them instead of computing them again.
 */
struct Row {
	std::uint32_t items_begin;
	std::uint32_t items_end;
	std::uint32_t waits_begin;
	std::uint32_t waits_end;
	std::uint32_t leos_begin;
	std::uint32_t leos_end;
	std::uint32_t scanned_begin;
	std::uint32_t scanned_end;
	/** Byte offset in the output at the end of the lexeme that entered this row (0 for row 0). */
	std::uint32_t byte_offset;
	LexerState lexer_start;
	Completion completion;
	/** Identity: a stamp unique to this computation, its parent's stamp and the scan that made it. */
	std::uint64_t stamp;
	std::uint64_t parent;
	ScanKey key;
};

/** Whether a position is at a lexeme boundary or inside a lexeme. */
enum class Boundary : std::uint8_t {
	Between,
	Inside,
};

/** Maximum buffered bytes after a greedy accept inside one lexeme that can be rolled back and replayed. */
export inline constexpr std::size_t max_rollback_bytes = 64;

/** A greedy-accepting point earlier in the current lexeme, for bounded rollback when a longer prefix dies. */
struct AcceptPoint {
	LexerState lexer;
	std::uint32_t units;

	[[nodiscard]] constexpr auto operator==(AcceptPoint const&) const -> bool = default;
};

/** Bounded buffer of bytes consumed since the last greedy-accepting state inside the current lexeme. */
struct RollbackTail {
	std::optional<AcceptPoint> accept;
	std::uint8_t length;
	std::array<std::uint8_t, max_rollback_bytes> bytes;

	[[nodiscard]] constexpr auto span() const -> std::span<std::uint8_t const> {
		return std::span<std::uint8_t const>{bytes}.first(length);
	}

	[[nodiscard]] constexpr auto operator==(RollbackTail const& other) const -> bool {
		return accept == other.accept && length == other.length && std::ranges::equal(span(), other.span());
	}
};

/** A point in the output: the lexer's state, the rows above it on the stack, and whether a lexeme is under way. */
export struct Position {
	LexerState lexer;
	std::uint32_t top;
	Boundary boundary;
	/** Units counted in the lexeme under way, for its length bound; zero between lexemes. */
	std::uint32_t units;
	/** Total bytes consumed up to this position. */
	std::uint32_t byte_offset;
	/** Byte offset where the lexeme under way started (equals `byte_offset` when `Between`). */
	std::uint32_t lexeme_start;
	RollbackTail rollback;

	[[nodiscard]] constexpr auto operator==(Position const&) const -> bool = default;
};

static_assert(std::is_trivially_copyable_v<Position>, "Position stays trivially copyable for trie walks and rollback");

/** The most items one row may hold; past it the matcher fails (an ambiguous grammar run away). */
export inline constexpr std::size_t max_row_items = std::size_t{1} << 16U;

/** Whether a parser has stayed within its bounds. */
enum class Health : std::uint8_t {
	Within,
	RowTooLarge,
};

/**
 * The Earley parser over lexemes, advanced a byte at a time. A position names the parse after some output; advancing
 * from a position computes the next and may push rows; any earlier position stays valid as long as the rows below
 * its top are not replaced, which holds for every position a caller keeps (the committed ones, and a walk's
 * ancestors).
 */
class Parser {
public:
	explicit Parser(Grammar const& grammar) : predicted_(grammar.nonterminal_count(), 0), scanned_(grammar.lexeme_count(), 0) {}

	/** The position before any output. */
	[[nodiscard]] auto begin(Grammar const& grammar) -> Position {
		rows_.clear();
		items_.clear();
		waits_.clear();
		leos_.clear();
		scanned_lexemes_.clear();
		peak_row_items_ = 0;
		auto const index = compute(grammar, std::nullopt, ScanKey{.lexer = dead_lexer, .scan = Scan::Greedy, .kept = ~std::uint64_t{0}},
		                           {}, std::nullopt, 0);
		return Position{.lexer = rows_[index].lexer_start,
		                .top = index + 1,
		                .boundary = Boundary::Between,
		                .units = 0,
		                .byte_offset = 0,
		                .lexeme_start = 0,
		                .rollback = RollbackTail{}};
	}

	/** The position after one more byte, or nothing when the grammar refuses it there. */
	[[nodiscard]] auto advance(Grammar const& grammar, Position const& from, std::uint8_t byte) -> std::optional<Position> {
		auto next = lexer_.step(grammar, from.lexer, byte);
		auto top = from.top;
		auto units = from.units;
		auto lexeme_start = from.boundary == Boundary::Between ? from.byte_offset : from.lexeme_start;
		auto rollback = from.boundary == Boundary::Between ? RollbackTail{} : from.rollback;
		if (next == dead_lexer) {
			if (from.boundary == Boundary::Between) {
				return std::nullopt;
			}
			// The lexeme ends before this byte if it can; otherwise roll back to the last greedy accept in this lexeme.
			auto const& info = lexer_.info(from.lexer);
			auto const [ending, kept] = ending_with(grammar, info.greedy, from.units);
			if (ending.empty()) {
				if (!from.rollback.accept) {
					return std::nullopt;
				}
				return rollback_and_replay(grammar, from, *from.rollback.accept, byte);
			}
			top = push(grammar, top, ScanKey{.lexer = from.lexer, .scan = Scan::Greedy, .kept = kept}, ending, info.guard,
			           from.byte_offset) +
			      1;
			auto const start = rows_[top - 1].lexer_start;
			next = lexer_.step(grammar, start, byte);
			if (next == dead_lexer) {
				return std::nullopt;
			}
			units = lexer_.ticked(start, byte) ? 1 : 0;
			lexeme_start = from.byte_offset;
			rollback = RollbackTail{};
		} else {
			units += lexer_.ticked(from.lexer, byte) ? 1 : 0;
		}
		auto const next_offset = from.byte_offset + 1;
		auto const& info = lexer_.info(next);
		if (!feasible(grammar, info, units)) {
			return std::nullopt;
		}
		if (lexer_.ending(next) == Ending::Lazy) {
			auto const [ending, kept] = ending_with(grammar, info.lazy, units);
			// A lazy lexeme whose count is outside its bound does not end here; the text goes on.
			if (!ending.empty()) {
				auto inner = std::vector<Lexeme>{};
				auto close = std::optional<Lexeme>{};
				auto close_bytes = std::uint32_t{0};
				for (auto const lexeme : ending) {
					if (auto const closing = core::alternative<Closing>(grammar.lexeme(lexeme).placement)) {
						inner.push_back(closing->inner);
						close = closing->close;
						close_bytes = closing->close_bytes;
					}
				}
				if (close) {
					// A lexeme joined to its region's closing matched: the lexeme, then the closing, are scanned.
					std::ranges::sort(inner);
					core::invariant(next_offset >= close_bytes);
					auto const inner_end = next_offset - close_bytes;
					top = push(grammar, top, ScanKey{.lexer = next, .scan = Scan::Lazy, .kept = kept}, inner, info.guard, inner_end) + 1;
					if (empty(top - 1)) {
						return std::nullopt;
					}
					auto const closes = std::array{*close};
					top =
					    push(grammar, top, ScanKey{.lexer = next, .scan = Scan::Close, .kept = kept}, closes, std::nullopt, next_offset) +
					    1;
				} else {
					top =
					    push(grammar, top, ScanKey{.lexer = next, .scan = Scan::Lazy, .kept = kept}, ending, info.guard, next_offset) + 1;
				}
				if (empty(top - 1)) {
					return std::nullopt;
				}
				return Position{.lexer = rows_[top - 1].lexer_start,
				                .top = top,
				                .boundary = Boundary::Between,
				                .units = 0,
				                .byte_offset = next_offset,
				                .lexeme_start = next_offset,
				                .rollback = RollbackTail{}};
			}
		}
		if (!info.greedy.empty() && !ending_with(grammar, info.greedy, units).first.empty()) {
			rollback.accept = AcceptPoint{.lexer = next, .units = units};
			rollback.length = 0;
		} else if (rollback.accept) {
			if (rollback.length < max_rollback_bytes) {
				rollback.bytes.at(rollback.length) = byte;
				++rollback.length;
			} else {
				rollback.accept = std::nullopt;
				rollback.length = 0;
			}
		}
		return Position{.lexer = next,
		                .top = top,
		                .boundary = Boundary::Inside,
		                .units = units,
		                .byte_offset = next_offset,
		                .lexeme_start = lexeme_start,
		                .rollback = rollback};
	}

	/**
	 * Commits any in-progress lexeme (including bounded rollback at EOF) and returns the final row index if the parse
	 * is complete there, or nothing otherwise.
	 */
	[[nodiscard]] auto finalize(Grammar const& grammar, Position const& at) -> std::optional<std::uint32_t> {
		if (at.boundary == Boundary::Between) {
			return rows_[at.top - 1].completion == Completion::Complete ? std::optional<std::uint32_t>{at.top - 1} : std::nullopt;
		}
		auto const& info = lexer_.info(at.lexer);
		auto const [ending, kept] = ending_with(grammar, info.greedy, at.units);
		if (ending.empty()) {
			if (!at.rollback.accept) {
				return std::nullopt;
			}
			auto const replayed = rollback_and_replay(grammar, at, *at.rollback.accept, std::nullopt);
			if (!replayed) {
				return std::nullopt;
			}
			return finalize(grammar, *replayed);
		}
		auto const index =
		    push(grammar, at.top, ScanKey{.lexer = at.lexer, .scan = Scan::Greedy, .kept = kept}, ending, info.guard, at.byte_offset);
		return rows_[index].completion == Completion::Complete ? std::optional<std::uint32_t>{index} : std::nullopt;
	}

	/** Whether the output may end at a position: its lexeme, if one is under way, ends there and the parse is complete. */
	[[nodiscard]] auto accepting(Grammar const& grammar, Position const& at) -> bool {
		return finalize(grammar, at).has_value();
	}

	/**
	 * The lexemes of `list` a lexeme ending with `units` counted may end as: every one but the counted ones whose
	 * bound the count is outside, with a mask of which were kept (all ones when none is counted).
	 */
	[[nodiscard]] auto ending_with(Grammar const& grammar, std::span<Lexeme const> list, std::uint32_t units) -> std::pair<std::span<Lexeme const>, std::uint64_t> {
		auto const counted = [&grammar](Lexeme lexeme) { return grammar.lexeme(lexeme).counting.has_value(); };
		if (std::ranges::none_of(list, counted)) {
			return {list, ~std::uint64_t{0}};
		}
		// Counted lexemes accept at most a few at one point (strings of one place in a JSON document).
		core::invariant(list.size() <= 64);
		ending_.clear();
		auto kept = std::uint64_t{0};
		for (auto const [index, lexeme] : std::views::enumerate(list)) {
			auto const& counting = grammar.lexeme(lexeme).counting;
			if (!counting || counting->accepts(units)) {
				ending_.push_back(lexeme);
				kept |= std::uint64_t{1} << static_cast<std::uint64_t>(index);
			}
		}
		return {ending_, kept};
	}

	/** Whether a lexer state can go on with `units` counted: some lexeme in it is uncounted, or within its bound. */
	[[nodiscard]] static auto feasible(Grammar const& grammar, Info const& info, std::uint32_t units) -> bool {
		if (info.counted.size() < info.entries) {
			return true;
		}
		return std::ranges::any_of(info.counted, [&](Entry const& entry) {
			auto const& counting = grammar.lexeme(entry.lexeme).counting.value();
			return counting.feasible(grammar.remainders(counting), entry.state, info.unit.value(), units);
		});
	}

	/** Whether a row holds no items: scanning reached it, but no parse goes on from it. */
	[[nodiscard]] auto empty(std::uint32_t row) const -> bool {
		return rows_[row].items_begin == rows_[row].items_end;
	}

	/** Drops every row above `top`, so memory follows the committed output after a rollback. */
	auto truncate(std::uint32_t top) -> void {
		if (rows_.size() <= top) {
			return;
		}
		items_.resize(rows_[top].items_begin);
		waits_.resize(rows_[top].waits_begin);
		leos_.resize(rows_[top].leos_begin);
		scanned_lexemes_.resize(rows_[top].scanned_begin);
		rows_.resize(top);
	}

	[[nodiscard]] auto lexer() -> Lexer& {
		return lexer_;
	}

	[[nodiscard]] auto lexer_states() const -> std::size_t {
		return lexer_.states();
	}

	[[nodiscard]] auto health() const -> Health {
		return health_;
	}

	[[nodiscard]] auto rows() const -> std::size_t {
		return rows_.size();
	}

	/** Peak number of Earley items held by any computed row since `begin`. */
	[[nodiscard]] auto peak_row_items() const -> std::size_t {
		return peak_row_items_;
	}

	[[nodiscard]] auto row(std::uint32_t index) const -> Row const& {
		return rows_[index];
	}

	[[nodiscard]] auto row_items(std::uint32_t index) const -> std::span<Item const> {
		auto const& target = rows_[index];
		return std::span{items_}.subspan(target.items_begin, target.items_end - target.items_begin);
	}

	[[nodiscard]] auto row_waits(std::uint32_t index) const -> std::span<Wait const> {
		auto const& target = rows_[index];
		return std::span{waits_}.subspan(target.waits_begin, target.waits_end - target.waits_begin);
	}

	[[nodiscard]] auto row_leos(std::uint32_t index) const -> std::span<Leo const> {
		auto const& target = rows_[index];
		return std::span{leos_}.subspan(target.leos_begin, target.leos_end - target.leos_begin);
	}

	[[nodiscard]] auto row_scanned(std::uint32_t index) const -> std::span<Lexeme const> {
		auto const& target = rows_[index];
		return std::span{scanned_lexemes_}.subspan(target.scanned_begin, target.scanned_end - target.scanned_begin);
	}

private:
	/** Commits the last greedy-accepting prefix inside `from`'s lexeme and replays the buffered tail (plus optional byte). */
	[[nodiscard]] auto rollback_and_replay(Grammar const& grammar, Position const& from, AcceptPoint accept,
	                                       std::optional<std::uint8_t> extra_byte) -> std::optional<Position> {
		auto const tail_length = from.rollback.length;
		core::invariant(tail_length > 0 && tail_length <= max_rollback_bytes);
		auto const tail_bytes = from.rollback.bytes;
		auto const accept_end = from.byte_offset - std::uint32_t{tail_length};
		auto const& accept_info = lexer_.info(accept.lexer);
		auto const [accept_ending, accept_kept] = ending_with(grammar, accept_info.greedy, accept.units);
		core::invariant(!accept_ending.empty());
		auto const pushed = push(grammar, from.top, ScanKey{.lexer = accept.lexer, .scan = Scan::Greedy, .kept = accept_kept},
		                         accept_ending, accept_info.guard, accept_end);
		if (empty(pushed)) {
			return std::nullopt;
		}
		auto pos = Position{.lexer = rows_[pushed].lexer_start,
		                    .top = pushed + 1,
		                    .boundary = Boundary::Between,
		                    .units = 0,
		                    .byte_offset = accept_end,
		                    .lexeme_start = accept_end,
		                    .rollback = RollbackTail{}};
		for (auto index = std::uint8_t{0}; index < tail_length; ++index) {
			auto const replayed = advance(grammar, pos, tail_bytes.at(index));
			if (!replayed) {
				return std::nullopt;
			}
			pos = *replayed;
		}
		if (extra_byte) {
			return advance(grammar, pos, *extra_byte);
		}
		return pos;
	}

	/** The row scanning `lexemes` makes from the row below `top`, placed at `top`: reused when it is already there. */
	[[nodiscard]] auto push(Grammar const& grammar, std::uint32_t top, ScanKey key, std::span<Lexeme const> lexemes,
	                        std::optional<Guard> guard, std::uint32_t end_byte) -> std::uint32_t {
		auto const parent = rows_[top - 1].stamp;
		if (rows_.size() > top && rows_[top].parent == parent && rows_[top].key == key) {
			rows_[top].byte_offset = end_byte;
			return top;
		}
		truncate(top);
		return compute(grammar, top - 1, key, lexemes, guard, end_byte);
	}

	auto add(Item item) -> void {
		auto const packed = (std::uint64_t{item.slot} << 32U) | item.origin;
		if (seen_.insert(packed).second) {
			items_.push_back(item);
		}
	}

	/** Starts a row's items: those of `parent` that scan one of `lexemes`, advanced past it (or the start's predictions). */
	auto kernel(Grammar const& grammar, std::optional<std::uint32_t> parent, std::span<Lexeme const> lexemes, std::uint32_t current) -> void {
		++generation_;
		seen_.clear();
		if (!parent) {
			predict(grammar, grammar.start(), current);
			return;
		}
		for (auto const lexeme : lexemes) {
			scanned_[lexeme.index] = generation_;
		}
		auto const& from = rows_[*parent];
		for (auto at = from.items_begin; at < from.items_end; ++at) {
			auto const item = items_[at];
			if (auto const lexeme = core::alternative<Lexeme>(grammar.slot(item.slot)); lexeme && scanned_[lexeme->index] == generation_) {
				add(Item{.slot = item.slot + 1, .origin = item.origin});
			}
		}
	}

	/** Completes and predicts the items from `items_begin` on, for row number `current`. */
	auto complete(Grammar const& grammar, std::size_t items_begin, std::uint32_t current) -> void {
		for (auto at = items_begin; at < items_.size(); ++at) {
			if (items_.size() - items_begin > max_row_items) {
				health_ = Health::RowTooLarge;
				break;
			}
			auto const item = items_[at];
			auto const& slot = grammar.slot(item.slot);
			if (auto const end = core::alternative<End>(slot)) {
				// Empty completions (origin == current) are covered by advancing over nullable nonterminals on prediction.
				if (item.origin == current) {
					continue;
				}
				auto const lhs = grammar.rule(end->rule).lhs;
				auto const& origin = rows_[item.origin];
				auto const leos = std::span{leos_}.subspan(origin.leos_begin, origin.leos_end - origin.leos_begin);
				if (auto const found = std::ranges::lower_bound(leos, lhs, {}, &Leo::nonterminal);
				    found != leos.end() && found->nonterminal == lhs) {
					add(found->item);
					continue;
				}
				auto const waits = std::span{waits_}.subspan(origin.waits_begin, origin.waits_end - origin.waits_begin);
				auto const first = std::ranges::lower_bound(waits, lhs, {}, &Wait::nonterminal);
				for (auto wait = first; wait != waits.end() && wait->nonterminal == lhs; ++wait) {
					add(Item{.slot = wait->item.slot + 1, .origin = wait->item.origin});
				}
			} else if (auto const nonterminal = core::alternative<Nonterminal>(slot)) {
				predict(grammar, *nonterminal, current);
				if (grammar.nullable(*nonterminal)) {
					add(Item{.slot = item.slot + 1, .origin = item.origin});
				}
			}
		}
	}

	/**
	 * Whether the row after row `row` scans `inner` expects `close`: computed into scratch past the stack and thrown
	 * away. A region's lexeme joined to its closing is offered only where this holds, so the lexer never runs into a
	 * closing the parse cannot take.
	 */
	[[nodiscard]] auto closes_after(Grammar const& grammar, std::uint32_t row, Lexeme inner, Lexeme close) -> bool {
		auto const mark = items_.size();
		auto const scanned = std::array{inner};
		kernel(grammar, row, scanned, row + 1);
		complete(grammar, mark, row + 1);
		auto const expects = std::ranges::any_of(std::span{items_}.subspan(mark), [&](Item const& item) {
			auto const lexeme = core::alternative<Lexeme>(grammar.slot(item.slot));
			return lexeme && *lexeme == close;
		});
		items_.resize(mark);
		return expects;
	}

	/** Computes deterministic right-final Leo transitive items for row `current` from its sorted waits. */
	auto compute_leos(Grammar const& grammar, std::uint32_t current, std::uint32_t waits_begin, std::uint32_t waits_end) -> void {
		enum class Visit : std::uint8_t {
			Unvisited,
			Visiting,
			Done,
			Cyclic,
		};
		auto local = std::vector<Wait>{};
		for (auto at = waits_begin; at < waits_end;) {
			auto const nt = waits_[at].nonterminal;
			auto end = at + 1;
			while (end < waits_end && waits_[end].nonterminal == nt) {
				++end;
			}
			// Row 0's start carries an implicit accept waiter, so collapsing it would skip Completion::Complete.
			if (end - at == 1 && (current != 0 || nt != grammar.start()) &&
			    std::holds_alternative<End>(grammar.slot(waits_[at].item.slot + 1))) {
				local.push_back(waits_[at]);
			}
			at = end;
		}
		if (local.empty()) {
			return;
		}
		auto state = std::vector<Visit>(local.size(), Visit::Unvisited);
		auto resolved = std::vector<Item>(local.size());
		auto path = std::vector<std::size_t>{};
		for (auto index = std::size_t{0}; index < local.size(); ++index) {
			if (state[index] != Visit::Unvisited) {
				continue;
			}
			path.clear();
			auto cur = index;
			auto target = std::optional<Item>{};
			while (true) {
				state[cur] = Visit::Visiting;
				path.push_back(cur);
				auto const& wait = local[cur];
				auto const end_slot = wait.item.slot + 1;
				auto const lhs = grammar.rule(std::get<End>(grammar.slot(end_slot)).rule).lhs;
				auto const orig = wait.item.origin;
				if (orig < current) {
					auto const& origin_row = rows_[orig];
					auto const origin_leos =
					    std::span{leos_}.subspan(origin_row.leos_begin, origin_row.leos_end - origin_row.leos_begin);
					auto const found = std::ranges::lower_bound(origin_leos, lhs, {}, &Leo::nonterminal);
					target = (found != origin_leos.end() && found->nonterminal == lhs) ? found->item
					                                                                   : Item{.slot = end_slot, .origin = orig};
					break;
				}
				auto const next_it = std::ranges::lower_bound(local, lhs, {}, &Wait::nonterminal);
				if (next_it == local.end() || next_it->nonterminal != lhs) {
					target = Item{.slot = end_slot, .origin = current};
					break;
				}
				auto const next_idx = core::narrow<std::size_t>(next_it - local.begin());
				if (state[next_idx] == Visit::Visiting || state[next_idx] == Visit::Cyclic) {
					break;
				}
				if (state[next_idx] == Visit::Done) {
					target = resolved[next_idx];
					break;
				}
				cur = next_idx;
			}
			for (auto const step : path) {
				if (target) {
					state[step] = Visit::Done;
					resolved[step] = *target;
				} else {
					state[step] = Visit::Cyclic;
				}
			}
		}
		for (auto index = std::size_t{0}; index < local.size(); ++index) {
			if (state[index] == Visit::Done) {
				leos_.push_back(Leo{.nonterminal = local[index].nonterminal, .item = resolved[index]});
			}
		}
	}

	/** Computes the row after `parent` scans `lexemes` (or the first row), on top of the stack. */
	[[nodiscard]] auto compute(Grammar const& grammar, std::optional<std::uint32_t> parent, ScanKey key, std::span<Lexeme const> lexemes,
	                           std::optional<Guard> guard, std::uint32_t end_byte) -> std::uint32_t {
		auto const current = core::narrow<std::uint32_t>(rows_.size());
		auto const items_begin = core::narrow<std::uint32_t>(items_.size());
		kernel(grammar, parent, lexemes, current);
		complete(grammar, items_begin, current);
		auto const items_end = core::narrow<std::uint32_t>(items_.size());
		peak_row_items_ = std::max(peak_row_items_, std::size_t{items_end - items_begin});
		auto const waits_begin = core::narrow<std::uint32_t>(waits_.size());
		auto expected = std::vector<Lexeme>{};
		auto completion = Completion::Open;
		for (auto at = items_begin; at < items_end; ++at) {
			auto const item = items_[at];
			auto const& slot = grammar.slot(item.slot);
			if (auto const nonterminal = core::alternative<Nonterminal>(slot)) {
				waits_.push_back(Wait{.nonterminal = *nonterminal, .item = item});
			} else if (auto const lexeme = core::alternative<Lexeme>(slot)) {
				expected.push_back(*lexeme);
			} else if (item.origin == 0 && grammar.rule(std::get<End>(slot).rule).lhs == grammar.start()) {
				completion = Completion::Complete;
			}
		}
		auto const waits_end = core::narrow<std::uint32_t>(waits_.size());
		std::ranges::sort(std::span{waits_}.subspan(waits_begin, waits_end - waits_begin), {}, &Wait::nonterminal);
		auto const leos_begin = core::narrow<std::uint32_t>(leos_.size());
		compute_leos(grammar, current, waits_begin, waits_end);
		auto const leos_end = core::narrow<std::uint32_t>(leos_.size());
		auto const scanned_begin = core::narrow<std::uint32_t>(scanned_lexemes_.size());
		scanned_lexemes_.insert(scanned_lexemes_.end(), lexemes.begin(), lexemes.end());
		auto const scanned_end = core::narrow<std::uint32_t>(scanned_lexemes_.size());
		std::ranges::sort(expected);
		auto const [first, last] = std::ranges::unique(expected);
		expected.erase(first, last);
		++stamps_;
		rows_.push_back(Row{
		    .items_begin = items_begin,
		    .items_end = items_end,
		    .waits_begin = waits_begin,
		    .waits_end = waits_end,
		    .leos_begin = leos_begin,
		    .leos_end = leos_end,
		    .scanned_begin = scanned_begin,
		    .scanned_end = scanned_end,
		    .byte_offset = end_byte,
		    .lexer_start = dead_lexer,
		    .completion = completion,
		    .stamp = stamps_,
		    .parent = parent ? rows_[*parent].stamp : 0,
		    .key = key,
		});
		auto closings = std::vector<Lexeme>{};
		for (auto const lexeme : expected) {
			auto const closing = grammar.closing(lexeme);
			if (closing && closes_after(grammar, current, lexeme, std::get<Closing>(grammar.lexeme(*closing).placement).close)) {
				closings.push_back(*closing);
			}
		}
		rows_.back().lexer_start = lexer_.start(grammar, expected, closings, guard);
		return current;
	}

	auto predict(Grammar const& grammar, Nonterminal nonterminal, std::uint32_t current) -> void {
		if (predicted_[nonterminal.index] == generation_) {
			return;
		}
		predicted_[nonterminal.index] = generation_;
		for (auto const first : grammar.predictions(nonterminal)) {
			add(Item{.slot = first, .origin = current});
		}
	}

	Lexer lexer_;
	std::vector<Row> rows_;
	std::vector<Item> items_;
	std::vector<Wait> waits_;
	std::vector<Leo> leos_;
	std::vector<Lexeme> scanned_lexemes_;
	std::unordered_set<std::uint64_t> seen_;
	std::vector<std::uint64_t> predicted_;
	std::vector<std::uint64_t> scanned_;
	/** Scratch for the lexemes a count lets end. */
	std::vector<Lexeme> ending_;
	std::uint64_t generation_ = 0;
	std::uint64_t stamps_ = 0;
	std::size_t peak_row_items_ = 0;
	Health health_ = Health::Within;
};

}
