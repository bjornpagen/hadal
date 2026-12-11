// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:matcher;

import std;
import engine.core;
import engine.model;
import engine.regex;
import :compiled;
import :lexer;
import :parser;
import :tape;
import :tokens;

namespace engine::grammar {

export enum class MatchFault : std::uint8_t {
	/** The grammar does not allow the token here: it was not in the mask. */
	Refused,
	/** The output already ended. */
	Ended,
	/** The id names no token the grammar can allow. */
	UnknownToken,
	/** The lexer passed `max_lexer_states`. */
	LexerTooLarge,
	/** A parser row passed `max_row_items`. */
	RowTooLarge,
};

export struct [[nodiscard]] MatchError {
	MatchFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		// A matcher fails on its own grammar and output: the same tokens fail the same way again.
		switch (fault) {
		case MatchFault::Refused:
		case MatchFault::Ended:
		case MatchFault::UnknownToken:
		case MatchFault::LexerTooLarge:
		case MatchFault::RowTooLarge:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(MatchError const&) const -> bool = default;
};

/**
 * The tokens allowed at one position, in both layouts: bit `t % 64` of word `t / 64` of `tokens` for token id `t`,
 * the same for row bit `r` of `rows`, and the 32-bit warp-broadcast view `rows_u32` (bit `r % 32` of word `r / 32`).
 * A borrow of its matcher, valid until the matcher's next non-const call.
 */
export struct MaskView {
	std::span<std::uint64_t const> tokens;
	std::span<std::uint64_t const> rows;
	std::span<std::uint32_t const> rows_u32;

	[[nodiscard]] auto allows(Token token) const noexcept -> bool {
		auto const word = std::size_t{token} / 64;
		return word < tokens.size() && ((tokens[word] >> (token % 64U)) & 1U) != 0;
	}

	[[nodiscard]] auto allows_row(std::uint32_t row) const noexcept -> bool {
		auto const word = std::size_t{row} / 64;
		return word < rows.size() && ((rows[word] >> (row % 64U)) & 1U) != 0;
	}

	[[nodiscard]] auto count() const noexcept -> std::size_t {
		auto total = std::size_t{0};
		for (auto const word : tokens) {
			total += static_cast<std::size_t>(std::popcount(word));
		}
		return total;
	}

	/** The sole allowed token when `count() == 1`, otherwise nothing. */
	[[nodiscard]] auto sole_token() const noexcept -> std::optional<Token> {
		auto found = std::optional<Token>{};
		for (auto index = std::size_t{0}; index < tokens.size(); ++index) {
			auto const word = tokens[index];
			if (word == 0) {
				continue;
			}
			if (found || std::popcount(word) != 1) {
				return std::nullopt;
			}
			found = static_cast<Token>((index * 64) + static_cast<std::size_t>(std::countr_zero(word)));
		}
		return found;
	}
};

/** Whether the output has ended with an end token. */
enum class Phase : std::uint8_t {
	Open,
	Ended,
};

/** Whether the cached mask bitsets match the matcher's current committed position. */
enum class MaskState : std::uint8_t {
	Stale,
	Fresh,
};

/** Whether every string of a slice is known to keep the lexer going from a lexer state. */
enum class Containment : std::uint8_t {
	Unknown,
	Contained,
	Escapes,
};

/** The most (lexer, slice) state pairs a containment check explores before it answers no. */
inline constexpr std::size_t containment_budget = 64;

/**
 * One request's constrained decoding: its grammar, the committed parse, and the mask at the committed position.
 * Made on the engine thread from the grammar the boundary compiled; advanced by each committed token, rolled back
 * when drafts are rejected.
 */
export class Matcher {
public:
	[[nodiscard]] static auto make(Grammar grammar, Layout layout) -> Matcher {
		return Matcher{std::move(grammar), layout};
	}

	/** Commits one token. On failure nothing changes. */
	[[nodiscard]] auto advance(Vocabulary const& vocabulary, Token token) -> core::Result<void, MatchError> {
		if (phase_ == Phase::Ended) {
			return std::unexpected(MatchError{.fault = MatchFault::Ended});
		}
		if (vocabulary.ends_with(token)) {
			if (!parser_.accepting(grammar_, committed_)) {
				return std::unexpected(MatchError{.fault = MatchFault::Refused});
			}
			history_.push_back(committed_);
			phase_ = Phase::Ended;
			mask_state_ = MaskState::Stale;
			return {};
		}
		auto const bytes = vocabulary.bytes(token);
		if (!bytes) {
			return std::unexpected(MatchError{.fault = MatchFault::UnknownToken});
		}
		auto position = committed_;
		for (auto const letter : *bytes) {
			auto const next = parser_.advance(grammar_, position, std::bit_cast<std::uint8_t>(letter));
			if (auto const fault = health(); fault) {
				return std::unexpected(*fault);
			}
			if (!next) {
				return std::unexpected(MatchError{.fault = MatchFault::Refused});
			}
			position = *next;
		}
		history_.push_back(committed_);
		committed_ = position;
		mask_state_ = MaskState::Stale;
		return {};
	}

	/** Takes back the last `tokens` committed tokens. */
	auto rollback(std::size_t tokens) -> void {
		core::invariant(tokens <= history_.size());
		if (tokens == 0) {
			return;
		}
		committed_ = history_[history_.size() - tokens];
		history_.resize(history_.size() - tokens);
		phase_ = Phase::Open;
		mask_state_ = MaskState::Stale;
		parser_.truncate(committed_.top);
	}

	/** Tokens committed so far, the end token included. */
	[[nodiscard]] auto committed() const -> std::size_t {
		return history_.size();
	}

	/** Whether the output may end here. */
	[[nodiscard]] auto accepting() -> bool {
		return phase_ == Phase::Open && parser_.accepting(grammar_, committed_);
	}

	[[nodiscard]] auto ended() const -> bool {
		return phase_ == Phase::Ended;
	}

	/** The tokens allowed next. After the end token, none. */
	[[nodiscard]] auto mask(Vocabulary const& vocabulary) -> core::Result<MaskView, MatchError> {
		bits_.clear();
		if (phase_ == Phase::Open) {
			if (parser_.accepting(grammar_, committed_)) {
				for (auto const end : vocabulary.ends()) {
					bits_.set(Leaf{.token = end.token, .row = end.row});
				}
			}
			for (auto const [index, one] : std::views::enumerate(vocabulary.slices())) {
				slice(one, core::narrow<std::size_t>(index));
			}
			walk(vocabulary.rest());
		}
		if (auto const fault = health(); fault) {
			mask_state_ = MaskState::Stale;
			return std::unexpected(*fault);
		}
		sync_rows_u32();
		mask_state_ = MaskState::Fresh;
		return MaskView{.tokens = bits_.tokens, .rows = bits_.rows, .rows_u32 = rows_u32_};
	}

	/**
	 * Grammar Jump-Forward: discovers up to `max_tokens` consecutive deterministic forced tokens (where `mask` has
	 * popcount == 1 and the grammar is neither ended nor accepting). Non-mutating and rollback-safe: restores the
	 * matcher's committed position and cached mask before returning, so the caller can verify and commit any prefix.
	 */
	[[nodiscard]] auto forced_chain(Vocabulary const& vocabulary, std::size_t max_tokens) -> core::Result<std::vector<Token>, MatchError> {
		auto chain = std::vector<Token>{};
		if (phase_ == Phase::Ended || max_tokens == 0 || parser_.accepting(grammar_, committed_)) {
			return chain;
		}
		if (mask_state_ == MaskState::Stale) {
			auto const refreshed = mask(vocabulary);
			if (!refreshed) {
				return std::unexpected(refreshed.error());
			}
		}
		auto const first = MaskView{.tokens = bits_.tokens, .rows = bits_.rows, .rows_u32 = rows_u32_}.sole_token();
		if (!first || vocabulary.ends_with(*first)) {
			return chain;
		}
		auto saved_bits = bits_;
		auto saved_rows_u32 = rows_u32_;
		chain.reserve(max_tokens);
		auto error = std::optional<MatchError>{};
		if (auto const stepped = advance(vocabulary, *first); !stepped) {
			error = stepped.error();
		} else {
			chain.push_back(*first);
		}
		while (!error && chain.size() < max_tokens && phase_ == Phase::Open) {
			if (parser_.accepting(grammar_, committed_)) {
				break;
			}
			auto const next_mask = mask(vocabulary);
			if (!next_mask) {
				error = next_mask.error();
				break;
			}
			auto const sole = next_mask->sole_token();
			if (!sole || vocabulary.ends_with(*sole)) {
				break;
			}
			if (auto const stepped = advance(vocabulary, *sole); !stepped) {
				error = stepped.error();
				break;
			}
			chain.push_back(*sole);
		}
		rollback(chain.size());
		bits_ = std::move(saved_bits);
		rows_u32_ = std::move(saved_rows_u32);
		mask_state_ = MaskState::Fresh;
		if (error) {
			return std::unexpected(*error);
		}
		return chain;
	}

	/** Whether `token` is allowed by the fresh mask at the current position (requires a fresh `mask` call). */
	[[nodiscard]] auto allows(Token token) const noexcept -> bool {
		core::invariant(mask_state_ == MaskState::Fresh);
		auto const word = std::size_t{token} / 64;
		return word < bits_.tokens.size() && ((bits_.tokens[word] >> (token % 64U)) & 1U) != 0;
	}

	/** All 32-bit warp-broadcast row-order mask words for the fresh mask at the current position. */
	[[nodiscard]] auto rows_u32() const noexcept -> std::span<std::uint32_t const> {
		core::invariant(mask_state_ == MaskState::Fresh);
		return rows_u32_;
	}

	/** One TP2 card's 32-bit warp-broadcast mask words in its lm_head row order (requires `engine_layout` and a fresh mask). */
	[[nodiscard]] auto card_mask_u32(model::Card card) const noexcept -> std::span<std::uint32_t const> {
		core::invariant(mask_state_ == MaskState::Fresh);
		auto constexpr card_words = model::card_mask_words * 2;
		auto const offset = std::size_t{std::to_underlying(card)} * card_words;
		core::invariant(offset + card_words <= rows_u32_.size());
		return std::span<std::uint32_t const>{rows_u32_}.subspan(offset, card_words);
	}

	/** The lexer states and parser rows this matcher holds: its memory, for bounds and benchmarks. */
	[[nodiscard]] auto footprint() const -> std::pair<std::size_t, std::size_t> {
		return {lexer_states(), parser_.rows()};
	}

	/** Peak Earley items held in any computed row so far (O(1) on deterministic right-recursive grammars with Leo). */
	[[nodiscard]] auto peak_row_items() const -> std::size_t {
		return parser_.peak_row_items();
	}

	/**
	 * Extracts the post-EOS binary `"HDT1"` derivation tape from the committed parse (valid whenever the matcher is
	 * accepting or ended), embedding `sha256` in bytes 8..39. Returns `std::nullopt` if the parse is not complete.
	 */
	[[nodiscard]] auto extract_derivation_tape(std::span<std::uint8_t const, 32> sha256) -> std::optional<std::vector<std::uint8_t>> {
		return grammar::extract_derivation_tape(parser_, grammar_, committed_, sha256);
	}

private:
	Matcher(Grammar grammar, Layout layout)
	    : grammar_{std::move(grammar)}, parser_{grammar_}, bits_{Bits::sized(layout)}, rows_u32_(bits_.rows.size() * 2, 0) {
		committed_ = parser_.begin(grammar_);
	}

	auto sync_rows_u32() noexcept -> void {
		for (auto index = std::size_t{0}; index < bits_.rows.size(); ++index) {
			auto const word = bits_.rows[index];
			rows_u32_[index * 2] = static_cast<std::uint32_t>(word);
			rows_u32_[(index * 2) + 1] = static_cast<std::uint32_t>(word >> 32U);
		}
	}

	[[nodiscard]] auto lexer_states() const -> std::size_t {
		return parser_.lexer_states();
	}

	[[nodiscard]] auto health() -> std::optional<MatchError> {
		if (parser_.lexer().exhaustion() == Exhaustion::Exhausted) {
			return MatchError{.fault = MatchFault::LexerTooLarge};
		}
		if (parser_.health() == Health::RowTooLarge) {
			return MatchError{.fault = MatchFault::RowTooLarge};
		}
		return std::nullopt;
	}

	/** Sets the bits of the tokens of trie nodes [`begin`, `end`) the grammar allows from `from`, starting at a root child. */
	auto walk(Trie const& trie, std::uint32_t begin, std::uint32_t end, Position from) -> void {
		auto const& nodes = trie.nodes;
		frames_.clear();
		frames_.push_back(Frame{.end = end, .position = from});
		auto at = begin;
		while (at < end) {
			while (at >= frames_.back().end) {
				frames_.pop_back();
			}
			auto const& node = nodes[at];
			auto const next = parser_.advance(grammar_, frames_.back().position, node.byte);
			if (!next) {
				at += node.subtree;
				continue;
			}
			for (auto leaf = node.leaves_begin; leaf < node.leaves_end; ++leaf) {
				bits_.set(trie.leaves[leaf]);
			}
			if (node.subtree > 1) {
				frames_.push_back(Frame{.end = at + node.subtree, .position = *next});
			}
			++at;
		}
	}

	auto walk(Trie const& trie) -> void {
		walk(trie, 1, core::narrow<std::uint32_t>(trie.nodes.size()), committed_);
	}

	/**
	 * A slice's tokens at the committed position. Where every string of the slice keeps the lexer going, the bands
	 * clear of every counted bound are taken at once (they run from the shortest, so one set holds them), the bands
	 * past the bounds refused whole, and only the bands at a bound taken as below. Elsewhere every band branch by
	 * branch under the first byte: a branch whose position after its byte keeps the lexer going for every rest of the
	 * slice taken whole and the others walked. A position inside a marker (after `</thi`) escapes only under the few
	 * first bytes that continue the marker, and one near a bound only in a band or two, so the walk stays small.
	 */
	auto slice(Slice const& slice, std::size_t index) -> void {
		if (contained(slice, index, committed_.lexer, slice.characters.start()) != Containment::Contained) {
			for (auto const& band : slice.bands) {
				branches(slice, band, index);
			}
			return;
		}
		auto const clear = std::ranges::find_if(slice.bands, [this](Band const& band) {
			return !counts_clear(band.max_characters, committed_);
		});
		if (clear != slice.bands.begin()) {
			bits_.add(std::prev(clear)->through);
		}
		for (auto const& band : std::ranges::subrange(clear, slice.bands.end())) {
			if (!overruns(band, committed_)) {
				branches(slice, band, index);
			}
		}
	}

	auto branches(Slice const& slice, Band const& band, std::size_t index) -> void {
		auto taken = std::size_t{0};
		auto total = std::size_t{0};
		auto& kinds = branch_kinds_;
		kinds.assign(band.branches.size(), BranchKind::Refused);
		for (auto const [number, branch] : std::views::enumerate(band.branches)) {
			auto const byte = band.trie.nodes[branch.node].byte;
			total += branch.leaves.size();
			auto const characters = slice.characters.step(slice.characters.start(), byte);
			auto const next = parser_.advance(grammar_, committed_, byte);
			auto& kind = kinds[core::narrow<std::size_t>(number)];
			if (!next) {
				continue;
			}
			// Whole only when the byte stayed inside one lexeme: a lexeme ending or a row pushed is the parser's to judge.
			auto const inside = next->boundary == Boundary::Inside && next->top == committed_.top;
			if (inside && counts_clear(band.max_characters, *next) &&
			    contained(slice, index, next->lexer, characters) == Containment::Contained) {
				kind = BranchKind::Whole;
				taken += branch.leaves.size();
			} else {
				kind = BranchKind::Walked;
			}
		}
		// Taking the band whole and clearing what is not pays when most of it is allowed.
		auto const bulk = taken * 2 > total;
		if (bulk) {
			bits_.add(band.bits);
		}
		for (auto const [number, branch] : std::views::enumerate(band.branches)) {
			auto const kind = kinds[core::narrow<std::size_t>(number)];
			if (kind == BranchKind::Whole) {
				if (!bulk) {
					std::ranges::for_each(branch.leaves, [this](Leaf leaf) {
						bits_.set(leaf);
					});
				}
				continue;
			}
			if (bulk) {
				std::ranges::for_each(branch.leaves, [this](Leaf leaf) {
					bits_.clear(leaf);
				});
			}
			if (kind == BranchKind::Walked) {
				walk(band.trie, branch.node, branch.end, committed_);
			}
		}
	}

	/**
	 * Whether no token of the slice can bring a counted lexeme near its bound from this position: the cached
	 * containment is the automata's alone, and holds for the counts only this far below every bound.
	 */
	[[nodiscard]] auto counts_clear(std::uint32_t characters, Position at) -> bool {
		auto const& info = parser_.lexer().info(at.lexer);
		return std::ranges::all_of(info.counted, [&](Entry const& entry) {
			auto const& counting = grammar_.lexeme(entry.lexeme).counting.value();
			auto const reach = std::uint64_t{at.units} + characters + grammar_.remainders(counting).slack;
			return reach <= counting.max;
		});
	}

	/**
	 * Whether every token of a band would take every lexeme under way past its bound, where the slice keeps the lexer
	 * going: only counted lexemes are under way, no unit is half read, and the band's fewest units overrun every
	 * maximum. The lexer then dies with any token the unit cannot read, so the band's least count holds for all.
	 */
	[[nodiscard]] auto overruns(Band const& band, Position at) -> bool {
		auto const& info = parser_.lexer().info(at.lexer);
		if (info.counted.empty() || info.counted.size() != info.entries) {
			return false;
		}
		return std::ranges::all_of(info.counted, [&](Entry const& entry) {
			auto const& counting = grammar_.lexeme(entry.lexeme).counting.value();
			if (info.unit != grammar_.unit(counting.unit).start()) {
				return false;
			}
			auto const least = band.min_units.at(std::to_underlying(counting.unit));
			return std::uint64_t{at.units} + least > counting.max;
		});
	}

	/** Whether every rest of the slice's strings keeps the lexer going from a lexer state and a slice state, cached. */
	[[nodiscard]] auto contained(Slice const& slice, std::size_t index, LexerState state, regex::State characters) -> Containment {
		auto& cache = containment_.at(index);
		auto const width = slice.characters.states();
		auto const key = (std::size_t{state} * width) + characters;
		if (cache.size() <= key) {
			cache.resize((lexer_states() + 1) * width, Containment::Unknown);
		}
		if (cache[key] != Containment::Unknown) {
			return cache[key];
		}
		auto const answer = explore(slice, state, characters);
		cache[key] = answer;
		return answer;
	}

	[[nodiscard]] auto explore(Slice const& slice, LexerState start, regex::State characters_start) -> Containment {
		if (characters_start == regex::dead) {
			return Containment::Escapes;
		}
		auto& lexer = parser_.lexer();
		auto seen = std::vector<std::pair<LexerState, regex::State>>{{start, characters_start}};
		for (auto at = std::size_t{0}; at < seen.size(); ++at) {
			auto const [state, characters] = seen[at];
			for (auto byte = 0U; byte < 256U; ++byte) {
				auto const next_characters = slice.characters.step(characters, static_cast<std::uint8_t>(byte));
				if (next_characters == regex::dead) {
					continue;
				}
				auto const next = lexer.step(grammar_, state, static_cast<std::uint8_t>(byte));
				if (next == dead_lexer || lexer.ending(next) == Ending::Lazy) {
					return Containment::Escapes;
				}
				auto const pair = std::pair{next, next_characters};
				if (!std::ranges::contains(seen, pair)) {
					if (seen.size() >= containment_budget) {
						return Containment::Escapes;
					}
					seen.push_back(pair);
				}
			}
		}
		return Containment::Contained;
	}

	struct Frame {
		std::uint32_t end;
		Position position;
	};

	/** How a slice's branch enters a mask. */
	enum class BranchKind : std::uint8_t {
		Refused,
		Whole,
		Walked,
	};

	Grammar grammar_;
	Parser parser_;
	Position committed_{};
	std::vector<Position> history_;
	Phase phase_ = Phase::Open;
	MaskState mask_state_ = MaskState::Stale;
	Bits bits_;
	std::vector<std::uint32_t> rows_u32_;
	std::vector<Frame> frames_;
	std::vector<BranchKind> branch_kinds_;
	/** Per slice, by lexer state and slice state. */
	std::array<std::vector<Containment>, slice_count> containment_;
};

}
