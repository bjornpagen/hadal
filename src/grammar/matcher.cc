// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:matcher;

import std;
import engine.core;
import engine.model;
import engine.regex;
import engine.tokenizer;
import :compiled;
import :parser;
import :tape;
import :tokens;

namespace engine::grammar {

export enum class MatchFault : std::uint8_t { Refused, Ended, UnknownToken, LexerTooLarge, RowTooLarge };

export struct [[nodiscard]] MatchError {
	MatchFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case MatchFault::Refused: case MatchFault::Ended: case MatchFault::UnknownToken:
		case MatchFault::LexerTooLarge: case MatchFault::RowTooLarge:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(MatchError const&) const -> bool = default;
};

[[nodiscard]] inline auto bit_set(std::span<std::uint64_t const> words, std::uint32_t index) noexcept -> bool {
	auto const word = std::size_t{index} / 64;
	return word < words.size() && ((words[word] >> (index % 64U)) & 1U) != 0;
}

auto copy_rows_u32(std::span<std::uint32_t> dst, std::span<std::uint64_t const> src) noexcept -> void {
	constexpr auto half_max = std::numeric_limits<std::size_t>::max() / 2;
	auto const n = src.size();
	auto const d = dst.size();
	[[assume(n <= half_max && d == n * 2)]];
	for (auto i = std::size_t{0}; i < n; ++i) {
		auto const word = src[i];
		dst[i * 2] = static_cast<std::uint32_t>(word);
		dst[(i * 2) + 1] = static_cast<std::uint32_t>(word >> 32U);
	}
}

auto sync_identity_rows(std::span<std::uint64_t> rows, std::span<std::uint32_t> rows_u32,
                        std::span<std::uint64_t const> tokens) noexcept -> void {
	constexpr auto half_max = std::numeric_limits<std::size_t>::max() / 2;
	auto const n = tokens.size();
	auto const m = rows.size();
	auto const u = rows_u32.size();
	[[assume(n <= m && m <= half_max && u == m * 2)]];
	for (auto i = std::size_t{0}; i < n; ++i) { rows[i] = tokens[i]; }
	for (auto i = n; i < m; ++i) { rows[i] = 0; }
	for (auto i = std::size_t{0}; i < m; ++i) {
		auto const word = rows[i];
		rows_u32[i * 2] = static_cast<std::uint32_t>(word);
		rows_u32[(i * 2) + 1] = static_cast<std::uint32_t>(word >> 32U);
	}
}

/** Borrowed mask bitsets in token-id order, 64-bit row order, and 32-bit warp-broadcast row order. */
export struct MaskView {
	std::span<std::uint64_t const> tokens;
	std::span<std::uint64_t const> rows;
	std::span<std::uint32_t const> rows_u32;

	[[nodiscard]] auto allows(Token token) const noexcept -> bool { return bit_set(tokens, token); }
	[[nodiscard]] auto allows_row(std::uint32_t row) const noexcept -> bool { return bit_set(rows, row); }

	[[nodiscard]] auto count() const noexcept -> std::size_t {
		auto total = std::size_t{0};
		for (auto const word : tokens) { total += static_cast<std::size_t>(std::popcount(word)); }
		return total;
	}

	[[nodiscard]] auto sole_token() const noexcept -> std::optional<Token> {
		auto found = std::optional<Token>{};
		for (auto i = std::size_t{0}; i < tokens.size(); ++i) {
			auto const word = tokens[i];
			if (word == 0) { continue; }
			if (found || (word & (word - 1)) != 0) { return std::nullopt; }
			found = static_cast<Token>((i * 64) + static_cast<std::size_t>(std::countr_zero(word)));
		}
		return found;
	}
};

enum class Phase : std::uint8_t { Open, Ended };
enum class MaskState : std::uint8_t { Stale, Fresh };
enum class Containment : std::uint8_t { Unknown, Contained, Escapes };
inline constexpr std::size_t containment_budget = 64;

/** Per-request constrained decoder: incremental advance, rollback, containment-accelerated masking, and jump-forward. */
export class Matcher {
public:
	[[nodiscard]] static auto make(Grammar grammar, Layout layout) -> Matcher { return Matcher{std::move(grammar), layout}; }

	[[nodiscard]] auto advance(Vocabulary const& vocabulary, Token token) -> core::Result<void, MatchError> {
		if (phase_ == Phase::Ended) { return std::unexpected(MatchError{.fault = MatchFault::Ended}); }
		if (vocabulary.ends_with(token)) {
			if (!parser_.accepting(grammar_, committed_)) { return std::unexpected(MatchError{.fault = MatchFault::Refused}); }
			history_.push_back(committed_);
			byte_history_.push_back(committed_bytes_.size());
			phase_ = Phase::Ended;
			mask_state_ = MaskState::Stale;
			return {};
		}
		auto const bytes = vocabulary.bytes(token);
		if (!bytes) { return std::unexpected(MatchError{.fault = MatchFault::UnknownToken}); }
		auto position = committed_;
		for (auto const letter : *bytes) {
			auto const next = parser_.advance(grammar_, position, std::bit_cast<std::uint8_t>(letter));
			if (auto const fault = health()) { return std::unexpected(*fault); }
			if (!next) { return std::unexpected(MatchError{.fault = MatchFault::Refused}); }
			position = *next;
		}
		history_.push_back(committed_);
		byte_history_.push_back(committed_bytes_.size());
		committed_bytes_.append(*bytes);
		committed_ = position;
		mask_state_ = MaskState::Stale;
		return {};
	}

	auto rollback(std::size_t tokens) -> void {
		core::invariant(tokens <= history_.size());
		if (tokens == 0) { return; }
		committed_ = history_[history_.size() - tokens];
		history_.resize(history_.size() - tokens);
		committed_bytes_.resize(byte_history_[byte_history_.size() - tokens]);
		byte_history_.resize(byte_history_.size() - tokens);
		phase_ = Phase::Open;
		mask_state_ = MaskState::Stale;
		parser_.truncate(committed_.top);
	}

	[[nodiscard]] auto committed() const -> std::size_t { return history_.size(); }
	[[nodiscard]] auto accepting() -> bool { return phase_ == Phase::Open && parser_.accepting(grammar_, committed_); }
	[[nodiscard]] auto ended() const -> bool { return phase_ == Phase::Ended; }
	[[nodiscard]] auto footprint() const -> std::pair<std::size_t, std::size_t> { return {parser_.lexer_states(), parser_.rows()}; }
	[[nodiscard]] auto peak_row_items() const -> std::size_t { return parser_.peak_row_items(); }

	[[nodiscard]] auto mask(Vocabulary const& vocabulary) -> core::Result<MaskView, MatchError> {
		if (++mask_gen_ == 0) {
			for (auto& entry : first_byte_) { entry.gen = 0; }
			mask_gen_ = 1;
		}
		auto const identity = vocabulary.row_map() == RowMap::Identity;
		if (identity) { fill_mask<RowMap::Identity>(vocabulary); }
		else { fill_mask<RowMap::Permuted>(vocabulary); }
		if (auto const fault = health()) { mask_state_ = MaskState::Stale; return std::unexpected(*fault); }
		if (identity) { sync_identity_rows(bits_.rows, rows_u32_, bits_.tokens); }
		else { copy_rows_u32(rows_u32_, bits_.rows); }
		mask_state_ = MaskState::Fresh;
		return current_view();
	}

	/** Grammar Jump-Forward: discovers up to `max_tokens` forced single-choice tokens without mutating state. */
	[[nodiscard]] auto forced_chain(Vocabulary const& vocabulary, std::size_t max_tokens) -> core::Result<std::vector<Token>, MatchError> {
		enum class Snapshot : std::uint8_t { None, Saved };
		auto chain = std::vector<Token>{};
		auto snapshot = Snapshot::None;
		auto error = std::optional<MatchError>{};
		while (chain.size() < max_tokens && phase_ == Phase::Open && !parser_.accepting(grammar_, committed_)) {
			if (mask_state_ == MaskState::Stale) {
				if (auto const refreshed = mask(vocabulary); !refreshed) { error = refreshed.error(); break; }
			}
			auto const sole = current_view().sole_token();
			if (!sole || vocabulary.ends_with(*sole)) { break; }
			if (snapshot == Snapshot::None) {
				if (saved_bits_.tokens.empty()) {
					saved_bits_ = Bits::sized(layout_);
					saved_u32_.resize(rows_u32_.size(), 0);
				}
				saved_bits_.copy_from(bits_);
				std::ranges::copy(rows_u32_, saved_u32_.begin());
				chain.reserve(max_tokens);
				snapshot = Snapshot::Saved;
			}
			if (auto const stepped = advance(vocabulary, *sole); !stepped) { error = stepped.error(); break; }
			chain.push_back(*sole);
		}
		if (snapshot == Snapshot::Saved) {
			rollback(chain.size());
			std::swap(bits_, saved_bits_);
			std::swap(rows_u32_, saved_u32_);
			mask_state_ = MaskState::Fresh;
		}
		return error ? core::Result<std::vector<Token>, MatchError>{std::unexpected(*error)} : chain;
	}

	[[nodiscard]] auto allows(Token token) const noexcept -> bool {
		core::invariant(mask_state_ == MaskState::Fresh);
		return bit_set(bits_.tokens, token);
	}

	[[nodiscard]] auto rows_u32() const noexcept -> std::span<std::uint32_t const> {
		core::invariant(mask_state_ == MaskState::Fresh);
		return rows_u32_;
	}

	[[nodiscard]] auto card_mask_u32(model::Card card) const noexcept -> std::span<std::uint32_t const> {
		core::invariant(mask_state_ == MaskState::Fresh);
		auto constexpr card_words = model::card_mask_words * 2;
		auto const offset = std::size_t{std::to_underlying(card)} * card_words;
		core::invariant(offset + card_words <= rows_u32_.size());
		return std::span<std::uint32_t const>{rows_u32_}.subspan(offset, card_words);
	}

	[[nodiscard]] auto extract_derivation_tape(std::span<std::uint8_t const, 32> sha256) -> std::optional<std::vector<std::uint8_t>> {
		return grammar::extract_derivation_tape(parser_, grammar_, committed_, committed_bytes_, sha256);
	}

private:
	Matcher(Grammar grammar, Layout layout)
	    : grammar_{std::move(grammar)}, parser_{grammar_}, layout_{layout}, bits_{Bits::sized(layout)}, rows_u32_(bits_.rows.size() * 2, 0) {
		committed_ = parser_.begin(grammar_);
		frames_.reserve(64);
	}

	[[nodiscard]] auto current_view() const noexcept -> MaskView { return {.tokens = bits_.tokens, .rows = bits_.rows, .rows_u32 = rows_u32_}; }

	[[nodiscard]] auto health() const -> std::optional<MatchError> {
		if (parser_.lexer().exhaustion() == Exhaustion::Exhausted) { return MatchError{.fault = MatchFault::LexerTooLarge}; }
		if (parser_.health() == Health::RowTooLarge) { return MatchError{.fault = MatchFault::RowTooLarge}; }
		return std::nullopt;
	}

	template<RowMap Map>
	auto set_leaf(Leaf l) noexcept -> void {
		if constexpr (Map == RowMap::Identity) { bits_.set_token(l.token); }
		else { bits_.set(l); }
	}

	template<RowMap Map>
	auto clear_leaf(Leaf l) noexcept -> void {
		if constexpr (Map == RowMap::Identity) { bits_.clear_token(l.token); }
		else { bits_.clear(l); }
	}

	template<RowMap Map>
	auto add_bits(Bits const& other) noexcept -> void {
		if constexpr (Map == RowMap::Identity) { bits_.add_tokens(other); }
		else { bits_.add(other); }
	}

	template<RowMap Map>
	auto fill_mask(Vocabulary const& vocabulary) -> void {
		if constexpr (Map == RowMap::Identity) { bits_.clear_tokens(); }
		else { bits_.clear(); }
		if (phase_ != Phase::Open) { return; }
		if (parser_.accepting(grammar_, committed_)) {
			for (auto const end : vocabulary.ends()) { set_leaf<Map>({.token = end.token, .row = end.row}); }
		}
		for (auto const [i, one] : std::views::enumerate(vocabulary.slices())) { slice<Map>(one, core::narrow<std::size_t>(i)); }
		walk_rest<Map>(vocabulary.rest());
	}

	enum class FirstByteKind : std::uint8_t { Refused, Inside, Crossed };
	struct FirstByte { std::uint64_t gen; FirstByteKind kind; LexerState lexer; std::uint32_t units; };

	[[nodiscard]] auto first_byte(std::uint8_t byte) -> FirstByte const& {
		auto& slot = first_byte_.at(byte);
		if (slot.gen == mask_gen_) [[likely]] { return slot; }
		auto const next = parser_.advance(grammar_, committed_, byte);
		slot.gen = mask_gen_;
		if (!next) {
			slot.kind = FirstByteKind::Refused;
		} else if (next->boundary == Boundary::Inside && next->top == committed_.top) {
			slot.kind = FirstByteKind::Inside;
			slot.lexer = next->lexer;
			slot.units = next->units;
		} else {
			slot.kind = FirstByteKind::Crossed;
		}
		return slot;
	}

	template<RowMap Map>
	auto walk(Trie const& trie, std::uint32_t begin, std::uint32_t end, Position const& from) -> void {
		auto& lexer = parser_.lexer();
		frames_.clear();
		if (from.rollback.length > 0) {
			if (frame_tails_.empty()) { frame_tails_.resize(1); }
			frame_tails_[0] = from.rollback.bytes;
		}
		frames_.push_back(frame_of(end, from));
		for (auto at = begin; at < end;) {
			while (at >= frames_.back().end) { frames_.pop_back(); }
			auto const depth = frames_.size() - 1;
			auto const& f = frames_[depth];
			auto const& node = trie.nodes[at];
			auto const [next, tick] = lexer.step_tick(grammar_, f.lexer, node.byte);
			if (next == dead_lexer && f.boundary == Boundary::Between) { at += node.subtree; continue; }
			if (next != dead_lexer) [[likely]] {
				auto const fl = lexer.flags(next);
				if ((fl & Lexer::flag_lazy) == 0) [[likely]] {
					auto const units = f.units + tick;
					if ((fl & Lexer::flag_all_counted) != 0 && !Parser::feasible(grammar_, lexer.info(next), units)) {
						at += node.subtree;
						continue;
					}
					for (auto leaf = node.leaves_begin; leaf < node.leaves_end; ++leaf) { set_leaf<Map>(trie.leaves[leaf]); }
					if (node.subtree == 1) { ++at; continue; }
					auto const greedy_ok = (fl & Lexer::flag_has_greedy) != 0 &&
					                       ((fl & Lexer::flag_greedy_counted) == 0 ||
					                        !parser_.filter_counted(grammar_, lexer.info(next).greedy, units).first.empty());
					auto const top = f.top;
					auto const next_offset = f.byte_offset + 1;
					auto const lex_start = f.boundary == Boundary::Between ? f.byte_offset : f.lexeme_start;
					if (greedy_ok) {
						frames_.push_back({.end = at + node.subtree, .lexer = next, .top = top, .units = units, .byte_offset = next_offset,
						                   .lexeme_start = lex_start, .accept = AcceptPoint{.lexer = next, .units = units},
						                   .boundary = Boundary::Inside, .tail_len = 0});
					} else if (f.boundary == Boundary::Between || !f.accept || f.tail_len >= max_rollback_bytes) {
						frames_.push_back({.end = at + node.subtree, .lexer = next, .top = top, .units = units, .byte_offset = next_offset,
						                   .lexeme_start = lex_start, .accept = std::nullopt, .boundary = Boundary::Inside, .tail_len = 0});
					} else {
						auto const child = frames_.size();
						auto const next_len = f.tail_len;
						auto const accept = f.accept;
						if (frame_tails_.size() <= child) { frame_tails_.resize(child + 1); }
						if (next_len > 0) { frame_tails_[child] = frame_tails_[depth]; }
						frame_tails_[child].at(next_len) = node.byte;
						frames_.push_back({.end = at + node.subtree, .lexer = next, .top = top, .units = units, .byte_offset = next_offset,
						                   .lexeme_start = lex_start, .accept = accept, .boundary = Boundary::Inside,
						                   .tail_len = static_cast<std::uint8_t>(std::uint32_t{next_len} + 1U)});
					}
					++at;
					continue;
				}
			}
			auto pos = Position{.lexer = f.lexer, .top = f.top, .boundary = f.boundary, .units = f.units, .byte_offset = f.byte_offset,
			                    .lexeme_start = f.lexeme_start, .rollback = {.accept = f.accept, .length = f.tail_len, .bytes = {}}};
			if (f.tail_len > 0) { pos.rollback.bytes = frame_tails_[depth]; }
			auto const advanced = parser_.advance(grammar_, pos, node.byte);
			if (!advanced) { at += node.subtree; continue; }
			for (auto leaf = node.leaves_begin; leaf < node.leaves_end; ++leaf) { set_leaf<Map>(trie.leaves[leaf]); }
			if (node.subtree > 1) {
				auto const child = frames_.size();
				if (advanced->rollback.length > 0) {
					if (frame_tails_.size() <= child) { frame_tails_.resize(child + 1); }
					frame_tails_[child] = advanced->rollback.bytes;
				}
				frames_.push_back(frame_of(at + node.subtree, *advanced));
			}
			++at;
		}
	}

	template<RowMap Map>
	auto walk_rest(Trie const& trie) -> void {
		auto const size = core::narrow<std::uint32_t>(trie.nodes.size());
		for (auto at = std::uint32_t{1}; at < size;) {
			auto const& node = trie.nodes[at];
			auto const sub_end = at + node.subtree;
			auto const& cached = first_byte_.at(node.byte);
			if (cached.gen != mask_gen_ || cached.kind != FirstByteKind::Refused) {
				walk<Map>(trie, at, sub_end, committed_);
			}
			at = sub_end;
		}
	}

	template<RowMap Map>
	auto slice(Slice const& slice, std::size_t index) -> void {
		if (contained(slice, index, committed_.lexer, slice.characters.start()) != Containment::Contained) {
			for (auto const& band : slice.bands) { branches<Map>(slice, band, index); }
			return;
		}
		auto const clear = std::ranges::find_if(slice.bands, [this](Band const& b) {
			return !counts_clear(b.max_characters, committed_.lexer, committed_.units);
		});
		if (clear != slice.bands.begin()) { add_bits<Map>(std::prev(clear)->through); }
		for (auto const& band : std::ranges::subrange(clear, slice.bands.end())) {
			if (!overruns(band, committed_)) { branches<Map>(slice, band, index); }
		}
	}

	template<RowMap Map>
	auto branches(Slice const& slice, Band const& band, std::size_t index) -> void {
		if (band.branches.empty()) { return; }
		core::invariant(band.branches.size() <= branch_kinds_.size());
		auto taken = std::size_t{0};
		auto total = std::size_t{0};
		for (auto const [number, branch] : std::views::enumerate(band.branches)) {
			auto const idx = core::narrow<std::size_t>(number);
			auto const byte = band.trie.nodes[branch.node].byte;
			total += branch.leaves.size();
			auto const& next = first_byte(byte);
			if (next.kind == FirstByteKind::Refused) {
				branch_kinds_.at(idx) = BranchKind::Refused;
				continue;
			}
			auto const chars = slice.characters.step(slice.characters.start(), byte);
			if (next.kind == FirstByteKind::Inside && counts_clear(band.max_characters, next.lexer, next.units) &&
			    contained(slice, index, next.lexer, chars) == Containment::Contained) {
				branch_kinds_.at(idx) = BranchKind::Whole;
				taken += branch.leaves.size();
			} else {
				branch_kinds_.at(idx) = BranchKind::Walked;
			}
		}
		// Only stream the full band bitset when net set bits outweigh the memory bandwidth of `add_bits`.
		auto const bulk = taken * 2 > total + (bits_.tokens.size() / 2);
		if (bulk) { add_bits<Map>(band.bits); }
		for (auto const [number, branch] : std::views::enumerate(band.branches)) {
			auto const kind = branch_kinds_.at(core::narrow<std::size_t>(number));
			if (kind == BranchKind::Whole) {
				if (!bulk) { std::ranges::for_each(branch.leaves, [this](Leaf l) { set_leaf<Map>(l); }); }
				continue;
			}
			if (bulk) { std::ranges::for_each(branch.leaves, [this](Leaf l) { clear_leaf<Map>(l); }); }
			if (kind == BranchKind::Walked) { walk<Map>(band.trie, branch.node, branch.end, committed_); }
		}
	}

	[[nodiscard]] auto counts_clear(std::uint32_t characters, LexerState lexer, std::uint32_t units) const -> bool {
		return std::uint64_t{units} + characters < parser_.lexer().clear_budget(lexer);
	}

	[[nodiscard]] auto overruns(Band const& band, Position const& at) const -> bool {
		auto const& info = parser_.lexer().info(at.lexer);
		return !info.counted.empty() && info.counted.size() == info.entries &&
		       std::ranges::all_of(info.counted, [&](Entry const& e) {
			       auto const& c = grammar_.lexeme(e.lexeme).counting.value();
			       return info.unit == grammar_.unit(c.unit).start() && std::uint64_t{at.units} + band.min_units.at(std::to_underlying(c.unit)) > c.max;
		       });
	}

	[[nodiscard]] auto contained(Slice const& slice, std::size_t index, LexerState state, regex::State characters) -> Containment {
		auto& cache = containment_.at(index);
		auto const width = slice.characters.states();
		auto const key = (std::size_t{state} * width) + characters;
		if (cache.size() <= key) { cache.resize((parser_.lexer_states() + 1) * width, Containment::Unknown); }
		return cache[key] != Containment::Unknown ? cache[key] : (cache[key] = explore(slice, state, characters));
	}

	[[nodiscard]] auto explore(Slice const& slice, LexerState start, regex::State chars_start) -> Containment {
		if (chars_start == regex::dead) { return Containment::Escapes; }
		auto& lexer = parser_.lexer();
		auto seen = std::array<std::uint64_t, containment_budget>{};
		seen[0] = (std::uint64_t{start} << 32U) | chars_start;
		auto count = std::size_t{1};
		auto prev_pair = seen[0];
		for (auto at = std::size_t{0}; at < count; ++at) {
			auto const state = static_cast<LexerState>(seen.at(at) >> 32U);
			auto const chars = static_cast<regex::State>(seen.at(at));
			for (auto byte = 0U; byte < 256U; ++byte) {
				auto const next_chars = slice.characters.step(chars, static_cast<std::uint8_t>(byte));
				if (next_chars == regex::dead) { continue; }
				auto const next = lexer.step(grammar_, state, static_cast<std::uint8_t>(byte));
				if (next == dead_lexer || lexer.ending(next) == Ending::Lazy) { return Containment::Escapes; }
				auto const pair = (std::uint64_t{next} << 32U) | next_chars;
				if (pair == prev_pair) { continue; }
				prev_pair = pair;
				if (!std::ranges::contains(std::span<std::uint64_t const>{seen}.first(count), pair)) {
					if (count >= containment_budget) { return Containment::Escapes; }
					seen.at(count++) = pair;
				}
			}
		}
		return Containment::Contained;
	}

	struct Frame {
		std::uint32_t end;
		LexerState lexer;
		std::uint32_t top;
		std::uint32_t units;
		std::uint32_t byte_offset;
		std::uint32_t lexeme_start;
		std::optional<AcceptPoint> accept;
		Boundary boundary;
		std::uint8_t tail_len;
	};
	[[nodiscard]] static constexpr auto frame_of(std::uint32_t end, Position const& pos) noexcept -> Frame {
		return {.end = end, .lexer = pos.lexer, .top = pos.top, .units = pos.units, .byte_offset = pos.byte_offset,
		        .lexeme_start = pos.lexeme_start, .accept = pos.rollback.accept, .boundary = pos.boundary, .tail_len = pos.rollback.length};
	}
	enum class BranchKind : std::uint8_t { Refused, Whole, Walked };

	Grammar grammar_;
	Parser parser_;
	Layout layout_{};
	Position committed_{};
	std::vector<Position> history_;
	std::string committed_bytes_;
	std::vector<std::size_t> byte_history_;
	Phase phase_ = Phase::Open;
	MaskState mask_state_ = MaskState::Stale;
	Bits bits_;
	std::vector<std::uint32_t> rows_u32_;
	Bits saved_bits_{};
	std::vector<std::uint32_t> saved_u32_;
	std::vector<Frame> frames_;
	std::vector<std::array<std::uint8_t, max_rollback_bytes>> frame_tails_;
	std::array<BranchKind, 256> branch_kinds_{};
	std::array<FirstByte, 256> first_byte_{};
	std::uint64_t mask_gen_ = 0;
	std::array<std::vector<Containment>, slice_count> containment_;
};

export inline constexpr Layout engine_layout{.tokens = tokenizer::vocabulary, .rows = model::vocab};
static_assert(model::vocab_per_card % 64 == 0, "each card's rows start on a word");
static_assert(tokenizer::vocabulary <= model::vocab, "the mask covers every token the tokenizer has within lm_head");

export inline constexpr std::size_t card_mask_words_u32 = model::card_mask_words * 2;

export [[nodiscard]] auto card_rows(MaskView const& mask, model::Card card) -> std::span<std::uint64_t const, model::card_mask_words> {
	return mask.rows.subspan(std::size_t{std::to_underlying(card)} * model::card_mask_words).first<model::card_mask_words>();
}

export [[nodiscard]] auto card_rows_u32(MaskView const& mask, model::Card card) -> std::span<std::uint32_t const, card_mask_words_u32> {
	return mask.rows_u32.subspan(std::size_t{std::to_underlying(card)} * card_mask_words_u32).first<card_mask_words_u32>();
}

export [[nodiscard]] auto engine_vocabulary(tokenizer::Tokenizer const& tokenizer) -> Vocabulary {
	auto const is_markup = [](tokenizer::Added t) {
		return t == tokenizer::Added::think || t == tokenizer::Added::think_end || t == tokenizer::Added::tool_call || t == tokenizer::Added::tool_call_end;
	};
	auto tokens = std::vector<TokenBytes>{};
	tokens.reserve(tokenizer::vocabulary);
	for (auto id = tokenizer::Id{0}; id < tokenizer::vocabulary; ++id) {
		if (auto const added = tokenizer::added(id); added && tokenizer::entry(*added).role == tokenizer::Role::Special && !is_markup(*added)) { continue; }
		tokens.push_back({.token = id, .bytes = std::string{tokenizer.token(id).value()}, .row = id});
	}
	auto const ends = std::array{
	    EndToken{.token = tokenizer::id(tokenizer::Added::im_end), .row = tokenizer::id(tokenizer::Added::im_end)},
	    EndToken{.token = tokenizer::id(tokenizer::Added::endoftext), .row = tokenizer::id(tokenizer::Added::endoftext)},
	};
	return Vocabulary::make(tokens, ends, engine_layout);
}

}
