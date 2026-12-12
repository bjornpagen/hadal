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

export enum class MatchFault : std::uint8_t { Refused, Ended, UnknownToken, LexerTooLarge, RowTooLarge, NoContinuation };

export struct [[nodiscard]] MatchError {
	MatchFault fault;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case MatchFault::Refused: case MatchFault::Ended: case MatchFault::UnknownToken:
		case MatchFault::LexerTooLarge: case MatchFault::RowTooLarge: case MatchFault::NoContinuation:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(MatchError const&) const -> bool = default;
};

[[nodiscard]] inline auto bit_set(std::span<std::uint32_t const> words, std::uint32_t index) noexcept -> bool {
	auto const word = std::size_t{index} / 32;
	return word < words.size() && ((words[word] >> (index % 32U)) & 1U) != 0;
}

[[nodiscard]] inline auto single_token(std::span<std::uint32_t const> tokens) noexcept -> std::optional<Token> {
	auto found = std::optional<Token>{};
	for (auto i = std::size_t{0}; i < tokens.size(); ++i) {
		auto const word = tokens[i];
		if (word == 0) { continue; }
		if (found || (word & (word - 1)) != 0) { return std::nullopt; }
		found = core::narrow<Token>(i * 32 + core::narrow<std::size_t>(std::countr_zero(word)));
	}
	return found;
}

/** Token and warp-row views of one 32-bit mask. */
export struct MaskView {
	std::span<std::uint32_t const> tokens;
	std::span<std::uint32_t const> rows_u32;

	[[nodiscard]] auto allows(Token token) const noexcept -> bool { return bit_set(tokens, token); }
	[[nodiscard]] auto allows_row(std::uint32_t row) const noexcept -> bool { return bit_set(rows_u32, row); }

	[[nodiscard]] auto empty() const noexcept -> bool {
		return std::ranges::all_of(tokens, [](auto word) { return word == 0; });
	}

	[[nodiscard]] auto count() const noexcept -> std::size_t {
		auto total = std::size_t{0};
		for (auto const word : tokens) { total += static_cast<std::size_t>(std::popcount(word)); }
		return total;
	}

	[[nodiscard]] auto sole_token() const noexcept -> std::optional<Token> { return single_token(tokens); }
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
			phase_ = Phase::Ended;
			mask_state_ = MaskState::Stale;
			return {};
		}
		auto const bytes = vocabulary.bytes(token);
		if (!bytes) { return std::unexpected(MatchError{.fault = MatchFault::UnknownToken}); }
		if (!accepts_prefix(vocabulary, bytes->front())) { return std::unexpected(MatchError{.fault = MatchFault::Refused}); }
		auto position = committed_;
		for (auto const letter : *bytes) {
			auto const next = parser_.advance(grammar_, position, std::bit_cast<std::uint8_t>(letter));
			if (auto const fault = health()) { return std::unexpected(*fault); }
			if (!next) { return std::unexpected(MatchError{.fault = MatchFault::Refused}); }
			position = *next;
		}
		history_.push_back(committed_);
		committed_bytes_.append(*bytes);
		if (vocabulary.is_control(bytes->front())) { committed_bytes_[committed_.byte_offset] = '<'; }
		committed_ = position;
		mask_state_ = MaskState::Stale;
		return {};
	}

	auto rollback(std::size_t tokens) -> void {
		core::invariant(tokens <= history_.size());
		if (tokens == 0) { return; }
		committed_ = history_[history_.size() - tokens];
		history_.resize(history_.size() - tokens);
		committed_bytes_.resize(committed_.byte_offset);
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
		if (auto const fault = fill_mask(vocabulary)) { mask_state_ = MaskState::Stale; return std::unexpected(*fault); }
		mask_state_ = MaskState::Fresh;
		return MaskView{.tokens = std::span{bits_.words}.first(token_words_), .rows_u32 = rows_u32()};
	}

	/** Grammar Jump-Forward: discovers up to `max_tokens` forced single-choice tokens without mutating state. */
	[[nodiscard]] auto forced_chain(Vocabulary const& vocabulary, std::size_t max_tokens) -> core::Result<std::vector<Token>, MatchError> {
		auto chain = std::vector<Token>{};
		auto error = std::optional<MatchError>{};
		while (chain.size() < max_tokens && phase_ == Phase::Open) {
			auto const done = parser_.accepting(grammar_, committed_);
			error = health();
			if (error || done) { break; }
			if (!chain.empty()) {
				// Keep the anchor intact while probing later positions.
				std::swap(bits_.words, probe_);
				error = fill_mask(vocabulary);
				std::swap(bits_.words, probe_);
				if (error) { break; }
			} else if (mask_state_ == MaskState::Stale) {
				if (auto const anchor = mask(vocabulary); !anchor) { return std::unexpected(anchor.error()); }
			}
			auto const sole = single_token(std::span{chain.empty() ? bits_.words : probe_}.first(token_words_));
			if (!sole || vocabulary.ends_with(*sole)) { break; }
			if (auto const stepped = advance(vocabulary, *sole); !stepped) { error = stepped.error(); break; }
			chain.push_back(*sole);
		}
		if (!chain.empty()) {
			rollback(chain.size());
			mask_state_ = MaskState::Fresh;
		}
		if (error) { return std::unexpected(*error); }
		return chain;
	}

	[[nodiscard]] auto allows(Token token) const noexcept -> bool {
		core::invariant(mask_state_ == MaskState::Fresh);
		return bit_set(std::span{bits_.words}.first(token_words_), token);
	}

	[[nodiscard]] auto rows_u32() const noexcept -> std::span<std::uint32_t const> {
		core::invariant(mask_state_ == MaskState::Fresh);
		return std::span{bits_.words}.last(row_words_);
	}

	[[nodiscard]] auto card_mask_u32(model::Card card) const noexcept -> std::span<std::uint32_t const> {
		core::invariant(mask_state_ == MaskState::Fresh);
		auto constexpr card_words = model::card_mask_words * 2;
		auto const offset = std::size_t{std::to_underlying(card)} * card_words;
		core::invariant(offset + card_words <= row_words_);
		return rows_u32().subspan(offset, card_words);
	}

	[[nodiscard]] auto extract_derivation_tape(std::span<std::uint8_t const, 32> sha256) -> std::optional<std::vector<std::uint8_t>> {
		return grammar::extract_derivation_tape(parser_, grammar_, committed_, committed_bytes_, sha256);
	}

private:
	Matcher(Grammar grammar, Layout layout)
	    : grammar_{std::move(grammar)}, parser_{grammar_}, token_words_{words_for(layout.tokens)}, row_words_{words_for(layout.rows)} {
		committed_ = parser_.begin(grammar_);
		frames_.reserve(64);
	}

	// Byte complements may accept the private encoding of a control ID. Only the reply grammar names those IDs.
	[[nodiscard]] auto accepts_prefix(Vocabulary const& vocabulary, char first) const -> bool {
		return grammar_.alphabet() == Alphabet::Reply || !vocabulary.is_control(first);
	}

	[[nodiscard]] auto health() const -> std::optional<MatchError> {
		if (parser_.lexer().exhaustion() == Exhaustion::Exhausted) { return MatchError{.fault = MatchFault::LexerTooLarge}; }
		if (parser_.health() == Health::RowTooLarge) { return MatchError{.fault = MatchFault::RowTooLarge}; }
		return std::nullopt;
	}

	[[nodiscard]] auto fill_mask(Vocabulary const& vocabulary) -> std::optional<MatchError> {
		if (++mask_gen_ == 0) {
			for (auto& entry : first_byte_) { entry.gen = 0; }
			mask_gen_ = 1;
		}
		bits_.words.assign(vocabulary.mask_words(), 0);
		if (phase_ == Phase::Open) {
			if (parser_.accepting(grammar_, committed_)) {
				for (auto const bit : vocabulary.end_bits()) { bits_.set(bit); }
			}
			for (auto const [i, one] : std::views::enumerate(vocabulary.slices())) { slice(one, core::narrow<std::size_t>(i)); }
			walk_rest(vocabulary);
		}
		return health();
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
					for (auto leaf = node.leaves_begin; leaf < node.leaves_end; ++leaf) { bits_.set(trie.leaves[leaf]); }
					if (node.subtree == 1) { ++at; continue; }
					auto const top = f.top;
					auto const next_offset = f.byte_offset + 1;
					auto const lex_start = f.boundary == Boundary::Between ? f.byte_offset : f.lexeme_start;
					if (parser_.greedy_accepts(grammar_, next, units)) {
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
			for (auto leaf = node.leaves_begin; leaf < node.leaves_end; ++leaf) { bits_.set(trie.leaves[leaf]); }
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

	auto walk_rest(Vocabulary const& vocabulary) -> void {
		auto const& trie = vocabulary.rest();
		auto const size = core::narrow<std::uint32_t>(trie.nodes.size());
		for (auto at = std::uint32_t{1}; at < size;) {
			auto const& node = trie.nodes[at];
			auto const sub_end = at + node.subtree;
			auto const& cached = first_byte_.at(node.byte);
			if ((cached.gen != mask_gen_ || cached.kind != FirstByteKind::Refused) && accepts_prefix(vocabulary, std::bit_cast<char>(node.byte))) {
				walk(trie, at, sub_end, committed_);
			}
			at = sub_end;
		}
	}

	auto slice(Slice const& slice, std::size_t index) -> void {
		if (contained(slice, index, committed_.lexer, slice.characters.start()) != Containment::Contained) {
			for (auto const& band : slice.bands) { branches(slice, band, index); }
			return;
		}
		auto const clear = std::ranges::find_if(slice.bands, [this](Band const& b) {
			return !counts_clear(b.max_characters, committed_.lexer, committed_.units);
		});
		if (clear != slice.bands.begin()) { bits_.add(std::prev(clear)->through); }
		for (auto const& band : std::ranges::subrange(clear, slice.bands.end())) {
			if (!overruns(band, committed_)) { branches(slice, band, index); }
		}
	}

	auto branches(Slice const& slice, Band const& band, std::size_t index) -> void {
		// Distinct token IDs may share a row. Refusing one branch cannot revoke another branch's grant.
		for (auto const& branch : band.branches) {
			auto const byte = band.trie.nodes[branch.node].byte;
			auto const& next = first_byte(byte);
			if (next.kind == FirstByteKind::Refused) { continue; }
			auto const chars = slice.characters.step(slice.characters.start(), byte);
			if (next.kind == FirstByteKind::Inside && counts_clear(band.max_characters, next.lexer, next.units) &&
			    contained(slice, index, next.lexer, chars) == Containment::Contained) {
				for (auto const bit : std::span{band.trie.leaves}.subspan(branch.first, branch.count)) { bits_.set(bit); }
			} else {
				walk(band.trie, branch.node, branch.end, committed_);
			}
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

	Grammar grammar_;
	Parser parser_;
	Position committed_{};
	std::vector<Position> history_;
	std::string committed_bytes_;
	Phase phase_ = Phase::Open;
	MaskState mask_state_ = MaskState::Stale;
	Bits bits_;
	std::size_t token_words_;
	std::size_t row_words_;
	std::vector<std::uint32_t> probe_;
	std::vector<Frame> frames_;
	std::vector<std::array<std::uint8_t, max_rollback_bytes>> frame_tails_;
	std::array<FirstByte, 256> first_byte_{};
	std::uint64_t mask_gen_ = 0;
	std::array<std::vector<Containment>, slice_count> containment_;
};

export inline constexpr Layout engine_layout{.tokens = tokenizer::vocabulary, .rows = model::vocab};
static_assert(model::vocab_per_card % 64 == 0, "each card's rows start on a word");
static_assert(tokenizer::vocabulary <= model::vocab, "the mask covers every token the tokenizer has within lm_head");

export inline constexpr std::size_t card_mask_words_u32 = model::card_mask_words * 2;
static_assert(model::cards * card_mask_words_u32 == words_for(model::vocab));

export [[nodiscard]] auto card_rows_u32(MaskView const& mask, model::Card card) -> std::span<std::uint32_t const, card_mask_words_u32> {
	return mask.rows_u32.subspan(std::size_t{std::to_underlying(card)} * card_mask_words_u32).first<card_mask_words_u32>();
}

export [[nodiscard]] auto engine_vocabulary(tokenizer::Tokenizer const& tokenizer) -> Vocabulary {
	auto tokens = std::vector<TokenBytes>{};
	tokens.reserve(tokenizer::vocabulary);
	for (auto id = tokenizer::Id{0}; id < tokenizer::vocabulary; ++id) {
		if (auto const added = tokenizer::added(id); added && tokenizer::entry(*added).role == tokenizer::Role::Special) { continue; }
		auto const text = tokenizer.token(id).value();
		if (!text.contains(control_prefix)) { tokens.push_back({.token = id, .bytes = std::string{text}, .row = id}); }
	}
	tokens.insert(tokens.end(), {call_start, call_end, think_end});
	auto const ends = std::array{
	    EndToken{.token = tokenizer::id(tokenizer::Added::im_end), .row = tokenizer::id(tokenizer::Added::im_end)},
	    EndToken{.token = tokenizer::id(tokenizer::Added::endoftext), .row = tokenizer::id(tokenizer::Added::endoftext)},
	};
	auto out = Vocabulary::make(tokens, ends, engine_layout);
	out.control_ = control_prefix;
	return out;
}

}
