// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:matcher;

import std;
import engine.core;
import engine.model;
import engine.regex;
import engine.tokenizer;
import :compiled;
import :parser;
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

export inline constexpr std::size_t card_mask_words_u32 = model::card_mask_words * 2;
static_assert(model::cards * card_mask_words_u32 == words_for(model::vocab));

export [[nodiscard]] auto card_rows_u32(MaskView const& mask, model::Card card) -> std::span<std::uint32_t const, card_mask_words_u32> {
	auto const offset = std::size_t{std::to_underlying(card)} * card_mask_words_u32;
	core::invariant(offset + card_mask_words_u32 <= mask.rows_u32.size());
	return mask.rows_u32.subspan(offset).first<card_mask_words_u32>();
}

enum class Phase : std::uint8_t { Open, Ended };
struct Choices { Bits bits; std::optional<Completion> acceptance; };
struct Tentative { Token token; Position position; Phase phase; Choices choices; };
enum class Containment : std::uint8_t { Unknown, Contained, Escapes };
inline constexpr std::size_t containment_budget = 64;

/** A request uses one immutable vocabulary throughout. Probes may share a legal prefix until verification settles it. */
export class Matcher {
public:
	[[nodiscard]] static auto make(Grammar grammar, Layout layout) -> Matcher { return Matcher{std::move(grammar), layout}; }

	[[nodiscard]] auto advance(Vocabulary const& vocabulary, Token token) -> core::Result<void, MatchError> {
		if (phase_ == Phase::Ended) { return std::unexpected(MatchError{.fault = MatchFault::Ended}); }
		// A later fill at a speculative ancestor could replace its staged Earley descendants.
		if (depth_ && !choices_.acceptance) {
			if (auto current = mask(vocabulary); !current) { return std::unexpected(current.error()); }
		}
		auto const depth = depth_.value_or(0);
		if (depth < tentative_.size() && tentative_[depth].token == token) {
			auto& next = tentative_[depth];
			history_.push_back(committed_);
			if (next.phase == Phase::Open) { committed_bytes_.append(vocabulary.bytes(token).value()); }
			committed_ = next.position;
			phase_ = next.phase;
			std::swap(choices_, next.choices);
			if (depth_) { ++*depth_; }
			else { tentative_.pop_front(); }
			return {};
		}
		// A different suffix or a verifier replacement invalidates just the diverging tail.
		if (depth < tentative_.size()) {
			tentative_.resize(depth);
			parser_.truncate(committed_.top);
		}
		auto const result = step(vocabulary, token);
		if (!result) { return result; }
		if (depth_) {
			// The target always needs its own row in addition to the draft.
			core::invariant(tentative_.size() + 1 < model::max_verify_rows);
			tentative_.push_back({.token = token, .position = committed_, .phase = phase_, .choices = std::exchange(choices_, {})});
			++*depth_;
		} else {
			choices_.acceptance.reset();
		}
		return {};
	}

	auto discard_tentative() -> void {
		core::invariant(!depth_);
		if (tentative_.empty()) { return; }
		tentative_.clear();
		parser_.truncate(committed_.top);
	}

	auto rollback(std::size_t tokens) -> void {
		core::invariant(!depth_ && tokens <= history_.size());
		if (tokens == 0) { return; }
		committed_ = history_[history_.size() - tokens];
		history_.resize(history_.size() - tokens);
		committed_bytes_.resize(committed_.byte_offset);
		phase_ = Phase::Open;
		choices_.acceptance.reset();
		tentative_.clear();
		parser_.truncate(committed_.top);
	}

	[[nodiscard]] auto committed() const -> std::size_t { return history_.size(); }
	[[nodiscard]] auto accepting() -> bool {
		if (choices_.acceptance) { return *choices_.acceptance == Completion::Complete; }
		return phase_ == Phase::Open && parser_.accepting(grammar_, committed_, committed_bytes_);
	}
	[[nodiscard]] auto ended() const -> bool { return phase_ == Phase::Ended; }
	[[nodiscard]] auto footprint() const -> std::pair<std::size_t, std::size_t> { return {parser_.lexer_states(), parser_.rows()}; }
	[[nodiscard]] auto peak_row_items() const -> std::size_t { return parser_.peak_row_items(); }

	[[nodiscard]] auto mask_builds() const -> std::uint64_t { return mask_gen_; }

	[[nodiscard]] auto mask(Vocabulary const& vocabulary) -> core::Result<MaskView, MatchError> {
		if (!choices_.acceptance) {
			if (auto const fault = fill_mask(vocabulary)) { choices_.acceptance.reset(); return std::unexpected(*fault); }
		}
		return view();
	}

	/** Restore the anchor after inspecting a tentative path. Completed rows survive until commit or divergence. */
	[[nodiscard]] auto probe(Vocabulary const& vocabulary, auto inspect) {
		core::invariant(!depth_);
		if (auto first = mask(vocabulary); !first) { return decltype(inspect(*this)){std::unexpected(first.error())}; }
		auto const before = committed_;
		auto const phase = phase_;
		depth_ = 0;
		auto result = inspect(*this);
		auto const advanced = depth_.value();
		history_.resize(history_.size() - advanced);
		for (auto i = advanced; i > 0; --i) { std::swap(choices_, tentative_[i - 1].choices); }
		depth_.reset();
		committed_ = before;
		phase_ = phase;
		committed_bytes_.resize(before.byte_offset);
		if (!result) { discard_tentative(); }
		return result;
	}

	[[nodiscard]] auto forced_chain(Vocabulary const& vocabulary, std::size_t max_tokens) -> core::Result<std::vector<Token>, MatchError> {
		return probe(vocabulary, [&](Matcher& cursor) -> core::Result<std::vector<Token>, MatchError> {
			auto chain = std::vector<Token>{};
			while (chain.size() < max_tokens && !cursor.ended()) {
				auto const legal = cursor.mask(vocabulary);
				if (!legal) { return std::unexpected(legal.error()); }
				if (cursor.accepting()) { break; }
				auto const token = legal->sole_token();
				if (!token || vocabulary.ends_with(*token)) { break; }
				auto const advanced = cursor.advance(vocabulary, *token);
				if (!advanced) { return std::unexpected(advanced.error()); }
				chain.push_back(*token);
			}
			return chain;
		});
	}

	[[nodiscard]] auto allows(Token token) const noexcept -> bool {
		return view().allows(token);
	}

	[[nodiscard]] auto rows_u32() const noexcept -> std::span<std::uint32_t const> {
		return view().rows_u32;
	}

	[[nodiscard]] auto card_mask_u32(model::Card card) const noexcept -> std::span<std::uint32_t const, card_mask_words_u32> {
		return card_rows_u32(view(), card);
	}

private:
	[[nodiscard]] auto step(Vocabulary const& vocabulary, Token token) -> core::Result<void, MatchError> {
		if (vocabulary.ends_with(token)) {
			if (!accepting()) { return std::unexpected(MatchError{.fault = MatchFault::Refused}); }
			history_.push_back(committed_);
			phase_ = Phase::Ended;
			return {};
		}
		auto const bytes = vocabulary.bytes(token);
		if (!bytes) { return std::unexpected(MatchError{.fault = MatchFault::UnknownToken}); }
		if (!accepts_prefix(vocabulary, bytes->front())) { return std::unexpected(MatchError{.fault = MatchFault::Refused}); }
		auto const input = std::views::concat(std::string_view{committed_bytes_}, *bytes);
		auto position = committed_;
		for (auto const letter : *bytes) {
			auto const next = parser_.advance(grammar_, position, std::bit_cast<std::uint8_t>(letter), input);
			if (auto const fault = health()) { return std::unexpected(*fault); }
			if (!next) { return std::unexpected(MatchError{.fault = MatchFault::Refused}); }
			position = *next;
		}
		history_.push_back(committed_);
		committed_bytes_.append(*bytes);
		committed_ = position;
		return {};
	}

	[[nodiscard]] auto view() const noexcept -> MaskView {
		core::invariant(choices_.acceptance.has_value());
		return {.tokens = std::span{choices_.bits.words}.first(token_words_), .rows_u32 = std::span{choices_.bits.words}.last(row_words_)};
	}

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
		choices_.bits.words.assign(vocabulary.mask_words(), 0);
		choices_.acceptance = accepting() ? Completion::Complete : Completion::Open;
		if (phase_ == Phase::Open) {
			if (*choices_.acceptance == Completion::Complete) {
				for (auto const bit : vocabulary.end_bits()) { choices_.bits.set(bit); }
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
		auto const next = parser_.advance(grammar_, committed_, byte, std::string_view{committed_bytes_});
		slot.gen = mask_gen_;
		if (!next) { slot.kind = FirstByteKind::Refused; return slot; }
		slot.kind = next->boundary == Boundary::Inside ? FirstByteKind::Inside : FirstByteKind::Crossed;
		slot.lexer = next->lexer;
		slot.units = next->units;
		return slot;
	}

	auto walk(Trie const& trie, std::uint32_t begin, std::uint32_t end) -> void {
		auto& lexer = parser_.lexer();
		frames_.clear();
		frames_.push_back({.end = end, .position = committed_, .byte = {}});
		// A traversed spelling contributes one byte per non-root frame, including partial UTF-8 sequences.
		auto const path = frames_ | std::views::drop(1) | std::views::transform(&Frame::byte);
		auto const input = std::views::concat(std::string_view{committed_bytes_}, path);
		auto siblings = Parser::Frontier{};
		for (auto at = begin; at < end;) {
			// A descent changes the byte offset. A pop can expose a different prefix at the same offset.
			while (at >= frames_.back().end) { frames_.pop_back(); siblings.origin.reset(); }
			auto const& f = frames_.back().position;
			auto const& node = trie.nodes[at];
			auto const step = lexer.step_tick(grammar_, f.lexer, node.byte);
			if (step.state != dead_lexer && lexer.ending(step.state) == Ending::Open) [[likely]] {
				auto const units = f.units + step.tick;
				if ((lexer.flags(step.state) & Lexer::flag_all_counted) != 0 && !Parser::feasible(grammar_, lexer.info(step.state), units)) { at += node.subtree; continue; }
				if (node.subtree > 1) { frames_.push_back({.end = at + node.subtree, .position = parser_.inside(grammar_, f, step.state, units),
				                                         .byte = std::bit_cast<char>(node.byte)}); }
			} else {
				auto const advanced = step.state == dead_lexer ? parser_.replay(grammar_, f, node.byte, input, siblings)
				                                                : parser_.consume(grammar_, f, step);
				if (!advanced) { at += node.subtree; continue; }
				if (node.subtree > 1) { frames_.push_back({.end = at + node.subtree, .position = *advanced, .byte = std::bit_cast<char>(node.byte)}); }
			}
			for (auto leaf = node.leaves_begin; leaf < node.leaves_end; ++leaf) { choices_.bits.set(trie.leaves[leaf]); }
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
				walk(trie, at, sub_end);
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
		if (clear != slice.bands.begin()) { choices_.bits.add(std::prev(clear)->through); }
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
				for (auto const bit : std::span{band.trie.leaves}.subspan(branch.first, branch.count)) { choices_.bits.set(bit); }
			} else {
				walk(band.trie, branch.node, branch.end);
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
		Position position;
		char byte;
	};

	Grammar grammar_;
	Parser parser_;
	Position committed_{};
	std::vector<Position> history_;
	std::string committed_bytes_;
	Phase phase_ = Phase::Open;
	Choices choices_;
	std::optional<std::size_t> depth_;
	std::deque<Tentative> tentative_;
	std::size_t token_words_;
	std::size_t row_words_;
	std::vector<Frame> frames_;
	std::array<FirstByte, 256> first_byte_{};
	std::uint64_t mask_gen_ = 0;
	std::array<std::vector<Containment>, slice_count> containment_;
};

export inline constexpr Layout engine_layout{.tokens = tokenizer::vocabulary, .rows = model::vocab};
static_assert(model::vocab_per_card % 64 == 0, "each card's rows start on a word");
static_assert(tokenizer::vocabulary <= model::vocab, "the mask covers every token the tokenizer has within lm_head");

export [[nodiscard]] auto engine_vocabulary(tokenizer::Tokenizer const& tokenizer) -> Vocabulary {
	auto const ends = std::array{
	    EndToken{.token = tokenizer::id(tokenizer::Added::im_end), .row = tokenizer::id(tokenizer::Added::im_end)},
	    EndToken{.token = tokenizer::id(tokenizer::Added::endoftext), .row = tokenizer::id(tokenizer::Added::endoftext)},
	};
	auto out = Vocabulary{ends, engine_layout, 0, [&tokenizer](auto add) {
		for (auto id = tokenizer::Id{0}; id < tokenizer::vocabulary; ++id) {
			if (auto const added = tokenizer::added(id); added && tokenizer::entry(*added).role == tokenizer::Role::Special) { continue; }
			auto const text = tokenizer.token(id).value();
			if (!text.contains(control_prefix)) { add(MemberView{.bytes = text, .token = id, .row = id}); }
		}
		add(call_start);
		add(call_end);
		add(think_end);
	}};
	out.control_ = control_prefix;
	return out;
}

}
