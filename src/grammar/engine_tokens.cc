// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:engine_tokens;

import std;
import engine.model;
import engine.tokenizer;
import :tokens;
import :matcher;

namespace engine::grammar {

/**
 * The engine's mask layout: token order over every token the tokenizer has, and row order over both cards' lm_head
 * rows, card c's row r at bit `c * vocab_per_card + r` (each card's half word-aligned, so a card reads its own words).
 */
export inline constexpr Layout engine_layout{.tokens = tokenizer::vocabulary, .rows = model::vocab};

static_assert(model::vocab_per_card % 64 == 0, "each card's rows start on a word");
static_assert(tokenizer::vocabulary <= model::vocab, "the mask covers every token the tokenizer has within lm_head");

/** Words of 32 bits in one card's warp-broadcast mask: two per 64-bit word. */
export inline constexpr std::size_t card_mask_words_u32 = model::card_mask_words * 2;

/** One card's words of a row-order mask, in its lm_head row order: the width the cards take their masks in. */
export [[nodiscard]] auto card_rows(MaskView const& mask, model::Card card) -> std::span<std::uint64_t const, model::card_mask_words> {
	return mask.rows.subspan(std::size_t{std::to_underlying(card)} * model::card_mask_words).first<model::card_mask_words>();
}

/** One card's 32-bit warp-broadcast mask words in its lm_head row order. */
export [[nodiscard]] auto card_rows_u32(MaskView const& mask, model::Card card) -> std::span<std::uint32_t const, card_mask_words_u32> {
	return mask.rows_u32.subspan(std::size_t{std::to_underlying(card)} * card_mask_words_u32).first<card_mask_words_u32>();
}

/**
 * The engine's vocabulary: every byte-pair token as its bytes, every ordinary added token (`<think>`, `<tool_call>`,
 * ...) as its spelling, which is what it decodes to and what the chat format reads; special tokens never, except
 * the two the generation config ends a turn with, which the grammar allows exactly where it accepts.
 */
export [[nodiscard]] auto engine_vocabulary(tokenizer::Tokenizer const& tokenizer) -> Vocabulary {
	// Vocab-parallel lm_head shards the vocabulary contiguously across the cards, so each token's row bit is its id.
	auto tokens = std::vector<TokenBytes>{};
	tokens.reserve(tokenizer::vocabulary);
	for (auto id = tokenizer::Id{0}; id < tokenizer::vocabulary; ++id) {
		if (auto const added = tokenizer::added(id); added && tokenizer::entry(*added).role == tokenizer::Role::Special) {
			continue;
		}
		tokens.push_back(TokenBytes{.token = id, .bytes = std::string{tokenizer.token(id).value()}, .row = id});
	}
	auto const ends = std::array{
	    EndToken{.token = tokenizer::id(tokenizer::Added::im_end), .row = tokenizer::id(tokenizer::Added::im_end)},
	    EndToken{.token = tokenizer::id(tokenizer::Added::endoftext), .row = tokenizer::id(tokenizer::Added::endoftext)},
	};
	return Vocabulary::make(tokens, ends, engine_layout);
}

}
