// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:tape;

import std;
import engine.core;
import :builder;
import :compiled;
import :lexer;
import :parser;

namespace engine::grammar {

/** Magic bytes opening an HDT1 binary derivation tape. */
export inline constexpr std::array<std::uint8_t, 4> tape_magic = {'H', 'D', 'T', '1'};

/** Bit 0 of the HDT1 flags word: 1 when the parse is unambiguous, 0 when ambiguous. */
export inline constexpr std::uint32_t tape_flag_unambiguous = 1U;

/** Header size in bytes: 4 magic + 4 flags + 32 SHA-256 + 4 event_count. */
export inline constexpr std::size_t tape_header_bytes = 44;

/** Size in bytes of each post-order HDT1 event record (4 little-endian uint32_t words). */
export inline constexpr std::size_t tape_record_bytes = 16;

/** Encodes raw bytes as standard RFC 4648 Base64 with `=` padding. */
export [[nodiscard]] auto base64_encode(std::span<std::uint8_t const> bytes) -> std::string {
	static constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	auto out = std::string{};
	out.reserve(((bytes.size() + 2) / 3) * 4);
	auto at = std::size_t{0};
	while (at + 3 <= bytes.size()) {
		auto const triple =
		    (std::uint32_t{bytes[at]} << 16U) | (std::uint32_t{bytes[at + 1]} << 8U) | std::uint32_t{bytes[at + 2]};
		out.push_back(alphabet[(triple >> 18U) & 0x3fU]);
		out.push_back(alphabet[(triple >> 12U) & 0x3fU]);
		out.push_back(alphabet[(triple >> 6U) & 0x3fU]);
		out.push_back(alphabet[triple & 0x3fU]);
		at += 3;
	}
	auto const remaining = bytes.size() - at;
	if (remaining == 1) {
		auto const word = std::uint32_t{bytes[at]} << 16U;
		out.push_back(alphabet[(word >> 18U) & 0x3fU]);
		out.push_back(alphabet[(word >> 12U) & 0x3fU]);
		out.push_back('=');
		out.push_back('=');
	} else if (remaining == 2) {
		auto const word = (std::uint32_t{bytes[at]} << 16U) | (std::uint32_t{bytes[at + 1]} << 8U);
		out.push_back(alphabet[(word >> 18U) & 0x3fU]);
		out.push_back(alphabet[(word >> 12U) & 0x3fU]);
		out.push_back(alphabet[(word >> 6U) & 0x3fU]);
		out.push_back('=');
	}
	return out;
}

struct TapeEvent {
	std::uint32_t word0;
	std::uint32_t word1;
	std::uint32_t word2;
	std::uint32_t word3;
};

struct ByteSpan {
	std::uint32_t start;
	std::uint32_t end;
};

[[nodiscard]] constexpr auto pack_pair(std::uint32_t high, std::uint32_t low) -> std::uint64_t {
	return (std::uint64_t{high} << 32U) | std::uint64_t{low};
}

struct ActiveKey {
	std::uint32_t nonterminal;
	std::uint32_t start_row;
	std::uint32_t end_row;

	[[nodiscard]] constexpr auto operator==(ActiveKey const&) const -> bool = default;
};

struct ActiveKeyHash {
	[[nodiscard]] auto operator()(ActiveKey const& key) const -> std::size_t {
		auto hash = std::uint64_t{0xcbf29ce484222325};
		auto const mix = [&hash](std::uint64_t word) { hash = (hash ^ word) * 0x100000001b3; };
		mix(key.nonterminal);
		mix(key.start_row);
		mix(key.end_row);
		return static_cast<std::size_t>(hash);
	}
};

/** Lazy per-row lookup structures built once per visited row during post-EOS derivation extraction. */
struct RowIndex {
	std::unordered_set<std::uint64_t> items;
	/** `(nt.index, origin)` -> completed rule indices (explicit plus lazily unfolded Leo chains). */
	std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> completed;
	/** `nt.index` -> unique origins of completed items for `nt` explicitly stored in this row. */
	std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> explicit_origins;
	/** `(top.slot, top.origin)` -> explicit End items in this row whose Leo entry jumped to `top`. */
	std::unordered_map<std::uint64_t, std::vector<Item>> leo_sources;
	std::unordered_set<std::uint64_t> expanded_tops;
	/** `(end_item.slot, end_item.origin)` -> unique child split rows produced while unfolding Leo chains. */
	std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> leo_splits;
};

auto push_unique(std::vector<std::uint32_t>& list, std::uint32_t value) -> void {
	if (!std::ranges::contains(list, value)) {
		list.push_back(value);
	}
}

auto merge_span(std::optional<ByteSpan>& target, ByteSpan child) -> void {
	if (!target) {
		target = child;
		return;
	}
	target->start = std::min(target->start, child.start);
	target->end = std::max(target->end, child.end);
}

/**
 * Scott (2008) backward Earley derivation extractor with lazy Leo chain unfolding and early ambiguity detection.
 * Runs iteratively over an explicit frame stack so deeply right- or left-recursive parses never exhaust the call stack.
 */
class DerivationExtractor {
public:
	DerivationExtractor(Grammar const& grammar, Parser const& parser) : grammar_{grammar}, parser_{parser} {}

	[[nodiscard]] auto trace(std::uint32_t final_row) -> std::optional<std::vector<TapeEvent>> {
		struct EnterLexeme {
			Lexeme lexeme;
			std::uint32_t start_row;
			std::uint32_t end_row;
		};
		struct EnterNonterminal {
			Nonterminal nonterminal;
			std::uint32_t start_row;
			std::uint32_t end_row;
		};
		struct ExitNonterminal {
			Nonterminal nonterminal;
			std::uint32_t rule;
			std::uint32_t start_row;
			std::uint32_t end_row;
		};
		using Frame = std::variant<EnterLexeme, EnterNonterminal, ExitNonterminal>;

		auto events = std::vector<TapeEvent>{};
		auto active = std::unordered_set<ActiveKey, ActiveKeyHash>{};
		auto open_spans = std::vector<std::optional<ByteSpan>>{std::nullopt};
		auto stack = std::vector<Frame>{
		    EnterNonterminal{.nonterminal = grammar_.start(), .start_row = 0, .end_row = final_row}};

		while (!stack.empty()) {
			auto const frame = stack.back();
			stack.pop_back();

			if (auto const lex = core::alternative<EnterLexeme>(frame)) {
				auto const span = ByteSpan{.start = parser_.row(lex->start_row).byte_offset,
				                           .end = parser_.row(lex->end_row).byte_offset};
				merge_span(open_spans.back(), span);
				if (auto const tid = grammar_.lexeme(lex->lexeme).terminal_id) {
					events.push_back(TapeEvent{.word0 = *tid, .word1 = 0, .word2 = span.start, .word3 = span.end});
				}
				continue;
			}

			if (auto const exit = core::alternative<ExitNonterminal>(frame)) {
				active.erase(ActiveKey{.nonterminal = exit->nonterminal.index,
				                       .start_row = exit->start_row,
				                       .end_row = exit->end_row});
				auto const own = open_spans.back();
				open_spans.pop_back();
				auto const resolved = own.value_or(ByteSpan{.start = parser_.row(exit->start_row).byte_offset,
				                                            .end = parser_.row(exit->start_row).byte_offset});
				if (own) {
					merge_span(open_spans.back(), *own);
				}
				if (auto const tid = grammar_.terminal_of(exit->nonterminal)) {
					events.push_back(TapeEvent{.word0 = *tid, .word1 = 0, .word2 = resolved.start, .word3 = resolved.end});
				} else if (auto const lark = grammar_.rule(exit->rule).lark) {
					events.push_back(TapeEvent{.word0 = (std::uint32_t{1} << 31U) | lark->rule_id,
					                           .word1 = lark->branch_idx,
					                           .word2 = resolved.start,
					                           .word3 = resolved.end});
				}
				continue;
			}

			auto const enter = std::get<EnterNonterminal>(frame);
			if (auto const ignore_nt = grammar_.ignore_nonterminal(); ignore_nt && enter.nonterminal == *ignore_nt) {
				// `%ignore` is left-recursive `star(ignore_lex)`: always unambiguous and omitted from the tape.
				continue;
			}
			auto const active_key = ActiveKey{.nonterminal = enter.nonterminal.index,
			                                  .start_row = enter.start_row,
			                                  .end_row = enter.end_row};
			if (!active.insert(active_key).second) {
				// A reachable cycle in the derivation tree implies infinitely many derivations.
				return std::nullopt;
			}

			auto& end_index = index_of(enter.end_row);
			auto const completed_key = pack_pair(enter.nonterminal.index, enter.start_row);
			auto const found = end_index.completed.find(completed_key);
			core::invariant(found != end_index.completed.end() && !found->second.empty());
			if (found->second.size() > 1) {
				return std::nullopt;
			}
			auto const rule_idx = found->second.front();
			auto const& rule = grammar_.rule(rule_idx);
			auto end_slot = rule.first;
			while (!std::holds_alternative<End>(grammar_.slot(end_slot))) {
				++end_slot;
			}
			auto const rhs_len = end_slot - rule.first;
			expand_leo(enter.end_row, Item{.slot = end_slot, .origin = enter.start_row});
			// Re-check ambiguity in case expanding a Leo chain revealed another completed rule for the same span.
			if (end_index.completed.at(completed_key).size() > 1) {
				return std::nullopt;
			}

			// Match RHS symbols backwards from `enter.end_row` to `enter.start_row`, failing early on any ambiguous split.
			auto children = std::vector<Frame>{};
			children.reserve(rhs_len);
			auto cursor = enter.end_row;
			for (auto offset = rhs_len; offset > 0; --offset) {
				auto const pos = offset - 1;
				auto const slot_idx = rule.first + pos;
				auto const& slot = grammar_.slot(slot_idx);
				if (auto const lexeme = core::alternative<Lexeme>(slot)) {
					core::invariant(cursor > enter.start_row);
					auto const prev = cursor - 1;
					core::invariant(std::ranges::contains(parser_.row_scanned(cursor), *lexeme));
					if (pos == 0) {
						core::invariant(prev == enter.start_row);
					} else {
						core::invariant(index_of(prev).items.contains(pack_pair(slot_idx, enter.start_row)));
					}
					children.emplace_back(EnterLexeme{.lexeme = *lexeme, .start_row = prev, .end_row = cursor});
					cursor = prev;
					continue;
				}
				auto const child_nt = std::get<Nonterminal>(slot);
				auto const split = unique_split(enter.start_row, cursor, pos, rhs_len, slot_idx, end_slot, child_nt);
				if (!split) {
					return std::nullopt;
				}
				children.emplace_back(EnterNonterminal{.nonterminal = child_nt, .start_row = *split, .end_row = cursor});
				cursor = *split;
			}
			core::invariant(cursor == enter.start_row);

			open_spans.emplace_back(std::nullopt);
			stack.emplace_back(ExitNonterminal{.nonterminal = enter.nonterminal,
			                                   .rule = rule_idx,
			                                   .start_row = enter.start_row,
			                                   .end_row = enter.end_row});
			// `children` was collected right-to-left, so pushing in order pops them left-to-right.
			for (auto const& child : children) {
				stack.push_back(child);
			}
		}
		return events;
	}

private:
	/** Finds the unique split row `k` for `child_nt` over `[k, end_row]`, or nullopt if > 1 valid splits exist. */
	[[nodiscard]] auto unique_split(std::uint32_t rule_origin, std::uint32_t end_row, std::uint32_t pos, std::uint32_t rhs_len,
	                                std::uint32_t slot_idx, std::uint32_t end_slot, Nonterminal child_nt)
	    -> std::optional<std::uint32_t> {
		auto const& end_idx = index_of(end_row);
		auto chosen = std::optional<std::uint32_t>{};
		auto const consider = [&](std::uint32_t k) -> bool {
			if (k < rule_origin || k > end_row) {
				return true;
			}
			if (chosen && *chosen == k) {
				return true;
			}
			if (pos == 0) {
				if (k != rule_origin) {
					return true;
				}
			} else if (!index_of(k).items.contains(pack_pair(slot_idx, rule_origin))) {
				return true;
			}
			auto const child_key = pack_pair(child_nt.index, k);
			auto const found = end_idx.completed.find(child_key);
			if (found == end_idx.completed.end() || found->second.empty()) {
				return true;
			}
			if (chosen) {
				return false;
			}
			chosen = k;
			return true;
		};

		if (auto const explicit_it = end_idx.explicit_origins.find(child_nt.index); explicit_it != end_idx.explicit_origins.end()) {
			for (auto const k : explicit_it->second) {
				if (!consider(k)) {
					return std::nullopt;
				}
			}
		}
		if (pos + 1 == rhs_len) {
			if (auto const leo_it = end_idx.leo_splits.find(pack_pair(end_slot, rule_origin));
			    leo_it != end_idx.leo_splits.end()) {
				for (auto const k : leo_it->second) {
					if (!consider(k)) {
						return std::nullopt;
					}
				}
			}
		}
		core::invariant(chosen.has_value());
		return chosen;
	}

	/** Lazily builds the item, completion, and Leo-source indexes for row `row_num` once on first visit. */
	[[nodiscard]] auto index_of(std::uint32_t row_num) -> RowIndex& {
		if (auto const found = cache_.find(row_num); found != cache_.end()) {
			return found->second;
		}
		auto& idx = cache_[row_num];
		for (auto const item : parser_.row_items(row_num)) {
			idx.items.insert(pack_pair(item.slot, item.origin));
			if (auto const end = core::alternative<End>(grammar_.slot(item.slot))) {
				auto const lhs = grammar_.rule(end->rule).lhs;
				push_unique(idx.completed[pack_pair(lhs.index, item.origin)], end->rule);
				push_unique(idx.explicit_origins[lhs.index], item.origin);
				if (item.origin < row_num) {
					auto const origin_leos = parser_.row_leos(item.origin);
					if (auto const leo = std::ranges::lower_bound(origin_leos, lhs, {}, &Leo::nonterminal);
					    leo != origin_leos.end() && leo->nonterminal == lhs) {
						idx.leo_sources[pack_pair(leo->item.slot, leo->item.origin)].push_back(item);
					}
				}
			}
		}
		return idx;
	}

	/** Unfolds all Leo chains at `row_num` targeting `top_item` once, recording intermediate completions and split rows. */
	auto expand_leo(std::uint32_t row_num, Item top_item) -> void {
		auto& idx = index_of(row_num);
		auto const top_key = pack_pair(top_item.slot, top_item.origin);
		if (!idx.expanded_tops.insert(top_key).second) {
			return;
		}
		auto const sources_it = idx.leo_sources.find(top_key);
		if (sources_it == idx.leo_sources.end()) {
			return;
		}
		for (auto const source : sources_it->second) {
			auto cur_row = source.origin;
			auto cur_nt = grammar_.rule(std::get<End>(grammar_.slot(source.slot)).rule).lhs;
			while (true) {
				auto const waits = parser_.row_waits(cur_row);
				auto const found = std::ranges::lower_bound(waits, cur_nt, {}, &Wait::nonterminal);
				core::invariant(found != waits.end() && found->nonterminal == cur_nt);
				auto const wait_item = found->item;
				auto const parent_end_slot = wait_item.slot + 1;
				auto const parent_origin = wait_item.origin;
				auto const parent_rule = std::get<End>(grammar_.slot(parent_end_slot)).rule;
				auto const parent_nt = grammar_.rule(parent_rule).lhs;
				auto const parent_item = Item{.slot = parent_end_slot, .origin = parent_origin};
				auto const parent_key = pack_pair(parent_item.slot, parent_item.origin);
				auto& splits = idx.leo_splits[parent_key];
				auto const already = std::ranges::contains(splits, cur_row);
				if (!already) {
					splits.push_back(cur_row);
				}
				push_unique(idx.completed[pack_pair(parent_nt.index, parent_origin)], parent_rule);
				if (already || parent_item == top_item) {
					break;
				}
				cur_row = parent_origin;
				cur_nt = parent_nt;
			}
		}
	}

	Grammar const& grammar_;
	Parser const& parser_;
	std::unordered_map<std::uint32_t, RowIndex> cache_;
};

auto append_le32(std::vector<std::uint8_t>& out, std::uint32_t value) -> void {
	out.push_back(static_cast<std::uint8_t>(value & 0xffU));
	out.push_back(static_cast<std::uint8_t>((value >> 8U) & 0xffU));
	out.push_back(static_cast<std::uint8_t>((value >> 16U) & 0xffU));
	out.push_back(static_cast<std::uint8_t>((value >> 24U) & 0xffU));
}

/**
 * Extracts the post-EOS binary `"HDT1"` derivation tape from `parser` at position `at` (which must accept), embedding
 * `sha256` in bytes 8..39. Returns `std::nullopt` if the parse is not accepting at `at`.
 */
[[nodiscard]] auto extract_derivation_tape(Parser& parser, Grammar const& grammar, Position const& at,
                                           std::span<std::uint8_t const, 32> sha256) -> std::optional<std::vector<std::uint8_t>> {
	auto const final_row = parser.finalize(grammar, at);
	if (!final_row) {
		return std::nullopt;
	}
	auto extractor = DerivationExtractor{grammar, parser};
	auto const events = extractor.trace(*final_row);
	auto const unambiguous = events.has_value();
	auto const count = unambiguous ? core::narrow<std::uint32_t>(events->size()) : std::uint32_t{0};

	auto tape = std::vector<std::uint8_t>{};
	tape.reserve(tape_header_bytes + (std::size_t{count} * tape_record_bytes));
	tape.insert(tape.end(), tape_magic.begin(), tape_magic.end());
	append_le32(tape, unambiguous ? tape_flag_unambiguous : std::uint32_t{0});
	tape.insert(tape.end(), sha256.begin(), sha256.end());
	append_le32(tape, count);
	if (events) {
		for (auto const& event : *events) {
			append_le32(tape, event.word0);
			append_le32(tape, event.word1);
			append_le32(tape, event.word2);
			append_le32(tape, event.word3);
		}
	}
	return tape;
}

/** Parses `input` byte-by-byte against `grammar` and extracts its `"HDT1"` derivation tape if accepted. */
export [[nodiscard]] auto extract_derivation_tape(Grammar const& grammar, std::string_view input,
                                                  std::span<std::uint8_t const, 32> sha256)
    -> std::optional<std::vector<std::uint8_t>> {
	auto parser = Parser{grammar};
	auto pos = parser.begin(grammar);
	for (auto const letter : input) {
		auto const next = parser.advance(grammar, pos, std::bit_cast<std::uint8_t>(letter));
		if (!next || parser.health() != Health::Within || parser.lexer().exhaustion() != Exhaustion::Within) {
			return std::nullopt;
		}
		pos = *next;
	}
	return extract_derivation_tape(parser, grammar, pos, sha256);
}

}
