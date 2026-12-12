// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:tape;

import std;
import engine.core;
import :builder;
import :compiled;
import :parser;

namespace engine::grammar {

export inline constexpr std::array<std::uint8_t, 4> tape_magic = {'H', 'D', 'T', '1'};
export inline constexpr std::uint32_t tape_flag_unambiguous = 1U;
export inline constexpr std::size_t tape_header_bytes = 48;
export inline constexpr std::size_t tape_record_bytes = 16;

export [[nodiscard]] auto base64_encode(std::span<std::uint8_t const> bytes) -> std::string {
	static constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	auto out = std::string{};
	out.reserve(((bytes.size() + 2) / 3) * 4);
	for (auto at = std::size_t{0}; at < bytes.size(); at += 3) {
		auto const rem = bytes.size() - at;
		auto const word = (std::uint32_t{bytes[at]} << 16U) | (rem > 1 ? std::uint32_t{bytes[at + 1]} << 8U : 0U) |
		                  (rem > 2 ? std::uint32_t{bytes[at + 2]} : 0U);
		out.push_back(alphabet[(word >> 18U) & 0x3fU]);
		out.push_back(alphabet[(word >> 12U) & 0x3fU]);
		out.push_back(rem > 1 ? alphabet[(word >> 6U) & 0x3fU] : '=');
		out.push_back(rem > 2 ? alphabet[word & 0x3fU] : '=');
	}
	return out;
}

struct TapeEvent { std::uint32_t word0; std::uint32_t word1; std::uint32_t word2; std::uint32_t word3; };
struct ByteSpan { std::uint32_t start; std::uint32_t end; };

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
	[[nodiscard]] auto operator()(ActiveKey const& k) const -> std::size_t {
		return static_cast<std::size_t>(core::splitmix64(pack_pair(k.nonterminal, k.start_row)) ^ core::splitmix64(k.end_row));
	}
};

struct RowIndex {
	std::unordered_set<std::uint64_t> items;
	std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> completed;
	std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> explicit_origins;
	std::unordered_map<std::uint64_t, std::vector<Item>> leo_sources;
	std::unordered_set<std::uint64_t> expanded_tops;
	std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> leo_splits;
};

auto push_unique(std::vector<std::uint32_t>& list, std::uint32_t value) -> void {
	if (!std::ranges::contains(list, value)) { list.push_back(value); }
}

auto merge_span(std::optional<ByteSpan>& target, ByteSpan child) -> void {
	target = target ? ByteSpan{.start = std::min(target->start, child.start), .end = std::max(target->end, child.end)} : child;
}

/** Iterative Scott (2008) backward Earley derivation extractor with lazy Leo unfolding and early ambiguity detection. */
class DerivationExtractor {
public:
	DerivationExtractor(Grammar const& grammar, Parser const& parser) : grammar_{grammar}, parser_{parser} {}

	[[nodiscard]] auto trace(std::uint32_t final_row) -> std::optional<std::vector<TapeEvent>> {
		struct EnterLexeme { Lexeme lexeme; std::uint32_t start_row; std::uint32_t end_row; };
		struct EnterNonterminal { Nonterminal nonterminal; std::uint32_t start_row; std::uint32_t end_row; };
		struct ExitNonterminal { Nonterminal nonterminal; std::uint32_t rule; std::uint32_t start_row; std::uint32_t end_row; };
		using Frame = std::variant<EnterLexeme, EnterNonterminal, ExitNonterminal>;

		auto events = std::vector<TapeEvent>{};
		auto active = std::unordered_set<ActiveKey, ActiveKeyHash>{};
		auto open_spans = std::vector<std::optional<ByteSpan>>{std::nullopt};
		auto stack = std::vector<Frame>{EnterNonterminal{.nonterminal = grammar_.start(), .start_row = 0, .end_row = final_row}};

		while (!stack.empty()) {
			auto const frame = stack.back();
			stack.pop_back();
			if (auto const lex = core::alternative<EnterLexeme>(frame)) {
				auto const span = ByteSpan{.start = parser_.row(lex->start_row).byte_offset, .end = parser_.row(lex->end_row).byte_offset};
				merge_span(open_spans.back(), span);
				if (auto const tid = grammar_.lexeme(lex->lexeme).terminal_id) {
					events.push_back({.word0 = *tid, .word1 = 0, .word2 = span.start, .word3 = span.end});
				}
				continue;
			}
			if (auto const exit = core::alternative<ExitNonterminal>(frame)) {
				active.erase({.nonterminal = exit->nonterminal.index, .start_row = exit->start_row, .end_row = exit->end_row});
				auto const own = open_spans.back();
				open_spans.pop_back();
				auto const fallback = parser_.row(exit->start_row).byte_offset;
				auto const resolved = own.value_or(ByteSpan{.start = fallback, .end = fallback});
				if (own) { merge_span(open_spans.back(), *own); }
				if (auto const tid = grammar_.terminal_of(exit->nonterminal)) {
					events.push_back({.word0 = *tid, .word1 = 0, .word2 = resolved.start, .word3 = resolved.end});
				} else if (auto const lark = grammar_.rule(exit->rule).lark) {
					events.push_back({.word0 = (std::uint32_t{1} << 31U) | lark->rule_id, .word1 = lark->branch_idx,
					                  .word2 = resolved.start, .word3 = resolved.end});
				}
				continue;
			}
			auto const enter = std::get<EnterNonterminal>(frame);
			if (auto const ignore_nt = grammar_.ignore_nonterminal(); ignore_nt && enter.nonterminal == *ignore_nt) { continue; }
			if (!active.insert({.nonterminal = enter.nonterminal.index, .start_row = enter.start_row, .end_row = enter.end_row}).second) {
				return std::nullopt;
			}
			auto& end_index = index_of(enter.end_row);
			auto const completed_key = pack_pair(enter.nonterminal.index, enter.start_row);
			auto const found = end_index.completed.find(completed_key);
			core::invariant(found != end_index.completed.end() && !found->second.empty());
			if (found->second.size() > 1) { return std::nullopt; }
			auto const rule_idx = found->second.front();
			auto const [first, end_slot] = grammar_.rule_body(rule_idx);
			auto const rhs_len = end_slot - first;
			expand_leo(enter.end_row, {.slot = end_slot, .origin = enter.start_row});
			if (end_index.completed.at(completed_key).size() > 1) { return std::nullopt; }

			auto children = std::vector<Frame>{};
			children.reserve(rhs_len);
			auto cursor = enter.end_row;
			for (auto offset = rhs_len; offset > 0; --offset) {
				auto const pos = offset - 1;
				auto const slot_idx = first + pos;
				if (auto const lex = core::alternative<Lexeme>(grammar_.slot(slot_idx))) {
					core::invariant(cursor > enter.start_row);
					auto const prev = cursor - 1;
					core::invariant(std::ranges::contains(parser_.row_scanned(cursor), *lex));
					core::invariant(pos == 0 ? prev == enter.start_row : index_of(prev).items.contains(pack_pair(slot_idx, enter.start_row)));
					children.emplace_back(EnterLexeme{.lexeme = *lex, .start_row = prev, .end_row = cursor});
					cursor = prev;
					continue;
				}
				auto const child_nt = std::get<Nonterminal>(grammar_.slot(slot_idx));
				auto const split = unique_split(enter.start_row, cursor, pos, rhs_len, slot_idx, end_slot, child_nt);
				if (!split) { return std::nullopt; }
				children.emplace_back(EnterNonterminal{.nonterminal = child_nt, .start_row = *split, .end_row = cursor});
				cursor = *split;
			}
			core::invariant(cursor == enter.start_row);
			open_spans.emplace_back(std::nullopt);
			stack.emplace_back(ExitNonterminal{.nonterminal = enter.nonterminal, .rule = rule_idx, .start_row = enter.start_row, .end_row = enter.end_row});
			stack.insert(stack.end(), children.begin(), children.end());
		}
		return events;
	}

private:
	[[nodiscard]] auto unique_split(std::uint32_t rule_origin, std::uint32_t end_row, std::uint32_t pos, std::uint32_t rhs_len,
	                                std::uint32_t slot_idx, std::uint32_t end_slot, Nonterminal child_nt) -> std::optional<std::uint32_t> {
		auto const& end_idx = index_of(end_row);
		auto chosen = std::optional<std::uint32_t>{};
		auto const consider = [&](std::uint32_t k) -> bool {
			if (k < rule_origin || k > end_row || (chosen && *chosen == k)) { return true; }
			if (pos == 0 ? k != rule_origin : !index_of(k).items.contains(pack_pair(slot_idx, rule_origin))) { return true; }
			auto const found = end_idx.completed.find(pack_pair(child_nt.index, k));
			if (found == end_idx.completed.end() || found->second.empty()) { return true; }
			if (chosen) { return false; }
			chosen = k;
			return true;
		};
		auto const scan = [&](auto const& table, auto const& key) -> bool {
			auto const it = table.find(key);
			return it == table.end() || std::ranges::all_of(it->second, consider);
		};
		if (!scan(end_idx.explicit_origins, child_nt.index) || (pos + 1 == rhs_len && !scan(end_idx.leo_splits, pack_pair(end_slot, rule_origin)))) {
			return std::nullopt;
		}
		core::invariant(chosen.has_value());
		return chosen;
	}

	[[nodiscard]] auto index_of(std::uint32_t row_num) -> RowIndex& {
		if (auto const found = cache_.find(row_num); found != cache_.end()) { return found->second; }
		auto& idx = cache_[row_num];
		for (auto const item : parser_.row_items(row_num)) {
			idx.items.insert(pack_pair(item.slot, item.origin));
			if (auto const end = core::alternative<End>(grammar_.slot(item.slot))) {
				auto const lhs = grammar_.rule(end->rule).lhs;
				push_unique(idx.completed[pack_pair(lhs.index, item.origin)], end->rule);
				push_unique(idx.explicit_origins[lhs.index], item.origin);
				if (item.origin < row_num) {
					if (auto const leo = parser_.find_leo(item.origin, lhs)) {
						idx.leo_sources[pack_pair(leo->slot, leo->origin)].push_back(item);
					}
				}
			}
		}
		return idx;
	}

	auto expand_leo(std::uint32_t row_num, Item top_item) -> void {
		auto& idx = index_of(row_num);
		auto const top_key = pack_pair(top_item.slot, top_item.origin);
		if (!idx.expanded_tops.insert(top_key).second) { return; }
		auto const sources_it = idx.leo_sources.find(top_key);
		if (sources_it == idx.leo_sources.end()) { return; }
		for (auto const source : sources_it->second) {
			auto cur_row = source.origin;
			auto cur_nt = grammar_.rule(std::get<End>(grammar_.slot(source.slot)).rule).lhs;
			while (true) {
				auto const waits = parser_.row_waits(cur_row);
				auto const found = std::ranges::lower_bound(waits, cur_nt, {}, &Wait::nonterminal);
				core::invariant(found != waits.end() && found->nonterminal == cur_nt);
				auto const parent_item = Item{.slot = found->item.slot + 1, .origin = found->item.origin};
				auto const parent_rule = std::get<End>(grammar_.slot(parent_item.slot)).rule;
				auto const parent_nt = grammar_.rule(parent_rule).lhs;
				auto& splits = idx.leo_splits[pack_pair(parent_item.slot, parent_item.origin)];
				auto const already = std::ranges::contains(splits, cur_row);
				if (!already) { splits.push_back(cur_row); }
				push_unique(idx.completed[pack_pair(parent_nt.index, parent_item.origin)], parent_rule);
				if (already || parent_item == top_item) { break; }
				cur_row = parent_item.origin;
				cur_nt = parent_nt;
			}
		}
	}

	Grammar const& grammar_;
	Parser const& parser_;
	std::unordered_map<std::uint32_t, RowIndex> cache_;
};

auto append_le32(std::vector<std::uint8_t>& out, std::uint32_t value) -> void {
	for (auto shift = 0U; shift < 32U; shift += 8U) { out.push_back(static_cast<std::uint8_t>((value >> shift) & 0xffU)); }
}

[[nodiscard]] auto extract_derivation_tape(Parser& parser, Grammar const& grammar, Position const& at,
                                           std::string_view input, std::span<std::uint32_t const> controls,
                                           std::span<std::uint8_t const, 32> sha256)
    -> std::optional<std::vector<std::uint8_t>> {
	auto const final_row = parser.finalize(grammar, at, input);
	if (!final_row) { return std::nullopt; }
	auto const events = DerivationExtractor{grammar, parser}.trace(*final_row);
	auto const count = events ? core::narrow<std::uint32_t>(events->size()) : std::uint32_t{0};
	auto tape = std::vector<std::uint8_t>{};
	tape.reserve(tape_header_bytes + (std::size_t{count} * tape_record_bytes) + input.size());
	tape.insert(tape.end(), tape_magic.begin(), tape_magic.end());
	append_le32(tape, events ? tape_flag_unambiguous : std::uint32_t{0});
	tape.insert(tape.end(), sha256.begin(), sha256.end());
	append_le32(tape, count);
	append_le32(tape, core::narrow<std::uint32_t>(input.size()));
	if (events) {
		for (auto const& e : *events) {
			append_le32(tape, e.word0); append_le32(tape, e.word1); append_le32(tape, e.word2); append_le32(tape, e.word3);
		}
	}
	auto const start = tape.size();
	for (auto const ch : input) { tape.push_back(std::bit_cast<std::uint8_t>(ch)); }
	for (auto const offset : controls) { tape[start + offset] = '<'; }
	return tape;
}

export [[nodiscard]] auto extract_derivation_tape(Grammar const& grammar, std::string_view input,
                                                  std::span<std::uint8_t const, 32> sha256) -> std::optional<std::vector<std::uint8_t>> {
	auto parser = Parser{grammar};
	auto pos = parser.begin(grammar);
	for (auto const letter : input) {
		auto const next = parser.advance(grammar, pos, std::bit_cast<std::uint8_t>(letter), input);
		if (!next || parser.health() != Health::Within || parser.lexer().exhaustion() != Exhaustion::Within) { return std::nullopt; }
		pos = *next;
	}
	return extract_derivation_tape(parser, grammar, pos, input, {}, sha256);
}

}
