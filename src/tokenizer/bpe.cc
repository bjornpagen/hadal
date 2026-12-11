// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tokenizer:bpe;

import std;
import engine.core;
import :added;

namespace engine::tokenizer {

struct PairHash {
	[[nodiscard]] constexpr auto operator()(std::uint64_t key) const -> std::size_t { return core::splitmix64(key); }
};

struct MergeResult {
	Id result;
	std::uint32_t rank;
};

[[nodiscard]] constexpr auto pair_key(Id left, Id right) -> std::uint64_t {
	return (std::uint64_t{left} << 32U) | right;
}

using Merges = core::FlatMap<std::uint64_t, MergeResult, PairHash>;

struct Symbol {
	Id id;
	std::optional<std::uint32_t> previous;
	std::optional<std::uint32_t> next;
};

struct Candidate {
	// Packs `(rank << 32) | left` so min-heap ordering lowers to one unsigned 64-bit comparison.
	std::uint64_t priority;
	Id left_id;
	Id right_id;
	Id result;
	std::uint32_t right;

	[[nodiscard]] constexpr auto left() const noexcept -> std::uint32_t { return static_cast<std::uint32_t>(priority); }
};

[[nodiscard]] constexpr auto priority_of(std::uint32_t rank, std::uint32_t left) noexcept -> std::uint64_t {
	return (std::uint64_t{rank} << 32U) | left;
}

/** Reusable per-encode buffers so long inputs allocate a bounded number of times instead of once per word. */
struct Scratch {
	std::vector<Id> ids;
	std::vector<Symbol> symbols;
	std::vector<Candidate> heap;
};

/** Applies rank-ordered BPE merges to one word in O(n log n) via a lazy-invalidated min-heap. */
auto merge_word(Merges const& merges, Scratch& scratch, std::span<Id const> bytes) -> void {
	auto const count = core::narrow<std::uint32_t>(bytes.size());
	if (count == 0) {
		return;
	}
	if (count == 1) {
		scratch.ids.push_back(bytes[0]);
		return;
	}
	if (count == 2) {
		if (auto const found = merges.find(pair_key(bytes[0], bytes[1]))) {
			scratch.ids.push_back(found->result);
		} else {
			scratch.ids.push_back(bytes[0]);
			scratch.ids.push_back(bytes[1]);
		}
		return;
	}
	// Lowest rank merges first, breaking ties to the leftmost symbol as Hugging Face does.
	auto const later = [](Candidate const& a, Candidate const& b) { return a.priority > b.priority; };
	scratch.heap.clear();
	for (auto i = std::uint32_t{0}; i + 1 < count; ++i) {
		auto const lid = bytes[i];
		auto const rid = bytes[i + 1];
		if (auto const found = merges.find(pair_key(lid, rid))) {
			scratch.heap.push_back(Candidate{
			    .priority = priority_of(found->rank, i), .left_id = lid, .right_id = rid, .result = found->result, .right = i + 1});
		}
	}
	if (scratch.heap.empty()) {
		scratch.ids.insert(scratch.ids.end(), bytes.begin(), bytes.end());
		return;
	}
	std::ranges::make_heap(scratch.heap, later);
	auto& symbols = scratch.symbols;
	symbols.clear();
	symbols.reserve(count);
	for (auto i = std::uint32_t{0}; i < count; ++i) {
		symbols.push_back(Symbol{
		    .id = bytes[i],
		    .previous = i == 0 ? std::nullopt : std::optional{i - 1},
		    .next = i + 1 == count ? std::nullopt : std::optional{i + 1},
		});
	}
	auto const enqueue = [&](std::uint32_t left) {
		auto const right = symbols[left].next;
		if (!right) {
			return;
		}
		auto const lid = symbols[left].id;
		auto const rid = symbols[*right].id;
		if (auto const found = merges.find(pair_key(lid, rid))) {
			scratch.heap.push_back(Candidate{
			    .priority = priority_of(found->rank, left), .left_id = lid, .right_id = rid, .result = found->result, .right = *right});
			std::ranges::push_heap(scratch.heap, later);
		}
	};
	while (!scratch.heap.empty()) {
		std::ranges::pop_heap(scratch.heap, later);
		auto const top = scratch.heap.back();
		scratch.heap.pop_back();
		auto const left_idx = top.left();
		auto& left = symbols[left_idx];
		auto& right = symbols[top.right];
		if (left.next != top.right || right.previous != left_idx || left.id != top.left_id || right.id != top.right_id) {
			continue;
		}
		left.id = top.result;
		left.next = right.next;
		if (right.next) {
			symbols[*right.next].previous = left_idx;
		}
		if (left.previous) {
			enqueue(*left.previous);
		}
		enqueue(left_idx);
	}
	for (auto at = std::optional{std::uint32_t{0}}; at; at = symbols[*at].next) {
		scratch.ids.push_back(symbols[*at].id);
	}
}

}
