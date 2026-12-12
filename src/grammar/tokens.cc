// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:tokens;

import std;
import engine.core;
import engine.regex;
import engine.tokenizer;
import :builder;

namespace engine::grammar {

export using Token = std::uint32_t;
export struct TokenBytes { Token token; std::string bytes; std::uint32_t row; };
export struct EndToken { Token token; std::uint32_t row; };
export struct Layout { std::size_t tokens; std::size_t rows; };

// The parser counts bytes. Reserving a non-UTF-8 lead byte keeps control IDs disjoint without shifting tape offsets.
inline constexpr char control_prefix = '\xff';
[[nodiscard]] consteval auto control(tokenizer::Added marker) -> TokenBytes {
	auto code = std::string{tokenizer::entry(marker).spelling};
	code.front() = control_prefix;
	return {.token = tokenizer::id(marker), .bytes = std::move(code), .row = tokenizer::id(marker)};
}
inline constexpr auto call_start = control(tokenizer::Added::tool_call);
inline constexpr auto call_end = control(tokenizer::Added::tool_call_end);
inline constexpr auto think_end = control(tokenizer::Added::think_end);

struct Node { std::uint8_t byte; std::uint32_t subtree; std::uint32_t leaves_begin; std::uint32_t leaves_end; };
struct Trie { std::vector<Node> nodes; std::vector<std::size_t> leaves; };

[[nodiscard]] constexpr auto words_for(std::size_t n) -> std::size_t { return (n + 63) / 64 * 2; }

struct Bits {
	std::vector<std::uint32_t> words;

	auto set(std::size_t bit) noexcept -> void { words[bit / 32] |= 1U << (bit % 32U); }
	auto add(Bits const& other) noexcept -> void {
		std::ranges::transform(words, other.words, words.begin(), std::bit_or{});
	}
};

struct MemberView { std::string_view bytes; Token token; std::uint32_t row; };
struct Branch { std::uint32_t node, end, first, count; };

inline constexpr std::size_t unit_count = 2;
inline constexpr std::uint32_t no_units = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::size_t slice_count = 2;
inline constexpr auto band_ends = std::to_array<std::uint32_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 48, 64});

struct Band {
	Trie trie;
	Bits through;
	std::vector<Branch> branches;
	std::uint32_t max_characters;
	std::array<std::uint32_t, unit_count> min_units;
};

struct Slice { regex::Automaton characters; std::vector<Band> bands; };

[[nodiscard]] auto branches_of(Trie const& trie) -> std::vector<Branch> {
	auto branches = std::vector<Branch>{};
	auto const size = core::narrow<std::uint32_t>(trie.nodes.size());
	for (auto node = std::uint32_t{1}; node < size; node += trie.nodes[node].subtree) {
		// Sorted spellings make all leaves below a first byte contiguous, including the byte's own terminals.
		auto const end = node + trie.nodes[node].subtree;
		auto const first = trie.nodes[node].leaves_begin;
		branches.push_back({.node = node, .end = end, .first = first, .count = trie.nodes[end - 1].leaves_end - first});
	}
	return branches;
}

[[nodiscard]] auto characters_of(std::string_view bytes) -> std::uint32_t {
	auto count = std::size_t{0};
	for (auto const c : bytes) { count += static_cast<std::size_t>((std::bit_cast<std::uint8_t>(c) & 0xc0U) != 0x80U); }
	return core::narrow<std::uint32_t>(count);
}

[[nodiscard]] auto units_of(regex::Automaton const& unit, std::string_view bytes) -> std::optional<std::uint32_t> {
	auto state = unit.start();
	auto units = std::uint32_t{0};
	for (auto const c : bytes) {
		state = unit.step(state, std::bit_cast<std::uint8_t>(c));
		if (state == regex::dead) { return std::nullopt; }
		if (unit.accepting(state)) { state = unit.start(); ++units; }
	}
	return units;
}

// Identical token and row positions share storage. Otherwise the rows follow a complete token prefix.
auto append_bits(std::vector<std::size_t>& bits, auto const& leaf, std::size_t row_base) -> void {
	bits.push_back(leaf.token);
	if (row_base != 0) { bits.push_back(row_base + leaf.row); }
}

[[nodiscard]] auto make_trie(std::vector<MemberView> tokens, std::size_t row_base) -> Trie {
	std::ranges::sort(tokens, {}, &MemberView::bytes);
	auto trie = Trie{.nodes = {{.byte = 0, .subtree = 0, .leaves_begin = 0, .leaves_end = 0}}, .leaves = {}};
	auto path = std::vector<std::uint32_t>{0};
	auto previous = std::string_view{};
	auto const close = [&trie](std::uint32_t node) { trie.nodes[node].subtree = core::narrow<std::uint32_t>(trie.nodes.size()) - node; };
	for (auto const& leaf : tokens) {
		auto const bytes = leaf.bytes;
		auto common = std::size_t{0};
		while (common < bytes.size() && common < previous.size() && bytes[common] == previous[common]) { ++common; }
		while (path.size() > common + 1) { close(path.back()); path.pop_back(); }
		for (auto at = common; at < bytes.size(); ++at) {
			path.push_back(core::narrow<std::uint32_t>(trie.nodes.size()));
			auto const leaves = core::narrow<std::uint32_t>(trie.leaves.size());
			trie.nodes.push_back({.byte = std::bit_cast<std::uint8_t>(bytes[at]), .subtree = 0, .leaves_begin = leaves, .leaves_end = leaves});
		}
		auto& node = trie.nodes[path.back()];
		append_bits(trie.leaves, leaf, row_base);
		node.leaves_end = core::narrow<std::uint32_t>(trie.leaves.size());
		previous = bytes;
	}
	while (!path.empty()) { close(path.back()); path.pop_back(); }
	return trie;
}

/** Precomputed banded token trie and free-text/JSON-string slices shared read-only across all matchers. */
export class Vocabulary {
public:
	[[nodiscard]] static auto make(std::span<TokenBytes const> tokens, std::span<EndToken const> ends, Layout layout) -> Vocabulary {
		auto const identity = [](auto const& entry) { return entry.token == entry.row; };
		auto const shared = layout.tokens <= layout.rows && std::ranges::all_of(ends, identity) && std::ranges::all_of(tokens, identity);
		return Vocabulary{ends, layout, shared ? 0UZ : words_for(layout.tokens) * 32, [tokens](auto add) { std::ranges::for_each(tokens, add); }};
	}

	[[nodiscard]] auto layout() const -> Layout { return layout_; }
	[[nodiscard]] auto mask_words() const -> std::size_t { return words_; }
	[[nodiscard]] auto end_bits() const -> std::span<std::size_t const> { return ends_; }
	[[nodiscard]] auto ends_with(Token token) const -> bool { return token < layout_.tokens && std::ranges::contains(ends_, token); }
	[[nodiscard]] auto slices() const -> std::span<Slice const> { return slices_; }
	[[nodiscard]] auto rest() const -> Trie const& { return rest_; }
	[[nodiscard]] auto bytes(Token token) const -> std::optional<std::string_view> {
		return token < bytes_.size() && !bytes_[token].empty() ? std::optional<std::string_view>{bytes_[token]} : std::nullopt;
	}

	[[nodiscard]] auto is_control(char first) const -> bool { return first == control_; }

private:
	friend auto engine_vocabulary(tokenizer::Tokenizer const&) -> Vocabulary;
	Vocabulary(std::span<EndToken const> ends, Layout layout, std::size_t row_base, auto read)
	    : layout_{layout}, words_{row_base / 32 + words_for(layout.rows)}, bytes_(layout.tokens) {
		for (auto const end : ends) {
			core::invariant(end.token < layout.tokens && end.row < layout.rows);
			append_bits(ends_, end, row_base);
		}
		auto store = regex::Store{std::size_t{1} << 16U};
		auto const json_cls = regex::CharClass::all().minus(regex::CharClass::of(std::to_array<regex::Range>({
		    {.low = 0, .high = 0x1f}, {.low = '"', .high = '"'}, {.low = '<', .high = '<'}, {.low = '\\', .high = '\\'}, {.low = 0x7f, .high = 0x7f},
		})));
		auto automata = std::vector<regex::Automaton>{};
		for (auto const& set : {json_cls, regex::CharClass::all().minus(regex::CharClass::single('<'))}) {
			auto built = regex::Automaton::build(store, store.repeat(regex::characters(store, set), 1, regex::unbounded), 4096);
			core::invariant(built.has_value());
			automata.push_back(std::move(*built));
		}
		auto const json = regex::Automaton::build(store, unit_language(store, Unit::JsonCharacter), 4096);
		core::invariant(json.has_value());
		struct Bucket {
			std::vector<MemberView> members;
			std::uint32_t max_characters = 0;
			std::array<std::uint32_t, unit_count> min_units{no_units, no_units};
		};
		auto bands = std::array<std::array<Bucket, band_ends.size() + 1>, slice_count>{};
		auto rest = std::vector<MemberView>{};
		read([&](auto const& token) {
			core::invariant(!token.bytes.empty() && token.token < layout.tokens && token.row < layout.rows);
			bytes_[token.token] = token.bytes;
			auto const entry = MemberView{.bytes = token.bytes, .token = token.token, .row = token.row};
			auto const slice = std::ranges::find_if(automata, [&](regex::Automaton const& a) { return a.matches(entry.bytes); });
			if (slice == automata.end()) { rest.push_back(entry); return; }
			// Both slice DFAs accept whole scalars. Only JSON escapes can change the number of counted units.
			auto const length = characters_of(entry.bytes);
			auto const band = std::ranges::lower_bound(band_ends, length);
			auto& bucket = bands.at(core::narrow<std::size_t>(slice - automata.begin())).at(core::narrow<std::size_t>(band - band_ends.begin()));
			bucket.members.push_back(entry);
			bucket.max_characters = std::max(bucket.max_characters, length);
			auto& chars = bucket.min_units.at(std::to_underlying(Unit::Character));
			auto& escaped = bucket.min_units.at(std::to_underlying(Unit::JsonCharacter));
			chars = std::min(chars, length);
			escaped = std::min(escaped, entry.bytes.contains('\\') ? units_of(*json, entry.bytes).value_or(no_units) : length);
		});
		for (auto index = 0UZ; index < bands.size(); ++index) {
			auto slice = Slice{.characters = std::move(automata.at(index)), .bands = {}};
			auto through = Bits{.words = std::vector<std::uint32_t>(words_)};
			for (auto& bucket : bands.at(index)) {
				if (bucket.members.empty()) { continue; }
				auto trie = make_trie(std::move(bucket.members), row_base);
				for (auto const bit : trie.leaves) { through.set(bit); }
				auto branches = branches_of(trie);
				slice.bands.push_back({.trie = std::move(trie), .through = through, .branches = std::move(branches),
				                       .max_characters = bucket.max_characters, .min_units = bucket.min_units});
			}
			slices_.push_back(std::move(slice));
		}
		rest_ = make_trie(std::move(rest), row_base);
	}

	std::optional<char> control_;

	Layout layout_{};
	std::size_t words_{};
	std::vector<std::size_t> ends_;
	std::vector<std::string> bytes_;
	std::vector<Slice> slices_;
	Trie rest_;
};

}
