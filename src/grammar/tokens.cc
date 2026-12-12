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

struct Leaf { Token token; std::uint32_t row; };
struct Node { std::uint8_t byte; std::uint32_t subtree; std::uint32_t leaves_begin; std::uint32_t leaves_end; };
struct Trie { std::vector<Node> nodes; std::vector<Leaf> leaves; };

enum class RowMap : std::uint8_t { Identity, Permuted };

auto or_words(std::span<std::uint64_t> dst, std::span<std::uint64_t const> src) noexcept -> void {
	auto const n = dst.size();
	auto const m = src.size();
	[[assume(m == n)]];
	for (auto i = std::size_t{0}; i < n; ++i) { dst[i] |= src[i]; }
}

struct Bits {
	std::vector<std::uint64_t> tokens;
	std::vector<std::uint64_t> rows;

	auto set_token(Token t) noexcept -> void { tokens[t / 64] |= std::uint64_t{1} << (t % 64U); }
	auto clear_token(Token t) noexcept -> void { tokens[t / 64] &= ~(std::uint64_t{1} << (t % 64U)); }
	auto set(Leaf l) noexcept -> void { set_token(l.token); rows[l.row / 64] |= std::uint64_t{1} << (l.row % 64U); }
	auto clear(Leaf l) noexcept -> void { clear_token(l.token); rows[l.row / 64] &= ~(std::uint64_t{1} << (l.row % 64U)); }
	auto clear_tokens() noexcept -> void { std::ranges::fill(tokens, 0); }
	auto clear() noexcept -> void { std::ranges::fill(tokens, 0); std::ranges::fill(rows, 0); }
	auto add_tokens(Bits const& other) noexcept -> void { or_words(tokens, other.tokens); }
	auto add(Bits const& other) noexcept -> void { or_words(tokens, other.tokens); or_words(rows, other.rows); }

	[[nodiscard]] static auto sized(Layout layout) -> Bits {
		return {.tokens = std::vector<std::uint64_t>((layout.tokens + 63) / 64, 0),
		        .rows = std::vector<std::uint64_t>((layout.rows + 63) / 64, 0)};
	}
};

struct Branch { std::uint32_t node; std::uint32_t end; std::vector<Leaf> leaves; };

inline constexpr std::size_t unit_count = 2;
inline constexpr std::uint32_t no_units = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::size_t slice_count = 2;
inline constexpr auto band_ends = std::to_array<std::uint32_t>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 48, 64});

struct Band {
	Trie trie;
	Bits bits;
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
		auto branch = Branch{.node = node, .end = node + trie.nodes[node].subtree, .leaves = {}};
		for (auto at = node; at < branch.end; ++at) {
			auto const& inner = trie.nodes[at];
			branch.leaves.insert(branch.leaves.end(), trie.leaves.begin() + inner.leaves_begin, trie.leaves.begin() + inner.leaves_end);
		}
		branches.push_back(std::move(branch));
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

[[nodiscard]] auto make_trie(std::vector<std::pair<std::string_view, Leaf>> tokens) -> Trie {
	std::ranges::sort(tokens, {}, &std::pair<std::string_view, Leaf>::first);
	auto trie = Trie{.nodes = {{.byte = 0, .subtree = 0, .leaves_begin = 0, .leaves_end = 0}}, .leaves = {}};
	auto path = std::vector<std::uint32_t>{0};
	auto previous = std::string_view{};
	auto const close = [&trie](std::uint32_t node) { trie.nodes[node].subtree = core::narrow<std::uint32_t>(trie.nodes.size()) - node; };
	for (auto const& [bytes, leaf] : tokens) {
		auto common = std::size_t{0};
		while (common < bytes.size() && common < previous.size() && bytes[common] == previous[common]) { ++common; }
		while (path.size() > common + 1) { close(path.back()); path.pop_back(); }
		for (auto at = common; at < bytes.size(); ++at) {
			path.push_back(core::narrow<std::uint32_t>(trie.nodes.size()));
			auto const leaves = core::narrow<std::uint32_t>(trie.leaves.size());
			trie.nodes.push_back({.byte = std::bit_cast<std::uint8_t>(bytes[at]), .subtree = 0, .leaves_begin = leaves, .leaves_end = leaves});
		}
		auto& node = trie.nodes[path.back()];
		if (node.leaves_begin == node.leaves_end) { node.leaves_begin = core::narrow<std::uint32_t>(trie.leaves.size()); }
		trie.leaves.push_back(leaf);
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
		auto out = Vocabulary{};
		out.layout_ = layout;
		out.row_map_ = layout.tokens <= layout.rows ? RowMap::Identity : RowMap::Permuted;
		out.ends_.assign(ends.begin(), ends.end());
		for (auto const end : ends) {
			if (end.row != end.token) { out.row_map_ = RowMap::Permuted; }
		}
		out.bytes_.resize(layout.tokens);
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
		auto parts = std::array<std::vector<std::pair<std::string_view, Leaf>>, 3>{};
		for (auto const& token : tokens) {
			core::invariant(!token.bytes.empty() && token.token < layout.tokens && token.row < layout.rows);
			if (token.row != token.token) { out.row_map_ = RowMap::Permuted; }
			auto const slice = std::ranges::find_if(automata, [&token](regex::Automaton const& a) { return a.matches(token.bytes); });
			parts.at(core::narrow<std::size_t>(slice - automata.begin())).emplace_back(token.bytes, Leaf{.token = token.token, .row = token.row});
			out.bytes_[token.token] = token.bytes;
		}
		auto units = std::vector<regex::Automaton>{};
		for (auto const unit : {Unit::Character, Unit::JsonCharacter}) {
			core::invariant(std::to_underlying(unit) == units.size());
			auto built = regex::Automaton::build(store, unit_language(store, unit), 4096);
			core::invariant(built.has_value());
			units.push_back(std::move(*built));
		}
		for (auto const index : {std::size_t{0}, std::size_t{1}}) {
			auto banded = std::array<std::vector<std::pair<std::string_view, Leaf>>, band_ends.size() + 1>{};
			for (auto const& entry : parts.at(index)) {
				auto const length = characters_of(entry.first);
				auto const band = std::ranges::find_if(band_ends, [length](std::uint32_t end) { return length <= end; });
				banded.at(core::narrow<std::size_t>(band - band_ends.begin())).push_back(entry);
			}
			auto slice = Slice{.characters = std::move(automata.at(index)), .bands = {}};
			auto through = Bits::sized(layout);
			for (auto const& members : banded) {
				auto band_bits = Bits::sized(layout);
				auto min_units = std::array<std::uint32_t, unit_count>{};
				min_units.fill(no_units);
				auto max_chars = std::uint32_t{0};
				for (auto const& entry : members) {
					band_bits.set(entry.second);
					max_chars = std::max(max_chars, characters_of(entry.first));
					for (auto const [unit, automaton] : std::views::enumerate(units)) {
						if (auto const read = units_of(automaton, entry.first)) {
							auto& least = min_units.at(core::narrow<std::size_t>(unit));
							least = std::min(least, *read);
						}
					}
				}
				through.add(band_bits);
				auto trie = make_trie(members);
				auto branches = branches_of(trie);
				slice.bands.push_back({.trie = std::move(trie), .bits = std::move(band_bits), .through = through,
				                       .branches = std::move(branches), .max_characters = max_chars, .min_units = min_units});
			}
			out.slices_.push_back(std::move(slice));
		}
		out.rest_ = make_trie(parts.at(2));
		return out;
	}

	[[nodiscard]] auto layout() const -> Layout { return layout_; }
	[[nodiscard]] auto row_map() const noexcept -> RowMap { return row_map_; }
	[[nodiscard]] auto ends() const -> std::span<EndToken const> { return ends_; }
	[[nodiscard]] auto ends_with(Token token) const -> bool { return std::ranges::contains(ends_, token, &EndToken::token); }
	[[nodiscard]] auto slices() const -> std::span<Slice const> { return slices_; }
	[[nodiscard]] auto rest() const -> Trie const& { return rest_; }
	[[nodiscard]] auto bytes(Token token) const -> std::optional<std::string_view> {
		return token < bytes_.size() && !bytes_[token].empty() ? std::optional<std::string_view>{bytes_[token]} : std::nullopt;
	}

	[[nodiscard]] auto is_control(char first) const -> bool { return first == control_; }

private:
	friend auto engine_vocabulary(tokenizer::Tokenizer const&) -> Vocabulary;
	Vocabulary() = default;
	std::optional<char> control_;

	Layout layout_{};
	RowMap row_map_ = RowMap::Permuted;
	std::vector<EndToken> ends_;
	std::vector<std::string> bytes_;
	std::vector<Slice> slices_;
	Trie rest_;
};

}
