// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:typecomb;

import std;
import engine.core;
import engine.regex;
import :error;
import :builder;
import :compiled;

namespace engine::grammar {

inline constexpr auto typecomb_header = 20UZ;
inline constexpr auto set_octets = 32UZ;
// N ≤ P and the compiled symbol budget already includes one End per production.
export inline constexpr auto typecomb_max_bytes =
    typecomb_header + 4 * (request_bounds.rules + request_bounds.symbols) + set_octets * request_bounds.lexemes;

namespace typecomb {

using ByteSets = std::vector<regex::ByteSet>;

struct Tables {
	std::vector<std::uint32_t> ends;
	std::vector<RuleSpec> rules;
	ByteSets bytes;
	[[nodiscard]] auto operator==(Tables const&) const -> bool = default;

	[[nodiscard]] auto group(this auto& self, Nonterminal nt) {
		auto const first = nt.index == 0 ? 0U : self.ends[nt.index - 1];
		return std::span{self.rules}.subspan(first, self.ends[nt.index] - first);
	}
};

[[nodiscard]] auto malformed(std::string at) -> std::unexpected<GrammarError> {
	return refuse(Refusal::Typecomb, std::move(at));
}

// A nonterminal may return to itself at zero cost even if the nonterminal itself cannot derive epsilon.
[[nodiscard]] auto zero_cost_order(std::span<RuleSpec const> rules, std::span<std::uint8_t const> nullable) -> std::vector<std::uint32_t> {
	auto edges = std::vector<std::vector<std::uint32_t>>(nullable.size());
	auto incoming = std::vector<std::uint32_t>(nullable.size());
	for (auto const& rule : rules) {
		auto const needs_byte = [&](Symbol const& symbol) {
			auto const nt = core::alternative<Nonterminal>(symbol);
			return !nt || nullable[nt->index] == 0;
		};
		auto const consuming = std::ranges::count_if(rule.rhs, needs_byte);
		if (consuming > 1) { continue; }
		for (auto const& sym : rule.rhs) {
			auto const nt = core::alternative<Nonterminal>(sym);
			if (nt && (consuming == 0 || needs_byte(sym))) {
				edges[rule.lhs.index].push_back(nt->index);
				++incoming[nt->index];
			}
		}
	}
	auto ready = std::vector<std::uint32_t>{};
	for (auto n = 0U; n < incoming.size(); ++n) {
		if (incoming[n] == 0) { ready.push_back(n); }
	}
	for (auto i = 0UZ; i < ready.size(); ++i) {
		for (auto const next : edges[ready[i]]) {
			if (--incoming[next] == 0) { ready.push_back(next); }
		}
	}
	return ready;
}

// A long unit chain is one parser decision. Resolve its target once in reverse topological order
// so the wrapper and each Earley row only pay for the productions that can change the language.
[[nodiscard]] auto contract(Tables tables, std::span<std::uint32_t const> order) -> Tables {
	auto const alias = [&](std::uint32_t index) -> std::optional<std::uint32_t> {
		auto const rules = tables.group({.index = index});
		if (rules.size() == 1 && rules.front().rhs.size() == 1) {
			if (auto const nt = core::alternative<Nonterminal>(rules.front().rhs.front())) { return nt->index; }
		}
		return std::nullopt;
	};
	auto root = 0U;
	while (auto const next = alias(root)) { root = *next; }
	auto names = std::vector<Nonterminal>(order.size(), Nonterminal{.index = 0});
	auto live = std::vector<std::uint32_t>{root};
	for (auto const old : order | std::views::reverse) {
		if (old == root) { continue; }
		if (auto const next = alias(old)) { names[old] = names[*next]; continue; }
		names[old] = {.index = core::narrow<std::uint32_t>(live.size())};
		live.push_back(old);
	}
	if (live.size() == order.size()) { return tables; }
	auto out = Tables{.ends = {}, .rules = {}, .bytes = std::move(tables.bytes)};
	out.ends.reserve(live.size());
	out.rules.reserve(tables.rules.size() - (order.size() - live.size()));
	for (auto const old : live) {
		for (auto& rule : tables.group({.index = old})) {
			rule.lhs = names[old];
			for (auto& sym : rule.rhs) {
				if (auto const nt = core::alternative<Nonterminal>(sym)) { *nt = names[nt->index]; }
			}
			out.rules.push_back(std::move(rule));
		}
		out.ends.push_back(core::narrow<std::uint32_t>(out.rules.size()));
	}
	return out;
}

[[nodiscard]] auto reachable(Tables const& tables) -> bool {
	auto seen = std::vector<std::uint8_t>(tables.ends.size());
	auto pending = std::vector<Nonterminal>{Nonterminal{.index = 0}};
	seen.front() = 1;
	for (auto i = 0UZ; i < pending.size(); ++i) {
		for (auto const& rule : tables.group(pending[i])) {
			for (auto const& symbol : rule.rhs) {
				if (auto const nt = core::alternative<Nonterminal>(symbol); nt && seen[nt->index] == 0) {
					seen[nt->index] = 1;
					pending.push_back(*nt);
				}
			}
		}
	}
	return pending.size() == seen.size();
}

[[nodiscard]] auto read(std::string_view wire) -> Result<Tables> {
	if (wire.size() < typecomb_header || !wire.starts_with("TCB1")) { return malformed("header"); }
	auto const bytes = std::as_bytes(std::span{wire});
	auto const word = [bytes](std::size_t offset) { return core::read_le<std::uint32_t>(bytes, offset * 4); };
	auto const n = std::size_t{word(1)}, p = std::size_t{word(2)}, s = std::size_t{word(3)}, b = std::size_t{word(4)};
	if (n == 0 || n > p) { return malformed("nonterminals"); }
	// Every production needs a trailing End slot in the compiled grammar.
	if (p > request_bounds.rules || s + p > request_bounds.symbols || b > request_bounds.lexemes) {
		return refuse(Refusal::GrammarTooLarge, "TCB1");
	}
	auto const sets_at = typecomb_header + 4 * (n + p + s);
	if (wire.size() != sets_at + b * set_octets) { return malformed("length"); }

	auto tables = Tables{};
	tables.ends = core::decode_le_vec<std::uint32_t>(bytes.subspan(typecomb_header, 4 * n));
	if (tables.ends.front() == 0 || tables.ends.back() != p ||
	    std::ranges::adjacent_find(tables.ends, std::greater_equal{}) != tables.ends.end()) { return malformed("production ends"); }
	tables.rules.reserve(p);
	auto used = std::vector<std::uint8_t>(b);
	auto nt = std::uint32_t{0};
	auto cursor = 0UZ;
	for (auto i = 0UZ; i < p; ++i) {
		if (i == tables.ends[nt]) { ++nt; }
		auto const end = word(typecomb_header / 4 + n + i);
		if (end < cursor || end > s) { return malformed("symbol ends"); }
		auto& rhs = tables.rules.emplace_back(RuleSpec{.lhs = {.index = nt}, .rhs = {}}).rhs;
		rhs.reserve(end - cursor);
		while (cursor < end) {
			auto const ref = word(typecomb_header / 4 + n + p + cursor++);
			constexpr auto set_tag = std::uint32_t{1} << 31U;
			if ((ref & set_tag) != 0) {
				auto const id = ref ^ set_tag;
				if (id >= b) { return malformed("byte set reference"); }
				used[id] = 1;
				rhs.emplace_back(Lexeme{.index = id});
			} else {
				if (ref >= n) { return malformed("nonterminal reference"); }
				rhs.emplace_back(Nonterminal{.index = ref});
			}
		}
	}
	if (cursor != s) { return malformed("trailing symbols"); }
	if (std::ranges::contains(used, 0)) { return malformed("unused byte set"); }
	tables.bytes.resize(b);
	auto distinct = std::set<std::array<std::uint64_t, 4>>{};
	for (auto i = 0UZ; i < b; ++i) {
		auto& set = tables.bytes[i];
		for (auto j = 0UZ; j < set.words.size(); ++j) {
			set.words[j] = core::read_le<std::uint64_t>(bytes, sets_at + i * set_octets + j * sizeof(std::uint64_t));
		}
		if (set.empty() || !distinct.insert(set.words).second) { return malformed("empty or repeated byte set"); }
	}
	if (!reachable(tables)) { return malformed("unreachable nonterminal"); }
	auto const graph = derivations(n, tables.rules, used);
	if (std::ranges::any_of(graph.by_lhs, [](auto const& group) { return group.empty(); })) { return malformed("unproductive nonterminal"); }
	auto const order = zero_cost_order(tables.rules, graph.nullable);
	if (order.size() != n) { return malformed("zero-consumption cycle"); }
	return contract(std::move(tables), order);
}

}

export class TypecombInput {
public:
	[[nodiscard]] static auto read(std::string_view wire) -> core::Result<TypecombInput, GrammarError> {
		return typecomb::read(wire).transform([&](typecomb::Tables tables) { return TypecombInput{std::move(tables), wire.size()}; });
	}
	[[nodiscard]] auto wire_bytes() const -> std::size_t { return wire_bytes_; }
	[[nodiscard]] auto tables() const -> typecomb::Tables const& { return tables_; }
	[[nodiscard]] auto operator==(TypecombInput const&) const -> bool = default;

private:
	explicit TypecombInput(typecomb::Tables tables, std::size_t bytes) : tables_{std::move(tables)}, wire_bytes_{bytes} {}
	typecomb::Tables tables_;
	std::size_t wire_bytes_;
};

export [[nodiscard]] auto read_typecomb(std::string_view wire) -> core::Result<TypecombInput, GrammarError> {
	return TypecombInput::read(wire);
}

[[nodiscard]] auto bind_typecomb(Builder& builder, TypecombInput const& input) -> Nonterminal {
	auto const& tables = input.tables();
	auto lexemes = std::vector<Symbol>{};
	lexemes.reserve(tables.bytes.size());
	for (auto const& set : tables.bytes) { lexemes.push_back(builder.lexeme(builder.store().bytes(set), Mode::Lazy, std::nullopt)); }
	auto names = std::vector<Nonterminal>{};
	names.reserve(tables.ends.size());
	for (auto i = 0UZ; i < tables.ends.size(); ++i) { names.push_back(builder.nonterminal()); }
	for (auto const& rule : tables.rules) {
		auto rhs = std::vector<Symbol>{};
		rhs.reserve(rule.rhs.size());
		for (auto const& sym : rule.rhs) {
			if (auto const nt = core::alternative<Nonterminal>(sym)) { rhs.emplace_back(names[nt->index]); }
			else { rhs.push_back(lexemes[std::get<Lexeme>(sym).index]); }
		}
		builder.rule(names[rule.lhs.index], std::move(rhs));
	}
	return names.front();
}

export [[nodiscard]] auto compile_typecomb(TypecombInput const& input) -> core::Result<Grammar, GrammarError> {
	auto builder = Builder{request_bounds};
	auto const root = bind_typecomb(builder, input);
	return Grammar::compile(std::move(builder), root, Alphabet::Bytes);
}

}
