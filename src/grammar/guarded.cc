// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:guarded;

import std;
import engine.core;
import engine.regex;
import :error;
import :builder;
import :typecomb;
import :schema;

namespace engine::grammar::typecomb {

using regex::State;

struct Goal {
	Nonterminal symbol;
	State from;
	[[nodiscard]] constexpr auto operator<=>(Goal const&) const = default;
};

struct Cursor {
	Goal goal;
	std::uint32_t branch;
	std::uint32_t dot;
	State state;
	[[nodiscard]] constexpr auto operator<=>(Cursor const&) const = default;
};

struct Advance { Cursor at; Symbol child; State end; };

struct Prediction {
	std::map<State, Nonterminal> ends;
	std::vector<Cursor> waiting;
};

// Reachable grammar × DFA products exclude prefixes whose only continuations contain an unreadable marker.
// Each (nonterminal, initial guard state) is predicted once, even through left recursion. Sharing rule
// prefixes avoids expanding every possible intermediate state tuple for long right-hand sides.
[[nodiscard]] auto guarded(Builder& builder, TypecombInput const& input) -> Result<Nonterminal> {
	auto const& tables = input.tables();
	auto const guard = regex::Automaton::build(builder.store(), parameter_text(builder), builder.bounds().lexeme_states);
	if (!guard) { return refuse(Refusal::AutomatonTooLarge, "tool argument"); }

	// An alphabet that cannot leave the accepting start state already satisfies the guard.
	auto loops = regex::ByteSet::none();
	for (auto byte = 0U; byte < 256U; ++byte) {
		auto const b = core::narrow<std::uint8_t>(byte);
		if (guard->step(guard->start(), b) == guard->start()) { loops.add(b); }
	}
	if (guard->accepting(guard->start()) &&
	    std::ranges::all_of(tables.bytes, [&](auto const& set) { return set.intersected(loops) == set; })) {
		return bind_typecomb(builder, input);
	}

	auto goals = std::map<Goal, Prediction>{};
	auto prefixes = std::map<Cursor, Nonterminal>{};
	auto pending = std::deque<std::variant<Cursor, Advance>>{};
	auto const root = Goal{.symbol = {.index = 0}, .from = guard->start()};
	auto const predict = [&](Goal goal) -> Prediction& {
		auto const [it, fresh] = goals.try_emplace(goal);
		if (fresh) {
			auto const group = tables.group(goal.symbol);
			for (auto i = 0U; i < group.size(); ++i) {
				pending.emplace_back(Cursor{.goal = goal, .branch = i, .dot = 0, .state = goal.from});
			}
		}
		return it->second;
	};
	auto const finish = [&](Goal goal, State end, std::vector<Symbol> rhs) {
		auto& prediction = goals.at(goal);
		auto const [it, fresh] = prediction.ends.try_emplace(end);
		if (fresh) {
			it->second = builder.nonterminal();
			for (auto const& caller : prediction.waiting) {
				pending.emplace_back(Advance{.at = caller, .child = it->second, .end = end});
			}
		}
		builder.rule(it->second, std::move(rhs));
	};
	auto const scan = [&](Cursor at, Lexeme lex) {
		auto branches = std::map<State, regex::ByteSet>{};
		auto const& set = tables.bytes[lex.index];
		for (auto byte = 0U; byte < 256U; ++byte) {
			auto const b = core::narrow<std::uint8_t>(byte);
			if (!set.contains(b)) { continue; }
			if (auto const end = guard->step(at.state, b); end != regex::dead) { branches[end].add(b); }
		}
		for (auto const& [end, subset] : branches) {
			auto const child = builder.lexeme(builder.store().bytes(subset), Mode::Lazy, std::nullopt);
			pending.emplace_back(Advance{.at = at, .child = child, .end = end});
		}
	};
	auto const body = [&](Cursor at) -> std::span<Symbol const> { return tables.group(at.goal.symbol)[at.branch].rhs; };
	auto const expand = [&](Cursor at) {
		auto const rhs = body(at);
		if (rhs.empty()) { finish(at.goal, at.state, {}); return; }
		auto const& sym = rhs[at.dot];
		if (auto const nt = core::alternative<Nonterminal>(sym)) {
			auto& prediction = predict({.symbol = *nt, .from = at.state});
			prediction.waiting.push_back(at);
			for (auto const& [end, child] : prediction.ends) {
				pending.emplace_back(Advance{.at = at, .child = child, .end = end});
			}
		} else {
			scan(at, std::get<Lexeme>(sym));
		}
	};
	auto const advance = [&](Advance step) {
		auto at = step.at;
		auto rhs = std::vector<Symbol>{};
		if (at.dot != 0) { rhs.emplace_back(prefixes.at(at)); }
		rhs.push_back(step.child);
		at.state = step.end;
		if (++at.dot == body(at).size()) { finish(at.goal, at.state, std::move(rhs)); return; }
		auto const [it, fresh] = prefixes.try_emplace(at);
		if (fresh) {
			it->second = builder.nonterminal();
			pending.emplace_back(at);
		}
		builder.rule(it->second, std::move(rhs));
	};

	std::ignore = predict(root);
	auto positions = 0UZ;
	while (!pending.empty()) {
		// Product positions include predictions that may never finish or materialize a rule.
		if (positions + pending.size() > builder.bounds().symbols) { return refuse(Refusal::GrammarTooLarge, "guarded tool argument"); }
		++positions;
		auto const item = pending.front();
		pending.pop_front();
		core::match(item, expand, advance);
		if (auto const error = builder.refused()) { return refuse(*error, "guarded tool argument"); }
	}
	auto const result = builder.nonterminal();
	auto const before = builder.rule_specs().size();
	for (auto const& [end, body_nt] : goals.at(root).ends) {
		if (guard->accepting(end)) { builder.rule(result, {body_nt}); }
	}
	if (auto const error = builder.refused()) { return refuse(*error, "guarded tool argument"); }
	if (builder.rule_specs().size() == before) { return refuse(Refusal::Empty, "guarded tool argument"); }
	return result;
}

}
