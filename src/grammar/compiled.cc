// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:compiled;

import std;
import engine.core;
import engine.regex;
import :error;
import :builder;
import :literals;

namespace engine::grammar {

inline constexpr std::uint32_t horizon = 512;
inline constexpr std::size_t horizon_words = horizon / 64;
inline constexpr std::uint32_t no_tail = std::numeric_limits<std::uint32_t>::max();

struct Remaining {
	std::array<std::uint64_t, horizon_words> near;
	std::uint32_t tail;

	[[nodiscard]] auto reaches(std::uint32_t low, std::uint32_t high) const -> bool {
		if (low > high) { return false; }
		if (tail != no_tail && high >= tail) { return true; }
		for (auto at = low; at <= std::min(high, horizon - 1); ++at) {
			if (((near.at(at / 64) >> (at % 64U)) & 1U) != 0) { return true; }
		}
		return false;
	}
};

struct Remainders {
	std::uint32_t unit_states;
	std::vector<Remaining> remaining;
	std::uint32_t slack;

	[[nodiscard]] auto at(regex::State lexeme, regex::State unit_state) const -> Remaining const& {
		return remaining[(std::size_t{lexeme} * unit_states) + unit_state];
	}
};

struct Counting {
	Unit unit;
	std::uint32_t min;
	std::uint32_t max;
	std::uint32_t table;

	[[nodiscard]] auto feasible(Remainders const& r, regex::State lex, regex::State u, std::uint32_t units) const -> bool {
		return units <= max && r.at(lex, u).reaches(min > units ? min - units : 0, max - units);
	}
	[[nodiscard]] auto accepts(std::uint32_t units) const -> bool { return min <= units && units <= max; }
};

/** Computes exact remaining unit counts per `(lexeme_state, unit_state)`, or `nullopt` if unrepresentable past `horizon`. */
[[nodiscard]] auto remainders_of(regex::Automaton const& lexeme, regex::Automaton const& unit) -> std::optional<Remainders> {
	struct Edge { std::uint32_t to; std::uint32_t weight; };
	auto const unit_states = core::narrow<std::uint32_t>(unit.states());
	auto const pairs = lexeme.states() * unit_states;
	auto const index = [unit_states](regex::State s, regex::State u) { return core::narrow<std::uint32_t>((std::size_t{s} * unit_states) + u); };

	auto reps = std::vector<std::uint8_t>{};
	auto seen_classes = std::vector<std::pair<std::uint32_t, std::uint32_t>>{};
	for (auto byte = 0U; byte < 256U; ++byte) {
		auto const v = static_cast<std::uint8_t>(byte);
		if (auto const key = std::pair{lexeme.byte_class(v), unit.byte_class(v)}; !std::ranges::contains(seen_classes, key)) {
			seen_classes.push_back(key);
			reps.push_back(v);
		}
	}

	auto edges = std::vector<std::vector<Edge>>(pairs);
	auto into = std::vector<std::vector<Edge>>(pairs);
	auto reached = std::vector<bool>(pairs, false);
	auto pending = std::vector<std::uint32_t>{index(lexeme.start(), unit.start())};
	reached[pending.back()] = true;
	while (!pending.empty()) {
		auto const at = pending.back();
		pending.pop_back();
		auto const state = core::narrow<regex::State>(at / unit_states);
		auto const ustate = core::narrow<regex::State>(at % unit_states);
		for (auto const byte : reps) {
			auto const next = lexeme.step(state, byte);
			auto next_unit = unit.step(ustate, byte);
			if (next == regex::dead || next_unit == regex::dead) { continue; }
			auto const weight = unit.accepting(next_unit) ? 1U : 0U;
			if (weight == 1U) { next_unit = unit.start(); }
			auto const to = index(next, next_unit);
			edges[at].push_back({.to = to, .weight = weight});
			into[to].push_back({.to = at, .weight = weight});
			if (!reached[to]) { reached[to] = true; pending.push_back(to); }
		}
	}

	auto const ends = [&](std::uint32_t at) { return lexeme.accepting(core::narrow<regex::State>(at / unit_states)) && at % unit_states == unit.start(); };
	auto const shortest = [&](std::vector<std::uint32_t> dist) {
		using Entry = std::pair<std::uint32_t, std::uint32_t>;
		auto queue = std::priority_queue<Entry, std::vector<Entry>, std::greater<>>{};
		for (auto at = std::uint32_t{0}; at < pairs; ++at) {
			if (dist[at] != no_tail) { queue.emplace(dist[at], at); }
		}
		while (!queue.empty()) {
			auto const [cost, at] = queue.top();
			queue.pop();
			if (cost > dist[at]) { continue; }
			for (auto const edge : into[at]) {
				if (cost + edge.weight < dist[edge.to]) { dist[edge.to] = cost + edge.weight; queue.emplace(dist[edge.to], edge.to); }
			}
		}
		return dist;
	};

	auto end_cost = std::vector<std::uint32_t>(pairs, no_tail);
	for (auto at = std::uint32_t{0}; at < pairs; ++at) {
		if (reached[at] && ends(at)) { end_cost[at] = 0; }
	}
	auto const fewest = shortest(std::move(end_cost));

	auto loop_cost = std::vector<std::uint32_t>(pairs, no_tail);
	auto visited = std::vector<std::uint32_t>(pairs, 0);
	auto stamp = std::uint32_t{0};
	auto inside = std::vector<std::uint32_t>{};
	for (auto at = std::uint32_t{0}; at < pairs; ++at) {
		if (!reached[at] || at % unit_states != unit.start() || fewest[at] == no_tail) { continue; }
		++stamp;
		inside.assign(1, at);
		visited[at] = stamp;
		auto returns = false;
		for (auto step = std::size_t{0}; step < inside.size() && !returns; ++step) {
			for (auto const edge : edges[inside[step]]) {
				if (edge.weight == 1) { returns = returns || edge.to == at; }
				else if (visited[edge.to] != stamp) { visited[edge.to] = stamp; inside.push_back(edge.to); }
			}
		}
		if (returns) { loop_cost[at] = fewest[at]; }
	}
	auto const tails = shortest(std::move(loop_cost));

	auto near = std::vector<std::array<std::uint64_t, horizon_words>>(pairs);
	for (auto at = std::uint32_t{0}; at < pairs; ++at) {
		if (reached[at] && ends(at)) { near[at][0] = 1; }
		for (auto bit = std::min(tails[at], horizon); bit < horizon; ++bit) { near[at][bit / 64] |= std::uint64_t{1} << (bit % 64U); }
	}
	for (auto changed = true; changed;) {
		changed = false;
		for (auto at = std::uint32_t{0}; at < pairs; ++at) {
			for (auto const edge : edges[at]) {
				auto incoming = near[edge.to];
				if (edge.weight == 1) {
					auto carry = std::uint64_t{0};
					for (auto& word : incoming) { auto const next_carry = word >> 63U; word = (word << 1U) | carry; carry = next_carry; }
				}
				for (auto w = std::size_t{0}; w < horizon_words; ++w) {
					if (auto const merged = near[at][w] | incoming[w]; merged != near[at][w]) { near[at][w] = merged; changed = true; }
				}
			}
		}
	}

	// Reverse-Kahn peeling on the live subgraph: remaining nodes with outdeg > 0 are exactly those reaching a cycle.
	auto outdeg = std::vector<std::uint32_t>(pairs, 0);
	auto acyclic = std::vector<std::uint32_t>{};
	for (auto at = std::uint32_t{0}; at < pairs; ++at) {
		if (!reached[at] || fewest[at] == no_tail) { continue; }
		for (auto const edge : edges[at]) { outdeg[at] += fewest[edge.to] != no_tail ? 1U : 0U; }
		if (outdeg[at] == 0) { acyclic.push_back(at); }
	}
	while (!acyclic.empty()) {
		auto const at = acyclic.back();
		acyclic.pop_back();
		for (auto const prev : into[at]) {
			if (fewest[prev.to] != no_tail && --outdeg[prev.to] == 0) { acyclic.push_back(prev.to); }
		}
	}

	auto const reachable = core::narrow<std::uint32_t>(std::ranges::count(reached, true));
	auto out = Remainders{.unit_states = unit_states, .remaining = std::vector<Remaining>(pairs, {.near = {}, .tail = no_tail}), .slack = 0};
	for (auto at = std::uint32_t{0}; at < pairs; ++at) {
		if (!reached[at] || fewest[at] == no_tail) { continue; }
		auto const tail = tails[at];
		if (tail == no_tail ? outdeg[at] != 0 || reachable >= horizon : tail >= horizon) { return std::nullopt; }
		out.remaining[at] = {.near = near[at], .tail = tail};
		if (tail != no_tail) { out.slack = std::max(out.slack, tail); }
	}
	return out;
}

struct End { std::uint32_t rule; [[nodiscard]] constexpr auto operator==(End const&) const -> bool = default; };
using Slot = std::variant<Lexeme, Nonterminal, End>;
struct Rule { Nonterminal lhs; std::uint32_t first; std::optional<LarkRuleOrigin> lark; };
struct Free {};
struct Inside { Region region; };
struct Closing { Region region; Lexeme inner; Lexeme close; std::uint32_t close_bytes; };
using Placement = std::variant<Free, Inside, Closing>;
struct CompiledLexeme { regex::Automaton automaton; Mode mode; Placement placement; std::optional<Counting> counting; std::optional<std::uint32_t> terminal_id; };
struct GuardAutomata { regex::Automaton text; regex::Automaton closed; };

/** Checked, immutable compiled grammar: reachable productive rules, lexeme/guard DFAs, predictions, and nullability. */
export class Grammar {
public:
	[[nodiscard]] static auto compile(Builder builder, Nonterminal start) -> core::Result<Grammar, GrammarError>;

	[[nodiscard]] auto lexeme_count() const -> std::size_t { return lexemes_.size(); }
	[[nodiscard]] auto rule_count() const -> std::size_t { return rules_.size(); }
	[[nodiscard]] auto lexeme(Lexeme lex) const -> CompiledLexeme const& { return lexemes_[lex.index]; }
	[[nodiscard]] auto unit(Unit u) const -> regex::Automaton const& { return units_.at(std::to_underlying(u)).value(); }
	[[nodiscard]] auto remainders(Counting const& c) const -> Remainders const& { return remainders_[c.table]; }
	[[nodiscard]] auto guard(Region r) const -> GuardAutomata const& { return guards_[r.index]; }
	[[nodiscard]] auto closing(Lexeme lex) const -> std::optional<Lexeme> { return closings_[lex.index]; }
	[[nodiscard]] auto slot(std::uint32_t at) const -> Slot const& { return slots_[at]; }
	[[nodiscard]] auto rule(std::uint32_t idx) const -> Rule const& { return rules_[idx]; }
	[[nodiscard]] auto nullable(Nonterminal nt) const -> bool { return nullable_[nt.index] != 0; }
	[[nodiscard]] auto start() const -> Nonterminal { return start_; }
	[[nodiscard]] auto nonterminal_count() const -> std::size_t { return nullable_.size(); }
	[[nodiscard]] auto terminal_of(Nonterminal nt) const -> std::optional<std::uint32_t> { return nonterminal_terminals_[nt.index]; }
	[[nodiscard]] auto ignore_nonterminal() const -> std::optional<Nonterminal> { return ignore_nonterminal_; }
	[[nodiscard]] auto lark_meta() const -> std::optional<LarkMeta const&> { return lark_meta_ ? std::optional<LarkMeta const&>{*lark_meta_} : std::nullopt; }
	[[nodiscard]] auto predictions(Nonterminal nt) const -> std::span<std::uint32_t const> {
		auto const begin = prediction_begin_[nt.index];
		return std::span{predictions_}.subspan(begin, prediction_begin_[nt.index + 1] - begin);
	}
	[[nodiscard]] auto state_count() const -> std::size_t {
		auto total = std::size_t{0};
		for (auto const& l : lexemes_) { total += l.automaton.states(); }
		for (auto const& g : guards_) { total += g.text.states() + g.closed.states(); }
		return total;
	}

private:
	Grammar() = default;

	std::vector<CompiledLexeme> lexemes_;
	std::vector<GuardAutomata> guards_;
	std::array<std::optional<regex::Automaton>, 2> units_;
	std::vector<Remainders> remainders_;
	std::vector<std::optional<Lexeme>> closings_;
	std::vector<Slot> slots_;
	std::vector<Rule> rules_;
	std::vector<std::uint32_t> predictions_;
	std::vector<std::uint32_t> prediction_begin_;
	std::vector<std::uint8_t> nullable_;
	std::vector<std::optional<std::uint32_t>> nonterminal_terminals_;
	std::optional<Nonterminal> ignore_nonterminal_;
	std::optional<LarkMeta> lark_meta_;
	Nonterminal start_{};
};

struct Requirement { Nonterminal lhs; std::vector<Nonterminal> needs; };

[[nodiscard]] auto least_fixed_point(std::size_t nonterminals, std::span<Requirement const> rules) -> std::vector<bool> {
	auto holds = std::vector<bool>(nonterminals, false);
	auto unmet = std::vector<std::size_t>(rules.size());
	auto users = std::vector<std::vector<std::size_t>>(nonterminals);
	auto ready = std::vector<std::size_t>{};
	for (auto const [index, r] : std::views::enumerate(rules)) {
		auto const at = core::narrow<std::size_t>(index);
		unmet[at] = r.needs.size();
		for (auto const need : r.needs) { users[need.index].push_back(at); }
		if (r.needs.empty()) { ready.push_back(at); }
	}
	while (!ready.empty()) {
		auto const lhs = rules[ready.back()].lhs;
		ready.pop_back();
		if (holds[lhs.index]) { continue; }
		holds[lhs.index] = true;
		for (auto const user : users[lhs.index]) {
			if (--unmet[user] == 0) { ready.push_back(user); }
		}
	}
	return holds;
}

struct U64Hash { [[nodiscard]] constexpr auto operator()(std::uint64_t k) const -> std::size_t { return static_cast<std::size_t>(core::splitmix64(k)); } };

auto Grammar::compile(Builder builder, Nonterminal start) -> core::Result<Grammar, GrammarError> {
	if (auto const refused = builder.refused()) { return refuse(*refused, ""); }
	auto const bounds = builder.bounds();
	auto const all_rules = builder.rule_specs();
	auto& store = builder.store();
	auto out = Grammar{};
	auto states = std::size_t{0};
	auto const budget = [&] { return std::min(bounds.lexeme_states, bounds.states - std::min(states, bounds.states)); };
	auto const build_dfa = [&](regex::Expr expr) -> Result<regex::Automaton> {
		auto built = regex::Automaton::build(store, expr, budget());
		if (!built) { return refuse(Refusal::AutomatonTooLarge, ""); }
		states += built->states();
		return std::move(*built);
	};

	auto automata = std::vector<std::optional<regex::Automaton>>{};
	auto countings = std::vector<std::optional<Counting>>{};
	auto lexeme_live = std::vector<bool>{};
	auto tables = core::FlatMap<std::uint64_t, std::optional<std::uint32_t>, U64Hash>{};
	for (auto const& spec : builder.lexeme_specs()) {
		auto automaton = build_dfa(spec.expr);
		if (!automaton) { return std::unexpected(automaton.error()); }
		auto counting = std::optional<Counting>{};
		if (spec.count) {
			auto& unit = out.units_.at(std::to_underlying(spec.count->unit));
			if (!unit) {
				auto built_unit = regex::Automaton::build(store, unit_language(store, spec.count->unit), budget());
				if (!built_unit) { return refuse(Refusal::AutomatonTooLarge, ""); }
				unit = std::move(*built_unit);
			}
			auto const key = (std::uint64_t{spec.expr.id} << 8U) | std::to_underlying(spec.count->unit);
			auto table_id = tables.find(key);
			if (!table_id) {
				auto table = remainders_of(*automaton, *unit);
				auto const slot = table ? std::optional{core::narrow<std::uint32_t>(out.remainders_.size())} : std::nullopt;
				if (table) { out.remainders_.push_back(std::move(*table)); }
				tables.insert_or_assign(key, slot);
				table_id = tables.find(key);
			}
			if (table_id && *table_id) {
				counting = {.unit = spec.count->unit, .min = spec.count->min, .max = spec.count->max, .table = **table_id};
			} else {
				states -= automaton->states();
				automaton = build_dfa(spec.count->fallback);
				if (!automaton) { return std::unexpected(automaton.error()); }
			}
		}
		auto const live = counting ? counting->feasible(out.remainders_[counting->table], automaton->start(), out.unit(counting->unit).start(), 0)
		                           : automaton->start() != regex::dead;
		lexeme_live.push_back(live);
		automata.emplace_back(std::move(*automaton));
		countings.push_back(counting);
	}

	auto prod_reqs = std::vector<Requirement>{};
	for (auto const& r : all_rules) {
		auto req = Requirement{.lhs = r.lhs, .needs = {}};
		auto ok = true;
		for (auto const& sym : r.rhs) {
			if (auto const l = core::alternative<Lexeme>(sym)) {
				if (!lexeme_live[l->index]) { ok = false; break; }
			} else {
				req.needs.push_back(std::get<Nonterminal>(sym));
			}
		}
		if (ok) { prod_reqs.push_back(std::move(req)); }
	}
	auto const derives = least_fixed_point(builder.nonterminal_count(), prod_reqs);
	if (!derives[start.index]) { return refuse(Refusal::Empty, ""); }

	auto by_lhs = std::vector<std::vector<std::size_t>>(builder.nonterminal_count());
	for (auto const [index, r] : std::views::enumerate(all_rules)) {
		if (std::ranges::all_of(r.rhs, [&](Symbol const& s) {
			    return core::match(s, [&](Lexeme l) { return bool{lexeme_live[l.index]}; }, [&](Nonterminal nt) { return bool{derives[nt.index]}; });
		    })) {
			by_lhs[r.lhs.index].push_back(core::narrow<std::size_t>(index));
		}
	}

	auto nt_map = std::vector<std::optional<std::uint32_t>>(builder.nonterminal_count());
	auto lex_map = std::vector<std::optional<std::uint32_t>>(builder.lexeme_specs().size());
	auto order = std::vector<Nonterminal>{start};
	auto used_lexemes = std::vector<Lexeme>{};
	nt_map[start.index] = 0;
	for (auto at = std::size_t{0}; at < order.size(); ++at) {
		for (auto const rule_index : by_lhs[order[at].index]) {
			for (auto const& sym : all_rules[rule_index].rhs) {
				core::match(
				    sym,
				    [&](Nonterminal nt) { if (!nt_map[nt.index]) { nt_map[nt.index] = core::narrow<std::uint32_t>(order.size()); order.push_back(nt); } },
				    [&](Lexeme l) { if (!lex_map[l.index]) { lex_map[l.index] = core::narrow<std::uint32_t>(used_lexemes.size()); used_lexemes.push_back(l); } });
			}
		}
	}

	auto const regions = builder.region_specs();
	for (auto const lex : used_lexemes) {
		auto const& spec = builder.lexeme_specs()[lex.index];
		out.lexemes_.push_back({.automaton = std::move(automata[lex.index]).value(), .mode = spec.mode,
		                        .placement = spec.region ? Placement{Inside{.region = *spec.region}} : Placement{Free{}},
		                        .counting = countings[lex.index], .terminal_id = spec.terminal_id});
	}
	out.closings_.assign(out.lexemes_.size(), std::nullopt);
	for (auto const [number, lex] : std::views::enumerate(used_lexemes)) {
		auto const& spec = builder.lexeme_specs()[lex.index];
		if (!spec.region) { continue; }
		auto const& region = regions[spec.region->index];
		auto const close = lex_map[region.close.index];
		if (!close) { continue; }
		auto joined = build_dfa(store.concat(spec.expr, region.closing));
		if (!joined) { return std::unexpected(joined.error()); }
		auto const inner = Lexeme{.index = core::narrow<std::uint32_t>(number)};
		out.closings_[inner.index] = Lexeme{.index = core::narrow<std::uint32_t>(out.lexemes_.size())};
		out.lexemes_.push_back({.automaton = std::move(*joined), .mode = Mode::Lazy,
		                        .placement = Closing{.region = *spec.region, .inner = inner, .close = {.index = *close}, .close_bytes = region.close_bytes},
		                        .counting = std::nullopt, .terminal_id = std::nullopt});
	}
	out.closings_.resize(out.lexemes_.size(), std::nullopt);

	for (auto const& region : regions) {
		auto const text = avoiding(store, region.forbidden);
		auto guard = build_dfa(text);
		auto closed = guard ? build_dfa(store.concat(text, region.closing)) : std::unexpected(guard.error());
		if (!closed) { return std::unexpected(closed.error()); }
		out.guards_.push_back({.text = std::move(*guard), .closed = std::move(*closed)});
	}
	if (store.full()) { return refuse(Refusal::GrammarTooLarge, ""); }

	auto const remap = [&](Symbol const& sym) -> Slot {
		return core::match(sym, [&](Nonterminal nt) -> Slot { return Nonterminal{.index = *nt_map[nt.index]}; },
		                   [&](Lexeme l) -> Slot { return Lexeme{.index = *lex_map[l.index]}; });
	};
	auto per_nt = std::vector<std::vector<std::uint32_t>>(order.size());
	out.nonterminal_terminals_.reserve(order.size());
	auto const builder_nt_terminals = builder.nonterminal_terminals();
	for (auto const [number, old] : std::views::enumerate(order)) {
		out.nonterminal_terminals_.push_back(builder_nt_terminals[old.index]);
		for (auto const rule_index : by_lhs[old.index]) {
			auto const rule_number = core::narrow<std::uint32_t>(out.rules_.size());
			auto const first = core::narrow<std::uint32_t>(out.slots_.size());
			out.rules_.push_back({.lhs = {.index = core::narrow<std::uint32_t>(number)}, .first = first, .lark = all_rules[rule_index].lark});
			std::ranges::transform(all_rules[rule_index].rhs, std::back_inserter(out.slots_), remap);
			out.slots_.emplace_back(End{.rule = rule_number});
			per_nt[core::narrow<std::size_t>(number)].push_back(first);
		}
	}
	if (auto const ignore_nt = builder.ignore_nonterminal()) {
		if (auto const mapped = nt_map[ignore_nt->index]) { out.ignore_nonterminal_ = Nonterminal{.index = *mapped}; }
	}
	out.lark_meta_ = builder.take_lark_meta();
	out.prediction_begin_.push_back(0);
	for (auto const& firsts : per_nt) {
		std::ranges::copy(firsts, std::back_inserter(out.predictions_));
		out.prediction_begin_.push_back(core::narrow<std::uint32_t>(out.predictions_.size()));
	}

	auto empties = std::vector<Requirement>{};
	for (auto const& r : out.rules_) {
		auto req = Requirement{.lhs = r.lhs, .needs = {}};
		auto ok = true;
		for (auto at = r.first; !std::holds_alternative<End>(out.slots_[at]); ++at) {
			if (auto const nt = core::alternative<Nonterminal>(out.slots_[at])) { req.needs.push_back(*nt); }
			else { ok = false; }
		}
		if (ok) { empties.push_back(std::move(req)); }
	}
	auto const nullable = least_fixed_point(order.size(), empties);
	out.nullable_.assign(nullable.begin(), nullable.end());
	out.start_ = {.index = 0};
	return out;
}

}
