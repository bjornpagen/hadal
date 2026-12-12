// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:builder;

import std;
import engine.core;
import engine.regex;
import :error;

namespace engine::grammar {

export enum class Mode : std::uint8_t { Greedy, Lazy };

export struct Lexeme {
	std::uint32_t index;
	[[nodiscard]] constexpr auto operator==(Lexeme const&) const -> bool = default;
	[[nodiscard]] constexpr auto operator<=>(Lexeme const&) const -> auto = default;
};

export struct Nonterminal {
	std::uint32_t index;
	[[nodiscard]] constexpr auto operator==(Nonterminal const&) const -> bool = default;
	[[nodiscard]] constexpr auto operator<=>(Nonterminal const&) const -> auto = default;
};

export using Symbol = std::variant<Lexeme, Nonterminal>;

/** A span of text guarded against forbidden markers across all lexemes inside it. */
export struct Region {
	std::uint32_t index;
	[[nodiscard]] constexpr auto operator==(Region const&) const -> bool = default;
	[[nodiscard]] constexpr auto operator<=>(Region const&) const -> auto = default;
};

export enum class Unit : std::uint8_t { Character, JsonCharacter };

/** Length bound carried beside the lexer state; `fallback` encodes the bound inside the DFA when needed. */
export struct Count {
	Unit unit;
	std::uint32_t min;
	std::uint32_t max;
	regex::Expr fallback;
	[[nodiscard]] constexpr auto operator==(Count const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto widened(std::uint32_t bound, std::uint32_t extra) -> std::uint32_t {
	return bound == regex::unbounded ? bound : bound + extra;
}

export struct LarkRuleOrigin {
	std::uint32_t rule_id;
	std::uint32_t branch_idx;
	[[nodiscard]] constexpr auto operator==(LarkRuleOrigin const&) const -> bool = default;
};

export struct LarkRuleMeta {
	std::string name;
	std::uint32_t branches;
	[[nodiscard]] auto operator==(LarkRuleMeta const&) const -> bool = default;
};

export struct LarkMeta {
	std::vector<LarkRuleMeta> rules;
	std::vector<std::string> terminals;
	[[nodiscard]] auto operator==(LarkMeta const&) const -> bool = default;
};

/** Prefix-free language of one counted unit, so a unit ends exactly when its DFA first accepts. */
[[nodiscard]] auto unit_language(regex::Store& store, Unit unit) -> regex::Expr {
	if (unit == Unit::Character) {
		return regex::any_character(store);
	}
	auto const parsed = regex::parse(store, R"([^\\]|\\[^u]|\\u[0-9A-Fa-f]{4})", regex::Matching::Whole);
	return parsed ? *parsed : regex::nothing;
}

struct LexemeSpec {
	regex::Expr expr{};
	Mode mode = Mode::Greedy;
	std::optional<Region> region;
	std::optional<Count> count;
	std::optional<std::uint32_t> terminal_id;
	[[nodiscard]] constexpr auto operator==(LexemeSpec const&) const -> bool = default;
};

struct LexemeSpecHash {
	[[nodiscard]] auto operator()(LexemeSpec const& s) const -> std::size_t {
		auto h = core::splitmix64((std::uint64_t{s.expr.id} << 8U) | std::to_underlying(s.mode));
		if (s.region) { h = core::splitmix64(h ^ (std::uint64_t{s.region->index} + 0x9e37'79b9ULL)); }
		if (s.count) {
			h = core::splitmix64(h ^ ((std::uint64_t{s.count->min} << 32U) | s.count->max));
			h = core::splitmix64(h ^ ((std::uint64_t{s.count->fallback.id} << 8U) | std::to_underlying(s.count->unit)));
		}
		if (s.terminal_id) { h = core::splitmix64(h ^ (std::uint64_t{*s.terminal_id} + 0x517c'c1b7ULL)); }
		return static_cast<std::size_t>(h);
	}
};

struct RegionSpec { regex::Expr forbidden; regex::Expr closing; Lexeme close; std::uint32_t close_bytes; };
struct RuleSpec { Nonterminal lhs; std::vector<Symbol> rhs; std::optional<LarkRuleOrigin> lark; };
struct StringHash { [[nodiscard]] auto operator()(std::string const& s) const -> std::size_t { return std::hash<std::string_view>{}(s); } };

/** Collects lexemes, nonterminals, rules, and guarded regions under `Bounds`, recording the first overflow refusal. */
export class Builder {
public:
	explicit Builder(Bounds const& bounds) : bounds_{bounds}, store_{bounds.expr_nodes} {}

	[[nodiscard]] auto store() -> regex::Store& { return store_; }
	[[nodiscard]] auto bounds() const -> Bounds const& { return bounds_; }
	[[nodiscard]] auto lexeme_specs() const -> std::span<LexemeSpec const> { return lexemes_; }
	[[nodiscard]] auto rule_specs() const -> std::span<RuleSpec const> { return rules_; }
	[[nodiscard]] auto nonterminal_count() const -> std::size_t { return nonterminals_; }
	[[nodiscard]] auto region_close(Region region) const -> Symbol { return regions_[region.index].close; }
	[[nodiscard]] auto region_specs() const -> std::span<RegionSpec const> { return regions_; }
	[[nodiscard]] auto nonterminal_terminals() const -> std::span<std::optional<std::uint32_t> const> { return nonterminal_terminals_; }
	[[nodiscard]] auto ignore_nonterminal() const -> std::optional<Nonterminal> { return ignore_nonterminal_; }
	[[nodiscard]] auto take_lark_meta() -> std::optional<LarkMeta> { return std::move(lark_meta_); }
	[[nodiscard]] auto refused() const -> std::optional<Refusal> { return store_.full() ? std::optional{Refusal::GrammarTooLarge} : refused_; }

	auto set_ignore_nonterminal(Nonterminal nonterminal) -> void { ignore_nonterminal_ = nonterminal; }
	auto set_lark_meta(LarkMeta meta) -> void { lark_meta_ = std::move(meta); }
	auto tag_nonterminal_terminal(Nonterminal nonterminal, std::uint32_t terminal_id) -> void { nonterminal_terminals_[nonterminal.index] = terminal_id; }

	template<class Make>
	[[nodiscard]] auto memo(std::string const& name, Make make) -> regex::Expr {
		if (auto const found = memo_.find(name)) { return *found; }
		auto const made = make();
		memo_.insert_or_assign(name, made);
		return made;
	}

	[[nodiscard]] auto nonterminal() -> Nonterminal {
		nonterminal_terminals_.emplace_back();
		return {.index = core::narrow<std::uint32_t>(nonterminals_++)};
	}

	auto rule(Nonterminal lhs, std::vector<Symbol> rhs) -> void { add_rule(lhs, std::move(rhs), std::nullopt); }
	auto tagged_rule(Nonterminal lhs, std::vector<Symbol> rhs, LarkRuleOrigin origin) -> void { add_rule(lhs, std::move(rhs), origin); }
	[[nodiscard]] auto lexeme(regex::Expr expr, Mode mode, std::optional<Region> region) -> Symbol { return make_lexeme(expr, mode, region, std::nullopt); }
	[[nodiscard]] auto tagged_lexeme(regex::Expr expr, Mode mode, std::optional<Region> region, std::uint32_t tid) -> Symbol { return make_lexeme(expr, mode, region, tid); }
	[[nodiscard]] auto literal(std::string_view text) -> Symbol { return lexeme(store_.literal(text), Mode::Greedy, std::nullopt); }

	[[nodiscard]] auto counted(regex::Expr expr, Mode mode, Count count) -> Symbol {
		core::invariant(!store_.nullable(expr) && count.min <= count.max);
		return raw_lexeme({.expr = expr, .mode = mode, .region = std::nullopt, .count = count, .terminal_id = std::nullopt});
	}

	[[nodiscard]] auto region(regex::Expr forbidden, std::string_view closing) -> Region {
		auto const out = Region{.index = core::narrow<std::uint32_t>(regions_.size())};
		auto const closing_expr = store_.literal(closing);
		auto const close = raw_lexeme({.expr = closing_expr, .mode = Mode::Greedy, .region = std::nullopt, .count = std::nullopt, .terminal_id = std::nullopt});
		regions_.push_back({.forbidden = forbidden, .closing = closing_expr, .close = std::get<Lexeme>(close), .close_bytes = core::narrow<std::uint32_t>(closing.size())});
		return out;
	}

	[[nodiscard]] auto optional(Symbol symbol) -> Nonterminal { auto const out = nonterminal(); rule(out, {}); rule(out, {symbol}); return out; }
	/** Left-recursive `symbol*` keeps Earley items constant per position. */
	[[nodiscard]] auto star(Symbol symbol) -> Nonterminal { auto const out = nonterminal(); rule(out, {}); rule(out, {out, symbol}); return out; }
	[[nodiscard]] auto plus(Symbol symbol) -> Nonterminal { auto const out = nonterminal(); rule(out, {symbol}); rule(out, {out, symbol}); return out; }

	[[nodiscard]] auto separated(Symbol item, std::optional<Symbol> separator, std::uint32_t min, std::uint32_t max) -> Nonterminal {
		core::invariant(min <= max && max > 0);
		auto const open = max == regex::unbounded;
		auto const plain = open && !separator && min <= 1;
		// Each position has an item rule and each optional position adds epsilon. An open tail repeats on the left.
		auto const positions = open ? std::max(std::size_t{min}, 1UZ) : std::size_t{max};
		auto const nodes = positions + (open && !plain ? 1UZ : 0UZ);
		auto const rules = plain ? 2UZ : nodes + (nodes - min);
		auto const links = (nodes - 1) * (separator ? 2UZ : 1UZ);
		auto const terms = plain ? 2UZ + min : nodes + links + (open ? 1UZ : 0UZ);
		if (refused() || rules > bounds_.rules - rules_.size() || nonterminals_ > bounds_.rules - nodes ||
		    rules + terms > bounds_.symbols - symbols_) {
			overflow(Refusal::GrammarTooLarge);
			return nonterminal();
		}
		if (plain) { return min == 0 ? star(item) : plus(item); }
		auto rest = std::optional<Nonterminal>{};
		for (auto position = nodes; position > 0; --position) {
			auto const out = nonterminal();
			if (position > min) { rule(out, {}); }
			auto rhs = std::vector<Symbol>{};
			if (open && !rest) { rhs.emplace_back(out); }
			if (separator && position > 1) { rhs.push_back(*separator); }
			rhs.push_back(item);
			if (rest) { rhs.emplace_back(*rest); }
			rule(out, std::move(rhs));
			rest = out;
		}
		return rest.value();
	}

private:
	auto add_rule(Nonterminal lhs, std::vector<Symbol> rhs, std::optional<LarkRuleOrigin> lark) -> void {
		symbols_ += rhs.size() + 1;
		if (rules_.size() >= bounds_.rules || symbols_ > bounds_.symbols) { overflow(Refusal::GrammarTooLarge); return; }
		rules_.push_back({.lhs = lhs, .rhs = std::move(rhs), .lark = lark});
	}

	[[nodiscard]] auto make_lexeme(regex::Expr expr, Mode mode, std::optional<Region> region, std::optional<std::uint32_t> tid) -> Symbol {
		if (expr == regex::nothing) { return nonterminal(); }
		if (!store_.nullable(expr)) { return raw_lexeme({.expr = expr, .mode = mode, .region = region, .count = std::nullopt, .terminal_id = tid}); }
		auto const nonempty = store_.both(expr, store_.concat(store_.bytes(regex::ByteSet::range(0, 255)), regex::everything));
		auto const out = nonterminal();
		if (tid) { tag_nonterminal_terminal(out, *tid); }
		rule(out, {});
		if (nonempty != regex::nothing) {
			rule(out, {raw_lexeme({.expr = nonempty, .mode = mode, .region = region, .count = std::nullopt, .terminal_id = std::nullopt})});
		}
		return out;
	}

	[[nodiscard]] auto raw_lexeme(LexemeSpec spec) -> Symbol {
		if (auto const found = lexeme_index_.find(spec)) { return Lexeme{.index = *found}; }
		if (lexemes_.size() >= bounds_.lexemes) { overflow(Refusal::GrammarTooLarge); return Lexeme{.index = 0}; }
		auto const index = core::narrow<std::uint32_t>(lexemes_.size());
		lexemes_.push_back(spec);
		lexeme_index_.insert_or_assign(spec, index);
		return Lexeme{.index = index};
	}

	auto overflow(Refusal refusal) -> void { if (!refused_) { refused_ = refusal; } }

	Bounds bounds_;
	regex::Store store_;
	std::vector<LexemeSpec> lexemes_;
	core::FlatMap<LexemeSpec, std::uint32_t, LexemeSpecHash> lexeme_index_;
	std::vector<RuleSpec> rules_;
	std::vector<RegionSpec> regions_;
	std::vector<std::optional<std::uint32_t>> nonterminal_terminals_;
	std::optional<Nonterminal> ignore_nonterminal_;
	std::optional<LarkMeta> lark_meta_;
	core::FlatMap<std::string, regex::Expr, StringHash> memo_;
	std::size_t nonterminals_ = 0;
	std::size_t symbols_ = 0;
	std::optional<Refusal> refused_;
};

}
