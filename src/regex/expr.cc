// SPDX-License-Identifier: AGPL-3.0-only
export module engine.regex:expr;

import std;
import engine.core;

namespace engine::regex {

/** A set of bytes, one bit per value. */
export struct ByteSet {
	std::array<std::uint64_t, 4> words;

	[[nodiscard]] static constexpr auto none() -> ByteSet {
		return {.words = {}};
	}

	[[nodiscard]] static constexpr auto range(std::uint8_t low, std::uint8_t high) -> ByteSet {
		auto set = none();
		for (auto byte = unsigned{low}; byte <= high; ++byte) {
			set.add(static_cast<std::uint8_t>(byte));
		}
		return set;
	}

	constexpr auto add(std::uint8_t byte) -> void {
		words.at(byte / 64U) |= std::uint64_t{1} << (byte % 64U);
	}

	[[nodiscard]] constexpr auto contains(std::uint8_t byte) const -> bool {
		return ((words.at(byte / 64U) >> (byte % 64U)) & 1U) != 0;
	}

	[[nodiscard]] constexpr auto empty() const -> bool {
		return words == none().words;
	}

	[[nodiscard]] constexpr auto united(ByteSet const& other) const -> ByteSet {
		return {.words = {words[0] | other.words[0], words[1] | other.words[1], words[2] | other.words[2], words[3] | other.words[3]}};
	}

	[[nodiscard]] constexpr auto intersected(ByteSet const& other) const -> ByteSet {
		return {.words = {words[0] & other.words[0], words[1] & other.words[1], words[2] & other.words[2], words[3] & other.words[3]}};
	}

	[[nodiscard]] constexpr auto operator==(ByteSet const&) const -> bool = default;
};

/** A regular expression over bytes, hash-consed in its `Store`: equal ids are equal expressions. */
export struct Expr {
	std::uint32_t id;

	[[nodiscard]] constexpr auto operator==(Expr const&) const -> bool = default;
	[[nodiscard]] constexpr auto operator<=>(Expr const&) const = default;
};

export inline constexpr auto nothing = Expr{.id = 0};
export inline constexpr auto empty = Expr{.id = 1};
export inline constexpr auto everything = Expr{.id = 2};
export inline constexpr auto unbounded = std::numeric_limits<std::uint32_t>::max();

enum class Atom : std::uint8_t { Nothing, Empty };
enum class Connective : std::uint8_t { Or, And };

/** A sequence, kept right-nested: the head is never itself a sequence. */
struct Concat {
	Expr head;
	Expr tail;
	[[nodiscard]] constexpr auto operator==(Concat const&) const -> bool = default;
};
/** A union or intersection of at least two expressions, sorted and distinct; byte sets merged into one. */
template<Connective Op>
struct List {
	std::vector<Expr> parts;
	[[nodiscard]] auto operator==(List const&) const -> bool = default;
};
using Or = List<Connective::Or>;
using And = List<Connective::And>;
struct Not {
	Expr negated;
	[[nodiscard]] constexpr auto operator==(Not const&) const -> bool = default;
};
/** `body{min,max}`, max `unbounded` for none; never the trivial forms `{1,1}` or `{0,0}`. */
struct Repeat {
	Expr body;
	std::uint32_t min;
	std::uint32_t max;
	[[nodiscard]] constexpr auto operator==(Repeat const&) const -> bool = default;
};

using Node = std::variant<Atom, ByteSet, Concat, Or, And, Not, Repeat>;

[[nodiscard]] constexpr auto fnv(std::uint64_t state, std::uint64_t word) -> std::uint64_t {
	return (state ^ word) * 0x100'0000'01b3ULL;
}

struct U64Hash {
	[[nodiscard]] constexpr auto operator()(std::uint64_t key) const -> std::size_t {
		return static_cast<std::size_t>(core::splitmix64(key));
	}
};

struct NodeHash {
	[[nodiscard]] auto operator()(Node const& node) const -> std::size_t {
		auto const base = fnv(0xcbf2'9ce4'8422'2325ULL, node.index());
		auto const mixed = core::match(
		    node,
		    [base](Atom atom) { return fnv(base, std::to_underlying(atom)); },
		    [base](ByteSet const& set) { return std::ranges::fold_left(set.words, base, fnv); },
		    [base](Concat const& held) { return fnv(fnv(base, held.head.id), held.tail.id); },
		    [base]<Connective Op>(List<Op> const& held) {
			    return std::ranges::fold_left(held.parts, base, [](std::uint64_t acc, Expr part) { return fnv(acc, part.id); });
		    },
		    [base](Not const& held) { return fnv(base, held.negated.id); },
		    [base](Repeat const& held) { return fnv(fnv(fnv(base, held.body.id), held.min), held.max); });
		return static_cast<std::size_t>(core::splitmix64(mixed));
	}
};

/**
 * Hash-consed regular expressions in normal form (flattened, sorted, distinct unions/intersections, right-nested
 * sequences), ensuring finitely many derivatives. Past `limit` nodes every constructor returns `nothing` and `full()`
 * turns true so callers check the bound once at their boundary.
 */
export class Store {
public:
	explicit Store(std::size_t limit) : limit_{limit} {
		index_.reserve(64);
		derivatives_.reserve(256);
		std::ignore = intern(Atom::Nothing);
		std::ignore = intern(Atom::Empty);
		std::ignore = intern(Not{.negated = nothing});
	}

	[[nodiscard]] auto full() const -> bool {
		return full_;
	}

	[[nodiscard]] auto size() const -> std::size_t {
		return nodes_.size();
	}

	[[nodiscard]] auto bytes(ByteSet const& set) -> Expr {
		return set.empty() ? nothing : intern(set);
	}

	[[nodiscard]] auto byte(std::uint8_t value) -> Expr {
		return bytes(ByteSet::range(value, value));
	}

	[[nodiscard]] auto literal(std::string_view text) -> Expr {
		return std::ranges::fold_left(text | std::views::reverse, empty,
		                              [this](Expr tail, char letter) { return concat(byte(std::bit_cast<std::uint8_t>(letter)), tail); });
	}

	[[nodiscard]] auto concat(Expr head, Expr tail) -> Expr {
		if (head == nothing || tail == nothing) {
			return nothing;
		}
		if (head == empty || tail == empty) {
			return head == empty ? tail : head;
		}
		if (auto const seq = core::alternative<Concat>(std::as_const(nodes_[head.id]))) {
			return concat(seq->head, concat(seq->tail, tail));
		}
		return intern(Concat{.head = head, .tail = tail});
	}

	[[nodiscard]] auto sequence(std::span<Expr const> parts) -> Expr {
		return std::ranges::fold_left(parts | std::views::reverse, empty, [this](Expr tail, Expr head) { return concat(head, tail); });
	}

	[[nodiscard]] auto either(Expr first, Expr second) -> Expr {
		return any_of(std::array{first, second});
	}

	[[nodiscard]] auto any_of(std::span<Expr const> choices) -> Expr {
		return combine<Connective::Or>(choices);
	}

	[[nodiscard]] auto both(Expr first, Expr second) -> Expr {
		return all_of(std::array{first, second});
	}

	[[nodiscard]] auto all_of(std::span<Expr const> conjuncts) -> Expr {
		return combine<Connective::And>(conjuncts);
	}

	[[nodiscard]] auto complement(Expr negated) -> Expr {
		if (auto const inner = core::alternative<Not>(std::as_const(nodes_[negated.id]))) {
			return inner->negated;
		}
		return intern(Not{.negated = negated});
	}

	/** `body{min,max}`; max is `unbounded` for none. */
	[[nodiscard]] auto repeat(Expr body, std::uint32_t min, std::uint32_t max) -> Expr {
		core::invariant(min <= max);
		if (max == 0 || body == empty || (body == nothing && min == 0)) {
			return empty;
		}
		if (body == nothing || (min == 1 && max == 1)) {
			return body;
		}
		return intern(Repeat{.body = body, .min = min, .max = max});
	}

	[[nodiscard]] auto optional(Expr body) -> Expr {
		return either(empty, body);
	}

	/** The bytes of an expression that is one literal string (a chain of single bytes), if it is one. */
	[[nodiscard]] auto literal_text(Expr expr) const -> std::optional<std::string> {
		auto out = std::string{};
		while (expr != empty) {
			auto const seq = core::alternative<Concat>(nodes_[expr.id]);
			auto const head = core::alternative<ByteSet>(nodes_[(seq ? seq->head : expr).id]);
			if (!head) {
				return std::nullopt;
			}
			auto found = std::optional<std::uint8_t>{};
			for (auto word = std::size_t{0}; word < 4; ++word) {
				if (auto const bits = head->words.at(word); bits != 0) {
					if (found || std::popcount(bits) != 1) {
						return std::nullopt;
					}
					found = static_cast<std::uint8_t>((word * 64U) + static_cast<std::size_t>(std::countr_zero(bits)));
				}
			}
			out.push_back(std::bit_cast<char>(found.value()));
			expr = seq ? seq->tail : empty;
		}
		return out;
	}

	[[nodiscard]] auto nullable(Expr expr) const -> bool {
		return nullable_[expr.id] != 0;
	}

	/** The words that follow `byte` in the language: `{ w | byte w in L(expr) }`. */
	[[nodiscard]] auto derivative(Expr expr, std::uint8_t byte) -> Expr {
		auto const key = (std::uint64_t{expr.id} << 8U) | byte;
		if (auto const found = derivatives_.find(key)) {
			return *found;
		}
		// A reference stays valid while the recursion below interns new nodes: the deque never moves what it holds.
		auto const& node = nodes_[expr.id];
		auto const out = core::match(
		    node,
		    [byte](ByteSet const& set) -> Expr { return set.contains(byte) ? empty : nothing; },
		    [this, byte](Concat const& held) -> Expr {
			    auto const first = concat(derivative(held.head, byte), held.tail);
			    return nullable(held.head) ? either(first, derivative(held.tail, byte)) : first;
		    },
		    [this, byte]<Connective Op>(List<Op> const& held) -> Expr {
			    auto parts = std::vector<Expr>(held.parts.size());
			    std::ranges::transform(held.parts, parts.begin(), [this, byte](Expr part) { return derivative(part, byte); });
			    return combine<Op>(parts);
		    },
		    [this, byte](Not const& held) -> Expr { return complement(derivative(held.negated, byte)); },
		    [this, byte](Repeat const& held) -> Expr {
			    auto const rest = repeat(held.body, held.min == 0 ? 0 : held.min - 1, held.max == unbounded ? unbounded : held.max - 1);
			    return concat(derivative(held.body, byte), rest);
		    },
		    [](Atom) -> Expr { return nothing; });
		derivatives_.insert_or_assign(key, out);
		return out;
	}

	/** The partition of `[0, 255]` that `roots` cannot distinguish; class numbers are dense from 0. */
	[[nodiscard]] auto byte_classes(std::span<Expr const> roots) const -> std::array<std::uint8_t, 256> {
		constexpr auto unassigned = std::numeric_limits<std::uint16_t>::max();
		auto classes = std::array<std::uint8_t, 256>{};
		// A sparse map, not a bitmap over the store: a grammar's store is large and each lexeme reaches little of it.
		auto seen = core::FlatMap<std::uint32_t, std::uint8_t, U64Hash>{};
		auto pending = std::vector<Expr>{roots.begin(), roots.end()};
		while (!pending.empty()) {
			auto const expr = pending.back();
			pending.pop_back();
			if (!seen.try_emplace(expr.id, std::uint8_t{1}).second) {
				continue;
			}
			core::match(
			    nodes_[expr.id],
			    [&](ByteSet const& set) {
				    auto renumbered = std::array<std::uint16_t, 512>{};
				    renumbered.fill(unassigned);
				    auto next = std::uint16_t{0};
				    for (auto byte = 0U; byte < 256U; ++byte) {
					    auto const key = (std::size_t{classes.at(byte)} * 2) + (set.contains(static_cast<std::uint8_t>(byte)) ? 1U : 0U);
					    if (renumbered.at(key) == unassigned) {
						    renumbered.at(key) = next++;
					    }
					    classes.at(byte) = core::narrow<std::uint8_t>(renumbered.at(key));
				    }
			    },
			    [&](Concat const& held) {
				    pending.push_back(held.head);
				    pending.push_back(held.tail);
			    },
			    [&]<Connective Op>(List<Op> const& held) { std::ranges::copy(held.parts, std::back_inserter(pending)); },
			    [&](Not const& held) { pending.push_back(held.negated); },
			    [&](Repeat const& held) { pending.push_back(held.body); },
			    [](Atom) {});
		}
		return classes;
	}

private:
	template<Connective Op>
	[[nodiscard]] auto combine(std::span<Expr const> items) -> Expr {
		constexpr auto is_or = Op == Connective::Or;
		constexpr auto absorbing = is_or ? everything : nothing;
		constexpr auto identity = is_or ? nothing : everything;
		auto flat = std::vector<Expr>{};
		auto merged = std::optional<ByteSet>{};
		auto const push = [&](Expr item) {
			if (auto const set = core::alternative<ByteSet>(std::as_const(nodes_[item.id]))) {
				merged = !merged ? *set : (is_or ? merged->united(*set) : merged->intersected(*set));
			} else {
				flat.push_back(item);
			}
		};
		for (auto const item : items) {
			if (item == absorbing) {
				return absorbing;
			}
			if (item == identity) {
				continue;
			}
			if (auto const nested = core::alternative<List<Op>>(std::as_const(nodes_[item.id]))) {
				std::ranges::for_each(nested->parts, push);
			} else {
				push(item);
			}
		}
		if (merged) {
			auto const combined = bytes(*merged);
			if (combined == nothing) {
				return nothing;
			}
			flat.push_back(combined);
		}
		std::ranges::sort(flat);
		flat.erase(std::ranges::unique(flat).begin(), flat.end());
		if (flat.size() <= 1) {
			return flat.empty() ? identity : flat.front();
		}
		// An intersection containing the empty string either accepts only the empty string or nothing at all.
		if constexpr (!is_or) {
			if (std::ranges::contains(flat, empty)) {
				return std::ranges::all_of(flat, [this](Expr part) { return nullable(part); }) ? empty : nothing;
			}
		}
		return intern(List<Op>{.parts = std::move(flat)});
	}

	[[nodiscard]] auto intern(Node node) -> Expr {
		if (auto const found = index_.find(node)) {
			return *found;
		}
		if (nodes_.size() >= limit_) {
			full_ = true;
			return nothing;
		}
		auto const is_null = [this](Expr part) { return nullable(part); };
		auto const null = core::match(
		    node,
		    [](Atom atom) { return atom == Atom::Empty; },
		    [&](Concat const& held) { return is_null(held.head) && is_null(held.tail); },
		    [&](Or const& held) { return std::ranges::any_of(held.parts, is_null); },
		    [&](And const& held) { return std::ranges::all_of(held.parts, is_null); },
		    [&](Not const& held) { return !is_null(held.negated); },
		    [&](Repeat const& held) { return held.min == 0 || is_null(held.body); },
		    [](ByteSet const&) { return false; });
		auto const expr = Expr{.id = core::narrow<std::uint32_t>(nodes_.size())};
		nullable_.push_back(null ? 1 : 0);
		nodes_.push_back(node);
		index_.insert_or_assign(std::move(node), expr);
		return expr;
	}

	std::size_t limit_;
	bool full_ = false;
	std::deque<Node> nodes_;
	std::vector<std::uint8_t> nullable_;
	core::FlatMap<Node, Expr, NodeHash> index_;
	core::FlatMap<std::uint64_t, Expr, U64Hash> derivatives_;
};

}
