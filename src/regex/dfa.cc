// SPDX-License-Identifier: AGPL-3.0-only
export module engine.regex:dfa;

import std;
import engine.core;
import :expr;

namespace engine::regex {

/** A state of one automaton. State 0 is dead: it accepts nothing, now or later. */
export using State = std::uint32_t;

export inline constexpr State dead = 0;

/** An automaton passed its state budget while it was being built. */
export struct [[nodiscard]] AutomatonTooLarge {
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return core::Retry::Permanent;
	}

	[[nodiscard]] constexpr auto operator==(AutomatonTooLarge const&) const -> bool = default;
};

struct IdHash {
	[[nodiscard]] constexpr auto operator()(std::uint32_t id) const -> std::size_t {
		return static_cast<std::size_t>(core::splitmix64(id));
	}
};

/** Deterministic automaton of one expression: states are distinct derivatives, transitions indexed by byte class. */
export class Automaton {
public:
	/** Explores every derivative of `root`; refuses past `budget` states (the dead state included). */
	[[nodiscard]] static auto build(Store& store, Expr root, std::size_t budget) -> core::Result<Automaton, AutomatonTooLarge> {
		if (auto const text = store.literal_text(root); text && !text->empty()) {
			return chain(*text, budget);
		}
		auto out = Automaton{};
		out.classes_ = store.byte_classes(std::array{root});
		out.class_count_ = std::uint32_t{*std::ranges::max_element(out.classes_)} + 1;
		auto representatives = std::vector<std::uint8_t>(out.class_count_);
		for (auto byte = 0U; byte < 256U; ++byte) {
			representatives[out.classes_.at(byte)] = static_cast<std::uint8_t>(byte);
		}
		auto exprs = std::vector<Expr>{nothing};
		auto index = core::FlatMap<std::uint32_t, State, IdHash>{};
		index.insert_or_assign(nothing.id, dead);
		auto const intern = [&](Expr expr) -> std::optional<State> {
			if (auto const found = index.find(expr.id)) {
				return *found;
			}
			if (exprs.size() >= budget) {
				return std::nullopt;
			}
			auto const state = core::narrow<State>(exprs.size());
			exprs.push_back(expr);
			index.insert_or_assign(expr.id, state);
			return state;
		};
		auto const start = intern(root);
		if (!start) {
			return std::unexpected(AutomatonTooLarge{});
		}
		out.start_ = *start;
		for (auto state = State{0}; state < exprs.size(); ++state) {
			for (auto const representative : representatives) {
				auto const next = intern(store.derivative(exprs[state], representative));
				if (!next || store.full()) {
					return std::unexpected(AutomatonTooLarge{});
				}
				out.next_.push_back(*next);
			}
			out.accepting_.push_back(store.nullable(exprs[state]) ? 1 : 0);
		}
		out.prune();
		return out;
	}

	[[nodiscard]] auto start() const -> State {
		return start_;
	}

	[[nodiscard]] auto step(State state, std::uint8_t byte) const -> State {
		return next_[(std::size_t{state} * class_count_) + classes_.at(byte)];
	}

	[[nodiscard]] auto accepting(State state) const -> bool {
		return accepting_[state] != 0;
	}

	/** Whether no byte leads anywhere but the dead state. */
	[[nodiscard]] auto finished(State state) const -> bool {
		auto const row = std::span{next_}.subspan(std::size_t{state} * class_count_, class_count_);
		return std::ranges::all_of(row, [](State next) { return next == dead; });
	}

	[[nodiscard]] auto byte_class(std::uint8_t byte) const -> std::uint32_t {
		return classes_.at(byte);
	}

	[[nodiscard]] auto class_count() const -> std::uint32_t {
		return class_count_;
	}

	[[nodiscard]] auto states() const -> std::size_t {
		return accepting_.size();
	}

	/** Whether the automaton matches the whole of `text`. */
	[[nodiscard]] auto matches(std::string_view text) const -> bool {
		auto state = start_;
		for (auto const letter : text) {
			state = step(state, std::bit_cast<std::uint8_t>(letter));
		}
		return accepting(state);
	}

private:
	Automaton() = default;

	/** A literal's automaton built directly as a chain: names, keys and enum values are most lexemes. */
	[[nodiscard]] static auto chain(std::string_view text, std::size_t budget) -> core::Result<Automaton, AutomatonTooLarge> {
		if (text.size() + 2 > budget) {
			return std::unexpected(AutomatonTooLarge{});
		}
		auto out = Automaton{};
		// Class 0 is every byte not in the literal; each distinct byte in the literal gets its own class.
		for (auto const letter : text) {
			auto& assigned = out.classes_.at(std::bit_cast<std::uint8_t>(letter));
			if (assigned == 0) {
				assigned = core::narrow<std::uint8_t>(++out.class_count_);
			}
		}
		++out.class_count_;
		auto const states = text.size() + 2;
		out.next_.assign(states * out.class_count_, dead);
		out.accepting_.assign(states, 0);
		for (auto at = std::size_t{0}; at < text.size(); ++at) {
			out.next_[((at + 1) * out.class_count_) + out.classes_.at(std::bit_cast<std::uint8_t>(text[at]))] = core::narrow<State>(at + 2);
		}
		out.accepting_[states - 1] = 1;
		out.start_ = 1;
		return out;
	}

	/** Redirects transitions into states that can never reach acceptance to `dead` (intersections/complements leave dead tails). */
	auto prune() -> void {
		auto const count = accepting_.size();
		auto into_begin = std::vector<std::size_t>(count + 1, 0);
		for (auto const next : next_) {
			++into_begin[next + 1];
		}
		std::partial_sum(into_begin.begin(), into_begin.end(), into_begin.begin());
		auto into = std::vector<State>(next_.size());
		auto fill = into_begin;
		for (auto at = std::size_t{0}; at < next_.size(); ++at) {
			into[fill[next_[at]]++] = core::narrow<State>(at / class_count_);
		}
		auto live = accepting_;
		auto pending = std::vector<State>{};
		for (auto state = std::size_t{0}; state < count; ++state) {
			if (live[state] != 0) {
				pending.push_back(core::narrow<State>(state));
			}
		}
		while (!pending.empty()) {
			auto const state = pending.back();
			pending.pop_back();
			for (auto const prev : std::span{into}.subspan(into_begin[state], into_begin[state + 1] - into_begin[state])) {
				if (live[prev] == 0) {
					live[prev] = 1;
					pending.push_back(prev);
				}
			}
		}
		for (auto& next : next_) {
			next = live[next] != 0 ? next : dead;
		}
		start_ = live[start_] != 0 ? start_ : dead;
	}

	std::array<std::uint8_t, 256> classes_{};
	std::uint32_t class_count_ = 0;
	State start_ = dead;
	std::vector<State> next_;
	std::vector<std::uint8_t> accepting_;
};

}
