// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.regex;
import engine.testing;

namespace {

namespace core = engine::core;
namespace regex = engine::regex;

using Tree = std::size_t;
enum class Polarity : std::uint8_t { Include, Exclude };
struct Character {
	char32_t point;
};
struct Set {
	std::vector<char32_t> members;
	Polarity polarity;
};
struct Dot {};
struct Sequence {
	std::vector<Tree> parts;
};
struct Choice {
	std::vector<Tree> choices;
};
struct Repeat {
	Tree body;
	std::uint32_t min;
	std::uint32_t max;
};
using Node = std::variant<Character, Set, Dot, Sequence, Choice, Repeat>;
using Arena = std::vector<Node>;

inline constexpr auto alphabet = std::to_array<char32_t>({U'a', U'b', U'\n', U'é', U'😀'});

[[nodiscard]] auto add(Arena& arena, Node node) -> Tree {
	arena.push_back(std::move(node));
	return arena.size() - 1;
}

[[nodiscard]] auto escape(char32_t point) -> std::string {
	return point == U'\n' ? "\\n" : regex::encode(point);
}

[[nodiscard]] auto render(Arena const& arena, Tree tree) -> std::string {
	return core::match(
	    arena[tree],
	    [](Character const& held) -> std::string { return escape(held.point); },
	    [](Set const& held) -> std::string {
		    auto out = std::string{held.polarity == Polarity::Exclude ? "[^" : "["};
		    for (auto const point : held.members) {
			    out.append(escape(point));
		    }
		    return out + "]";
	    },
	    [](Dot const&) -> std::string { return "."; },
	    [&arena](Sequence const& held) -> std::string {
		    auto out = std::string{"(?:"};
		    for (auto const part : held.parts) {
			    out.append(render(arena, part));
		    }
		    return out + ")";
	    },
	    [&arena](Choice const& held) -> std::string {
		    auto out = std::string{"(?:"};
		    for (auto const [index, choice] : std::views::enumerate(held.choices)) {
			    out.append(index == 0 ? "" : "|");
			    out.append(render(arena, choice));
		    }
		    return out + ")";
	    },
	    [&arena](Repeat const& held) -> std::string {
		    auto const body = "(?:" + render(arena, held.body) + ")";
		    if (held.max == regex::unbounded) {
			    return held.min == 0 ? body + "*" : held.min == 1 ? body + "+" : std::format("{}{{{},}}", body, held.min);
		    }
		    return std::format("{}{{{},{}}}", body, held.min, held.max);
	    });
}

/** The positions where a match of `tree` starting at `from` can end: the oracle, by definition. */
[[nodiscard]] auto ends(Arena const& arena, Tree tree, std::u32string_view text, std::size_t from) -> std::set<std::size_t> {
	auto const step_one = [&](bool ok) -> std::set<std::size_t> { return ok ? std::set{from + 1} : std::set<std::size_t>{}; };
	auto const step_all = [&](std::set<std::size_t> const& positions, Tree child) {
		auto next = std::set<std::size_t>{};
		for (auto const at : positions) {
			next.merge(ends(arena, child, text, at));
		}
		return next;
	};
	return core::match(
	    arena[tree],
	    [&](Character const& held) { return step_one(from < text.size() && text[from] == held.point); },
	    [&](Set const& held) {
		    auto const member = from < text.size() && std::ranges::contains(held.members, text[from]);
		    return step_one(from < text.size() && member != (held.polarity == Polarity::Exclude));
	    },
	    [&](Dot const&) { return step_one(from < text.size() && text[from] != U'\n'); },
	    [&](Sequence const& held) {
		    auto current = std::set{from};
		    for (auto const part : held.parts) {
			    current = step_all(current, part);
		    }
		    return current;
	    },
	    [&](Choice const& held) {
		    auto out = std::set<std::size_t>{};
		    for (auto const choice : held.choices) {
			    out.merge(ends(arena, choice, text, from));
		    }
		    return out;
	    },
	    [&](Repeat const& held) {
		    auto out = std::set<std::size_t>{};
		    auto current = std::set{from};
		    for (auto count = std::uint32_t{0}; !current.empty(); ++count) {
			    if (count >= held.min) {
				    out.insert(current.begin(), current.end());
			    }
			    if (count == held.max || count > text.size() + 1) {
				    break;
			    }
			    auto next = step_all(current, held.body);
			    std::erase_if(next, [&out, count, &held](std::size_t at) { return count >= held.min && out.contains(at); });
			    current = std::move(next);
		    }
		    return out;
	    });
}

[[nodiscard]] auto random_tree(Arena& arena, std::mt19937_64& random, std::size_t depth) -> Tree {
	auto const pick = [&random](std::size_t count) { return std::uniform_int_distribution<std::size_t>{0, count - 1}(random); };
	auto const children = [&](std::size_t count) {
		auto out = std::vector<Tree>{};
		out.reserve(count);
		for (auto i = std::size_t{0}; i < count; ++i) {
			out.push_back(random_tree(arena, random, depth - 1));
		}
		return out;
	};
	if (depth == 0 || pick(3) == 0) {
		switch (pick(3)) {
		case 0:
			return add(arena, Character{.point = alphabet.at(pick(alphabet.size()))});
		case 1: {
			auto members = std::vector<char32_t>{};
			for (auto const point : alphabet) {
				if (pick(2) == 0) {
					members.push_back(point);
				}
			}
			if (members.empty()) {
				members.push_back(alphabet.at(0));
			}
			return add(arena, Set{.members = std::move(members), .polarity = pick(3) == 0 ? Polarity::Exclude : Polarity::Include});
		}
		default:
			return add(arena, Dot{});
		}
	}
	switch (pick(3)) {
	case 0:
		return add(arena, Sequence{.parts = children(pick(3) + 1)});
	case 1:
		return add(arena, Choice{.choices = children(pick(3) + 2)});
	default: {
		auto const min = static_cast<std::uint32_t>(pick(3));
		auto const max = pick(3) == 0 ? regex::unbounded : min + static_cast<std::uint32_t>(pick(3));
		return add(arena, Repeat{.body = random_tree(arena, random, depth - 1), .min = min, .max = max});
	}
	}
}

/** Every text over the alphabet up to `length` characters, paired with its UTF-8 encoding. */
[[nodiscard]] auto samples(std::size_t length) -> std::vector<std::pair<std::u32string, std::string>> {
	auto out = std::vector<std::pair<std::u32string, std::string>>{{U"", ""}};
	auto frontier = out;
	for (auto size = std::size_t{0}; size < length; ++size) {
		auto next = std::vector<std::pair<std::u32string, std::string>>{};
		for (auto const& [word, encoded] : frontier) {
			for (auto const point : alphabet) {
				next.emplace_back(word + point, encoded + regex::encode(point));
			}
		}
		std::ranges::copy(next, std::back_inserter(out));
		frontier = std::move(next);
	}
	return out;
}

[[nodiscard]] auto build_automaton(std::string_view text, regex::Matching matching) -> std::optional<regex::Automaton> {
	auto store = regex::Store{std::size_t{1} << 20U};
	auto const parsed = regex::parse(store, text, matching);
	if (!parsed) {
		std::println("  did not parse: {:?}", text);
		return std::nullopt;
	}
	auto automaton = regex::Automaton::build(store, *parsed, 100000);
	if (!automaton) {
		std::println("  too large: {:?}", text);
		return std::nullopt;
	}
	return std::move(*automaton);
}

/** For random regexes, the automaton matches exactly the texts the tree oracle matches (whole or anchored search). */
[[nodiscard]] auto check_random(std::uint64_t seed, std::size_t count, std::size_t depth, regex::Matching matching) -> bool {
	auto random = engine::testing::generator(seed);
	auto const all = samples(depth);
	for (auto index = std::size_t{0}; index < count; ++index) {
		auto arena = Arena{};
		auto const tree = random_tree(arena, random, depth);
		auto const start = matching == regex::Matching::Whole || std::uniform_int_distribution<int>{0, 1}(random) == 1;
		auto const end = matching == regex::Matching::Whole || std::uniform_int_distribution<int>{0, 1}(random) == 1;
		auto const text = std::string{matching == regex::Matching::Search && start ? "^" : ""} + render(arena, tree) +
		                  (matching == regex::Matching::Search && end ? "$" : "");
		auto const automaton = build_automaton(text, matching);
		if (!automaton) {
			return false;
		}
		for (auto const& [word, encoded] : all) {
			auto expected = false;
			for (auto from = std::size_t{0}; from <= word.size() && !expected && (!start || from == 0); ++from) {
				auto const found = ends(arena, tree, word, from);
				expected = end ? found.contains(word.size()) : !found.empty();
			}
			if (automaton->matches(encoded) != expected) {
				std::println("  {:?} on {:?}: expected {}", text, encoded, expected);
				return false;
			}
		}
	}
	return true;
}

/** No pattern without a complement matches a byte string that is not utf-8. */
[[nodiscard]] auto only_utf8_matches(std::uint64_t seed) -> bool {
	auto random = engine::testing::generator(seed);
	auto const any = build_automaton("(?s:.*)", regex::Matching::Whole);
	if (!any) {
		return false;
	}
	for (auto index = 0; index < 20000; ++index) {
		auto text = std::string{};
		for (auto length = std::uniform_int_distribution<int>{0, 6}(random); length > 0; --length) {
			text.push_back(static_cast<char>(std::uniform_int_distribution<int>{0, 255}(random)));
		}
		if (any->matches(text) != regex::valid_utf8(text)) {
			return false;
		}
	}
	return true;
}

/** Each class escape means what both dialects agree on, checked over every scalar value. */
[[nodiscard]] auto classes_mean_the_common_dialect() -> bool {
	auto store = regex::Store{std::size_t{1} << 20U};
	auto const build = [&store](std::string_view text) { return *regex::Automaton::build(store, *regex::parse(store, text, regex::Matching::Whole), 10000); };
	auto const automata = std::array{build("\\d"), build("\\D"), build("\\w"), build("\\W"), build("\\s"), build("\\S"), build(".")};
	for (auto point = char32_t{0}; point < regex::scalar_end; ++point) {
		if (!core::utf8::is_scalar(point)) {
			continue;
		}
		auto const text = regex::encode(point);
		auto const is_digit = point >= '0' && point <= '9';
		auto const is_word = is_digit || (point >= 'a' && point <= 'z') || (point >= 'A' && point <= 'Z') || point == '_';
		auto const either_space = (point >= 9 && point <= 13) || point == ' ' || point == 0x85 || point == 0xa0 || point == 0x1680 ||
		                          (point >= 0x2000 && point <= 0x200a) || point == 0x2028 || point == 0x2029 || point == 0x202f || point == 0x205f ||
		                          point == 0x3000 || point == 0xfeff;
		auto const both_space = either_space && point != 0x85 && point != 0xfeff;
		auto const terminator = point == '\n' || point == '\r' || point == 0x2028 || point == 0x2029;
		auto const expected = std::array{is_digit, point < 0x80 && !is_digit, is_word, point < 0x80 && !is_word, both_space, !either_space, !terminator};
		for (auto i = std::size_t{0}; i < automata.size(); ++i) {
			if (automata.at(i).matches(text) != expected.at(i)) {
				std::println("  class disagreement at U+{:04X}", std::uint32_t{point});
				return false;
			}
		}
	}
	return true;
}

[[nodiscard]] auto refusals_are_named() -> bool {
	using regex::Fault;
	using regex::Matching;
	using Case = std::pair<std::string_view, Fault>;
	constexpr auto whole_cases = std::to_array<Case>({
	    {"a(?=b)", Fault::Lookaround},        {"a(?<!b)", Fault::Lookaround},         {"a*?", Fault::LazyQuantifier},
	    {"(?U)a*", Fault::LazyQuantifier},    {"^a", Fault::Anchor},                  {"a$", Fault::Anchor},
	    {"\\bword", Fault::WordBoundary},     {"(a)\\1", Fault::Backreference},       {"\\p{L}", Fault::UnicodeProperty},
	    {"[[:alpha:]]", Fault::ClassSyntax},  {"[a&&b]", Fault::ClassSyntax},         {"[]a]", Fault::ClassSyntax},
	    {"(?x)a", Fault::GroupSyntax},        {"a{3,2}", Fault::BadRepetition},       {"a{200000}", Fault::RepetitionTooLarge},
	    {"a**", Fault::NothingToRepeat},      {"*a", Fault::NothingToRepeat},         {"(a", Fault::UnbalancedGroup},
	    {"a)", Fault::UnbalancedGroup},       {"[z-a]", Fault::BadClass},             {"\\q", Fault::BadEscape},
	    {"(?i)é", Fault::UnicodeCase},        {"(?i)[aé]", Fault::UnicodeCase},       {"(?i)\\x{e9}", Fault::UnicodeCase},
	    {"\\x{41", Fault::BadEscape},         {"\\x{d800}", Fault::BadCharacter},     {"\\x{110000}", Fault::BadCharacter},
	    {"[\\b]", Fault::BadEscape},          {"a{1}+", Fault::BadRepetition},        {"\\", Fault::UnexpectedEnd},
	});
	constexpr auto search_cases = std::to_array<Case>({{"a^b", Fault::Anchor}, {"^a|b$", Fault::Anchor}});
	auto store = regex::Store{std::size_t{1} << 16U};
	auto const check = [&](std::span<Case const> cases, Matching matching) {
		for (auto const& [pattern, fault] : cases) {
			auto const parsed = regex::parse(store, pattern, matching);
			if (parsed || parsed.error().fault != fault) {
				std::println("  {:?}: expected fault {}", pattern, std::to_underlying(fault));
				return false;
			}
		}
		return true;
	};
	return check(whole_cases, Matching::Whole) && check(search_cases, Matching::Search);
}

[[nodiscard]] auto case_folding_is_ascii() -> bool {
	auto const automaton = build_automaton("(?i)ab[c-d](?-i)é", regex::Matching::Whole);
	auto const hex = build_automaton(R"(\x41\u00e9\U0001f600\x{1f600})", regex::Matching::Whole);
	return automaton && hex && automaton->matches("ABcé") && automaton->matches("abDé") && !automaton->matches("ABCÉ") && hex->matches("Aé😀😀");
}

[[nodiscard]] auto automata_refuse_past_their_budget() -> bool {
	auto store = regex::Store{std::size_t{1} << 20U};
	auto const counted = *regex::parse(store, "a{0,5000}", regex::Matching::Whole);
	return !regex::Automaton::build(store, counted, 1000) && regex::Automaton::build(store, counted, 10000).has_value();
}

/** A state from which no accepting state is reachable is pruned to the dead state, so a live state can always finish. */
[[nodiscard]] auto empty_intersections_are_dead() -> bool {
	auto store = regex::Store{std::size_t{1} << 16U};
	auto const a_then_b = *regex::parse(store, "ab", regex::Matching::Whole);
	auto const a_then_c = *regex::parse(store, "ac", regex::Matching::Whole);
	auto const automaton = *regex::Automaton::build(store, store.both(a_then_b, a_then_c), 100);
	return automaton.start() == regex::dead;
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	return t::run(
	    argc, argv, "grammar.regex",
	    {
	        t::test("automata_match_definition_seed_1", [](t::Context& ctx) { ctx.expect(check_random(1, 300, 4, regex::Matching::Whole), "seed 1"); }),
	        t::test("automata_match_definition_seed_2", [](t::Context& ctx) { ctx.expect(check_random(2, 300, 4, regex::Matching::Whole), "seed 2"); }),
	        t::test("search_matches_substrings_seed_3", [](t::Context& ctx) { ctx.expect(check_random(3, 200, 3, regex::Matching::Search), "seed 3"); }),
	        t::test("only_utf8_matches_seed_4", [](t::Context& ctx) { ctx.expect(only_utf8_matches(4), "only valid UTF-8 matches"); }),
	        t::test("classes_mean_common_dialect", [](t::Context& ctx) { ctx.expect(classes_mean_the_common_dialect(), "common dialect classes"); }),
	        t::test("refusals_are_named", [](t::Context& ctx) { ctx.expect(refusals_are_named(), "refusals named"); }),
	        t::test("case_folding_is_ascii", [](t::Context& ctx) { ctx.expect(case_folding_is_ascii(), "ASCII case folding"); }),
	        t::test("automata_refuse_past_budget", [](t::Context& ctx) { ctx.expect(automata_refuse_past_their_budget(), "state budget"); }),
	        t::test("empty_intersections_are_dead", [](t::Context& ctx) { ctx.expect(empty_intersections_are_dead(), "empty intersection dead"); }),
	    });
}
