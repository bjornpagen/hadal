// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.sched;
import engine.testing;
import engine.tokenizer;

namespace {

namespace sched = engine::sched;
namespace t = engine::testing;
namespace tokenizer = engine::tokenizer;

using engine::core::narrow;
using sched::Count;
using sched::Token;
using Tokens = std::vector<Token>;

constexpr auto im_start = tokenizer::id(tokenizer::Added::im_start);
constexpr auto im_end = tokenizer::id(tokenizer::Added::im_end);
constexpr auto endoftext = tokenizer::id(tokenizer::Added::endoftext);

/** Builds token sequences piece by piece, so each test controls exactly where the token boundaries fall. */
class Encoder {
public:
	explicit Encoder(tokenizer::Tokenizer const& tokens) : tokens_{tokens} {}

	[[nodiscard]] auto operator()(std::string_view text) const -> Tokens {
		auto const piece = std::array{tokenizer::Piece{tokenizer::Text{.utf8 = text, .spelling = tokenizer::Spelling::Token}}};
		auto encoded = tokens_.encode(piece);
		engine::core::invariant(encoded.has_value());
		return std::move(*encoded);
	}

	/** Encodes `text` strictly as literal BPE characters (never turning `<think>` / `<tool_call>` into special token IDs). */
	[[nodiscard]] auto literal(std::string_view text) const -> Tokens {
		auto const piece = std::array{tokenizer::Piece{tokenizer::Text{.utf8 = text, .spelling = tokenizer::Spelling::Characters}}};
		auto encoded = tokens_.encode(piece);
		engine::core::invariant(encoded.has_value());
		return std::move(*encoded);
	}

	[[nodiscard]] auto tokenizer() const -> tokenizer::Tokenizer const& {
		return tokens_;
	}

private:
	tokenizer::Tokenizer const& tokens_;
};

[[nodiscard]] auto join(std::initializer_list<Tokens> parts) -> Tokens {
	auto joined = Tokens{};
	for (auto const& part : parts) {
		joined.append_range(part);
	}
	return joined;
}

[[nodiscard]] auto word(Encoder const& text, int index) -> Tokens {
	return text(std::format("w{} ", index));
}

[[nodiscard]] auto user(Encoder const& text, int index) -> Tokens {
	return join({{im_start}, text("user\n"), word(text, index), {im_end}, text("\n")});
}

[[nodiscard]] auto generation(Encoder const& text) -> Tokens {
	return join({{im_start}, text("assistant\n<think>\n")});
}

constexpr auto none = sched::Marks{.system_end = std::nullopt, .last_user_start = std::nullopt, .generation_start = std::nullopt};

/** The cases upstream's turn replay was checked against, on real tokens. */
auto upstream_replay_cases(t::Context& ctx, Encoder const& text) -> void {
	auto replay = sched::Replay{};
	auto filler = Tokens{};
	for (auto index = 20; index < 50; ++index) {
		filler.append_range(word(text, index));
	}
	auto const prompt = join({user(text, 10), filler, generation(text)});
	// The model wrote two newlines before </think>; the template renders one.
	auto const generated = join({word(text, 12), text("\n\n"), text("</think>\n\n"), text("<tool_call>\n"), word(text, 13), {im_end}});
	auto const rendered = join({word(text, 12), text("\n"), text("</think>\n\n"), text("<tool_call>\n"), word(text, 13), {im_end}});
	replay.finished(prompt, generated);
	auto const next = join({prompt, rendered, text("\n"), user(text, 14), generation(text)});
	auto const query = prompt.size() + rendered.size() + text("\n").size();
	auto const out =
	    replay.apply(text.tokenizer(), next, {.system_end = std::nullopt, .last_user_start = query, .generation_start = std::nullopt});
	auto const expected = join({prompt, generated, text("\n"), user(text, 14), generation(text)});
	auto const moved = query + generated.size() - rendered.size();

	ctx.expect(generated != rendered, "generated and rendered token sequences differ in whitespace");
	ctx.expect_eq(out.prompt, expected);
	ctx.expect_eq(out.marks.last_user_start, std::optional{moved});
	ctx.expect_eq(out.prompt[moved], im_start);

	// The next turn: the first renders the same way again, and a second, which ended with the other end-of-generation
	// token, renders with one newline fewer: it replays only because a turn always closes with <|im_end|>.
	auto const second = join({word(text, 15), text("\n\n"), text("</think>\n\n"), word(text, 16)});
	auto const second_rendered = join({word(text, 15), text("\n"), text("</think>\n\n"), word(text, 16)});
	replay.finished(out.prompt, join({second, {endoftext}}));
	auto const later = join({next, second_rendered, {im_end}, text("\n"), user(text, 17), generation(text)});
	auto const later_out = replay.apply(text.tokenizer(), later, none);
	auto const later_expected = join({expected, second, {im_end}, text("\n"), user(text, 17), generation(text)});
	ctx.expect_eq(later_out.prompt, later_expected);

	// A client that edits the turn's text keeps its rendering.
	replay.finished(prompt, generated);
	auto const edited = join({prompt, word(text, 12), text("\n"), text("</think>\n\n"), text("<tool_call>\n"), word(text, 18), {im_end},
	                          text("\n"), user(text, 14), generation(text)});
	auto const edited_out = replay.apply(text.tokenizer(), edited, none);
	ctx.expect_eq(edited_out.prompt, edited);

	auto const unrelated = join({user(text, 40), generation(text)});
	auto const unrelated_out = replay.apply(text.tokenizer(), unrelated, none);
	ctx.expect_eq(unrelated_out.prompt, unrelated);

	// A pending turn is met once: the second prompt finds it gone (the stored pair still replays the turn).
	replay.finished(prompt, generated);
	auto const pending = replay.pending();
	std::ignore = replay.apply(text.tokenizer(), next, none);
	auto const after_first = replay.pending();
	auto const again = replay.apply(text.tokenizer(), next, none);
	ctx.expect_eq(after_first + 1, pending);
	ctx.expect_eq(replay.pending(), after_first);
	ctx.expect_eq(again.prompt, expected);
}

using Rng = std::mt19937_64;

/** A turn's words with random separators and markup that a parser normalizes; `edit` changes one word. */
[[nodiscard]] auto turn(Encoder const& text, Rng& rng, std::span<int const> words, std::optional<std::size_t> edit) -> Tokens {
	static constexpr auto separators =
	    std::array{std::string_view{" "}, std::string_view{"\n"}, std::string_view{"\n\n"}, std::string_view{"  "}};
	auto tokens = Tokens{};
	for (auto const [index, each] : std::views::enumerate(words)) {
		auto const value = edit == narrow<std::size_t>(index) ? each + 1 : each;
		tokens.append_range(text(std::format("v{}", value)));
		tokens.append_range(text(separators.at(rng() % separators.size())));
		if (index == 0) {
			static constexpr auto markup =
			    std::array{std::string_view{"</think>\n\n"}, std::string_view{"<tool_call>\n"}, std::string_view{"<think>\n"}};
			if (auto const pick = rng() % (markup.size() + 1); pick < markup.size()) {
				tokens.append_range(text(markup.at(pick)));
			}
		}
	}
	tokens.push_back(im_end);
	return tokens;
}

/**
 * For random turns: a rendering that differs from the generated turn in whitespace alone is replayed, one with a word
 * changed is not, and the marks after the turn move by the change in length. Seeds 1 to 60.
 */
auto search_whitespace_and_edits(t::Context& ctx, Encoder const& text) -> void {
	for (auto seed = std::uint64_t{1}; seed <= 60; ++seed) {
		auto rng = Rng{seed};
		auto replay = sched::Replay{};
		auto words = std::vector<int>(1 + (rng() % 12));
		std::ranges::generate(words, [&] { return narrow<int>(rng() % 500); });
		auto const prompt = join({user(text, narrow<int>(seed)), generation(text)});
		auto const generated = turn(text, rng, words, std::nullopt);
		auto const edit = rng() % 3 == 0 ? std::optional{narrow<std::size_t>(rng() % words.size())} : std::nullopt;
		auto const rendered = turn(text, rng, words, edit);
		replay.finished(prompt, generated);
		auto const next = join({prompt, rendered, text("\n"), user(text, 7), generation(text)});
		auto const query = prompt.size() + rendered.size() + text("\n").size();
		auto const out =
		    replay.apply(text.tokenizer(), next, {.system_end = 0, .last_user_start = query, .generation_start = next.size() - 1});
		auto const replayed = join({prompt, generated, text("\n"), user(text, 7), generation(text)});
		auto const expected = edit ? next : replayed;
		auto const moved = edit ? query : query + generated.size() - rendered.size();
		if (!ctx.expect_eq(out.prompt, expected) || !ctx.expect_eq(out.marks.last_user_start, std::optional{moved}) ||
		    !ctx.expect_eq(out.marks.system_end, std::optional<Count>{0}) ||
		    !ctx.expect_eq(out.marks.generation_start, std::optional{out.prompt.size() - 1}) ||
		    !ctx.expect_eq(replay.pending(), std::size_t{0})) {
			return;
		}
	}
}

/** However many turns finish, at most `replay_recent` wait, the newest. */
auto pending_bounded(t::Context& ctx, Encoder const& text) -> void {
	auto replay = sched::Replay{};
	auto const generated = join({word(text, 1), {im_end}});
	for (auto index = 0; index < 200; ++index) {
		replay.finished(join({user(text, index), generation(text)}), generated);
	}
	auto const oldest = join({user(text, 0), generation(text), word(text, 2), {im_end}, user(text, 3), generation(text)});
	auto const newest = join({user(text, 199), generation(text), word(text, 1), text("  "), {im_end}, user(text, 3), generation(text)});
	auto const pending = replay.pending();
	std::ignore = replay.apply(text.tokenizer(), oldest, none);
	auto const after_oldest = replay.pending();
	auto const out = replay.apply(text.tokenizer(), newest, none);
	ctx.expect_eq(pending, sched::replay_recent);
	ctx.expect_eq(after_oldest, pending);
	ctx.expect_eq(replay.pending(), pending - 1);
	ctx.expect(out.prompt != newest, "newest finished turn replays");
}

/**
 * Turn comparison strips structural markup strictly by special token IDs (`Added::think`, `Added::think_end`,
 * `Added::tool_call`, `Added::tool_call_end`), never by scanning decoded UTF-8 strings: literal prose mentioning
 * `<think>` or `<tool_call>` is preserved intact, and an edit to it sets `divergence_ceiling` to the exact mismatch.
 */
auto token_id_markup_preserves_literal_prose_and_reports_divergence(t::Context& ctx, Encoder const& text) -> void {
	auto constexpr think = tokenizer::id(tokenizer::Added::think);
	auto constexpr think_end = tokenizer::id(tokenizer::Added::think_end);
	auto constexpr tool_call = tokenizer::id(tokenizer::Added::tool_call);
	auto constexpr tool_call_end = tokenizer::id(tokenizer::Added::tool_call_end);

	auto replay = sched::Replay{};
	auto const prompt = join({user(text, 77), generation(text)});

	// 1. Structural special token IDs (including </tool_call>) normalize cleanly when the template adjusts whitespace.
	auto const generated_markup =
	    join({{think}, word(text, 1), text("\n\n"), {think_end}, {tool_call}, word(text, 2), {tool_call_end}, {im_end}});
	auto const rendered_markup =
	    join({word(text, 1), text("\n"), {think_end}, text("\n"), {tool_call}, word(text, 2), {tool_call_end}, {im_end}});
	replay.finished(prompt, generated_markup);
	auto const next_markup = join({prompt, rendered_markup, text("\n"), user(text, 78), generation(text)});
	auto const replayed_markup = replay.apply(text.tokenizer(), next_markup, none);
	ctx.expect_eq(replayed_markup.prompt, join({prompt, generated_markup, text("\n"), user(text, 78), generation(text)}));
	ctx.expect(!replayed_markup.divergence_ceiling.has_value(), "cleanly replayed turn has no divergence ceiling");

	// 2. Literal prose containing "<think>" / "</tool_call>" encoded as ordinary BPE characters is NOT stripped!
	auto const generated_literal = join({word(text, 3), text.literal("explain <think> and </tool_call> tags"), {im_end}});
	auto const rendered_dropped = join({word(text, 3), text.literal("explain  and  tags"), {im_end}});
	replay.finished(prompt, generated_literal);
	auto const next_literal = join({prompt, rendered_dropped, text("\n"), user(text, 79), generation(text)});
	auto const out_literal = replay.apply(text.tokenizer(), next_literal, none);
	ctx.expect_eq(out_literal.prompt, next_literal);
	ctx.expect(out_literal.divergence_ceiling.has_value(), "literal prose mismatch reports exact divergence_ceiling");
	if (out_literal.divergence_ceiling) {
		ctx.expect_ge(*out_literal.divergence_ceiling, prompt.size());
		ctx.expect_lt(*out_literal.divergence_ceiling, prompt.size() + rendered_dropped.size());
	}
}

}

auto main(int argc, char** argv) -> int {
	auto loaded = std::optional<tokenizer::Tokenizer>{};
	auto const with_encoder = [&](t::Context& ctx, auto fn) {
		if (!loaded) {
			auto res = tokenizer::load();
			if (!ctx.expect(res.has_value(), "tokenizer image loads")) {
				return;
			}
			loaded.emplace(std::move(*res));
		}
		fn(ctx, Encoder{*loaded});
	};
	auto suite = t::Suite{"sched.replay"};
	suite.add("upstream_replay_rules", [&](t::Context& ctx) { with_encoder(ctx, upstream_replay_cases); });
	suite.add("random_turns_whitespace_and_edits_seeds_1_to_60", [&](t::Context& ctx) { with_encoder(ctx, search_whitespace_and_edits); });
	suite.add("pending_turns_bounded_by_replay_recent", [&](t::Context& ctx) { with_encoder(ctx, pending_bounded); });
	suite.add("token_id_markup_preserves_literal_prose_and_reports_divergence",
	          [&](t::Context& ctx) { with_encoder(ctx, token_id_markup_preserves_literal_prose_and_reports_divergence); });
	return suite.run(argc, argv);
}
