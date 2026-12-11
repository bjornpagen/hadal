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
constexpr auto none = sched::Marks{};

class Encoder {
public:
	explicit Encoder(tokenizer::Tokenizer const& tokens) : tokens_{tokens} {}

	[[nodiscard]] auto encode_as(std::string_view text, tokenizer::Spelling spelling) const -> Tokens {
		auto encoded = tokens_.encode(std::array{tokenizer::Piece{tokenizer::Text{.utf8 = text, .spelling = spelling}}});
		engine::core::invariant(encoded.has_value());
		return std::move(*encoded);
	}

	[[nodiscard]] auto operator()(std::string_view text) const -> Tokens { return encode_as(text, tokenizer::Spelling::Token); }
	[[nodiscard]] auto literal(std::string_view text) const -> Tokens { return encode_as(text, tokenizer::Spelling::Characters); }
	[[nodiscard]] auto tokenizer() const -> tokenizer::Tokenizer const& { return tokens_; }

private:
	tokenizer::Tokenizer const& tokens_;
};

[[nodiscard]] auto join(std::initializer_list<Tokens> parts) -> Tokens {
	auto joined = Tokens{};
	for (auto const& p : parts) { joined.append_range(p); }
	return joined;
}

[[nodiscard]] auto word(Encoder const& text, int idx) -> Tokens { return text(std::format("w{} ", idx)); }
[[nodiscard]] auto user(Encoder const& text, int idx) -> Tokens { return join({{im_start}, text("user\n"), word(text, idx), {im_end}, text("\n")}); }
[[nodiscard]] auto generation(Encoder const& text) -> Tokens { return join({{im_start}, text("assistant\n<think>\n")}); }

auto upstream_replay_cases(t::Context& ctx, Encoder const& text) -> void {
	auto replay = sched::Replay{};
	auto filler = Tokens{};
	for (auto i = 20; i < 50; ++i) { filler.append_range(word(text, i)); }
	auto const prompt = join({user(text, 10), filler, generation(text)});
	auto const gen = join({word(text, 12), text("\n\n"), text("</think>\n\n"), text("<tool_call>\n"), word(text, 13), {im_end}});
	auto const ren = join({word(text, 12), text("\n"), text("</think>\n\n"), text("<tool_call>\n"), word(text, 13), {im_end}});
	replay.finished(prompt, gen);
	auto const next = join({prompt, ren, text("\n"), user(text, 14), generation(text)});
	auto const query = prompt.size() + ren.size() + text("\n").size();
	auto const out = replay.apply(text.tokenizer(), next, {.last_user_start = query});
	auto const expected = join({prompt, gen, text("\n"), user(text, 14), generation(text)});
	auto const moved = query + gen.size() - ren.size();
	ctx.expect(gen != ren && out.prompt == expected && out.marks.last_user_start == std::optional{moved} && out.prompt[moved] == im_start,
	           "whitespace-normalized turn replays and shifts marks");

	auto const second = join({word(text, 15), text("\n\n"), text("</think>\n\n"), word(text, 16)});
	auto const second_ren = join({word(text, 15), text("\n"), text("</think>\n\n"), word(text, 16)});
	replay.finished(out.prompt, join({second, {endoftext}}));
	auto const later = join({next, second_ren, {im_end}, text("\n"), user(text, 17), generation(text)});
	ctx.expect_eq(replay.apply(text.tokenizer(), later, none).prompt,
	              join({expected, second, {im_end}, text("\n"), user(text, 17), generation(text)}));

	replay.finished(prompt, gen);
	auto const edited = join({prompt, word(text, 12), text("\n"), text("</think>\n\n"), text("<tool_call>\n"), word(text, 18), {im_end},
	                          text("\n"), user(text, 14), generation(text)});
	auto const unrelated = join({user(text, 40), generation(text)});
	ctx.expect(replay.apply(text.tokenizer(), edited, none).prompt == edited &&
	               replay.apply(text.tokenizer(), unrelated, none).prompt == unrelated,
	           "edited and unrelated turns stay untouched");

	replay.finished(prompt, gen);
	auto const pending = replay.pending();
	std::ignore = replay.apply(text.tokenizer(), next, none);
	auto const after = replay.pending();
	auto const again = replay.apply(text.tokenizer(), next, none);
	ctx.expect(after + 1 == pending && replay.pending() == after && again.prompt == expected,
	           "pending turn consumed once while stored pair still replays");
}

using Rng = std::mt19937_64;

[[nodiscard]] auto turn(Encoder const& text, Rng& rng, std::span<int const> words, std::optional<std::size_t> edit) -> Tokens {
	static constexpr auto seps = std::array{std::string_view{" "}, std::string_view{"\n"}, std::string_view{"\n\n"}, std::string_view{"  "}};
	static constexpr auto markup = std::array{std::string_view{"</think>\n\n"}, std::string_view{"<tool_call>\n"}, std::string_view{"<think>\n"}};
	auto tokens = Tokens{};
	for (auto const [idx, each] : std::views::enumerate(words)) {
		tokens.append_range(text(std::format("v{}", edit == narrow<std::size_t>(idx) ? each + 1 : each)));
		tokens.append_range(text(seps.at(rng() % seps.size())));
		if (idx == 0) {
			if (auto const pick = rng() % (markup.size() + 1); pick < markup.size()) { tokens.append_range(text(markup.at(pick))); }
		}
	}
	tokens.push_back(im_end);
	return tokens;
}

auto search_whitespace_and_edits(t::Context& ctx, Encoder const& text) -> void {
	for (auto seed = std::uint64_t{1}; seed <= 60; ++seed) {
		auto rng = Rng{seed};
		auto replay = sched::Replay{};
		auto words = std::vector<int>(1 + (rng() % 12));
		std::ranges::generate(words, [&] { return narrow<int>(rng() % 500); });
		auto const prompt = join({user(text, narrow<int>(seed)), generation(text)});
		auto const gen = turn(text, rng, words, std::nullopt);
		auto const edit = rng() % 3 == 0 ? std::optional{narrow<std::size_t>(rng() % words.size())} : std::nullopt;
		auto const ren = turn(text, rng, words, edit);
		replay.finished(prompt, gen);
		auto const next = join({prompt, ren, text("\n"), user(text, 7), generation(text)});
		auto const query = prompt.size() + ren.size() + text("\n").size();
		auto const out = replay.apply(text.tokenizer(), next, {.system_end = 0, .last_user_start = query, .generation_start = next.size() - 1});
		auto const expected = edit ? next : join({prompt, gen, text("\n"), user(text, 7), generation(text)});
		auto const moved = edit ? query : query + gen.size() - ren.size();
		if (!ctx.expect(out.prompt == expected && out.marks.last_user_start == std::optional{moved} &&
		                    out.marks.system_end == std::optional<Count>{0} &&
		                    out.marks.generation_start == std::optional{out.prompt.size() - 1} && replay.pending() == 0,
		                "replay matches whitespace-only vs edited contract")) {
			return;
		}
	}
}

auto pending_bounded(t::Context& ctx, Encoder const& text) -> void {
	auto replay = sched::Replay{};
	auto const gen = join({word(text, 1), {im_end}});
	for (auto i = 0; i < 200; ++i) { replay.finished(join({user(text, i), generation(text)}), gen); }
	auto const oldest = join({user(text, 0), generation(text), word(text, 2), {im_end}, user(text, 3), generation(text)});
	auto const newest = join({user(text, 199), generation(text), word(text, 1), text("  "), {im_end}, user(text, 3), generation(text)});
	auto const pending = replay.pending();
	std::ignore = replay.apply(text.tokenizer(), oldest, none);
	auto const after_oldest = replay.pending();
	auto const out = replay.apply(text.tokenizer(), newest, none);
	ctx.expect(pending == sched::replay_recent && after_oldest == pending && replay.pending() == pending - 1 && out.prompt != newest,
	           "pending queue bounded by replay_recent keeping newest");
}

auto token_id_markup_preserves_literal_prose_and_reports_divergence(t::Context& ctx, Encoder const& text) -> void {
	auto constexpr think = tokenizer::id(tokenizer::Added::think);
	auto constexpr think_end = tokenizer::id(tokenizer::Added::think_end);
	auto constexpr tool_call = tokenizer::id(tokenizer::Added::tool_call);
	auto constexpr tool_call_end = tokenizer::id(tokenizer::Added::tool_call_end);
	auto replay = sched::Replay{};
	auto const prompt = join({user(text, 77), generation(text)});
	auto const gen_m = join({{think}, word(text, 1), text("\n\n"), {think_end}, {tool_call}, word(text, 2), {tool_call_end}, {im_end}});
	auto const ren_m = join({word(text, 1), text("\n"), {think_end}, text("\n"), {tool_call}, word(text, 2), {tool_call_end}, {im_end}});
	replay.finished(prompt, gen_m);
	auto const out_m = replay.apply(text.tokenizer(), join({prompt, ren_m, text("\n"), user(text, 78), generation(text)}), none);
	ctx.expect(out_m.prompt == join({prompt, gen_m, text("\n"), user(text, 78), generation(text)}) && !out_m.divergence_ceiling,
	           "special token markup replays cleanly");

	auto const gen_lit = join({word(text, 3), text.literal("explain <think> and </tool_call> tags"), {im_end}});
	auto const ren_drop = join({word(text, 3), text.literal("explain  and  tags"), {im_end}});
	replay.finished(prompt, gen_lit);
	auto const next_lit = join({prompt, ren_drop, text("\n"), user(text, 79), generation(text)});
	auto const out_lit = replay.apply(text.tokenizer(), next_lit, none);
	ctx.expect(out_lit.prompt == next_lit && out_lit.divergence_ceiling && *out_lit.divergence_ceiling >= prompt.size() &&
	               *out_lit.divergence_ceiling < prompt.size() + ren_drop.size(),
	           "literal prose mismatch is not stripped and reports exact divergence_ceiling");
}

}

auto main(int argc, char** argv) -> int {
	auto loaded = std::optional<tokenizer::Tokenizer>{};
	auto suite = t::Suite{"sched.replay"};
	auto const add = [&](std::string_view name, auto fn) {
		suite.add(name, [&, fn](t::Context& ctx) {
			if (!loaded) {
				auto res = tokenizer::load();
				if (!ctx.expect(res.has_value(), "tokenizer loads")) { return; }
				loaded.emplace(std::move(*res));
			}
			fn(ctx, Encoder{*loaded});
		});
	};
	add("upstream_replay_rules", upstream_replay_cases);
	add("random_turns_whitespace_and_edits_seeds_1_to_60", search_whitespace_and_edits);
	add("pending_turns_bounded_by_replay_recent", pending_bounded);
	add("token_id_markup_preserves_literal_prose_and_reports_divergence", token_id_markup_preserves_literal_prose_and_reports_divergence);
	return suite.run(argc, argv);
}
