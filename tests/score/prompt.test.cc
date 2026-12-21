// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.chat;
import engine.hadal;
import engine.model;
import engine.testing;
import engine.tokenizer;

namespace {

namespace h = engine::hadal;
namespace t = engine::testing;
namespace chat = engine::chat;

auto lengths(t::Context& ctx) -> void {
	auto cfg = h::BenchConfig{};
	cfg.model = h::model_id;
	cfg.max_tokens = h::provisional_prefill_output_tokens;
	auto const capacity = engine::model::max_positions - cfg.max_tokens;
	auto const task = std::string_view{"Reply with the single word OK."};
	ctx.expect(!h::sized_prompt(cfg, capacity + 1, 0, task), "last reply token must fit");
	ctx.expect(!h::sized_prompt(cfg, 1, 0, task), "framing alone cannot fit");
	auto tokenizer = engine::tokenizer::load();
	auto renderer = chat::Renderer::make();
	if (!ctx.expect(tokenizer && renderer, "local tokenizer and chat renderer")) { return; }
	auto text = h::sized_prompt(cfg, capacity, 3, task);
	if (!ctx.expect(text.has_value(), text ? "" : text.error().message)) { return; }
	ctx.expect(text->ends_with(task), "full task survives padding");
	auto const prompt = renderer->render(*tokenizer, {.turns = {chat::UserTurn{.text = std::move(*text)}}, .tools = {},
	                                                .options = {.effort = chat::Effort::Off, .past_thinking = chat::PastThinking::Preserved}});
	ctx.expect(prompt && prompt->ids.size() == capacity, "full-context prompt includes template and reply allowance");
}

auto replay(t::Context& ctx) -> void {
	auto cfg = h::BenchConfig{};
	cfg.model = h::model_id;
	cfg.max_tokens = h::provisional_repeat_output_tokens;
	cfg.mode = h::Mode::RepeatCheck;
	cfg.workload = h::WorkloadKind::GrammarTool;
	for (auto const api : {h::ApiEndpoint::ChatCompletions, h::ApiEndpoint::Responses}) {
		cfg.api = api;
		auto const task = std::string_view{"Schedule a persistent kernel."};
		auto const a = h::sized_prompt(cfg, h::published_repeat_lengths.front(), 0, task);
		auto const b = h::sized_prompt(cfg, h::published_repeat_lengths.front(), 1, task);
		ctx.expect(a && b && *a != *b, "wire tool definition fits both endpoints and nonces vary");
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "score_prompt", {t::test("full_context", lengths), t::test("replay", replay)});
}
