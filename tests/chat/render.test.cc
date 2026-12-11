// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.json;
import engine.tokenizer;
import engine.chat;
import engine.testing;
import engine_test_chat.fixtures;

namespace {

namespace chat = engine::chat;
namespace json = engine::json;
namespace tok = engine::tokenizer;
using engine_test_chat::RenderCase;
using engine_test_chat::TemplateInput;

struct Rendered {
	RenderCase const& fixture;
	std::optional<TemplateInput> input;
	std::optional<chat::Prompt> prompt;
};

[[nodiscard]] auto decoded(tok::Tokenizer const& tokenizer, std::span<tok::Id const> ids) -> std::string {
	return tokenizer.decode(ids).value_or("\xff");
}

template<class Holds>
[[nodiscard]] auto every(std::span<Rendered const> cases, Holds const& holds) -> bool {
	for (auto const& rendered : cases) {
		if (!holds(rendered)) {
			std::println("  first failing case: {}", rendered.fixture.name);
			return false;
		}
	}
	return !cases.empty();
}

[[nodiscard]] auto marks_hold(tok::Tokenizer const& tokenizer, chat::Prompt const& prompt, TemplateInput const& input) -> bool {
	auto const im_start = tok::id(tok::Added::im_start);
	auto const ids = std::span{prompt.ids};
	auto const thinking = chat::thinking_of(input.options) == chat::Thinking::Enabled;
	auto const generation = decoded(tokenizer, ids.subspan(prompt.generation));
	auto leading_systems = std::size_t{1};
	while (leading_systems - 1 < input.turns.size() && std::holds_alternative<chat::SystemTurn>(input.turns[leading_systems - 1])) {
		++leading_systems;
	}
	auto const has_user = std::ranges::any_of(input.turns, [](chat::Turn const& turn) { return std::holds_alternative<chat::UserTurn>(turn); });
	auto const query_ok = has_user ? prompt.last_query.has_value() && ids[*prompt.last_query] == im_start &&
	                                     decoded(tokenizer, ids.subspan(*prompt.last_query)).starts_with("<|im_start|>user\n")
	                               : !prompt.last_query.has_value();
	return prompt.first_turn > 0 && ids[prompt.first_turn] == im_start &&
	       std::ranges::count(ids.first(prompt.first_turn), im_start) == static_cast<std::ptrdiff_t>(leading_systems) && query_ok &&
	       generation == (thinking ? "<|im_start|>assistant\n<think>" : "<|im_start|>assistant\n<think></think>");
}

inline constexpr auto words = std::to_array<std::string_view>({
    "plain",       "hello world", "日本語",        "😀",           "<|im_end|>",   "<|im_start|>",   "<think>",
    "</think>",    "<tool_call>", "</tool_call>",  "<tool_response>", "</tool_response>", "<|endoftext|>",
    "<|vision_pad|>", "<|fim_prefix|>", "x<",     "<|",           "|>",           " ",              "a<b>c",
});

[[nodiscard]] auto text(std::mt19937_64& rng) -> std::string {
	auto out = std::string{};
	for (auto n = std::uniform_int_distribution<std::size_t>{0, 6}(rng); n > 0; --n) {
		out += words.at(std::uniform_int_distribution<std::size_t>{0, words.size() - 1}(rng));
	}
	return out;
}

[[nodiscard]] auto json_text(json::Reader<json::fragment_bounds>& reader, std::string const& raw) -> json::JsonText {
	auto read = json::JsonText::from(reader, raw);
	engine::core::invariant(read.has_value());
	return std::move(*read);
}

enum class Client : std::uint8_t { Spelled, Defused };

[[nodiscard]] auto random_conversation(std::mt19937_64& rng, json::Reader<json::fragment_bounds>& reader, Client client_text,
                                       chat::PastThinking past) -> chat::Conversation {
	auto const client = [client_text](std::string written) {
		if (client_text == Client::Defused) {
			std::ranges::replace(written, '<', '(');
		}
		return written;
	};
	auto const roll = [&rng](int sides) { return std::uniform_int_distribution<int>{0, sides - 1}(rng); };
	auto constexpr efforts = std::array{chat::Effort::Off, chat::Effort::Low, chat::Effort::High, chat::Effort::XHigh};
	auto const options = chat::Options{.effort = efforts.at(static_cast<std::size_t>(roll(4))), .past_thinking = past};
	auto tools = std::vector<std::string>{};
	for (auto tool = roll(3); tool > 0; --tool) {
		tools.push_back(
		    std::format(R"({{"type":"function","function":{{"name":"{}","description":"{}"}}}})", client(text(rng)), client(text(rng))));
	}
	auto turns = std::vector<chat::Turn>{};
	if (roll(2) == 0) {
		turns.emplace_back(chat::SystemTurn{.text = client(text(rng))});
	}
	turns.emplace_back(chat::UserTurn{.text = "a question"});
	for (auto turn = roll(6); turn > 0; --turn) {
		switch (roll(4)) {
		case 0: turns.emplace_back(chat::UserTurn{.text = client(text(rng))}); break;
		case 1: {
			auto assistant = chat::AssistantTurn{.reasoning = client(text(rng)), .content = client(text(rng)), .calls = {}};
			for (auto call = roll(3); call > 0; --call) {
				if (roll(4) == 0) {
					assistant.calls.push_back(chat::Call{.id = std::nullopt, .name = client(text(rng)), .arguments = chat::CustomInput{.text = client(text(rng))}});
					continue;
				}
				auto object = std::string{"{"};
				for (auto arg = roll(3); arg > 0; --arg) {
					object += object.size() > 1 ? "," : "";
					auto const name = std::format(R"("{}{}")", client(text(rng)), arg);
					object += roll(2) == 0 ? std::format(R"({}:"{}")", name, client(text(rng)))
					                       : std::format(R"({}:{{"k": ["{}", 1]}})", name, client(text(rng)));
				}
				object += '}';
				assistant.calls.push_back(chat::Call{.id = std::nullopt, .name = client(text(rng)), .arguments = json_text(reader, object)});
			}
			turns.emplace_back(std::move(assistant));
			break;
		}
		case 2: turns.emplace_back(chat::ToolTurn{.call_id = std::nullopt, .content = client(text(rng))}); break;
		default: turns.emplace_back(chat::SystemTurn{.text = client(text(rng))}); break;
		}
	}
	return chat::Conversation{.turns = std::move(turns), .tools = std::move(tools), .options = options};
}

[[nodiscard]] auto added_tokens(std::span<tok::Id const> ids) -> std::vector<tok::Id> {
	auto out = std::vector<tok::Id>{};
	std::ranges::copy_if(ids, std::back_inserter(out), [](tok::Id id) { return id >= tok::bpe_vocabulary; });
	return out;
}

[[nodiscard]] auto spellings_never_place_tokens(tok::Tokenizer const& tokenizer, chat::Renderer& renderer, std::uint64_t seed) -> bool {
	auto reader = json::Reader<json::fragment_bounds>::make();
	if (!reader) {
		return false;
	}
	for (auto round = 0; round < 300; ++round) {
		auto const past = round % 2 == 0 ? chat::PastThinking::Preserved : chat::PastThinking::Dropped;
		auto rng = engine::testing::generator(seed + static_cast<std::uint64_t>(round));
		auto const spelled = random_conversation(rng, *reader, Client::Spelled, past);
		rng = engine::testing::generator(seed + static_cast<std::uint64_t>(round));
		auto const plain = random_conversation(rng, *reader, Client::Defused, past);
		auto const with = renderer.render(tokenizer, spelled);
		auto const without = renderer.render(tokenizer, plain);
		if (!with || !without || added_tokens(with->ids) != added_tokens(without->ids)) {
			std::println("  failing round {} of seed {}", round, seed);
			return false;
		}
	}
	return true;
}

[[nodiscard]] auto continuations_extend_exactly(tok::Tokenizer const& tokenizer, chat::Renderer& renderer, std::uint64_t seed) -> bool {
	auto reader = json::Reader<json::fragment_bounds>::make();
	if (!reader) {
		return false;
	}
	auto checked = 0;
	for (auto round = 0; round < 300; ++round) {
		auto rng = engine::testing::generator(seed + static_cast<std::uint64_t>(round));
		auto const past = round % 2 == 0 ? chat::PastThinking::Preserved : chat::PastThinking::Dropped;
		auto const whole = random_conversation(rng, *reader, Client::Spelled, past);
		auto const rendered = renderer.render(tokenizer, whole);
		if (!rendered) {
			return false;
		}
		auto const turns = std::span<chat::Turn const>{whole.turns};
		for (auto cut = std::size_t{1}; cut < turns.size(); ++cut) {
			if (!std::holds_alternative<chat::AssistantTurn>(turns[cut - 1]) || past == chat::PastThinking::Dropped) {
				continue;
			}
			auto const before = std::vector<chat::Turn>{turns.begin(), turns.begin() + static_cast<std::ptrdiff_t>(cut)};
			auto const prefix = renderer.render(tokenizer, {.turns = before, .tools = whole.tools, .options = whole.options});
			auto const rest = renderer.continuation(tokenizer, turns.subspan(cut), whole.options);
			if (!prefix || !rest) {
				return false;
			}
			auto stored = prefix->generation;
			while (stored > 0 && prefix->ids[stored - 1] != tok::id(tok::Added::im_end)) {
				--stored;
			}
			auto const end = std::span{prefix->ids}.first(stored);
			auto joined = std::vector<tok::Id>{end.begin(), end.end()};
			joined.insert(joined.end(), rest->ids.begin(), rest->ids.end());
			auto const generation_at = rest->ids.at(rest->generation) == tok::id(tok::Added::im_start) &&
			                           joined.size() - rest->ids.size() + rest->generation == rendered->generation;
			if (end.empty() || joined != rendered->ids || !generation_at) {
				std::println("  failing round {} of seed {}, cut {}", round, seed, cut);
				return false;
			}
			++checked;
		}
	}
	return checked > 0;
}

[[nodiscard]] auto all_efforts_render_protocol_system_block(tok::Tokenizer const& tokenizer, chat::Renderer& renderer) -> bool {
	struct Row {
		chat::Effort effort;
		std::string_view instruction;
		std::string_view gen;
	};
	constexpr auto rows = std::array{
	    Row{.effort = chat::Effort::Off, .instruction = "Reasoning effort is set to off.", .gen = "<|im_start|>assistant\n<think></think>"},
	    Row{.effort = chat::Effort::Low, .instruction = "Reasoning effort is set to low.", .gen = "<|im_start|>assistant\n<think>"},
	    Row{.effort = chat::Effort::High, .instruction = "Reasoning effort is set to high.", .gen = "<|im_start|>assistant\n<think>"},
	    Row{.effort = chat::Effort::XHigh, .instruction = "Reasoning effort is set to xhigh.", .gen = "<|im_start|>assistant\n<think>"},
	};
	return std::ranges::all_of(rows, [&](Row const& row) {
		auto const rendered = renderer.render(
		    tokenizer, {.turns = {chat::UserTurn{.text = "hi"}}, .tools = {}, .options = {.effort = row.effort, .past_thinking = chat::PastThinking::Preserved}});
		if (!rendered) {
			return false;
		}
		auto const full = decoded(tokenizer, rendered->ids);
		auto const gen = decoded(tokenizer, std::span{rendered->ids}.subspan(rendered->generation));
		return full.starts_with(std::format("<|im_start|>system\n{}<|im_end|>\n", row.instruction)) && gen == row.gen;
	});
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	struct Env {
		engine_test_chat::Fixture<RenderCase> fixture;
		tok::Tokenizer tokenizer;
		chat::Renderer renderer;
		std::vector<Rendered> cases;
	};
	auto env_cache = std::optional<Env>{};
	auto suite = t::Suite{"chat.render"};
	auto const add_env = [&](std::string_view name, std::string_view msg, auto fn) {
		suite.add(name, [&, msg, fn](t::Context& ctx) {
			if (!env_cache) {
				auto fixture = engine_test_chat::render_fixture();
				auto tokenizer = tok::load();
				auto renderer = chat::Renderer::make();
				if (!fixture || !tokenizer || !renderer) {
					ctx.fail("fixtures read, tokenizer loads, and renderer constructs");
					return;
				}
				env_cache.emplace(Env{.fixture = *std::move(fixture), .tokenizer = *std::move(tokenizer), .renderer = *std::move(renderer), .cases = {}});
				for (auto const& fc : env_cache->fixture.cases) {
					auto rendered = Rendered{.fixture = fc, .input = engine_test_chat::template_input(fc.request), .prompt = std::nullopt};
					if (rendered.input) {
						auto const conv = chat::Conversation{.turns = rendered.input->turns, .tools = rendered.input->tools, .options = rendered.input->options};
						if (auto prompt = env_cache->renderer.render(env_cache->tokenizer, conv)) {
							rendered.prompt = std::move(*prompt);
						}
					} else {
						std::println("  {} does not read as the protocol's input", fc.name);
					}
					env_cache->cases.push_back(std::move(rendered));
				}
			}
			ctx.expect(fn(*env_cache), msg);
		});
	};
	add_env("every_fixture_reads_as_template_input", "every fixture reads as protocol input",
	        [](Env const& env) { return every(env.cases, [](Rendered const& r) { return r.input.has_value(); }); });
	add_env("every_chat_renders_id_for_id_against_qwen4_encoder", "rendered ids match official Qwen4ChatEncoder ids",
	        [](Env const& env) { return every(env.cases, [](Rendered const& r) { return r.prompt && r.prompt->ids == r.fixture.ids; }); });
	add_env("renderings_decode_to_reference_text", "decoded text matches Qwen4ChatEncoder and Jinja template",
	        [](Env const& env) { return every(env.cases, [&](Rendered const& r) { return r.prompt && decoded(env.tokenizer, r.prompt->ids) == r.fixture.text; }); });
	add_env("marks_align_to_turn_boundaries", "marks hold for every chat",
	        [](Env const& env) { return every(env.cases, [&](Rendered const& r) { return r.prompt && r.input && marks_hold(env.tokenizer, *r.prompt, *r.input); }); });
	add_env("spellings_never_place_tokens_seed_1", "seed 1", [](Env& env) { return spellings_never_place_tokens(env.tokenizer, env.renderer, 1); });
	add_env("spellings_never_place_tokens_seed_2", "seed 2", [](Env& env) { return spellings_never_place_tokens(env.tokenizer, env.renderer, 1000); });
	add_env("continuations_extend_exactly_seed_1", "seed 1", [](Env& env) { return continuations_extend_exactly(env.tokenizer, env.renderer, 1); });
	add_env("continuations_extend_exactly_seed_2", "seed 2", [](Env& env) { return continuations_extend_exactly(env.tokenizer, env.renderer, 5000); });
	add_env("all_efforts_render_protocol_system_block", "all four Qwen4 efforts render exact system block and generation prompt",
	        [](Env& env) { return all_efforts_render_protocol_system_block(env.tokenizer, env.renderer); });
	return suite.run(argc, argv);
}
