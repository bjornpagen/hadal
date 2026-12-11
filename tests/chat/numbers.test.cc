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
using engine_test_chat::NumberCase;

[[nodiscard]] auto written_numbers(std::span<NumberCase const> cases) -> std::optional<std::vector<std::string>> {
	auto reader = json::Reader<json::fragment_bounds>::make();
	auto renderer = chat::Renderer::make();
	auto const tokenizer = tok::load();
	if (!reader || !renderer || !tokenizer) {
		return std::nullopt;
	}
	auto object = std::string{"{"};
	for (auto const [index, number] : std::views::enumerate(cases)) {
		if (!json::JsonText::from(*reader, number.literal)) {
			std::println("  {} does not read", number.literal);
			return std::nullopt;
		}
		object += std::format(R"({}"x{}": {})", index > 0 ? ", " : "", index, number.literal);
	}
	object += '}';
	auto arguments = json::JsonText::from(*reader, object);
	if (!arguments) {
		return std::nullopt;
	}
	auto const conv = chat::Conversation{
	    .turns = {chat::UserTurn{.text = "q"},
	              chat::AssistantTurn{.reasoning = {}, .content = {}, .calls = {chat::Call{.id = std::nullopt, .name = "f", .arguments = std::move(*arguments)}}}},
	    .tools = {},
	    .options = {.effort = chat::Effort::High, .past_thinking = chat::PastThinking::Preserved},
	};
	auto const prompt = renderer->render(*tokenizer, conv);
	auto const text = prompt ? tokenizer->decode(prompt->ids) : std::unexpected(tok::DecodeError{.id = 0});
	if (!text) {
		return std::nullopt;
	}
	auto out = std::vector<std::string>{};
	for (auto index = std::size_t{0}; index < cases.size(); ++index) {
		auto const open = std::format("<parameter=x{}>\n", index);
		auto const begin = text->find(open);
		auto const end = begin == std::string::npos ? begin : text->find("\n</parameter>", begin);
		if (end == std::string::npos) {
			return std::nullopt;
		}
		out.push_back(text->substr(begin + open.size(), end - begin - open.size()));
	}
	return out;
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto suite = t::Suite{"chat.numbers"};
	suite.add("in_range_literals_match_python_json_dumps", [](t::Context& ctx) {
		auto const fixture = engine_test_chat::number_fixture();
		if (!fixture || fixture->cases.empty()) {
			ctx.fail("number fixtures read");
			return;
		}
		auto in_range = fixture->cases | std::views::filter([](NumberCase const& n) { return n.dumps.has_value(); }) |
		                std::ranges::to<std::vector<NumberCase>>();
		auto const written = written_numbers(in_range);
		if (!written) {
			ctx.fail("in-range number literals render");
			return;
		}
		for (auto const [index, number] : std::views::enumerate(in_range)) {
			if (!ctx.expect_eq(written->at(static_cast<std::size_t>(index)), number.dumps.value_or(""))) {
				return;
			}
		}
	});
	suite.add("out_of_range_literals_refused", [](t::Context& ctx) {
		auto const fixture = engine_test_chat::number_fixture();
		auto reader = json::Reader<json::fragment_bounds>::make();
		if (!fixture || fixture->cases.empty() || !reader) {
			ctx.fail("number fixtures read and reader constructs");
			return;
		}
		auto const out_of_range = fixture->cases | std::views::filter([](NumberCase const& n) { return !n.dumps.has_value(); }) |
		                          std::ranges::to<std::vector<NumberCase>>();
		ctx.expect(!out_of_range.empty(), "out-of-range cases present");
		ctx.expect(std::ranges::all_of(out_of_range, [&](NumberCase const& n) { return !json::JsonText::from(*reader, n.literal); }),
		           "overflowing literals refused before template");
	});
	return suite.run(argc, argv);
}
