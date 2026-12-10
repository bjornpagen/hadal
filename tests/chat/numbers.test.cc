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

/**
 * Renders every in-range literal as an argument of one past tool call and reads back what the prompt holds for each:
 * the text the template's `tojson` wrote. Nothing when a literal does not read or the chat does not render.
 */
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
	auto turns = std::vector<chat::Turn>{
	    chat::UserTurn{.text = "q"},
	    chat::AssistantTurn{.reasoning = {}, .content = {}, .calls = {chat::Call{.name = "f", .arguments = std::move(*arguments)}}},
	};
	auto const conversation = chat::Conversation::make(
	    std::move(turns), {}, chat::Options{.thinking = chat::Thinking::Enabled, .effort = chat::Effort::XHigh, .past_thinking = chat::PastThinking::Preserved});
	if (!conversation) {
		return std::nullopt;
	}
	auto const prompt = renderer->render(*tokenizer, *conversation);
	if (!prompt) {
		return std::nullopt;
	}
	auto const text = tokenizer->decode(prompt->ids);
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

[[nodiscard]] auto out_of_range_refused(std::span<NumberCase const> cases) -> bool {
	auto reader = json::Reader<json::fragment_bounds>::make();
	return reader && std::ranges::all_of(cases, [&](NumberCase const& number) {
		       return !json::JsonText::from(*reader, number.literal);
	       });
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
		auto in_range = std::vector<NumberCase>{};
		for (auto const& number : fixture->cases) {
			if (number.dumps) {
				in_range.push_back(number);
			}
		}
		auto const written = written_numbers(in_range);
		if (!written) {
			ctx.fail("in-range number literals render");
			return;
		}
		for (auto const [index, number] : std::views::enumerate(in_range)) {
			auto const& wrote = written->at(static_cast<std::size_t>(index));
			if (!ctx.expect_eq(wrote, number.dumps.value_or(""))) {
				return;
			}
		}
	});
	suite.add("out_of_range_literals_refused", [](t::Context& ctx) {
		auto const fixture = engine_test_chat::number_fixture();
		if (!fixture || fixture->cases.empty()) {
			ctx.fail("number fixtures read");
			return;
		}
		auto out_of_range = std::vector<NumberCase>{};
		for (auto const& number : fixture->cases) {
			if (!number.dumps) {
				out_of_range.push_back(number);
			}
		}
		ctx.expect(!out_of_range.empty(), "out-of-range cases present");
		ctx.expect(out_of_range_refused(out_of_range), "overflowing literals refused before template");
	});
	return suite.run(argc, argv);
}
