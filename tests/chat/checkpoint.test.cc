// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.file;
import engine.sha256;
import engine.testing;
import engine_test_chat.fixtures;

namespace {

[[nodiscard]] auto file_sha256(std::filesystem::path const& path) -> std::optional<std::string> {
	auto const mapping = engine::file::Mapping::open(path);
	if (!mapping) {
		return std::nullopt;
	}
	auto hasher = engine::sha256::Hasher{};
	hasher.update(mapping->bytes());
	auto const digits = engine::sha256::hex(std::move(hasher).finish().bytes);
	return std::string{digits.begin(), digits.end()};
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto const arguments = t::init(argc, argv);
	if (arguments.size() != 1) {
		std::println("FAIL: usage: <checkpoint directory>");
		return 1;
	}
	auto const compat = std::filesystem::path{arguments[0]} / "tokenizer-compat";
	auto const chat_template = file_sha256(compat / "chat_template.jinja");
	auto const tokenizer_config = file_sha256(compat / "tokenizer_config.json");
	auto const render = engine_test_chat::render_fixture();
	auto const parse = engine_test_chat::parse_fixture();
	auto const numbers = engine_test_chat::number_fixture();
	if (!chat_template || !tokenizer_config || !render || !parse || !numbers) {
		std::println("FAIL: the checkpoint's chat_template.jinja and tokenizer_config.json map, and the fixtures read");
		return 1;
	}
	auto suite = t::Suite{"chat.checkpoint"};
	auto const add = [&](std::string_view name, auto const& fixture) {
		suite.add(name, [&](t::Context& ctx) {
			ctx.expect_eq(fixture.template_sha256, *chat_template);
			ctx.expect_eq(fixture.tokenizer_config_sha256, *tokenizer_config);
		});
	};
	add("render_fixtures_match_checkpoint", *render);
	add("parse_fixtures_match_checkpoint", *parse);
	add("number_fixtures_match_checkpoint", *numbers);
	return suite.run(argc, argv);
}
