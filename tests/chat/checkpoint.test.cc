// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.file;
import engine.sha256;
import engine.testing;
import engine_test_chat.fixtures;

namespace {

/** The lowercase hex SHA-256 of a checkpoint file, or nothing when it does not map. */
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
	auto const directory = std::filesystem::path{arguments[0]};
	auto const chat_template = file_sha256(directory / "chat_template.jinja");
	auto const tokenizer_config = file_sha256(directory / "tokenizer_config.json");
	auto const render = engine_test_chat::render_fixture();
	auto const parse = engine_test_chat::parse_fixture();
	auto const numbers = engine_test_chat::number_fixture();
	if (!chat_template || !tokenizer_config || !render || !parse || !numbers) {
		std::println("FAIL: the checkpoint's chat_template.jinja and tokenizer_config.json map, and the fixtures read");
		return 1;
	}
	auto suite = t::Suite{"chat.checkpoint"};
	suite.add("render_fixtures_match_checkpoint", [&](t::Context& ctx) {
		ctx.expect_eq(render->template_sha256, *chat_template);
		ctx.expect_eq(render->tokenizer_config_sha256, *tokenizer_config);
	});
	suite.add("parse_fixtures_match_checkpoint", [&](t::Context& ctx) {
		ctx.expect_eq(parse->template_sha256, *chat_template);
		ctx.expect_eq(parse->tokenizer_config_sha256, *tokenizer_config);
	});
	suite.add("number_fixtures_match_checkpoint", [&](t::Context& ctx) {
		ctx.expect_eq(numbers->template_sha256, *chat_template);
		ctx.expect_eq(numbers->tokenizer_config_sha256, *tokenizer_config);
	});
	return suite.run(argc, argv);
}
