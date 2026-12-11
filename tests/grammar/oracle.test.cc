// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.json;
import engine.process;
import engine.sha256;
import engine.testing;

namespace {

namespace core = engine::core;
namespace grammar = engine::grammar;
namespace json = engine::json;
namespace process = engine::process;
namespace sha256 = engine::sha256;
namespace support = engine::grammar_support;
namespace t = engine::testing;

using Clock = std::chrono::steady_clock;

constexpr auto patience = std::chrono::milliseconds{10'000};

[[nodiscard]] auto sha256_bytes(std::string_view text) -> std::array<std::uint8_t, 32> {
	auto const digest = sha256::digest(text);
	auto out = std::array<std::uint8_t, 32>{};
	std::ranges::transform(digest.bytes, out.begin(), [](std::byte b) { return std::to_integer<std::uint8_t>(b); });
	return out;
}

[[nodiscard]] auto sha256_hex(std::string_view text) -> std::string {
	auto const digest = sha256::digest(text);
	auto const chars = sha256::hex(digest.bytes);
	return std::string{chars.data(), chars.size()};
}

[[nodiscard]] auto expected_tape_b64(std::string_view lark_text, std::string_view input) -> std::optional<std::string> {
	auto const compiled = grammar::compile_lark(lark_text);
	if (!compiled) {
		return std::nullopt;
	}
	auto const tape = grammar::extract_derivation_tape(*compiled, input, sha256_bytes(lark_text));
	if (!tape) {
		return std::nullopt;
	}
	return grammar::base64_encode(*tape);
}

[[nodiscard]] auto bool_field(support::Json const& obj, std::string_view name) -> std::optional<bool> {
	auto const found = obj.find(name);
	if (!found) {
		return std::nullopt;
	}
	auto const held = core::alternative<bool>(found->held);
	return held ? std::optional<bool>{*held} : std::nullopt;
}

[[nodiscard]] auto string_field(support::Json const& obj, std::string_view name) -> std::optional<std::string> {
	auto const found = obj.find(name);
	if (!found) {
		return std::nullopt;
	}
	auto const held = core::alternative<std::string>(found->held);
	return held ? std::optional<std::string>{*held} : std::nullopt;
}

[[nodiscard]] auto array_field(support::Json const& obj, std::string_view name) -> std::optional<std::vector<support::Json> const&> {
	auto const found = obj.find(name);
	if (!found) {
		return std::nullopt;
	}
	return core::alternative<std::vector<support::Json>>(found->held);
}

[[nodiscard]] auto make_request(std::string_view lark_text, std::span<std::string_view const> inputs, bool tape) -> std::string {
	return json::encode([lark_text, inputs, tape](auto& out) {
		json::write_object(out, [lark_text, inputs, tape]<class O>(json::Members<O>& members) {
			members.string("lark", lark_text);
			members.array("inputs", [inputs](json::Elements<O>& list) {
				for (auto const input : inputs) {
					list.string(input);
				}
			});
			members.boolean("tape", tape);
		});
	});
}

[[nodiscard]] auto run_oracle(std::span<std::string const> requests) -> std::optional<std::vector<std::string>> {
	// Write requests via a quoted heredoc in sh so one persistent oracle process handles the entire NDJSON batch.
	auto script = std::string{"./engine_oracle_grammar <<'HADAL_ORACLE_EOF'\n"};
	for (auto const& req : requests) {
		script += req;
		script.push_back('\n');
	}
	script += "HADAL_ORACLE_EOF\n";
	auto const args = std::array<std::string, 2>{"-c", script};
	auto child = process::Child::spawn(std::filesystem::path{"/bin/sh"}, args);
	if (!child) {
		return std::nullopt;
	}
	auto lines = std::vector<std::string>{};
	auto const deadline = Clock::now() + patience;
	while (true) {
		auto read = child->read_line_until(deadline);
		if (!read || std::holds_alternative<process::Quiet>(*read)) {
			return std::nullopt;
		}
		if (std::holds_alternative<process::Closed>(*read)) {
			break;
		}
		lines.push_back(std::get<process::Line>(std::move(*read)).text);
	}
	auto const exit = child->wait_until(Clock::now() + patience);
	if (!exit || *exit != std::optional<process::Exit>{process::Exited{.status = 0}}) {
		return std::nullopt;
	}
	return lines;
}

auto ndjson_batch_protocol_end_to_end(t::Context& ctx) -> void {
	auto const arith_lark = std::string_view{"start: expr\nexpr: expr \"+\" NUM | NUM\nNUM: /[0-9]+/\n"};
	auto const rollback_lark = std::string_view{
	    "start: (FLOAT | NUM | DOT | IDENT)+\nNUM: /[0-9]+/\nFLOAT: /[0-9]+\\.[0-9]+/\nDOT: /\\./\nIDENT: /[a-z]+/\n"};
	auto const leo_lark = std::string_view{"start: \"a\" start | \"a\"\n"};
	auto const ambig_lark = std::string_view{"start: expr\nexpr: expr \"+\" expr | NUM\nNUM: /[0-9]+/\n"};
	auto const long_a = std::string(5000, 'a');
	auto const fifty_a = std::string(50, 'a');

	auto const arith_inputs = std::array<std::string_view, 2>{"1+23", "1+"};
	auto const rollback_inputs = std::array<std::string_view, 2>{"12.foo", "12.34"};
	auto const leo_no_tape_inputs = std::array<std::string_view, 2>{long_a, "b"};
	auto const leo_tape_inputs = std::array<std::string_view, 1>{fifty_a};
	auto const ambig_inputs = std::array<std::string_view, 1>{"1+2+3"};
	auto const empty_inputs = std::array<std::string_view, 1>{"a"};

	auto const requests = std::vector<std::string>{
	    make_request(arith_lark, arith_inputs, true),
	    make_request(rollback_lark, rollback_inputs, true),
	    make_request(leo_lark, leo_no_tape_inputs, false),
	    make_request(leo_lark, leo_tape_inputs, true),
	    make_request(ambig_lark, ambig_inputs, true),
	    make_request("root: \"a\"\n", empty_inputs, true),
	    make_request("start: /a(?=b)/\n", empty_inputs, false),
	};

	auto const lines = run_oracle(requests);
	if (!lines) {
		ctx.fail("oracle process failed");
		return;
	}
	if (!ctx.expect_eq(lines->size(), requests.size())) {
		return;
	}

	// Line 0: arithmetic grammar with tape=true (one accepted, one rejected).
	if (auto const doc = support::parse_json((*lines)[0]); ctx.expect(doc.has_value(), "line 0 valid JSON") && doc) {
		ctx.expect_eq(bool_field(*doc, "compiled"), std::optional<bool>{true});
		ctx.expect_eq(string_field(*doc, "sha256"), std::optional<std::string>{sha256_hex(arith_lark)});
		auto const results = array_field(*doc, "results");
		if (ctx.expect(results.has_value(), "line 0 results") && results && ctx.expect_eq(results->size(), std::size_t{2})) {
			ctx.expect_eq(bool_field((*results)[0], "accepted"), std::optional<bool>{true});
			ctx.expect_eq(string_field((*results)[0], "tapeBase64"), expected_tape_b64(arith_lark, "1+23"));
			ctx.expect_eq(bool_field((*results)[1], "accepted"), std::optional<bool>{false});
			ctx.expect(!(*results)[1].find("tapeBase64").has_value(), "rejected omits tapeBase64");
		}
	}

	// Line 1: bounded lexer rollback (`12.foo` and `12.34`) with tape=true.
	if (auto const doc = support::parse_json((*lines)[1]); ctx.expect(doc.has_value(), "line 1 valid JSON") && doc) {
		auto const results = array_field(*doc, "results");
		if (ctx.expect(results.has_value(), "line 1 results") && results && ctx.expect_eq(results->size(), std::size_t{2})) {
			ctx.expect_eq(bool_field((*results)[0], "accepted"), std::optional<bool>{true});
			ctx.expect_eq(string_field((*results)[0], "tapeBase64"), expected_tape_b64(rollback_lark, "12.foo"));
			ctx.expect_eq(bool_field((*results)[1], "accepted"), std::optional<bool>{true});
			ctx.expect_eq(string_field((*results)[1], "tapeBase64"), expected_tape_b64(rollback_lark, "12.34"));
		}
	}

	// Line 2: 5000-element Leo right-recursion with tape=false omits tapeBase64.
	if (auto const doc = support::parse_json((*lines)[2]); ctx.expect(doc.has_value(), "line 2 valid JSON") && doc) {
		auto const results = array_field(*doc, "results");
		if (ctx.expect(results.has_value(), "line 2 results") && results && ctx.expect_eq(results->size(), std::size_t{2})) {
			ctx.expect_eq(bool_field((*results)[0], "accepted"), std::optional<bool>{true});
			ctx.expect(!(*results)[0].find("tapeBase64").has_value(), "tape=false omits tapeBase64");
			ctx.expect_eq(bool_field((*results)[1], "accepted"), std::optional<bool>{false});
		}
	}

	// Line 3: 50-element Leo right-recursion with tape=true matches direct extractor.
	if (auto const doc = support::parse_json((*lines)[3]); ctx.expect(doc.has_value(), "line 3 valid JSON") && doc) {
		auto const results = array_field(*doc, "results");
		if (ctx.expect(results.has_value(), "line 3 results") && results && ctx.expect_eq(results->size(), std::size_t{1})) {
			ctx.expect_eq(bool_field((*results)[0], "accepted"), std::optional<bool>{true});
			ctx.expect_eq(string_field((*results)[0], "tapeBase64"), expected_tape_b64(leo_lark, fifty_a));
		}
	}

	// Line 4: ambiguous grammar returns ambiguous tape (flags=0, 44 bytes -> 60 base64 chars).
	if (auto const doc = support::parse_json((*lines)[4]); ctx.expect(doc.has_value(), "line 4 valid JSON") && doc) {
		auto const results = array_field(*doc, "results");
		if (ctx.expect(results.has_value(), "line 4 results") && results && ctx.expect_eq(results->size(), std::size_t{1})) {
			ctx.expect_eq(bool_field((*results)[0], "accepted"), std::optional<bool>{true});
			ctx.expect_eq(string_field((*results)[0], "tapeBase64"), expected_tape_b64(ambig_lark, "1+2+3"));
		}
	}

	// Line 5: compile refusal (missing start).
	if (auto const doc = support::parse_json((*lines)[5]); ctx.expect(doc.has_value(), "line 5 valid JSON") && doc) {
		ctx.expect_eq(bool_field(*doc, "compiled"), std::optional<bool>{false});
		ctx.expect_eq(string_field(*doc, "code"), std::optional<std::string>{"lark_no_start"});
		auto const msg = string_field(*doc, "message");
		ctx.expect(msg.has_value() && !msg->empty(), "line 5 message non-empty");
	}

	// Line 6: compile refusal (regex lookaround).
	if (auto const doc = support::parse_json((*lines)[6]); ctx.expect(doc.has_value(), "line 6 valid JSON") && doc) {
		ctx.expect_eq(bool_field(*doc, "compiled"), std::optional<bool>{false});
		ctx.expect_eq(string_field(*doc, "code"), std::optional<std::string>{"regex_lookaround"});
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "grammar.oracle",
	              {
	                  t::test("ndjson_batch_protocol_end_to_end", ndjson_batch_protocol_end_to_end),
	              });
}
