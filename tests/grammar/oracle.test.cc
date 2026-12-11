// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.json;
import engine.process;
import engine.testing;

namespace {

namespace grammar = engine::grammar;
namespace json = engine::json;
namespace process = engine::process;
namespace support = engine::grammar_support;
namespace t = engine::testing;

using Clock = std::chrono::steady_clock;
constexpr auto patience = std::chrono::milliseconds{10'000};

enum class TapeMode : std::uint8_t { Omit, Include };

[[nodiscard]] auto expected_tape_b64(std::string_view lark_text, std::string_view input) -> std::optional<std::string> {
	auto const compiled = grammar::compile_lark(lark_text);
	auto const tape = compiled ? grammar::extract_derivation_tape(*compiled, input, support::sha256_bytes(lark_text)) : std::nullopt;
	return tape ? std::optional{grammar::base64_encode(*tape)} : std::nullopt;
}

[[nodiscard]] auto make_request(std::string_view lark_text, std::span<std::string_view const> inputs, TapeMode tape) -> std::string {
	return json::encode([lark_text, inputs, tape](auto& out) {
		json::write_object(out, [lark_text, inputs, tape]<class O>(json::Members<O>& m) {
			m.string("lark", lark_text);
			m.array("inputs", [inputs](json::Elements<O>& list) {
				for (auto const input : inputs) { list.string(input); }
			});
			m.boolean("tape", tape == TapeMode::Include);
		});
	});
}

[[nodiscard]] auto run_oracle(std::span<std::string const> requests) -> std::optional<std::vector<std::string>> {
	auto script = std::string{"./engine_oracle_grammar <<'HADAL_ORACLE_EOF'\n"};
	for (auto const& req : requests) { script += req; script.push_back('\n'); }
	script += "HADAL_ORACLE_EOF\n";
	auto child = process::Child::spawn(std::filesystem::path{"/bin/sh"}, std::array<std::string, 2>{"-c", script});
	if (!child) { return std::nullopt; }
	auto lines = std::vector<std::string>{};
	auto const deadline = Clock::now() + patience;
	while (true) {
		auto read = child->read_line_until(deadline);
		if (!read || std::holds_alternative<process::Quiet>(*read)) { return std::nullopt; }
		if (std::holds_alternative<process::Closed>(*read)) { break; }
		lines.push_back(std::get<process::Line>(std::move(*read)).text);
	}
	auto const exit = child->wait_until(Clock::now() + patience);
	return exit && *exit == std::optional<process::Exit>{process::Exited{.status = 0}} ? std::optional{std::move(lines)} : std::nullopt;
}

auto ndjson_batch_protocol_end_to_end(t::Context& ctx) -> void {
	auto const arith = std::string_view{"start: expr\nexpr: expr \"+\" NUM | NUM\nNUM: /[0-9]+/\n"};
	auto const rollback = std::string_view{"start: (FLOAT | NUM | DOT | IDENT)+\nNUM: /[0-9]+/\nFLOAT: /[0-9]+\\.[0-9]+/\nDOT: /\\./\nIDENT: /[a-z]+/\n"};
	auto const leo = std::string_view{"start: \"a\" start | \"a\"\n"};
	auto const ambig = std::string_view{"start: expr\nexpr: expr \"+\" expr | NUM\nNUM: /[0-9]+/\n"};
	auto const long_a = std::string(5000, 'a');
	auto const fifty_a = std::string(50, 'a');

	auto const requests = std::vector<std::string>{
	    make_request(arith, std::array<std::string_view, 2>{"1+23", "1+"}, TapeMode::Include),
	    make_request(rollback, std::array<std::string_view, 2>{"12.foo", "12.34"}, TapeMode::Include),
	    make_request(leo, std::array<std::string_view, 2>{long_a, "b"}, TapeMode::Omit),
	    make_request(leo, std::array<std::string_view, 1>{fifty_a}, TapeMode::Include),
	    make_request(ambig, std::array<std::string_view, 1>{"1+2+3"}, TapeMode::Include),
	    make_request("root: \"a\"\n", std::array<std::string_view, 1>{"a"}, TapeMode::Include),
	    make_request("start: /a(?=b)/\n", std::array<std::string_view, 1>{"a"}, TapeMode::Omit),
	};
	auto const lines = run_oracle(requests);
	if (!lines) { ctx.fail("oracle process failed"); return; }
	if (!ctx.expect_eq(lines->size(), requests.size())) { return; }

	struct EntryCheck { bool accepted; std::optional<std::string> tape; };
	auto const check_compiled = [&](std::size_t line_idx, std::string_view lark_text, std::span<EntryCheck const> expected) {
		auto const doc = support::parse_json((*lines)[line_idx]);
		if (!ctx.expect(doc.has_value(), "valid JSON") || !doc) { return; }
		ctx.expect_eq(doc->bool_at("compiled"), std::optional<bool>{true});
		ctx.expect_eq(doc->string_at("sha256"), std::optional<std::string_view>{support::sha256_hex(lark_text)});
		auto const results = doc->array_at("results");
		if (!ctx.expect(results.has_value(), "results array") || !results || !ctx.expect_eq(results->size(), expected.size())) { return; }
		for (auto const [i, want] : std::views::enumerate(expected)) {
			auto const& item = (*results)[static_cast<std::size_t>(i)];
			ctx.expect_eq(item.bool_at("accepted"), std::optional<bool>{want.accepted});
			auto const got_tape = item.string_at("tapeBase64");
			if (want.tape) {
				ctx.expect_eq(got_tape, std::optional<std::string_view>{*want.tape});
			} else {
				ctx.expect(!got_tape.has_value(), "omits tapeBase64");
			}
		}
	};
	check_compiled(0, arith, std::array<EntryCheck, 2>{{{.accepted = true, .tape = expected_tape_b64(arith, "1+23")}, {.accepted = false, .tape = std::nullopt}}});
	check_compiled(1, rollback, std::array<EntryCheck, 2>{{{.accepted = true, .tape = expected_tape_b64(rollback, "12.foo")}, {.accepted = true, .tape = expected_tape_b64(rollback, "12.34")}}});
	check_compiled(2, leo, std::array<EntryCheck, 2>{{{.accepted = true, .tape = std::nullopt}, {.accepted = false, .tape = std::nullopt}}});
	check_compiled(3, leo, std::array<EntryCheck, 1>{{{.accepted = true, .tape = expected_tape_b64(leo, fifty_a)}}});
	check_compiled(4, ambig, std::array<EntryCheck, 1>{{{.accepted = true, .tape = expected_tape_b64(ambig, "1+2+3")}}});

	for (auto const& [idx, code] : std::to_array<std::pair<std::size_t, std::string_view>>({{5, "lark_no_start"}, {6, "regex_lookaround"}})) {
		if (auto const doc = support::parse_json((*lines)[idx]); ctx.expect(doc.has_value(), "refusal valid JSON") && doc) {
			ctx.expect_eq(doc->bool_at("compiled"), std::optional<bool>{false});
			ctx.expect_eq(doc->string_at("code"), std::optional<std::string_view>{code});
			auto const msg = doc->string_at("message");
			ctx.expect(msg.has_value() && !msg->empty(), "message non-empty");
		}
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "grammar.oracle", {t::test("ndjson_batch_protocol_end_to_end", ndjson_batch_protocol_end_to_end)});
}
