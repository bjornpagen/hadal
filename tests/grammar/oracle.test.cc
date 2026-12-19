// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.grammar_support;
import engine.json;
import engine.process;
import engine.testing;

namespace {

namespace json = engine::json;
namespace process = engine::process;
namespace support = engine::grammar_support;
namespace t = engine::testing;

using Clock = std::chrono::steady_clock;
constexpr auto patience = std::chrono::milliseconds{10'000};

[[nodiscard]] auto make_request(std::string_view lark_text, std::span<std::string_view const> inputs) -> std::string {
	return json::encode([lark_text, inputs](auto& out) {
		json::write_object(out, [lark_text, inputs]<class O>(json::Members<O>& m) {
			m.string("lark", lark_text);
			m.array("inputs", [inputs](json::Elements<O>& list) {
				for (auto const input : inputs) { list.string(input); }
			});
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
	    make_request(arith, std::array<std::string_view, 2>{"1+23", "1+"}),
	    make_request(rollback, std::array<std::string_view, 2>{"12.foo", "12.34"}),
	    make_request(leo, std::array<std::string_view, 2>{long_a, "b"}),
	    make_request(leo, std::array<std::string_view, 1>{fifty_a}),
	    make_request(ambig, std::array<std::string_view, 1>{"1+2+3"}),
	    make_request("root: \"a\"\n", std::array<std::string_view, 1>{"a"}),
	    make_request("start: /a(?=b)/\n", std::array<std::string_view, 1>{"a"}),
	    std::format(R"({{"typecomb_hex":"{}","inputs":["","aa","aabb","abx","abxx","ab","ab","a",""]}})", support::balanced_hex),
	    R"({"typecomb_hex":"54434231","inputs":[]})",
	    R"({"typecomb_hex":"00","lark":"start","inputs":[]})",
	    R"({"lark":"start: \"猫\"","inputs_hex":["e7","e78c","e78cab","e700"]})",
	};
	auto const lines = run_oracle(requests);
	if (!lines) { ctx.fail("oracle process failed"); return; }
	if (!ctx.expect_eq(lines->size(), requests.size())) { return; }

	auto const check_compiled = [&](std::size_t line_idx, std::string_view lark_text, std::span<bool const> expected) {
		auto const doc = support::parse_json((*lines)[line_idx]);
		if (!ctx.expect(doc.has_value(), "valid JSON") || !doc) { return; }
		ctx.expect_eq(doc->bool_at("compiled"), std::optional<bool>{true});
		ctx.expect_eq(doc->string_at("sha256"), std::optional<std::string_view>{support::sha256_hex(lark_text)});
		auto const results = doc->array_at("results");
		if (!ctx.expect(results.has_value(), "results array") || !results || !ctx.expect_eq(results->size(), expected.size())) { return; }
		for (auto const [i, want] : std::views::enumerate(expected)) {
			auto const& item = (*results)[static_cast<std::size_t>(i)];
			ctx.expect_eq(item.bool_at("accepted"), std::optional<bool>{want});
			auto const next = item.array_at("next");
			if (ctx.expect(next.has_value(), "legal next bytes") && next) {
				auto const eos = std::ranges::any_of(*next, [](auto const& elem) {
					return elem.int_at({}) == support::byte_end;
				});
				ctx.expect_eq(eos, want);
			}
		}
	};
	check_compiled(0, arith, std::array{true, false});
	check_compiled(1, rollback, std::array{true, true});
	check_compiled(2, leo, std::array{true, false});
	check_compiled(3, leo, std::array{true});
	check_compiled(4, ambig, std::array{true});

	check_compiled(7, support::unhex(support::balanced_hex), std::array{true, false, true, false, false, true, true, false, true});
	check_compiled(10, R"(start: "猫")", std::array{false, false, true, false});
	if (auto const doc = support::parse_json((*lines)[10]); doc) {
		ctx.expect_eq(doc->int_at({"results", 0UZ, "next", 0UZ}), std::optional<std::int64_t>{0x8c});
		ctx.expect_eq(doc->int_at({"results", 1UZ, "next", 0UZ}), std::optional<std::int64_t>{0xab});
	}
	for (auto const& [idx, code] : std::to_array<std::pair<std::size_t, std::string_view>>({{5, "lark_no_start"}, {6, "regex_lookaround"}, {8, "typecomb_invalid"}, {9, "invalid_request"}})) {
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
