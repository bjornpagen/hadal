// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.testing;

namespace {

namespace grammar = engine::grammar;
namespace support = engine::grammar_support;
namespace t = engine::testing;

using Texts = std::vector<std::string_view>;

[[nodiscard]] auto behaves(grammar::Vocabulary const& bytes, std::string_view schema, Texts const& accepted, Texts const& rejected) -> bool {
	return support::check_behaves(grammar::compile_schema(schema), bytes, accepted, rejected);
}

[[nodiscard]] auto weight(std::uint8_t byte, double urgency) -> double {
	if (byte == '"' || byte == '}' || byte == ']') { return 4.0 + (40.0 * urgency); }
	if (byte == ',' || byte == ':' || byte == '{' || byte == '[') { return 4.0; }
	if ((byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'z') || byte == '-' || byte == '.') { return 2.0; }
	if (byte == ' ' || byte == '\n') { return 0.5; }
	return byte < 0x80 ? 0.3 : 0.05;
}

[[nodiscard]] auto walks_validate(grammar::Vocabulary const& bytes, std::string_view schema, std::uint64_t seed, std::size_t walks) -> bool {
	auto compiled = grammar::compile_schema(schema);
	auto const document = support::parse_json(schema);
	if (!compiled || !document) { std::println("  did not compile"); return false; }
	auto random = t::generator(seed);
	for (auto walk = std::size_t{0}; walk < walks; ++walk) {
		auto matcher = grammar::Matcher::make(*compiled, support::byte_layout);
		auto text = std::string{};
		auto ended = false;
		for (auto step = 0; step < 3000 && !ended; ++step) {
			auto const mask = matcher.mask(bytes);
			if (!mask) { return false; }
			auto weights = std::vector<double>(257, 0.0);
			auto const urgency = static_cast<double>(step) / 300.0;
			for (auto byte = 0U; byte < 256U; ++byte) {
				weights[byte] = mask->allows(byte) ? weight(static_cast<std::uint8_t>(byte), urgency) : 0.0;
			}
			weights[support::byte_end] = mask->allows(support::byte_end) ? 1.0 + (100.0 * urgency) : 0.0;
			if (std::ranges::all_of(weights, [](double w) { return w == 0.0; })) { std::println("  stuck after {:?}", text); return false; }
			auto const chosen = static_cast<grammar::Token>(std::discrete_distribution<std::size_t>{weights.begin(), weights.end()}(random));
			if (!matcher.advance(bytes, chosen)) { return false; }
			ended = chosen == support::byte_end;
			if (!ended) { text.push_back(static_cast<char>(static_cast<std::uint8_t>(chosen))); }
		}
		auto const instance = support::parse_json(text);
		if (!ended || !instance || !support::validates(*document, *document, *instance)) {
			std::println("  {} {:?}", ended ? "invalid" : "did not end", text);
			return false;
		}
	}
	return true;
}

[[nodiscard]] auto bounds_do_not_grow_automata() -> bool {
	auto const unbounded = grammar::compile_schema(R"({"type": "string"})");
	auto const huge = grammar::compile_schema(R"({"type": "string", "minLength": 3, "maxLength": 100000})");
	auto const argument = grammar::compile(grammar::OutputRequest{
	    .reasoning = grammar::Reasoning::Direct,
	    .tools = {grammar::FunctionTool{
	        .name = "f",
	        .parameters = R"({"type": "object", "properties": {"s": {"type": "string", "maxLength": 100000}}, "additionalProperties": false})"}},
	    .tool_choice = grammar::Calls::Auto,
	    .parallel = grammar::Parallel::Many,
	    .format = grammar::PlainText{}});
	if (!unbounded || !huge || !argument || !*argument) { std::println("  a bounded string was refused"); return false; }
	// Counting adds the unit automaton's few states; the bound itself adds none.
	return huge->state_count() <= unbounded->state_count() + 32 && (**argument).state_count() < 2000;
}

[[nodiscard]] auto long_bounds_are_exact(grammar::Vocabulary const& bytes) -> bool {
	auto compiled = grammar::compile_schema(R"({"type": "string", "minLength": 700, "maxLength": 1200})");
	if (!compiled) { return false; }
	auto const quoted = [](std::size_t n) { return "\"" + std::string(n, 'a') + "\""; };
	auto const judge = [&](std::string const& text) { return support::judge(*compiled, bytes, text); };
	return judge(quoted(700)) == support::Verdict::Accepted && judge(quoted(1200)) == support::Verdict::Accepted &&
	       judge(quoted(950)) == support::Verdict::Accepted && judge(quoted(699)) == support::Verdict::Refused &&
	       judge(quoted(1201)) == support::Verdict::Refused && judge("\"" + std::string(699, 'a')) == support::Verdict::Prefix;
}

inline constexpr std::string_view person = R"({"type": "object", "properties": {
  "name": {"type": "string", "minLength": 1, "maxLength": 12}, "age": {"type": "integer", "minimum": 0, "maximum": 150},
  "email": {"type": "string", "format": "email"}, "born": {"type": "string", "format": "date"},
  "score": {"type": "number", "exclusiveMinimum": -1.5, "maximum": 99.25},
  "tags": {"type": "array", "items": {"type": "string", "pattern": "^[a-z]{1,5}$"}, "minItems": 1, "maxItems": 3},
  "kind": {"enum": ["a", "b", 3, null]}, "nick": {"type": ["string", "null"]}, "id": {"type": "string", "format": "uuid"}},
  "required": ["name", "age", "tags"], "additionalProperties": false})";

inline constexpr std::string_view tree = R"({"$defs": {"node": {"type": "object", "properties": {"value": {"type": "integer"}, "children": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 2}}, "required": ["value"], "additionalProperties": false}}, "$ref": "#/$defs/node"})";

inline constexpr std::string_view choices = R"({"anyOf": [
  {"type": "object", "properties": {"a": {"const": 1}}, "required": ["a"], "additionalProperties": false},
  {"type": "array", "items": {"type": "boolean"}, "maxItems": 4}, {"type": "string", "format": "time"},
  {"type": "number", "minimum": 10, "exclusiveMaximum": 10.5}]})";

inline constexpr std::string_view open =
    R"({"type": "object", "properties": {"x": {"type": "integer"}}, "additionalProperties": {"type": "string", "maxLength": 3}})";

[[nodiscard]] auto nested(std::size_t depth) -> std::string {
	auto out = std::string{};
	for (auto level = std::size_t{0}; level < depth; ++level) { out.append(R"({"type": "array", "items": )"); }
	out.append("true");
	out.append(depth, '}');
	return out;
}

struct Check { std::string_view schema; Texts ok; Texts bad; std::string_view label; };

auto run_checks(t::Context& ctx, grammar::Vocabulary const& bytes, std::span<Check const> checks) -> void {
	for (auto const& c : checks) { ctx.expect(behaves(bytes, c.schema, c.ok, c.bad), c.label); }
}

}

auto main(int argc, char** argv) -> int {
	auto bytes = std::optional<grammar::Vocabulary>{};
	auto const get_bytes = [&] -> grammar::Vocabulary const& {
		if (!bytes) { bytes.emplace(support::byte_vocabulary()); }
		return *bytes;
	};
	auto suite = t::Suite{"grammar.schema"};
	suite.add("integers_within_bounds", [&](t::Context& ctx) {
		ctx.expect(behaves(get_bytes(), R"({"type": "integer", "minimum": -12, "exclusiveMaximum": 105})", {"-12", "0", "7", "99", "104"},
		                   {"-13", "105", "1000", "07", "-0", "1.0", "FINAL_REJECT:-"}),
		           "integer bounds");
		ctx.expect(support::check_refusal(grammar::compile_schema(R"({"type": "integer", "minimum": 1e30})"), grammar::Refusal::Empty), "out-of-range integer minimum");
	});
	suite.add("reals_within_bounds", [&](t::Context& ctx) {
		auto const cases = std::vector<Check>{
		    {.schema = R"({"type": "number", "minimum": -2.5, "maximum": 3.25})", .ok = {"-2.5", "-2.49", "0", "3.25", "3.2500", "1.125", "-0.5"},
		     .bad = {"-2.51", "3.26", "3.250001", "4", "-3", "FINAL_REJECT:-0", "1e2"}, .label = "inclusive real bounds"},
		    {.schema = R"({"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1})", .ok = {"0.5", "0.000001", "0.999"},
		     .bad = {"FINAL_REJECT:0", "FINAL_REJECT:0.0", "1", "1.0", "FINAL_REJECT:0.000", "-0.5", "2"}, .label = "exclusive real bounds"},
		    {.schema = R"({"type": "number"})", .ok = {"1e5", "-2.5E-3", "0", "123.456"}, .bad = {"FINAL_REJECT:-0", "FINAL_REJECT:-0.0", "1e100", "01", "FINAL_REJECT:1."}, .label = "unbounded numbers"},
		};
		run_checks(ctx, get_bytes(), cases);
	});
	suite.add("strings_lengths_and_escapes", [&](t::Context& ctx) {
		auto const cases = std::vector<Check>{
		    {.schema = R"({"type": "string", "minLength": 2, "maxLength": 3})", .ok = {R"("ab")", R"("é😀")", R"("abc")"}, .bad = {R"("abcd")", R"("a")"}, .label = "character lengths"},
		    {.schema = R"({"type": "string", "minLength": 2, "maxLength": 3})",
		     .ok = {R"("é😀")", R"("\n\t")", R"("a\u001eb")", R"("ab")", R"("\"\\\/")"},
		     .bad = {R"("a")", R"("\u001e")", R"("abcd")", R"("é😀éa")", R"("\n\n\n\n")", "FINAL_REJECT:\"a"}, .label = "escaped and multibyte character lengths"},
		    {.schema = R"({"type": "string"})", .ok = {R"("a\"b\\c\n")", R"("\u001e")", R"("é")"}, .bad = {R"("\u00e9")", "\"\x01\"", R"("\x")"}, .label = "escapes only for control chars"},
		    {.schema = R"({"type": "object", "properties": {"a": {"type": "string", "pattern": "b[0-9]"}, "c": {"type": "string", "pattern": "^x+$"}}, "required": ["a", "c"], "additionalProperties": false})",
		     .ok = {R"({"a": "ab1c", "c": "xx"})", R"({"a":"b9","c":"x"})"},
		     .bad = {R"({"a": "abc", "c": "x"})", R"({"a": "b1", "c": "xy"})", R"({"c": "x", "a": "b1"})"}, .label = "patterns search unless anchored"},
		};
		run_checks(ctx, get_bytes(), cases);
		ctx.expect(bounds_do_not_grow_automata(), "large bounds do not grow automata");
		ctx.expect(long_bounds_are_exact(get_bytes()), "bounds past counting table are exact");
	});
	suite.add("formats_dates_and_times", [&](t::Context& ctx) {
		auto const cases = std::vector<Check>{
		    {.schema = R"({"type": "string", "format": "date"})", .ok = {R"("2024-02-29")", R"("2000-02-29")", R"("2023-12-31")"},
		     .bad = {R"("2023-02-29")", R"("1900-02-29")", R"("2023-04-31")", R"("2023-13-01")"}, .label = "date format"},
		    {.schema = R"({"type": "string", "format": "date-time"})", .ok = {R"("2024-01-02T03:04:05Z")", R"("2024-01-02T23:59:59.123+05:30")"},
		     .bad = {R"("2024-01-02T24:00:00Z")", R"("2024-01-02T03:04:05")"}, .label = "date-time format"},
		};
		run_checks(ctx, get_bytes(), cases);
	});
	suite.add("objects_arrays_enums_unions_and_recursion", [&](t::Context& ctx) {
		auto const cases = std::vector<Check>{
		    {.schema = R"({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"}}, "required": ["b"], "additionalProperties": false})",
		     .ok = {R"({"a": 1, "b": true})", R"({"b": false})", "{\n  \"b\": true\n}"},
		     .bad = {"{}", R"({"b": true, "a": 1})", R"({"a": 1})", R"({"b": true, "c": 1})"}, .label = "object properties"},
		    {.schema = open, .ok = {R"({"x": 1, "y": "abc"})", R"({"y": "a", "z": ""})", "{}"}, .bad = {R"({"y": "abcd"})", R"({"y": 1})", R"({"x": "a"})"}, .label = "additional properties"},
		    {.schema = R"({"enum": [1, "two", [3], {"four": 4}, null, true]})", .ok = {"1", R"("two")", "[3]", R"({"four": 4})", "null", "true"}, .bad = {"2", R"("three")", "false"}, .label = "enums and consts"},
		    {.schema = R"({"type": ["integer", "null"], "minimum": 5})", .ok = {"5", "null", "99"}, .bad = {"FINAL_REJECT:4", "-4", R"("5")"}, .label = "type list"},
		    {.schema = R"({"type": "string", "nullable": true})", .ok = {R"("a")", "null"}, .bad = {"1"}, .label = "nullable"},
		    {.schema = R"({"oneOf": [{"type": "string"}, {"type": "integer"}]})", .ok = {R"("a")", "3"}, .bad = {"true", "1.5"}, .label = "disjoint oneOf"},
		    {.schema = tree, .ok = {R"({"value": 1})", R"({"value": 1, "children": [{"value": 2, "children": []}, {"value": 3}]})"}, .bad = {R"({"value": 1, "children": [{}]})"}, .label = "recursive $defs"},
		    {.schema = R"({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3})", .ok = {"[1, 2]", "[1,2,3]", "[\n  1,\n  2\n]"}, .bad = {"[1]", "[1, 2, 3, 4]", "[]"}, .label = "array item counts"},
		    {.schema = R"({"type": "array", "items": {"type": "integer"}})", .ok = {"[1, 2]", "[1,2]", "[\n\t1\n]", "[ ]"}, .bad = {"[1,  2]", "[\n\n1]"}, .label = "whitespace formatting"},
		};
		run_checks(ctx, get_bytes(), cases);
	});
	struct WalkCase { std::string_view test; std::string_view schema; std::uint64_t seed; std::size_t walks; std::string_view label; };
	for (auto const& wc : std::to_array<WalkCase>({
	         {.test = "random_walks_person", .schema = person, .seed = 1, .walks = 20, .label = "person walks"},
	         {.test = "random_walks_tree", .schema = tree, .seed = 2, .walks = 20, .label = "tree walks"},
	         {.test = "random_walks_choices", .schema = choices, .seed = 3, .walks = 30, .label = "union walks"},
	         {.test = "random_walks_open_objects", .schema = open, .seed = 4, .walks = 20, .label = "open object walks"},
	         {.test = "random_walks_any_json", .schema = "true", .seed = 5, .walks = 20, .label = "any JSON walks"},
	     })) {
		suite.add(wc.test, [&, wc](t::Context& ctx) { ctx.expect(walks_validate(get_bytes(), wc.schema, wc.seed, wc.walks), wc.label); });
	}
	suite.add("refusals_by_kind", [](t::Context& ctx) {
		struct RefusalCase { std::string_view schema; grammar::Refusal expected; std::string_view label; };
		auto const deep = nested(40);
		auto const cases = std::to_array<RefusalCase>({
		    {.schema = R"({"type": "integer", "multipleOf": 3})", .expected = grammar::Refusal::SchemaMultipleOf, .label = "multipleOf"},
		    {.schema = R"({"type": "string", "contentEncoding": "base64"})", .expected = grammar::Refusal::SchemaKeyword, .label = "unknown keyword"},
		    {.schema = R"({"allOf": [{"type": "string"}]})", .expected = grammar::Refusal::SchemaKeyword, .label = "allOf"},
		    {.schema = R"({"type": "text"})", .expected = grammar::Refusal::SchemaType, .label = "unknown type"},
		    {.schema = R"({"$ref": "https://example.com/s.json"})", .expected = grammar::Refusal::SchemaReference, .label = "remote ref"},
		    {.schema = R"({"$ref": "#/$defs/missing"})", .expected = grammar::Refusal::SchemaReference, .label = "dangling ref"},
		    {.schema = R"({"oneOf": [{"type": "integer"}, {"type": "number"}]})", .expected = grammar::Refusal::SchemaOneOf, .label = "overlapping oneOf"},
		    {.schema = R"({"type": "string", "format": "uri"})", .expected = grammar::Refusal::SchemaFormat, .label = "unsupported format"},
		    {.schema = R"({"type": "string", "pattern": "(?<=a)b"})", .expected = grammar::Refusal::Regex, .label = "unsupported pattern"},
		    {.schema = R"({"type": "number", "exclusiveMinimum": 0.1234567890123456})", .expected = grammar::Refusal::SchemaBound, .label = "exclusive bound past 15 digits"},
		    {.schema = R"({"type": "integer", "minimum": 5, "maximum": 4})", .expected = grammar::Refusal::Empty, .label = "unsatisfiable schema"},
		    {.schema = R"({"type": "object", "properties": {}, "required": ["a"]})", .expected = grammar::Refusal::SchemaKeyword, .label = "required property missing from properties"},
		    {.schema = deep, .expected = grammar::Refusal::SchemaTooLarge, .label = "excessive schema nesting"},
		});
		for (auto const& tc : cases) { ctx.expect(support::check_refusal(grammar::compile_schema(tc.schema), tc.expected), tc.label); }
	});
	return suite.run(argc, argv);
}
