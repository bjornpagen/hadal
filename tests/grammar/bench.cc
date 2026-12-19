// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.grammar;
import engine.grammar_support;
import engine.tokenizer;

namespace {

namespace grammar = engine::grammar;
namespace support = engine::grammar_support;
using Clock = std::chrono::steady_clock;

[[nodiscard]] auto microseconds(Clock::duration duration) -> double {
	return std::chrono::duration<double, std::micro>{duration}.count();
}

auto percentiles(std::string_view name, std::vector<Clock::duration> samples) -> void {
	if (samples.empty()) { return; }
	std::ranges::sort(samples);
	auto const at = [&samples](double q) { return microseconds(samples[static_cast<std::size_t>(q * static_cast<double>(samples.size() - 1))]); };
	std::println("{:<44} n={:<6} p50={:>8.1f}us p90={:>8.1f}us p99={:>8.1f}us max={:>8.1f}us", name, samples.size(), at(0.5), at(0.9), at(0.99), at(1.0));
}

template<class Compile>
auto time_compile(std::string_view name, std::size_t runs, Compile compile) -> void {
	auto best = Clock::duration::max();
	auto outcome = std::string{"compiled"};
	auto const describe = [](grammar::Grammar const& g) {
		return std::format("compiled: {} lexemes, {} rules, {} states", g.lexeme_count(), g.rule_count(), g.state_count());
	};
	for (auto run = std::size_t{0}; run < runs; ++run) {
		auto const began = Clock::now();
		auto const compiled = compile();
		best = std::min(best, Clock::now() - began);
		if (!compiled) {
			outcome = std::format("refused {}", std::to_underlying(compiled.error().refusal));
		} else if constexpr (requires { compiled->has_value(); }) {
			outcome = compiled->has_value() ? describe(**compiled) : "unconstrained (0-cost fast path)";
		} else {
			outcome = describe(*compiled);
		}
	}
	std::println("{:<44} best of {}: {:>9.1f}us  {}", name, runs, microseconds(best), outcome);
}

template<class Compiles>
auto largest(std::string_view name, std::uint32_t ceiling, Compiles compiles) -> void {
	auto low = std::uint32_t{0};
	auto high = ceiling + 1;
	while (low + 1 < high) {
		auto const middle = low + ((high - low) / 2);
		(compiles(middle) ? low : high) = middle;
	}
	std::println("{:<44} {}", name, low);
}

[[nodiscard]] auto many_properties(std::size_t count) -> std::string {
	auto out = std::string{R"({"type": "object", "properties": {)"};
	for (auto i = std::size_t{0}; i < count; ++i) {
		out.append(std::format(R"({}"p{}": {{"type": "{}"}})", i == 0 ? "" : ", ", i, i % 3 == 0 ? "string" : i % 3 == 1 ? "integer" : "boolean"));
	}
	return out.append(R"(}, "additionalProperties": false})");
}

[[nodiscard]] auto many_enum_values(std::size_t count) -> std::string {
	auto out = std::string{R"({"type": "object", "properties": {"e": {"enum": [)"};
	for (auto i = std::size_t{0}; i < count; ++i) { out.append(std::format(R"({}"value_{}")", i == 0 ? "" : ", ", i)); }
	return out.append(R"(]}}, "required": ["e"], "additionalProperties": false})");
}

[[nodiscard]] auto deep(std::size_t depth) -> std::string {
	auto out = std::string{};
	for (auto i = std::size_t{0}; i < depth; ++i) { out.append(R"({"type": "object", "properties": {"x": )"); }
	out.append(R"({"type": "string"})");
	for (auto i = std::size_t{0}; i < depth; ++i) { out.append(R"(}, "required": ["x"], "additionalProperties": false})"); }
	return out;
}

[[nodiscard]] auto many_rules(std::size_t count) -> std::string {
	auto out = std::string{"start: r0\n"};
	for (auto i = std::size_t{0}; i + 1 < count; ++i) { out.append(std::format("r{}: \"w{}\" r{} | /[a-z]{{1,8}}/\n", i, i, i + 1)); }
	return out.append(std::format("r{}: \"end\"\n", count - 1));
}

[[nodiscard]] auto tool(std::string name, std::string schema) -> grammar::Tool {
	return grammar::FunctionTool{.name = std::move(name), .parameters = std::move(schema)};
}

[[nodiscard]] auto request(std::vector<grammar::Tool> tools, grammar::ToolChoice choice, grammar::ContentFormat format,
                           grammar::Reasoning reasoning) -> grammar::OutputRequest {
	return {.reasoning = reasoning, .tools = std::move(tools), .tool_choice = std::move(choice), .parallel = grammar::Parallel::Many, .format = std::move(format)};
}

inline constexpr std::string_view weather =
    R"({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 14}, "units": {"enum": ["celsius", "fahrenheit"]}}, "required": ["city", "days", "units"], "additionalProperties": false})";
inline constexpr std::string_view answer =
    R"({"type": "object", "properties": {"answer": {"type": "string"}, "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "tags": {"type": "array", "items": {"type": "string"}}}, "required": ["answer", "confidence", "tags"], "additionalProperties": false})";

}

auto main() -> int {
	auto const tokenizer = engine::tokenizer::load().value();
	auto const began = Clock::now();
	auto const vocabulary = grammar::engine_vocabulary(tokenizer);
	std::println("vocabulary built in {:.1f} ms", microseconds(Clock::now() - began) / 1000.0);
	auto const walker = support::make_walker(tokenizer);

	std::println("\ncompile times:");
	auto const wire = support::unhex(support::balanced_hex);
	auto const pairs = [&] {
		return request({grammar::CustomTool{.name = "pairs", .input = grammar::read_typecomb(wire).value()}},
		               grammar::Calls::Required, grammar::PlainText{}, grammar::Reasoning::Direct);
	};
	time_compile("TCB1 read, check and bind", 20, [&] { return grammar::compile(pairs()); });
	auto const registered = pairs();
	auto const plain = request({}, grammar::Calls::None, grammar::PlainText{}, grammar::Reasoning::Thinking);
	auto const tools = request(
	    {tool("get_weather", std::string{weather}),
	     grammar::CustomTool{.name = "calc", .input = grammar::LarkInput{.definition = "start: NUMBER (\"+\" NUMBER)*\n%import common.NUMBER\n"}}},
	    grammar::Calls::Auto, grammar::PlainText{}, grammar::Reasoning::Thinking);
	auto const wide = many_properties(grammar::request_bounds.properties);
	auto const enums = many_enum_values(grammar::request_bounds.enum_values);
	auto const nested = deep(grammar::request_bounds.schema_depth - 1);
	auto const rules = many_rules(grammar::request_bounds.lark_rules - 1);
	auto distinct_bounds = std::string{R"({"type": "object", "properties": {)"};
	for (auto i = 0; i < 1000; ++i) { distinct_bounds.append(std::format(R"({}"p{}": {{"type": "string", "maxLength": {}}})", i == 0 ? "" : ", ", i, 100 + i)); }
	distinct_bounds.append(R"(}, "additionalProperties": false})");
	auto big_regex = std::string{};
	while (big_regex.size() + 16 < grammar::request_bounds.regex_bytes) { big_regex.append("(?:ab|cd)[0-9]x"); }

	auto const output_benches = std::vector<std::tuple<std::string_view, std::size_t, grammar::OutputRequest>>{
	    {"plain chat, thinking", 20, plain},
	    {"two tools, auto", 20, tools},
	    {"TCB1 bind checked pairs", 20, registered},
	    {"json schema content", 20, request({}, grammar::Calls::None, grammar::JsonSchema{.schema = std::string{answer}}, grammar::Reasoning::Direct)},
	    {"5000 properties (the bound)", 3, request({}, grammar::Calls::None, grammar::JsonSchema{.schema = wide}, grammar::Reasoning::Direct)},
	    {"5000 properties as tool parameters", 3, request({tool("wide", wide)}, grammar::Calls::Auto, grammar::PlainText{}, grammar::Reasoning::Direct)},
	    {"2000 enum values (the bound)", 3, request({}, grammar::Calls::None, grammar::JsonSchema{.schema = enums}, grammar::Reasoning::Direct)},
	    {"schema nested 31 deep", 3, request({}, grammar::Calls::None, grammar::JsonSchema{.schema = nested}, grammar::Reasoning::Direct)},
	    {"lark with 1000 definitions (the bound)", 3, request({grammar::CustomTool{.name = "big", .input = grammar::LarkInput{.definition = rules}}}, grammar::Calls::Auto, grammar::PlainText{}, grammar::Reasoning::Direct)},
	    {"argument string of maxLength 100000", 3, request({tool("note", R"({"type": "object", "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 100000}}, "required": ["text"], "additionalProperties": false})")}, grammar::Calls::Auto, grammar::PlainText{}, grammar::Reasoning::Direct)},
	    {"1000 argument strings of distinct bounds", 3, request({tool("wide", distinct_bounds)}, grammar::Calls::Auto, grammar::PlainText{}, grammar::Reasoning::Direct)},
	};
	for (auto const& [name, runs, req] : output_benches) { time_compile(name, runs, [&] { return grammar::compile(req); }); }
	time_compile("string of maxLength 100000 (the bound)", 3, [] { return grammar::compile_schema(R"({"type": "string", "maxLength": 100000})"); });
	time_compile("pattern with maxLength 1000 (in the automaton)", 3, [] { return grammar::compile_schema(R"({"type": "string", "pattern": "^[a-z]+$", "maxLength": 1000})"); });
	time_compile("regex of 16 KiB", 3, [&] { return grammar::compile_regex(big_regex); });

	std::println("\nthe longest maxLength that compiles (a counted string reaches the 100000 bound, a pattern writes it into the automaton):");
	auto const arg_compiles = [](std::string_view prop) {
		auto const s = std::format(R"({{"type": "object", "properties": {{"text": {}}}, "required": ["text"], "additionalProperties": false}})", prop);
		return grammar::compile(request({tool("note", s)}, grammar::Calls::Auto, grammar::PlainText{}, grammar::Reasoning::Direct)).has_value();
	};
	largest("a string with a pattern", 100000, [](std::uint32_t b) { return grammar::compile_schema(std::format(R"({{"type": "string", "pattern": "^[a-z]+$", "maxLength": {}}})", b)).has_value(); });
	largest("a string or null", 100000, [](std::uint32_t b) { return grammar::compile_schema(std::format(R"({{"type": ["string", "null"], "maxLength": {}}})", b)).has_value(); });
	largest("an argument with a pattern", 100000, [&](std::uint32_t b) { return arg_compiles(std::format(R"({{"type": "string", "pattern": "^[a-z]+$", "maxLength": {}}})", b)); });
	largest("an argument string or null", 100000, [&](std::uint32_t b) { return arg_compiles(std::format(R"({{"type": ["string", "null"], "maxLength": {}}})", b)); });

	std::println("\nmask latency over random walks (real tokenizer, {} tokens):", engine::tokenizer::vocabulary);
	auto const scenarios = std::to_array<std::pair<std::string_view, grammar::OutputRequest>>({
	    {"reasoning and free content", plain},
	    {"thinking, tools auto", tools},
	    {"registered TCB1 pairs", registered},
	    {"tool call required", request({tool("get_weather", std::string{weather})}, grammar::Calls::Required, grammar::PlainText{}, grammar::Reasoning::Direct)},
	    {"json schema content", request({}, grammar::Calls::None, grammar::JsonSchema{.schema = std::string{answer}}, grammar::Reasoning::Direct)},
	    {"json object content", request({}, grammar::Calls::None, grammar::JsonObject{}, grammar::Reasoning::Direct)},
	    {"bounded strings (maxLength 2000)", request({}, grammar::Calls::None, grammar::JsonSchema{.schema = R"({"type": "object", "properties": {"a": {"type": "string", "maxLength": 2000}, "b": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 40}}}, "required": ["a", "b"], "additionalProperties": false})"}, grammar::Reasoning::Direct)},
	    {"bounded argument (maxLength 4000)", request({tool("note", R"({"type": "object", "properties": {"text": {"type": "string", "maxLength": 4000}}, "required": ["text"], "additionalProperties": false})")}, grammar::Calls::Required, grammar::PlainText{}, grammar::Reasoning::Direct)},
	});
	auto everything = std::vector<Clock::duration>{};
	for (auto const& [name, scenario] : scenarios) {
		auto compiled = grammar::compile(scenario);
		engine::core::invariant(compiled.has_value());
		if (!compiled->has_value()) { std::println("{:<44} unconstrained (0-cost mask-free fast path)", name); continue; }
		auto samples = std::vector<Clock::duration>{};
		for (auto seed = std::uint64_t{1}; seed <= 10; ++seed) {
			auto const taken = support::walk(compiled->value(), vocabulary, walker, seed, 200, 600).value();
			std::ranges::copy(taken.masks, std::back_inserter(samples));
		}
		std::ranges::copy(samples, std::back_inserter(everything));
		percentiles(name, std::move(samples));
	}
	percentiles("all positions", std::move(everything));

	std::println("\njump-forward and tokenizer throughput (real tokenizer, {} tokens):", engine::tokenizer::vocabulary);
	auto const jf_schema = grammar::compile_regex(R"(\x1e\x1f\x1e\x1f\x1e\x1f[a-z]+)");
	engine::core::invariant(jf_schema.has_value());
	auto jf_matcher = grammar::Matcher::make(*jf_schema, grammar::engine_layout);
	auto jf_samples = std::vector<Clock::duration>{};
	auto commit_samples = std::vector<Clock::duration>{};
	jf_samples.reserve(500);
	commit_samples.reserve(500);
	auto jf_tokens = std::size_t{0};
	for (auto iter = std::size_t{0}; iter < 500; ++iter) {
		// Each cycle starts with a computed anchor mask and no tentative path.
		engine::core::invariant(jf_matcher.mask(vocabulary).has_value());
		auto const before = jf_matcher.mask_builds();
		auto const t0 = Clock::now();
		auto const chain = jf_matcher.forced_chain(vocabulary, 16);
		jf_samples.push_back(Clock::now() - t0);
		engine::core::invariant(chain.has_value() && chain->size() == 6);
		auto const t1 = Clock::now();
		for (auto const token : *chain) {
			engine::core::invariant(jf_matcher.advance(vocabulary, token).has_value());
			engine::core::invariant(jf_matcher.mask(vocabulary).has_value());
		}
		commit_samples.push_back(Clock::now() - t1);
		engine::core::invariant(jf_matcher.mask_builds() - before == chain->size());
		jf_tokens += chain->size();
		jf_matcher.rollback(chain->size());
	}
	engine::core::invariant(jf_tokens == 3000);
	percentiles("discover six forced tokens", std::move(jf_samples));
	percentiles("commit six tokens and reuse their masks", std::move(commit_samples));

	auto tok_text = std::string{};
	for (auto rep = 0; rep < 32; ++rep) {
		tok_text.append(
		    R"({"city":"San Francisco","days":7,"units":"celsius","note":"It's 18°C — don't forget a jacket! café 日本語 🚀"} )");
	}
	auto const pieces = std::array{engine::tokenizer::Piece{
	    engine::tokenizer::Text{.utf8 = tok_text, .spelling = engine::tokenizer::Spelling::Token}}};
	auto enc_samples = std::vector<Clock::duration>{};
	auto dec_samples = std::vector<Clock::duration>{};
	enc_samples.reserve(200);
	dec_samples.reserve(200);
	auto encoded_ids = std::vector<engine::tokenizer::Id>{};
	for (auto iter = std::size_t{0}; iter < 200; ++iter) {
		auto const t0 = Clock::now();
		auto ids = tokenizer.encode(pieces);
		enc_samples.push_back(Clock::now() - t0);
		engine::core::invariant(ids.has_value());
		if (iter == 0) { encoded_ids = std::move(*ids); }
	}
	for (auto iter = std::size_t{0}; iter < 200; ++iter) {
		auto const t0 = Clock::now();
		auto const decoded = tokenizer.decode(encoded_ids);
		dec_samples.push_back(Clock::now() - t0);
		engine::core::invariant(decoded.has_value() && decoded->size() == tok_text.size());
	}
	percentiles("tokenizer.encode (~3.7 KiB mixed UTF-8)", std::move(enc_samples));
	percentiles("tokenizer.decode (~3.7 KiB mixed UTF-8)", std::move(dec_samples));
	return 0;
}
