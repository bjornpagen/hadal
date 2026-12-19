// SPDX-License-Identifier: AGPL-3.0-only
export module engine.grammar:output;

import std;
import engine.chat;
import engine.core;
import engine.json;
import engine.regex;
import :tokens;
import :error;
import :builder;
import :compiled;
import :literals;
import :schema;
import :lark;
import :typecomb;
import :guarded;

namespace engine::grammar {

export struct FunctionTool { std::string name; std::optional<std::string> parameters; [[nodiscard]] auto operator==(FunctionTool const&) const -> bool = default; };
export struct TextInput { [[nodiscard]] auto operator==(TextInput const&) const -> bool = default; };
export struct LarkInput { std::string definition; [[nodiscard]] auto operator==(LarkInput const&) const -> bool = default; };
export struct RegexInput { std::string definition; [[nodiscard]] auto operator==(RegexInput const&) const -> bool = default; };
export using CustomInput = std::variant<TextInput, LarkInput, RegexInput, TypecombInput>;
export struct CustomTool { std::string name; CustomInput input; [[nodiscard]] auto operator==(CustomTool const&) const -> bool = default; };
export inline constexpr std::string_view custom_parameter = "input";
export using Tool = std::variant<FunctionTool, CustomTool>;

export enum class Calls : std::uint8_t { None, Auto, Required };
export struct ForcedTool { std::string name; [[nodiscard]] auto operator==(ForcedTool const&) const -> bool = default; };
export struct AllowedTools { Calls calls; std::vector<std::string> names; [[nodiscard]] auto operator==(AllowedTools const&) const -> bool = default; };
export using ToolChoice = std::variant<Calls, ForcedTool, AllowedTools>;
export enum class Parallel : std::uint8_t { Many, One };

export struct PlainText { [[nodiscard]] auto operator==(PlainText const&) const -> bool = default; };
export struct JsonObject { [[nodiscard]] auto operator==(JsonObject const&) const -> bool = default; };
export struct JsonSchema { std::string schema; [[nodiscard]] auto operator==(JsonSchema const&) const -> bool = default; };
export using ContentFormat = std::variant<PlainText, JsonObject, JsonSchema>;
export enum class Reasoning : std::uint8_t { Thinking, Direct };

export struct OutputRequest {
	Reasoning reasoning;
	std::vector<Tool> tools;
	ToolChoice tool_choice;
	Parallel parallel;
	ContentFormat format;
	[[nodiscard]] auto operator==(OutputRequest const&) const -> bool = default;
};

[[nodiscard]] auto tool_name(Tool const& tool) -> std::string const& {
	return std::visit([](auto const& held) -> std::string const& { return held.name; }, tool);
}

struct Callable { std::vector<std::size_t> tools; Calls calls; };

[[nodiscard]] auto callable(OutputRequest const& request) -> Result<Callable> {
	auto const index_of = [&request](std::string const& name) -> Result<std::size_t> {
		auto const found = std::ranges::find(request.tools, name, tool_name);
		return found == request.tools.end() ? refuse(Refusal::ToolUnknown, name)
		                                    : Result<std::size_t>{core::narrow<std::size_t>(found - request.tools.begin())};
	};
	auto out = core::match(
	    request.tool_choice,
	    [&](Calls calls) -> Result<Callable> {
		    auto tools = std::vector<std::size_t>{};
		    if (calls != Calls::None) { tools.resize(request.tools.size()); std::ranges::iota(tools, std::size_t{0}); }
		    return Callable{.tools = std::move(tools), .calls = calls};
	    },
	    [&](ForcedTool const& forced) -> Result<Callable> {
		    return index_of(forced.name).transform([](std::size_t idx) { return Callable{.tools = {idx}, .calls = Calls::Required}; });
	    },
	    [&](AllowedTools const& allowed) -> Result<Callable> {
		    auto tools = std::vector<std::size_t>{};
		    for (auto const& name : allowed.names) {
			    auto const idx = index_of(name);
			    if (!idx) { return std::unexpected(idx.error()); }
			    tools.push_back(*idx);
		    }
		    return Callable{.tools = std::move(tools), .calls = allowed.calls};
	    });
	if (!out) { return out; }
	if (out->calls == Calls::Required && out->tools.empty()) { return refuse(Refusal::ToolUnknown, "tool_choice"); }
	if (out->calls == Calls::None) { out->tools.clear(); }
	return out;
}

[[nodiscard]] auto call(Builder& builder, Tool const& tool, std::size_t index, Usage& usage) -> Result<Symbol> {
	auto const& name = tool_name(tool);
	auto const at = std::format("tools/{}", index);
	if (!writable_name(name)) { return refuse(Refusal::ToolName, at); }
	auto& store = builder.store();
	auto const open = builder.literal(std::format("\n<function={}>\n", name));
	auto const close = builder.literal("</function>\n" + call_end.bytes);
	auto const out = builder.nonterminal();
	return core::match(
	    tool,
	    [&](FunctionTool const& fn) -> Result<Symbol> {
		    if (!fn.parameters) { builder.rule(out, {open, close}); return out; }
		    auto const params_path = at + "/parameters";
		    return read_document(*fn.parameters, params_path, chat::tool_number)
		        .and_then([&](json::DomValue const& doc) { return parameters(builder, doc, params_path, usage); })
		        .transform([&](Symbol body) -> Symbol { builder.rule(out, {open, body, close}); return out; });
	    },
	    [&](CustomTool const& custom) -> Result<Symbol> {
		    auto const parameter = builder.literal(std::format("<parameter={}>\n", custom_parameter));
		    return core::match(
		        custom.input,
		        [&](TextInput) -> Result<Symbol> { builder.rule(out, {open, parameter, raw_value(builder, AnyString{}, regex::nothing), close}); return out; },
		        [&](RegexInput const& pat) -> Result<Symbol> {
			        if (pat.definition.size() > builder.bounds().regex_bytes) { return refuse(Refusal::LarkTooLarge, at); }
			        auto parsed = regex::parse(store, pat.definition, regex::Matching::Whole);
			        if (!parsed) { return refuse_regex(parsed.error(), at); }
			        builder.rule(out, {open, parameter, raw_value(builder, SomeStrings{.values = *parsed}, regex::nothing), close});
			        return out;
		        },
		        [&](TypecombInput const& entry) -> Result<Symbol> {
			        return typecomb::guarded(builder, entry).transform([&](Nonterminal body) -> Symbol {
				        // A byte may start the delimiter or continue the body. Both paths must scan the same unit.
				        auto rhs = std::vector<Symbol>{open, parameter, body};
				        for (auto const ch : parameter_close) {
					        rhs.push_back(builder.lexeme(store.byte(std::bit_cast<std::uint8_t>(ch)), Mode::Lazy, std::nullopt));
				        }
				        rhs.push_back(close);
				        builder.rule(out, std::move(rhs));
				        return out;
			        });
		        },
		        [&](LarkInput const& lark_in) -> Result<Symbol> {
			        auto const region = builder.region(parameter_text(builder), parameter_close);
			        auto const setting = lark::Setting{.region = region, .json = {.markers = call_markers, .readback = Readback::Client, .top_numbers_excluded = regex::nothing, .top_casts = {}}};
			        return lark::compile(builder, lark_in.definition, setting, usage).transform([&](Nonterminal input) -> Symbol {
				        builder.rule(out, {open, parameter, input, builder.region_close(region), close});
				        return out;
			        });
		        });
	    });
}

export [[nodiscard]] auto requires_grammar(OutputRequest const& request) -> bool {
	if (!std::holds_alternative<PlainText>(request.format)) { return true; }
	auto const calls = core::alternative<Calls>(request.tool_choice);
	return !calls || (*calls != Calls::None && !request.tools.empty());
}

/** Compiles the Qwen4 reply grammar for `request`, or returns `nullopt` on the 0-cost unconstrained fast path. */
export [[nodiscard]] auto compile(OutputRequest const& request) -> core::Result<std::optional<Grammar>, GrammarError> {
	for (auto const& tool : request.tools) {
		if (std::ranges::count(request.tools, tool_name(tool), tool_name) > 1) { return refuse(Refusal::ToolDuplicate, tool_name(tool)); }
	}
	auto const allowed = callable(request);
	if (!allowed) { return std::unexpected(allowed.error()); }
	if (std::holds_alternative<PlainText>(request.format) && allowed->tools.empty()) { return std::optional<Grammar>{}; }

	auto builder = Builder{request_bounds};
	auto& store = builder.store();
	auto usage = Usage{};
	auto const space = [&store](std::uint32_t low) { return store.repeat(regex_of(store, R"([ \t\r\n])"), low, 4); };

	auto const any_call = builder.nonterminal();
	for (auto const index : allowed->tools) {
		auto body = call(builder, request.tools[index], index, usage);
		if (!body) { return std::unexpected(body.error()); }
		builder.rule(any_call, {*body});
	}
	auto const call_open = store.literal(call_start.bytes);
	auto const between = builder.lexeme(store.concat(space(0), call_open), Mode::Greedy, std::nullopt);
	auto const trailing = builder.optional(builder.lexeme(space(1), Mode::Greedy, std::nullopt));
	auto const calls = builder.nonterminal();
	if (request.parallel == Parallel::Many) {
		auto const another = builder.nonterminal();
		builder.rule(another, {between, any_call});
		builder.rule(calls, {any_call, builder.star(another), trailing});
	} else {
		builder.rule(calls, {any_call, trailing});
	}

	auto const may_call = !allowed->tools.empty();
	auto const must_call = may_call && allowed->calls == Calls::Required;
	auto const body = builder.nonterminal();
	if (std::holds_alternative<PlainText>(request.format)) {
		auto const text = regex::any_text(store);
		if (!must_call) { builder.rule(body, {builder.lexeme(text, Mode::Greedy, std::nullopt)}); }
		if (may_call) { builder.rule(body, {builder.lexeme(store.concat(text, call_open), Mode::Lazy, std::nullopt), calls}); }
	} else {
		auto document = std::optional<json::DomValue>{};
		if (auto const schema = core::alternative<JsonSchema>(request.format)) {
			auto read = read_document(schema->schema, "format/schema", json::RawNumber{});
			if (!read) { return std::unexpected(read.error()); }
			document = std::move(*read);
		}
		auto const root = document ? *document : json::DomValue{.held = true};
		auto compiler = SchemaCompiler{builder, root, "", {.markers = {}, .readback = Readback::Client, .top_numbers_excluded = regex::nothing, .top_casts = {}}, usage};
		auto json = document ? compiler.value(*document, "format/schema", Types::all(), 0) : compiler.any(Types::only(Type::Object), "format");
		if (!json) { return std::unexpected(json.error()); }
		auto const leading = builder.optional(builder.lexeme(space(1), Mode::Greedy, std::nullopt));
		if (!must_call) { builder.rule(body, {leading, *json, trailing}); }
		if (may_call) { builder.rule(body, {leading, *json, between, calls}); builder.rule(body, {between, calls}); }
	}
	auto const start = builder.nonterminal();
	if (request.reasoning == Reasoning::Thinking) {
		auto const reasoning = store.concat(regex::any_text(store), store.literal(think_end.bytes));
		builder.rule(start, {builder.lexeme(reasoning, Mode::Lazy, std::nullopt), body});
	} else {
		builder.rule(start, {body});
	}
	return Grammar::compile(std::move(builder), start, Alphabet::Reply).transform([](Grammar compiled) { return std::optional<Grammar>{std::move(compiled)}; });
}

export [[nodiscard]] auto compile_lark(std::string_view text) -> core::Result<Grammar, GrammarError> {
	auto builder = Builder{request_bounds};
	auto usage = Usage{};
	auto const setting = lark::Setting{.region = std::nullopt, .json = {.markers = {}, .readback = Readback::Client, .top_numbers_excluded = regex::nothing, .top_casts = {}}};
	return lark::compile(builder, text, setting, usage).and_then([&](Nonterminal start) { return Grammar::compile(std::move(builder), start, Alphabet::Bytes); });
}

export [[nodiscard]] auto compile_regex(std::string_view text) -> core::Result<Grammar, GrammarError> {
	auto builder = Builder{request_bounds};
	if (text.size() > builder.bounds().regex_bytes) { return refuse(Refusal::LarkTooLarge, ""); }
	auto const parsed = regex::parse(builder.store(), text, regex::Matching::Whole);
	if (!parsed) { return refuse_regex(parsed.error(), ""); }
	auto const start = builder.nonterminal();
	builder.rule(start, {builder.lexeme(*parsed, Mode::Greedy, std::nullopt)});
	return Grammar::compile(std::move(builder), start, Alphabet::Bytes);
}

export [[nodiscard]] auto compile_schema(std::string_view text) -> core::Result<Grammar, GrammarError> {
	auto builder = Builder{request_bounds};
	auto usage = Usage{};
	return read_document(text, "", json::RawNumber{}).and_then([&](json::DomValue const& doc) {
		auto compiler = SchemaCompiler{builder, doc, "", {.markers = {}, .readback = Readback::Client, .top_numbers_excluded = regex::nothing, .top_casts = {}}, usage};
		return compiler.value(doc, "", Types::all(), 0).and_then([&](Symbol json) {
			auto const start = builder.nonterminal();
			builder.rule(start, {json});
			return Grammar::compile(std::move(builder), start, Alphabet::Bytes);
		});
	});
}

}
