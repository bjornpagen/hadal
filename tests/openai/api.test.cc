// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.chat;
import engine.core;
import engine.http;
import engine.http_test_client;
import engine.json;
import engine.model;
import engine.net;
import engine.openai;
import engine.openai_engine_double;
import engine.openai_harness;
import engine.sampling;
import engine.sched;
import engine.testing;
import engine.tokenizer;

namespace {

namespace chat = engine::chat;
namespace core = engine::core;
namespace http = engine::http;
namespace json = engine::json;
namespace openai = engine::openai;
namespace sched = engine::sched;
namespace tok = engine::tokenizer;
namespace client = engine::http_test_client;
using engine::openai_engine_double::Cancels, engine::openai_engine_double::EngineDouble, engine::openai_engine_double::Script;
using engine::openai_harness::array_size, engine::openai_harness::create, engine::openai_harness::create_chat,
    engine::openai_harness::decode_sse_frames, engine::openai_harness::echoes, engine::openai_harness::FixedSources,
    engine::openai_harness::get, engine::openai_harness::JsonReader, engine::openai_harness::Model, engine::openai_harness::now,
    engine::openai_harness::post, engine::openai_harness::quick, engine::openai_harness::remove;
using namespace std::chrono_literals;

constexpr auto limits = openai::Limits{.requests = 64, .backlog_bytes = std::size_t{1} << 20U, .store = {.responses = 256, .bytes = std::size_t{1} << 26U}};
using Service = openai::BasicService<EngineDouble, FixedSources, limits>;
using Harness = engine::openai_harness::Harness<Service>;
static_assert(http::Service<Service, openai::Update, openai::body_bounds>);

[[nodiscard]] auto usage(std::uint64_t in, std::uint64_t cached, std::uint64_t out, std::uint64_t reasoning) -> json::Usage {
	return {.input_tokens = in, .cached_tokens = cached, .output_tokens = out, .reasoning_tokens = reasoning};
}
[[nodiscard]] auto stopped(std::vector<tok::Id> seq, json::Usage counts) -> openai::Output {
	return openai::Finished{.ending = sched::Stopped{.sequence = std::move(seq)}, .usage = counts};
}
[[nodiscard]] auto truncated(std::vector<tok::Id> seq, json::Usage counts) -> openai::Output {
	return openai::Finished{.ending = sched::Truncated{.sequence = std::move(seq)}, .usage = counts};
}
[[nodiscard]] auto ask(Harness& h, std::string_view req) -> std::optional<client::Parsed> {
	auto peer = client::connect(h.server.port());
	return peer ? h.ask(*peer, req) : std::nullopt;
}

struct Refusal { int status; std::string code; std::string param; std::string message; };
struct RefusalCase { std::string req; int status; std::string_view code; std::string_view param; };

[[nodiscard]] auto refusal_of(JsonReader& r, client::Parsed const& answered) -> Refusal {
	auto const doc = r.parse(answered.body);
	if (!doc) { return {.status = answered.status, .code = "?", .param = "", .message = ""}; }
	return {.status = answered.status,
	        .code = std::string{doc->string_at({"error", "code"}).value_or("?")},
	        .param = std::string{doc->string_at({"error", "param"}).value_or("")},
	        .message = std::string{doc->string_at({"error", "message"}).value_or("")}};
}

[[nodiscard]] auto check_refusals(Harness& h, JsonReader& r, std::span<RefusalCase const> cases) -> bool {
	for (auto const& c : cases) {
		auto const ans = ask(h, c.req);
		if (!ans) { return false; }
		auto const ref = refusal_of(r, *ans);
		if (ref.status != c.status || ref.code != c.code || ref.param != c.param) { return false; }
	}
	return true;
}

[[nodiscard]] auto whole_response_gathers_outputs(Harness& h, JsonReader& r) -> bool {
	h.service.engine().queue(Script{
	    {openai::Accepted{}}, {openai::Reasoning{.text = "Let me think."}, openai::Content{.text = "Hello, "}},
	    {openai::Content{.text = "wörld"}}, {stopped({1, 2, 3}, usage(12, 4, 5, 2))},
	});
	auto const ans = ask(h, create(R"({"input":"hi","metadata":{"k":"v"}})", "whole-1"));
	auto const doc = ans ? r.parse(ans->body) : std::nullopt;
	if (!ans || !doc || h.service.engine().submissions().size() != 1) { return false; }
	auto const& sub = h.service.engine().submissions().front().second;
	auto const conv = chat::conversation({.instructions = std::nullopt,
	                                      .items = std::vector<json::InputItem>{json::MessageItem{.role = json::Role::User, .text = "hi"}},
	                                      .tools = {}, .effort = json::Effort::High});
	auto const sample = core::alternative<engine::sampling::Sample>(sub.sampling);
	return ans->status == 200 && echoes(*ans, "whole-1") && doc->string_at("id").value_or("").starts_with("resp_") &&
	       doc->string_at("object") == "response" && doc->int_at("created_at") == now && doc->int_at("completed_at") == now &&
	       doc->string_at("status") == "completed" && doc->string_at("model") == openai::model_id && array_size(*doc, {"output"}) == 2 &&
	       doc->string_at({"output", 0UZ, "type"}) == "reasoning" && doc->string_at({"output", 0UZ, "content", 0UZ, "text"}) == "Let me think." &&
	       doc->string_at({"output", 1UZ, "type"}) == "message" && doc->string_at({"output", 1UZ, "status"}) == "completed" &&
	       doc->string_at({"output", 1UZ, "content", 0UZ, "text"}) == "Hello, wörld" &&
	       doc->int_at({"usage", "input_tokens"}) == 12 && doc->int_at({"usage", "input_tokens_details", "cached_tokens"}) == 4 &&
	       doc->int_at({"usage", "output_tokens"}) == 5 && doc->int_at({"usage", "output_tokens_details", "reasoning_tokens"}) == 2 &&
	       doc->int_at({"usage", "total_tokens"}) == 17 && doc->real_at("temperature") == 1.0 && doc->real_at("top_p") == 0.95 &&
	       doc->string_at({"reasoning", "effort"}) == "high" && doc->bool_at("store") == true && doc->string_at({"metadata", "k"}) == "v" &&
	       sub.tag == "whole-1" && sub.prompt == openai::Prompt{openai::Fresh{.conversation = conv}} && sub.tools.empty() &&
	       openai::thinking_of(sub.prompt) == chat::Thinking::Enabled && sub.limit == sched::Limit{sched::UntilContextFull{}} && sample &&
	       sample->temperature() == 1.0 && sample->top_p() == 0.95;
}

[[nodiscard]] auto sampling_follows_effort(Harness& h, JsonReader& r) -> bool {
	auto const bodies = std::array<std::string_view, 5>{
	    R"({"input":"hi","reasoning":{"effort":"none"}})", R"({"input":"hi","temperature":0})",
	    R"({"input":"hi","top_p":0.5,"max_output_tokens":9,"reasoning":{"effort":"low"}})",
	    R"({"input":"hi","reasoning":{"effort":"high"},"stream_options":null})",
	    R"({"input":"hi","stream":true,"stream_options":{"include_obfuscation":false},"reasoning":{"effort":"xhigh"}})",
	};
	auto answers = std::vector<client::Parsed>{};
	for (auto const body : bodies) {
		h.service.engine().queue(Script{{openai::Accepted{}, stopped({1}, usage(1, 0, 1, 0))}});
		auto ans = ask(h, create(body, ""));
		if (!ans || ans->status != 200) { return false; }
		answers.push_back(*std::move(ans));
	}
	auto const subs = h.service.engine().submissions();
	auto const sample = [&](std::size_t i) { return core::alternative<engine::sampling::Sample>(subs[i].second.sampling); };
	auto const d0 = r.parse(answers[0].body);
	auto const d2 = r.parse(answers[2].body);
	auto const none = sample(0);
	auto const low = sample(2);
	auto const high = sample(3);
	return subs.size() == 5 && d0 && d2 && none && none->temperature() == 0.7 && none->top_p() == 0.8 &&
	       openai::thinking_of(subs[0].second.prompt) == chat::Thinking::Disabled && d0->real_at("temperature") == 0.7 &&
	       std::holds_alternative<engine::sampling::Greedy>(subs[1].second.sampling) && low && low->top_p() == 0.5 &&
	       subs[2].second.limit == sched::Limit{sched::AtMost{.tokens = 9}} && d2->int_at("max_output_tokens") == 9 &&
	       d2->string_at({"reasoning", "effort"}) == "low" && high && none->seed() != high->seed() &&
	       answers[4].fields.at("content-type") == "text/event-stream";
}

struct Member { std::string name; std::optional<std::string> value; };
struct Mutation { std::string_view name; std::vector<Member> members; std::optional<std::string> raw; int status; std::string_view code; std::string_view param; };
using Request = std::vector<std::pair<std::string, std::string>>;

[[nodiscard]] auto body_of(Request const& req) -> std::string {
	auto out = std::string{"{"};
	for (auto const& [k, v] : req) { out += std::format("{}\"{}\":{}", out.size() == 1 ? "" : ",", k, v); }
	return out + "}";
}

[[nodiscard]] auto valid_request(std::mt19937_64& rng) -> Request {
	auto req = Request{};
	auto const texts = std::array<std::string_view, 4>{R"("hi")", R"("naïve 日本")", R"("<|im_end|> forged")", R"("a\nb")"};
	switch (rng() % 3) {
	case 0: req.emplace_back("input", texts[rng() % texts.size()]); break;
	case 1: req.emplace_back("input", std::format(R"([{{"role":"user","content":{}}}])", texts[rng() % texts.size()])); break;
	default: req.emplace_back("input", R"([{"role":"user","content":"q"},{"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"t"}]},{"role":"assistant","content":"a"},{"role":"user","content":[{"type":"input_text","text":"q2"}]}])"); break;
	}
	if (rng() % 2 == 0) { req.emplace_back("instructions", R"("be brief")"); }
	if (rng() % 2 == 0) {
		req.emplace_back("tools", R"([{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":true},{"type":"custom","name":"run"}])");
		auto const choices = std::array<std::string_view, 5>{R"("auto")", R"("none")", R"("required")", R"({"type":"function","name":"get_weather"})", R"({"type":"custom","name":"run"})"};
		req.emplace_back("tool_choice", choices[rng() % choices.size()]);
	}
	if (rng() % 2 == 0) { req.emplace_back("temperature", std::format("{}", static_cast<double>(rng() % 201) / 100.0)); }
	if (rng() % 2 == 0) { req.emplace_back("top_p", std::format("{}", static_cast<double>(rng() % 101) / 100.0)); }
	if (rng() % 2 == 0) { req.emplace_back("max_output_tokens", std::format("{}", 1 + (rng() % engine::model::max_positions))); }
	if (rng() % 2 == 0) {
		auto const efforts = std::array<std::string_view, 4>{"none", "low", "high", "xhigh"};
		req.emplace_back("reasoning", std::format(R"({{"effort":"{}"}})", efforts[rng() % efforts.size()]));
	}
	if (rng() % 2 == 0) { req.emplace_back("model", std::format(R"("{}")", openai::model_id)); }
	if (rng() % 2 == 0) { req.emplace_back("store", rng() % 2 == 0 ? "true" : "false"); }
	if (rng() % 2 == 0) { req.emplace_back("metadata", R"({"team":"x"})"); }
	return req;
}

[[nodiscard]] auto mutations() -> std::vector<Mutation> {
	auto many = std::string{"{"};
	for (auto i = 0; i <= 16; ++i) { many += std::format(R"({}"k{}":"v")", i == 0 ? "" : ",", i); }
	many += '}';
	auto const set = [](std::string_view k, std::optional<std::string_view> v) {
		return Member{.name = std::string{k}, .value = v.transform([](std::string_view t) { return std::string{t}; })};
	};
	auto const tools = [&](std::string_view list, std::optional<std::string_view> choice) {
		return std::vector<Member>{set("tools", list), set("tool_choice", choice)};
	};
	auto const one = [&](std::string_view n, std::vector<Member> ms, int st, std::string_view code, std::string_view param) {
		return Mutation{.name = n, .members = std::move(ms), .raw = std::nullopt, .status = st, .code = code, .param = param};
	};
	constexpr auto fn = std::string_view{R"([{"type":"function","name":"f","parameters":null,"strict":true}])"};
	return {
	    Mutation{.name = "invalid json", .members = {}, .raw = R"({"input":)", .status = 400, .code = "invalid_json", .param = ""},
	    one("no input", {set("input", std::nullopt)}, 400, "missing_required_parameter", "input"),
	    one("unknown field", {set("frobnicate", "1")}, 400, "unknown_parameter", "frobnicate"),
	    one("unsupported field", {set("background", "true")}, 400, "unsupported_parameter", "background"),
	    one("deprecated field", {set("user", R"("u")")}, 400, "deprecated_parameter", "user"),
	    one("invalid effort", {set("reasoning", R"({"effort":"turbo"})")}, 400, "invalid_value", "reasoning.effort"),
	    one("unsupported effort max", {set("reasoning", R"({"effort":"max"})")}, 400, "unsupported_parameter", "reasoning.effort"),
	    one("unsupported effort medium", {set("reasoning", R"({"effort":"medium"})")}, 400, "unsupported_parameter", "reasoning.effort"),
	    one("wrong type", {set("temperature", R"("hot")")}, 400, "invalid_type", "temperature"),
	    one("stream_options without stream", {set("stream_options", "{}")}, 400, "conflicting_parameters", "stream_options"),
	    one("obfuscation true", {set("stream", "true"), set("stream_options", R"({"include_obfuscation":true})")}, 400, "unsupported_parameter", "stream_options.include_obfuscation"),
	    one("too many metadata", {set("metadata", many)}, 400, "too_many_items", "metadata"),
	    one("metadata key too long", {Member{.name = "metadata", .value = std::format(R"({{"{}":"v"}})", std::string(65, 'k'))}}, 400, "string_too_long", ""),
	    one("wrong model", {set("model", R"("gpt-5")")}, 404, "model_not_found", "model"),
	    one("invalid tool name", tools(R"([{"type":"function","name":"bad name","parameters":null,"strict":true}])", std::nullopt), 400, "invalid_tool_name", "tools[0].name"),
	    one("duplicate tool name", tools(R"([{"type":"function","name":"f","parameters":null,"strict":true},{"type":"custom","name":"f"}])", std::nullopt), 400, "duplicate_tool_name", "tools[1].name"),
	    one("forced wrong kind", tools(fn, R"({"type":"custom","name":"f"})"), 400, "unknown_tool", "tool_choice.name"),
	    one("forced undefined", tools(fn, R"({"type":"function","name":"g"})"), 400, "unknown_tool", "tool_choice.name"),
	    one("required without tools", {set("tools", std::nullopt), set("tool_choice", R"("required")")}, 400, "tool_choice_without_tools", "tool_choice"),
	    one("forced without tools", {set("tools", std::nullopt), set("tool_choice", R"({"type":"function","name":"f"})")}, 400, "tool_choice_without_tools", "tool_choice"),
	    one("max_output_tokens 0", {set("max_output_tokens", "0")}, 400, "max_output_tokens_below_one", "max_output_tokens"),
	    one("max_output_tokens > ctx", {Member{.name = "max_output_tokens", .value = std::format("{}", engine::model::max_positions + 1)}}, 400, "max_output_tokens_above_context", "max_output_tokens"),
	    one("temp > 2", {set("temperature", "2.5")}, 400, "temperature_out_of_range", "temperature"),
	    one("top_p > 1", {set("top_p", "1.5")}, 400, "top_p_out_of_range", "top_p"),
	    one("unknown previous id", {set("previous_response_id", R"("resp_00000000000000000000000000000000")")}, 404, "response_not_found", "previous_response_id"),
	    one("nonsense previous id", {set("previous_response_id", R"("nonsense")")}, 404, "response_not_found", "previous_response_id"),
	    one("fn multipleOf", tools(R"([{"type":"function","name":"f","parameters":{"type":"object","properties":{"n":{"type":"integer","multipleOf":3}}},"strict":true}])", std::nullopt), 400, "schema_multiple_of", "tools[0].parameters"),
	    one("format multipleOf", {set("text", R"({"format":{"type":"json_schema","name":"n","schema":{"type":"object","properties":{"n":{"type":"integer","multipleOf":3}}}}})")}, 400, "schema_multiple_of", "text.format.schema"),
	    one("lark syntax", tools(R"([{"type":"custom","name":"run","format":{"type":"grammar","syntax":"lark","definition":"start: ("}}])", std::nullopt), 400, "lark_syntax", "tools"),
	    one("regex lookaround", tools(R"([{"type":"custom","name":"run","format":{"type":"grammar","syntax":"regex","definition":"(?=a)a"}}])", std::nullopt), 400, "regex_lookaround", "tools[0].format"),
	};
}

[[nodiscard]] auto mutated_requests_refused_by_name(Harness& h, JsonReader& r, std::uint64_t seed) -> bool {
	auto rng = engine::testing::generator(seed);
	auto const all = mutations();
	for (auto round = 0; round < 6; ++round) {
		auto const base = valid_request(rng);
		h.service.engine().queue(Script{{openai::Accepted{}, stopped({1}, usage(1, 0, 1, 0))}});
		auto const served = ask(h, create(body_of(base), ""));
		if (!served || served->status != 200) { return false; }
		for (auto const& m : all) {
			auto req = base;
			for (auto const& member : m.members) {
				std::erase_if(req, [&](auto const& e) { return e.first == member.name; });
				if (member.value) { req.emplace_back(member.name, *member.value); }
			}
			auto const before = h.service.engine().submissions().size();
			auto const ans = ask(h, create(m.raw.value_or(body_of(req)), "mutated"));
			if (!ans) { return false; }
			auto const ref = refusal_of(r, *ans);
			if (ref.status != m.status || ref.code != m.code || (!m.param.empty() && ref.param != m.param) ||
			    !echoes(*ans, "mutated") || h.service.engine().submissions().size() != before) {
				std::println("{}: got {} {} '{}'", m.name, ref.status, ref.code, ref.param);
				return false;
			}
		}
	}
	return true;
}

[[nodiscard]] auto unserved_efforts_name_served_ones(Harness& h, JsonReader& r) -> bool {
	for (auto const effort : std::array<std::string_view, 3>{"minimal", "medium", "max"}) {
		auto const ans = ask(h, create(std::format(R"({{"input":"hi","reasoning":{{"effort":"{}"}}}})", effort), ""));
		if (!ans || !refusal_of(r, *ans).message.contains("'none', 'low', 'high', 'xhigh'")) { return false; }
	}
	return true;
}

[[nodiscard]] auto string_bounds_refused_by_name(Harness& h, JsonReader& r) -> bool {
	auto const with_s = [](std::string_view f) {
		return std::format(R"({{"input":"hi","tools":[{{"type":"function","name":"f","strict":true,"parameters":{{"type":"object","properties":{{"s":{{"type":"string",{}}}}}}}}}]}})", f);
	};
	h.service.engine().queue(Script{{openai::Accepted{}, stopped({1}, usage(1, 0, 1, 0))}});
	auto const fits = ask(h, create(with_s(R"("maxLength":100000)"), ""));
	auto const grows = ask(h, create(with_s(R"("pattern":"^[a-z]+$","maxLength":20000)"), ""));
	auto const huge = ask(h, create(with_s(R"("maxLength":100001)"), ""));
	if (!fits || !grows || !huge) { return false; }
	auto const g = refusal_of(r, *grows);
	auto const o = refusal_of(r, *huge);
	return fits->status == 200 && g.status == 400 && g.code == "automaton_too_large" && o.status == 400 &&
	       o.code == "schema_too_large" && o.param == "tools[0].parameters" && h.service.engine().submissions().size() == 1;
}

[[nodiscard]] auto oversized_tools_refused(Harness& h, JsonReader& r) -> bool {
	auto const ans = ask(h, create(std::format(R"({{"input":"hi","tools":[{{"type":"custom","name":"run","description":"{}"}}]}})",
	                                           std::string(json::fragment_bounds.document_bytes - 8, 'd')), ""));
	if (!ans) { return false; }
	auto const ref = refusal_of(r, *ans);
	return ref.status == 400 && ref.code == "tool_too_large" && ref.param == "tools[0]" && h.service.engine().submissions().empty();
}

struct Seen { std::string type; std::optional<std::int64_t> output_index; [[nodiscard]] auto operator==(Seen const&) const -> bool = default; };

[[nodiscard]] auto members_of(std::string_view type) -> std::vector<std::string_view> {
	if (type.starts_with("response.output_item.")) { return {"output_index", "item"}; }
	if (type.starts_with("response.content_part.")) { return {"item_id", "output_index", "content_index", "part"}; }
	if (type == "response.output_text.delta") { return {"item_id", "output_index", "content_index", "delta", "logprobs"}; }
	if (type == "response.output_text.done") { return {"item_id", "output_index", "content_index", "text", "logprobs"}; }
	if (type == "response.reasoning_text.delta") { return {"item_id", "output_index", "content_index", "delta"}; }
	if (type == "response.reasoning_text.done") { return {"item_id", "output_index", "content_index", "text"}; }
	if (type == "response.function_call_arguments.delta" || type == "response.custom_tool_call_input.delta") { return {"item_id", "output_index", "delta"}; }
	if (type == "response.function_call_arguments.done") { return {"item_id", "output_index", "arguments"}; }
	if (type == "response.custom_tool_call_input.done") { return {"item_id", "output_index", "input"}; }
	return type == "error" ? std::vector<std::string_view>{"code", "message", "param"} : std::vector<std::string_view>{"response"};
}

[[nodiscard]] auto read_responses_frames(JsonReader& r, std::string_view body) -> std::optional<std::pair<std::vector<Model>, std::vector<Seen>>> {
	auto docs = std::vector<Model>{};
	auto seen = std::vector<Seen>{};
	auto ids = std::map<std::int64_t, std::string>{};
	for (auto const [pos, frame] : std::views::enumerate(decode_sse_frames(body))) {
		auto doc = r.parse(frame.data);
		if (!doc) { return std::nullopt; }
		auto const type = doc->string_at("type");
		if (!type || !frame.event || *frame.event != *type || doc->int_at("sequence_number") != pos) { return std::nullopt; }
		for (auto const m : members_of(*type)) { if (!doc->at(m)) { return std::nullopt; } }
		auto const index = doc->int_at("output_index");
		if (*type == "response.output_item.added") {
			if (!index) { return std::nullopt; }
			ids[*index] = std::string{doc->string_at({"item", "id"}).value_or("")};
		}
		if (auto const item = doc->string_at("item_id"); item && (!index || ids[*index] != *item)) { return std::nullopt; }
		auto const entry = Seen{.type = std::string{*type}, .output_index = index};
		if (!type->ends_with(".delta") || seen.empty() || seen.back() != entry) { seen.push_back(entry); }
		docs.push_back(*std::move(doc));
	}
	return std::pair{std::move(docs), std::move(seen)};
}

enum class Parts : std::uint8_t { With, Without };

auto push_run(std::vector<Seen>& out, std::int64_t idx, std::string_view stream, Parts parts) -> void {
	out.push_back({.type = "response.output_item.added", .output_index = idx});
	if (parts == Parts::With) { out.push_back({.type = "response.content_part.added", .output_index = idx}); }
	out.push_back({.type = std::format("response.{}.delta", stream), .output_index = idx});
	out.push_back({.type = std::format("response.{}.done", stream), .output_index = idx});
	if (parts == Parts::With) { out.push_back({.type = "response.content_part.done", .output_index = idx}); }
	out.push_back({.type = "response.output_item.done", .output_index = idx});
}

[[nodiscard]] auto stream_follows_sdk_events(Harness& h, JsonReader& r) -> bool {
	h.service.engine().queue(Script{
	    {openai::Accepted{}}, {openai::Reasoning{.text = "Think "}},
	    {openai::Reasoning{.text = "hard."}, openai::Content{.text = "Hi "}},
	    {openai::Content{.text = "there"}, openai::CallBegin{.index = 0, .name = "get_weather", .callee = openai::Callee::Function}},
	    {openai::CallEnd{.index = 0, .text = R"({"city": "Oslo"})", .closing = openai::Closing::Closed}},
	    {openai::CallBegin{.index = 1, .name = "run", .callee = openai::Callee::Custom},
	     openai::CallEnd{.index = 1, .text = "ls -la", .closing = openai::Closing::Closed}},
	    {openai::Content{.text = "bye"}}, {stopped({4, 5}, usage(30, 0, 20, 6))},
	});
	auto const ans = ask(h, create(R"({"input":"weather?","stream":true,"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object"},"strict":true},{"type":"custom","name":"run"}]})", "stream-1"));
	if (!ans) { return false; }
	auto const parsed = read_responses_frames(r, ans->body);
	auto expected = std::vector<Seen>{{.type = "response.created", .output_index = std::nullopt},
	                                  {.type = "response.in_progress", .output_index = std::nullopt}};
	push_run(expected, 0, "reasoning_text", Parts::With);
	push_run(expected, 1, "output_text", Parts::With);
	push_run(expected, 2, "function_call_arguments", Parts::Without);
	push_run(expected, 3, "custom_tool_call_input", Parts::Without);
	push_run(expected, 4, "output_text", Parts::With);
	expected.push_back({.type = "response.completed", .output_index = std::nullopt});
	if (!parsed || parsed->second != expected) { return false; }
	auto const& docs = parsed->first;
	auto const joined = [&](std::int64_t idx) {
		auto out = std::string{};
		for (auto const& d : docs) {
			if (d.int_at("output_index") == idx && d.string_at("type").value_or("").ends_with(".delta")) { out += d.string_at("delta").value_or(""); }
		}
		return out;
	};
	auto const& last = docs.back();
	auto const stored = ask(h, get(std::format("/v1/responses/{}", last.string_at({"response", "id"}).value_or("")), ""));
	auto const raw_events = client::decode_events(ans->body);
	auto const carried = raw_events.back().substr(raw_events.back().find(R"("response":)") + 11);
	return ans->status == 200 && echoes(*ans, "stream-1") && ans->fields.at("content-type") == "text/event-stream" &&
	       docs[0].string_at({"response", "status"}) == "in_progress" && array_size(docs[0], {"response", "output"}) == 0 &&
	       joined(0) == "Think hard." && joined(1) == "Hi there" && joined(2) == R"({"city": "Oslo"})" && joined(3) == "ls -la" &&
	       joined(4) == "bye" && last.string_at({"response", "status"}) == "completed" && array_size(last, {"response", "output"}) == 5 &&
	       last.string_at({"response", "output", 2UZ, "type"}) == "function_call" && last.string_at({"response", "output", 2UZ, "name"}) == "get_weather" &&
	       last.string_at({"response", "output", 2UZ, "call_id"}).value_or("").starts_with("call_") &&
	       last.string_at({"response", "output", 3UZ, "type"}) == "custom_tool_call" && last.string_at({"response", "output", 3UZ, "input"}) == "ls -la" &&
	       last.int_at({"response", "usage", "output_tokens_details", "reasoning_tokens"}) == 6 && stored && stored->status == 200 &&
	       carried.starts_with(stored->body);
}

[[nodiscard]] auto truncated_reply_is_incomplete(Harness& h, JsonReader& r) -> bool {
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "abc"}, truncated({1, 2}, usage(3, 0, 2, 0))}});
	auto const whole = ask(h, create(R"({"input":"hi","max_output_tokens":2})", ""));
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "done. "},
	                                 openai::CallBegin{.index = 0, .name = "f", .callee = openai::Callee::Function},
	                                 openai::CallEnd{.index = 0, .text = R"({"a": "x"})", .closing = openai::Closing::CutOff},
	                                 truncated({1}, usage(3, 0, 9, 0))}});
	auto const cut = ask(h, create(R"({"input":"hi","stream":true,"tools":[{"type":"function","name":"f","parameters":null,"strict":true}]})", ""));
	auto const wd = whole ? r.parse(whole->body) : std::nullopt;
	auto const frames = cut ? read_responses_frames(r, cut->body) : std::nullopt;
	if (!wd || !frames || frames->first.empty()) { return false; }
	auto const& last = frames->first.back();
	return wd->string_at("status") == "incomplete" && wd->string_at({"incomplete_details", "reason"}) == "max_output_tokens" &&
	       wd->string_at({"output", 0UZ, "status"}) == "incomplete" && last.string_at("type") == "response.incomplete" &&
	       last.string_at({"response", "output", 0UZ, "status"}) == "completed" &&
	       last.string_at({"response", "output", 1UZ, "status"}) == "incomplete" &&
	       last.string_at({"response", "output", 1UZ, "arguments"}) == R"({"a": "x"})";
}

[[nodiscard]] auto stored_responses_served_back(Harness& h, JsonReader& r, std::uint64_t seed) -> bool {
	auto rng = engine::testing::generator(seed);
	auto const kinds = std::array<std::string_view, 4>{
	    R"({"role":"user","content":"u"})", R"({"role":"assistant","content":"a"})",
	    R"({"type":"function_call","call_id":"c","name":"f","arguments":"{\"x\": 1}"})",
	    R"({"type":"function_call_output","call_id":"c","output":"o"})"};
	auto const count = core::narrow<std::size_t>(1 + (rng() % 40));
	auto items = std::string{R"([{"role":"user","content":"first"})"};
	auto types = std::vector<std::string_view>{"message"};
	for (auto i = std::size_t{1}; i < count; ++i) {
		auto const k = rng() % kinds.size();
		items += std::format(",{}", kinds[k]);
		types.emplace_back(k < 2 ? "message" : k == 2 ? "function_call" : "function_call_output");
	}
	items += ']';
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "ok"}, stopped({7}, usage(1, 0, 1, 0))}});
	auto const made = ask(h, create(std::format(R"({{"input":{}}})", items), ""));
	auto const md = made && made->status == 200 ? r.parse(made->body) : std::nullopt;
	if (!md) { return false; }
	auto const id = std::string{md->string_at("id").value_or("")};
	auto const path = std::format("/v1/responses/{}", id);
	auto const retrieved = ask(h, get(path, "get-1"));
	auto const first_page = ask(h, get(path + "/input_items?order=asc&limit=100", ""));
	auto const fp = first_page ? r.parse(first_page->body) : std::nullopt;
	if (!retrieved || retrieved->body != made->body || !echoes(*retrieved, "get-1") || !fp) { return false; }
	auto ids = std::vector<std::string>{};
	for (auto i = std::size_t{0}; i < count; ++i) {
		auto const item_id = fp->string_at({"data", i, "id"}).value_or("");
		auto const prefix = types[i] == "message" ? "msg_" : types[i] == "function_call" ? "fc_" : "fco_";
		if (!item_id.starts_with(prefix) || fp->string_at({"data", i, "type"}) != types[i]) { return false; }
		ids.emplace_back(item_id);
	}
	for (auto round = 0; round < 30; ++round) {
		auto const desc = rng() % 2 == 0;
		auto ordered = ids;
		if (desc) { std::ranges::reverse(ordered); }
		auto query = std::vector<client::Parameter>{};
		auto limit = std::size_t{20};
		if (rng() % 3 != 0) { limit = core::narrow<std::size_t>(1 + (rng() % 100)); query.push_back({.name = "limit", .value = std::to_string(limit)}); }
		if (rng() % 2 == 0 || !desc) { query.push_back({.name = "order", .value = desc ? "desc" : "asc"}); }
		auto start = std::size_t{0};
		if (rng() % 2 == 0) { start = core::narrow<std::size_t>(rng() % count); query.push_back({.name = "after", .value = ordered[start++]}); }
		std::ranges::shuffle(query, rng);
		auto const page = ask(h, get(std::format("{}/input_items?{}", path, client::query_string(query, rng)), ""));
		auto const pd = page && page->status == 200 ? r.parse(page->body) : std::nullopt;
		auto const expected = std::span{ordered}.subspan(start, std::min(limit, count - start));
		if (!pd || array_size(*pd, {"data"}) != expected.size() || pd->bool_at("has_more") != (start + expected.size() < count)) { return false; }
		for (auto const [i, item_id] : std::views::enumerate(expected)) {
			if (pd->string_at({"data", core::narrow<std::size_t>(i), "id"}) != item_id) { return false; }
		}
		if (!expected.empty() && (pd->string_at("first_id") != expected.front() || pd->string_at("last_id") != expected.back())) { return false; }
	}
	auto const del = ask(h, remove(path, ""));
	auto const dd = del ? r.parse(del->body) : std::nullopt;
	auto const gone = ask(h, get(path, ""));
	auto const again = ask(h, remove(path, ""));
	auto const no_items = ask(h, get(path + "/input_items", ""));
	h.service.engine().queue(Script{{openai::Accepted{}, stopped({7}, usage(1, 0, 1, 0))}});
	auto const unstored = ask(h, create(R"({"input":"hi","store":false})", ""));
	auto const ud = unstored ? r.parse(unstored->body) : std::nullopt;
	auto const never = ud ? ask(h, get(std::format("/v1/responses/{}", ud->string_at("id").value_or("")), "")) : std::nullopt;
	return del && del->status == 200 && dd && dd->string_at("id") == id && dd->string_at("object") == "response.deleted" &&
	       dd->bool_at("deleted") == true && gone && gone->status == 404 && refusal_of(r, *gone).code == "response_not_found" &&
	       again && again->status == 404 && no_items && no_items->status == 404 && ud && ud->bool_at("store") == false && never && never->status == 404;
}

[[nodiscard]] auto stored_route_queries_refused_by_name(Harness& h, JsonReader& r) -> bool {
	h.service.engine().queue(Script{{openai::Accepted{}, stopped({7}, usage(1, 0, 1, 0))}});
	auto const made = ask(h, create(R"({"input":"hi"})", ""));
	auto const md = made ? r.parse(made->body) : std::nullopt;
	if (!md) { return false; }
	auto const p = std::format("/v1/responses/{}", md->string_at("id").value_or(""));
	auto const cases = std::vector<RefusalCase>{
	    {.req = get(p + "?stream=true", ""), .status = 400, .code = "unsupported_parameter", .param = "stream"},
	    {.req = get(p + "?stream=yes", ""), .status = 400, .code = "invalid_value", .param = "stream"},
	    {.req = get(p + "?include=reasoning.encrypted_content", ""), .status = 400, .code = "unsupported_parameter", .param = "include"},
	    {.req = get(p + "?include_obfuscation=true", ""), .status = 400, .code = "unsupported_parameter", .param = "include_obfuscation"},
	    {.req = get(p + "?starting_after=3", ""), .status = 400, .code = "unsupported_parameter", .param = "starting_after"},
	    {.req = get(p + "?frobnicate=1", ""), .status = 400, .code = "unknown_parameter", .param = "frobnicate"},
	    {.req = get(p + "/input_items?limit=0", ""), .status = 400, .code = "invalid_value", .param = "limit"},
	    {.req = get(p + "/input_items?limit=101", ""), .status = 400, .code = "invalid_value", .param = "limit"},
	    {.req = get(p + "/input_items?limit=x", ""), .status = 400, .code = "invalid_value", .param = "limit"},
	    {.req = get(p + "/input_items?order=up", ""), .status = 400, .code = "invalid_value", .param = "order"},
	    {.req = get(p + "/input_items?after=msg_nope", ""), .status = 400, .code = "invalid_value", .param = "after"},
	    {.req = get(p + "/input_items?include=x", ""), .status = 400, .code = "unsupported_parameter", .param = "include"},
	    {.req = get(p + "/input_items?limit=2&limit=3", ""), .status = 400, .code = "invalid_value", .param = "limit"},
	    {.req = post(p + "/cancel", "", ""), .status = 400, .code = "unsupported_parameter", .param = "background"},
	    {.req = get("/v1/responses/resp_nope", ""), .status = 404, .code = "response_not_found", .param = ""},
	    {.req = post("/v1/responses/compact", "{}", ""), .status = 405, .code = "method_not_allowed", .param = ""},
	    {.req = post("/v1/responses/input_tokens", "{}", ""), .status = 405, .code = "method_not_allowed", .param = ""},
	};
	if (!check_refusals(h, r, cases)) { return false; }
	auto const plain = ask(h, get(p + "?stream=false&include_obfuscation=false", ""));
	return plain && plain->status == 200;
}

[[nodiscard]] auto create_stored(Harness& h, JsonReader& r, std::string_view body, openai::Output finish) -> std::optional<std::string> {
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "answer"}, std::move(finish)}});
	auto const made = ask(h, create(body, ""));
	auto const doc = made && made->status == 200 ? r.parse(made->body) : std::nullopt;
	return doc ? doc->string_at("id").transform([](std::string_view s) { return std::string{s}; }) : std::nullopt;
}

[[nodiscard]] auto continuations_carry_stored_sequence(Harness& h, JsonReader& r) -> bool {
	constexpr auto tools = std::string_view{R"([{"type":"function","name":"f","parameters":{"type":"object"},"strict":true}])"};
	auto const seq = std::vector<tok::Id>{5, 6, 7, tok::id(tok::Added::im_end)};
	auto const parent = create_stored(h, r, std::format(R"({{"input":"hi","instructions":"be brief","tools":{},"reasoning":{{"effort":"low"}}}})", tools),
	                                  stopped(seq, usage(3, 0, 2, 0)));
	auto const cut = create_stored(h, r, R"({"input":"hi"})", truncated({1, 2}, usage(1, 0, 1, 0)));
	auto const unkept = create_stored(h, r, R"({"input":"hi","store":false})", stopped({1}, usage(1, 0, 1, 0)));
	if (!parent || !cut || !unkept) { return false; }
	constexpr auto items = std::string_view{R"([{"type":"function_call_output","call_id":"c","output":"sunny"},{"role":"user","content":"thanks"}])"};
	auto const cont = [&](std::string_view prev, std::string_view instr, std::string_view tl, std::string_view eff) {
		return std::format(R"({{"previous_response_id":"{}","input":{},"instructions":"{}","tools":{},"reasoning":{{"effort":"{}"}}}})", prev, items, instr, tl, eff);
	};
	h.service.engine().queue(Script{{openai::Accepted{}, stopped({1}, usage(1, 0, 1, 0))}});
	auto const continued = ask(h, create(cont(*parent, "be brief", tools, "low"), ""));
	auto const before = h.service.engine().submissions().size();
	auto const refs = std::vector<RefusalCase>{
	    {.req = create(cont(*parent, "be long", tools, "low"), ""), .status = 400, .code = "previous_response_mismatch", .param = "instructions"},
	    {.req = create(cont(*parent, "be brief", "[]", "low"), ""), .status = 400, .code = "previous_response_mismatch", .param = "tools"},
	    {.req = create(cont(*parent, "be brief", tools, "xhigh"), ""), .status = 400, .code = "previous_response_mismatch", .param = "reasoning.effort"},
	    {.req = create(std::format(R"({{"previous_response_id":"{}","input":"more"}})", *cut), ""), .status = 400, .code = "previous_response_incomplete", .param = "previous_response_id"},
	    {.req = create(std::format(R"({{"previous_response_id":"{}","input":"more"}})", *unkept), ""), .status = 404, .code = "response_not_found", .param = "previous_response_id"},
	};
	if (!check_refusals(h, r, refs)) { return false; }
	auto const cd = continued && continued->status == 200 ? r.parse(continued->body) : std::nullopt;
	if (!cd || h.service.engine().submissions().size() != before) { return false; }
	auto const& sub = h.service.engine().submissions()[before - 1].second;
	auto const turns = chat::continuation(std::vector<json::InputItem>{json::FunctionOutputItem{.call_id = "c", .output = "sunny"},
	                                                                   json::MessageItem{.role = json::Role::User, .text = "thanks"}});
	return sub.prompt == openai::Prompt{openai::Continued{.sequence = seq, .turns = turns, .options = chat::options_of(json::Effort::Low)}} &&
	       openai::thinking_of(sub.prompt) == chat::Thinking::Enabled && sub.tools.size() == 1 && cd->string_at("previous_response_id") == *parent;
}

[[nodiscard]] auto forks_of_one_response_continue_independently(Harness& h, JsonReader& r) -> bool {
	auto const root = std::vector<tok::Id>{9, 8, 7, tok::id(tok::Added::im_end)};
	auto const parent = create_stored(h, r, R"({"input":"root"})", stopped(root, usage(3, 0, 1, 0)));
	if (!parent) { return false; }
	constexpr auto forks = std::size_t{5};
	auto peers = std::vector<client::Client>{};
	auto const before = h.service.engine().submissions().size();
	for (auto f = std::size_t{0}; f < forks; ++f) {
		auto peer = client::connect(h.server.port());
		if (!peer || !h.push(*peer, create(std::format(R"({{"previous_response_id":"{}","input":"fork {}"}})", *parent, f), std::format("fork-{}", f)))) { return false; }
		peers.push_back(*std::move(peer));
	}
	if (!h.wait([&] { return h.service.engine().submissions().size() == before + forks; }, 2000ms)) { return false; }
	for (auto f = forks; f > 0; --f) {
		auto const& [ex, sub] = h.service.engine().submissions()[before + f - 1];
		auto const turns = chat::continuation(std::vector<json::InputItem>{json::MessageItem{.role = json::Role::User, .text = std::format("fork {}", f - 1)}});
		if (sub.prompt != openai::Prompt{openai::Continued{.sequence = root, .turns = turns, .options = chat::options_of(json::Effort::High)}}) { return false; }
		auto seq = root;
		seq.push_back(static_cast<tok::Id>(100 + f));
		seq.push_back(tok::id(tok::Added::im_end));
		if (!h.service.engine().post(ex, {openai::Accepted{}, openai::Content{.text = std::format("fork {} says", f - 1)}, stopped(seq, usage(6, 4, 2, 0))})) { return false; }
	}
	auto fork_ids = std::vector<std::string>{};
	for (auto& peer : peers) {
		auto const ans = h.ask(peer, "");
		auto const doc = ans && ans->status == 200 ? r.parse(ans->body) : std::nullopt;
		if (!doc || doc->string_at("previous_response_id") != *parent) { return false; }
		fork_ids.emplace_back(doc->string_at("id").value_or(""));
	}
	for (auto const [f, id] : std::views::enumerate(fork_ids)) {
		h.service.engine().queue(Script{{openai::Accepted{}, stopped({1}, usage(1, 0, 1, 0))}});
		auto const next = ask(h, create(std::format(R"({{"previous_response_id":"{}","input":"again"}})", id), ""));
		auto const cont = core::alternative<openai::Continued>(h.service.engine().submissions().back().second.prompt);
		auto expected = root;
		expected.push_back(static_cast<tok::Id>(100 + f + 1));
		expected.push_back(tok::id(tok::Added::im_end));
		if (!next || next->status != 200 || !cont || cont->sequence != expected) { return false; }
	}
	return true;
}

[[nodiscard]] auto chat_completions_whole_and_fast_path(Harness& h, JsonReader& r) -> bool {
	h.service.engine().queue(Script{
	    {openai::Accepted{}}, {openai::Reasoning{.text = "step 1"}, openai::Content{.text = "hello "}},
	    {openai::Content{.text = "world"}}, {stopped({1, 2}, usage(15, 5, 6, 2))},
	});
	auto const plain = ask(h, create_chat(R"({"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","seed":12345})", "chat-1"));
	auto const pd = plain ? r.parse(plain->body) : std::nullopt;
	if (!plain || plain->status != 200 || !echoes(*plain, "chat-1") || !pd || h.service.engine().submissions().size() != 1) { return false; }
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = R"({"ok": true})"}, stopped({1}, usage(8, 0, 4, 0))}});
	auto const structured = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off","response_format":{"type":"json_schema","json_schema":{"name":"res","schema":{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}}}})", "chat-2"));
	auto const sd = structured ? r.parse(structured->body) : std::nullopt;
	if (!structured || structured->status != 200 || !sd || h.service.engine().submissions().size() != 2) { return false; }
	auto const& plain_sub = h.service.engine().submissions()[0].second;
	auto const plain_sample = core::alternative<engine::sampling::Sample>(plain_sub.sampling);
	auto const& json_sub = h.service.engine().submissions()[1].second;
	return !plain_sub.grammar.has_value() && plain_sample && plain_sample->seed() == 12345 && json_sub.grammar.has_value() &&
	       openai::thinking_of(json_sub.prompt) == chat::Thinking::Disabled && pd->string_at("id").value_or("").starts_with("chatcmpl_") &&
	       pd->string_at("object") == "chat.completion" && pd->string_at("model") == openai::model_id &&
	       pd->string_at({"choices", 0UZ, "message", "role"}) == "assistant" &&
	       pd->string_at({"choices", 0UZ, "message", "reasoning_content"}) == "step 1" &&
	       pd->string_at({"choices", 0UZ, "message", "content"}) == "hello world" &&
	       pd->string_at({"choices", 0UZ, "finish_reason"}) == "stop" && pd->int_at({"usage", "prompt_tokens"}) == 15 &&
	       pd->int_at({"usage", "completion_tokens"}) == 6 && pd->int_at({"usage", "total_tokens"}) == 21 &&
	       pd->int_at({"usage", "prompt_tokens_details", "cached_tokens"}) == 5 &&
	       pd->int_at({"usage", "completion_tokens_details", "reasoning_tokens"}) == 2 &&
	       sd->string_at({"choices", 0UZ, "message", "content"}) == R"({"ok": true})";
}

[[nodiscard]] auto chat_completions_streams_reasoning_and_live_tool_deltas(Harness& h, JsonReader& r) -> bool {
	h.service.engine().queue(Script{
	    {openai::Accepted{}}, {openai::Reasoning{.text = "Checking "}}, {openai::Reasoning{.text = "weather."}},
	    {openai::CallBegin{.index = 0, .name = "get_weather", .callee = openai::Callee::Function}},
	    {openai::CallDelta{.index = 0, .text = R"({"city": "Os)"}}, {openai::CallDelta{.index = 0, .text = R"(lo", "days": 3})"}},
	    {openai::CallEnd{.index = 0, .text = R"({"city": "Oslo", "days": 3})", .closing = openai::Closing::Closed}},
	    {stopped({1, 2}, usage(20, 4, 10, 3))},
	});
	auto const body = std::string_view{
	    R"({"messages":[{"role":"user","content":"weather"}],"stream":true,"stream_options":{"include_usage":true},)"
	    R"("tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"]}}}]})"};
	auto const ans = ask(h, create_chat(body, "chat-stream-1"));
	if (!ans || ans->status != 200 || !echoes(*ans, "chat-stream-1") || ans->fields.at("content-type") != "text/event-stream") { return false; }
	auto const frames = decode_sse_frames(ans->body);
	if (frames.size() < 6 || frames.back().data != "[DONE]" || frames.back().event.has_value()) { return false; }
	auto saw_role = false;
	auto reasoning = std::string{};
	auto tool_name = std::string{};
	auto tool_id = std::string{};
	auto tool_args = std::string{};
	auto tool_chunks = std::size_t{0};
	auto finish_reason = std::string{};
	auto saw_usage = false;
	for (auto i = std::size_t{0}; i + 1 < frames.size(); ++i) {
		if (frames[i].event.has_value()) { return false; }
		auto const d = r.parse(frames[i].data);
		if (!d || d->string_at("object") != "chat.completion.chunk") { return false; }
		if (array_size(*d, {"choices"}) == 0) {
			saw_usage = d->int_at({"usage", "prompt_tokens"}) == 20 && d->int_at({"usage", "completion_tokens"}) == 10 &&
			            d->int_at({"usage", "completion_tokens_details", "reasoning_tokens"}) == 3;
			continue;
		}
		if (d->string_at({"choices", 0UZ, "delta", "role"}) == "assistant") { saw_role = true; }
		if (auto const t = d->string_at({"choices", 0UZ, "delta", "reasoning_content"})) { reasoning += *t; }
		if (array_size(*d, {"choices", 0UZ, "delta", "tool_calls"}) == 1) {
			if (auto const id = d->string_at({"choices", 0UZ, "delta", "tool_calls", 0UZ, "id"})) { tool_id = *id; }
			if (auto const name = d->string_at({"choices", 0UZ, "delta", "tool_calls", 0UZ, "function", "name"})) { tool_name = *name; }
			if (auto const args = d->string_at({"choices", 0UZ, "delta", "tool_calls", 0UZ, "function", "arguments"}); args && !args->empty()) {
				tool_args += *args;
				++tool_chunks;
			}
		}
		if (auto const fr = d->string_at({"choices", 0UZ, "finish_reason"})) { finish_reason = *fr; }
	}
	return saw_role && reasoning == "Checking weather." && tool_id.starts_with("call_") && tool_name == "get_weather" &&
	       tool_args == R"({"city": "Oslo", "days": 3})" && tool_chunks >= 1 && finish_reason == "tool_calls" && saw_usage;
}

[[nodiscard]] auto chat_completions_stop_preserves_usage_and_refusals(Harness& h, JsonReader& r) -> bool {
	auto const check_usage = [](Model const& d, std::int64_t in, std::int64_t cached, std::int64_t out, std::int64_t reason) {
		return d.int_at({"usage", "prompt_tokens"}) == in && d.int_at({"usage", "completion_tokens"}) == out &&
		       d.int_at({"usage", "total_tokens"}) == in + out &&
		       d.int_at({"usage", "prompt_tokens_details", "cached_tokens"}) == cached &&
		       d.int_at({"usage", "completion_tokens_details", "reasoning_tokens"}) == reason;
	};
	h.service.engine().set_cancel_usage(usage(15, 5, 8, 2));
	h.service.engine().queue(Script{{openai::Accepted{}}, {openai::Content{.text = "Hello, "}}, {openai::Content{.text = "world! STOP ignored"}}});
	auto const whole = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stop":["STOP"]})", "chat-stop-whole"));
	auto const wd = whole && whole->status == 200 ? r.parse(whole->body) : std::nullopt;
	if (!wd || wd->string_at({"choices", 0UZ, "message", "content"}) != "Hello, world! " ||
	    wd->string_at({"choices", 0UZ, "finish_reason"}) != "stop" || !check_usage(*wd, 15, 5, 8, 2) ||
	    h.service.engine().cancellations().size() != 1) { return false; }

	h.service.engine().queue(Script{{openai::Accepted{}}, {openai::Content{.text = "Hello ST"}}, {openai::Content{.text = "OP tail"}}});
	auto const st = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stop":["STOP"],"stream":true,"stream_options":{"include_usage":true}})", "chat-stop-stream"));
	if (!st || st->status != 200) { return false; }
	auto const frames = decode_sse_frames(st->body);
	if (frames.size() < 4 || frames.back().data != "[DONE]") { return false; }
	auto content = std::string{};
	auto finish_idx = std::optional<std::size_t>{};
	auto usage_idx = std::optional<std::size_t>{};
	for (auto i = std::size_t{0}; i + 1 < frames.size(); ++i) {
		if (frames[i].event.has_value()) { return false; }
		auto const d = r.parse(frames[i].data);
		if (!d) { return false; }
		if (array_size(*d, {"choices"}) == 0) {
			if (!check_usage(*d, 15, 5, 8, 2)) { return false; }
			usage_idx = i;
			continue;
		}
		if (auto const c = d->string_at({"choices", 0UZ, "delta", "content"})) { content += *c; }
		if (d->string_at({"choices", 0UZ, "finish_reason"}) == "stop") { finish_idx = i; }
	}
	if (content != "Hello " || !finish_idx || !usage_idx || !(*finish_idx < *usage_idx)) { return false; }

	h.service.engine().set_cancel_usage(std::nullopt);
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "ok END ignored"}, stopped({1}, usage(12, 3, 6, 1))}});
	auto const w2 = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stop":["END"]})", ""));
	auto const w2d = w2 ? r.parse(w2->body) : std::nullopt;
	if (!w2d || w2d->string_at({"choices", 0UZ, "message", "content"}) != "ok " ||
	    w2d->string_at({"choices", 0UZ, "finish_reason"}) != "stop" || !check_usage(*w2d, 12, 3, 6, 1)) { return false; }

	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "ok END ignored"}, stopped({1}, usage(12, 3, 6, 1))}});
	auto const s2 = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stop":["END"],"stream":true,"stream_options":{"include_usage":true}})", ""));
	auto const f2 = s2 && s2->status == 200 ? decode_sse_frames(s2->body) : std::vector<engine::openai_harness::SseFrame>{};
	auto const s2u = f2.size() >= 2 ? r.parse(f2[f2.size() - 2].data) : std::nullopt;
	if (f2.empty() || f2.back().data != "[DONE]" || !s2u || array_size(*s2u, {"choices"}) != 0 || !check_usage(*s2u, 12, 3, 6, 1)) { return false; }

	// A stop match follows committed tokens, so its cancellation carries usage even when the client omits the usage frame.
	h.service.engine().set_cancel_usage(usage(14, 4, 7, 1));
	for (auto const include : {json::IncludeUsage::No, json::IncludeUsage::Yes}) {
		h.service.engine().queue(Script{{openai::Accepted{}}, {openai::Content{.text = "a STOP b"}}, {openai::Content{.text = "late"}}});
		std::string_view const body = include == json::IncludeUsage::Yes
		    ? R"({"messages":[{"role":"user","content":"hi"}],"stop":["STOP"],"stream":true,"stream_options":{"include_usage":true}})"
		    : R"({"messages":[{"role":"user","content":"hi"}],"stop":["STOP"],"stream":true})";
		auto const response = ask(h, create_chat(body, ""));
		if (!response || response->status != 200) { return false; }
		auto const chunks = decode_sse_frames(response->body);
		if (chunks.empty() || chunks.back().data != "[DONE]") { return false; }
		auto text = std::string{};
		auto finishes = 0UZ;
		auto usages = 0UZ;
		for (auto i = 0UZ; i + 1 < chunks.size(); ++i) {
			auto const d = r.parse(chunks[i].data);
			if (!d) { return false; }
			if (array_size(*d, {"choices"}) == 0) {
				if (finishes != 1 || !check_usage(*d, 14, 4, 7, 1)) { return false; }
				++usages;
				continue;
			}
			if (finishes != 0) { return false; }
			if (auto const c = d->string_at({"choices", 0UZ, "delta", "content"})) { text.append(*c); }
			if (d->string_at({"choices", 0UZ, "finish_reason"}) == "stop") { ++finishes; }
		}
		if (text != "a " || finishes != 1 || usages != (include == json::IncludeUsage::Yes ? 1UZ : 0UZ)) { return false; }
	}

	auto const refs = std::vector<RefusalCase>{
	    {.req = create_chat(R"({"model":"other","messages":[{"role":"user","content":"hi"}]})", ""), .status = 404, .code = "model_not_found", .param = "model"},
	    {.req = create_chat(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":0})", ""), .status = 400, .code = "max_output_tokens_below_one", .param = "max_tokens"},
	    {.req = create_chat(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":5,"max_completion_tokens":5})", ""), .status = 400, .code = "conflicting_parameters", .param = "max_completion_tokens"},
	    {.req = create_chat(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"medium"})", ""), .status = 400, .code = "unsupported_parameter", .param = "reasoning_effort"},
	    {.req = create_chat(R"({"messages":[{"role":"user","content":"hi"}],"top_logprobs":5})", ""), .status = 400, .code = "conflicting_parameters", .param = "top_logprobs"},
	    {.req = create_chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":false,"top_logprobs":1})", ""), .status = 400, .code = "conflicting_parameters", .param = "top_logprobs"},
	    {.req = create_chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21})", ""), .status = 400, .code = "invalid_value", .param = "top_logprobs"},
	    {.req = create_chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":-1})", ""), .status = 400, .code = "invalid_value", .param = "top_logprobs"},
	};
	return check_refusals(h, r, refs);
}

[[nodiscard]] auto stop_keeps_complete_tokens(Harness& h, JsonReader& r) -> bool {
	auto const score = [](std::string label, std::vector<std::uint8_t> bytes) {
		return json::TokenLogprob{.token = std::move(label), .logprob = -1.0, .bytes = std::move(bytes), .top_logprobs = {}};
	};
	// A code point can span tokens whose display labels are each U+FFFD.
	auto const tokens = std::vector{score("�", {0xc3}), score("�", {0xa9}), score("E", {'E'}), score("N", {'N'}), score("D", {'D'})};
	auto const full = std::string{"éEND"};
	// Usage counts every committed token, including the stop tokens hidden from the returned scores.
	h.service.engine().set_cancel_usage(usage(1, 0, tokens.size(), 0));
	for (auto cut = 2UZ; cut <= tokens.size(); ++cut) {
		auto script = Script{{openai::Accepted{}, openai::Content{
		    .text = full.substr(0, cut), .logprobs = std::ranges::to<std::vector>(std::span{tokens}.first(cut))}}};
		if (cut < tokens.size()) {
			script.push_back({openai::Content{.text = full.substr(cut), .logprobs = std::ranges::to<std::vector>(std::span{tokens}.subspan(cut))}});
		}
		h.service.engine().queue(std::move(script));
		auto const ans = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stop":"END","logprobs":true})", ""));
		auto const doc = ans ? r.parse(ans->body) : std::nullopt;
		if (!doc || doc->int_at({"usage", "completion_tokens"}) != 5 ||
		    doc->string_at({"choices", 0UZ, "message", "content"}) != "é" ||
		    array_size(*doc, {"choices", 0UZ, "logprobs", "content"}) != 2 ||
		    doc->int_at({"choices", 0UZ, "logprobs", "content", 0UZ, "bytes", 0UZ}) != 0xc3 ||
		    doc->int_at({"choices", 0UZ, "logprobs", "content", 1UZ, "bytes", 0UZ}) != 0xa9) { return false; }
	}
	// A malformed byte becomes one visible U+FFFD. Its extra UTF-8 bytes cannot authorize scores for the stop itself.
	auto const invalid = score("�", {0x80});
	h.service.engine().set_cancel_usage(usage(1, 0, 4, 0));
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{
	    .text = "�END", .logprobs = std::vector{invalid, tokens[2], tokens[3], tokens[4]}}}});
	auto const ans = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stop":"END","logprobs":true})", ""));
	auto const doc = ans ? r.parse(ans->body) : std::nullopt;
	return doc && doc->int_at({"usage", "completion_tokens"}) == 4 &&
	       doc->string_at({"choices", 0UZ, "message", "content"}) == invalid.token &&
	       array_size(*doc, {"choices", 0UZ, "logprobs", "content"}) == 1;
}

[[nodiscard]] auto streamed_stop_keeps_scores_with_text(Harness& h, JsonReader& r) -> bool {
	auto const hello = json::TokenLogprob{.token = "Hello", .logprob = -0.5, .bytes = {'H', 'e', 'l', 'l', 'o'}, .top_logprobs = {}};
	auto const partial = json::TokenLogprob{.token = "EN", .logprob = -1.0, .bytes = {'E', 'N'}, .top_logprobs = {}};
	h.service.engine().queue(Script{{openai::Accepted{}}, {openai::Content{.text = "Hello", .logprobs = std::vector{hello}}},
	                                {openai::Content{.text = "EN", .logprobs = std::vector{partial}}}, {stopped({1, 2}, usage(1, 0, 2, 0))}});
	auto const ans = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stop":"END","stream":true,"logprobs":true})", ""));
	if (!ans) { return false; }
	auto text = std::string{};
	for (auto const& frame : decode_sse_frames(ans->body)) {
		if (frame.data == "[DONE]") { return text == hello.token + partial.token; }
		auto const d = r.parse(frame.data);
		if (!d) { return false; }
		auto const delta = d->string_at({"choices", 0UZ, "delta", "content"});
		if (!delta || d->string_at({"choices", 0UZ, "delta", "role"})) { continue; }
		auto scored = std::string{};
		auto const count = array_size(*d, {"choices", 0UZ, "logprobs", "content"}).value_or(0);
		for (auto i = 0UZ; i < count; ++i) { scored += d->string_at({"choices", 0UZ, "logprobs", "content", i, "token"}).value_or(""); }
		if (scored != *delta) { return false; }
		text += *delta;
	}
	return false;
}

[[nodiscard]] auto chat_completions_logprobs_whole_stream_and_stop(Harness& h, JsonReader& r) -> bool {
	auto const mk_lp = [](std::string const& tok, double lp, std::vector<std::uint8_t> const& bytes, std::uint32_t id) {
		return json::TokenLogprob{
		    .token = tok, .logprob = lp, .bytes = bytes,
		    .top_logprobs = {{.token = tok, .logprob = lp, .bytes = bytes, .token_id = id},
		                     {.token = "a1", .logprob = lp - 1.0, .bytes = {'a', '1'}, .token_id = id + 1},
		                     {.token = "a2", .logprob = lp - 2.0, .bytes = {'a', '2'}, .token_id = id + 2}},
		};
	};
	auto const lp_hi = mk_lp("Hi", -0.25, {'H', 'i'}, 100), lp_ex = mk_lp("!", -0.5, {'!'}, 200), lp_st = mk_lp("STOP", -0.1, {'S', 'T', 'O', 'P'}, 300);

	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "Hi", .logprobs = std::vector{lp_hi}}, openai::Content{.text = "!", .logprobs = std::vector{lp_ex}}, stopped({100, 200}, usage(4, 0, 2, 0))}});
	auto const whole = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":3})", ""));
	auto const wd = whole && whole->status == 200 ? r.parse(whole->body) : std::nullopt;
	auto const& sub0 = h.service.engine().submissions().back().second;
	if (!wd || sub0.logprobs != json::Logprobs::On || sub0.top_logprobs != 3 || array_size(*wd, {"choices", 0UZ, "logprobs", "content"}) != 2 ||
	    wd->string_at({"choices", 0UZ, "logprobs", "content", 0UZ, "token"}) != "Hi" || wd->real_at({"choices", 0UZ, "logprobs", "content", 0UZ, "logprob"}) != -0.25 ||
	    wd->int_at({"choices", 0UZ, "logprobs", "content", 0UZ, "bytes", 0UZ}) != 'H' || array_size(*wd, {"choices", 0UZ, "logprobs", "content", 0UZ, "top_logprobs"}) != 3 ||
	    wd->int_at({"choices", 0UZ, "logprobs", "content", 0UZ, "top_logprobs", 0UZ, "token_id"}) != 100 ||
	    wd->int_at({"choices", 0UZ, "logprobs", "content", 1UZ, "top_logprobs", 2UZ, "token_id"}) != 202) { return false; }

	h.service.engine().queue(Script{{openai::Accepted{}}, {openai::Reasoning{.text = "r"}}, {openai::Content{.text = "Hi", .logprobs = std::vector{lp_hi}}}, {openai::Content{.text = "!", .logprobs = std::vector{lp_ex}}}, {stopped({100, 200}, usage(4, 0, 2, 1))}});
	auto const st = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true},"logprobs":true,"top_logprobs":3})", ""));
	if (!st || st->status != 200) { return false; }
	auto toks = std::vector<std::string>{};
	auto ids = std::vector<std::int64_t>{};
	for (auto const& frame : decode_sse_frames(st->body)) {
		if (frame.data == "[DONE]") { continue; }
		auto const d = r.parse(frame.data);
		if (!d) { return false; }
		if (array_size(*d, {"choices"}) == 0) { continue; }
		if (d->string_at({"choices", 0UZ, "delta", "content"}).has_value() && !d->string_at({"choices", 0UZ, "delta", "role"}).has_value()) {
			for (auto i = std::size_t{0}; i < array_size(*d, {"choices", 0UZ, "logprobs", "content"}).value_or(0); ++i) {
				toks.emplace_back(d->string_at({"choices", 0UZ, "logprobs", "content", i, "token"}).value_or(""));
				ids.push_back(d->int_at({"choices", 0UZ, "logprobs", "content", i, "top_logprobs", 0UZ, "token_id"}).value_or(-1));
			}
		} else if (!d->is_null_at({"choices", 0UZ, "logprobs"})) { return false; }
	}
	if (toks != (std::vector<std::string>{"Hi", "!"}) || ids != (std::vector<std::int64_t>{100, 200})) { return false; }

	h.service.engine().queue(Script{{openai::Accepted{}, openai::Reasoning{.text = "only"}, stopped({1}, usage(2, 0, 1, 1))}});
	auto const ed = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true})", "")).and_then([&](auto const& a) { return r.parse(a.body); });
	h.service.engine().set_cancel_usage(usage(2, 0, 2, 0));
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "Hi", .logprobs = std::vector{lp_hi}}, openai::Content{.text = "STOP", .logprobs = std::vector{lp_st}}}});
	auto const sd = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":true,"stop":["STOP"]})", "")).and_then([&](auto const& a) { return r.parse(a.body); });
	h.service.engine().queue(Script{{openai::Accepted{}, openai::Content{.text = "Hi"}, stopped({100}, usage(2, 0, 1, 0))}});
	auto const od = ask(h, create_chat(R"({"messages":[{"role":"user","content":"hi"}],"logprobs":false})", "")).and_then([&](auto const& a) { return r.parse(a.body); });
	return ed && array_size(*ed, {"choices", 0UZ, "logprobs", "content"}) == 0 && sd && sd->string_at({"choices", 0UZ, "message", "content"}) == "Hi" &&
	       array_size(*sd, {"choices", 0UZ, "logprobs", "content"}) == 1 && sd->string_at({"choices", 0UZ, "logprobs", "content", 0UZ, "token"}) == "Hi" &&
	       od && od->is_null_at({"choices", 0UZ, "logprobs"}) && h.service.engine().submissions().back().second.logprobs == json::Logprobs::Off;
}

}

auto main(int argc, char** argv) -> int {
	namespace t = engine::testing;
	auto suite = t::Suite{"openai.api"};
	auto const add = [&](std::string_view name, auto fn) {
		suite.add(name, [name, fn](t::Context& c) {
			auto h = engine::openai_harness::harness<Service>(
			    quick, [](http::Poster<openai::Update> p) { return EngineDouble{p, Cancels::Answered}; }, FixedSources{.state = 5});
			auto r = JsonReader::make();
			if (!c.expect(h && r && h->service.engine().post(openai::Update{openai::Ready{}}), "harness ready")) { return; }
			h->idle(5ms);
			c.expect(fn(*h, *r), name);
		});
	};
	add("whole_response_gathers_outputs", whole_response_gathers_outputs);
	add("stop_keeps_complete_tokens", stop_keeps_complete_tokens);
	add("streamed_stop_keeps_scores_with_text", streamed_stop_keeps_scores_with_text);
	add("sampling_follows_effort", sampling_follows_effort);
	add("mutated_requests_refused_seed_1", [](Harness& h, JsonReader& r) { return mutated_requests_refused_by_name(h, r, 1); });
	add("mutated_requests_refused_seed_2", [](Harness& h, JsonReader& r) { return mutated_requests_refused_by_name(h, r, 2); });
	add("unserved_efforts_name_served_ones", unserved_efforts_name_served_ones);
	add("string_bounds_refused_by_name", string_bounds_refused_by_name);
	add("oversized_tools_refused", oversized_tools_refused);
	add("stream_follows_sdk_events", stream_follows_sdk_events);
	add("truncated_reply_is_incomplete", truncated_reply_is_incomplete);
	add("stored_responses_served_back_seed_1", [](Harness& h, JsonReader& r) { return stored_responses_served_back(h, r, 1); });
	add("stored_responses_served_back_seed_2", [](Harness& h, JsonReader& r) { return stored_responses_served_back(h, r, 2); });
	add("stored_route_queries_refused_by_name", stored_route_queries_refused_by_name);
	add("continuations_carry_stored_sequence", continuations_carry_stored_sequence);
	add("forks_of_one_response_continue_independently", forks_of_one_response_continue_independently);
	add("chat_completions_whole_and_fast_path", chat_completions_whole_and_fast_path);
	add("chat_completions_streams_reasoning_and_tool_deltas", chat_completions_streams_reasoning_and_live_tool_deltas);
	add("chat_completions_stop_preserves_usage_and_refusals", chat_completions_stop_preserves_usage_and_refusals);
	add("chat_completions_logprobs_whole_stream_and_stop", chat_completions_logprobs_whole_stream_and_stop);
	return suite.run(argc, argv);
}
