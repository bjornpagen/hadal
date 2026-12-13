// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.hadal;
import engine.http;
import engine.json;
import engine.net;
import engine.testing;
import engine.thread_pool;

namespace h = engine::hadal;
namespace http = engine::http;
namespace j = engine::json;
namespace net = engine::net;
namespace t = engine::testing;
using namespace std::chrono_literals;

namespace {

constexpr http::BodyBounds bounds{.bytes = 8192, .padding = 64};
using Script = std::vector<std::string>;
using Message = std::optional<http::Exchange>;

struct StreamDouble {
	http::Poster<Message> inbox;
	std::array<Script, 2> scripts;
	std::size_t next = 0;
	http::Turn state = http::Turn::Running;

	[[nodiscard]] auto serve(http::Exchange exchange, http::Request<bounds> const& request) const -> http::Answer {
		if (std::holds_alternative<http::ServerStatus>(request.route)) {
			return http::Response{.status = http::StatusCode::Ok, .content_type = http::ContentType::Json,
			    .body = R"({"engine":{"counters":{"drafted_tokens":0,"accepted_tokens":0,"prefill_chunks":0,"prefill_tokens":0,"cycles":)" +
			            std::to_string(next) + "}}}"};
		}
		engine::core::invariant(inbox.post(exchange) == net::Posted::Accepted);
		return http::OpenStream{};
	}
	auto deliver(Message exchange, http::Port<bounds>& port) -> void {
		if (!exchange) { state = http::Turn::Stopped; return; }
		for (auto const& data : scripts[next++]) {
			engine::core::invariant(port.send(*exchange, {.data = data}) == http::Flow::Accepted);
		}
		engine::core::invariant(port.finish(*exchange) == http::Delivery::Accepted);
	}
	auto drained(http::Exchange, http::Port<bounds>&) -> void {}
	auto abandoned(http::Exchange) -> void {}
};

[[nodiscard]] auto replay(h::ApiEndpoint api, h::WorkloadKind workload, Script const& first, Script const& second) -> h::BenchResult<h::Ledger> {
	auto server = http::Server<Message, bounds>::open({.endpoint = {.address = net::loopback, .port = 0},
	                                                 .read_timeout = 2s, .write_timeout = 2s, .id_seed = 7});
	engine::core::invariant(server.has_value());
	auto const inbox = server->poster();
	auto service = StreamDouble{.inbox = inbox, .scripts = {first, second}};
	auto cfg = h::BenchConfig{};
	cfg.server = {.address = net::loopback, .port = server->port()};
	cfg.api = api; cfg.workload = workload; cfg.mode = h::Mode::RepeatCheck; cfg.prompt_tokens = {24}; cfg.repeats = service.scripts.size();
	cfg.max_tokens = 8; cfg.timeout = 2s; cfg.model = h::default_model_id; cfg.status_probe = h::StatusProbe::Enabled;
	auto result = h::BenchResult<h::Ledger>{};
	engine::thread_pool::Pool{1}.share(2, [&](std::size_t lane) {
		if (lane == 0) {
			while (service.state == http::Turn::Running) { engine::core::invariant(server->turn(service, net::Clock::now() + 2s).has_value()); }
			return;
		}
		result = h::run_benchmark(cfg);
		engine::core::invariant(inbox.post(std::nullopt) == net::Posted::Accepted);
	});
	return result;
}

auto chat_replay(t::Context& c) -> void {
	auto const chunk = [](j::ChatChunkDelta d) {
		return j::encode(j::ChatCompletionChunk{.id = "test", .created = 1, .model = h::default_model_id, .delta = d});
	};
	auto const text = chunk(j::ChatContentDelta{.text = "one two"}), done = std::string{j::chat_stream_done};
	auto const stop = chunk(j::ChatFinishDelta{.finish_reason = j::FinishReason::Stop});
	auto const limit = chunk(j::ChatFinishDelta{.finish_reason = j::FinishReason::Length});
	auto const usage = chunk(j::ChatUsageDelta{.usage = {.input_tokens = 24, .cached_tokens = 0, .output_tokens = 2, .reasoning_tokens = 0}});
	auto const good = Script{text, stop, usage, done};
	auto const run = [&](Script const& other) { return replay(h::ApiEndpoint::ChatCompletions, h::WorkloadKind::Plain, good, other); };
	auto const ok = run({chunk(j::ChatContentDelta{.text = "one"}), chunk(j::ChatContentDelta{.text = " two"}), stop, usage, done});
	if (!c.expect(ok && ok->outcome == h::Outcome::Passed, "chunking is independent of token count")) { return; }
	auto reader = j::Reader<j::request_bounds>::make();
	engine::core::invariant(reader.has_value());
	auto const rate = j::read_at<double>(*reader, h::encode_ledger(*ok), {"records", std::size_t{0}, "engine_counters", "tokens_per_cycle"},
	                                    [](auto& value) { return value.as_real(); });
	c.expect(rate && *rate == 2.0, "four output tokens across two total cycles");
	auto const changed = run({text, limit, usage, done});
	c.expect(changed && changed->outcome == h::Outcome::Failed, "truncation differs from a natural stop");
	auto const check = [&](h::WorkloadKind w, Script const& script) { return replay(h::ApiEndpoint::ChatCompletions, w, script, script); };
	auto const plan = chunk(j::ChatContentDelta{.text = R"({"architecture":"GPU","precision_tier":"tier_b_fp8","cta_count":82,"stages":[]})"});
	c.expect(check(h::WorkloadKind::GrammarJson, {plan, stop, usage, done}).has_value(), "matching plan");
	c.expect(!check(h::WorkloadKind::GrammarJson, {chunk(j::ChatContentDelta{.text = "{}"}), stop, usage, done}), "missing plan fields");
	c.expect(!check(h::WorkloadKind::GrammarTool, {plan, stop, usage, done}), "plain text cannot stand in for a tool call");
	for (auto const& bad : std::array{Script{done}, Script{text, stop, done}, Script{stop, usage, done}, Script{text, usage, done},
	                                  Script{text, stop, usage}, Script{text, stop, usage, done, text}}) {
		c.expect(!run(bad), "incomplete or contradictory measurements are rejected");
	}
}

auto responses_replay(t::Context& c) -> void {
	auto const text = std::string{R"({"type":"response.output_text.delta","delta":"OK"})"};
	auto const end = std::string{R"({"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":24,"output_tokens":1,"total_tokens":25,"input_tokens_details":{"cached_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}}})"};
	auto const run = [&](Script const& other) { return replay(h::ApiEndpoint::Responses, h::WorkloadKind::Plain, {text, end}, other); };
	auto const ok = run({text, end});
	c.expect(ok && ok->outcome == h::Outcome::Passed && ok->records.front().tpot_ms.count == 0, "one token has no decode interval");
	c.expect(!run({text, R"({"type":"response.completed","response":{}})"}), "missing usage");
	c.expect(!run({text, end, end}), "duplicate terminal");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "hadal", {t::test("chat_replay", chat_replay), t::test("responses_replay", responses_replay)});
}
