// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.glimmer;
import engine.http;
import engine.json;
import engine.net;
import engine.testing;
import engine.thread_pool;

namespace cli = engine::cli;
namespace core = engine::core;
namespace g = engine::glimmer;
namespace http = engine::http;
namespace j = engine::json;
namespace net = engine::net;
namespace t = engine::testing;
using namespace std::chrono_literals;

namespace {

constexpr http::BodyBounds test_bounds{.bytes = 65536, .padding = 64, .grammar_bytes = 65536};

struct ScriptedReply {
	enum class Kind : std::uint8_t { Sse, HttpError, Stall };
	Kind kind = Kind::Sse;
	http::StatusCode status = http::StatusCode::Ok;
	std::string error_body;
	std::vector<std::string> events;
};

[[nodiscard]] auto sse_reply(std::vector<std::string> events) -> ScriptedReply {
	return {.kind = ScriptedReply::Kind::Sse, .status = http::StatusCode::Ok, .error_body = {}, .events = std::move(events)};
}
[[nodiscard]] auto err_reply(http::StatusCode status, std::string body) -> ScriptedReply {
	return {.kind = ScriptedReply::Kind::HttpError, .status = status, .error_body = std::move(body), .events = {}};
}
[[nodiscard]] auto stall_reply() -> ScriptedReply {
	return {.kind = ScriptedReply::Kind::Stall, .status = http::StatusCode::Ok, .error_body = {}, .events = {}};
}
[[nodiscard]] auto make_spec(g::BackendKind backend, std::string runtime, std::string model, std::string effort, std::chrono::milliseconds timeout) -> g::RunSpec {
	return {.backend = backend, .runtime_id = std::move(runtime), .model_id = std::move(model), .reasoning_effort = std::move(effort),
	        .temperature = 0.0, .seed = 0, .trials_per_task = 1, .timeout = timeout,
	        .model_probe = g::ModelProbe::Verify, .long_context_blocks_override = std::nullopt, .measured_memory = std::nullopt};
}

struct PostItem {
	std::optional<http::Exchange> exchange;
};

struct OrderedDouble {
	http::Poster<PostItem> inbox;
	std::string advertised_model;
	std::vector<ScriptedReply> replies;
	std::size_t next = 0;
	http::Turn state = http::Turn::Running;
	std::vector<std::string> seen_bodies;

	[[nodiscard]] auto serve(http::Exchange exchange, http::Request<test_bounds> const& request) -> http::Answer {
		if (std::holds_alternative<http::ListModels>(request.route)) {
			return http::Response{
			    .status = http::StatusCode::Ok, .content_type = http::ContentType::Json,
			    .body = std::format(R"({{"object":"list","data":[{{"id":"{}"}}]}})", advertised_model),
			};
		}
		if (auto const chat = core::alternative<http::CreateChatCompletion<test_bounds>>(request.route)) {
			seen_bodies.emplace_back(chat->body.text());
		}
		core::invariant(next < replies.size());
		if (replies[next].kind == ScriptedReply::Kind::HttpError) {
			auto const& r = replies[next++];
			return http::Response{.status = r.status, .content_type = http::ContentType::Json, .body = r.error_body};
		}
		core::invariant(inbox.post({.exchange = exchange}) == net::Posted::Accepted);
		return http::OpenStream{};
	}

	auto deliver(PostItem item, http::Port<test_bounds>& port) -> void {
		if (!item.exchange) { state = http::Turn::Stopped; return; }
		core::invariant(next < replies.size());
		auto const& r = replies[next++];
		if (r.kind == ScriptedReply::Kind::Stall) { return; }
		for (auto const& ev : r.events) {
			core::invariant(port.send(*item.exchange, http::Event{.data = ev, .event = std::nullopt}) == http::Flow::Accepted);
		}
		core::invariant(port.finish(*item.exchange) == http::Delivery::Accepted);
	}
	auto drained(http::Exchange, http::Port<test_bounds>&) -> void {}
	auto abandoned(http::Exchange) -> void {}
};

[[nodiscard]] auto sse_chunk(std::string_view model, std::string_view delta_json, std::string_view finish_json) -> std::string {
	return std::format(R"({{"id":"t","object":"chat.completion.chunk","model":"{}","choices":[{{"index":0,"delta":{},"finish_reason":{}}}]}})",
	                   model, delta_json, finish_json);
}
[[nodiscard]] auto sse_usage(std::string_view model, std::uint64_t p, std::uint64_t c) -> std::string {
	return std::format(R"({{"id":"t","object":"chat.completion.chunk","model":"{}","choices":[],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}}}})",
	                   model, p, c, p + c);
}

[[nodiscard]] auto run_against_double(std::string advertised_model, std::vector<ScriptedReply> replies, g::RunSpec const& spec, g::Corpus const& corpus)
    -> g::EvalResult<g::EvalReport> {
	auto server = http::Server<PostItem, test_bounds>::open({.endpoint = {.address = net::loopback, .port = 0},
	                                                         .read_timeout = 2s, .write_timeout = 2s, .id_seed = 11});
	core::invariant(server.has_value());
	auto const inbox = server->poster();
	auto service = OrderedDouble{.inbox = inbox, .advertised_model = std::move(advertised_model),
	                             .replies = std::move(replies), .next = 0, .state = http::Turn::Running, .seen_bodies = {}};
	auto result = g::EvalResult<g::EvalReport>{};
	auto const ep = net::Endpoint{.address = net::loopback, .port = server->port()};
	engine::thread_pool::Pool{1}.share(2, [&](std::size_t lane) {
		if (lane == 0) {
			while (service.state == http::Turn::Running) { core::invariant(server->turn(service, net::Clock::now() + 2s).has_value()); }
			return;
		}
		result = g::run_live_eval(ep, spec, corpus);
		core::invariant(inbox.post({.exchange = std::nullopt}) == net::Posted::Accepted);
	});
	return result;
}

[[nodiscard]] auto load_frozen_corpus() -> g::Corpus {
	auto const raw = cli::read_text_file("bench/glimmer/corpus.json");
	core::invariant(raw.has_value());
	auto corpus = g::parse_corpus(*raw);
	core::invariant(corpus.has_value());
	return std::move(*corpus);
}

[[nodiscard]] auto single_task_corpus(g::Corpus const& full, std::string_view id) -> g::Corpus {
	auto const it = std::ranges::find(full.tasks, id, &g::TaskSpec::id);
	core::invariant(it != full.tasks.end());
	return {.corpus_id = full.corpus_id, .sha256_hex = full.sha256_hex, .tasks = {*it}};
}

auto memory_arithmetic(t::Context& c) -> void {
	c.expect_eq(g::global_kv_packed_per_rank(1, g::max_positions), g::Bytes{1'744'830'464ULL});
	c.expect_near(static_cast<double>(g::global_kv_packed_per_rank(1, g::max_positions)) / static_cast<double>(g::gib), 1.625, 1e-12);
	c.expect_eq(g::global_kv_meta_per_rank(1, g::max_positions), g::Bytes{416} * g::mib);
	c.expect_eq(g::local_swa_bf16_per_rank(1), g::Bytes{39} * g::mib);
	c.expect_eq(g::local_swa_bf16_per_rank(8), g::Bytes{312} * g::mib);

	auto const base = g::build_worksheet(g::WorksheetOptions{});
	auto vis_opt = g::WorksheetOptions{};
	vis_opt.vision = g::VisionMode::IncludedReplicated;
	auto const with_vis = g::build_worksheet(vis_opt);
	auto emb_opt = g::WorksheetOptions{};
	emb_opt.embed = g::EmbedPlacement::HostPinned;
	auto const host_emb = g::build_worksheet(emb_opt);
	auto dr_opt = g::WorksheetOptions{};
	dr_opt.drafter = g::DrafterMode::Excluded;
	auto const no_dr = g::build_worksheet(dr_opt);
	c.expect_eq(base.fixed_host_bytes, g::Bytes{0});
	c.expect_eq((base.fixed_known_rank - no_dr.fixed_known_rank) * 2 - g::df2_conv_norm_sel_bf16_bytes, g::df2_checkpoint_bytes);
	c.expect_eq(with_vis.fixed_known_rank - base.fixed_known_rank, g::vision_checkpoint_bytes);
	c.expect_eq(base.fixed_known_rank - host_emb.fixed_known_rank, g::lm_embed_total.total() / g::tp_ranks);
	c.expect_eq(host_emb.fixed_host_bytes - base.fixed_host_bytes, g::lm_embed_total.total());
	c.expect_eq(base.grid.size(), g::report_sequences.size() * g::report_contexts.size());
	c.expect_gt(base.fixed_lower_bound_rank, g::Bytes{0});
	c.expect_gt(base.fixed_measured_input_rank, g::Bytes{0});

	auto const find_cell = [](g::Worksheet const& w, g::Bytes seqs, g::Bytes ctx) -> g::GridCell const& {
		auto const it = std::ranges::find_if(w.grid, [=](g::GridCell const& cell) { return cell.sequences == seqs && cell.context_tokens == ctx; });
		core::invariant(it != w.grid.end());
		return *it;
	};
	c.expect(find_cell(base, 1, g::max_positions).fits_24gib, "1x 1M fits 2x 24 GiB with TP2 INT4 + Q4 global KV");
	c.expect(!find_cell(base, 8, g::max_positions).fits_24gib, "8x 1M exceeds 24 GiB per rank");

	auto rng = t::generator(20261219);
	for (auto i = 0; i < 32; ++i) {
		auto const r1 = (rng() % 512) * g::mib, r2 = r1 + ((rng() % 256) + 1) * g::mib;
		auto opt1 = g::WorksheetOptions{}; opt1.driver_reserve_bytes = r1;
		auto opt2 = g::WorksheetOptions{}; opt2.driver_reserve_bytes = r2;
		auto const w1 = g::build_worksheet(opt1);
		auto const w2 = g::build_worksheet(opt2);
		c.expect_gt(w2.fixed_total_rank, w1.fixed_total_rank);
	}
	auto reader = g::EvalReader::make();
	core::invariant(reader.has_value());
	auto const json_text = g::encode_worksheet_json(base);
	auto const gib_val = j::read_at<double>(*reader, json_text, {"reference_proofs", "global_1m_packed_gib_per_rank"}, [](auto& v) { return v.as_real(); });
	c.expect(gib_val && *gib_val == 1.625, "worksheet JSON exports exact 1.625 GiB reference proof");
}

auto live_exact_success_and_chunks(t::Context& c) -> void {
	auto const corpus = load_frozen_corpus();
	auto const m = std::string{"Qwen4-35B-A3B"};
	auto const code_reply = R"(```cpp\nstruct SlidingWindow {\n    static constexpr std::size_t capacity = 128;\n    std::size_t count = 0;\n    [[nodiscard]] constexpr auto full() const -> bool { return count == capacity; }\n};\nstatic_assert(SlidingWindow::capacity == 128);\n```)";
	auto const json_reordered = R"({\"vision_included\":false,\"local_layers\":39,\"global_layers\":13,\"tp_ranks\":2,\"model\":\"glimmer-1.5-30b\"})";
	auto replies = std::vector<ScriptedReply>{
	    // 5 SSE chunks carrying only 2 completion tokens proves token counts are never inferred from chunk counts.
	    sse_reply({sse_chunk(m, R"({"content":"AN"})", "null"), sse_chunk(m, R"({"content":"SW"})", "null"), sse_chunk(m, R"({"content":"ER"})", "null"),
	               sse_chunk(m, R"({"content":": 12"})", "null"), sse_chunk(m, R"({"content":"70"})", "null"),
	               sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 20, 2), "[DONE]"}),
	    sse_reply({sse_chunk(m, std::format(R"({{"content":"{}"}})", code_reply), "null"), sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 40, 30), "[DONE]"}),
	    sse_reply({sse_chunk(m, std::format(R"({{"content":"{}"}})", json_reordered), "null"), sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 35, 22), "[DONE]"}),
	    sse_reply({sse_chunk(m, std::format(R"({{"content":"{}"}})", json_reordered), "null"), sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 55, 22), "[DONE]"}),
	    sse_reply({sse_chunk(m, R"({"content":"STATE: alpha=17 beta=43 gamma=60 mode=strict"})", "null"), sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 60, 12), "[DONE]"}),
	    sse_reply({sse_chunk(m, R"({"tool_calls":[{"index":0,"id":"call_1","function":{"name":"lookup_metric","arguments":"{\"region\":\"us-east\""}}]})", "null"),
	               sse_chunk(m, R"({"tool_calls":[{"index":0,"function":{"arguments":",\"metric\":\"p95\"}"}}]})", "null"),
	               sse_chunk(m, R"({"tool_calls":[{"index":1,"id":"call_2","function":{"name":"lookup_metric","arguments":"{\"region\":\"eu-west\",\"metric\":\"p95\"}"}}]})", "null"),
	               sse_chunk(m, "{}", R"("tool_calls")"), sse_usage(m, 80, 26), "[DONE]"}),
	    sse_reply({sse_chunk(m, R"({"content":"GLIMMER-NEEDLE-7C4E91A2"})", "null"), sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 512, 6), "[DONE]"}),
	};
	auto const spec = make_spec(g::BackendKind::HadalQwen4, "hadal-double", m, "off", 2s);
	auto const rep = run_against_double(m, std::move(replies), spec, corpus);
	if (!c.expect(rep.has_value(), "live double run succeeded")) { return; }
	c.expect_eq(rep->trials_total, std::size_t{7});
	c.expect_eq(rep->trials_passed, std::size_t{7});
	c.expect_near(rep->success_rate, 1.0, 1e-12);
	c.expect_gt(rep->successful_tasks_per_second, 0.0);
	c.expect_eq(rep->trials[0].chunk_count, std::uint64_t{7});
	auto const& u0 = rep->trials[0].usage;
	c.expect(u0 && u0->completion_tokens == 2, "usage comes from server, never chunks");
	c.expect_eq(rep->trials[2].capability, g::CapabilityMode::NativeConstraint);
	c.expect_eq(rep->trials[3].capability, g::CapabilityMode::PromptOnly);
	c.expect_eq(rep->trials[5].capability, g::CapabilityMode::NativeConstraint);
	c.expect_eq(rep->trials[0].request_digest.size(), std::size_t{64});

	// Static code checker rejects unbalanced braces without executing code.
	auto const bad_code = single_task_corpus(corpus, "code_ring_refactor");
	auto const bad = run_against_double(m, {sse_reply({sse_chunk(m, R"({"content":"```cpp\nstruct SlidingWindow { static constexpr int capacity = 128;\n```"})", "null"),
	                                                   sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 20, 10), "[DONE]"})}, spec, bad_code);
	c.expect(bad && bad->trials[0].status == g::TrialStatus::FailedVerification, "unbalanced C++ rejected statically");
}

auto live_failures_incomplete_unsupported_timeout_telemetry(t::Context& c) -> void {
	auto const full = load_frozen_corpus();
	auto const m = std::string{"glimmer_1_5"};
	auto const spec = make_spec(g::BackendKind::MuseGlimmer, "muse-double", m, "low", 150ms);

	// Unsupported reasoning_effort fails closed before network traffic.
	auto bad_eff = spec; bad_eff.reasoning_effort = "off";
	auto const refused = g::build_request(bad_eff, full.tasks.front());
	c.expect(!refused && refused.error().fault == g::EvalFault::UnsupportedConfig, "Glimmer rejects reasoning_effort=off");

	// Unsupported HTTP 400 on native structured output vs prompt-only pass; failures stay in denominator.
	auto const two = g::Corpus{.corpus_id = full.corpus_id, .sha256_hex = full.sha256_hex, .tasks = {full.tasks[2], full.tasks[3]}};
	auto const unsup = run_against_double(
	    m,
	    {err_reply(http::StatusCode::BadRequest, R"({"error":{"code":"unsupported_parameter","message":"response_format is not supported"}})"),
	     sse_reply({sse_chunk(m, R"({"content":"{\"model\":\"glimmer-1.5-30b\",\"tp_ranks\":2,\"global_layers\":13,\"local_layers\":39,\"vision_included\":false}"})", "null"),
	                sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 50, 20), "[DONE]"})},
	    spec, two);
	if (!c.expect(unsup.has_value(), "unsupported + prompt-only run completed")) { return; }
	c.expect_eq(unsup->trials[0].status, g::TrialStatus::Unsupported);
	c.expect_eq(unsup->trials[0].capability, g::CapabilityMode::Unsupported);
	c.expect_eq(unsup->trials[1].status, g::TrialStatus::Passed);
	c.expect_eq(unsup->trials[1].capability, g::CapabilityMode::PromptOnly);
	c.expect_near(unsup->success_rate, 0.5, 1e-12);

	// Incomplete tool calls: truncated JSON args and duplicate call_id.
	auto const tc = single_task_corpus(full, "repeated_tools");
	auto const inc_args = run_against_double(
	    m, {sse_reply({sse_chunk(m, R"({"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup_metric","arguments":"{\"region\":\"us-east\""}},{"index":1,"id":"c2","function":{"name":"lookup_metric","arguments":"{\"region\":\"eu-west\",\"metric\":\"p95\"}"}}]})", "null"),
	                   sse_chunk(m, "{}", R"("tool_calls")"), sse_usage(m, 40, 15), "[DONE]"})},
	    spec, tc);
	c.expect(inc_args && inc_args->trials[0].status == g::TrialStatus::Incomplete, "truncated tool JSON is incomplete");

	auto const dup_id = run_against_double(
	    m, {sse_reply({sse_chunk(m, R"({"tool_calls":[{"index":0,"id":"same","function":{"name":"lookup_metric","arguments":"{\"region\":\"us-east\",\"metric\":\"p95\"}"}},{"index":1,"id":"same","function":{"name":"lookup_metric","arguments":"{\"region\":\"eu-west\",\"metric\":\"p95\"}"}}]})", "null"),
	                   sse_chunk(m, "{}", R"("tool_calls")"), sse_usage(m, 40, 18), "[DONE]"})},
	    spec, tc);
	c.expect(dup_id && dup_id->trials[0].status == g::TrialStatus::Incomplete, "duplicate tool call id is incomplete");

	auto const plain = single_task_corpus(full, "plain_arith");
	auto const no_done = run_against_double(m, {sse_reply({sse_chunk(m, R"({"content":"ANSWER: 1270"})", "null"), sse_chunk(m, "{}", R"("stop")"), sse_usage(m, 10, 4)})}, spec, plain);
	c.expect(no_done && no_done->trials[0].status == g::TrialStatus::Incomplete, "stream without [DONE] is incomplete");
	auto const length_cut = run_against_double(m, {sse_reply({sse_chunk(m, R"({"content":"ANSWER: 1270"})", "null"), sse_chunk(m, "{}", R"("length")"), sse_usage(m, 10, 4), "[DONE]"})}, spec, plain);
	c.expect(length_cut && length_cut->trials[0].status == g::TrialStatus::Incomplete, "finish_reason=length is incomplete");

	// Missing usage telemetry and inconsistent totals are never inferred from chunks.
	auto const no_usage = run_against_double(m, {sse_reply({sse_chunk(m, R"({"content":"ANSWER: 1270"})", "null"), sse_chunk(m, "{}", R"("stop")"), "[DONE]"})}, spec, plain);
	c.expect(no_usage && no_usage->trials[0].status == g::TrialStatus::MissingTelemetry && !no_usage->trials[0].usage.has_value(), "missing usage fails closed");

	auto const bad_usage = run_against_double(m, {sse_reply({sse_chunk(m, R"({"content":"ANSWER: 1270"})", "null"), sse_chunk(m, "{}", R"("stop")"),
	                                                         R"({"id":"t","object":"chat.completion.chunk","model":"glimmer_1_5","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":99}})", "[DONE]"})},
	                                          spec, plain);
	c.expect(bad_usage && bad_usage->trials[0].status == g::TrialStatus::MissingTelemetry, "inconsistent usage total fails closed");

	// Timeout on stalled SSE stream.
	auto const timed = run_against_double(m, {stall_reply()}, spec, plain);
	c.expect(timed && timed->trials[0].status == g::TrialStatus::Timeout && timed->trials_timeout == 1 && timed->success_rate == 0.0, "stalled stream times out cleanly");

	// Live /v1/models mismatch fails closed as MixedMetadata.
	auto const mismatch = run_against_double("wrong-model", {}, spec, plain);
	c.expect(!mismatch && mismatch.error().fault == g::EvalFault::MixedMetadata, "live model_id mismatch rejected");
}

auto offline_replay_and_metadata_guards(t::Context& c) -> void {
	auto const corpus = load_frozen_corpus();
	auto const raw = cli::read_text_file("tests/glimmer/fixtures/glimmer_replay_fixture.json");
	if (!c.expect(raw.has_value(), "isolated test fixture readable")) { return; }

	// Real-run policy refuses isolated test fixtures.
	auto const refused = g::run_offline_replay(*raw, corpus, g::ReplayPolicy::RequireRealRun);
	c.expect(!refused && refused.error().fault == g::EvalFault::MixedMetadata, "RequireRealRun rejects test_fixture");

	auto const rep = g::run_offline_replay(*raw, corpus, g::ReplayPolicy::AllowFixtures);
	if (!c.expect(rep.has_value(), "fixture replay succeeded under AllowFixtures")) { return; }
	c.expect_eq(rep->measurement_class, g::MeasurementClass::TestFixture);
	c.expect_eq(rep->trials_total, std::size_t{6});
	c.expect_eq(rep->trials_passed, std::size_t{3});
	c.expect_eq(rep->trials_unsupported, std::size_t{1});
	c.expect_eq(rep->trials_timeout, std::size_t{1});
	c.expect_eq(rep->trials_missing_telemetry, std::size_t{1});
	c.expect_near(rep->success_rate, 0.5, 1e-12);
	c.expect(rep->measured_memory && rep->measured_memory->peak_vram_mib_rank0 == 18432.0, "optional measured memory preserved");
	c.expect_eq(rep->trials[0].chunk_count, std::uint64_t{5});
	auto const& ru0 = rep->trials[0].usage;
	c.expect(ru0 && ru0->completion_tokens == 2, "replay never infers tokens from chunks");

	// Reject malformed JSON, wrong corpus digest, and mixed per-trial model_id.
	c.expect(!g::run_offline_replay("{not json", corpus, g::ReplayPolicy::AllowFixtures), "malformed replay rejected");
	auto wrong_corpus = *raw;
	auto const sha_pos = wrong_corpus.find(corpus.sha256_hex);
	core::invariant(sha_pos != std::string::npos);
	wrong_corpus[sha_pos] = wrong_corpus[sha_pos] == '0' ? '1' : '0';
	auto const bad_sha = g::run_offline_replay(wrong_corpus, corpus, g::ReplayPolicy::AllowFixtures);
	c.expect(!bad_sha && bad_sha.error().fault == g::EvalFault::MixedMetadata, "mismatched corpus_sha256 rejected");

	auto mixed_model = *raw;
	auto const task_pos = mixed_model.find(R"("task_id": "plain_arith")");
	core::invariant(task_pos != std::string::npos);
	mixed_model.insert(task_pos, R"("model_id": "Qwen4-35B-A3B", )");
	auto const mixed = g::run_offline_replay(mixed_model, corpus, g::ReplayPolicy::AllowFixtures);
	c.expect(!mixed && mixed.error().fault == g::EvalFault::MixedMetadata, "mixed model_id inside replay run rejected");

	auto bad_digest = *raw;
	bad_digest.insert(task_pos, R"("request_digest": "0000000000000000000000000000000000000000000000000000000000000000", )");
	auto const bad_dig = g::run_offline_replay(bad_digest, corpus, g::ReplayPolicy::AllowFixtures);
	c.expect(!bad_dig && bad_dig.error().fault == g::EvalFault::MixedMetadata, "mismatched request_digest in replay rejected");
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "glimmer", {
	    t::test("memory_arithmetic", memory_arithmetic),
	    t::test("live_exact_success_and_chunks", live_exact_success_and_chunks),
	    t::test("live_failures_incomplete_unsupported_timeout_telemetry", live_failures_incomplete_unsupported_timeout_telemetry),
	    t::test("offline_replay_and_metadata_guards", offline_replay_and_metadata_guards),
	});
}
