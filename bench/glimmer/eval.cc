// SPDX-License-Identifier: AGPL-3.0-only
export module engine.glimmer:eval;

import std;
import engine.core;
import engine.hadal;
import engine.http;
import engine.json;
import engine.net;
import :corpus;

namespace engine::glimmer {

export struct StreamRecording { std::vector<std::string> events; };
export struct HttpFailure { std::uint16_t status; std::string body; };
export struct RequestTimeout {};
export struct TransportError { std::string detail; };
export using Recording = std::variant<StreamRecording, HttpFailure, RequestTimeout, TransportError>;

export struct TrialRecord {
	std::string task_id;
	TaskKind task_kind = TaskKind::PlainText;
	CapabilityMode capability = CapabilityMode::PromptOnly;
	std::string request_digest;
	std::size_t trial_index = 0;
	TrialStatus status = TrialStatus::Error;
	std::string detail;
	std::optional<double> ttft_ms;
	double wall_ms = 0.0;
	std::uint64_t chunk_count = 0;
	std::optional<ReportedUsage> usage;
	Recording recording;
};

export struct EvalReport {
	std::string timestamp_utc, corpus_id, corpus_sha256;
	RunSpec spec;
	SourceMode source = SourceMode::OfflineReplay;
	MeasurementClass measurement_class = MeasurementClass::RealRun;
	std::size_t trials_total = 0, trials_passed = 0, trials_failed = 0, trials_unsupported = 0, trials_timeout = 0, trials_incomplete = 0, trials_missing_telemetry = 0;
	double success_rate = 0.0, total_wall_seconds = 0.0, successful_tasks_per_second = 0.0;
	hadal::Distribution ttft_ms, wall_ms;
	std::vector<TrialRecord> trials;
};

struct CapturedCall { std::string id, name, arguments; };
struct InvalidUsage {};
struct RecordedPayload {};
enum class StreamEnd : std::uint8_t { Open, Done };
struct StreamTrace {
	std::string content;
	std::optional<EvalError> violation;
	std::optional<std::string> completion_id;
	std::vector<CapturedCall> calls;
	std::optional<std::string> finish_reason;
	std::variant<std::monostate, ReportedUsage, InvalidUsage> usage;
	std::uint64_t chunk_count = 0;
	StreamEnd end = StreamEnd::Open;
	std::variant<std::monostate, net::Deadline, RecordedPayload> first;
};

[[nodiscard]] auto parse_usage_obj(json::DomObject const& u) -> std::optional<ReportedUsage> {
	auto const p = dom_u64(u, "prompt_tokens"), c = dom_u64(u, "completion_tokens"), tot = dom_u64(u, "total_tokens");
	if (!p || !c || !tot || *p == 0 || *c == 0 || *p > *tot || *c != *tot - *p) { return std::nullopt; }
	auto out = ReportedUsage{.prompt_tokens = *p, .completion_tokens = *c, .total_tokens = *tot,
	                         .cached_tokens = std::nullopt, .reasoning_tokens = std::nullopt};
	if (auto const pd = u.find("prompt_tokens_details"); pd && !std::holds_alternative<json::DomNull>(pd->held)) {
		auto const po = core::alternative<json::DomObject>(pd->held);
		if (!po) { return std::nullopt; }
		if (auto const cv = po->find("cached_tokens"); cv && !std::holds_alternative<json::DomNull>(cv->held)) {
			auto const cached = dom_u64(*po, "cached_tokens");
			if (!cached || *cached > *p) { return std::nullopt; }
			out.cached_tokens = *cached;
		}
	}
	if (auto const cd = u.find("completion_tokens_details"); cd && !std::holds_alternative<json::DomNull>(cd->held)) {
		auto const co = core::alternative<json::DomObject>(cd->held);
		if (!co) { return std::nullopt; }
		if (auto const rv = co->find("reasoning_tokens"); rv && !std::holds_alternative<json::DomNull>(rv->held)) {
			auto const reas = dom_u64(*co, "reasoning_tokens");
			if (!reas || *reas > *c) { return std::nullopt; }
			out.reasoning_tokens = *reas;
		}
	}
	return out;
}

auto absorb_sse_data(EvalReader& reader, std::string_view model_id, std::string_view data, std::optional<net::Deadline> now, StreamTrace& tr) -> void {
	if (tr.violation) { return; }
	auto const malformed = [&](std::string error) { tr.violation = EvalError{.fault = EvalFault::InvalidReplay, .message = std::move(error)}; };
	if (tr.end == StreamEnd::Done) { malformed("trailing event after [DONE]"); return; }
	if (data == json::chat_stream_done) { tr.end = StreamEnd::Done; return; }
	auto const doc = json::parse_dom(reader, data, json::RawNumber{});
	auto const root = doc ? core::alternative<json::DomObject>(doc->held) : std::nullopt;
	if (!root) { malformed("malformed SSE JSON"); return; }
	if (auto const err = root->find("error"); err && !std::holds_alternative<json::DomNull>(err->held)) {
		malformed("server error event in stream"); return;
	}
	auto const chunk_id = dom_str(*root, "id");
	if (dom_str(*root, "model") != model_id || !chunk_id || chunk_id->empty() || (tr.completion_id && *chunk_id != *tr.completion_id)) {
		tr.violation = EvalError{.fault = EvalFault::MixedMetadata, .message = "SSE model or completion id missing or changed"}; return;
	}
	if (!tr.completion_id) { tr.completion_id = *chunk_id; }
	++tr.chunk_count;
	if (auto const uval = root->find("usage"); uval && !std::holds_alternative<json::DomNull>(uval->held)) {
		auto const uobj = core::alternative<json::DomObject>(uval->held);
		auto const parsed = uobj ? parse_usage_obj(*uobj) : std::nullopt;
		if (!parsed || !std::holds_alternative<std::monostate>(tr.usage)) { tr.usage = InvalidUsage{}; } else { tr.usage = *parsed; }
	}
	auto const cval = root->find("choices");
	auto const carr = cval ? core::alternative<json::DomArray>(cval->held) : std::nullopt;
	if (carr && carr->empty() && root->find("usage")) { return; }
	if (!carr || carr->size() != 1 || tr.finish_reason) {
		malformed("expected a single choice before completion"); return;
	}
	auto const c0 = core::alternative<json::DomObject>(carr->front().held);
	if (!c0 || dom_u64(*c0, "index") != 0) { malformed("malformed choices[0]"); return; }
	if (auto const fr = dom_str(*c0, "finish_reason"); fr && !fr->empty()) { tr.finish_reason = std::string{*fr}; }
	auto const dval = c0->find("delta");
	auto const dobj = dval ? core::alternative<json::DomObject>(dval->held) : std::nullopt;
	if (!dobj) { return; }
	auto const mark_out = [&] {
		if (!std::holds_alternative<std::monostate>(tr.first)) { return; }
		if (now) { tr.first = *now; } else { tr.first = RecordedPayload{}; }
	};
	if (auto const txt = dom_str(*dobj, "content"); txt && !txt->empty()) { tr.content += *txt; mark_out(); }
	for (auto const field : {"reasoning_content", "reasoning"}) {
		if (auto const reas = dom_str(*dobj, field); reas && !reas->empty()) { mark_out(); }
	}
	if (auto const tcval = dobj->find("tool_calls"); tcval && !std::holds_alternative<json::DomNull>(tcval->held)) {
		auto const tcarr = core::alternative<json::DomArray>(tcval->held);
		if (!tcarr) { malformed("malformed tool_calls"); return; }
		for (auto const& elem : *tcarr) {
			auto const to = core::alternative<json::DomObject>(elem.held);
			auto const idx = to ? dom_u64(*to, "index") : std::nullopt;
			if (!to || !idx || *idx >= 32) { malformed("invalid tool_call index"); return; }
			auto const slot = core::narrow<std::size_t>(*idx);
			if (tr.calls.size() <= slot) { tr.calls.resize(slot + 1); }
			auto& call = tr.calls[slot];
			if (auto const id = dom_str(*to, "id"); id && !id->empty()) {
				if (call.id.empty()) { call.id.assign(*id); }
				else if (call.id != *id) { malformed("conflicting tool_call id"); return; }
			}
			if (auto const fval = to->find("function")) {
				if (auto const fo = core::alternative<json::DomObject>(fval->held)) {
					if (auto const nm = dom_str(*fo, "name"); nm && !nm->empty()) {
						if (call.name.empty()) { call.name.assign(*nm); mark_out(); }
						else if (call.name != *nm) { malformed("conflicting tool_call name"); return; }
					}
					if (auto const ag = dom_str(*fo, "arguments"); ag && !ag->empty()) { call.arguments += *ag; mark_out(); }
				}
			}
		}
	}
}

// Keywords inside comments or literals provide no evidence of a refactor.
[[nodiscard]] auto cpp_source(std::string_view code) -> std::optional<std::string> {
	auto source = std::string{};
	auto stack = std::vector<char>{};
	for (auto i = std::size_t{0}; i < code.size(); ++i) {
		auto const ch = code[i];
		if (ch == '/' && i + 1 < code.size() && code[i + 1] == '/') { while (i < code.size() && code[i] != '\n') { ++i; } continue; }
		if (ch == '/' && i + 1 < code.size() && code[i + 1] == '*') {
			i += 2;
			while (i + 1 < code.size() && (code[i] != '*' || code[i + 1] != '/')) { ++i; }
			if (i + 1 >= code.size()) { return std::nullopt; }
			++i; continue;
		}
		if (ch == '"' || ch == '\'') {
			auto const q = ch;
			for (++i; i < code.size() && code[i] != q; ++i) { if (code[i] == '\\') { ++i; } }
			if (i >= code.size()) { return std::nullopt; }
			continue;
		}
		source.push_back(ch);
		if (ch == '{' || ch == '(' || ch == '[') { stack.push_back(ch); }
		else if (ch == '}' || ch == ')' || ch == ']') {
			auto const need = ch == '}' ? '{' : (ch == ')' ? '(' : '[');
			if (stack.empty() || stack.back() != need) { return std::nullopt; }
			stack.pop_back();
		}
	}
	if (!stack.empty()) { return std::nullopt; }
	return source;
}

[[nodiscard]] auto verify_trace(EvalReader& reader, TaskSpec const& task, StreamTrace const& tr) -> std::pair<TrialStatus, std::string> {
	if (tr.violation) { return {TrialStatus::Error, tr.violation->message}; }
	if (tr.end != StreamEnd::Done || !tr.finish_reason) { return {TrialStatus::Incomplete, "stream ended without finish_reason and [DONE]"}; }
	if (*tr.finish_reason == "length") { return {TrialStatus::Incomplete, "truncated at token limit (finish_reason=length)"}; }
	if (!std::holds_alternative<ReportedUsage>(tr.usage)) { return {TrialStatus::MissingTelemetry, "missing or inconsistent usage telemetry (never inferred from chunks)"}; }
	if (task.kind != TaskKind::RepeatedToolCalls && (*tr.finish_reason != "stop" || !tr.calls.empty())) {
		return {TrialStatus::Incomplete, "ordinary response requires finish_reason=stop without tool calls"};
	}
	auto const trimmed = core::trim_ascii(tr.content);
	switch (task.kind) {
	case TaskKind::PlainText:
	case TaskKind::MultiTurn:
	case TaskKind::LongContextRetrieval:
		return trimmed == task.expected_exact ? std::pair{TrialStatus::Passed, std::string{"exact match"}}
		                                      : std::pair{TrialStatus::FailedVerification, std::string{"output did not match expected exact text"}};
	case TaskKind::CodeStatic: {
		auto norm = std::string{};
		norm.reserve(trimmed.size());
		for (auto const ch : trimmed) { if (ch != '\r') { norm.push_back(ch); } }
		if (!norm.starts_with("```cpp\n") || !norm.ends_with("\n```")) {
			return {TrialStatus::FailedVerification, "expected single ```cpp fenced block with no surrounding prose"};
		}
		auto const code = std::string_view{norm}.substr(7, norm.size() - 11);
		auto const source = cpp_source(code);
		if (code.contains("```") || !source) { return {TrialStatus::FailedVerification, "unbalanced delimiters or unterminated literal/comment"}; }
		for (auto const& req : task.required_tokens) { if (!source->contains(req)) { return {TrialStatus::FailedVerification, "missing required token: " + req}; } }
		for (auto const& forb : task.forbidden_tokens) { if (code.contains(forb)) { return {TrialStatus::FailedVerification, "forbidden token present: " + forb}; } }
		return {TrialStatus::Passed, "static code checks passed (no execution)"};
	}
	case TaskKind::StructuredNative:
	case TaskKind::StructuredPromptOnly: {
		auto const parsed = json::parse_dom(reader, trimmed, json::RawNumber{});
		if (!parsed) { return {TrialStatus::FailedVerification, "output is not valid strict JSON"}; }
		return dom_equal_unordered(*parsed, task.expected_json.value())
		           ? std::pair{TrialStatus::Passed, std::string{"exact JSON schema and values matched"}}
		           : std::pair{TrialStatus::FailedVerification, std::string{"JSON did not match expected schema/values"}};
	}
	case TaskKind::RepeatedToolCalls: {
		if (*tr.finish_reason != "tool_calls") { return {TrialStatus::Incomplete, "expected finish_reason=tool_calls"}; }
		if (tr.calls.size() != task.expected_calls.size()) { return {TrialStatus::Incomplete, "tool call count mismatch"}; }
		auto seen_ids = std::vector<std::string_view>{};
		for (auto const [idx, call] : std::views::enumerate(tr.calls)) {
			if (call.id.empty() || call.name != task.tool_name || std::ranges::contains(seen_ids, call.id)) {
				return {TrialStatus::Incomplete, "missing/duplicate tool call id or wrong tool name"};
			}
			seen_ids.push_back(call.id);
			auto const parsed = json::parse_dom(reader, call.arguments, json::RawNumber{});
			auto const obj = parsed ? core::alternative<json::DomObject>(parsed->held) : std::nullopt;
			if (!obj) { return {TrialStatus::Incomplete, "incomplete or invalid JSON in tool call arguments"}; }
			auto const& exp = task.expected_calls[core::narrow<std::size_t>(idx)];
			if (obj->members.size() != 2 || dom_str(*obj, "region") != exp.region || dom_str(*obj, "metric") != exp.metric) {
				return {TrialStatus::FailedVerification, "tool call arguments mismatch"};
			}
		}
		return {TrialStatus::Passed, "repeated tool calls verified"};
	}
	}
	std::unreachable();
}

[[nodiscard]] auto is_unsupported_http(std::uint16_t status, std::string_view body) -> bool {
	return status == 400 && (body.contains("unsupported_parameter") || body.contains("unsupported_capability") || body.contains("response_format"));
}

export [[nodiscard]] auto parse_measured_memory(json::DomObject const& mo) -> EvalResult<MeasuredMemory> {
	auto const r0 = dom_real(mo, "peak_vram_mib_rank0"), r1 = dom_real(mo, "peak_vram_mib_rank1");
	auto const ms = dom_str(mo, "source");
	auto const rss = dom_real(mo, "host_rss_mib");
	if (!r0 || *r0 <= 0.0 || (r1 && *r1 < 0.0) || !ms || ms->empty() || (rss && *rss < 0.0)) {
		return fail_eval(EvalFault::InvalidReplay, "malformed measured_memory object");
	}
	return MeasuredMemory{.peak_vram_mib_rank0 = *r0, .peak_vram_mib_rank1 = r1, .host_rss_mib = rss, .source = std::string{*ms}};
}

[[nodiscard]] auto finalize_report(RunSpec const& spec, Corpus const& corpus, SourceMode src, MeasurementClass mc, std::vector<TrialRecord> trials) -> EvalReport {
	auto rep = EvalReport{};
	rep.timestamp_utc = hadal::utc_timestamp_compact();
	rep.corpus_id = corpus.corpus_id;
	rep.corpus_sha256 = corpus.sha256_hex;
	rep.spec = spec;
	rep.source = src;
	rep.measurement_class = mc;
	rep.trials = std::move(trials);
	auto ttfts = std::vector<double>{}, walls = std::vector<double>{};
	auto total_wall_ms = 0.0;
	for (auto const& t : rep.trials) {
		++rep.trials_total; total_wall_ms += t.wall_ms; walls.push_back(t.wall_ms);
		if (t.ttft_ms) { ttfts.push_back(*t.ttft_ms); }
		switch (t.status) {
		case TrialStatus::Passed: ++rep.trials_passed; break;
		case TrialStatus::Unsupported: ++rep.trials_unsupported; ++rep.trials_failed; break;
		case TrialStatus::Timeout: ++rep.trials_timeout; ++rep.trials_failed; break;
		case TrialStatus::Incomplete: ++rep.trials_incomplete; ++rep.trials_failed; break;
		case TrialStatus::MissingTelemetry: ++rep.trials_missing_telemetry; ++rep.trials_failed; break;
		case TrialStatus::FailedVerification:
		case TrialStatus::Error: ++rep.trials_failed; break;
		}
	}
	rep.ttft_ms = hadal::summarize(ttfts); rep.wall_ms = hadal::summarize(walls);
	rep.total_wall_seconds = total_wall_ms / 1000.0;
	rep.success_rate = rep.trials_total > 0 ? static_cast<double>(rep.trials_passed) / static_cast<double>(rep.trials_total) : 0.0;
	rep.successful_tasks_per_second = rep.total_wall_seconds > 0.0 ? static_cast<double>(rep.trials_passed) / rep.total_wall_seconds : 0.0;
	return rep;
}

[[nodiscard]] auto verify_live_model_identity(net::Endpoint server, RunSpec const& spec, EvalReader& reader) -> EvalResult<void> {
	auto const resp = http::send_request(server, http::ClientRequest::get("/v1/models"), spec.timeout);
	if (!resp) { return fail_eval(EvalFault::Network, "GET /v1/models failed: " + resp.error().detail); }
	if (resp->head.status != std::to_underlying(http::StatusCode::Ok)) {
		return fail_eval(EvalFault::MixedMetadata, std::format("GET /v1/models returned HTTP {}", resp->head.status));
	}
	auto const doc = json::parse_dom(reader, resp->body, json::RawNumber{});
	auto const root = doc ? core::alternative<json::DomObject>(doc->held) : std::nullopt;
	auto const dval = root ? root->find("data") : std::nullopt;
	auto const darr = dval ? core::alternative<json::DomArray>(dval->held) : std::nullopt;
	if (!darr) { return fail_eval(EvalFault::MixedMetadata, "malformed /v1/models response"); }
	for (auto const& e : *darr) {
		auto const eo = core::alternative<json::DomObject>(e.held);
		if (eo && dom_str(*eo, "id") == spec.model_id) { return {}; }
	}
	return fail_eval(EvalFault::MixedMetadata, "server /v1/models does not advertise requested model_id '" + spec.model_id + "'");
}

// Verification is part of end-to-end client latency. Replays use the original
// recorded times and recompute outcomes from the same captured evidence.
auto score_recording(EvalReader& reader, RunSpec const& spec, TaskSpec const& task, StreamTrace const& trace, TrialRecord& rec) -> void {
	core::match(rec.recording,
	    [&](RequestTimeout) { rec.status = TrialStatus::Timeout; rec.detail = "request timed out"; },
	    [&](TransportError const& error) { rec.status = TrialStatus::Error; rec.detail = error.detail; },
	    [&](HttpFailure const& error) {
		    if (is_unsupported_http(error.status, error.body)) {
			    rec.status = TrialStatus::Unsupported;
			    rec.capability = CapabilityMode::Unsupported;
		    } else { rec.status = TrialStatus::Error; }
		    rec.detail = error.body;
	    },
	    [&](StreamRecording const&) {
		    rec.chunk_count = trace.chunk_count;
		    if (auto const usage = core::alternative<ReportedUsage>(trace.usage)) { rec.usage = *usage; }
		    auto [status, detail] = verify_trace(reader, task, trace);
		    if (rec.usage && rec.usage->completion_tokens > spec.max_tokens_override.value_or(task.max_tokens)) {
			    status = TrialStatus::MissingTelemetry;
			    detail = "completion token count exceeds requested budget";
		    }
		    rec.status = status;
		    rec.detail = std::move(detail);
	    });
}

[[nodiscard]] auto transport_failure(http::ClientError const& error) -> Recording {
	if (error.fault == http::ClientFault::Timeout) { return RequestTimeout{}; }
	if (error.fault == http::ClientFault::UnexpectedStatus) { return HttpFailure{.status = error.http_status, .body = error.detail}; }
	return TransportError{.detail = error.detail};
}

export [[nodiscard]] auto run_live_eval(net::Endpoint server, RunSpec const& spec, Corpus const& corpus) -> EvalResult<EvalReport> {
	if (spec.runtime_id.empty() || spec.model_id.empty() || spec.machine_id.empty() || spec.trials_per_task == 0 ||
	    spec.timeout <= std::chrono::milliseconds::zero() || spec.timeout > max_eval_timeout) {
		return fail_eval(EvalFault::UnsupportedConfig, "live evaluation requires machine, runtime and model ids, positive trials, timeout between 1 ms and 24 h");
	}
	// Validate every request before probing the model or starting timed trials.
	auto requests = std::vector<BuiltRequest>{};
	for (auto const& task : corpus.tasks) {
		auto built = build_request(spec, task);
		if (!built) { return std::unexpected(built.error()); }
		requests.push_back(std::move(*built));
	}
	auto reader = EvalReader::make();
	if (!reader) { return fail_eval(EvalFault::NoMemory, "failed allocating JSON reader"); }
	if (auto const ok = verify_live_model_identity(server, spec, *reader); !ok) { return std::unexpected(ok.error()); }
	auto trials = std::vector<TrialRecord>{};
	for (auto idx = std::size_t{0}; idx < spec.trials_per_task; ++idx) {
		for (auto const [task, built] : std::views::zip(corpus.tasks, requests)) {
			auto rec = TrialRecord{};
			rec.task_id = task.id; rec.task_kind = task.kind; rec.capability = built.expected_capability;
			rec.request_digest = built.digest_hex; rec.trial_index = idx;
			auto trace = StreamTrace{};
			auto& capture = std::get<StreamRecording>(rec.recording);
			auto const t0 = net::Clock::now();
			auto const deadline = t0 + spec.timeout;
			auto const req = http::ClientRequest::post_json("/v1/chat/completions", built.body);
			auto const res = http::stream_sse(server, req, spec.timeout, [&](http::SseMessage const& ev) {
				auto const now = net::Clock::now();
				if (now >= deadline) { return http::StreamControl::Stop; }
				capture.events.emplace_back(ev.data);
				absorb_sse_data(*reader, spec.model_id, ev.data, now, trace);
				return http::StreamControl::Continue;
			});
			if (!res) { rec.recording = transport_failure(res.error()); }
			if (trace.violation && trace.violation->fault == EvalFault::MixedMetadata) { return std::unexpected(*trace.violation); }
			if (auto const first = core::alternative<net::Deadline>(trace.first)) { rec.ttft_ms = hadal::elapsed_ms(t0, *first); }
			score_recording(*reader, spec, task, trace, rec);
			auto const finished = net::Clock::now();
			rec.wall_ms = hadal::elapsed_ms(t0, finished);
			if (finished >= deadline) {
				rec.recording = RequestTimeout{};
				rec.usage.reset(); rec.chunk_count = 0;
				score_recording(*reader, spec, task, trace, rec);
			}
			trials.push_back(std::move(rec));
		}
	}
	return finalize_report(spec, corpus, SourceMode::Live, MeasurementClass::RealRun, std::move(trials));
}

}
