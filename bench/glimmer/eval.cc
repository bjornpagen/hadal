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
};

export struct EvalReport {
	std::string timestamp_utc, corpus_id, corpus_sha256, runtime_id, model_id, native_template, reasoning_effort;
	SourceMode source = SourceMode::OfflineReplay;
	MeasurementClass measurement_class = MeasurementClass::RealRun;
	BackendKind backend = BackendKind::HadalQwen4;
	double temperature = 0.0;
	std::int64_t seed = 0;
	std::size_t trials_total = 0, trials_passed = 0, trials_failed = 0, trials_unsupported = 0, trials_timeout = 0, trials_incomplete = 0, trials_missing_telemetry = 0;
	double success_rate = 0.0, total_wall_seconds = 0.0, successful_tasks_per_second = 0.0;
	hadal::Distribution ttft_ms, wall_ms;
	std::optional<MeasuredMemory> measured_memory;
	std::vector<TrialRecord> trials;
};

struct CapturedCall { std::string id, name, arguments; };
struct StreamTrace {
	std::string content, reasoning, error_detail;
	std::vector<CapturedCall> calls;
	std::optional<std::string> finish_reason;
	std::optional<ReportedUsage> usage;
	std::uint64_t chunk_count = 0;
	bool saw_done = false, saw_first_output = false, protocol_error = false, invalid_usage = false;
	std::optional<net::Deadline> first_token_at;
};

[[nodiscard]] auto parse_usage_obj(json::DomObject const& u) -> std::optional<ReportedUsage> {
	auto const p = dom_u64(u, "prompt_tokens"), c = dom_u64(u, "completion_tokens"), tot = dom_u64(u, "total_tokens");
	if (!p || !c || !tot || *p == 0 || *c == 0 || *p + *c != *tot) { return std::nullopt; }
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

auto absorb_sse_data(EvalReader& reader, std::string_view data, std::optional<net::Deadline> now, StreamTrace& tr) -> void {
	if (tr.protocol_error) { return; }
	if (tr.saw_done) { tr.protocol_error = true; tr.error_detail = "trailing event after [DONE]"; return; }
	if (data == json::chat_stream_done) { tr.saw_done = true; return; }
	auto const doc = json::parse_dom(reader, data, json::RawNumber{});
	auto const root = doc ? core::alternative<json::DomObject>(doc->held) : std::nullopt;
	if (!root) { tr.protocol_error = true; tr.error_detail = "malformed SSE JSON"; return; }
	if (auto const err = root->find("error"); err && !std::holds_alternative<json::DomNull>(err->held)) {
		tr.protocol_error = true; tr.error_detail = "server error event in stream"; return;
	}
	++tr.chunk_count;
	if (auto const uval = root->find("usage"); uval && !std::holds_alternative<json::DomNull>(uval->held)) {
		auto const uobj = core::alternative<json::DomObject>(uval->held);
		auto const parsed = uobj ? parse_usage_obj(*uobj) : std::nullopt;
		if (!parsed) { tr.invalid_usage = true; } else { tr.usage = *parsed; }
	}
	auto const cval = root->find("choices");
	auto const carr = cval ? core::alternative<json::DomArray>(cval->held) : std::nullopt;
	if (!carr || carr->empty()) { return; }
	auto const c0 = core::alternative<json::DomObject>(carr->front().held);
	if (!c0) { tr.protocol_error = true; tr.error_detail = "malformed choices[0]"; return; }
	if (auto const fr = dom_str(*c0, "finish_reason"); fr && !fr->empty()) { tr.finish_reason = std::string{*fr}; }
	auto const dval = c0->find("delta");
	auto const dobj = dval ? core::alternative<json::DomObject>(dval->held) : std::nullopt;
	if (!dobj) { return; }
	auto const mark_out = [&] { if (!tr.saw_first_output) { tr.saw_first_output = true; tr.first_token_at = now; } };
	if (auto const txt = dom_str(*dobj, "content"); txt && !txt->empty()) { tr.content += *txt; mark_out(); }
	if (auto const reas = dom_str(*dobj, "reasoning_content"); reas && !reas->empty()) { tr.reasoning += *reas; mark_out(); }
	if (auto const tcval = dobj->find("tool_calls")) {
		auto const tcarr = core::alternative<json::DomArray>(tcval->held);
		if (!tcarr) { tr.protocol_error = true; tr.error_detail = "malformed tool_calls"; return; }
		for (auto const& elem : *tcarr) {
			auto const to = core::alternative<json::DomObject>(elem.held);
			auto const idx = to ? dom_u64(*to, "index") : std::nullopt;
			if (!to || !idx || *idx >= 32) { tr.protocol_error = true; tr.error_detail = "invalid tool_call index"; return; }
			auto const slot = core::narrow<std::size_t>(*idx);
			if (tr.calls.size() <= slot) { tr.calls.resize(slot + 1); }
			auto& call = tr.calls[slot];
			if (auto const id = dom_str(*to, "id"); id && !id->empty()) {
				if (call.id.empty()) { call.id.assign(*id); }
				else if (call.id != *id) { tr.protocol_error = true; tr.error_detail = "conflicting tool_call id"; return; }
			}
			if (auto const fval = to->find("function")) {
				if (auto const fo = core::alternative<json::DomObject>(fval->held)) {
					if (auto const nm = dom_str(*fo, "name"); nm && !nm->empty()) {
						if (call.name.empty()) { call.name.assign(*nm); }
						else if (call.name != *nm) { tr.protocol_error = true; tr.error_detail = "conflicting tool_call name"; return; }
					}
					if (auto const ag = dom_str(*fo, "arguments"); ag && !ag->empty()) { call.arguments += *ag; mark_out(); }
				}
			}
		}
	}
}

[[nodiscard]] auto balanced_cpp_delims(std::string_view code) -> bool {
	auto stack = std::vector<char>{};
	for (auto i = std::size_t{0}; i < code.size(); ++i) {
		auto const ch = code[i];
		if (ch == '/' && i + 1 < code.size() && code[i + 1] == '/') { while (i < code.size() && code[i] != '\n') { ++i; } continue; }
		if (ch == '/' && i + 1 < code.size() && code[i + 1] == '*') {
			i += 2;
			while (i + 1 < code.size() && (code[i] != '*' || code[i + 1] != '/')) { ++i; }
			if (i + 1 >= code.size()) { return false; }
			++i; continue;
		}
		if (ch == '"' || ch == '\'') {
			auto const q = ch;
			for (++i; i < code.size() && code[i] != q; ++i) { if (code[i] == '\\') { ++i; } }
			if (i >= code.size()) { return false; }
			continue;
		}
		if (ch == '{' || ch == '(' || ch == '[') { stack.push_back(ch); }
		else if (ch == '}' || ch == ')' || ch == ']') {
			auto const need = ch == '}' ? '{' : (ch == ')' ? '(' : '[');
			if (stack.empty() || stack.back() != need) { return false; }
			stack.pop_back();
		}
	}
	return stack.empty();
}

[[nodiscard]] auto verify_trace(EvalReader& reader, TaskSpec const& task, StreamTrace const& tr) -> std::pair<TrialStatus, std::string> {
	if (tr.protocol_error) { return {TrialStatus::Error, tr.error_detail}; }
	if (!tr.saw_done || !tr.finish_reason) { return {TrialStatus::Incomplete, "stream ended without finish_reason and [DONE]"}; }
	if (*tr.finish_reason == "length") { return {TrialStatus::Incomplete, "truncated at token limit (finish_reason=length)"}; }
	if (tr.invalid_usage || !tr.usage) { return {TrialStatus::MissingTelemetry, "missing or inconsistent usage telemetry (never inferred from chunks)"}; }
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
		if (!balanced_cpp_delims(code)) { return {TrialStatus::FailedVerification, "unbalanced delimiters or unterminated literal/comment"}; }
		for (auto const& req : task.required_tokens) { if (!code.contains(req)) { return {TrialStatus::FailedVerification, "missing required token: " + req}; } }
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
	if (!r0 || !r1 || *r0 < 0.0 || *r1 < 0.0 || !ms || ms->empty() || (rss && *rss < 0.0)) {
		return fail_eval(EvalFault::InvalidReplay, "malformed measured_memory object");
	}
	return MeasuredMemory{.peak_vram_mib_rank0 = *r0, .peak_vram_mib_rank1 = *r1, .host_rss_mib = rss, .source = std::string{*ms}};
}

[[nodiscard]] auto finalize_report(RunSpec const& spec, Corpus const& corpus, SourceMode src, MeasurementClass mc, std::vector<TrialRecord> trials) -> EvalReport {
	auto rep = EvalReport{};
	rep.timestamp_utc = hadal::utc_timestamp_compact();
	rep.corpus_id = corpus.corpus_id;
	rep.corpus_sha256 = corpus.sha256_hex;
	rep.runtime_id = spec.runtime_id;
	rep.model_id = spec.model_id;
	rep.native_template = std::string{native_template_name(spec.backend)};
	rep.reasoning_effort = spec.reasoning_effort;
	rep.source = src;
	rep.measurement_class = mc;
	rep.backend = spec.backend;
	rep.temperature = spec.temperature;
	rep.seed = spec.seed;
	rep.measured_memory = spec.measured_memory;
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
	if (spec.model_probe == ModelProbe::Skip) { return {}; }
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

export [[nodiscard]] auto run_live_eval(net::Endpoint server, RunSpec const& spec, Corpus const& corpus) -> EvalResult<EvalReport> {
	if (spec.runtime_id.empty() || spec.model_id.empty() || spec.trials_per_task == 0) {
		return fail_eval(EvalFault::UnsupportedConfig, "live eval requires non-empty runtime_id, model_id, and trials >= 1");
	}
	auto reader = EvalReader::make();
	if (!reader) { return fail_eval(EvalFault::NoMemory, "failed allocating JSON reader"); }
	if (auto const ok = verify_live_model_identity(server, spec, *reader); !ok) { return std::unexpected(ok.error()); }
	auto trials = std::vector<TrialRecord>{};
	for (auto const& task : corpus.tasks) {
		auto const built = build_request(spec, task);
		if (!built) { return std::unexpected(built.error()); }
		for (auto idx = std::size_t{0}; idx < spec.trials_per_task; ++idx) {
			auto const req = http::ClientRequest::post_json("/v1/chat/completions", built->body);
			auto trace = StreamTrace{};
			auto const t0 = net::Clock::now();
			auto const res = http::stream_sse(server, req, spec.timeout, [&](http::SseMessage const& ev) {
				absorb_sse_data(*reader, ev.data, net::Clock::now(), trace);
			});
			auto const wall = hadal::elapsed_ms(t0, net::Clock::now());
			auto rec = TrialRecord{};
			rec.task_id = task.id;
			rec.task_kind = task.kind;
			rec.capability = built->expected_capability;
			rec.request_digest = built->digest_hex;
			rec.trial_index = idx;
			rec.wall_ms = wall;
			rec.chunk_count = trace.chunk_count;
			if (!res) {
				if (res.error().fault == http::ClientFault::Timeout) { rec.status = TrialStatus::Timeout; rec.detail = res.error().detail; }
				else if (res.error().fault == http::ClientFault::UnexpectedStatus && is_unsupported_http(res.error().http_status, res.error().detail)) {
					rec.status = TrialStatus::Unsupported; rec.capability = CapabilityMode::Unsupported; rec.detail = res.error().detail;
				} else { rec.status = TrialStatus::Error; rec.detail = res.error().detail; }
			} else {
				if (trace.first_token_at) { rec.ttft_ms = hadal::elapsed_ms(t0, *trace.first_token_at); }
				rec.usage = trace.usage;
				auto [st, det] = verify_trace(*reader, task, trace);
				rec.status = st; rec.detail = std::move(det);
			}
			trials.push_back(std::move(rec));
		}
	}
	return finalize_report(spec, corpus, SourceMode::Live, MeasurementClass::RealRun, std::move(trials));
}

export [[nodiscard]] auto run_offline_replay(std::string_view replay_json, Corpus const& corpus, ReplayPolicy policy) -> EvalResult<EvalReport> {
	auto reader = EvalReader::make();
	if (!reader) { return fail_eval(EvalFault::NoMemory, "failed allocating JSON reader"); }
	auto const doc = json::parse_dom(*reader, replay_json, json::RawNumber{});
	auto const root = doc ? core::alternative<json::DomObject>(doc->held) : std::nullopt;
	if (!root || dom_u64(*root, "schema_version") != 1) { return fail_eval(EvalFault::InvalidReplay, "replay requires schema_version 1 object"); }
	auto const bs = dom_str(*root, "backend"), rid = dom_str(*root, "runtime_id"), mid = dom_str(*root, "model_id");
	auto const csha = dom_str(*root, "corpus_sha256"), mcs = dom_str(*root, "measurement_class"), eff = dom_str(*root, "reasoning_effort");
	auto const backend = bs ? backend_names.parse(*bs) : std::nullopt;
	auto const mc = mcs ? measurement_names.parse(*mcs) : std::nullopt;
	if (!backend || !rid || rid->empty() || !mid || mid->empty() || !csha || !mc || !eff || eff->empty()) {
		return fail_eval(EvalFault::InvalidReplay, "replay missing required run metadata");
	}
	if (*csha != corpus.sha256_hex) { return fail_eval(EvalFault::MixedMetadata, "replay corpus_sha256 does not match frozen corpus"); }
	if (policy == ReplayPolicy::RequireRealRun && *mc == MeasurementClass::TestFixture) {
		return fail_eval(EvalFault::MixedMetadata, "test_fixture recording refused when real_run is required");
	}
	auto spec = RunSpec{};
	spec.backend = *backend;
	spec.runtime_id = std::string{*rid};
	spec.model_id = std::string{*mid};
	spec.reasoning_effort = std::string{*eff};
	spec.temperature = dom_real(*root, "temperature").value_or(0.0);
	spec.seed = core::narrow<std::int64_t>(dom_u64(*root, "seed").value_or(0));
	if (auto const mv = root->find("measured_memory"); mv && !std::holds_alternative<json::DomNull>(mv->held)) {
		auto const mo = core::alternative<json::DomObject>(mv->held);
		if (!mo) { return fail_eval(EvalFault::InvalidReplay, "measured_memory must be an object"); }
		auto mem = parse_measured_memory(*mo);
		if (!mem) { return std::unexpected(mem.error()); }
		spec.measured_memory = std::move(*mem);
	}
	auto const tval = root->find("trials");
	auto const tarr = tval ? core::alternative<json::DomArray>(tval->held) : std::nullopt;
	if (!tarr || tarr->empty()) { return fail_eval(EvalFault::InvalidReplay, "replay missing non-empty trials array"); }
	auto trials = std::vector<TrialRecord>{};
	for (auto const [i, item] : std::views::enumerate(*tarr)) {
		auto const to = core::alternative<json::DomObject>(item.held);
		if (!to) { return fail_eval(EvalFault::InvalidReplay, "replay trial must be an object"); }
		if (auto const tm = dom_str(*to, "model_id"); tm && *tm != spec.model_id) { return fail_eval(EvalFault::MixedMetadata, "mixed model_id inside replay run"); }
		if (auto const tr = dom_str(*to, "runtime_id"); tr && *tr != spec.runtime_id) { return fail_eval(EvalFault::MixedMetadata, "mixed runtime_id inside replay run"); }
		if (auto const tb = dom_str(*to, "backend"); tb && *tb != backend_names.name(spec.backend)) { return fail_eval(EvalFault::MixedMetadata, "mixed backend inside replay run"); }
		auto const tid = dom_str(*to, "task_id");
		auto const it = tid ? std::ranges::find(corpus.tasks, *tid, &TaskSpec::id) : corpus.tasks.end();
		if (it == corpus.tasks.end()) { return fail_eval(EvalFault::InvalidReplay, "replay references unknown task_id"); }
		auto const built = build_request(spec, *it);
		if (!built) { return std::unexpected(built.error()); }
		if (auto const rd = dom_str(*to, "request_digest"); rd && *rd != built->digest_hex) { return fail_eval(EvalFault::MixedMetadata, "mismatched request_digest in replay"); }
		auto const wall = dom_real(*to, "wall_ms"), ttft = dom_real(*to, "ttft_ms");
		if (!wall || *wall < 0.0 || (ttft && (*ttft < 0.0 || *ttft > *wall))) { return fail_eval(EvalFault::InvalidReplay, "invalid wall_ms or ttft_ms in replay"); }
		auto rec = TrialRecord{};
		rec.task_id = it->id;
		rec.task_kind = it->kind;
		rec.capability = built->expected_capability;
		rec.request_digest = built->digest_hex;
		rec.trial_index = core::narrow<std::size_t>(dom_u64(*to, "trial_index").value_or(core::narrow<std::uint64_t>(i)));
		rec.ttft_ms = ttft;
		rec.wall_ms = *wall;
		auto const kind = dom_str(*to, "transport_outcome").value_or("sse");
		if (kind == "timeout") { rec.status = TrialStatus::Timeout; rec.detail = "recorded timeout"; }
		else if (kind == "http_error") {
			auto const st = dom_u64(*to, "http_status").value_or(500);
			auto const body = dom_str(*to, "error_body").value_or("");
			if (is_unsupported_http(core::narrow<std::uint16_t>(st), body)) { rec.status = TrialStatus::Unsupported; rec.capability = CapabilityMode::Unsupported; }
			else { rec.status = TrialStatus::Error; }
			rec.detail = std::string{body};
		} else if (kind == "sse") {
			auto const evs = dom_strings(*to, "sse_events");
			if (!evs) { return fail_eval(EvalFault::InvalidReplay, "sse replay trial missing sse_events string array"); }
			auto trace = StreamTrace{};
			for (auto const& ev : *evs) { absorb_sse_data(*reader, ev, std::nullopt, trace); }
			rec.chunk_count = trace.chunk_count; rec.usage = trace.usage;
			auto [st, det] = verify_trace(*reader, *it, trace);
			rec.status = st; rec.detail = std::move(det);
		} else { return fail_eval(EvalFault::InvalidReplay, "unknown transport_outcome in replay"); }
		trials.push_back(std::move(rec));
	}
	return finalize_report(spec, corpus, SourceMode::OfflineReplay, *mc, std::move(trials));
}

export [[nodiscard]] auto encode_report_json(EvalReport const& r) -> std::string {
	auto const put_dist = []<class O>(json::Members<O>& out, std::string_view k, hadal::Distribution const& d) {
		out.object(k, [&d](json::Members<O>& m) {
			m.integer("count", d.count); m.real("min", d.min); m.real("p50", d.p50); m.real("p95", d.p95); m.real("p99", d.p99); m.real("max", d.max); m.real("mean", d.mean);
		});
	};
	return json::encode_object([&]<class O>(json::Members<O>& o) {
		o.integer("schema_version", 1); o.string("timestamp_utc", r.timestamp_utc); o.string("source_mode", source_names.name(r.source));
		o.string("measurement_class", measurement_names.name(r.measurement_class)); o.string("backend", backend_names.name(r.backend));
		o.string("runtime_id", r.runtime_id); o.string("model_id", r.model_id); o.string("native_template", r.native_template);
		o.string("reasoning_effort", r.reasoning_effort); o.real("temperature", r.temperature); o.integer("seed", r.seed);
		o.string("corpus_id", r.corpus_id); o.string("corpus_sha256", r.corpus_sha256);
		o.integer("trials_total", r.trials_total); o.integer("trials_passed", r.trials_passed); o.integer("trials_failed", r.trials_failed);
		o.integer("trials_unsupported", r.trials_unsupported); o.integer("trials_timeout", r.trials_timeout);
		o.integer("trials_incomplete", r.trials_incomplete); o.integer("trials_missing_telemetry", r.trials_missing_telemetry);
		o.real("success_rate", r.success_rate); o.real("total_wall_seconds", r.total_wall_seconds); o.real("successful_tasks_per_second", r.successful_tasks_per_second);
		put_dist(o, "ttft_ms", r.ttft_ms); put_dist(o, "wall_ms", r.wall_ms);
		if (r.measured_memory) {
			auto const& mm = *r.measured_memory;
			o.object("measured_memory", [&mm](json::Members<O>& m) {
				m.real("peak_vram_mib_rank0", mm.peak_vram_mib_rank0); m.real("peak_vram_mib_rank1", mm.peak_vram_mib_rank1);
				m.nullable("host_rss_mib", mm.host_rss_mib); m.string("source", mm.source);
			});
		} else { o.null("measured_memory"); }
		o.array("trials", [&r](json::Elements<O>& arr) {
			for (auto const& t : r.trials) {
				arr.object([&t](json::Members<O>& m) {
					m.string("task_id", t.task_id); m.string("task_kind", task_kind_names.name(t.task_kind));
					m.string("capability_mode", capability_names.name(t.capability)); m.string("request_digest", t.request_digest);
					m.integer("trial_index", t.trial_index); m.string("status", status_names.name(t.status)); m.string("detail", t.detail);
					m.nullable("ttft_ms", t.ttft_ms); m.real("wall_ms", t.wall_ms); m.integer("chunk_count", t.chunk_count);
					if (t.usage) {
						auto const& u = *t.usage;
						m.object("usage", [&u](json::Members<O>& um) {
							um.integer("prompt_tokens", u.prompt_tokens); um.integer("completion_tokens", u.completion_tokens);
							um.integer("total_tokens", u.total_tokens); um.nullable("cached_tokens", u.cached_tokens); um.nullable("reasoning_tokens", u.reasoning_tokens);
						});
					} else { m.null("usage"); }
				});
			}
		});
	});
}

export [[nodiscard]] auto format_report_table(EvalReport const& r) -> std::string {
	auto out = std::format("glimmer-eval | backend={} model={} runtime={} class={} | pass={}/{} ({:.1f}%) | ok/s={:.3f} | wall p50={:.1f}ms p95={:.1f}ms\n",
	                       backend_names.name(r.backend), r.model_id, r.runtime_id, measurement_names.name(r.measurement_class),
	                       r.trials_passed, r.trials_total, r.success_rate * 100.0, r.successful_tasks_per_second, r.wall_ms.p50, r.wall_ms.p95);
	for (auto const& t : r.trials) {
		out += std::format("  {:<24} {:<18} {:<19} {:>7.1f}ms chunks={:<3} {}\n", t.task_id, capability_names.name(t.capability),
		                   status_names.name(t.status), t.wall_ms, t.chunk_count, t.detail);
	}
	return out;
}

}
