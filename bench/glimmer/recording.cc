// SPDX-License-Identifier: AGPL-3.0-only
export module engine.glimmer:recording;

import std;
import engine.core;
import engine.hadal;
import engine.json;
import :corpus;
import :eval;

namespace engine::glimmer {

[[nodiscard]] auto read_recording(json::DomObject const& trial) -> EvalResult<Recording> {
	auto const kind = dom_str(trial, "transport_outcome");
	if (kind == "timeout") { return RequestTimeout{}; }
	if (kind == "http_error") {
		auto const status = dom_u64(trial, "http_status");
		auto const body = dom_str(trial, "error_body");
		if (!status || *status < 100 || *status > 599 || *status == 200 || !body) {
			return fail_eval(EvalFault::InvalidReplay, "HTTP error trial requires a valid status and body");
		}
		return HttpFailure{.status = core::narrow<std::uint16_t>(*status), .body = std::string{*body}};
	}
	if (kind == "transport_error") {
		auto const detail = dom_str(trial, "error_body");
		if (detail) { return TransportError{.detail = std::string{*detail}}; }
	}
	if (kind == "sse") {
		auto events = dom_strings(trial, "sse_events");
		if (events) { return StreamRecording{.events = std::move(*events)}; }
	}
	return fail_eval(EvalFault::InvalidReplay, "unknown or malformed transport outcome");
}

template<class O>
auto write_recording(json::Members<O>& out, Recording const& recording) -> void {
	core::match(recording,
	    [&](RequestTimeout) { out.string("transport_outcome", "timeout"); },
	    [&](HttpFailure const& error) {
		    out.string("transport_outcome", "http_error"); out.integer("http_status", error.status); out.string("error_body", error.body);
	    },
	    [&](TransportError const& error) { out.string("transport_outcome", "transport_error"); out.string("error_body", error.detail); },
	    [&](StreamRecording const& stream) {
		    out.string("transport_outcome", "sse");
		    out.array("sse_events", [&](json::Elements<O>& events) {
			    for (auto const& event : stream.events) { events.string(event); }
		    });
	    });
}

export [[nodiscard]] auto run_offline_replay(std::string_view replay_json, Corpus const& corpus, ReplayPolicy policy) -> EvalResult<EvalReport> {
	auto reader = EvalReader::make();
	if (!reader) { return fail_eval(EvalFault::NoMemory, "failed allocating JSON reader"); }
	auto recording_reader = json::Reader<json::request_bounds>::make();
	if (!recording_reader) { return fail_eval(EvalFault::NoMemory, "failed allocating recording reader"); }
	auto const doc = json::parse_dom(*recording_reader, replay_json, json::RawNumber{});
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
	auto const real = *mc == MeasurementClass::RealRun;
	if (real) {
		auto const host = dom_str(*root, "machine_id");
		auto const timeout = dom_u64(*root, "timeout_ms");
		auto const trials = dom_u64(*root, "trials_per_task");
		auto const seed = root->find("seed");
		auto const seed_ok = spec.backend == BackendKind::HadalQwen4 ? dom_u64(*root, "seed") == 0 : seed && std::holds_alternative<json::DomNull>(seed->held);
		if (dom_str(*root, "source_mode") != "live" || dom_str(*root, "native_template") != native_template_name(*backend) ||
		    !host || host->empty() || dom_real(*root, "temperature") != 0.0 || !seed_ok || !trials || *trials == 0 ||
		    !timeout || *timeout == 0 || std::cmp_greater(*timeout, max_eval_timeout.count())) {
			return fail_eval(EvalFault::MixedMetadata, "require original live recording with machine, native template, deterministic sampling and trial budgets");
		}
		spec.timeout = std::chrono::milliseconds{core::narrow<std::int64_t>(*timeout)};
		spec.trials_per_task = core::narrow<std::size_t>(*trials);
		spec.machine_id = std::string{*host};
		if (root->find("max_tokens_override")) {
			auto const tokens = dom_u64(*root, "max_tokens_override");
			if (!tokens || *tokens == 0 || *tokens > max_output_budget) { return fail_eval(EvalFault::InvalidReplay, "invalid output budget"); }
			spec.max_tokens_override = core::narrow<std::uint32_t>(*tokens);
		}
		if (root->find("long_context_blocks_override")) {
			auto const blocks = dom_u64(*root, "long_context_blocks_override");
			if (!blocks || *blocks == 0 || *blocks > max_haystack_blocks) { return fail_eval(EvalFault::InvalidReplay, "invalid block count"); }
			spec.long_context_blocks_override = core::narrow<std::size_t>(*blocks);
		}
	}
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
	if (real && (tarr->size() % corpus.tasks.size() != 0 || tarr->size() / corpus.tasks.size() != spec.trials_per_task)) {
		return fail_eval(EvalFault::MixedMetadata, "recording must contain every trial for every corpus task");
	}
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
		auto const index = dom_u64(*to, "trial_index");
		auto const pos = core::narrow<std::size_t>(i);
		if (!index || (real && (*index != pos / corpus.tasks.size() || it->id != corpus.tasks[pos % corpus.tasks.size()].id))) {
			return fail_eval(EvalFault::MixedMetadata, "missing, reordered or duplicated trial");
		}
		if (auto const rd = dom_str(*to, "request_digest"); (real || rd) && rd != built->digest_hex) { return fail_eval(EvalFault::MixedMetadata, "mismatched request_digest in replay"); }
		auto const wall = dom_real(*to, "wall_ms"), ttft = dom_real(*to, "ttft_ms");
		if (!wall || *wall <= 0.0 || (ttft && (*ttft < 0.0 || *ttft > *wall))) { return fail_eval(EvalFault::InvalidReplay, "invalid wall_ms or ttft_ms in replay"); }
		auto rec = TrialRecord{};
		rec.task_id = it->id;
		rec.task_kind = it->kind;
		rec.capability = built->expected_capability;
		rec.request_digest = built->digest_hex;
		rec.trial_index = core::narrow<std::size_t>(*index);
		rec.ttft_ms = ttft;
		rec.wall_ms = *wall;
		auto recording = read_recording(*to);
		if (!recording) { return std::unexpected(recording.error()); }
		rec.recording = std::move(*recording);
		auto trace = StreamTrace{};
		if (auto const stream = core::alternative<StreamRecording>(rec.recording)) {
			for (auto const& ev : stream->events) { absorb_sse_data(*reader, spec.model_id, ev, std::nullopt, trace); }
			if (trace.violation && trace.violation->fault == EvalFault::MixedMetadata) { return std::unexpected(*trace.violation); }
			if (real && std::holds_alternative<RecordedPayload>(trace.first) != ttft.has_value()) { return fail_eval(EvalFault::InvalidReplay, "TTFT disagrees with observed output"); }
		}
		if (real && *wall >= static_cast<double>(spec.timeout.count()) && !std::holds_alternative<RequestTimeout>(rec.recording)) {
			return fail_eval(EvalFault::InvalidReplay, "trial exceeded its deadline without a timeout");
		}
		score_recording(*reader, spec, *it, trace, rec);
		trials.push_back(std::move(rec));
	}
	return finalize_report(spec, corpus, SourceMode::OfflineReplay, *mc, std::move(trials));
}

template<class O>
auto write_memory(json::Members<O>& o, std::optional<MeasuredMemory> const& memory) -> void {
	if (memory) {
		auto const& mm = *memory;
		o.object("measured_memory", [&mm](json::Members<O>& m) {
			m.real("peak_vram_mib_rank0", mm.peak_vram_mib_rank0); m.nullable("peak_vram_mib_rank1", mm.peak_vram_mib_rank1);
			m.nullable("host_rss_mib", mm.host_rss_mib); m.string("source", mm.source);
		});
	} else { o.null("measured_memory"); }
}

export [[nodiscard]] auto encode_report_json(EvalReport const& r) -> std::string {
	auto const put_dist = []<class O>(json::Members<O>& out, std::string_view k, hadal::Distribution const& d) {
		out.object(k, [&d](json::Members<O>& m) {
			m.integer("count", d.count); m.real("min", d.min); m.real("p50", d.p50); m.real("p95", d.p95); m.real("p99", d.p99); m.real("max", d.max); m.real("mean", d.mean);
		});
	};
	return json::encode_object([&]<class O>(json::Members<O>& o) {
		o.integer("schema_version", 1); o.string("timestamp_utc", r.timestamp_utc); o.string("source_mode", source_names.name(r.source));
		o.string("measurement_class", measurement_names.name(r.measurement_class)); o.string("backend", backend_names.name(r.spec.backend));
		o.string("runtime_id", r.spec.runtime_id); o.string("model_id", r.spec.model_id); o.string("native_template", native_template_name(r.spec.backend));
		o.string("reasoning_effort", r.spec.reasoning_effort); o.real("temperature", 0.0);
		if (r.spec.backend == BackendKind::HadalQwen4) { o.integer("seed", 0); } else { o.null("seed"); }
		o.string("machine_id", r.spec.machine_id);
		o.integer("timeout_ms", r.spec.timeout.count()); o.integer("trials_per_task", r.spec.trials_per_task);
		if (r.spec.max_tokens_override) { o.integer("max_tokens_override", *r.spec.max_tokens_override); }
		if (r.spec.long_context_blocks_override) { o.integer("long_context_blocks_override", *r.spec.long_context_blocks_override); }
		o.string("corpus_id", r.corpus_id); o.string("corpus_sha256", r.corpus_sha256);
		o.integer("trials_total", r.trials_total); o.integer("trials_passed", r.trials_passed); o.integer("trials_failed", r.trials_failed);
		o.integer("trials_unsupported", r.trials_unsupported); o.integer("trials_timeout", r.trials_timeout);
		o.integer("trials_incomplete", r.trials_incomplete); o.integer("trials_missing_telemetry", r.trials_missing_telemetry);
		o.real("success_rate", r.success_rate); o.real("total_wall_seconds", r.total_wall_seconds); o.real("successful_tasks_per_second", r.successful_tasks_per_second);
		put_dist(o, "ttft_ms", r.ttft_ms); put_dist(o, "wall_ms", r.wall_ms);
		write_memory(o, r.spec.measured_memory);
		o.array("trials", [&r](json::Elements<O>& arr) {
			for (auto const& t : r.trials) {
				arr.object([&t](json::Members<O>& m) {
					m.string("task_id", t.task_id); m.string("task_kind", task_kind_names.name(t.task_kind));
					m.string("capability_mode", capability_names.name(t.capability)); m.string("request_digest", t.request_digest);
					m.integer("trial_index", t.trial_index); m.string("status", status_names.name(t.status)); m.string("detail", t.detail);
					m.nullable("ttft_ms", t.ttft_ms); m.real("wall_ms", t.wall_ms); m.integer("chunk_count", t.chunk_count);
					write_recording(m, t.recording);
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
	                       backend_names.name(r.spec.backend), r.spec.model_id, r.spec.runtime_id, measurement_names.name(r.measurement_class),
	                       r.trials_passed, r.trials_total, r.success_rate * 100.0, r.successful_tasks_per_second, r.wall_ms.p50, r.wall_ms.p95);
	for (auto const& t : r.trials) {
		out += std::format("  {:<24} {:<18} {:<19} {:>7.1f}ms chunks={:<3} {}\n", t.task_id, capability_names.name(t.capability),
		                   status_names.name(t.status), t.wall_ms, t.chunk_count, t.detail);
	}
	return out;
}

}
