// SPDX-License-Identifier: AGPL-3.0-only
export module engine.glimmer:corpus;

import std;
import engine.core;
import engine.json;
import engine.net;
import engine.sha256;

namespace engine::glimmer {

export inline constexpr json::Bounds eval_json_bounds{
    .document_bytes = std::size_t{4} << 20U, .depth = 32, .string_bytes = std::size_t{2} << 20U, .members = 4096, .number_chars = 64,
};
static_assert(json::Enforceable<eval_json_bounds>);
export using EvalReader = json::Reader<eval_json_bounds>;

export enum class BackendKind : std::uint8_t { HadalQwen4, MuseGlimmer };
export enum class TaskKind : std::uint8_t { PlainText, CodeStatic, StructuredNative, StructuredPromptOnly, MultiTurn, RepeatedToolCalls, LongContextRetrieval };
export enum class CapabilityMode : std::uint8_t { NativeConstraint, PromptOnly, Unsupported };
export enum class TrialStatus : std::uint8_t { Passed, FailedVerification, Incomplete, Unsupported, Timeout, MissingTelemetry, Error };
export enum class SourceMode : std::uint8_t { Live, OfflineReplay };
export enum class MeasurementClass : std::uint8_t { RealRun, TestFixture };
export enum class ReplayPolicy : std::uint8_t { AllowFixtures, RequireRealRun };
export inline constexpr std::size_t max_haystack_blocks = (json::request_bounds.string_bytes - eval_json_bounds.string_bytes - 160) / 96;
export inline constexpr std::uint32_t max_output_budget = 65'536;
export inline constexpr auto max_eval_timeout = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::hours{24});
export enum class EvalFault : std::uint8_t { InvalidCorpus, InvalidReplay, MixedMetadata, UnsupportedConfig, NoMemory, Network };

export inline constexpr auto backend_names = core::EnumMap<BackendKind, 2>{{{
    {"hadal-qwen4", BackendKind::HadalQwen4}, {"muse-glimmer", BackendKind::MuseGlimmer},
}}};
export inline constexpr auto task_kind_names = core::EnumMap<TaskKind, 7>{{{
    {"plain_text", TaskKind::PlainText}, {"code_static", TaskKind::CodeStatic}, {"structured_native", TaskKind::StructuredNative},
    {"structured_prompt_only", TaskKind::StructuredPromptOnly}, {"multi_turn", TaskKind::MultiTurn},
    {"repeated_tool_calls", TaskKind::RepeatedToolCalls}, {"long_context_retrieval", TaskKind::LongContextRetrieval},
}}};
export inline constexpr auto capability_names = core::EnumMap<CapabilityMode, 3>{{{
    {"native_constraint", CapabilityMode::NativeConstraint}, {"prompt_only", CapabilityMode::PromptOnly}, {"unsupported", CapabilityMode::Unsupported},
}}};
export inline constexpr auto status_names = core::EnumMap<TrialStatus, 7>{{{
    {"passed", TrialStatus::Passed}, {"failed_verification", TrialStatus::FailedVerification}, {"incomplete", TrialStatus::Incomplete},
    {"unsupported", TrialStatus::Unsupported}, {"timeout", TrialStatus::Timeout}, {"missing_telemetry", TrialStatus::MissingTelemetry},
    {"error", TrialStatus::Error},
}}};
export inline constexpr auto source_names = core::EnumMap<SourceMode, 2>{{{{"live", SourceMode::Live}, {"offline_replay", SourceMode::OfflineReplay}}}};
export inline constexpr auto measurement_names = core::EnumMap<MeasurementClass, 2>{{{
    {"real_run", MeasurementClass::RealRun}, {"test_fixture", MeasurementClass::TestFixture},
}}};
static_assert(backend_names.valid_unique() && task_kind_names.valid_unique() && capability_names.valid_unique() &&
              status_names.valid_unique() && source_names.valid_unique() && measurement_names.valid_unique());

export struct [[nodiscard]] EvalError {
	EvalFault fault;
	std::string message;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case EvalFault::Network:
		case EvalFault::NoMemory: return core::Retry::Transient;
		case EvalFault::InvalidCorpus:
		case EvalFault::InvalidReplay:
		case EvalFault::MixedMetadata:
		case EvalFault::UnsupportedConfig: return core::Retry::Permanent;
		}
		std::unreachable();
	}
	[[nodiscard]] auto operator==(EvalError const&) const -> bool = default;
};
static_assert(core::Classified<EvalError>);
export template<class T> using EvalResult = core::Result<T, EvalError>;
[[nodiscard]] auto fail_eval(EvalFault f, std::string msg) -> std::unexpected<EvalError> {
	return std::unexpected(EvalError{.fault = f, .message = std::move(msg)});
}

export struct Message { std::string role, content; };
export struct ExpectedToolCall { std::string region, metric; };
export struct TaskSpec {
	std::string id;
	TaskKind kind = TaskKind::PlainText;
	std::uint32_t max_tokens = 64;
	std::vector<Message> messages;
	std::string expected_exact;
	std::vector<std::string> required_tokens, forbidden_tokens;
	std::optional<json::DomValue> expected_json;
	std::string tool_name;
	std::vector<ExpectedToolCall> expected_calls;
	std::string needle;
	std::size_t haystack_blocks = 0, depth_percent = 50;
};
export struct Corpus { std::string corpus_id, sha256_hex; std::vector<TaskSpec> tasks; };
export struct MeasuredMemory {
	double peak_vram_mib_rank0 = 0.0;
	std::optional<double> peak_vram_mib_rank1, host_rss_mib;
	std::string source;
};
export struct RunSpec {
	BackendKind backend = BackendKind::HadalQwen4;
	std::string runtime_id, model_id, reasoning_effort, machine_id;
	std::size_t trials_per_task = 1;
	std::chrono::milliseconds timeout = std::chrono::seconds{120};
	std::optional<std::uint32_t> max_tokens_override;
	std::optional<std::size_t> long_context_blocks_override;
	std::optional<MeasuredMemory> measured_memory;
};
export struct BuiltRequest { std::string body, digest_hex; CapabilityMode expected_capability = CapabilityMode::PromptOnly; };
export struct ReportedUsage {
	std::uint64_t prompt_tokens = 0, completion_tokens = 0, total_tokens = 0;
	std::optional<std::uint64_t> cached_tokens, reasoning_tokens;
	[[nodiscard]] constexpr auto operator==(ReportedUsage const&) const -> bool = default;
};

export [[nodiscard]] constexpr auto native_template_name(BackendKind b) -> std::string_view {
	return b == BackendKind::HadalQwen4 ? "qwen4-chatml" : "glimmer-1.5-atem-jinja";
}
export [[nodiscard]] constexpr auto capability_for(BackendKind b, TaskKind k) -> CapabilityMode {
	if (k == TaskKind::StructuredNative) { return b == BackendKind::HadalQwen4 ? CapabilityMode::NativeConstraint : CapabilityMode::Unsupported; }
	if (k == TaskKind::RepeatedToolCalls) { return b == BackendKind::HadalQwen4 ? CapabilityMode::NativeConstraint : CapabilityMode::PromptOnly; }
	return CapabilityMode::PromptOnly;
}

[[nodiscard]] auto dom_str(json::DomObject const& o, std::string_view k) -> std::optional<std::string_view> {
	auto const f = o.find(k);
	auto const s = f ? core::alternative<std::string>(f->held) : std::nullopt;
	return s ? std::optional<std::string_view>{*s} : std::nullopt;
}
[[nodiscard]] auto dom_u64(json::DomObject const& o, std::string_view k) -> std::optional<std::uint64_t> {
	auto const f = o.find(k);
	auto const n = f ? core::alternative<json::DomNumber>(f->held) : std::nullopt;
	if (!n || n->text.find_first_of(".eE-") != std::string::npos) { return std::nullopt; }
	auto val = std::uint64_t{0};
	auto const r = std::from_chars(n->text.data(), std::to_address(n->text.end()), val);
	return !std::make_error_code(r.ec) && r.ptr == std::to_address(n->text.end()) ? std::optional{val} : std::nullopt;
}
[[nodiscard]] auto dom_real(json::DomObject const& o, std::string_view k) -> std::optional<double> {
	auto const f = o.find(k);
	auto const n = f ? core::alternative<json::DomNumber>(f->held) : std::nullopt;
	if (!n) { return std::nullopt; }
	auto val = 0.0;
	auto const r = std::from_chars(n->text.data(), std::to_address(n->text.end()), val);
	return !std::make_error_code(r.ec) && r.ptr == std::to_address(n->text.end()) && std::isfinite(val) ? std::optional{val} : std::nullopt;
}
[[nodiscard]] auto dom_strings(json::DomObject const& o, std::string_view k) -> std::optional<std::vector<std::string>> {
	auto const f = o.find(k);
	auto const a = f ? core::alternative<json::DomArray>(f->held) : std::nullopt;
	if (!a) { return std::nullopt; }
	auto out = std::vector<std::string>{};
	for (auto const& e : *a) {
		auto const s = core::alternative<std::string>(e.held);
		if (!s) { return std::nullopt; }
		out.push_back(*s);
	}
	return out;
}

// JSON object key order is semantically insignificant; compare objects by member lookup rather than vector position.
[[nodiscard]] auto dom_equal_unordered(json::DomValue const& a, json::DomValue const& b) -> bool {
	if (a.held.index() != b.held.index()) { return false; }
	return core::match(
	    a.held,
	    [](json::DomNull const&) { return true; },
	    [&](bool v) { return v == std::get<bool>(b.held); },
	    [&](json::DomNumber const& n) { return n.text == std::get<json::DomNumber>(b.held).text; },
	    [&](std::string const& s) { return s == std::get<std::string>(b.held); },
	    [&](json::DomArray const& arr) {
		    auto const& other = std::get<json::DomArray>(b.held);
		    if (arr.size() != other.size()) { return false; }
		    for (auto i = std::size_t{0}; i < arr.size(); ++i) { if (!dom_equal_unordered(arr[i], other[i])) { return false; } }
		    return true;
	    },
	    [&](json::DomObject const& obj) {
		    auto const& other = std::get<json::DomObject>(b.held);
		    if (obj.members.size() != other.members.size()) { return false; }
		    return std::ranges::all_of(obj.members, [&](json::DomMember const& m) {
			    auto const found = other.find(m.name);
			    return found && dom_equal_unordered(m.value, *found);
		    });
	    });
}

export [[nodiscard]] auto parse_corpus(std::string_view raw) -> EvalResult<Corpus> {
	auto reader = EvalReader::make();
	if (!reader) { return fail_eval(EvalFault::NoMemory, "failed allocating JSON reader"); }
	auto const doc = json::parse_dom(*reader, raw, json::RawNumber{});
	auto const root = doc ? core::alternative<json::DomObject>(doc->held) : std::nullopt;
	if (!root || dom_u64(*root, "schema_version") != 1) { return fail_eval(EvalFault::InvalidCorpus, "corpus schema_version must be 1"); }
	auto const cid = dom_str(*root, "corpus_id");
	auto const tval = root->find("tasks");
	auto const tarr = tval ? core::alternative<json::DomArray>(tval->held) : std::nullopt;
	if (!cid || cid->empty() || !tarr || tarr->empty()) { return fail_eval(EvalFault::InvalidCorpus, "corpus missing corpus_id or tasks"); }
	auto tasks = std::vector<TaskSpec>{};
	tasks.reserve(tarr->size());
	for (auto const& item : *tarr) {
		auto const obj = core::alternative<json::DomObject>(item.held);
		if (!obj) { return fail_eval(EvalFault::InvalidCorpus, "task entry must be an object"); }
		auto const id = dom_str(*obj, "id"), ks = dom_str(*obj, "kind");
		auto const kind = ks ? task_kind_names.parse(*ks) : std::nullopt;
		auto const max_tok = dom_u64(*obj, "max_tokens");
		if (!id || id->empty() || !kind || !max_tok || *max_tok == 0 || *max_tok > max_output_budget) { return fail_eval(EvalFault::InvalidCorpus, "invalid task header"); }
		if (std::ranges::contains(tasks, *id, &TaskSpec::id)) { return fail_eval(EvalFault::InvalidCorpus, "duplicate task id"); }
		auto task = TaskSpec{};
		task.id = std::string{*id};
		task.kind = *kind;
		task.max_tokens = core::narrow<std::uint32_t>(*max_tok);
		if (*kind == TaskKind::LongContextRetrieval) {
			auto const needle = dom_str(*obj, "needle");
			auto const blocks = dom_u64(*obj, "haystack_blocks"), depth = dom_u64(*obj, "depth_percent");
			if (!needle || needle->empty() || !blocks || *blocks == 0 || *blocks > max_haystack_blocks || !depth || *depth == 0 || *depth >= 100) {
				return fail_eval(EvalFault::InvalidCorpus, "invalid long_context_retrieval task");
			}
			task.needle = std::string{*needle}; task.expected_exact = task.needle;
			task.haystack_blocks = core::narrow<std::size_t>(*blocks); task.depth_percent = core::narrow<std::size_t>(*depth);
		} else {
			auto const mval = obj->find("messages");
			auto const marr = mval ? core::alternative<json::DomArray>(mval->held) : std::nullopt;
			if (!marr || marr->empty()) { return fail_eval(EvalFault::InvalidCorpus, "task missing messages"); }
			for (auto const& m : *marr) {
				auto const mo = core::alternative<json::DomObject>(m.held);
				auto const role = mo ? dom_str(*mo, "role") : std::nullopt, content = mo ? dom_str(*mo, "content") : std::nullopt;
				if (!role || !content) { return fail_eval(EvalFault::InvalidCorpus, "malformed task message"); }
				task.messages.push_back({.role = std::string{*role}, .content = std::string{*content}});
			}
		}
		if (*kind == TaskKind::PlainText || *kind == TaskKind::MultiTurn) {
			auto const ex = dom_str(*obj, "expected_exact");
			if (!ex || ex->empty()) { return fail_eval(EvalFault::InvalidCorpus, "missing expected_exact"); }
			task.expected_exact = std::string{*ex};
		} else if (*kind == TaskKind::CodeStatic) {
			auto req = dom_strings(*obj, "required_tokens"), forb = dom_strings(*obj, "forbidden_tokens");
			if (!req || req->empty() || !forb) { return fail_eval(EvalFault::InvalidCorpus, "missing required/forbidden tokens"); }
			task.required_tokens = std::move(*req); task.forbidden_tokens = std::move(*forb);
		} else if (*kind == TaskKind::StructuredNative || *kind == TaskKind::StructuredPromptOnly) {
			auto const ej = obj->find("expected_json");
			if (!ej || !std::holds_alternative<json::DomObject>(ej->held)) { return fail_eval(EvalFault::InvalidCorpus, "missing expected_json object"); }
			task.expected_json = *ej;
		} else if (*kind == TaskKind::RepeatedToolCalls) {
			auto const tn = dom_str(*obj, "tool_name");
			auto const ec = obj->find("expected_calls");
			auto const ea = ec ? core::alternative<json::DomArray>(ec->held) : std::nullopt;
			if (!tn || tn->empty() || !ea || ea->size() < 2) { return fail_eval(EvalFault::InvalidCorpus, "repeated_tool_calls requires >=2 expected_calls"); }
			task.tool_name = std::string{*tn};
			for (auto const& c : *ea) {
				auto const co = core::alternative<json::DomObject>(c.held);
				auto const reg = co ? dom_str(*co, "region") : std::nullopt, met = co ? dom_str(*co, "metric") : std::nullopt;
				if (!reg || !met) { return fail_eval(EvalFault::InvalidCorpus, "invalid expected_calls entry"); }
				task.expected_calls.push_back({.region = std::string{*reg}, .metric = std::string{*met}});
			}
		}
		tasks.push_back(std::move(task));
	}
	return Corpus{.corpus_id = std::string{*cid}, .sha256_hex = std::format("{}", sha256::digest(raw)), .tasks = std::move(tasks)};
}

[[nodiscard]] auto build_haystack_prompt(TaskSpec const& task, std::size_t blocks) -> std::string {
	auto const cut = (blocks * task.depth_percent) / 100;
	auto out = std::string{};
	out.reserve(blocks * 96 + 160);
	for (auto i = std::size_t{0}; i < blocks; ++i) {
		if (i == cut) { out += std::format("ARCHIVE RECORD KEY: {}\n", task.needle); }
		out += std::format("Filler {:06} checksum {:08x}: dense layer 52 window 2048 global 13 local 39.\n", i, core::splitmix64(i + 1) & 0xffff'ffffU);
	}
	return out + "Reply with ONLY the exact ARCHIVE RECORD KEY value.";
}

export [[nodiscard]] auto build_request(RunSpec const& spec, TaskSpec const& task) -> EvalResult<BuiltRequest> {
	if (spec.max_tokens_override && (*spec.max_tokens_override == 0 || *spec.max_tokens_override > max_output_budget)) {
		return fail_eval(EvalFault::UnsupportedConfig, "invalid output token budget");
	}
	if (spec.long_context_blocks_override && (*spec.long_context_blocks_override == 0 || *spec.long_context_blocks_override > max_haystack_blocks)) {
		return fail_eval(EvalFault::UnsupportedConfig, "invalid long-context block count");
	}
	auto const effort = std::string_view{spec.reasoning_effort};
	if (spec.backend == BackendKind::MuseGlimmer && effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh") {
		return fail_eval(EvalFault::UnsupportedConfig, "muse-glimmer supports reasoning_effort in {low, medium, high, xhigh}");
	}
	if (spec.backend == BackendKind::HadalQwen4 && effort != "off" && effort != "low" && effort != "high" && effort != "xhigh") {
		return fail_eval(EvalFault::UnsupportedConfig, "hadal-qwen4 supports reasoning_effort in {off, low, high, xhigh}");
	}
	auto msgs = task.messages;
	if (task.kind == TaskKind::LongContextRetrieval) {
		msgs = {{.role = "user", .content = build_haystack_prompt(task, spec.long_context_blocks_override.value_or(task.haystack_blocks))}};
	}
	auto const hadal = spec.backend == BackendKind::HadalQwen4;
	auto body = json::encode_object([&]<class O>(json::Members<O>& b) {
		b.string("model", spec.model_id);
		b.array("messages", [&msgs](json::Elements<O>& a) {
			for (auto const& m : msgs) { a.object([&m](json::Members<O>& o) { o.string("role", m.role); o.string("content", m.content); }); }
		});
		b.boolean("stream", true);
		b.object("stream_options", [](json::Members<O>& o) { o.boolean("include_usage", true); });
		b.real("temperature", 0.0);
		auto const budget = spec.max_tokens_override.value_or(task.max_tokens);
		if (hadal) { b.integer("seed", 0); b.integer("max_completion_tokens", budget); }
		else { b.integer("max_tokens", budget); }
		b.string("reasoning_effort", effort);
		if (task.kind == TaskKind::StructuredNative) {
			b.object("response_format", [](json::Members<O>& rf) {
				rf.string("type", "json_schema");
				rf.object("json_schema", [](json::Members<O>& js) {
					js.string("name", "memory_summary"); js.boolean("strict", true);
					js.object("schema", [](json::Members<O>& s) {
						s.string("type", "object"); s.boolean("additionalProperties", false);
						s.array("required", [](json::Elements<O>& req) {
							for (auto const k : std::array{"model", "tp_ranks", "global_layers", "local_layers", "vision_included"}) { req.string(k); }
						});
						s.object("properties", [](json::Members<O>& p) {
							p.object("model", [](json::Members<O>& x) { x.string("type", "string"); });
							p.object("tp_ranks", [](json::Members<O>& x) { x.string("type", "integer"); });
							p.object("global_layers", [](json::Members<O>& x) { x.string("type", "integer"); });
							p.object("local_layers", [](json::Members<O>& x) { x.string("type", "integer"); });
							p.object("vision_included", [](json::Members<O>& x) { x.string("type", "boolean"); });
						});
					});
				});
			});
		} else if (task.kind == TaskKind::RepeatedToolCalls) {
			b.array("tools", [&task, hadal](json::Elements<O>& ts) {
				ts.object([&task, hadal](json::Members<O>& t) {
					t.string("type", "function");
					t.object("function", [&task, hadal](json::Members<O>& f) {
						f.string("name", task.tool_name); f.string("description", "Look up latency metric for a region.");
						if (hadal) { f.boolean("strict", true); }
						f.object("parameters", [](json::Members<O>& s) {
							s.string("type", "object"); s.boolean("additionalProperties", false);
							s.array("required", [](json::Elements<O>& r) { r.string("region"); r.string("metric"); });
							s.object("properties", [](json::Members<O>& p) {
								p.object("region", [](json::Members<O>& x) { x.string("type", "string"); x.array("enum", [](json::Elements<O>& e) { e.string("us-east"); e.string("eu-west"); }); });
								p.object("metric", [](json::Members<O>& x) { x.string("type", "string"); x.array("enum", [](json::Elements<O>& e) { e.string("p50"); e.string("p95"); }); });
							});
						});
					});
				});
			});
		}
	});
	auto const dig = std::format("{}", sha256::digest(body));
	return BuiltRequest{.body = std::move(body), .digest_hex = dig, .expected_capability = capability_for(spec.backend, task.kind)};
}

}
