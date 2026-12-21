// SPDX-License-Identifier: AGPL-3.0-only
export module engine.glimmer:compare;

import std;
import engine.core;
import engine.hadal;
import engine.json;
import engine.sha256;
import :corpus;
import :eval;
import :recording;

namespace engine::glimmer {

export struct RunFiles {
	std::string recording;
	std::optional<std::string> memory;
};

struct VerifiedRun {
	EvalReport report;
	std::string sha256;
};

// Peak samples can only be finalized after inference. Bind them to the
// finished recording so a stale or swapped sidecar cannot certify a run.
[[nodiscard]] auto verify_run(RunFiles const& files, Corpus const& corpus, BackendKind backend) -> EvalResult<VerifiedRun> {
	auto report = run_offline_replay(files.recording, corpus, ReplayPolicy::RequireRealRun);
	if (!report) { return std::unexpected(report.error()); }
	if (report->spec.backend != backend || report->spec.measured_memory) {
		return fail_eval(EvalFault::MixedMetadata, "wrong backend or unbound memory data in live recording");
	}
	auto digest = std::format("{}", sha256::digest(files.recording));
	if (files.memory) {
		auto reader = EvalReader::make();
		if (!reader) { return fail_eval(EvalFault::NoMemory, "memory report reader allocation failed"); }
		auto const doc = json::parse_dom(*reader, *files.memory, json::RawNumber{});
		auto const obj = doc ? core::alternative<json::DomObject>(doc->held) : std::nullopt;
		if (!obj || dom_str(*obj, "recording_sha256") != digest) {
			return fail_eval(EvalFault::MixedMetadata, "measured memory must identify its recording by SHA-256");
		}
		auto memory = parse_measured_memory(*obj);
		if (!memory) { return std::unexpected(memory.error()); }
		auto const second = memory->peak_vram_mib_rank1;
		if (backend == BackendKind::HadalQwen4 ? (!second || *second <= 0.0) : second.has_value()) {
			return fail_eval(EvalFault::MixedMetadata, "require two measured GPU peaks for Hadal and one for Muse");
		}
		report->spec.measured_memory = std::move(*memory);
	}
	return VerifiedRun{.report = std::move(*report), .sha256 = std::move(digest)};
}

[[nodiscard]] constexpr auto shared_prompt(TrialRecord const& t) -> bool {
	return capability_for(BackendKind::HadalQwen4, t.task_kind) == CapabilityMode::PromptOnly &&
	       capability_for(BackendKind::MuseGlimmer, t.task_kind) == CapabilityMode::PromptOnly;
}

template<class O, class Include>
auto write_score(json::Members<O>& out, std::string_view name, EvalReport const& report, Include include) -> void {
	auto attempts = std::size_t{0}, unsupported = std::size_t{0};
	auto passed_wall = std::vector<double>{}, passed_ttft = std::vector<double>{};
	auto total_ms = 0.0;
	for (auto const& trial : report.trials) {
		if (!include(trial)) { continue; }
		++attempts;
		total_ms += trial.wall_ms;
		if (trial.status == TrialStatus::Unsupported) { ++unsupported; }
		if (trial.status == TrialStatus::Passed) {
			passed_wall.push_back(trial.wall_ms);
			if (trial.ttft_ms) { passed_ttft.push_back(*trial.ttft_ms); }
		}
	}
	if (attempts == 0) { out.null(name); return; }
	out.object(name, [&](json::Members<O>& m) {
		m.integer("attempts", attempts);
		m.integer("passed", passed_wall.size());
		m.integer("unsupported", unsupported);
		m.real("total_wall_seconds", total_ms / 1000.0);
		m.real("success_rate", static_cast<double>(passed_wall.size()) / static_cast<double>(attempts));
		m.real("passed_per_second", static_cast<double>(passed_wall.size()) * 1000.0 / total_ms);
		// Fast refusals cannot lower successful-response latency.
		if (passed_wall.empty()) { m.null("passed_wall_p95_ms"); }
		else { m.real("passed_wall_p95_ms", hadal::summarize(passed_wall).p95); }
		if (passed_ttft.empty()) { m.null("passed_ttft_p95_ms"); }
		else { m.real("passed_ttft_p95_ms", hadal::summarize(passed_ttft).p95); }
	});
}

template<class O>
auto write_run(json::Members<O>& out, Corpus const& corpus, VerifiedRun const& run) -> void {
	auto const& r = run.report;
	out.object(backend_names.name(r.spec.backend), [&](json::Members<O>& m) {
		m.string("model_id", r.spec.model_id);
		m.string("runtime_id", r.spec.runtime_id);
		m.string("recording_sha256", run.sha256);
		write_memory(m, r.spec.measured_memory);
		write_score(m, "all", r, [](TrialRecord const&) { return true; });
		write_score(m, "shared_prompt", r, shared_prompt);
		write_score(m, "first_pass", r, [](TrialRecord const& t) { return t.trial_index == 0; });
		write_score(m, "later_passes", r, [](TrialRecord const& t) { return t.trial_index > 0; });
		m.object("by_task", [&](json::Members<O>& tasks) {
			for (auto const& task : corpus.tasks) {
				write_score(tasks, task.id, r, [&](TrialRecord const& t) { return t.task_id == task.id; });
			}
		});
	});
}

export [[nodiscard]] auto compare_recordings(Corpus const& corpus, RunFiles const& hadal_files, RunFiles const& muse_files) -> EvalResult<std::string> {
	auto const qwen = verify_run(hadal_files, corpus, BackendKind::HadalQwen4);
	if (!qwen) { return std::unexpected(qwen.error()); }
	auto const muse = verify_run(muse_files, corpus, BackendKind::MuseGlimmer);
	if (!muse) { return std::unexpected(muse.error()); }
	auto const& q = qwen->report.spec;
	auto const& m = muse->report.spec;
	if (q.model_id == m.model_id || q.machine_id != m.machine_id || q.trials_per_task != m.trials_per_task ||
	    q.timeout != m.timeout || q.reasoning_effort != m.reasoning_effort || q.max_tokens_override != m.max_tokens_override ||
	    q.long_context_blocks_override != m.long_context_blocks_override || q.measured_memory.has_value() != m.measured_memory.has_value()) {
		return fail_eval(EvalFault::MixedMetadata, "require different models on the same machine with matching effort, trials, budgets, prompts and memory coverage");
	}
	return json::encode_object([&]<class O>(json::Members<O>& out) {
		out.integer("schema_version", 1);
		out.string("machine_id", q.machine_id);
		out.string("corpus_sha256", corpus.sha256_hex);
		out.string("reasoning_effort", q.reasoning_effort);
		out.integer("trials_per_task", q.trials_per_task);
		out.integer("timeout_ms", q.timeout.count());
		out.nullable("max_tokens_override", q.max_tokens_override);
		out.nullable("long_context_blocks_override", q.long_context_blocks_override);
		write_run(out, corpus, *qwen);
		write_run(out, corpus, *muse);
	});
}

}
