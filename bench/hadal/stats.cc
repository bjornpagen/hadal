// SPDX-License-Identifier: AGPL-3.0-only
export module engine.hadal:stats;

import std;
import engine.core;
import engine.http;
import engine.json;
import engine.model;
import engine.net;

namespace engine::hadal {

/** Default served model identifier matching `engine::openai::model_id`. */
export inline constexpr std::string_view default_model_id = "Qwen4-35B-A3B";

/** Maximum simultaneous HTTP streams a single wave may hold open (`<= http::max_connections` and PLAN.md c=64 bar). */
export inline constexpr std::size_t max_concurrency = 64;

static_assert(max_concurrency <= http::max_connections, "concurrency never exceeds the server's connection cap");
static_assert(max_concurrency == model::max_verify_rows, "matches the model's max verify-row ceiling");

/** Cold prefill ladder published in PLAN.md (1K, 10K, 64K, 128K, 512K, 1M up to `model::max_positions`). */
export inline constexpr auto published_prefill_lengths =
    std::array<std::size_t, 6>{1'024, 10'240, 65'536, 131'072, 524'288, model::max_positions};

/** Multi-stream concurrency ladder published in PLAN.md (c = 1, 2, 4, 16, 64). */
export inline constexpr auto published_concurrency_levels = std::array<std::size_t, 5>{1, 2, 4, 16, max_concurrency};

/** Deterministic repeatability ladder published in PLAN.md (24 tokens through full 1M native context). */
export inline constexpr auto published_repeat_lengths = std::array<std::size_t, 5>{24, 1'024, 16'384, 131'072, model::max_positions};

/**
 * Maximum sweep points accepted on one CLI invocation to keep ledger memory and run time bounded.
 * @limitKind provisional
 * @guards Unbounded CLI sweep expansion and ledger allocation size.
 * @measure Live M5 ledger sweep sizes across prefill, concurrency, and repeat-check ladders.
 */
export inline constexpr std::size_t max_sweep_points = 32;

/**
 * Maximum multi-turn replay depth for `--mode prefix-cache`.
 * @limitKind provisional
 * @guards Multi-turn prompt accumulation against `model::max_positions` and HTTP body bounds.
 * @measure Live coding-agent session replay depth in M5 prefix-cache benchmarks.
 */
export inline constexpr std::size_t max_prefix_turns = 32;

/**
 * Maximum repeats accepted by `--mode repeat-check` in a single invocation.
 * @limitKind provisional
 * @guards Total verification duration on 1M-context determinism sweeps.
 * @measure Live 2x 3090 1M repeatability run time per repeat.
 */
export inline constexpr std::size_t max_repeats = 64;

/**
 * Provisional baseline decode run count for `plan-m5-decode` (best-of-N with spread).
 * @limitKind provisional
 * @guards Speculative decode run-to-run variance without stretching M5 suite runtime.
 * @measure Live 2x 3090 decode tok/s spread across runs on DFlash2 and Native MTP.
 */
export inline constexpr std::size_t provisional_decode_runs = 3;

/**
 * Provisional output token target for `plan-m5-decode` and LMX/HumanEval+ presets.
 * @limitKind provisional
 * @guards Long enough to amortize first/last speculative cycles while keeping c=64 sweeps tractable.
 * @measure Live 2x 3090 steady-state decode convergence vs output length.
 */
export inline constexpr std::uint32_t provisional_decode_tokens = 512;

/**
 * Provisional output token target for `plan-m5-prefill` to isolate cold TTFT with minimal decode tail.
 * @limitKind provisional
 * @guards Keeps cold prefill measurement focused on prompt ingestion rather than decode time.
 * @measure Verify first-token latency equals cold prefill time at 1K..1M tokens.
 */
export inline constexpr std::uint32_t provisional_prefill_output_tokens = 16;

/**
 * Provisional output token target for `plan-m5-repeat-check` per deterministic length point.
 * @limitKind provisional
 * @guards Exercises enough decode steps to detect stochastic kernel drift across 24..1M lengths.
 * @measure Live 2x 3090 deterministic replay step count at 1M context.
 */
export inline constexpr std::uint32_t provisional_repeat_output_tokens = 128;

/**
 * Provisional repeat count for `plan-m5-repeat-check` (baseline + two identical replays).
 * @limitKind provisional
 * @guards Catches nondeterminism across repeated runs while keeping 1M replays under minutes.
 * @measure Live 2x 3090 repeat-check wall clock at 1M context.
 */
export inline constexpr std::size_t provisional_repeat_count = 3;

/**
 * Provisional base context length for `plan-m5-prefix-cache` multi-turn coding-agent replay.
 * @limitKind provisional
 * @guards Large enough to separate cold prefill from warm KV/GDN/PLE prefix-cache restore.
 * @measure Live 2x 3090 warm TTFT at 64K coding-agent context.
 */
export inline constexpr std::size_t provisional_prefix_context_tokens = 65'536;

/**
 * Provisional warm follow-up turn count for `plan-m5-prefix-cache`.
 * @limitKind provisional
 * @guards Captures warm TTFT distribution (p50/p95/p99) across multiple agent turns.
 * @measure Live 2x 3090 prefix-cache TTFT variance over multi-turn sessions.
 */
export inline constexpr std::size_t provisional_prefix_turns = 5;

/**
 * Provisional output token budget per turn in `plan-m5-prefix-cache`.
 * @limitKind provisional
 * @guards Keeps multi-turn assistant replies realistic while emphasizing warm TTFT latency.
 * @measure Live 2x 3090 multi-turn coding-agent reply lengths.
 */
export inline constexpr std::uint32_t provisional_prefix_output_tokens = 128;

/**
 * Provisional per-request silence/inactivity timeout for presets (10 minutes covers 1M cold prefill).
 * @limitKind provisional
 * @guards Prevents false timeout on 1,048,576-token cold prefill while failing hung servers closed.
 * @measure Live 2x 3090 1M cold prefill wall-clock latency.
 */
export inline constexpr std::chrono::milliseconds provisional_timeout = std::chrono::seconds{600};

/** Benchmark mode selected on the command line or by a named protocol preset. */
export enum class Mode : std::uint8_t {
	Prefill,
	PrefixCache,
	Decode,
	RepeatCheck,
};

/** HTTP endpoint family exercised against the inference server. */
export enum class ApiEndpoint : std::uint8_t {
	ChatCompletions,
	Responses,
};

/** Prompt and grammar workload profile exercised in decode / repeat-check modes. */
export enum class WorkloadKind : std::uint8_t {
	Plain,
	Prose,
	Code,
	Wide64,
	GrammarJson,
	GrammarTool,
	CustomPrompt,
};

/** Named external or PLAN.md benchmark protocol presets. */
export enum class PresetKind : std::uint8_t {
	PlanM5Prefill,
	PlanM5Decode,
	PlanM5PrefixCache,
	PlanM5RepeatCheck,
	LmxC1,
	LmxR1,
	LmxC4,
	HumanEvalPlus,
};

/** Qwen4 reasoning effort requested on each API call. */
export enum class EffortKind : std::uint8_t {
	Off,
	Low,
	Medium,
	High,
	XHigh,
};

/** Whether to poll `GET /status` around waves for engine cycle and speculation counters. */
export enum class StatusProbe : std::uint8_t {
	Enabled,
	Disabled,
};

/** Overall benchmark or verification gate verdict. */
export enum class Outcome : std::uint8_t {
	Passed,
	Failed,
};

export [[nodiscard]] constexpr auto spelling(Mode mode) -> std::string_view {
	switch (mode) {
	case Mode::Prefill:
		return "prefill";
	case Mode::PrefixCache:
		return "prefix-cache";
	case Mode::Decode:
		return "decode";
	case Mode::RepeatCheck:
		return "repeat-check";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto spelling(ApiEndpoint api) -> std::string_view {
	switch (api) {
	case ApiEndpoint::ChatCompletions:
		return "chat";
	case ApiEndpoint::Responses:
		return "responses";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto api_path(ApiEndpoint api) -> std::string_view {
	switch (api) {
	case ApiEndpoint::ChatCompletions:
		return "/v1/chat/completions";
	case ApiEndpoint::Responses:
		return "/v1/responses";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto spelling(WorkloadKind workload) -> std::string_view {
	switch (workload) {
	case WorkloadKind::Plain:
		return "plain";
	case WorkloadKind::Prose:
		return "prose";
	case WorkloadKind::Code:
		return "code";
	case WorkloadKind::Wide64:
		return "wide64";
	case WorkloadKind::GrammarJson:
		return "grammar-json";
	case WorkloadKind::GrammarTool:
		return "grammar-tool";
	case WorkloadKind::CustomPrompt:
		return "custom-prompt";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto spelling(PresetKind preset) -> std::string_view {
	switch (preset) {
	case PresetKind::PlanM5Prefill:
		return "plan-m5-prefill";
	case PresetKind::PlanM5Decode:
		return "plan-m5-decode";
	case PresetKind::PlanM5PrefixCache:
		return "plan-m5-prefix-cache";
	case PresetKind::PlanM5RepeatCheck:
		return "plan-m5-repeat-check";
	case PresetKind::LmxC1:
		return "lmx-c1";
	case PresetKind::LmxR1:
		return "lmx-r1";
	case PresetKind::LmxC4:
		return "lmx-c4";
	case PresetKind::HumanEvalPlus:
		return "humaneval-plus";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto spelling(EffortKind effort, ApiEndpoint api) -> std::string_view {
	switch (effort) {
	case EffortKind::Off:
		return api == ApiEndpoint::ChatCompletions ? "off" : "none";
	case EffortKind::Low:
		return "low";
	case EffortKind::Medium:
		return "medium";
	case EffortKind::High:
		return "high";
	case EffortKind::XHigh:
		return "xhigh";
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto spelling(Outcome outcome) -> std::string_view {
	switch (outcome) {
	case Outcome::Passed:
		return "passed";
	case Outcome::Failed:
		return "failed";
	}
	std::unreachable();
}

/** Fully validated runtime benchmark configuration parsed once at the CLI boundary. */
export struct BenchConfig {
	net::Endpoint server;
	ApiEndpoint api;
	Mode mode;
	std::optional<PresetKind> preset;
	WorkloadKind workload;
	std::string model;
	EffortKind effort;
	StatusProbe status_probe;
	double temperature;
	std::int64_t seed;
	std::uint32_t max_tokens;
	std::size_t runs;
	std::chrono::milliseconds timeout;
	std::vector<std::size_t> concurrency;
	std::vector<std::size_t> prompt_tokens;
	std::size_t context_tokens;
	std::size_t turns;
	std::size_t repeats;
	std::optional<std::string> custom_prompt;
	std::optional<std::filesystem::path> output_path;
};

/** Distribution summary computed over finite floating-point latency samples. */
export struct Distribution {
	std::size_t count;
	double min;
	double p50;
	double p95;
	double p99;
	double max;
	double mean;

	[[nodiscard]] constexpr auto operator==(Distribution const&) const -> bool = default;
};

/** Exact linear-interpolated percentile in `[0.0, 1.0]` over an ascending sorted non-empty span. */
[[nodiscard]] auto sorted_percentile(std::span<double const> sorted, double quantile) -> double {
	core::invariant(!sorted.empty() && quantile >= 0.0 && quantile <= 1.0);
	if (sorted.size() == 1) {
		return sorted.front();
	}
	auto const position = quantile * static_cast<double>(sorted.size() - 1);
	auto const lower = static_cast<std::size_t>(std::floor(position));
	auto const upper = static_cast<std::size_t>(std::ceil(position));
	if (lower == upper) {
		return sorted[lower];
	}
	auto const fraction = position - static_cast<double>(lower);
	return sorted[lower] + ((sorted[upper] - sorted[lower]) * fraction);
}

/** Computes `min`, `p50`, `p95`, `p99`, `max`, and `mean` from raw samples without mutating the caller's span. */
export [[nodiscard]] auto summarize(std::span<double const> samples) -> Distribution {
	if (samples.empty()) {
		return Distribution{.count = 0, .min = 0.0, .p50 = 0.0, .p95 = 0.0, .p99 = 0.0, .max = 0.0, .mean = 0.0};
	}
	auto sorted = std::vector<double>{samples.begin(), samples.end()};
	std::ranges::sort(sorted);
	auto total = 0.0;
	for (auto const value : sorted) {
		total += value;
	}
	return Distribution{
	    .count = sorted.size(),
	    .min = sorted.front(),
	    .p50 = sorted_percentile(sorted, 0.50),
	    .p95 = sorted_percentile(sorted, 0.95),
	    .p99 = sorted_percentile(sorted, 0.99),
	    .max = sorted.back(),
	    .mean = total / static_cast<double>(sorted.size()),
	};
}

/** Token usage counts reported by the server for one stream or summed across a wave. */
export struct TokenUsage {
	std::uint64_t prompt_tokens;
	std::uint64_t cached_tokens;
	std::uint64_t output_tokens;
	std::uint64_t reasoning_tokens;

	[[nodiscard]] constexpr auto operator==(TokenUsage const&) const -> bool = default;
};

/** Delta of `/status` engine counters observed across one measured wave. */
export struct EngineCounters {
	std::uint64_t cycles;
	std::uint64_t drafted_tokens;
	std::uint64_t accepted_tokens;
	std::uint64_t prefill_chunks;
	std::uint64_t prefill_tokens;

	[[nodiscard]] constexpr auto operator==(EngineCounters const&) const -> bool = default;
};

/** Microsecond timestamps and payload observed for one streamed HTTP request. */
export struct StreamSample {
	std::size_t lane;
	net::Deadline sent;
	net::Deadline first_token;
	net::Deadline finished;
	/** Microsecond inter-arrival intervals between consecutive output delta events. */
	std::vector<double> itl_ms;
	TokenUsage usage;
	std::string finish_reason;
	std::string transcript;
};

/** Deterministic repeatability verification outcome for one prompt-length point. */
export struct RepeatDetail {
	std::size_t repeats;
	Outcome outcome;
	std::optional<std::size_t> first_mismatch_run;
	std::optional<std::size_t> first_mismatch_byte;
	std::uint64_t baseline_output_tokens;
	std::uint64_t observed_output_tokens;
	std::string baseline_prefix;
	std::string observed_prefix;
};

/** One row in the benchmark ledger (one concurrency point, prompt length, warm turn, or repeat-check length). */
export struct CaseRecord {
	std::string label;
	std::size_t concurrency;
	std::size_t target_prompt_tokens;
	std::size_t runs;
	TokenUsage usage;
	Distribution ttft_ms;
	Distribution itl_ms;
	Distribution tpot_ms;
	double prefill_tok_s;
	double decode_tok_s_aggregate;
	double decode_tok_s_per_stream;
	double decode_tok_s_best;
	double decode_tok_s_spread;
	double total_tok_s;
	double cache_hit_ratio;
	std::optional<EngineCounters> engine_counters;
	std::optional<RepeatDetail> repeat_detail;
	Outcome outcome;
};

/** Complete structured ledger emitted by one `hadal-bench` execution. */
export struct Ledger {
	std::string timestamp_utc;
	std::string server_text;
	ApiEndpoint api;
	Mode mode;
	std::optional<PresetKind> preset;
	WorkloadKind workload;
	std::string model;
	EffortKind effort;
	double temperature;
	std::int64_t seed;
	std::uint32_t max_tokens;
	std::size_t runs;
	std::chrono::milliseconds timeout;
	Outcome outcome;
	std::vector<CaseRecord> records;
};

/** Formats current UTC time as compact ISO-8601 (`YYYYMMDDTHHMMSSZ`) for ledger filenames and metadata. */
export [[nodiscard]] auto utc_timestamp_compact() -> std::string {
	auto const now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
	auto const days = std::chrono::floor<std::chrono::days>(now);
	auto const ymd = std::chrono::year_month_day{days};
	auto const hms = std::chrono::hh_mm_ss<std::chrono::seconds>{now - days};
	return std::format("{:04d}{:02d}{:02d}T{:02d}{:02d}{:02d}Z", static_cast<int>(ymd.year()), static_cast<unsigned>(ymd.month()),
	                   static_cast<unsigned>(ymd.day()), hms.hours().count(), hms.minutes().count(), hms.seconds().count());
}

/** Formats an IPv4 endpoint as `a.b.c.d:port`. */
export [[nodiscard]] auto format_endpoint(net::Endpoint endpoint) -> std::string {
	return std::format("{}.{}.{}.{}:{}", endpoint.address[0], endpoint.address[1], endpoint.address[2], endpoint.address[3], endpoint.port);
}

/** Computes milliseconds between two monotonic timestamps. */
export [[nodiscard]] constexpr auto elapsed_ms(net::Deadline begin, net::Deadline end) -> double {
	auto const span = end >= begin ? std::chrono::duration<double, std::milli>{end - begin} : std::chrono::duration<double, std::milli>::zero();
	return span.count();
}

/** Computes seconds between two monotonic timestamps. */
export [[nodiscard]] constexpr auto elapsed_seconds(net::Deadline begin, net::Deadline end) -> double {
	auto const span = end >= begin ? std::chrono::duration<double>{end - begin} : std::chrono::duration<double>::zero();
	return span.count();
}

template<json::Sink O>
auto put_distribution(json::Members<O>& members, std::string_view name, Distribution const& dist) -> void {
	members.object(name, [&dist](json::Members<O>& out) {
		out.integer("count", dist.count);
		out.real("min", dist.min);
		out.real("p50", dist.p50);
		out.real("p95", dist.p95);
		out.real("p99", dist.p99);
		out.real("max", dist.max);
		out.real("mean", dist.mean);
	});
}

template<json::Sink O>
auto put_record(json::Elements<O>& elements, CaseRecord const& record) -> void {
	elements.object([&record](json::Members<O>& out) {
		out.string("label", record.label);
		out.string("status", spelling(record.outcome));
		out.integer("concurrency", record.concurrency);
		out.integer("target_prompt_tokens", record.target_prompt_tokens);
		out.integer("runs", record.runs);
		out.object("usage", [&record](json::Members<O>& usage) {
			usage.integer("prompt_tokens", record.usage.prompt_tokens);
			usage.integer("cached_tokens", record.usage.cached_tokens);
			usage.integer("output_tokens", record.usage.output_tokens);
			usage.integer("reasoning_tokens", record.usage.reasoning_tokens);
		});
		put_distribution(out, "ttft_ms", record.ttft_ms);
		put_distribution(out, "itl_ms", record.itl_ms);
		put_distribution(out, "tpot_ms", record.tpot_ms);
		out.real("prefill_tok_s", record.prefill_tok_s);
		out.real("decode_tok_s_aggregate", record.decode_tok_s_aggregate);
		out.real("decode_tok_s_per_stream", record.decode_tok_s_per_stream);
		out.real("decode_tok_s_best", record.decode_tok_s_best);
		out.real("decode_tok_s_spread", record.decode_tok_s_spread);
		out.real("total_tok_s", record.total_tok_s);
		out.real("cache_hit_ratio", record.cache_hit_ratio);
		if (record.engine_counters) {
			auto const& counters = *record.engine_counters;
			out.object("engine_counters", [&counters, &record](json::Members<O>& c) {
				c.integer("cycles", counters.cycles);
				c.integer("drafted_tokens", counters.drafted_tokens);
				c.integer("accepted_tokens", counters.accepted_tokens);
				c.integer("prefill_chunks", counters.prefill_chunks);
				c.integer("prefill_tokens", counters.prefill_tokens);
				auto const tau =
				    counters.cycles > 0 ? static_cast<double>(record.usage.output_tokens) / static_cast<double>(counters.cycles) : 0.0;
				c.real("tokens_per_cycle", tau);
			});
		} else {
			out.null("engine_counters");
		}
		if (record.repeat_detail) {
			auto const& detail = *record.repeat_detail;
			out.object("repeat_check", [&detail](json::Members<O>& r) {
				r.integer("repeats", detail.repeats);
				r.string("status", spelling(detail.outcome));
				if (detail.first_mismatch_run) {
					r.integer("first_mismatch_run", *detail.first_mismatch_run);
				} else {
					r.null("first_mismatch_run");
				}
				if (detail.first_mismatch_byte) {
					r.integer("first_mismatch_byte", *detail.first_mismatch_byte);
				} else {
					r.null("first_mismatch_byte");
				}
				r.integer("baseline_output_tokens", detail.baseline_output_tokens);
				r.integer("observed_output_tokens", detail.observed_output_tokens);
			});
		} else {
			out.null("repeat_check");
		}
	});
}

/** Serializes the full benchmark ledger as compact, UTF-8-valid JSON using `engine.json`. */
export [[nodiscard]] auto encode_ledger(Ledger const& ledger) -> std::string {
	return json::encode([&ledger](auto& out) {
		json::write_object(out, [&ledger]<class O>(json::Members<O>& root) {
			root.integer("schema_version", 1);
			root.string("timestamp_utc", ledger.timestamp_utc);
			root.string("status", spelling(ledger.outcome));
			root.string("server", ledger.server_text);
			root.string("api", spelling(ledger.api));
			root.string("api_path", api_path(ledger.api));
			root.string("mode", spelling(ledger.mode));
			if (ledger.preset) {
				root.string("preset", spelling(*ledger.preset));
			} else {
				root.null("preset");
			}
			root.string("workload", spelling(ledger.workload));
			root.string("model", ledger.model);
			root.string("reasoning_effort", spelling(ledger.effort, ledger.api));
			root.real("temperature", ledger.temperature);
			root.integer("seed", ledger.seed);
			root.integer("max_tokens", ledger.max_tokens);
			root.integer("runs", ledger.runs);
			root.integer("timeout_ms", ledger.timeout.count());
			root.object("model_geometry", [](json::Members<O>& geom) {
				geom.integer("layers", model::layers);
				geom.integer("hidden", model::hidden);
				geom.integer("vocab", model::vocab);
				geom.integer("max_positions", model::max_positions);
				geom.integer("slots", model::slots);
				geom.integer("df2_block_size", model::df2_block_size);
				geom.integer("max_verify_rows", model::max_verify_rows);
			});
			root.array("records", [&ledger](json::Elements<O>& items) {
				for (auto const& record : ledger.records) {
					put_record(items, record);
				}
			});
		});
	});
}

/** Renders a crisp console summary table for the benchmark ledger. */
export [[nodiscard]] auto format_summary_table(Ledger const& ledger) -> std::string {
	auto out = std::string{};
	out += std::format("hadal-bench | mode={} | api={} ({}) | workload={} | model={} | temp={:.2f} | status={}\n", spelling(ledger.mode),
	                   spelling(ledger.api), api_path(ledger.api), spelling(ledger.workload), ledger.model, ledger.temperature,
	                   spelling(ledger.outcome));
	out += std::format("{:<22} {:>4} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>7}\n", "case", "c", "in_tok", "cached",
	                   "out_tok", "prefill/s", "dec_agg/s", "dec_best", "ttft_p50", "itl_p50", "itl_p99", "status");
	out += std::string(126, '-') + "\n";
	for (auto const& rec : ledger.records) {
		out += std::format("{:<22} {:>4} {:>8} {:>8} {:>8} {:>10.1f} {:>10.1f} {:>10.1f} {:>8.2f}m {:>8.2f}m {:>8.2f}m {:>7}\n", rec.label,
		                   rec.concurrency, rec.usage.prompt_tokens, rec.usage.cached_tokens, rec.usage.output_tokens, rec.prefill_tok_s,
		                   rec.decode_tok_s_aggregate, rec.decode_tok_s_best, rec.ttft_ms.p50, rec.itl_ms.p50, rec.itl_ms.p99,
		                   spelling(rec.outcome));
	}
	return out;
}

}
