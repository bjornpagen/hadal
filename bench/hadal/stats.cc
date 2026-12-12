// SPDX-License-Identifier: AGPL-3.0-only
export module engine.hadal:stats;

import std;
import engine.core;
import engine.http;
import engine.json;
import engine.model;
import engine.net;

namespace engine::hadal {

export inline constexpr std::string_view default_model_id = "Qwen4-35B-A3B";
export inline constexpr std::size_t max_concurrency = 64;
static_assert(max_concurrency <= http::max_connections && max_concurrency == model::max_verify_rows);

export inline constexpr auto published_prefill_lengths =
    std::array<std::size_t, 6>{1'024, 10'240, 65'536, 131'072, 524'288, model::max_positions};
export inline constexpr auto published_concurrency_levels = std::array<std::size_t, 5>{1, 2, 4, 16, max_concurrency};
export inline constexpr auto published_repeat_lengths = std::array<std::size_t, 5>{24, 1'024, 16'384, 131'072, model::max_positions};

// @limitKind provisional: CLI sweep bounds and preset defaults sized for 2x 3090 runs up to 1M context.
export inline constexpr std::size_t max_sweep_points = 32;
export inline constexpr std::size_t max_prefix_turns = 32;
export inline constexpr std::size_t max_repeats = 64;
export inline constexpr std::size_t provisional_decode_runs = 3;
export inline constexpr std::uint32_t provisional_decode_tokens = 512;
export inline constexpr std::uint32_t provisional_prefill_output_tokens = 16;
export inline constexpr std::uint32_t provisional_repeat_output_tokens = 128;
export inline constexpr std::size_t provisional_repeat_count = 3;
export inline constexpr std::size_t provisional_prefix_context_tokens = 65'536;
export inline constexpr std::size_t provisional_prefix_turns = 5;
export inline constexpr std::uint32_t provisional_prefix_output_tokens = 128;
export inline constexpr std::chrono::milliseconds provisional_timeout = std::chrono::seconds{600};

export enum class Mode : std::uint8_t { Prefill, PrefixCache, Decode, RepeatCheck };
export enum class ApiEndpoint : std::uint8_t { ChatCompletions, Responses };
export enum class WorkloadKind : std::uint8_t { Plain, Prose, Code, Wide64, GrammarJson, GrammarTool, CustomPrompt };
export enum class PresetKind : std::uint8_t {
	PlanM5Prefill, PlanM5Decode, PlanM5PrefixCache, PlanM5RepeatCheck, LmxC1, LmxR1, LmxC4,
};
export enum class EffortKind : std::uint8_t { Off, Low, High, XHigh };
export enum class StatusProbe : std::uint8_t { Enabled, Disabled };
export enum class Outcome : std::uint8_t { Passed, Failed };

export inline constexpr auto mode_names = core::EnumMap<Mode, 4>{{{
    {"prefill", Mode::Prefill}, {"prefix-cache", Mode::PrefixCache}, {"decode", Mode::Decode}, {"repeat-check", Mode::RepeatCheck},
}}};
export inline constexpr auto api_names = core::EnumMap<ApiEndpoint, 2>{{{
    {"chat", ApiEndpoint::ChatCompletions}, {"responses", ApiEndpoint::Responses},
}}};
export inline constexpr auto workload_cli_names = core::EnumMap<WorkloadKind, 6>{{{
    {"plain", WorkloadKind::Plain}, {"prose", WorkloadKind::Prose}, {"code", WorkloadKind::Code},
    {"wide64", WorkloadKind::Wide64}, {"grammar-json", WorkloadKind::GrammarJson}, {"grammar-tool", WorkloadKind::GrammarTool},
}}};
export inline constexpr auto preset_names = core::EnumMap<PresetKind, 7>{{{
    {"plan-m5-prefill", PresetKind::PlanM5Prefill}, {"plan-m5-decode", PresetKind::PlanM5Decode},
    {"plan-m5-prefix-cache", PresetKind::PlanM5PrefixCache}, {"plan-m5-repeat-check", PresetKind::PlanM5RepeatCheck},
    {"lmx-c1", PresetKind::LmxC1}, {"lmx-r1", PresetKind::LmxR1}, {"lmx-c4", PresetKind::LmxC4},
}}};
export inline constexpr auto effort_names = core::EnumMap<EffortKind, 4>{{{
    {"off", EffortKind::Off}, {"low", EffortKind::Low}, {"high", EffortKind::High}, {"xhigh", EffortKind::XHigh},
}}};
export inline constexpr auto outcome_names = core::EnumMap<Outcome, 2>{{{
    {"passed", Outcome::Passed}, {"failed", Outcome::Failed},
}}};
static_assert(mode_names.valid_unique() && api_names.valid_unique() && workload_cli_names.valid_unique() &&
              preset_names.valid_unique() && effort_names.valid_unique() && outcome_names.valid_unique());

export [[nodiscard]] constexpr auto spelling(Mode m) -> std::string_view { return mode_names.name(m); }
export [[nodiscard]] constexpr auto spelling(ApiEndpoint a) -> std::string_view { return api_names.name(a); }
export [[nodiscard]] constexpr auto spelling(PresetKind p) -> std::string_view { return preset_names.name(p); }
export [[nodiscard]] constexpr auto spelling(Outcome o) -> std::string_view { return outcome_names.name(o); }
export [[nodiscard]] constexpr auto api_path(ApiEndpoint a) -> std::string_view {
	return a == ApiEndpoint::ChatCompletions ? "/v1/chat/completions" : "/v1/responses";
}
export [[nodiscard]] constexpr auto spelling(WorkloadKind w) -> std::string_view {
	return w == WorkloadKind::CustomPrompt ? "custom-prompt" : workload_cli_names.name(w);
}
export [[nodiscard]] constexpr auto spelling(EffortKind e, ApiEndpoint a) -> std::string_view {
	return e == EffortKind::Off && a == ApiEndpoint::Responses ? "none" : effort_names.name(e);
}
export [[nodiscard]] constexpr auto parse_effort(std::string_view text) -> std::optional<EffortKind> {
	// Responses API spells Off as "none"; accept both spellings on the CLI.
	return text == "none" ? std::optional{EffortKind::Off} : effort_names.parse(text);
}

export using http::format_endpoint;

/** Validated benchmark configuration parsed once at the CLI boundary. */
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

export struct Distribution {
	std::size_t count = 0;
	double min = 0.0;
	double p50 = 0.0;
	double p95 = 0.0;
	double p99 = 0.0;
	double max = 0.0;
	double mean = 0.0;
	[[nodiscard]] constexpr auto operator==(Distribution const&) const -> bool = default;
};

[[nodiscard]] auto sorted_percentile(std::span<double const> sorted, double quantile) -> double {
	core::invariant(!sorted.empty() && quantile >= 0.0 && quantile <= 1.0);
	auto const pos = quantile * static_cast<double>(sorted.size() - 1);
	auto const lo = static_cast<std::size_t>(pos);
	return std::lerp(sorted[lo], sorted[std::min(lo + 1, sorted.size() - 1)], pos - static_cast<double>(lo));
}

/** Computes `min`, `p50`, `p95`, `p99`, `max`, and `mean` without mutating `samples`. */
export [[nodiscard]] auto summarize(std::span<double const> samples) -> Distribution {
	if (samples.empty()) { return {}; }
	auto sorted = std::vector<double>{samples.begin(), samples.end()};
	std::ranges::sort(sorted);
	auto const total = std::ranges::fold_left(sorted, 0.0, std::plus<>{});
	return {.count = sorted.size(), .min = sorted.front(), .p50 = sorted_percentile(sorted, 0.50),
	        .p95 = sorted_percentile(sorted, 0.95), .p99 = sorted_percentile(sorted, 0.99), .max = sorted.back(),
	        .mean = total / static_cast<double>(sorted.size())};
}

export struct TokenUsage {
	std::uint64_t prompt_tokens = 0;
	std::uint64_t cached_tokens = 0;
	std::uint64_t output_tokens = 0;
	std::uint64_t reasoning_tokens = 0;

	constexpr auto operator+=(TokenUsage const& r) -> TokenUsage& {
		prompt_tokens += r.prompt_tokens; cached_tokens += r.cached_tokens;
		output_tokens += r.output_tokens; reasoning_tokens += r.reasoning_tokens;
		return *this;
	}
	[[nodiscard]] constexpr auto averaged(std::size_t n) const -> TokenUsage {
		core::invariant(n > 0);
		return {.prompt_tokens = prompt_tokens / n, .cached_tokens = cached_tokens / n,
		        .output_tokens = output_tokens / n, .reasoning_tokens = reasoning_tokens / n};
	}
	[[nodiscard]] constexpr auto operator==(TokenUsage const&) const -> bool = default;
};

export struct EngineCounters {
	std::uint64_t cycles = 0;
	std::uint64_t drafted_tokens = 0;
	std::uint64_t accepted_tokens = 0;
	std::uint64_t prefill_chunks = 0;
	std::uint64_t prefill_tokens = 0;

	constexpr auto operator+=(EngineCounters const& r) -> EngineCounters& {
		cycles += r.cycles; drafted_tokens += r.drafted_tokens; accepted_tokens += r.accepted_tokens;
		prefill_chunks += r.prefill_chunks; prefill_tokens += r.prefill_tokens;
		return *this;
	}
	[[nodiscard]] static constexpr auto delta(std::optional<EngineCounters> const& a, std::optional<EngineCounters> const& b)
	    -> std::optional<EngineCounters> {
		if (!a || !b || b->cycles < a->cycles || b->drafted_tokens < a->drafted_tokens || b->accepted_tokens < a->accepted_tokens ||
		    b->prefill_chunks < a->prefill_chunks || b->prefill_tokens < a->prefill_tokens) {
			return std::nullopt;
		}
		return EngineCounters{.cycles = b->cycles - a->cycles, .drafted_tokens = b->drafted_tokens - a->drafted_tokens,
		                      .accepted_tokens = b->accepted_tokens - a->accepted_tokens,
		                      .prefill_chunks = b->prefill_chunks - a->prefill_chunks, .prefill_tokens = b->prefill_tokens - a->prefill_tokens};
	}
	[[nodiscard]] constexpr auto operator==(EngineCounters const&) const -> bool = default;
};

export struct StreamSample {
	net::Deadline sent;
	net::Deadline first_token;
	net::Deadline finished;
	std::vector<double> inter_chunk_ms;
	TokenUsage usage;
	json::FinishReason finish_reason;
	std::string reasoning;
	std::string transcript;
	std::optional<std::string> arguments;
};

export struct RepeatDetail {
	std::optional<std::size_t> first_mismatch_run;
	std::optional<std::size_t> first_mismatch_byte;
	std::uint64_t baseline_output_tokens;
	std::uint64_t observed_output_tokens;
};

export struct CaseRecord {
	std::string label;
	std::size_t concurrency;
	std::size_t target_prompt_tokens;
	std::size_t runs;
	TokenUsage total_usage;
	Distribution ttft_ms;
	Distribution inter_chunk_ms;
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

export [[nodiscard]] auto utc_timestamp_compact() -> std::string {
	auto const now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
	auto const days = std::chrono::floor<std::chrono::days>(now);
	auto const ymd = std::chrono::year_month_day{days};
	auto const hms = std::chrono::hh_mm_ss<std::chrono::seconds>{now - days};
	return std::format("{:04d}{:02d}{:02d}T{:02d}{:02d}{:02d}Z", static_cast<int>(ymd.year()), static_cast<unsigned>(ymd.month()),
	                   static_cast<unsigned>(ymd.day()), hms.hours().count(), hms.minutes().count(), hms.seconds().count());
}

export [[nodiscard]] constexpr auto elapsed_ms(net::Deadline a, net::Deadline b) -> double {
	return b >= a ? std::chrono::duration<double, std::milli>{b - a}.count() : 0.0;
}
export [[nodiscard]] constexpr auto elapsed_seconds(net::Deadline a, net::Deadline b) -> double {
	return b >= a ? std::chrono::duration<double>{b - a}.count() : 0.0;
}

template<json::Sink O>
auto put_dist(json::Members<O>& out, std::string_view name, Distribution const& d) -> void {
	out.object(name, [&d](json::Members<O>& m) {
		m.integer("count", d.count); m.real("min", d.min); m.real("p50", d.p50); m.real("p95", d.p95);
		m.real("p99", d.p99); m.real("max", d.max); m.real("mean", d.mean);
	});
}

template<json::Sink O>
auto put_record(json::Elements<O>& elements, CaseRecord const& rec) -> void {
	elements.object([&rec](json::Members<O>& out) {
		out.string("label", rec.label); out.string("status", spelling(rec.outcome));
		out.integer("concurrency", rec.concurrency); out.integer("target_prompt_tokens", rec.target_prompt_tokens);
		out.integer("runs", rec.runs);
		out.object("usage", [&rec](json::Members<O>& u) {
			auto const per_run = rec.total_usage.averaged(rec.runs);
			u.integer("prompt_tokens", per_run.prompt_tokens); u.integer("cached_tokens", per_run.cached_tokens);
			u.integer("output_tokens", per_run.output_tokens); u.integer("reasoning_tokens", per_run.reasoning_tokens);
		});
		put_dist(out, "ttft_ms", rec.ttft_ms); put_dist(out, "inter_chunk_ms", rec.inter_chunk_ms); put_dist(out, "tpot_ms", rec.tpot_ms);
		out.real("prefill_tok_s", rec.prefill_tok_s); out.real("decode_tok_s_aggregate", rec.decode_tok_s_aggregate);
		out.real("decode_tok_s_per_stream", rec.decode_tok_s_per_stream); out.real("decode_tok_s_best", rec.decode_tok_s_best);
		out.real("decode_tok_s_spread", rec.decode_tok_s_spread); out.real("total_tok_s", rec.total_tok_s);
		out.real("cache_hit_ratio", rec.cache_hit_ratio);
		if (rec.engine_counters) {
			auto const& c = *rec.engine_counters;
			out.object("engine_counters", [&c, &rec](json::Members<O>& m) {
				m.integer("cycles", c.cycles); m.integer("drafted_tokens", c.drafted_tokens);
				m.integer("accepted_tokens", c.accepted_tokens); m.integer("prefill_chunks", c.prefill_chunks);
				m.integer("prefill_tokens", c.prefill_tokens);
				if (c.cycles == 0) { m.null("tokens_per_cycle"); }
				else { m.real("tokens_per_cycle", static_cast<double>(rec.total_usage.output_tokens) / static_cast<double>(c.cycles)); }
			});
		} else { out.null("engine_counters"); }
		if (rec.repeat_detail) {
			auto const& d = *rec.repeat_detail;
			out.object("repeat_check", [&d, &rec](json::Members<O>& r) {
				r.integer("repeats", rec.runs); r.string("status", spelling(rec.outcome));
				r.nullable("first_mismatch_run", d.first_mismatch_run); r.nullable("first_mismatch_byte", d.first_mismatch_byte);
				r.integer("baseline_output_tokens", d.baseline_output_tokens); r.integer("observed_output_tokens", d.observed_output_tokens);
			});
		} else { out.null("repeat_check"); }
	});
}

/** Serializes the full benchmark ledger as compact, UTF-8-valid JSON. */
export [[nodiscard]] auto encode_ledger(Ledger const& l) -> std::string {
	return json::encode([&l](auto& out) {
		json::write_object(out, [&l]<class O>(json::Members<O>& root) {
			root.integer("schema_version", 2); root.string("timestamp_utc", l.timestamp_utc);
			root.string("status", spelling(l.outcome)); root.string("server", l.server_text);
			root.string("api", spelling(l.api)); root.string("api_path", api_path(l.api));
			root.string("mode", spelling(l.mode));
			root.nullable("preset", l.preset.transform([](PresetKind p) { return spelling(p); }));
			root.string("workload", spelling(l.workload)); root.string("model", l.model);
			root.string("reasoning_effort", spelling(l.effort, l.api)); root.real("temperature", l.temperature);
			root.integer("seed", l.seed); root.integer("max_tokens", l.max_tokens);
			root.integer("runs", l.runs); root.integer("timeout_ms", l.timeout.count());
			root.object("model_geometry", [](json::Members<O>& g) {
				g.integer("layers", model::layers); g.integer("hidden", model::hidden); g.integer("vocab", model::vocab);
				g.integer("max_positions", model::max_positions); g.integer("slots", model::slots);
				g.integer("df2_block_size", model::df2_block_size); g.integer("max_verify_rows", model::max_verify_rows);
			});
			root.array("records", [&l](json::Elements<O>& items) { for (auto const& rec : l.records) { put_record(items, rec); } });
		});
	});
}

export [[nodiscard]] auto format_summary_table(Ledger const& l) -> std::string {
	auto out = std::format("hadal-bench | mode={} | api={} ({}) | workload={} | model={} | temp={:.2f} | status={}\n"
	                       "{:<22} {:>4} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>7}\n",
	                       spelling(l.mode), spelling(l.api), api_path(l.api), spelling(l.workload), l.model, l.temperature,
	                       spelling(l.outcome), "case", "c", "in_tok", "cached", "out_tok", "prefill/s", "dec_agg/s", "dec_best",
	                       "ttft_p50", "chunk_p50", "chunk_p99", "status");
	out += std::string(126, '-') + "\n";
	for (auto const& r : l.records) {
		auto const usage = r.total_usage.averaged(r.runs);
		out += std::format("{:<22} {:>4} {:>8} {:>8} {:>8} {:>10.1f} {:>10.1f} {:>10.1f} {:>8.2f}m {:>8.2f}m {:>8.2f}m {:>7}\n", r.label,
		                   r.concurrency, usage.prompt_tokens, usage.cached_tokens, usage.output_tokens, r.prefill_tok_s,
		                   r.decode_tok_s_aggregate, r.decode_tok_s_best, r.ttft_ms.p50, r.inter_chunk_ms.p50, r.inter_chunk_ms.p99, spelling(r.outcome));
	}
	return out;
}

}
