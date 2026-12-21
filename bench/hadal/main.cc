// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.file_write;
import engine.hadal;
import engine.model;
import engine.net;

namespace {

namespace cli = engine::cli;
namespace core = engine::core;
namespace h = engine::hadal;
namespace net = engine::net;

using CliOutcome = std::variant<cli::HelpRequested, cli::CliError, h::BenchConfig>;

[[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "hadal-bench — Qwen4-35B-A3B C++26 HTTP/SSE Verification & Load Benchmark Client\n\n"
	    "Usage:\n"
	    "  hadal-bench --server <ip:port|localhost:port> --preset <preset> [overrides...]\n"
	    "  hadal-bench --server <ip:port|localhost:port> --mode <mode> [required mode flags...]\n\n"
	    "Presets (--preset): plan-m5-prefill | plan-m5-decode | plan-m5-prefix-cache | plan-m5-repeat-check |\n"
	    "                    lmx-c1 | lmx-r1 | lmx-c4\n\n"
	    "Options:\n"
	    "  --server <addr:port>       Target server IPv4:port or localhost:port (required).\n"
	    "  --mode <mode>              prefill | prefix-cache | decode | repeat-check (optional with --preset).\n"
	    "  --api <chat|responses>     Endpoint: chat (/v1/chat/completions, default) or responses (/v1/responses).\n"
	    "  --model <name>             Model id (default: {}).\n"
	    "  --workload <kind>          plain | prose | code | wide64 | grammar-json | grammar-tool.\n"
	    "  --prompt-file <path>       UTF-8 prompt file (decode only, overrides --workload).\n"
	    "  --concurrency <csv>        Comma-separated concurrency counts in [1, {}] (decode).\n"
	    "  --prompt-tokens <csv>      Comma-separated prompt lengths in [1, {}] (prefill / repeat-check).\n"
	    "  --context-tokens <n>       Base context tokens in [1, {}] (prefix-cache).\n"
	    "  --turns <n>                Warm follow-up turns in [1, {}] (prefix-cache).\n"
	    "  --max-tokens <n>           Output token cap in [1, {}].\n"
	    "  --runs <n>                 Measured runs per point in [1, {}] (decode / prefill).\n"
	    "  --repeats <n>              Identical T=0 replays per length in [2, {}] (repeat-check).\n"
	    "  --timeout-ms <ms>          Per-stream inactivity timeout in ms (> 0).\n"
	    "  --temperature <float>      Sampling temperature >= 0.0 (default: 0.0; must be 0.0 for repeat-check).\n"
	    "  --seed <int64>             Fixed RNG seed (default: 0).\n"
	    "  --effort <level>           off | low | high | xhigh (default: off; high for lmx-r1).\n"
	    "  --no-status                Skip GET /status counter probing.\n"
	    "  --out <path>               JSON ledger output path (default: out/bench/<UTC-stamp>.json).\n"
	    "  -h, --help                 Show this help and exit 0.\n",
	    h::model_id, h::max_concurrency, engine::model::max_positions, engine::model::max_positions, h::max_prefix_turns,
	    engine::model::max_positions, h::max_sweep_points, h::max_repeats);
}

template<std::unsigned_integral T>
[[nodiscard]] auto bounded_uint(T lo, T hi) {
	return [lo, hi](std::string_view raw) -> std::optional<T> {
		auto const v = cli::parse_uint<T>(raw);
		return v && *v >= lo && *v <= hi ? v : std::nullopt;
	};
}

[[nodiscard]] auto bounded_csv(std::size_t lo, std::size_t hi) {
	return [lo, hi](std::string_view text) -> std::optional<std::vector<std::size_t>> {
		if (text.empty()) { return std::nullopt; }
		auto out = std::vector<std::size_t>{};
		for (auto const part : std::views::split(text, ',')) {
			auto const v = cli::parse_uint<std::size_t>(std::string_view{part.begin(), part.end()});
			if (!v || *v < lo || *v > hi || out.size() >= h::max_sweep_points) { return std::nullopt; }
			out.push_back(*v);
		}
		return out.empty() ? std::nullopt : std::optional{std::move(out)};
	};
}

[[nodiscard]] auto parse_server(std::string_view text) -> std::optional<net::Endpoint> {
	auto const ep = cli::parse_endpoint(text);
	return ep && ep->path.empty() ? std::optional{ep->endpoint()} : std::nullopt;
}
[[nodiscard]] auto parse_timeout_ms(std::string_view text) -> std::optional<std::chrono::milliseconds> {
	auto const raw = cli::parse_uint<std::uint64_t>(text);
	auto const narrowed = raw ? core::try_narrow<std::int64_t>(*raw) : std::unexpected(core::OutOfRange{});
	return narrowed && *narrowed > 0 ? std::optional{std::chrono::milliseconds{*narrowed}} : std::nullopt;
}
[[nodiscard]] auto parse_nonneg_double(std::string_view text) -> std::optional<double> {
	auto const v = cli::parse_double(text);
	return v && *v >= 0.0 ? v : std::nullopt;
}

struct DraftCli {
	std::optional<net::Endpoint> server;
	std::optional<h::ApiEndpoint> api;
	std::optional<h::Mode> mode;
	std::optional<h::PresetKind> preset;
	std::optional<h::WorkloadKind> workload;
	std::optional<std::string> model;
	std::optional<h::EffortKind> effort;
	h::StatusProbe status_probe = h::StatusProbe::Enabled;
	std::optional<double> temperature;
	std::optional<std::int64_t> seed;
	std::optional<std::uint32_t> max_tokens;
	std::optional<std::size_t> runs;
	std::optional<std::chrono::milliseconds> timeout;
	std::optional<std::vector<std::size_t>> concurrency;
	std::optional<std::vector<std::size_t>> prompt_tokens;
	std::optional<std::size_t> context_tokens;
	std::optional<std::size_t> turns;
	std::optional<std::size_t> repeats;
	std::optional<std::filesystem::path> prompt_file;
	std::optional<std::filesystem::path> output_path;
};

struct PresetSpec {
	h::Mode mode = h::Mode::Decode;
	h::WorkloadKind workload = h::WorkloadKind::Code;
	h::EffortKind effort = h::EffortKind::Off;
	std::uint32_t max_tokens = h::provisional_decode_tokens;
	std::optional<std::size_t> runs = h::provisional_decode_runs;
	std::optional<std::size_t> repeats = std::nullopt;
	std::optional<std::size_t> context_tokens = std::nullopt;
	std::optional<std::size_t> turns = std::nullopt;
	std::optional<std::span<std::size_t const>> concurrency = std::nullopt;
	std::optional<std::span<std::size_t const>> prompt_tokens = std::nullopt;
};

constexpr auto conc_one = std::array<std::size_t, 1>{1};
constexpr auto conc_four = std::array<std::size_t, 1>{4};

constexpr auto preset_specs = std::to_array<PresetSpec>({
    {.mode = h::Mode::Prefill, .workload = h::WorkloadKind::Plain, .max_tokens = h::provisional_prefill_output_tokens,
     .runs = 1, .prompt_tokens = h::published_prefill_lengths},
    {.concurrency = h::published_concurrency_levels},
    {.mode = h::Mode::PrefixCache, .workload = h::WorkloadKind::Plain, .max_tokens = h::provisional_prefix_output_tokens, .runs = 1,
     .context_tokens = h::provisional_prefix_context_tokens, .turns = h::provisional_prefix_turns},
    {.mode = h::Mode::RepeatCheck, .workload = h::WorkloadKind::Plain, .max_tokens = h::provisional_repeat_output_tokens,
     .runs = std::nullopt, .repeats = h::provisional_repeat_count, .prompt_tokens = h::published_repeat_lengths},
    {.concurrency = conc_one},
    {.workload = h::WorkloadKind::Prose, .effort = h::EffortKind::High, .concurrency = conc_one},
    {.concurrency = conc_four},
});
static_assert(preset_specs.size() == h::preset_names.entries.size());

auto apply_preset_defaults(h::PresetKind preset, DraftCli& d) -> void {
	auto const& s = preset_specs.at(std::to_underlying(preset));
	auto const fill = []<class T>(std::optional<T>& slot, T val) { if (!slot) { slot = std::move(val); } };
	auto const fill_opt = []<class T>(std::optional<T>& slot, std::optional<T> val) { if (!slot && val) { slot = std::move(*val); } };
	fill(d.timeout, h::provisional_timeout); fill(d.mode, s.mode); fill(d.workload, s.workload);
	fill(d.effort, s.effort);
	auto const allowance = d.max_tokens.value_or(s.max_tokens);
	d.max_tokens = allowance;
	fill_opt(d.runs, s.runs); fill_opt(d.repeats, s.repeats); fill_opt(d.context_tokens, s.context_tokens); fill_opt(d.turns, s.turns);
	if (!d.concurrency && s.concurrency) { d.concurrency.emplace(s.concurrency->begin(), s.concurrency->end()); }
	// The last preset point fills the context, including the caller's requested output allowance.
	if (!d.prompt_tokens && s.prompt_tokens) {
		d.prompt_tokens.emplace(s.prompt_tokens->begin(), s.prompt_tokens->end()).back() -= allowance;
	}
}

[[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> CliOutcome {
	if (args.empty()) { return cli::HelpRequested{}; }
	auto d = DraftCli{};
	auto cur = cli::ArgCursor{args};
	constexpr auto over = cli::RepeatPolicy::Overwrite;
	constexpr auto max_pos = engine::model::max_positions;
	auto const fail = [](std::string msg) -> CliOutcome { return cli::CliError{.message = std::move(msg)}; };

	while (!cur.done()) {
		auto const flag = cur.next();
		if (cli::is_help_flag(flag)) { return cli::HelpRequested{}; }
		if (flag == "--no-status") { d.status_probe = h::StatusProbe::Disabled; continue; }
		auto const opt = [&](auto& slot, auto const& parser, std::string_view desc) {
			return cli::parse_flag_value(cur, flag, slot, over, parser, desc);
		};
		auto const eopt = [&](auto const& map, auto& slot, std::string_view desc) {
			return cli::parse_enum_flag(cur, flag, map, slot, over, desc);
		};
		auto res = core::Result<void, cli::CliError>{};
		if (flag == "--server") { res = opt(d.server, parse_server, "a.b.c.d:port or localhost:port"); }
		else if (flag == "--api") { res = eopt(h::api_names, d.api, "'chat' or 'responses'"); }
		else if (flag == "--mode") { res = eopt(h::mode_names, d.mode, "prefill, prefix-cache, decode, or repeat-check"); }
		else if (flag == "--preset") { res = eopt(h::preset_names, d.preset, "supported protocol preset"); }
		else if (flag == "--workload") { res = eopt(h::workload_cli_names, d.workload, "plain, prose, code, wide64, grammar-json, or grammar-tool"); }
		else if (flag == "--model") { res = opt(d.model, cli::parse_non_empty_string, "non-empty model id"); }
		else if (flag == "--effort") { res = opt(d.effort, h::parse_effort, "off, low, high, or xhigh"); }
		else if (flag == "--concurrency") { res = opt(d.concurrency, bounded_csv(1, h::max_concurrency), std::format("csv in [1, {}]", h::max_concurrency)); }
		else if (flag == "--prompt-tokens") { res = opt(d.prompt_tokens, bounded_csv(1, max_pos), std::format("csv in [1, {}]", max_pos)); }
		else if (flag == "--context-tokens") { res = opt(d.context_tokens, bounded_uint<std::size_t>(1, max_pos), std::format("integer in [1, {}]", max_pos)); }
		else if (flag == "--turns") { res = opt(d.turns, bounded_uint<std::size_t>(1, h::max_prefix_turns), std::format("integer in [1, {}]", h::max_prefix_turns)); }
		else if (flag == "--max-tokens") { res = opt(d.max_tokens, bounded_uint<std::uint32_t>(1, max_pos), std::format("integer in [1, {}]", max_pos)); }
		else if (flag == "--runs") { res = opt(d.runs, bounded_uint<std::size_t>(1, h::max_sweep_points), std::format("integer in [1, {}]", h::max_sweep_points)); }
		else if (flag == "--repeats") { res = opt(d.repeats, bounded_uint<std::size_t>(2, h::max_repeats), std::format("integer in [2, {}]", h::max_repeats)); }
		else if (flag == "--timeout-ms") { res = opt(d.timeout, parse_timeout_ms, "positive integer milliseconds"); }
		else if (flag == "--temperature") { res = opt(d.temperature, parse_nonneg_double, "finite number >= 0.0"); }
		else if (flag == "--seed") { res = opt(d.seed, cli::parse_int<std::int64_t>, "64-bit integer"); }
		else if (flag == "--prompt-file") { res = opt(d.prompt_file, cli::parse_non_empty_path, "file path"); }
		else if (flag == "--out") { res = opt(d.output_path, cli::parse_non_empty_path, "file path"); }
		else { return fail(std::format("unknown argument '{}'", flag)); }
		if (!res) { return res.error(); }
	}

	if (d.preset) { apply_preset_defaults(*d.preset, d); }
	if (!d.server) { return fail("missing required --server <ip:port|localhost:port>"); }
	if (!d.mode) { return fail("missing required --mode <prefill|prefix-cache|decode|repeat-check> or --preset"); }
	if (!d.max_tokens) { return fail("missing required --max-tokens <n> (or specify a --preset)"); }
	if (!d.timeout) { return fail("missing required --timeout-ms <ms> (or specify a --preset)"); }
	auto const server = d.server.value();
	auto const mode = d.mode.value();
	auto const max_tokens = d.max_tokens.value();
	auto const timeout = d.timeout.value();
	if ((mode == h::Mode::Prefill || mode == h::Mode::PrefixCache) && d.workload && *d.workload != h::WorkloadKind::Plain) {
		return fail("prefill and prefix-cache use fixed plain prompts");
	}

	auto const fits = [max_tokens](std::size_t n) { return n > 0 && n <= max_pos - max_tokens; };
	if ((d.prompt_tokens && !std::ranges::all_of(*d.prompt_tokens, fits)) || (d.context_tokens && !fits(*d.context_tokens))) {
		return fail("prompt plus --max-tokens exceeds the model context");
	}
	auto custom_prompt = std::optional<std::string>{};
	if (d.prompt_file) {
		if (mode != h::Mode::Decode) { return fail("--prompt-file requires decode mode"); }
		auto const& pf = *d.prompt_file;
		auto loaded = cli::read_text_file(pf);
		if (!loaded) { return loaded.error(); }
		if (!core::utf8::valid(*loaded)) { return fail(std::format("--prompt-file '{}' is not valid UTF-8", pf.string())); }
		custom_prompt = std::move(*loaded);
		d.workload = h::WorkloadKind::CustomPrompt;
	}

	auto const temp = d.temperature.value_or(0.0);
	if (mode == h::Mode::Prefill && (!d.prompt_tokens || !d.runs)) {
		return fail("mode 'prefill' requires --prompt-tokens <csv> and --runs <n> (or --preset plan-m5-prefill)");
	}
	if (mode == h::Mode::PrefixCache && (!d.context_tokens || !d.turns)) {
		return fail("mode 'prefix-cache' requires --context-tokens <n> and --turns <n> (or --preset plan-m5-prefix-cache)");
	}
	if (mode == h::Mode::Decode && (!d.workload || !d.concurrency || !d.runs)) {
		return fail("mode 'decode' requires --workload (or --prompt-file), --concurrency <csv>, and --runs <n> (or a --preset)");
	}
	if (mode == h::Mode::RepeatCheck) {
		if (temp != 0.0) { return fail("mode 'repeat-check' requires --temperature 0.0 for deterministic verification"); }
		if (!d.prompt_tokens || !d.repeats) {
			return fail("mode 'repeat-check' requires --prompt-tokens <csv> and --repeats <n> (or --preset plan-m5-repeat-check)");
		}
	}

	return h::BenchConfig{
	    .server = server, .api = d.api.value_or(h::ApiEndpoint::ChatCompletions), .mode = mode, .preset = d.preset,
	    .workload = d.workload.value_or(h::WorkloadKind::Plain), .model = std::move(d.model).value_or(std::string{h::model_id}),
	    .effort = d.effort.value_or(h::EffortKind::Off), .status_probe = d.status_probe, .temperature = temp,
	    .seed = d.seed.value_or(0), .max_tokens = max_tokens, .runs = d.runs.value_or(1), .timeout = timeout,
	    .concurrency = std::move(d.concurrency).value_or(std::vector<std::size_t>{1}),
	    .prompt_tokens = std::move(d.prompt_tokens).value_or(std::vector<std::size_t>{}),
	    .context_tokens = d.context_tokens.value_or(0), .turns = d.turns.value_or(0), .repeats = d.repeats.value_or(0),
	    .custom_prompt = std::move(custom_prompt), .output_path = std::move(d.output_path),
	};
}

[[nodiscard]] auto write_ledger_file(std::filesystem::path const& path, std::string_view text) -> core::Result<void, cli::CliError> {
	auto const parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."};
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(parent, ec);
	if (ec) { return std::unexpected(cli::CliError{.message = std::format("failed creating '{}': {}", parent.string(), ec.message())}); }
	// A concurrent benchmark may win the same timestamp. Installing the whole file is exclusive.
	return engine::file_write::Output::create(path, text.size())
	    .and_then([&](auto out) {
		    return out.write(0, std::as_bytes(std::span{text})).and_then([&] { return std::move(out).install(); });
	    })
	    .transform_error([&](auto e) {
		    return cli::CliError{.message = std::format("cannot install '{}': {}", path.string(), engine::file_write::describe(e.failure))};
	    });
}

}

auto main(int argc, char** argv) -> int {
	auto const args = cli::args_from(std::span{argv, argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0}});
	auto const parsed = parse_cli(args);
	if (std::holds_alternative<cli::HelpRequested>(parsed)) { std::print("{}", format_help()); return 0; }
	if (auto const err = core::alternative<cli::CliError>(parsed)) {
		std::println("ERROR: {}\nRun `hadal-bench --help` for usage.", err->message);
		return 2;
	}
	auto const& config = std::get<h::BenchConfig>(parsed);
	auto const result = h::run_benchmark(config);
	if (!result) { std::println("FAIL: {}", result.error().message); return 1; }

	auto const& ledger = *result;
	auto const ledger_path = config.output_path.value_or(std::filesystem::path{"out"} / "bench" / (ledger.timestamp_utc + ".json"));
	if (auto const written = write_ledger_file(ledger_path, h::encode_ledger(ledger) + "\n"); !written) {
		std::println("FAIL: {}", written.error().message);
		return 1;
	}
	std::print("{}", h::format_summary_table(ledger));
	std::println("Ledger written: {}", ledger_path.string());

	if (ledger.outcome == h::Outcome::Failed) {
		for (auto const& rec : ledger.records) {
			if (rec.outcome == h::Outcome::Failed && rec.repeat_detail) {
				auto const& d = *rec.repeat_detail;
				auto const where = d.first_mismatch_byte ? std::format("byte {}", *d.first_mismatch_byte) : "reasoning, tool arguments, finish reason or token counts";
				std::println("FAIL: '{}' diverged at repeat {} in {} (baseline_toks={}, observed_toks={})", rec.label,
				             d.first_mismatch_run.value(), where, d.baseline_output_tokens, d.observed_output_tokens);
			} else if (rec.outcome == h::Outcome::Failed) {
				std::println("FAIL: case '{}' failed verification gate", rec.label);
			}
		}
		return 1;
	}
	return 0;
}
