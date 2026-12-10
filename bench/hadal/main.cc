// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.file;
import engine.file_write;
import engine.hadal;
import engine.model;
import engine.net;
import engine.simdjson;

namespace {

namespace h = engine::hadal;
namespace core = engine::core;
namespace net = engine::net;

struct UsageRequested {};

struct CliError {
	std::string message;
};

using CliOutcome = std::variant<UsageRequested, CliError, h::BenchConfig>;

[[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "hadal-bench — Qwen4-35B-A3B C++26 HTTP/SSE Verification & Load Benchmark Client\n"
	    "\n"
	    "Usage:\n"
	    "  hadal-bench --server <ip:port|localhost:port> --preset <preset> [overrides...]\n"
	    "  hadal-bench --server <ip:port|localhost:port> --mode <mode> [required mode flags...]\n"
	    "\n"
	    "Required:\n"
	    "  --server <addr:port>       Target server IPv4:port or localhost:port.\n"
	    "  --mode <mode>              One of: prefill, prefix-cache, decode, repeat-check.\n"
	    "                             (May be omitted when --preset selects the mode.)\n"
	    "\n"
	    "Named Protocol Presets (--preset):\n"
	    "  plan-m5-prefill            Cold prefill ladder: 1024,10240,65536,131072,524288,1048576 toks (PLAN.md).\n"
	    "  plan-m5-decode             Concurrency ladder c=1,2,4,16,64 on code workload, T=0 (PLAN.md).\n"
	    "  plan-m5-prefix-cache       Warm multi-turn coding-agent TTFT at 65536 base ctx, 5 warm turns (PLAN.md).\n"
	    "  plan-m5-repeat-check       Deterministic T=0 replay across 24,1024,16384,131072,1048576 toks (PLAN.md).\n"
	    "  lmx-c1                     LMX C1 single-stream code decode, c=1, T=0.\n"
	    "  lmx-r1                     LMX R1 single-stream reasoning/prose decode, c=1, effort=high, T=0.\n"
	    "  lmx-c4                     LMX C4 four-stream concurrent code decode, c=4, T=0.\n"
	    "  humaneval-plus             HumanEval+ single-stream code decode, c=1, T=0.\n"
	    "\n"
	    "Options:\n"
	    "  --api <chat|responses>     Endpoint: chat (/v1/chat/completions, default) or responses (/v1/responses).\n"
	    "  --model <name>             Model id sent in request JSON (default: {}).\n"
	    "  --workload <kind>          plain | prose | code | wide64 | grammar-json | grammar-tool.\n"
	    "  --prompt-file <path>       Load a custom UTF-8 prompt file (overrides --workload).\n"
	    "  --concurrency <csv>        Comma-separated concurrency counts in [1, {}] (decode mode).\n"
	    "  --prompt-tokens <csv>      Comma-separated prompt lengths in [1, {}] (prefill / repeat-check).\n"
	    "  --context-tokens <n>       Base repository context tokens in [1, {}] (prefix-cache).\n"
	    "  --turns <n>                Warm follow-up turns in [1, {}] (prefix-cache).\n"
	    "  --max-tokens <n>           Output token cap per request in [1, {}].\n"
	    "  --runs <n>                 Measured runs per point in [1, {}] (decode / prefill).\n"
	    "  --repeats <n>              Identical T=0 replays per length in [2, {}] (repeat-check).\n"
	    "  --timeout-ms <ms>          Per-stream inactivity timeout in milliseconds (> 0).\n"
	    "  --temperature <float>      Sampling temperature >= 0.0 (default: 0.0; must be 0.0 for repeat-check).\n"
	    "  --seed <int64>             Fixed RNG seed sent in requests (default: 0).\n"
	    "  --effort <level>           off | low | medium | high | xhigh (default: off; high for lmx-r1).\n"
	    "  --no-status                Skip GET /status counter probing (for external OpenAI-compatible servers).\n"
	    "  --out <path>               JSON ledger output path (default: out/bench/<UTC-stamp>.json).\n"
	    "  -h, --help                 Show this help and exit 0.\n",
	    h::default_model_id, h::max_concurrency, engine::model::max_positions, engine::model::max_positions, h::max_prefix_turns,
	    engine::model::max_positions, h::max_sweep_points, h::max_repeats);
}

template<std::unsigned_integral T>
[[nodiscard]] auto parse_uint(std::string_view text) -> std::optional<T> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = T{0};
	auto const res = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(text.end())) {
		return std::nullopt;
	}
	return value;
}

[[nodiscard]] auto parse_int64(std::string_view text) -> std::optional<std::int64_t> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = std::int64_t{0};
	auto const res = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(text.end())) {
		return std::nullopt;
	}
	return value;
}

[[nodiscard]] auto parse_double(std::string_view text) -> std::optional<double> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto value = 0.0;
	auto const res = std::from_chars(text.data(), std::to_address(text.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(text.end()) || !std::isfinite(value)) {
		return std::nullopt;
	}
	return value;
}

[[nodiscard]] auto parse_endpoint(std::string_view text) -> std::optional<net::Endpoint> {
	auto const colon = text.rfind(':');
	if (colon == std::string_view::npos) {
		return std::nullopt;
	}
	auto const host = text.substr(0, colon);
	auto const port = parse_uint<std::uint16_t>(text.substr(colon + 1));
	if (!port || *port == 0) {
		return std::nullopt;
	}
	if (host == "localhost") {
		return net::Endpoint{.address = net::loopback, .port = *port};
	}
	auto addr = net::Address{};
	auto idx = std::size_t{0};
	for (auto const part : std::views::split(host, '.')) {
		auto const octet = parse_uint<std::uint8_t>(std::string_view{part.begin(), part.end()});
		if (!octet || idx == addr.size()) {
			return std::nullopt;
		}
		addr.at(idx) = *octet;
		++idx;
	}
	if (idx != addr.size()) {
		return std::nullopt;
	}
	return net::Endpoint{.address = addr, .port = *port};
}

[[nodiscard]] auto parse_size_csv(std::string_view text, std::size_t min_val, std::size_t max_val)
    -> std::optional<std::vector<std::size_t>> {
	if (text.empty()) {
		return std::nullopt;
	}
	auto out = std::vector<std::size_t>{};
	for (auto const part : std::views::split(text, ',')) {
		auto const parsed = parse_uint<std::size_t>(std::string_view{part.begin(), part.end()});
		if (!parsed || *parsed < min_val || *parsed > max_val || out.size() >= h::max_sweep_points) {
			return std::nullopt;
		}
		out.push_back(*parsed);
	}
	return out.empty() ? std::nullopt : std::optional<std::vector<std::size_t>>{std::move(out)};
}

[[nodiscard]] auto parse_mode(std::string_view text) -> std::optional<h::Mode> {
	if (text == "prefill") {
		return h::Mode::Prefill;
	}
	if (text == "prefix-cache") {
		return h::Mode::PrefixCache;
	}
	if (text == "decode") {
		return h::Mode::Decode;
	}
	if (text == "repeat-check") {
		return h::Mode::RepeatCheck;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_api(std::string_view text) -> std::optional<h::ApiEndpoint> {
	if (text == "chat") {
		return h::ApiEndpoint::ChatCompletions;
	}
	if (text == "responses") {
		return h::ApiEndpoint::Responses;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_workload(std::string_view text) -> std::optional<h::WorkloadKind> {
	if (text == "plain") {
		return h::WorkloadKind::Plain;
	}
	if (text == "prose") {
		return h::WorkloadKind::Prose;
	}
	if (text == "code") {
		return h::WorkloadKind::Code;
	}
	if (text == "wide64") {
		return h::WorkloadKind::Wide64;
	}
	if (text == "grammar-json") {
		return h::WorkloadKind::GrammarJson;
	}
	if (text == "grammar-tool") {
		return h::WorkloadKind::GrammarTool;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_preset(std::string_view text) -> std::optional<h::PresetKind> {
	if (text == "plan-m5-prefill") {
		return h::PresetKind::PlanM5Prefill;
	}
	if (text == "plan-m5-decode") {
		return h::PresetKind::PlanM5Decode;
	}
	if (text == "plan-m5-prefix-cache") {
		return h::PresetKind::PlanM5PrefixCache;
	}
	if (text == "plan-m5-repeat-check") {
		return h::PresetKind::PlanM5RepeatCheck;
	}
	if (text == "lmx-c1") {
		return h::PresetKind::LmxC1;
	}
	if (text == "lmx-r1") {
		return h::PresetKind::LmxR1;
	}
	if (text == "lmx-c4") {
		return h::PresetKind::LmxC4;
	}
	if (text == "humaneval-plus") {
		return h::PresetKind::HumanEvalPlus;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_effort(std::string_view text) -> std::optional<h::EffortKind> {
	if (text == "off" || text == "none") {
		return h::EffortKind::Off;
	}
	if (text == "low") {
		return h::EffortKind::Low;
	}
	if (text == "medium") {
		return h::EffortKind::Medium;
	}
	if (text == "high") {
		return h::EffortKind::High;
	}
	if (text == "xhigh") {
		return h::EffortKind::XHigh;
	}
	return std::nullopt;
}

struct DraftCli {
	std::optional<net::Endpoint> server;
	h::ApiEndpoint api = h::ApiEndpoint::ChatCompletions;
	std::optional<h::Mode> mode;
	std::optional<h::PresetKind> preset;
	std::optional<h::WorkloadKind> workload;
	std::string model = std::string{h::default_model_id};
	std::optional<h::EffortKind> effort;
	h::StatusProbe status_probe = h::StatusProbe::Enabled;
	double temperature = 0.0;
	std::int64_t seed = 0;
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

auto apply_preset_defaults(h::PresetKind preset, DraftCli& draft) -> void {
	auto const set_default = []<class T>(std::optional<T>& slot, T value) {
		if (!slot) {
			slot = std::move(value);
		}
	};
	set_default(draft.timeout, h::provisional_timeout);
	switch (preset) {
	case h::PresetKind::PlanM5Prefill:
		set_default(draft.mode, h::Mode::Prefill);
		set_default(draft.workload, h::WorkloadKind::Plain);
		set_default(draft.effort, h::EffortKind::Off);
		set_default(draft.max_tokens, h::provisional_prefill_output_tokens);
		set_default(draft.runs, std::size_t{1});
		set_default(draft.prompt_tokens,
		            std::vector<std::size_t>{h::published_prefill_lengths.begin(), h::published_prefill_lengths.end()});
		return;
	case h::PresetKind::PlanM5Decode:
		set_default(draft.mode, h::Mode::Decode);
		set_default(draft.workload, h::WorkloadKind::Code);
		set_default(draft.effort, h::EffortKind::Off);
		set_default(draft.max_tokens, h::provisional_decode_tokens);
		set_default(draft.runs, h::provisional_decode_runs);
		set_default(draft.concurrency,
		            std::vector<std::size_t>{h::published_concurrency_levels.begin(), h::published_concurrency_levels.end()});
		return;
	case h::PresetKind::PlanM5PrefixCache:
		set_default(draft.mode, h::Mode::PrefixCache);
		set_default(draft.workload, h::WorkloadKind::Code);
		set_default(draft.effort, h::EffortKind::Off);
		set_default(draft.context_tokens, h::provisional_prefix_context_tokens);
		set_default(draft.turns, h::provisional_prefix_turns);
		set_default(draft.max_tokens, h::provisional_prefix_output_tokens);
		set_default(draft.runs, std::size_t{1});
		return;
	case h::PresetKind::PlanM5RepeatCheck:
		set_default(draft.mode, h::Mode::RepeatCheck);
		set_default(draft.workload, h::WorkloadKind::Plain);
		set_default(draft.effort, h::EffortKind::Off);
		set_default(draft.max_tokens, h::provisional_repeat_output_tokens);
		set_default(draft.repeats, h::provisional_repeat_count);
		set_default(draft.prompt_tokens,
		            std::vector<std::size_t>{h::published_repeat_lengths.begin(), h::published_repeat_lengths.end()});
		return;
	case h::PresetKind::LmxC1:
		set_default(draft.mode, h::Mode::Decode);
		set_default(draft.workload, h::WorkloadKind::Code);
		set_default(draft.effort, h::EffortKind::Off);
		set_default(draft.max_tokens, h::provisional_decode_tokens);
		set_default(draft.runs, h::provisional_decode_runs);
		set_default(draft.concurrency, std::vector<std::size_t>{1});
		return;
	case h::PresetKind::LmxR1:
		set_default(draft.mode, h::Mode::Decode);
		set_default(draft.workload, h::WorkloadKind::Prose);
		set_default(draft.effort, h::EffortKind::High);
		set_default(draft.max_tokens, h::provisional_decode_tokens);
		set_default(draft.runs, h::provisional_decode_runs);
		set_default(draft.concurrency, std::vector<std::size_t>{1});
		return;
	case h::PresetKind::LmxC4:
		set_default(draft.mode, h::Mode::Decode);
		set_default(draft.workload, h::WorkloadKind::Code);
		set_default(draft.effort, h::EffortKind::Off);
		set_default(draft.max_tokens, h::provisional_decode_tokens);
		set_default(draft.runs, h::provisional_decode_runs);
		set_default(draft.concurrency, std::vector<std::size_t>{4});
		return;
	case h::PresetKind::HumanEvalPlus:
		set_default(draft.mode, h::Mode::Decode);
		set_default(draft.workload, h::WorkloadKind::Code);
		set_default(draft.effort, h::EffortKind::Off);
		set_default(draft.max_tokens, h::provisional_decode_tokens);
		set_default(draft.runs, h::provisional_decode_runs);
		set_default(draft.concurrency, std::vector<std::size_t>{1});
		return;
	}
	std::unreachable();
}

[[nodiscard]] auto load_prompt_file(std::filesystem::path const& path) -> std::expected<std::string, std::string> {
	auto const mapped = engine::file::Mapping::open(path);
	if (!mapped) {
		return std::unexpected(std::format("cannot open --prompt-file '{}': {}", path.string(), engine::file::describe(mapped.error())));
	}
	auto const bytes = mapped->bytes();
	auto text = std::string{};
	text.reserve(bytes.size());
	for (auto const b : bytes) {
		text.push_back(std::bit_cast<char>(b));
	}
	if (!engine::simdjson::valid_utf8(text)) {
		return std::unexpected(std::format("--prompt-file '{}' is not valid UTF-8", path.string()));
	}
	return text;
}

[[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> CliOutcome {
	if (args.empty()) {
		return UsageRequested{};
	}
	auto draft = DraftCli{};
	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return UsageRequested{};
		}
		if (flag == "--no-status") {
			draft.status_probe = h::StatusProbe::Disabled;
			continue;
		}
		auto const take_value = [&](std::string_view name) -> std::optional<std::string_view> {
			if (idx + 1 >= args.size()) {
				return std::nullopt;
			}
			++idx;
			std::ignore = name;
			return args[idx];
		};

		if (flag == "--server") {
			auto const val = take_value(flag);
			auto const ep = val ? parse_endpoint(*val) : std::nullopt;
			if (!ep) {
				return CliError{.message = "invalid or missing --server (expected a.b.c.d:port or localhost:port)"};
			}
			draft.server = *ep;
		} else if (flag == "--api") {
			auto const val = take_value(flag);
			auto const api = val ? parse_api(*val) : std::nullopt;
			if (!api) {
				return CliError{.message = "invalid --api (expected 'chat' or 'responses')"};
			}
			draft.api = *api;
		} else if (flag == "--mode") {
			auto const val = take_value(flag);
			auto const mode = val ? parse_mode(*val) : std::nullopt;
			if (!mode) {
				return CliError{.message = "invalid --mode (expected prefill, prefix-cache, decode, or repeat-check)"};
			}
			draft.mode = *mode;
		} else if (flag == "--preset") {
			auto const val = take_value(flag);
			auto const preset = val ? parse_preset(*val) : std::nullopt;
			if (!preset) {
				return CliError{.message = "unknown --preset (run with --help to list supported protocol presets)"};
			}
			draft.preset = *preset;
		} else if (flag == "--workload") {
			auto const val = take_value(flag);
			auto const wl = val ? parse_workload(*val) : std::nullopt;
			if (!wl) {
				return CliError{.message = "invalid --workload (expected plain, prose, code, wide64, grammar-json, or grammar-tool)"};
			}
			draft.workload = *wl;
		} else if (flag == "--model") {
			auto const val = take_value(flag);
			if (!val || val->empty()) {
				return CliError{.message = "--model requires a non-empty value"};
			}
			draft.model = std::string{*val};
		} else if (flag == "--effort") {
			auto const val = take_value(flag);
			auto const eff = val ? parse_effort(*val) : std::nullopt;
			if (!eff) {
				return CliError{.message = "invalid --effort (expected off, low, medium, high, or xhigh)"};
			}
			draft.effort = *eff;
		} else if (flag == "--concurrency") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_size_csv(*val, 1, h::max_concurrency) : std::nullopt;
			if (!parsed) {
				return CliError{
				    .message = std::format("invalid --concurrency (expected comma-separated integers in [1, {}])", h::max_concurrency)};
			}
			draft.concurrency = *parsed;
		} else if (flag == "--prompt-tokens") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_size_csv(*val, 1, engine::model::max_positions) : std::nullopt;
			if (!parsed) {
				return CliError{.message = std::format("invalid --prompt-tokens (expected comma-separated integers in [1, {}])",
				                                       engine::model::max_positions)};
			}
			draft.prompt_tokens = *parsed;
		} else if (flag == "--context-tokens") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_uint<std::size_t>(*val) : std::nullopt;
			if (!parsed || *parsed == 0 || *parsed > engine::model::max_positions) {
				return CliError{
				    .message = std::format("invalid --context-tokens (expected integer in [1, {}])", engine::model::max_positions)};
			}
			draft.context_tokens = *parsed;
		} else if (flag == "--turns") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_uint<std::size_t>(*val) : std::nullopt;
			if (!parsed || *parsed == 0 || *parsed > h::max_prefix_turns) {
				return CliError{.message = std::format("invalid --turns (expected integer in [1, {}])", h::max_prefix_turns)};
			}
			draft.turns = *parsed;
		} else if (flag == "--max-tokens") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_uint<std::uint32_t>(*val) : std::nullopt;
			if (!parsed || *parsed == 0 || *parsed > engine::model::max_positions) {
				return CliError{.message = std::format("invalid --max-tokens (expected integer in [1, {}])", engine::model::max_positions)};
			}
			draft.max_tokens = *parsed;
		} else if (flag == "--runs") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_uint<std::size_t>(*val) : std::nullopt;
			if (!parsed || *parsed == 0 || *parsed > h::max_sweep_points) {
				return CliError{.message = std::format("invalid --runs (expected integer in [1, {}])", h::max_sweep_points)};
			}
			draft.runs = *parsed;
		} else if (flag == "--repeats") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_uint<std::size_t>(*val) : std::nullopt;
			if (!parsed || *parsed < 2 || *parsed > h::max_repeats) {
				return CliError{.message = std::format("invalid --repeats (expected integer in [2, {}])", h::max_repeats)};
			}
			draft.repeats = *parsed;
		} else if (flag == "--timeout-ms") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_uint<std::uint64_t>(*val) : std::nullopt;
			auto const narrowed = parsed ? core::try_narrow<std::int64_t>(*parsed) : std::unexpected(core::OutOfRange{});
			if (!parsed || !narrowed || *narrowed <= 0) {
				return CliError{.message = "invalid --timeout-ms (expected positive integer milliseconds)"};
			}
			draft.timeout = std::chrono::milliseconds{*narrowed};
		} else if (flag == "--temperature") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_double(*val) : std::nullopt;
			if (!parsed || *parsed < 0.0) {
				return CliError{.message = "invalid --temperature (expected finite number >= 0.0)"};
			}
			draft.temperature = *parsed;
		} else if (flag == "--seed") {
			auto const val = take_value(flag);
			auto const parsed = val ? parse_int64(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --seed (expected 64-bit integer)"};
			}
			draft.seed = *parsed;
		} else if (flag == "--prompt-file") {
			auto const val = take_value(flag);
			if (!val || val->empty()) {
				return CliError{.message = "--prompt-file requires a path"};
			}
			draft.prompt_file = std::filesystem::path{*val};
		} else if (flag == "--out") {
			auto const val = take_value(flag);
			if (!val || val->empty()) {
				return CliError{.message = "--out requires a file path"};
			}
			draft.output_path = std::filesystem::path{*val};
		} else {
			return CliError{.message = std::format("unknown argument '{}'", flag)};
		}
	}

	if (draft.preset) {
		apply_preset_defaults(*draft.preset, draft);
	}
	if (!draft.server) {
		return CliError{.message = "missing required --server <ip:port|localhost:port>"};
	}
	if (!draft.mode) {
		return CliError{.message = "missing required --mode <prefill|prefix-cache|decode|repeat-check> or --preset"};
	}
	if (!draft.max_tokens) {
		return CliError{.message = "missing required --max-tokens <n> (or specify a --preset)"};
	}
	if (!draft.timeout) {
		return CliError{.message = "missing required --timeout-ms <ms> (or specify a --preset)"};
	}

	auto custom_prompt = std::optional<std::string>{};
	if (draft.prompt_file) {
		auto loaded = load_prompt_file(*draft.prompt_file);
		if (!loaded) {
			return CliError{.message = std::move(loaded.error())};
		}
		custom_prompt = std::move(*loaded);
		draft.workload = h::WorkloadKind::CustomPrompt;
	}

	auto const mode = *draft.mode;
	if (mode == h::Mode::Prefill) {
		if (!draft.prompt_tokens) {
			return CliError{.message = "mode 'prefill' requires --prompt-tokens <csv> (or --preset plan-m5-prefill)"};
		}
		if (!draft.runs) {
			return CliError{.message = "mode 'prefill' requires --runs <n> (or --preset plan-m5-prefill)"};
		}
	} else if (mode == h::Mode::PrefixCache) {
		if (!draft.context_tokens || !draft.turns) {
			return CliError{
			    .message = "mode 'prefix-cache' requires --context-tokens <n> and --turns <n> (or --preset plan-m5-prefix-cache)"};
		}
	} else if (mode == h::Mode::Decode) {
		if (!draft.workload) {
			return CliError{.message = "mode 'decode' requires --workload <kind>, --prompt-file <path>, or a --preset"};
		}
		if (!draft.concurrency) {
			return CliError{.message = "mode 'decode' requires --concurrency <csv> (or a --preset)"};
		}
		if (!draft.runs) {
			return CliError{.message = "mode 'decode' requires --runs <n> (or a --preset)"};
		}
	} else if (mode == h::Mode::RepeatCheck) {
		if (draft.temperature != 0.0) {
			return CliError{.message = "mode 'repeat-check' requires --temperature 0.0 for deterministic verification"};
		}
		if (!draft.prompt_tokens || !draft.repeats) {
			return CliError{
			    .message = "mode 'repeat-check' requires --prompt-tokens <csv> and --repeats <n> (or --preset plan-m5-repeat-check)"};
		}
	}

	return h::BenchConfig{
	    .server = *draft.server,
	    .api = draft.api,
	    .mode = mode,
	    .preset = draft.preset,
	    .workload = draft.workload.value_or(h::WorkloadKind::Plain),
	    .model = std::move(draft.model),
	    .effort = draft.effort.value_or(h::EffortKind::Off),
	    .status_probe = draft.status_probe,
	    .temperature = draft.temperature,
	    .seed = draft.seed,
	    .max_tokens = *draft.max_tokens,
	    .runs = draft.runs.value_or(1),
	    .timeout = *draft.timeout,
	    .concurrency = std::move(draft.concurrency).value_or(std::vector<std::size_t>{1}),
	    .prompt_tokens = std::move(draft.prompt_tokens).value_or(std::vector<std::size_t>{}),
	    .context_tokens = draft.context_tokens.value_or(0),
	    .turns = draft.turns.value_or(0),
	    .repeats = draft.repeats.value_or(0),
	    .custom_prompt = std::move(custom_prompt),
	    .output_path = std::move(draft.output_path),
	};
}

[[nodiscard]] auto write_ledger_file(std::filesystem::path const& path, std::string_view json_text) -> std::optional<std::string> {
	auto const parent = path.has_parent_path() ? path.parent_path() : std::filesystem::path{"."};
	auto ec = std::error_code{};
	std::ignore = std::filesystem::create_directories(parent, ec);
	if (ec) {
		return std::format("failed creating ledger directory '{}': {}", parent.string(), ec.message());
	}
	auto out = engine::file_write::Output::create(path, json_text.size());
	if (!out) {
		return std::format("failed creating ledger file '{}'", path.string());
	}
	auto bytes = std::vector<std::byte>{};
	bytes.reserve(json_text.size());
	for (auto const ch : json_text) {
		bytes.push_back(std::bit_cast<std::byte>(ch));
	}
	if (auto const written = out->write(0, bytes); !written) {
		return std::format("failed writing ledger file '{}'", path.string());
	}
	if (auto const committed = std::move(*out).commit(); !committed) {
		return std::format("failed committing ledger file '{}'", path.string());
	}
	return std::nullopt;
}

}

auto main(int argc, char** argv) -> int {
	auto const arg_count = argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0};
	auto const raw_args = std::span{argv, arg_count};
	auto args = std::vector<std::string_view>{};
	if (arg_count > 1) {
		args.reserve(arg_count - 1);
		std::ranges::transform(raw_args.subspan(1), std::back_inserter(args), [](auto const entry) {
			return entry != nullptr ? std::string_view{entry} : std::string_view{};
		});
	}

	auto const parsed = parse_cli(args);
	if (std::holds_alternative<UsageRequested>(parsed)) {
		std::print("{}", format_help());
		return 0;
	}
	if (auto const err = core::alternative<CliError>(parsed)) {
		std::println("ERROR: {}", err->message);
		std::println("Run `hadal-bench --help` for usage.");
		return 2;
	}

	auto const& config = std::get<h::BenchConfig>(parsed);
	auto const result = h::run_benchmark(config);
	if (!result) {
		std::println("FAIL: {}", result.error().message);
		return 1;
	}

	auto const& ledger = *result;
	auto const ledger_path = config.output_path.value_or(std::filesystem::path{"out"} / "bench" / (ledger.timestamp_utc + ".json"));
	auto const json_text = h::encode_ledger(ledger) + "\n";
	if (auto const write_err = write_ledger_file(ledger_path, json_text)) {
		std::println("FAIL: {}", *write_err);
		return 1;
	}

	std::print("{}", h::format_summary_table(ledger));
	std::println("Ledger written: {}", ledger_path.string());

	if (ledger.outcome == h::Outcome::Failed) {
		for (auto const& rec : ledger.records) {
			if (rec.outcome == h::Outcome::Failed && rec.repeat_detail) {
				auto const& d = *rec.repeat_detail;
				std::println("FAIL: deterministic divergence on '{}' at repeat {} byte {} (baseline_toks={}, observed_toks={})", rec.label,
				             d.first_mismatch_run.value_or(0), d.first_mismatch_byte.value_or(0), d.baseline_output_tokens,
				             d.observed_output_tokens);
			} else if (rec.outcome == h::Outcome::Failed) {
				std::println("FAIL: case '{}' failed verification gate", rec.label);
			}
		}
		return 1;
	}
	return 0;
}
