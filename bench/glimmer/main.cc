// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.glimmer;
import engine.json;
import engine.net;

namespace {

namespace cli = engine::cli;
namespace core = engine::core;
namespace g = engine::glimmer;
namespace j = engine::json;
namespace net = engine::net;

[[nodiscard]] auto help_text() -> std::string_view {
	return "glimmer-bench — Muse Glimmer 1.5 30B TP2 Memory Worksheet & Matched Text Evaluation Runner\n"
	       "Usage:\n"
	       "  glimmer-bench worksheet [--embed device-tp2|host-pinned] [--drafter tp2|replicated|excluded]\n"
	       "                          [--vision excluded|included] [--driver-reserve-mib <n>] [--extra-scratch-mib <n>] [--out <json>]\n"
	       "  glimmer-bench eval --corpus <corpus.json> (--live --server <ip:port> --backend hadal-qwen4|muse-glimmer\n"
	       "                     --model <id> --runtime <id> [--effort <lvl>] [--trials <n>] [--timeout-ms <ms>]\n"
	       "                     [--long-context-blocks <n>] [--memory-file <json>] [--skip-model-probe] |\n"
	       "                     --replay <file.json> [--allow-fixtures]) [--out <json>]\n";
}

[[nodiscard]] auto write_opt(std::optional<std::filesystem::path> const& out, std::string_view text) -> int {
	if (!out) { return 0; }
	auto ec = std::error_code{};
	if (out->has_parent_path()) { std::ignore = std::filesystem::create_directories(out->parent_path(), ec); }
	if (auto const res = cli::write_text_file(*out, std::string{text} + "\n"); !res) {
		std::println("ERROR: {}", res.error().message);
		return 1;
	}
	return 0;
}

[[nodiscard]] auto run_worksheet_cmd(cli::ArgCursor& cur) -> int {
	auto emb = std::optional<g::EmbedPlacement>{};
	auto dr = std::optional<g::DrafterMode>{};
	auto vis = std::optional<g::VisionMode>{};
	auto drv = std::optional<std::uint64_t>{}, ext = std::optional<std::uint64_t>{};
	auto out = std::optional<std::filesystem::path>{};
	constexpr auto over = cli::RepeatPolicy::Overwrite;
	while (!cur.done()) {
		auto const flag = cur.next();
		if (cli::is_help_flag(flag)) { std::print("{}", help_text()); return 0; }
		auto res = core::Result<void, cli::CliError>{};
		if (flag == "--embed") { res = cli::parse_enum_flag(cur, flag, g::embed_names, emb, over, "device-tp2|host-pinned"); }
		else if (flag == "--drafter") { res = cli::parse_enum_flag(cur, flag, g::drafter_names, dr, over, "tp2|replicated|excluded"); }
		else if (flag == "--vision") { res = cli::parse_enum_flag(cur, flag, g::vision_names, vis, over, "excluded|included"); }
		else if (flag == "--driver-reserve-mib") { res = cli::parse_flag_value(cur, flag, drv, over, cli::parse_uint<std::uint64_t>, "uint64 MiB"); }
		else if (flag == "--extra-scratch-mib") { res = cli::parse_flag_value(cur, flag, ext, over, cli::parse_uint<std::uint64_t>, "uint64 MiB"); }
		else if (flag == "--out") { res = cli::parse_flag_value(cur, flag, out, over, cli::parse_non_empty_path, "path"); }
		else { std::println("ERROR: unknown flag '{}'", flag); return 2; }
		if (!res) { std::println("ERROR: {}", res.error().message); return 2; }
	}
	auto opt = g::WorksheetOptions{};
	if (emb) { opt.embed = *emb; }
	if (dr) { opt.drafter = *dr; }
	if (vis) { opt.vision = *vis; }
	if (drv) { opt.driver_reserve_bytes = *drv * g::mib; }
	if (ext) { opt.extra_measured_scratch_bytes = *ext * g::mib; }
	auto const w = g::build_worksheet(opt);
	std::print("{}", g::format_worksheet_table(w));
	return write_opt(out, g::encode_worksheet_json(w));
}

[[nodiscard]] auto load_memory_file(std::filesystem::path const& path) -> g::EvalResult<g::MeasuredMemory> {
	auto const raw = cli::read_text_file(path);
	if (!raw) { return std::unexpected(g::EvalError{.fault = g::EvalFault::InvalidReplay, .message = raw.error().message}); }
	auto reader = g::EvalReader::make();
	if (!reader) { return std::unexpected(g::EvalError{.fault = g::EvalFault::NoMemory, .message = "JSON reader allocation failed"}); }
	auto const doc = j::parse_dom(*reader, *raw, j::RawNumber{});
	auto const obj = doc ? core::alternative<j::DomObject>(doc->held) : std::nullopt;
	if (!obj) { return std::unexpected(g::EvalError{.fault = g::EvalFault::InvalidReplay, .message = "memory file must be a JSON object"}); }
	return g::parse_measured_memory(*obj);
}

[[nodiscard]] auto run_eval_cmd(cli::ArgCursor& cur) -> int {
	auto corpus_path = std::optional<std::filesystem::path>{}, replay_path = std::optional<std::filesystem::path>{};
	auto mem_path = std::optional<std::filesystem::path>{}, out = std::optional<std::filesystem::path>{};
	auto server = std::optional<net::Endpoint>{};
	auto backend = std::optional<g::BackendKind>{};
	auto model = std::optional<std::string>{}, runtime = std::optional<std::string>{}, effort = std::optional<std::string>{};
	auto trials = std::optional<std::size_t>{}, lc_blocks = std::optional<std::size_t>{};
	auto timeout_ms = std::optional<std::uint64_t>{};
	auto live = g::SourceMode::OfflineReplay;
	auto policy = g::ReplayPolicy::RequireRealRun;
	auto probe = g::ModelProbe::Verify;
	constexpr auto over = cli::RepeatPolicy::Overwrite;
	auto const parse_srv = [](std::string_view s) -> std::optional<net::Endpoint> {
		auto const ep = cli::parse_endpoint(s);
		return ep && ep->path.empty() ? std::optional{ep->endpoint()} : std::nullopt;
	};
	while (!cur.done()) {
		auto const flag = cur.next();
		if (cli::is_help_flag(flag)) { std::print("{}", help_text()); return 0; }
		if (flag == "--live") { live = g::SourceMode::Live; continue; }
		if (flag == "--allow-fixtures") { policy = g::ReplayPolicy::AllowFixtures; continue; }
		if (flag == "--skip-model-probe") { probe = g::ModelProbe::Skip; continue; }
		auto res = core::Result<void, cli::CliError>{};
		if (flag == "--corpus") { res = cli::parse_flag_value(cur, flag, corpus_path, over, cli::parse_non_empty_path, "path"); }
		else if (flag == "--replay") { res = cli::parse_flag_value(cur, flag, replay_path, over, cli::parse_non_empty_path, "path"); }
		else if (flag == "--memory-file") { res = cli::parse_flag_value(cur, flag, mem_path, over, cli::parse_non_empty_path, "path"); }
		else if (flag == "--server") { res = cli::parse_flag_value(cur, flag, server, over, parse_srv, "ip:port"); }
		else if (flag == "--backend") { res = cli::parse_enum_flag(cur, flag, g::backend_names, backend, over, "hadal-qwen4|muse-glimmer"); }
		else if (flag == "--model") { res = cli::parse_flag_value(cur, flag, model, over, cli::parse_non_empty_string, "model id"); }
		else if (flag == "--runtime") { res = cli::parse_flag_value(cur, flag, runtime, over, cli::parse_non_empty_string, "runtime id"); }
		else if (flag == "--effort") { res = cli::parse_flag_value(cur, flag, effort, over, cli::parse_non_empty_string, "effort"); }
		else if (flag == "--trials") { res = cli::parse_flag_value(cur, flag, trials, over, cli::parse_uint<std::size_t>, "count"); }
		else if (flag == "--timeout-ms") { res = cli::parse_flag_value(cur, flag, timeout_ms, over, cli::parse_uint<std::uint64_t>, "ms"); }
		else if (flag == "--long-context-blocks") { res = cli::parse_flag_value(cur, flag, lc_blocks, over, cli::parse_uint<std::size_t>, "blocks"); }
		else if (flag == "--out") { res = cli::parse_flag_value(cur, flag, out, over, cli::parse_non_empty_path, "path"); }
		else { std::println("ERROR: unknown flag '{}'", flag); return 2; }
		if (!res) { std::println("ERROR: {}", res.error().message); return 2; }
	}
	if (!corpus_path) { std::println("ERROR: missing required --corpus <path>"); return 2; }
	auto const raw_corpus = cli::read_text_file(*corpus_path);
	if (!raw_corpus) { std::println("ERROR: {}", raw_corpus.error().message); return 1; }
	auto const corpus = g::parse_corpus(*raw_corpus);
	if (!corpus) { std::println("ERROR: {}", corpus.error().message); return 1; }
	auto report = g::EvalResult<g::EvalReport>{};
	if (live == g::SourceMode::Live) {
		if (!server || !backend || !model || !runtime) { std::println("ERROR: --live requires --server, --backend, --model, --runtime"); return 2; }
		auto mem = std::optional<g::MeasuredMemory>{};
		if (mem_path) {
			auto loaded = load_memory_file(*mem_path);
			if (!loaded) { std::println("ERROR: {}", loaded.error().message); return 1; }
			mem = std::move(*loaded);
		}
		auto const def_eff = *backend == g::BackendKind::HadalQwen4 ? std::string{"off"} : std::string{"low"};
		auto const spec = g::RunSpec{
		    .backend = *backend, .runtime_id = *runtime, .model_id = *model, .reasoning_effort = effort.value_or(def_eff),
		    .temperature = 0.0, .seed = 0, .trials_per_task = trials.value_or(1),
		    .timeout = std::chrono::milliseconds{core::narrow<std::int64_t>(timeout_ms.value_or(120'000))},
		    .model_probe = probe, .long_context_blocks_override = lc_blocks, .measured_memory = std::move(mem),
		};
		report = g::run_live_eval(*server, spec, *corpus);
	} else {
		if (!replay_path) { std::println("ERROR: specify --live or --replay <file.json>"); return 2; }
		auto const raw_rep = cli::read_text_file(*replay_path);
		if (!raw_rep) { std::println("ERROR: {}", raw_rep.error().message); return 1; }
		report = g::run_offline_replay(*raw_rep, *corpus, policy);
	}
	if (!report) { std::println("ERROR: {}", report.error().message); return 1; }
	std::print("{}", g::format_report_table(*report));
	return write_opt(out, g::encode_report_json(*report));
}

}

auto main(int argc, char** argv) -> int {
	auto const args = cli::args_from(std::span{argv, argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0}});
	if (args.empty() || cli::is_help_flag(args.front())) { std::print("{}", help_text()); return 0; }
	auto cur = cli::ArgCursor{args};
	auto const cmd = cur.next();
	if (cmd == "worksheet") { return run_worksheet_cmd(cur); }
	if (cmd == "eval") { return run_eval_cmd(cur); }
	std::println("ERROR: unknown subcommand '{}'", cmd);
	return 2;
}
