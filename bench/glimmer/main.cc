// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.file_write;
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
	       "  glimmer-bench eval --corpus <corpus.json> (--live --server <127.0.0.1:port> --backend hadal-qwen4|muse-glimmer\n"
	       "                     --model <id> --runtime <id> --machine <id> [--effort <lvl>] [--trials <n>]\n"
	       "                     [--long-context-blocks <n>] [--max-tokens <n>] [--timeout-ms <ms>] |\n"
	       "                     --replay <file.json> [--allow-fixtures]) [--out <json>]\n"
	       "  glimmer-bench compare --corpus <corpus.json> --hadal <live.json> --muse <live.json>\n"
	       "                        [--hadal-memory <json> --muse-memory <json>] [--out <json>]\n";
}

[[nodiscard]] auto write_opt(std::optional<std::filesystem::path> const& out, std::string_view text) -> int {
	if (!out) { return 0; }
	auto ec = std::error_code{};
	if (out->has_parent_path()) { std::ignore = std::filesystem::create_directories(out->parent_path(), ec); }
	auto const document = std::string{text} + "\n";
	auto const bytes = std::as_bytes(std::span{document});
	// A repeated invocation must preserve both inputs and earlier measurements.
	auto const result = engine::file_write::Output::create(*out, bytes.size()).and_then([&](engine::file_write::Output&& writer) {
		return writer.write(0, bytes).and_then([&] { return std::move(writer).install(); });
	});
	if (!result) {
		std::println("ERROR: cannot install '{}': {}", out->string(), engine::file_write::describe(result.error().failure));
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
	constexpr auto over = cli::RepeatPolicy::Once;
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
	if (drv.value_or(0) > g::card_vram_bytes / g::mib || ext.value_or(0) > g::card_vram_bytes / g::mib) {
		std::println("ERROR: memory reserve exceeds one device");
		return 2;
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

[[nodiscard]] auto read_run(std::filesystem::path const& path, std::optional<std::filesystem::path> const& memory)
    -> core::Result<g::RunFiles, cli::CliError> {
	auto recording = cli::read_text_file(path);
	if (!recording) { return std::unexpected(recording.error()); }
	auto files = g::RunFiles{.recording = std::move(*recording), .memory = std::nullopt};
	if (memory) {
		auto raw = cli::read_text_file(*memory);
		if (!raw) { return std::unexpected(raw.error()); }
		files.memory = std::move(*raw);
	}
	return files;
}

[[nodiscard]] auto run_compare_cmd(cli::ArgCursor& cur) -> int {
	auto corpus_path = std::optional<std::filesystem::path>{}, out = std::optional<std::filesystem::path>{};
	auto hadal = std::optional<std::filesystem::path>{}, muse = std::optional<std::filesystem::path>{};
	auto hadal_memory = std::optional<std::filesystem::path>{}, muse_memory = std::optional<std::filesystem::path>{};
	while (!cur.done()) {
		auto const flag = cur.next();
		if (cli::is_help_flag(flag)) { std::print("{}", help_text()); return 0; }
		auto const parse = [&](std::optional<std::filesystem::path>& path) {
			return cli::parse_flag_value(cur, flag, path, cli::RepeatPolicy::Once, cli::parse_non_empty_path, "path");
		};
		auto res = core::Result<void, cli::CliError>{};
		if (flag == "--corpus") { res = parse(corpus_path); }
		else if (flag == "--out") { res = parse(out); }
		else if (flag == "--hadal") { res = parse(hadal); }
		else if (flag == "--muse") { res = parse(muse); }
		else if (flag == "--hadal-memory") { res = parse(hadal_memory); }
		else if (flag == "--muse-memory") { res = parse(muse_memory); }
		else { std::println("ERROR: unknown flag '{}'", flag); return 2; }
		if (!res) { std::println("ERROR: {}", res.error().message); return 2; }
	}
	if (!corpus_path || !hadal || !muse || hadal_memory.has_value() != muse_memory.has_value()) {
		std::println("ERROR: compare requires --corpus, --hadal, --muse and either both memory files or neither");
		return 2;
	}
	auto const raw = cli::read_text_file(*corpus_path);
	if (!raw) { std::println("ERROR: {}", raw.error().message); return 1; }
	auto const corpus = g::parse_corpus(*raw);
	if (!corpus) { std::println("ERROR: {}", corpus.error().message); return 1; }
	auto const q = read_run(*hadal, hadal_memory);
	if (!q) { std::println("ERROR: {}", q.error().message); return 1; }
	auto const m = read_run(*muse, muse_memory);
	if (!m) { std::println("ERROR: {}", m.error().message); return 1; }
	auto const result = g::compare_recordings(*corpus, *q, *m);
	if (!result) { std::println("ERROR: {}", result.error().message); return 1; }
	std::println("{}", *result);
	return write_opt(out, *result);
}

[[nodiscard]] auto run_eval_cmd(cli::ArgCursor& cur) -> int {
	auto corpus_path = std::optional<std::filesystem::path>{}, replay_path = std::optional<std::filesystem::path>{};
	auto out = std::optional<std::filesystem::path>{};
	auto server = std::optional<net::Endpoint>{};
	auto backend = std::optional<g::BackendKind>{};
	auto model = std::optional<std::string>{}, runtime = std::optional<std::string>{}, effort = std::optional<std::string>{};
	auto trials = std::optional<std::size_t>{}, lc_blocks = std::optional<std::size_t>{};
	auto timeout_ms = std::optional<std::uint64_t>{};
	auto live = g::SourceMode::OfflineReplay;
	auto policy = g::ReplayPolicy::RequireRealRun;
	auto machine = std::optional<std::string>{};
	auto budget = std::optional<std::uint32_t>{};
	constexpr auto over = cli::RepeatPolicy::Once;
	auto const parse_srv = [](std::string_view s) -> std::optional<net::Endpoint> {
		auto const ep = cli::parse_endpoint(s);
		return ep && ep->path.empty() && ep->endpoint().address == net::loopback ? std::optional{ep->endpoint()} : std::nullopt;
	};
	while (!cur.done()) {
		auto const flag = cur.next();
		if (cli::is_help_flag(flag)) { std::print("{}", help_text()); return 0; }
		if (flag == "--live") { live = g::SourceMode::Live; continue; }
		if (flag == "--allow-fixtures") { policy = g::ReplayPolicy::AllowFixtures; continue; }
		auto res = core::Result<void, cli::CliError>{};
		if (flag == "--corpus") { res = cli::parse_flag_value(cur, flag, corpus_path, over, cli::parse_non_empty_path, "path"); }
		else if (flag == "--replay") { res = cli::parse_flag_value(cur, flag, replay_path, over, cli::parse_non_empty_path, "path"); }
		else if (flag == "--machine") { res = cli::parse_flag_value(cur, flag, machine, over, cli::parse_non_empty_string, "machine id"); }
		else if (flag == "--max-tokens") { res = cli::parse_flag_value(cur, flag, budget, over, cli::parse_uint<std::uint32_t>, "output tokens"); }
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
	if (live == g::SourceMode::Live && (replay_path || policy == g::ReplayPolicy::AllowFixtures)) {
		std::println("ERROR: replay and fixture options cannot be used with --live");
		return 2;
	}
	if (live == g::SourceMode::OfflineReplay && (server || backend || model || runtime || machine || effort || trials || timeout_ms || budget || lc_blocks)) {
		std::println("ERROR: use --live for server and budget options");
		return 2;
	}
	auto const raw_corpus = cli::read_text_file(*corpus_path);
	if (!raw_corpus) { std::println("ERROR: {}", raw_corpus.error().message); return 1; }
	auto const corpus = g::parse_corpus(*raw_corpus);
	if (!corpus) { std::println("ERROR: {}", corpus.error().message); return 1; }
	auto report = g::EvalResult<g::EvalReport>{};
	if (live == g::SourceMode::Live) {
		if (!server || !backend || !model || !runtime || !machine) {
			std::println("ERROR: --live requires --server, --backend, --model, --runtime, --machine");
			return 2;
		}
		auto const ms = timeout_ms.value_or(120'000);
		if (ms == 0 || std::cmp_greater(ms, g::max_eval_timeout.count())) {
			std::println("ERROR: --timeout-ms must be between 1 ms and 24 h");
			return 2;
		}
		auto const spec = g::RunSpec{
		    .backend = *backend, .runtime_id = *runtime, .model_id = *model, .reasoning_effort = effort.value_or("low"), .machine_id = *machine,
		    .trials_per_task = trials.value_or(1), .timeout = std::chrono::milliseconds{core::narrow<std::int64_t>(ms)},
		    .max_tokens_override = budget, .long_context_blocks_override = lc_blocks, .measured_memory = std::nullopt,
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
	if (!out) { return 0; }
	auto const recording = g::encode_report_json(*report);
	if (recording.size() >= j::request_bounds.document_bytes) {
		std::println("ERROR: recording exceeds replay document limit, use fewer trials per recording");
		return 1;
	}
	return write_opt(out, recording);
}

}

auto main(int argc, char** argv) -> int {
	auto const args = cli::args_from(std::span{argv, argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0}});
	if (args.empty() || cli::is_help_flag(args.front())) { std::print("{}", help_text()); return 0; }
	auto cur = cli::ArgCursor{args};
	auto const cmd = cur.next();
	if (cmd == "worksheet") { return run_worksheet_cmd(cur); }
	if (cmd == "compare") { return run_compare_cmd(cur); }
	if (cmd == "eval") { return run_eval_cmd(cur); }
	std::println("ERROR: unknown subcommand '{}'", cmd);
	return 2;
}
