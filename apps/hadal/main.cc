// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.engine;
import engine.http;
import engine.json;
import engine.model;
import engine.net;
import engine.openai;
import engine.sampling;
import engine.sha256;

namespace {

namespace cli = engine::cli;
namespace core = engine::core;
namespace eng = engine::engine;
namespace http = engine::http;
namespace json = engine::json;
namespace model = engine::model;
namespace net = engine::net;
namespace openai = engine::openai;
namespace sampling = engine::sampling;

constexpr std::string_view app_name = "hadal";
constexpr std::string_view app_version = "hadal 0.1.0 (Qwen4-35B-A3B CLI client and QW4I bundle inspector)";

// @limitKind derived: one interactive stdin turn never exceeds the OpenAI per-string JSON bound.
constexpr std::size_t max_stdin_line_bytes = json::request_bounds.string_bytes;
// @limitKind provisional: caps operator --timeout-ms at 24h so deadline addition cannot overflow steady_clock.
constexpr std::uint64_t max_timeout_ms = 86'400'000;

constexpr json::Bounds client_json_bounds{
    .document_bytes = http::max_event_bytes, .depth = json::request_bounds.depth, .string_bytes = http::max_event_bytes,
    .members = json::request_bounds.members, .number_chars = json::request_bounds.number_chars,
};
static_assert(json::Enforceable<client_json_bounds>);
using ClientReader = json::Reader<client_json_bounds>;

enum class ChatInvocation : std::uint8_t { Chat, Ask };
enum class ChatRole : std::uint8_t { User, Assistant };
enum class ThinkState : std::uint8_t { Closed, Open };
enum class StreamDone : std::uint8_t { Open, Received };

struct ChatTurn { ChatRole role; std::string content; };
struct SingleTurn { std::string prompt; };
struct Interactive {};
using ChatSession = std::variant<SingleTurn, Interactive>;

struct ChatOptions {
	net::Endpoint server;
	ChatSession session;
	sampling::ReplyMode reply_mode;
	json::Effort effort;
	std::optional<std::uint32_t> max_tokens;
	std::optional<double> temperature;
	std::optional<json::JsonText> json_schema;
	std::chrono::milliseconds timeout;
};

struct InspectOptions { std::string image_path; };
using CliAction = std::variant<cli::HelpRequested, cli::VersionRequested, ChatOptions, InspectOptions>;

constexpr auto role_map = core::EnumMap<ChatRole, 2>{{{{"user", ChatRole::User}, {"assistant", ChatRole::Assistant}}}};
constexpr auto mode_map = core::EnumMap<sampling::ReplyMode, 2>{{{{"thinking", sampling::ReplyMode::Thinking}, {"non-thinking", sampling::ReplyMode::NonThinking}}}};
constexpr auto effort_map = core::EnumMap<json::Effort, 4>{{{
    {"none", json::Effort::None}, {"low", json::Effort::Low}, {"high", json::Effort::High}, {"xhigh", json::Effort::XHigh},
}}};
static_assert(role_map.valid_unique() && mode_map.valid_unique() && effort_map.valid_unique());

[[nodiscard]] auto cli_err(std::string message) -> std::unexpected<cli::CliError> {
	return std::unexpected(cli::CliError{.message = std::move(message)});
}

template<class T, class Parse>
[[nodiscard]] auto parse_range(cli::ArgCursor& cur, std::string_view flag, std::optional<T>& dst, Parse parse, T lo, T hi,
                               std::string_view desc) -> core::Result<void, cli::CliError> {
	return cli::parse_flag_value(
	    cur, flag, dst, cli::RepeatPolicy::Once,
	    [parse, lo, hi](std::string_view raw) -> std::optional<T> {
		    auto const v = parse(raw);
		    return v && *v >= lo && *v <= hi ? v : std::nullopt;
	    },
	    desc);
}

template<class Handle>
[[nodiscard]] auto scan_flags(std::span<std::string_view const> args, Handle handle) -> core::Result<std::optional<CliAction>, cli::CliError> {
	auto cursor = cli::ArgCursor{args};
	while (!cursor.done()) {
		auto const token = cursor.next();
		if (cli::is_help_flag(token)) { return std::optional<CliAction>{cli::HelpRequested{}}; }
		if (cli::is_version_flag(token)) { return std::optional<CliAction>{cli::VersionRequested{}}; }
		if (auto ok = handle(cursor, token); !ok) { return std::unexpected(std::move(ok.error())); }
	}
	return std::nullopt;
}

[[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{0} — Qwen4-35B-A3B streaming CLI client and baked QW4I bundle inspector\n\n"
	    "Usage:\n"
	    "  {0} [chat] [options]       Single-turn (--prompt) or interactive multi-turn REPL\n"
	    "  {0} ask --prompt <text> [options]\n"
	    "  {0} inspect [--image] <stem-or-path.qw4i>\n\n"
	    "Chat / Ask Options:\n"
	    "  --server <host:port|http://host:port>  Server endpoint (alias: --url; default: 127.0.0.1:8080).\n"
	    "  --prompt <text>                        Single-turn user prompt (non-empty UTF-8).\n"
	    "  --interactive                          Multi-turn REPL (default for `chat` without --prompt).\n"
	    "  --mode <thinking|non-thinking>         Reply mode (default: thinking).\n"
	    "  --effort <none|low|high|xhigh>         Reasoning effort (default: high / none).\n"
	    "  --max-tokens <n>                       Maximum completion tokens in [1, {1}].\n"
	    "  --temperature <f>                      Sampling temperature in [0.0, {2}].\n"
	    "  --json-schema <file>                   Constrain reply to a JSON Schema file.\n"
	    "  --timeout-ms <ms>                      Stream idle timeout in [1, {3}] ms (default: {4}).\n\n"
	    "Inspect Options:\n"
	    "  --image <stem-or-path.qw4i>            Verify sealed QW4I v3 bundle (or standalone .qw4i shard).\n\n"
	    "Interactive Commands:  /clear (reset history),  /exit or /quit (leave REPL; EOF also exits).\n"
	    "General:  -h, --help  |  -V, --version\n",
	    app_name, model::max_positions, sampling::temperature_maximum, max_timeout_ms, openai::read_timeout.count());
}

[[nodiscard]] auto parse_chat_args(std::span<std::string_view const> args, ChatInvocation kind) -> core::Result<CliAction, cli::CliError> {
	auto server = std::optional<net::Endpoint>{};
	auto prompt = std::optional<std::string>{};
	auto interactive = std::optional<Interactive>{};
	auto mode = std::optional<sampling::ReplyMode>{};
	auto effort = std::optional<json::Effort>{};
	auto max_tokens = std::optional<std::uint32_t>{};
	auto temperature = std::optional<double>{};
	auto schema_path = std::optional<std::filesystem::path>{};
	auto timeout_ms = std::optional<std::uint64_t>{};

	constexpr auto once = cli::RepeatPolicy::Once;
	auto const parse_server = [](std::string_view raw) -> std::optional<net::Endpoint> {
		auto const ep = cli::parse_endpoint(raw);
		return ep && (ep->path.empty() || ep->path == "/") ? std::optional{ep->endpoint()} : std::nullopt;
	};
	auto const parse_prompt = [](std::string_view raw) -> std::optional<std::string> {
		return !raw.empty() && core::utf8::valid(raw) ? std::optional<std::string>{std::in_place, raw} : std::nullopt;
	};
	auto early = scan_flags(args, [&](cli::ArgCursor& cur, std::string_view flag) -> core::Result<void, cli::CliError> {
		if (flag == "--server" || flag == "--url") { return cli::parse_flag_value(cur, flag, server, once, parse_server, "host:port or http://host:port"); }
		if (flag == "--prompt") { return cli::parse_flag_value(cur, flag, prompt, once, parse_prompt, "non-empty valid UTF-8"); }
		if (flag == "--interactive") { return cli::assign_option(interactive, Interactive{}, flag, once); }
		if (flag == "--mode") { return cli::parse_enum_flag(cur, flag, mode_map, mode, once, "'thinking' or 'non-thinking'"); }
		if (flag == "--effort") { return cli::parse_enum_flag(cur, flag, effort_map, effort, once, "'none', 'low', 'high', or 'xhigh'"); }
		if (flag == "--max-tokens") { return parse_range(cur, flag, max_tokens, cli::parse_uint<std::uint32_t>, 1U, core::narrow<std::uint32_t>(model::max_positions), std::format("integer in [1, {}]", model::max_positions)); }
		if (flag == "--temperature") { return parse_range(cur, flag, temperature, cli::parse_double, 0.0, sampling::temperature_maximum, std::format("number in [0.0, {}]", sampling::temperature_maximum)); }
		if (flag == "--json-schema") { return cli::parse_flag_value(cur, flag, schema_path, once, cli::parse_non_empty_path, "non-empty file path"); }
		if (flag == "--timeout-ms") { return parse_range(cur, flag, timeout_ms, cli::parse_uint<std::uint64_t>, 1ULL, max_timeout_ms, std::format("integer in [1, {}]", max_timeout_ms)); }
		return cli_err(std::format("unknown option '{}' for chat mode", flag));
	});
	if (!early) { return std::unexpected(std::move(early.error())); }
	if (*early) { return std::move(**early); }

	if (kind == ChatInvocation::Ask && interactive) { return cli_err("'ask' does not accept --interactive (use 'chat')"); }
	if (prompt && interactive) { return cli_err("--prompt conflicts with --interactive"); }
	if (kind == ChatInvocation::Ask && !prompt) { return cli_err("'ask' requires --prompt <text>"); }

	auto const resolved_mode = mode.value_or(effort == json::Effort::None ? sampling::ReplyMode::NonThinking : sampling::ReplyMode::Thinking);
	auto const resolved_effort = effort.value_or(resolved_mode == sampling::ReplyMode::NonThinking ? json::Effort::None : json::Effort::High);
	if (resolved_mode == sampling::ReplyMode::NonThinking && resolved_effort != json::Effort::None) { return cli_err("--mode non-thinking conflicts with non-none --effort"); }
	if (resolved_mode == sampling::ReplyMode::Thinking && resolved_effort == json::Effort::None) { return cli_err("--mode thinking conflicts with --effort none"); }

	auto schema = std::optional<json::JsonText>{};
	if (schema_path) {
		auto const text = cli::read_text_file(*schema_path);
		if (!text) { return std::unexpected(text.error()); }
		auto reader = ClientReader::make();
		if (!reader) { return cli_err("failed initializing JSON validator"); }
		auto parsed = json::JsonText::from(*reader, *text);
		if (!parsed) { return cli_err(std::format("--json-schema '{}' is not valid JSON", schema_path->string())); }
		schema = std::move(*parsed);
	}
	return ChatOptions{
	    .server = server.value_or(net::Endpoint{.address = net::loopback, .port = 8080}),
	    .session = prompt ? ChatSession{SingleTurn{.prompt = std::move(*prompt)}} : ChatSession{Interactive{}},
	    .reply_mode = resolved_mode, .effort = resolved_effort, .max_tokens = max_tokens, .temperature = temperature,
	    .json_schema = std::move(schema), .timeout = timeout_ms ? std::chrono::milliseconds{*timeout_ms} : openai::read_timeout,
	};
}

[[nodiscard]] auto parse_inspect_args(std::span<std::string_view const> args) -> core::Result<CliAction, cli::CliError> {
	auto image_path = std::optional<std::string>{};
	auto early = scan_flags(args, [&](cli::ArgCursor& cur, std::string_view tok) -> core::Result<void, cli::CliError> {
		if (tok == "--image") { return cli::parse_flag_value(cur, tok, image_path, cli::RepeatPolicy::Once, cli::parse_non_empty_string, "non-empty QW4I path"); }
		if (!tok.starts_with('-') && !tok.empty()) { return cli::assign_option(image_path, std::string{tok}, "image path", cli::RepeatPolicy::Once); }
		return cli_err(std::format("unknown argument '{}' for inspect mode", tok));
	});
	if (!early) { return std::unexpected(std::move(early.error())); }
	if (*early) { return std::move(**early); }
	if (!image_path) { return cli_err("inspect requires <stem-or-path.qw4i> (or --image <path>)"); }
	return InspectOptions{.image_path = std::move(*image_path)};
}

[[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> core::Result<CliAction, cli::CliError> {
	if (args.empty()) { return cli_err("missing command ('chat', 'ask', 'inspect') or chat options"); }
	auto const head = args.front();
	if (head == "chat") { return parse_chat_args(args.subspan(1), ChatInvocation::Chat); }
	if (head == "ask") { return parse_chat_args(args.subspan(1), ChatInvocation::Ask); }
	if (head == "inspect") { return parse_inspect_args(args.subspan(1)); }
	if (head.starts_with('-')) { return parse_chat_args(args, ChatInvocation::Chat); }
	return cli_err(std::format("unknown command '{}' (expected 'chat', 'ask', or 'inspect')", head));
}

[[nodiscard]] auto encode_chat_request(ChatOptions const& opts, std::span<ChatTurn const> history) -> std::string {
	return json::encode([&](auto& out) {
		json::write_object(out, [&]<class O>(json::Members<O>& body) {
			body.string("model", openai::model_id);
			body.array("messages", [&](json::Elements<O>& msgs) {
				for (auto const& turn : history) {
					msgs.object([&](json::Members<O>& msg) { msg.string("role", role_map.name(turn.role)); msg.string("content", turn.content); });
				}
			});
			body.boolean("stream", true);
			body.object("stream_options", [](json::Members<O>& so) { so.boolean("include_usage", true); });
			body.string("reasoning_effort", effort_map.name(opts.effort));
			if (opts.max_tokens) { body.integer("max_completion_tokens", *opts.max_tokens); }
			if (opts.temperature) { body.real("temperature", *opts.temperature); }
			if (opts.json_schema) {
				auto const& raw = *opts.json_schema;
				body.object("response_format", [&raw](json::Members<O>& rf) {
					rf.string("type", "json_schema");
					rf.object("json_schema", [&raw](json::Members<O>& js) { js.string("name", "cli_response"); js.boolean("strict", true); js.json("schema", raw); });
				});
			}
		});
	});
}

[[nodiscard]] auto run_chat_turn(ChatOptions const& opts, ClientReader& reader, std::span<ChatTurn const> history)
    -> core::Result<std::string, http::ClientError> {
	auto req = http::ClientRequest::post_json("/v1/chat/completions", encode_chat_request(opts, history));
	req.accept = "text/event-stream";

	auto assistant = std::string{};
	auto stream_err = std::optional<std::string>{};
	auto think = ThinkState::Closed;
	auto done = StreamDone::Open;
	auto const fail_stream = [&](std::string msg) { stream_err = std::move(msg); return http::StreamControl::Stop; };
	auto const set_think = [&](ThinkState next) {
		if (think == next) { return; }
		std::println("{}", next == ThinkState::Open ? "<think>" : "\n</think>");
		think = next;
	};

	auto const streamed = http::stream_sse(opts.server, req, opts.timeout, [&](http::SseMessage const& msg) -> http::StreamControl {
		if (msg.data == json::chat_stream_done) {
			set_think(ThinkState::Closed);
			std::println("");
			std::ignore = std::fflush(nullptr);
			done = StreamDone::Received;
			return http::StreamControl::Stop;
		}
		auto root = reader.read_copy(msg.data);
		if (!root) { return fail_stream("invalid JSON in chat.completion.chunk"); }
		auto obj = root->as_object();
		if (!obj) { return fail_stream("invalid JSON object in chat.completion.chunk"); }
		auto err = json::object_at(*obj, {"error"});
		if (!err) { return fail_stream("malformed error object in SSE chunk"); }
		if (*err) {
			auto& err_obj = **err;
			auto detail = json::string_at(err_obj, {"message"});
			return fail_stream(detail && *detail ? std::move(**detail) : std::string{"stream error"});
		}
		auto delta = json::object_at(*obj, {"choices", std::size_t{0}, "delta"});
		if (!delta) { return fail_stream("malformed choices[0].delta in SSE chunk"); }
		if (!*delta) { return http::StreamControl::Continue; }
		auto& d = **delta;

		auto const emit = [&](std::string_view field, ThinkState target, std::optional<std::string&> collect) -> http::StreamControl {
			auto const text = json::string_at(d, {field});
			if (!text) { return fail_stream(std::format("expected string for {}", field)); }
			if (*text && !(*text)->empty()) {
				set_think(target);
				std::print("{}", **text);
				std::ignore = std::fflush(nullptr);
				if (collect) { collect->append(**text); }
			}
			return http::StreamControl::Continue;
		};
		if (emit("reasoning_content", ThinkState::Open, std::nullopt) == http::StreamControl::Stop) { return http::StreamControl::Stop; }
		return emit("content", ThinkState::Closed, assistant);
	});

	if (!streamed) { return std::unexpected(streamed.error()); }
	if (stream_err) { return std::unexpected(http::ClientError{.fault = http::ClientFault::Protocol, .detail = std::move(*stream_err)}); }
	if (done != StreamDone::Received) {
		if (think == ThinkState::Open) { set_think(ThinkState::Closed); }
		else if (!assistant.empty()) { std::println(""); }
		std::ignore = std::fflush(nullptr);
	}
	return assistant;
}

[[nodiscard]] auto read_stdin_line() -> core::Result<std::optional<std::string>, cli::CliError> {
	enum class LineState : std::uint8_t { Empty, Reading, Overflow };
	auto line = std::string{};
	auto state = LineState::Empty;
	for (;;) {
		auto const ch = std::getchar();
		if (ch == std::char_traits<char>::eof() || ch == '\n') {
			if (state == LineState::Overflow) { return cli_err("input line exceeded maximum request bound"); }
			if (ch != '\n' && state == LineState::Empty) { return std::nullopt; }
			if (!line.empty() && line.back() == '\r') { line.pop_back(); }
			return line;
		}
		if (line.size() >= max_stdin_line_bytes) { state = LineState::Overflow; }
		else if (state != LineState::Overflow) {
			state = LineState::Reading;
			line.push_back(std::bit_cast<char>(core::narrow<std::uint8_t>(ch)));
		}
	}
}

[[nodiscard]] auto run_chat(ChatOptions const& opts) -> int {
	auto const show_err = [](http::ClientError const& err) {
		if (err.fault == http::ClientFault::UnexpectedStatus) { std::println("ERROR: HTTP {}: {}", err.http_status, err.detail); return; }
		std::println("ERROR: {}", err.detail);
	};
	auto reader = ClientReader::make();
	if (!reader) { std::println("ERROR: failed allocating JSON reader"); return 1; }
	if (auto const single = core::alternative<SingleTurn>(opts.session)) {
		auto const turn = std::array<ChatTurn, 1>{{{.role = ChatRole::User, .content = single->prompt}}};
		auto const reply = run_chat_turn(opts, *reader, turn);
		if (!reply) { show_err(reply.error()); return 1; }
		return 0;
	}

	std::println("{} interactive chat -> http://{} ({}, effort={}) — /clear resets, /exit or /quit ends", app_name,
	             cli::format_endpoint(opts.server), mode_map.name(opts.reply_mode), effort_map.name(opts.effort));
	auto history = std::vector<ChatTurn>{};
	for (;;) {
		std::print("> ");
		std::ignore = std::fflush(nullptr);
		auto line = read_stdin_line();
		if (!line) { std::println("ERROR: {}", line.error().message); continue; }
		if (!*line) { std::println(""); break; }
		auto trimmed = std::string_view{**line};
		while (!trimmed.empty() && core::ascii_space(trimmed.front())) { trimmed.remove_prefix(1); }
		while (!trimmed.empty() && core::ascii_space(trimmed.back())) { trimmed.remove_suffix(1); }
		if (trimmed.empty()) { continue; }
		if (trimmed == "/exit" || trimmed == "/quit") { break; }
		if (trimmed == "/clear") { history.clear(); std::println("[history cleared]"); continue; }
		if (!core::utf8::valid(**line)) { std::println("ERROR: input must be valid UTF-8"); continue; }

		history.push_back(ChatTurn{.role = ChatRole::User, .content = std::move(**line)});
		auto reply = run_chat_turn(opts, *reader, history);
		if (!reply) { show_err(reply.error()); history.pop_back(); continue; }
		history.push_back(ChatTurn{.role = ChatRole::Assistant, .content = std::move(*reply)});
	}
	return 0;
}

[[nodiscard]] auto run_inspect(InspectOptions const& opts) -> int {
	auto const fmt_size = [](std::uint64_t bytes) { return bytes >= (std::uint64_t{1} << 30U) ? cli::format_gib(bytes) : cli::format_mib(bytes); };
	auto const print_meta = [](eng::Header const& h) {
		std::print("  Format:        QW4I v{}\n  Weight Tier:   {}\n  Dense Format:  {}\n  Default KV:    {}\n",
		           h.version, eng::tier_name(h.tier), eng::dense_name(h.dense_format), eng::kv_format_name(h.kv_format));
	};
	auto const exists = [](std::filesystem::path const& p) { auto ec = std::error_code{}; return std::filesystem::exists(p, ec) && !ec; };
	auto const is_regular = [](std::filesystem::path const& p) { auto ec = std::error_code{}; return std::filesystem::is_regular_file(p, ec) && !ec; };
	auto const paths = eng::resolve_bundle_paths(opts.image_path);
	if (paths && std::string_view{opts.image_path}.ends_with(".qw4i") && is_regular(opts.image_path) &&
	    (!exists(paths->card0) || !exists(paths->card1) || !exists(paths->host))) {
		auto const f = eng::BakedBundle::inspect_file(opts.image_path);
		if (!f) { std::println("FAIL: {}", eng::describe(f.error())); return 1; }
		auto const card = eng::to_model_card(f->header.card);
		std::println("QW4I Single-Shard Inspection (standalone file; sibling bundle files absent): {}", f->path.string());
		print_meta(f->header);
		std::print("  Domain:        {}\n  PLE Format:    {}\n  Tensor Count:  {}\n  File Bytes:    {} ({})\n"
		           "  Payload Bytes: {}\n  SHA-256:       {} (VERIFIED)\n",
		           card ? std::format("card{}", std::to_underlying(*card)) : std::string{"host"},
		           eng::ple_format_name(eng::to_ple_format(f->header.ple_format)), f->header.tensor_count, f->header.total_bytes,
		           fmt_size(f->header.total_bytes), f->header.total_bytes - f->header.payload_offset, f->header.content_digest);
		return 0;
	}

	auto const b = eng::BakedBundle::inspect(opts.image_path);
	if (!b) { std::println("FAIL: {}", eng::describe(b.error())); return 1; }
	auto const show_file = [&](std::string_view label, eng::FileSummary const& f) {
		std::println("  {:<14} {} ({}, {} B, {} tensors, SHA-256 {})", label, f.path.string(), fmt_size(f.header.total_bytes),
		             f.header.total_bytes, f.header.tensor_count, f.header.content_digest);
	};
	auto const show_range = [&](std::string_view label, eng::ByteRange r) {
		std::println("  {:<14} offset={} bytes={} ({})", label, r.offset, r.bytes, fmt_size(r.bytes));
	};
	std::println("QW4I Bundle Inspection (complete sealed bundle): {}", b->stem.string());
	print_meta(b->host.header);
	std::println("  Checkpoint set SHA-256: {}", b->sources);
	std::print("  PLE Format:    {} (weight_scale={:.6g})\n  MTP on disk:   {}\n  DFlash2:       {}\n",
	           eng::ple_format_name(eng::to_ple_format(b->host.header.ple_format)), b->ple_weight_scale, eng::mtp_mode_name(b->mtp), eng::dflash2_mode_name(b->dflash2_mode()));
	for (auto const [i, file] : std::views::enumerate(b->cards)) {
		show_file(std::format("Card {}:", i), file);
		std::println("  GPU weights:   {} B resident", b->resident_bytes.at(core::narrow<std::size_t>(i)));
	}
	show_file("Host:", b->host);
	show_range("PLE Table:", b->ple_table);
	show_range("Embed Tokens:", b->embed_tokens);
	if (b->df2_pred_codebook) { show_range("DF2 Codebook:", *b->df2_pred_codebook); }
	if (auto const budget = eng::budget_for(b->profile(b->host.header.kv_format))) {
		std::println("  TP2 Footprint: {}/card fixed ({}/card VMM total, {} max KV tokens)", cli::format_mib(budget->fixed_total),
		             cli::format_mib(eng::vmm_slab_bytes(*budget)), budget->max_kv_tokens);
	}
	return 0;
}

}

auto main(int argc, char** argv) -> int {
	auto const args = cli::args_from(std::span{argv, argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0}});
	auto const parsed = parse_cli(args);
	if (!parsed) {
		std::println("ERROR: {}\nRun `{} --help` for usage.", parsed.error().message, app_name);
		return 2;
	}
	return core::match(
	    *parsed,
	    [](cli::HelpRequested) { std::print("{}", format_help()); return 0; },
	    [](cli::VersionRequested) { std::println("{}", app_version); return 0; },
	    [](InspectOptions const& o) { return run_inspect(o); },
	    [](ChatOptions const& o) { return run_chat(o); });
}
