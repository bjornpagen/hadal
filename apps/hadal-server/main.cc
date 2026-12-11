// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.engine;
import engine.hugepage;
import engine.model;
import engine.net;
import engine.openai;
import engine.sampling;

namespace {

namespace cli = engine::cli;
namespace core = engine::core;
namespace eng = engine::engine;
namespace hugepage = engine::hugepage;
namespace model = engine::model;
namespace net = engine::net;
namespace openai = engine::openai;
namespace sampling = engine::sampling;

constexpr std::string_view app_name = "hadal-server";
constexpr std::string_view app_version = "hadal-server 0.1.0 (Qwen4-35B-A3B dual-RTX-3090 sm_86 PTX 9.3)";

// @limitKind derived: 1/16 of 1M native context (65,536 tokens) for bounded suffix automaton per active slot.
constexpr std::size_t server_sam_max_tokens = model::max_positions / 16;
constexpr std::size_t server_sam_retain_tokens = server_sam_max_tokens / 4;

struct ServerCli {
	std::string image_path;
	net::Address host;
	std::uint16_t port;
	hugepage::PageSize ple_page_size;
	std::optional<model::WeightTier> weight_tier;
	std::optional<model::KvFormat> kv_format;
	sampling::ReplyMode reply_mode;
};

using CliAction = std::variant<cli::HelpRequested, cli::VersionRequested, ServerCli>;

constexpr auto hugepage_map = core::EnumMap<hugepage::PageSize, 2>{{{{"1g", hugepage::PageSize::Size1GiB}, {"2m", hugepage::PageSize::Size2MiB}}}};
constexpr auto tier_map = core::EnumMap<model::WeightTier, 2>{{{{"tier-a", model::WeightTier::TierA_NvFp4}, {"tier-b", model::WeightTier::TierB_OfficialFp8}}}};
constexpr auto kv_map = core::EnumMap<model::KvFormat, 2>{{{{"bf16", model::KvFormat::Bf16}, {"fp8", model::KvFormat::Fp8E4m3}}}};
constexpr auto mode_map = core::EnumMap<sampling::ReplyMode, 2>{{{{"thinking", sampling::ReplyMode::Thinking}, {"non-thinking", sampling::ReplyMode::NonThinking}}}};
static_assert(hugepage_map.valid_unique() && tier_map.valid_unique() && kv_map.valid_unique() && mode_map.valid_unique());

[[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{0} — Qwen4-35B-A3B dual-RTX-3090 inference server\n\n"
	    "Usage:\n"
	    "  {0} --image <stem-or-path.qw4i> [options]\n\n"
	    "Required:\n"
	    "  --image <stem-or-path.qw4i>  Baked QW4I v2 bundle stem or sibling .qw4i file.\n\n"
	    "Options:\n"
	    "  --host <ip>                  IPv4 bind address or localhost (default: 127.0.0.1).\n"
	    "  --port <port>                TCP listen port in 1..65535 (default: 8080).\n"
	    "  --ple-hugepage <1g|2m>       Host hugepage granularity for PLE staging (default: 1g).\n"
	    "  --tier <tier-a|tier-b>       Require exact weight precision tier (default: match bundle).\n"
	    "  --kv <bf16|fp8>              Select QSA KV cache format (default: match bundle).\n"
	    "  --mode <thinking|non-thinking>\n"
	    "                               Default reply mode when omitted by client (default: thinking).\n"
	    "  -h, --help                   Show this help text and exit 0.\n"
	    "  -V, --version                Show version information and exit 0.\n",
	    app_name);
}

[[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> core::Result<CliAction, cli::CliError> {
	auto image_path = std::optional<std::string>{};
	auto host = std::optional<net::Address>{};
	auto port = std::optional<std::uint16_t>{};
	auto ple_page_size = std::optional<hugepage::PageSize>{};
	auto tier = std::optional<model::WeightTier>{};
	auto kv_fmt = std::optional<model::KvFormat>{};
	auto mode = std::optional<sampling::ReplyMode>{};

	constexpr auto once = cli::RepeatPolicy::Once;
	auto const parse_port = [](std::string_view raw) -> std::optional<std::uint16_t> {
		auto const v = cli::parse_uint<std::uint16_t>(raw);
		return v && *v != 0 ? v : std::nullopt;
	};

	auto cursor = cli::ArgCursor{args};
	while (!cursor.done()) {
		auto const flag = cursor.next();
		if (cli::is_help_flag(flag)) { return cli::HelpRequested{}; }
		if (cli::is_version_flag(flag)) { return cli::VersionRequested{}; }
		auto step = core::Result<void, cli::CliError>{};
		if (flag == "--image") { step = cli::parse_flag_value(cursor, flag, image_path, once, cli::parse_non_empty_string, "non-empty bundle path"); }
		else if (flag == "--host") { step = cli::parse_flag_value(cursor, flag, host, once, cli::parse_ipv4, "IPv4 a.b.c.d or 'localhost'"); }
		else if (flag == "--port") { step = cli::parse_flag_value(cursor, flag, port, once, parse_port, "integer in 1..65535"); }
		else if (flag == "--ple-hugepage") { step = cli::parse_enum_flag(cursor, flag, hugepage_map, ple_page_size, once, "'1g' or '2m'"); }
		else if (flag == "--tier") { step = cli::parse_enum_flag(cursor, flag, tier_map, tier, once, "'tier-a' or 'tier-b'"); }
		else if (flag == "--kv") { step = cli::parse_enum_flag(cursor, flag, kv_map, kv_fmt, once, "'bf16' or 'fp8'"); }
		else if (flag == "--mode") { step = cli::parse_enum_flag(cursor, flag, mode_map, mode, once, "'thinking' or 'non-thinking'"); }
		else { return std::unexpected(cli::CliError{.message = std::format("unknown argument '{}'", flag)}); }
		if (!step) { return std::unexpected(std::move(step.error())); }
	}
	if (!image_path) { return std::unexpected(cli::CliError{.message = "missing required --image <stem-or-path.qw4i>"}); }
	return ServerCli{
	    .image_path = std::move(*image_path),
	    .host = host.value_or(net::loopback),
	    .port = port.value_or(std::uint16_t{8080}),
	    .ple_page_size = ple_page_size.value_or(hugepage::PageSize::Size1GiB),
	    .weight_tier = tier,
	    .kv_format = kv_fmt,
	    .reply_mode = mode.value_or(sampling::ReplyMode::Thinking),
	};
}

[[nodiscard]] auto run_server(ServerCli const& cfg) -> int {
	auto const fatal = [](eng::EngineError const& err) {
		std::println("FATAL: {}", eng::describe(err));
		return 1;
	};
	auto const inspected = eng::BakedBundle::inspect(cfg.image_path);
	if (!inspected) { return fatal(inspected.error()); }
	auto const profile = eng::ExpectedProfile{
	    .weight_tier = cfg.weight_tier.value_or(inspected->weight_tier),
	    .dense_format = inspected->dense_format,
	    .kv_format = cfg.kv_format.value_or(inspected->default_kv_format),
	    .mtp = inspected->mtp,
	    .dflash2 = inspected->dflash2,
	};
	auto const server_cfg = eng::ServerConfig{
	    .bind_address = cfg.host,
	    .port = cfg.port,
	    .image_path = cfg.image_path,
	    .profile = profile,
	    .default_reply_mode = cfg.reply_mode,
	    .ple_policy = {.page_size = cfg.ple_page_size, .numa = hugepage::NumaPolicy::Node0, .lock = hugepage::MemoryLock::LockAll},
	    .host_slab_policy = {.page_size = hugepage::PageSize::Size2MiB, .numa = hugepage::NumaPolicy::Node0, .lock = hugepage::MemoryLock::LockAll},
	    .sam_config = {.max_tokens = server_sam_max_tokens, .retain_tokens = server_sam_retain_tokens},
	    .step_deadline = openai::write_timeout,
	    .read_timeout = openai::read_timeout,
	    .write_timeout = openai::write_timeout,
	    .execution_mode = eng::ExecutionMode::DedicatedWorker,
	};
	auto server = eng::EngineServer::open(eng::CudaBackend{}, server_cfg, eng::SystemSources::system());
	if (!server) { return fatal(server.error()); }
	if (auto const armed = server->stop_on_signals(); !armed) { return fatal(armed.error()); }

	std::println("{} listening on http://{} ({}, {} dense, {} KV, {} PLE, {} kernels/card)", app_name,
	             cli::format_endpoint(cfg.host, server->port()), eng::tier_name(profile.weight_tier),
	             eng::dense_name(profile.dense_format), eng::kv_format_name(profile.kv_format),
	             eng::ple_format_name(inspected->ple_format), eng::verified_kernels_per_card);
	if (auto const served = server->run(); !served) { return fatal(served.error()); }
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
	    [](ServerCli const& cfg) { return run_server(cfg); });
}
