// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.engine;
import engine.http;
import engine.hugepage;
import engine.model;
import engine.net;
import engine.openai;
import engine.sampling;
import engine.spec;

namespace {

namespace core = engine::core;
namespace eng = engine::engine;
namespace hugepage = engine::hugepage;
namespace model = engine::model;
namespace net = engine::net;
namespace openai = engine::openai;
namespace sampling = engine::sampling;
namespace spec = engine::spec;

constexpr std::string_view app_name = "hadal-server";
constexpr std::string_view app_version = "hadal-server 0.1.0 (Qwen4-35B-A3B dual-RTX-3090 sm_86 PTX 9.3)";

// @limitKind derived: 1/16 of 1M native context (65,536 tokens) for bounded suffix automaton per active slot.
constexpr std::size_t server_sam_max_tokens = model::max_positions / 16;
constexpr std::size_t server_sam_retain_tokens = server_sam_max_tokens / 4;

enum class PleHugepageOption : std::uint8_t {
	Size1GiB,
	Size2MiB,
};

struct HelpRequested {};
struct VersionRequested {};

struct CliError {
	std::string message;
};

struct ServerCli {
	std::string image_path;
	net::Address host;
	std::uint16_t port;
	PleHugepageOption ple_hugepage;
	std::optional<model::WeightTier> weight_tier;
	std::optional<model::KvFormat> kv_format;
	sampling::ReplyMode reply_mode;
};

using CliOutcome = std::variant<HelpRequested, VersionRequested, CliError, ServerCli>;

[[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{} — Qwen4-35B-A3B dual-RTX-3090 inference server\n"
	    "\n"
	    "Usage:\n"
	    "  {} --image <path.qw4i> [options]\n"
	    "\n"
	    "Required:\n"
	    "  --image <path.qw4i>        Baked QW4I weight image file.\n"
	    "\n"
	    "Options:\n"
	    "  --host <ip>                IPv4 bind address or localhost (default: 127.0.0.1).\n"
	    "  --port <port>              TCP listen port in 1..65535 (default: 8080).\n"
	    "  --ple-hugepage <1g|2m>     Host hugepage granularity for PLE staging (default: 1g).\n"
	    "  --tier <tier-a|tier-b>     Require exact weight precision tier (default: match image).\n"
	    "  --kv <bf16|fp8>            Select QSA KV cache format (default: bf16 for tier-a, fp8 for tier-b).\n"
	    "  --mode <thinking|non-thinking>\n"
	    "                             Default reply mode when omitted by client (default: thinking).\n"
	    "  -h, --help                 Show this help text and exit 0.\n"
	    "  -V, --version              Show version information and exit 0.\n",
	    app_name, app_name);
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

[[nodiscard]] auto parse_ipv4(std::string_view text) -> std::optional<net::Address> {
	if (text == "localhost") {
		return net::loopback;
	}
	auto addr = net::Address{};
	auto index = std::size_t{0};
	for (auto const part : std::views::split(text, '.')) {
		auto const octet = parse_uint<std::uint8_t>(std::string_view{part.begin(), part.end()});
		if (!octet || index == addr.size()) {
			return std::nullopt;
		}
		addr.at(index) = *octet;
		++index;
	}
	if (index != addr.size()) {
		return std::nullopt;
	}
	return addr;
}

[[nodiscard]] auto parse_ple_hugepage(std::string_view text) -> std::optional<PleHugepageOption> {
	if (text == "1g" || text == "1G") {
		return PleHugepageOption::Size1GiB;
	}
	if (text == "2m" || text == "2M") {
		return PleHugepageOption::Size2MiB;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_tier(std::string_view text) -> std::optional<model::WeightTier> {
	if (text == "tier-a") {
		return model::WeightTier::TierA_NvFp4;
	}
	if (text == "tier-b") {
		return model::WeightTier::TierB_OfficialFp8;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_kv(std::string_view text) -> std::optional<model::KvFormat> {
	if (text == "bf16") {
		return model::KvFormat::Bf16;
	}
	if (text == "fp8") {
		return model::KvFormat::Fp8E4m3;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_mode(std::string_view text) -> std::optional<sampling::ReplyMode> {
	if (text == "thinking") {
		return sampling::ReplyMode::Thinking;
	}
	if (text == "non-thinking") {
		return sampling::ReplyMode::NonThinking;
	}
	return std::nullopt;
}

[[nodiscard]] constexpr auto allocation_policy_for(PleHugepageOption option) -> hugepage::AllocationPolicy {
	switch (option) {
	case PleHugepageOption::Size1GiB:
		return hugepage::AllocationPolicy{
		    .page_size = hugepage::PageSize::Size1GiB,
		    .numa = hugepage::NumaPolicy::Node0,
		    .lock = hugepage::MemoryLock::LockAll,
		};
	case PleHugepageOption::Size2MiB:
		return hugepage::AllocationPolicy{
		    .page_size = hugepage::PageSize::Size2MiB,
		    .numa = hugepage::NumaPolicy::Node0,
		    .lock = hugepage::MemoryLock::LockAll,
		};
	}
	std::unreachable();
}

[[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> CliOutcome {
	auto image_path = std::optional<std::string>{};
	auto host = net::loopback;
	auto port = std::uint16_t{8080};
	auto ple_hugepage = PleHugepageOption::Size1GiB;
	auto tier = std::optional<model::WeightTier>{};
	auto kv_fmt = std::optional<model::KvFormat>{};
	auto mode = sampling::ReplyMode::Thinking;

	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		auto const take = [&] -> std::optional<std::string_view> {
			if (idx + 1 >= args.size()) {
				return std::nullopt;
			}
			++idx;
			return args[idx];
		};

		if (flag == "--image") {
			auto const val = take();
			if (!val || val->empty()) {
				return CliError{.message = "--image requires a non-empty path to a baked QW4I file"};
			}
			image_path = std::string{*val};
		} else if (flag == "--host") {
			auto const val = take();
			auto const parsed = val ? parse_ipv4(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --host (expected IPv4 a.b.c.d or localhost)"};
			}
			host = *parsed;
		} else if (flag == "--port") {
			auto const val = take();
			auto const parsed = val ? parse_uint<std::uint16_t>(*val) : std::nullopt;
			if (!parsed || *parsed == 0) {
				return CliError{.message = "invalid --port (expected integer in 1..65535)"};
			}
			port = *parsed;
		} else if (flag == "--ple-hugepage") {
			auto const val = take();
			auto const parsed = val ? parse_ple_hugepage(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --ple-hugepage (expected '1g' or '2m')"};
			}
			ple_hugepage = *parsed;
		} else if (flag == "--tier") {
			auto const val = take();
			auto const parsed = val ? parse_tier(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --tier (expected 'tier-a' or 'tier-b')"};
			}
			tier = *parsed;
		} else if (flag == "--kv") {
			auto const val = take();
			auto const parsed = val ? parse_kv(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --kv (expected 'bf16' or 'fp8')"};
			}
			kv_fmt = *parsed;
		} else if (flag == "--mode") {
			auto const val = take();
			auto const parsed = val ? parse_mode(*val) : std::nullopt;
			if (!parsed) {
				return CliError{.message = "invalid --mode (expected 'thinking' or 'non-thinking')"};
			}
			mode = *parsed;
		} else {
			return CliError{.message = std::format("unknown argument '{}'", flag)};
		}
	}

	if (!image_path) {
		return CliError{.message = "missing required --image <path.qw4i>"};
	}

	return ServerCli{
	    .image_path = std::move(*image_path),
	    .host = host,
	    .port = port,
	    .ple_hugepage = ple_hugepage,
	    .weight_tier = tier,
	    .kv_format = kv_fmt,
	    .reply_mode = mode,
	};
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
	if (std::holds_alternative<HelpRequested>(parsed)) {
		std::print("{}", format_help());
		return 0;
	}
	if (std::holds_alternative<VersionRequested>(parsed)) {
		std::println("{}", app_version);
		return 0;
	}
	if (auto const err = core::alternative<CliError>(parsed)) {
		std::println("ERROR: {}", err->message);
		std::println("Run `{} --help` for usage.", app_name);
		return 2;
	}

	auto const& cli = std::get<ServerCli>(parsed);
	auto const inspected = eng::BakedImage::inspect(cli.image_path);
	if (!inspected) {
		std::println("FATAL: {}", eng::describe(inspected.error()));
		return 1;
	}

	auto const selected_tier = cli.weight_tier.value_or(inspected->weight_tier);
	auto const selected_kv = cli.kv_format.value_or(selected_tier == model::WeightTier::TierA_NvFp4 ? model::KvFormat::Bf16
	                                                                                                : model::KvFormat::Fp8E4m3);
	auto const profile = eng::ExpectedProfile{
	    .weight_tier = selected_tier,
	    .dense_format = inspected->dense_format,
	    .kv_format = selected_kv,
	    .mtp = inspected->mtp,
	    .dflash2 = inspected->dflash2,
	};

	auto const server_cfg = eng::ServerConfig{
	    .bind_address = cli.host,
	    .port = cli.port,
	    .image_path = cli.image_path,
	    .profile = profile,
	    .default_reply_mode = cli.reply_mode,
	    .ple_policy = allocation_policy_for(cli.ple_hugepage),
	    .host_slab_policy =
	        hugepage::AllocationPolicy{
	            .page_size = hugepage::PageSize::Size2MiB,
	            .numa = hugepage::NumaPolicy::Node0,
	            .lock = hugepage::MemoryLock::LockAll,
	        },
	    .sam_config = spec::SamConfig{.max_tokens = server_sam_max_tokens, .retain_tokens = server_sam_retain_tokens},
	    .step_deadline = openai::write_timeout,
	    .read_timeout = openai::read_timeout,
	    .write_timeout = openai::write_timeout,
	};

	auto server = eng::EngineServer::open(eng::CudaBackend{}, server_cfg, eng::SystemSources::system());
	if (!server) {
		std::println("FATAL: {}", eng::describe(server.error()));
		return 1;
	}
	if (auto const armed = server->stop_on_signals(); !armed) {
		std::println("FATAL: {}", eng::describe(armed.error()));
		return 1;
	}

	auto const addr = cli.host;
	std::println("{} listening on http://{}.{}.{}.{}:{} ({}, {} dense, {} KV, {} kernels/card)", app_name, addr[0], addr[1], addr[2],
	             addr[3], server->port(), eng::tier_name(profile.weight_tier), eng::dense_name(profile.dense_format),
	             eng::kv_format_name(profile.kv_format), eng::verified_kernels_per_card);

	if (auto const served = server->run(); !served) {
		std::println("FATAL: {}", eng::describe(served.error()));
		return 1;
	}
	return 0;
}
