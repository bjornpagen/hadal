// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:cli;

import std;
import engine.cli;
import engine.core;

namespace engine::tune_app {

export inline constexpr std::string_view app_name = "hadal-tune";
export inline constexpr std::string_view app_version = "0.1.0";
// @limitKind published; linux/tune/hadal_bar0.c (`/sys/class/hadal_bar0/gpu<N>/gddr6x_temp_c`)
export inline constexpr std::string_view default_bar0_root = "/sys/class/hadal_bar0";

/** Why a `hadal-tune` CLI parse or BAR0 telemetry read failed. */
export enum class Failure : std::uint8_t { InvalidArguments, Bar0NotFound, Bar0ReadFailed, Bar0ReadTransient, Bar0Malformed, Bar0OutOfRange };

export struct [[nodiscard]] Error {
	Failure failure;
	std::string detail;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::Bar0ReadTransient: return core::Retry::Transient;
		case Failure::InvalidArguments: case Failure::Bar0NotFound: case Failure::Bar0ReadFailed:
		case Failure::Bar0Malformed: case Failure::Bar0OutOfRange: return core::Retry::Permanent;
		}
		std::unreachable();
	}
	[[nodiscard]] auto operator==(Error const&) const -> bool = default;
};
static_assert(core::Classified<Error>);

export [[nodiscard]] auto fail(Failure failure, std::string detail) -> std::unexpected<Error> {
	return std::unexpected(Error{.failure = failure, .detail = std::move(detail)});
}

export enum class TuneCommand : std::uint8_t { Host, Check, Budget, Peer };
export enum class OutputFormat : std::uint8_t { Text, Json };

export struct CheckOptions {
	OutputFormat format;
	std::filesystem::path bar0_root;
	[[nodiscard]] auto operator==(CheckOptions const&) const -> bool = default;
};

export enum class SetupCommand : std::uint8_t { CheckHost, PageCounts, Peer };
export struct BudgetOptions { OutputFormat format; };

export using cli::HelpRequested;
export using cli::VersionRequested;
export using CliAction = std::variant<HelpRequested, VersionRequested, CheckOptions, BudgetOptions, SetupCommand>;

constexpr auto command_map = core::EnumMap<TuneCommand, 4>{{{
    {"host", TuneCommand::Host}, {"check", TuneCommand::Check}, {"budget", TuneCommand::Budget}, {"peer", TuneCommand::Peer},
}}};
constexpr auto format_map = core::EnumMap<OutputFormat, 2>{{{{"text", OutputFormat::Text}, {"json", OutputFormat::Json}}}};
static_assert(command_map.valid_unique() && format_map.valid_unique());

[[nodiscard]] auto map_cli(core::Result<void, cli::CliError> r) -> core::Result<void, Error> {
	return r ? core::Result<void, Error>{} : fail(Failure::InvalidArguments, std::move(r.error().message));
}

/** Pure, fail-closed CLI parser for `hadal-tune`. */
export [[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	if (args.empty()) { return fail(Failure::InvalidArguments, "missing subcommand (expected 'host', 'check', 'peer' or 'budget')"); }
	auto const head = args[0];
	if (cli::is_help_flag(head)) { return HelpRequested{}; }
	if (cli::is_version_flag(head)) { return VersionRequested{}; }
	auto const cmd = command_map.parse(head);
	if (!cmd) { return fail(Failure::InvalidArguments, std::format("unknown subcommand '{}' (expected 'host', 'check', 'peer' or 'budget')", head)); }

	// The boot script consumes one unadorned pair of decimal counts.
	if (*cmd == TuneCommand::Budget && args.size() == 2 && args[1] == "--pages") { return SetupCommand::PageCounts; }
	auto format = std::optional<OutputFormat>{};
	auto bar0_root = std::optional<std::filesystem::path>{};
	auto cursor = cli::ArgCursor{args.subspan(1)};
	while (!cursor.done()) {
		auto const flag = cursor.next();
		if (cli::is_help_flag(flag)) { return HelpRequested{}; }
		if (cli::is_version_flag(flag)) { return VersionRequested{}; }
		auto step = core::Result<void, Error>{};
		if ((*cmd == TuneCommand::Check || *cmd == TuneCommand::Budget) && flag == "--format") {
			step = map_cli(cli::parse_enum_flag(cursor, flag, format_map, format, cli::RepeatPolicy::Once, "'text' or 'json'"));
		} else if (*cmd == TuneCommand::Check && flag == "--bar0-root") {
			step = map_cli(cli::parse_flag_value(cursor, flag, bar0_root, cli::RepeatPolicy::Once, cli::parse_non_empty_path, "non-empty directory path"));
		} else {
			return fail(Failure::InvalidArguments, std::format("unknown option '{}' for '{}'", flag, command_map.name(*cmd)));
		}
		if (!step) { return std::unexpected(std::move(step.error())); }
	}
	if (*cmd == TuneCommand::Host) { return SetupCommand::CheckHost; }
	if (*cmd == TuneCommand::Peer) { return SetupCommand::Peer; }
	auto const fmt = format.value_or(OutputFormat::Text);
	if (*cmd == TuneCommand::Budget) { return BudgetOptions{.format = fmt}; }
	return CheckOptions{.format = fmt, .bar0_root = std::move(bar0_root).value_or(std::filesystem::path{default_bar0_root})};
}

export [[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{0} {1} — Bare-Metal 2x RTX 3090 (sm_86, NVLink4) Readiness, Budget & BAR0 Telemetry Tool\n\n"
	    "Usage:\n"
	    "  {0} host\n"
	    "  {0} peer\n"
	    "  {0} check [--format <text|json>] [--bar0-root <dir>]\n"
	    "  {0} budget [--format <text|json> | --pages]\n\n"
	    "Subcommands:\n"
	    "  host                    Require both GPUs and sufficient free 1 GiB and 2 MiB pages on node 0.\n"
	    "  peer                    Check topology and verify peer copies in both directions on idle GPUs.\n"
	    "  check                   Include BAR0 GDDR6X temperatures in the host report.\n"
	    "  budget                  Print exact consteval Qwen4-35B-A3B hardware, VRAM, workspace,\n"
	    "                          1M-context KV, and pinned host memory requirements.\n\n"
	    "Options:\n"
	    "  --pages                 Print the node 0 page counts in order (1 GiB then 2 MiB).\n"
	    "  --format <text|json>    Human table (default) or structured JSON.\n"
	    "  --bar0-root <dir>       Override sysfs root for BAR0 telemetry (default: {2}).\n"
	    "  -h, --help              Show this help and exit 0.\n"
	    "  -V, --version           Print version and exit 0.\n",
	    app_name, app_version, default_bar0_root);
}

export [[nodiscard]] auto format_version() -> std::string {
	return std::format("{} {} (Qwen4-35B-A3B 2x RTX 3090 sm_86 NVLink4)\n", app_name, app_version);
}

}
