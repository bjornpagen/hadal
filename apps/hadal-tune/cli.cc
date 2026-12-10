// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:cli;

import std;
import engine.core;
import :error;

namespace engine::tune_app {

export inline constexpr std::string_view app_name = "hadal-tune";
export inline constexpr std::string_view app_version = "0.1.0";

/**
 * Default sysfs directory exposed by `linux/tune/hadal_bar0.c`.
 * @limitKind published
 * @owner apps/hadal-tune/cli.cc
 * @unit filesystem path
 * @scope default BAR0 GDDR6X telemetry probe root
 * @source linux/tune/hadal_bar0.c (`/sys/class/hadal_bar0/gpu<N>/gddr6x_temp_c`)
 */
export inline constexpr std::string_view default_bar0_root = "/sys/class/hadal_bar0";

/** Top-level `hadal-tune` subcommands. */
export enum class TuneCommand : std::uint8_t {
	Check,
	Budget,
};

/** Output serialization format selected by `--format`. */
export enum class OutputFormat : std::uint8_t {
	Text,
	Json,
};

/** Validated options for `hadal-tune check`. */
export struct CheckOptions {
	OutputFormat format;
	std::filesystem::path bar0_root;

	[[nodiscard]] auto operator==(CheckOptions const&) const -> bool = default;
};

/** Validated options for `hadal-tune budget`. */
export struct BudgetOptions {
	OutputFormat format;

	[[nodiscard]] constexpr auto operator==(BudgetOptions const&) const -> bool = default;
};

export struct HelpRequested {
	[[nodiscard]] constexpr auto operator==(HelpRequested const&) const -> bool = default;
};

export struct VersionRequested {
	[[nodiscard]] constexpr auto operator==(VersionRequested const&) const -> bool = default;
};

/** Closed action vocabulary returned by `parse_cli`. */
export using CliAction = std::variant<HelpRequested, VersionRequested, CheckOptions, BudgetOptions>;

[[nodiscard]] auto parse_format(std::string_view text) -> std::optional<OutputFormat> {
	if (text == "text") {
		return OutputFormat::Text;
	}
	if (text == "json") {
		return OutputFormat::Json;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_command(std::string_view text) -> std::optional<TuneCommand> {
	if (text == "check") {
		return TuneCommand::Check;
	}
	if (text == "budget") {
		return TuneCommand::Budget;
	}
	return std::nullopt;
}

template<class T>
[[nodiscard]] auto assign_once(std::optional<T>& slot, T value, std::string_view flag) -> core::Result<void, Error> {
	if (slot.has_value()) {
		return fail(Failure::InvalidArguments, std::format("duplicate option '{}'", flag));
	}
	slot = std::move(value);
	return {};
}

[[nodiscard]] auto parse_check_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto format = std::optional<OutputFormat>{};
	auto bar0_root = std::optional<std::filesystem::path>{};

	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		auto const take = [&] -> core::Result<std::string_view, Error> {
			if (idx + 1 >= args.size()) {
				return fail(Failure::InvalidArguments, std::format("missing value after '{}'", flag));
			}
			++idx;
			return args[idx];
		};

		if (flag == "--format") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			auto const parsed = parse_format(*raw);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --format '{}' (expected 'text' or 'json')", *raw));
			}
			if (auto const ok = assign_once(format, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else if (flag == "--bar0-root") {
			auto const raw = take();
			if (!raw) {
				return std::unexpected(raw.error());
			}
			if (raw->empty()) {
				return fail(Failure::InvalidArguments, "--bar0-root requires a non-empty directory path");
			}
			if (auto const ok = assign_once(bar0_root, std::filesystem::path{*raw}, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else {
			return fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'check'", flag));
		}
	}

	return CheckOptions{
	    .format = format.value_or(OutputFormat::Text),
	    .bar0_root = std::move(bar0_root).value_or(std::filesystem::path{default_bar0_root}),
	};
}

[[nodiscard]] auto parse_budget_args(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	auto format = std::optional<OutputFormat>{};

	for (auto idx = std::size_t{0}; idx < args.size(); ++idx) {
		auto const flag = args[idx];
		if (flag == "-h" || flag == "--help") {
			return HelpRequested{};
		}
		if (flag == "-V" || flag == "--version") {
			return VersionRequested{};
		}
		if (flag == "--format") {
			if (idx + 1 >= args.size()) {
				return fail(Failure::InvalidArguments, "missing value after '--format'");
			}
			++idx;
			auto const parsed = parse_format(args[idx]);
			if (!parsed) {
				return fail(Failure::InvalidArguments, std::format("invalid --format '{}' (expected 'text' or 'json')", args[idx]));
			}
			if (auto const ok = assign_once(format, *parsed, flag); !ok) {
				return std::unexpected(ok.error());
			}
		} else {
			return fail(Failure::InvalidArguments, std::format("unknown option '{}' for 'budget'", flag));
		}
	}

	return BudgetOptions{.format = format.value_or(OutputFormat::Text)};
}

/** Pure, fail-closed CLI parser for `hadal-tune`. */
export [[nodiscard]] auto parse_cli(std::span<std::string_view const> args) -> core::Result<CliAction, Error> {
	if (args.empty()) {
		return fail(Failure::InvalidArguments, "missing subcommand (expected 'check', 'budget', '--help', or '--version')");
	}
	auto const head = args[0];
	if (head == "-h" || head == "--help") {
		return HelpRequested{};
	}
	if (head == "-V" || head == "--version") {
		return VersionRequested{};
	}
	auto const command = parse_command(head);
	if (!command) {
		return fail(Failure::InvalidArguments, std::format("unknown subcommand '{}' (expected 'check' or 'budget')", head));
	}
	auto const rest = args.subspan(1);
	switch (*command) {
	case TuneCommand::Check:
		return parse_check_args(rest);
	case TuneCommand::Budget:
		return parse_budget_args(rest);
	}
	std::unreachable();
}

/** Formats human-readable CLI usage text for `hadal-tune`. */
export [[nodiscard]] auto format_help() -> std::string {
	return std::format(
	    "{} {} — Bare-Metal 2x RTX 3090 (sm_86, NVLink4) Readiness, Budget & BAR0 Telemetry Tool\n"
	    "\n"
	    "Usage:\n"
	    "  {} check [--format <text|json>] [--bar0-root <dir>]\n"
	    "  {} budget [--format <text|json>]\n"
	    "\n"
	    "Subcommands:\n"
	    "  check                   Probe GPU driver/topology (2x sm_86, NVLink4 P2P, >= 24 GiB/card),\n"
	    "                          1 GiB hugepage capability & NUMA node-0 floors, and read-only\n"
	    "                          BAR0 GDDR6X junction temperatures against Micron T_OP / T_jmax.\n"
	    "  budget                  Print exact consteval Qwen4-35B-A3B hardware, VRAM, workspace,\n"
	    "                          1M-context KV, and host 1 GiB hugepage budgets from engine.model.\n"
	    "\n"
	    "Options:\n"
	    "  --format <text|json>    Output format: human table (default) or structured JSON.\n"
	    "  --bar0-root <dir>       Override sysfs root for BAR0 telemetry (default: {}).\n"
	    "  -h, --help              Show this help and exit 0.\n"
	    "  -V, --version           Print version and exit 0.\n",
	    app_name, app_version, app_name, app_name, default_bar0_root);
}

/** Formats version banner for `hadal-tune`. */
export [[nodiscard]] auto format_version() -> std::string {
	return std::format("{} {} (Qwen4-35B-A3B 2x RTX 3090 sm_86 NVLink4)\n", app_name, app_version);
}

}
