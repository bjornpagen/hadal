// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.tune_app;

namespace {

namespace app = engine::tune_app;
namespace core = engine::core;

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

	auto const parsed = app::parse_cli(args);
	if (!parsed) {
		std::println("ERROR: {}", parsed.error().detail);
		std::println("Run `hadal-tune --help` for usage.");
		return 2;
	}

	if (std::holds_alternative<app::HelpRequested>(*parsed)) {
		std::print("{}", app::format_help());
		return 0;
	}
	if (std::holds_alternative<app::VersionRequested>(*parsed)) {
		std::print("{}", app::format_version());
		return 0;
	}
	if (auto const budget_opts = core::alternative<app::BudgetOptions>(*parsed)) {
		if (budget_opts->format == app::OutputFormat::Json) {
			std::println("{}", app::format_budget_json(app::compiled_budget));
		} else {
			std::print("{}", app::format_budget_text(app::compiled_budget));
		}
		return 0;
	}

	auto const& check_opts = std::get<app::CheckOptions>(*parsed);
	auto const report = app::run_check(check_opts);
	if (check_opts.format == app::OutputFormat::Json) {
		std::println("{}", app::format_check_json(report));
	} else {
		std::print("{}", app::format_check_text(report));
	}
	return report.overall == app::CheckStatus::Fail ? 1 : 0;
}
