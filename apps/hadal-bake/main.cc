// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake_app;
import engine.core;

namespace {

namespace app = engine::bake_app;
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
		std::println("Run `hadal-bake --help` for usage.");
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
	if (auto const plan_opts = core::alternative<app::PlanOptions>(*parsed)) {
		auto const report = app::build_plan(*plan_opts);
		if (!report) {
			std::println("ERROR: {}", report.error().detail);
			return 1;
		}
		std::print("{}", app::format_plan_report(*report));
		return 0;
	}
	if (auto const bake_opts = core::alternative<app::BakeOptions>(*parsed)) {
		auto const report = app::run_bake(*bake_opts);
		if (!report) {
			std::println("ERROR: {}", report.error().detail);
			return 1;
		}
		std::print("{}", app::format_bake_report(*report));
		return 0;
	}

	auto const& verify_opts = std::get<app::VerifyOptions>(*parsed);
	auto const report = app::verify_image(verify_opts);
	if (!report) {
		std::println("ERROR: {}", report.error().detail);
		return 1;
	}
	std::print("{}", app::format_verify_report(*report));
	return 0;
}
