// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.bake_app;
import engine.cli;
import engine.core;

namespace {
namespace app = engine::bake_app;
namespace cli = engine::cli;
namespace core = engine::core;
}

auto main(int argc, char** argv) -> int {
	auto const args = cli::args_from(std::span{argv, argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0}});
	auto const parsed = app::parse_cli(args);
	if (!parsed) {
		std::println("ERROR: {}\nRun `hadal-bake --help` for usage.", parsed.error().detail);
		return 2;
	}
	auto const emit = [](auto result, auto fmt) {
		if (!result) { std::println("ERROR: {}", result.error().detail); return 1; }
		std::print("{}", fmt(*result));
		return 0;
	};
	return core::match(
	    *parsed,
	    [](app::HelpRequested) { std::print("{}", app::format_help()); return 0; },
	    [](app::VersionRequested) { std::print("{}", app::format_version()); return 0; },
	    [&](app::PlanOptions const& o) { return emit(app::build_plan(o), app::format_plan_report); },
	    [&](app::BakeOptions const& o) { return emit(app::run_bake(o), app::format_bake_report); },
	    [&](app::VerifyOptions const& o) { return emit(app::verify_image(o), app::format_verify_report); });
}
