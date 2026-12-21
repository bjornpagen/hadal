// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.cli;
import engine.core;
import engine.driver;
import engine.hugepage;
import engine.kv;
import engine.tune_app;

namespace {
namespace app = engine::tune_app;
namespace cli = engine::cli;
namespace core = engine::core;
}

auto main(int argc, char** argv) -> int {
	auto const args = cli::args_from(std::span{argv, argc > 0 ? core::narrow<std::size_t>(argc) : std::size_t{0}});
	auto const parsed = app::parse_cli(args);
	if (!parsed) {
		std::println("ERROR: {}\nRun `hadal-tune --help` for usage.", parsed.error().detail);
		return 2;
	}
	return core::match(
	    *parsed,
	    [](app::HelpRequested) { std::print("{}", app::format_help()); return 0; },
	    [](app::VersionRequested) { std::print("{}", app::format_version()); return 0; },
	    [](app::SetupCommand action) {
		    if (action == app::SetupCommand::Peer) {
			    namespace hp = engine::hugepage;
			    auto const report = app::probe_peer(engine::driver::load(), {.page_size = hp::PageSize::Size2MiB,
			                                                                 .numa = hp::NumaPolicy::Node0, .lock = hp::MemoryLock::LockAll});
			    std::println("{}", report.summary);
			    return report.status == app::CheckStatus::Pass ? 0 : 1;
		    }
		    if (action == app::SetupCommand::PageCounts) {
			    std::println("{} {}", engine::kv::host_snapshot_pages_1g, engine::kv::host_aux_pages_2m);
			    return 0;
		    }
		    auto const [driver, pages] = app::probe_host();
		    std::println("{}\n{}", driver.summary, pages.summary);
		    return driver.status == app::CheckStatus::Pass && pages.status == app::CheckStatus::Pass ? 0 : 1;
	    },
	    [](app::BudgetOptions o) {
		    if (o.format == app::OutputFormat::Json) { std::println("{}", app::format_budget_json()); }
		    else { std::print("{}", app::format_budget_text()); }
		    return 0;
	    },
	    [](app::CheckOptions const& o) {
		    auto const report = app::run_check(o);
		    if (o.format == app::OutputFormat::Json) { std::println("{}", app::format_check_json(report)); }
		    else { std::print("{}", app::format_check_text(report)); }
		    return report.overall == app::CheckStatus::Fail ? 1 : 0;
	    });
}
