// SPDX-License-Identifier: AGPL-3.0-only
//
// The reference's fork-join pool: every index of a call runs exactly once, whatever the worker count, and the call
// returns only after all have run, so a pool's result is the serial one.
import std;
import engine.testing;
import engine.thread_pool;

namespace {

namespace t = engine::testing;

/** Runs `calls` calls of growing size, counting how often each index ran, against the serial count of one each. */
auto every_index_once(t::Context& ctx, std::size_t workers, std::size_t calls) -> void {
	auto pool = engine::thread_pool::Pool{workers};
	for (auto call = std::size_t{0}; call < calls; ++call) {
		auto const count = call * 37;
		auto runs = std::vector<std::size_t>(count, 0);
		pool.share(count, [&](std::size_t index) {
			// Each index is its own slot, so concurrent runs never touch one place.
			runs[index] += 1 + index;
		});
		for (auto index = std::size_t{0}; index < count; ++index) {
			if (!ctx.expect_eq(runs[index], 1 + index)) {
				return;
			}
		}
	}
	ctx.expect_eq(pool.threads(), workers + 1);
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "thread_pool",
	              {
	                  t::test("zero_workers_runs_every_index_once", [](t::Context& ctx) { every_index_once(ctx, 0, 20); }),
	                  t::test("one_worker_runs_every_index_once", [](t::Context& ctx) { every_index_once(ctx, 1, 40); }),
	                  t::test("seven_workers_runs_every_index_once", [](t::Context& ctx) { every_index_once(ctx, 7, 200); }),
	              });
}
