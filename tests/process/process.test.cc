// SPDX-License-Identifier: AGPL-3.0-only
//
// Child processes against programs every darwin and linux machine has, and this test run as its own child: output
// comes back line by line in order, the exit status and the signal that ended a child are reported exactly, a deadline
// ends every wait, a line past the bound is refused, a missing program is refused by name, dropping a running child
// does not wait for it, and this process's own output reaches a pipe as it is written.
import std;
import engine.core;
import engine.process;
import engine.testing;

namespace {

namespace process = engine::process;
namespace t = engine::testing;

using Clock = std::chrono::steady_clock;

[[nodiscard]] auto after(std::chrono::milliseconds wait) -> Clock::time_point {
	return Clock::now() + wait;
}

constexpr auto patience = std::chrono::milliseconds{10'000};

[[nodiscard]] auto spawn(std::string_view program, std::vector<std::string> const& arguments)
    -> engine::core::Result<process::Child, process::ProcessError> {
	return process::Child::spawn(std::filesystem::path{program}, arguments);
}

[[nodiscard]] auto shell(std::string const& script) -> engine::core::Result<process::Child, process::ProcessError> {
	return spawn("/bin/sh", {"-c", script});
}

/** Every read until the output closes, or nothing if a read fails or the deadline passes first. */
[[nodiscard]] auto lines(process::Child& child) -> std::optional<std::vector<std::string>> {
	auto out = std::vector<std::string>{};
	auto const deadline = after(patience);
	for (;;) {
		auto read = child.read_line_until(deadline);
		if (!read || std::holds_alternative<process::Quiet>(*read)) {
			return std::nullopt;
		}
		if (std::holds_alternative<process::Closed>(*read)) {
			return out;
		}
		out.push_back(std::get<process::Line>(std::move(*read)).text);
	}
}

[[nodiscard]] auto exited_with(process::Child& child, int status) -> bool {
	auto const exit = child.wait_until(after(patience));
	return exit && *exit == std::optional<process::Exit>{process::Exited{.status = status}};
}

auto arguments_reach_the_child(t::Context& ctx) -> void {
	auto child = spawn("/bin/echo", {"one  two", "three"});
	if (!ctx.expect(child.has_value(), "spawn /bin/echo succeeds")) {
		return;
	}
	ctx.expect_eq(lines(*child), std::optional<std::vector<std::string>>{std::vector<std::string>{"one  two three"}});
	ctx.expect(exited_with(*child, 0), "child exits 0");
}

auto lines_arrive_in_order(t::Context& ctx) -> void {
	auto child = shell(R"(printf 'a\n\nb\nlast')");
	if (!ctx.expect(child.has_value(), "spawn /bin/sh succeeds")) {
		return;
	}
	ctx.expect_eq(lines(*child), std::optional<std::vector<std::string>>{std::vector<std::string>{"a", "", "b", "last"}});
	ctx.expect(exited_with(*child, 0), "child exits 0");
}

auto exit_status_is_reported(t::Context& ctx) -> void {
	for (auto const status : std::array{0, 3, 77}) {
		auto child = shell(std::format("exit {}", status));
		if (!ctx.expect(child.has_value(), "spawn exit shell succeeds")) {
			return;
		}
		// The same exit again: a reaped child is not waited for twice.
		ctx.expect(exited_with(*child, status), "first wait reports exit status");
		ctx.expect(exited_with(*child, status), "second wait repeats exit status");
	}
}

auto deadlines_end_waits_and_terminate_signals(t::Context& ctx) -> void {
	auto child = spawn("/bin/sleep", {"30"});
	if (!ctx.expect(child.has_value(), "spawn /bin/sleep succeeds")) {
		return;
	}
	auto const quiet = child->read_line_until(after(std::chrono::milliseconds{50}));
	auto const running = child->wait_until(after(std::chrono::milliseconds{50}));
	auto const signalled = child->terminate().has_value();
	auto const ended = child->wait_until(after(patience));
	ctx.expect(quiet.has_value() && std::holds_alternative<process::Quiet>(*quiet), "read_line_until times out quietly");
	ctx.expect(running.has_value() && !running->has_value(), "wait_until returns nullopt while running");
	ctx.expect(signalled, "terminate succeeds");
	ctx.expect(ended.has_value() && *ended == std::optional<process::Exit>{process::Signalled{.signal = process::termination_signal}},
	           "terminated child reports SIGTERM");
	ctx.expect(child->terminate().has_value(), "terminating reaped child is a no-op");
}

auto an_overlong_line_is_refused(t::Context& ctx) -> void {
	auto child = shell(std::format("printf '%{}s' x", process::max_line_bytes + 1));
	if (!ctx.expect(child.has_value(), "spawn overlong printer succeeds")) {
		return;
	}
	auto const read = child->read_line_until(after(patience));
	if (ctx.expect(!read.has_value(), "overlong line refused")) {
		ctx.expect_eq(read.error().cause, process::Cause::LineTooLong);
	}
	ctx.expect(exited_with(*child, 0), "child exits 0");
}

auto a_line_at_the_bound_is_read(t::Context& ctx) -> void {
	auto child = shell(std::format("printf '%{}s\\n' x", process::max_line_bytes));
	if (!ctx.expect(child.has_value(), "spawn bound printer succeeds")) {
		return;
	}
	auto const read = lines(*child);
	ctx.expect(read.has_value(), "line at exact bound reads cleanly");
	if (read) {
		ctx.expect_eq(read->size(), std::size_t{1});
		if (!read->empty()) {
			ctx.expect_eq(read->front().size(), process::max_line_bytes);
		}
	}
	ctx.expect(exited_with(*child, 0), "child exits 0");
}

auto a_missing_program_is_refused(t::Context& ctx) -> void {
	auto const child = spawn("/nonexistent/hadal-process-test", {});
	if (ctx.expect(!child.has_value(), "missing program refused")) {
		ctx.expect_eq(child.error().stage, process::Stage::Spawn);
		ctx.expect_eq(child.error().cause, process::Cause::NotFound);
	}
}

/** Dropping a running child kills it: the drop returns long before the child would have ended on its own. */
auto dropping_a_running_child_kills_it(t::Context& ctx) -> void {
	auto const started = Clock::now();
	{
		auto const child = spawn("/bin/sleep", {"30"});
		if (!ctx.expect(child.has_value(), "spawn /bin/sleep succeeds")) {
			return;
		}
	}
	ctx.expect(Clock::now() - started < std::chrono::seconds{10}, "dropping child kills it promptly");
}

/** The line this test's own binary says when run as `speak`, before it waits to be killed. */
constexpr auto spoken = std::string_view{"said before exit"};

/**
 * This process's output reaches a pipe as it is written: the child says a line and then waits, and the line arrives
 * long before the child would end (a buffered line would arrive only at its exit).
 */
auto output_is_flushed(t::Context& ctx, std::filesystem::path const& self) -> void {
	auto child = process::Child::spawn(self, std::vector<std::string>{"speak"});
	if (!ctx.expect(child.has_value(), "spawn self speak helper succeeds")) {
		return;
	}
	auto const read = child->read_line_until(after(std::chrono::milliseconds{5'000}));
	ctx.expect(read.has_value() && *read == process::Read{process::Line{.text = std::string{spoken}}},
	           "flushed line arrives before child exits");
}

/** Event-driven exit waiting handles both immediate exit races and delayed child exits without polling. */
auto event_driven_wait_handles_fast_and_delayed_exits(t::Context& ctx) -> void {
	for (auto trial = 0; trial < 25; ++trial) {
		auto child = shell(std::format("exit {}", trial % 125));
		if (!ctx.expect(child.has_value(), "spawn fast child succeeds")) {
			return;
		}
		ctx.expect(exited_with(*child, trial % 125), "fast child reaped cleanly");
	}
	auto delayed = shell("sleep 0.05; exit 42");
	if (!ctx.expect(delayed.has_value(), "spawn delayed child succeeds")) {
		return;
	}
	auto const started = Clock::now();
	ctx.expect(exited_with(*delayed, 42), "delayed child wakes event-driven wait with exit 42");
	ctx.expect(Clock::now() - started < std::chrono::seconds{5}, "delayed child woke promptly after exit");
}

}

auto main(int argc, char** argv) -> int {
	auto const arguments = std::span{argv, static_cast<std::size_t>(argc)};
	if (arguments.size() == 2 && std::string_view{arguments[1]} == "speak") {
		process::output_line(spoken);
		std::this_thread::sleep_until(Clock::now() + std::chrono::seconds{30});
		return 0;
	}
	auto const self = std::filesystem::path{arguments[0]};
	auto suite = t::Suite{"process"};
	suite.add("arguments_reach_child", arguments_reach_the_child);
	suite.add("lines_arrive_in_order", lines_arrive_in_order);
	suite.add("exit_status_reported", exit_status_is_reported);
	suite.add("deadlines_and_terminate_signals", deadlines_end_waits_and_terminate_signals);
	suite.add("overlong_line_refused", an_overlong_line_is_refused);
	suite.add("line_at_bound_read", a_line_at_the_bound_is_read);
	suite.add("missing_program_refused", a_missing_program_is_refused);
	suite.add("dropping_running_child_kills_it", dropping_a_running_child_kills_it);
	suite.add("output_is_flushed", [self](t::Context& ctx) { output_is_flushed(ctx, self); });
	suite.add("event_driven_wait_fast_and_delayed", event_driven_wait_handles_fast_and_delayed_exits);
	return suite.run(argc, argv);
}
