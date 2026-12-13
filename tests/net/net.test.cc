// SPDX-License-Identifier: AGPL-3.0-only
import std;
import engine.core;
import engine.net;
import engine.testing;
import engine.thread_pool;

namespace net = engine::net;
using namespace std::chrono_literals;

namespace {

namespace t = engine::testing;

[[nodiscard]] auto within(std::chrono::milliseconds span) -> net::Deadline {
	return net::Clock::now() + span;
}

[[nodiscard]] auto ready_on(std::uint64_t token) {
	return [token](net::Fact const& fact) {
		return std::holds_alternative<net::Ready>(fact) && std::get<net::Ready>(fact).token == token;
	};
}

/** Waits for a fact satisfying `wanted`, for at most two seconds. */
template<class F>
[[nodiscard]] auto await_fact(net::Poller& poller, F wanted) -> bool {
	auto const deadline = within(2000ms);
	while (net::Clock::now() < deadline) {
		auto const facts = poller.wait_until(deadline);
		if (!facts) {
			return false;
		}
		if (std::ranges::any_of(facts->view(), wanted)) {
			return true;
		}
	}
	return false;
}

struct Pair {
	net::Socket client;
	net::Socket server;
};

constexpr std::uint64_t listener_token = 1;
constexpr std::uint64_t server_token = 2;

[[nodiscard]] auto connected_pair(net::Poller& poller) -> std::optional<Pair> {
	auto listener = net::Listener::open(net::Endpoint{.address = net::loopback, .port = 0});
	if (!listener) {
		return std::nullopt;
	}
	auto client = net::Socket::connect(net::Endpoint{.address = net::loopback, .port = listener->port()});
	if (!client || !poller.watch(*listener, listener_token) || !await_fact(poller, ready_on(listener_token))) {
		return std::nullopt;
	}
	auto accepted = listener->accept();
	if (!accepted || !*accepted) {
		return std::nullopt;
	}
	return Pair{.client = std::move(*client), .server = std::move(**accepted)};
}

/** Receives from `socket` until it reports something other than WouldBlock, waiting on its readiness. */
[[nodiscard]] auto receive_next(net::Poller& poller, net::Socket& socket, std::span<char> into) -> net::Received {
	auto const deadline = within(2000ms);
	for (;;) {
		auto received = socket.receive(into);
		if (!std::holds_alternative<net::WouldBlock>(received) || net::Clock::now() >= deadline) {
			return received;
		}
		if (!poller.watch(socket, server_token, net::Interest::Read) || !poller.wait_until(deadline)) {
			return received;
		}
	}
}

auto classification_is_the_policy(t::Context& ctx) -> void {
	auto const retry = [](net::Cause cause) {
		return net::NetError{.stage = net::Stage::Accept, .cause = cause, .code = 0}.retry();
	};
	using enum engine::core::Retry;
	ctx.expect_eq(retry(net::Cause::Exhausted), Transient);
	ctx.expect_eq(retry(net::Cause::AddressInUse), Transient);
	ctx.expect_eq(retry(net::Cause::Refused), Transient);
	ctx.expect_eq(retry(net::Cause::Denied), Permanent);
	ctx.expect_eq(retry(net::Cause::Invalid), Permanent);
}

auto connecting_to_a_closed_port_is_refused(t::Context& ctx) -> void {
	auto port = std::uint16_t{0};
	{
		auto const listener = net::Listener::open(net::Endpoint{.address = net::loopback, .port = 0});
		if (!ctx.expect(listener.has_value(), "Listener::open succeeds")) {
			return;
		}
		port = listener->port();
	}
	auto const client = net::Socket::connect(net::Endpoint{.address = net::loopback, .port = port});
	if (ctx.expect(!client.has_value(), "connect to closed port fails")) {
		ctx.expect_eq(client.error().stage, net::Stage::Connect);
		ctx.expect_eq(client.error().cause, net::Cause::Refused);
		ctx.expect_eq(client.error().retry(), engine::core::Retry::Transient);
	}
}

/** Bytes sent in random pieces arrive whole and in order, however the kernel splits them. */
auto bytes_arrive_intact(t::Context& ctx, std::uint64_t seed) -> void {
	auto poller = net::Poller::open();
	if (!ctx.expect(poller.has_value(), "Poller::open succeeds")) {
		return;
	}
	auto pair = connected_pair(*poller);
	if (!pair) {
		ctx.fail("connected_pair succeeds");
		return;
	}
	auto rng = t::generator(seed);
	auto sent_bytes = std::string(std::size_t{1} << 18U, '\0');
	std::ranges::generate(sent_bytes, [&rng] { return static_cast<char>(rng() & 0xffU); });
	auto received_bytes = std::string{};
	auto sent = std::size_t{0};
	auto buffer = std::array<char, 9000>{};
	auto const deadline = within(10000ms);
	while (received_bytes.size() < sent_bytes.size() && net::Clock::now() < deadline) {
		if (sent < sent_bytes.size()) {
			auto const piece = std::min<std::size_t>(1 + (rng() % 20000), sent_bytes.size() - sent);
			auto const outcome = pair->client.send(std::span{sent_bytes}.subspan(sent, piece));
			if (std::holds_alternative<net::Transferred>(outcome)) {
				sent += std::get<net::Transferred>(outcome).count;
			} else if (std::holds_alternative<net::Broken>(outcome)) {
				ctx.fail("client send returned Broken unexpectedly");
				return;
			}
		}
		auto const into = std::span{buffer}.first(1 + (rng() % buffer.size()));
		auto const received = pair->server.receive(into);
		if (std::holds_alternative<net::Transferred>(received)) {
			auto const arrived = into.first(std::get<net::Transferred>(received).count);
			received_bytes.append(arrived.begin(), arrived.end());
		} else if (std::holds_alternative<net::WouldBlock>(received)) {
			if (!ctx.expect(poller->watch(pair->server, server_token, net::Interest::Read).has_value() &&
			                    poller->wait_until(within(5ms)).has_value(),
			                "poller watch/wait succeeds")) {
				return;
			}
		} else {
			ctx.fail("server receive ended before all bytes arrived");
			return;
		}
	}
	ctx.expect_eq(received_bytes.size(), sent_bytes.size());
	ctx.expect(received_bytes == sent_bytes, "received bytes match sent bytes");
}

auto an_empty_socket_would_block(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	auto pair = poller ? connected_pair(*poller) : std::nullopt;
	if (!pair) {
		ctx.fail("connected_pair succeeds");
		return;
	}
	auto buffer = std::array<char, 16>{};
	ctx.expect(std::holds_alternative<net::WouldBlock>(pair->server.receive(buffer)), "empty socket returns WouldBlock");
}

auto a_half_close_reads_as_end_of_stream_after_the_data(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	auto pair = poller ? connected_pair(*poller) : std::nullopt;
	if (!pair) {
		ctx.fail("connected_pair succeeds");
		return;
	}
	constexpr std::string_view farewell = "bye";
	if (!ctx.expect(pair->client.send(farewell) == net::Sent{net::Transferred{.count = farewell.size()}},
	                "farewell sent completely")) {
		return;
	}
	pair->client.shut_write();
	auto buffer = std::array<char, 16>{};
	auto const first = receive_next(*poller, pair->server, buffer);
	auto const second = receive_next(*poller, pair->server, buffer);
	ctx.expect(first == net::Received{net::Transferred{.count = farewell.size()}}, "first receive reads farewell");
	ctx.expect_eq(std::string_view{buffer.data(), farewell.size()}, farewell);
	ctx.expect(std::holds_alternative<net::EndOfStream>(second), "second receive reports EndOfStream");
}

auto an_aborted_peer_reads_as_broken(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	auto pair = poller ? connected_pair(*poller) : std::nullopt;
	if (!pair) {
		ctx.fail("connected_pair succeeds");
		return;
	}
	std::move(pair->client).abort();
	auto buffer = std::array<char, 16>{};
	ctx.expect(std::holds_alternative<net::Broken>(receive_next(*poller, pair->server, buffer)),
	           "aborted peer reads as Broken");
}

auto a_send_to_a_reset_peer_is_broken_without_a_signal(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	auto pair = poller ? connected_pair(*poller) : std::nullopt;
	if (!pair) {
		ctx.fail("connected_pair succeeds");
		return;
	}
	std::move(pair->client).abort();
	auto buffer = std::array<char, 16>{};
	std::ignore = receive_next(*poller, pair->server, buffer);
	// Writing to a reset connection raises SIGPIPE unless the socket suppresses it; the process must survive.
	constexpr std::string_view payload = "after the reset";
	auto broken = false;
	for (auto attempt = 0; attempt < 4 && !broken; ++attempt) {
		broken = std::holds_alternative<net::Broken>(pair->server.send(payload));
	}
	ctx.expect(broken, "send to reset peer reports Broken without raising SIGPIPE");
}

auto a_wait_ends_at_its_deadline(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	if (!ctx.expect(poller.has_value(), "Poller::open succeeds")) {
		return;
	}
	auto const started = net::Clock::now();
	auto const deadline = started + 50ms;
	auto const facts = poller->wait_until(deadline);
	auto const past = poller->wait_until(started);
	if (ctx.expect(facts.has_value(), "wait_until deadline succeeds")) {
		ctx.expect_eq(facts->count, std::size_t{0});
	}
	ctx.expect(net::Clock::now() >= deadline, "wait reached deadline");
	if (ctx.expect(past.has_value(), "wait_until past deadline succeeds")) {
		ctx.expect_eq(past->count, std::size_t{0});
	}
}

auto wakes_between_waits_coalesce(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	if (!ctx.expect(poller.has_value(), "Poller::open succeeds")) {
		return;
	}
	poller->waker().wake();
	poller->waker().wake();
	auto const facts = poller->wait_until(within(1000ms));
	auto const after = poller->wait_until(within(20ms));
	auto const woken = [](net::Fact const& fact) { return std::holds_alternative<net::Woken>(fact); };
	if (ctx.expect(facts.has_value(), "wait returns woken fact")) {
		ctx.expect_eq(std::ranges::count_if(facts->view(), woken), std::ptrdiff_t{1});
	}
	if (ctx.expect(after.has_value(), "follow-up wait succeeds")) {
		ctx.expect_eq(after->count, std::size_t{0});
	}
}

auto a_mailbox_delivers_in_order_within_its_bound(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	if (!ctx.expect(poller.has_value(), "Poller::open succeeds")) {
		return;
	}
	auto mailbox = net::Mailbox<int, 4>{poller->waker()};
	auto const poster = net::Poster<int, 4>{mailbox};
	for (auto value = 0; value < 4; ++value) {
		ctx.expect_eq(poster.post(value), net::Posted::Accepted);
	}
	ctx.expect_eq(poster.post(4), net::Posted::Full);
	ctx.expect(await_fact(*poller, [](net::Fact const& fact) { return std::holds_alternative<net::Woken>(fact); }),
	           "posting wakes poller");
	auto drained = std::vector<int>{};
	mailbox.drain([&](int value) {
		drained.push_back(value);
		// A handler may post: the message waits for the next drain, and the owner is woken for it.
		if (value == 0) {
			ctx.expect_eq(poster.post(10), net::Posted::Accepted);
		}
	});
	ctx.expect_eq(drained, std::vector{0, 1, 2, 3});
	ctx.expect(await_fact(*poller, [](net::Fact const& fact) { return std::holds_alternative<net::Woken>(fact); }),
	           "re-entrant post wakes poller");
	drained.clear();
	mailbox.drain([&](int value) { drained.push_back(value); });
	ctx.expect_eq(drained, std::vector{10});
}

auto worker_delivery_survives_backpressure_and_shutdown(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	if (!ctx.expect(poller.has_value(), "Poller::open succeeds")) { return; }
	auto mailbox = net::Mailbox<int, 1>{poller->waker()};
	auto const woken = [](net::Fact const& fact) { return std::holds_alternative<net::Woken>(fact); };
	auto received = std::vector<int>{};
	auto const record = [&](int value) { received.push_back(value); };
	{
		auto worker = engine::thread_pool::DedicatedWorker<int, 1>{
		    [poster = net::Poster<int, 1>{mailbox}](std::span<int> commands, std::stop_token const& stop) {
			    for (auto i = 0; i < commands.front(); ++i) { poster.post_until_stopped(i, stop); }
			    return engine::thread_pool::WorkerState::Idle;
		    }};
		constexpr auto count = 256;
		worker.post(count);
		for (auto expected = 0; expected < count; ++expected) {
			if (!ctx.expect(await_fact(*poller, woken), "next worker message wakes reactor")) { return; }
			mailbox.drain(record);
		}
		ctx.expect(std::ranges::equal(received, std::views::iota(0, count)), "every message arrives once in order");
		received.clear();
		worker.post(2);
		if (!ctx.expect(await_fact(*poller, woken), "worker filled the mailbox")) { return; }
		// No subsequent drain is possible during teardown. Joining must interrupt the second post.
	}
	mailbox.drain(record);
	ctx.expect_eq(received, std::vector{0});
}

auto rewatching_an_armed_socket_reports_readiness(t::Context& ctx) -> void {
	auto poller = net::Poller::open();
	auto pair = poller ? connected_pair(*poller) : std::nullopt;
	if (!pair) {
		ctx.fail("connected_pair succeeds");
		return;
	}
	if (!ctx.expect(poller->watch(pair->server, server_token, net::Interest::Read).has_value(), "initial watch succeeds") ||
	    !ctx.expect(poller->watch(pair->server, server_token, net::Interest::ReadWrite).has_value(), "re-watch succeeds")) {
		return;
	}
	ctx.expect(await_fact(*poller, ready_on(server_token)), "re-watched socket reports readiness");
}

auto stop_signals_arrive_first_in_the_batch(t::Context& ctx, net::StopSignal signal) -> void {
	auto poller = net::Poller::open();
	if (!ctx.expect(poller.has_value() && poller->stop_on_signals().has_value(), "poller listens for stop signals")) {
		return;
	}
	poller->waker().wake();
	net::raise_stop(signal);
	auto const facts = poller->wait_until(within(1000ms));
	if (ctx.expect(facts.has_value(), "wait receives signal batch") && ctx.expect_ge(facts->count, std::size_t{1})) {
		ctx.expect(std::holds_alternative<net::StopRequested>(facts->view().front()),
		           "StopRequested arrives first in batch");
	}
}

}

auto main(int argc, char** argv) -> int {
	return t::run(argc, argv, "net",
	              {
	                  t::test("retryability_classification", classification_is_the_policy),
	                  t::test("connecting_to_closed_port_refused", connecting_to_a_closed_port_is_refused),
	                  t::test("bytes_arrive_intact_seed_1", [](t::Context& ctx) { bytes_arrive_intact(ctx, 1); }),
	                  t::test("bytes_arrive_intact_seed_2", [](t::Context& ctx) { bytes_arrive_intact(ctx, 2); }),
	                  t::test("empty_socket_would_block", an_empty_socket_would_block),
	                  t::test("half_close_reads_end_of_stream", a_half_close_reads_as_end_of_stream_after_the_data),
	                  t::test("aborted_peer_reads_broken", an_aborted_peer_reads_as_broken),
	                  t::test("send_to_reset_peer_broken_without_sigpipe", a_send_to_a_reset_peer_is_broken_without_a_signal),
	                  t::test("wait_ends_at_deadline", a_wait_ends_at_its_deadline),
	                  t::test("wakes_between_waits_coalesce", wakes_between_waits_coalesce),
	                  t::test("mailbox_delivers_in_order_within_bound", a_mailbox_delivers_in_order_within_its_bound),
	                  t::test("worker_delivery_survives_backpressure_and_shutdown", worker_delivery_survives_backpressure_and_shutdown),
	                  t::test("rewatching_armed_socket_reports_readiness", rewatching_an_armed_socket_reports_readiness),
	                  t::test("sigterm_arrives_first_in_batch",
	                          [](t::Context& ctx) { stop_signals_arrive_first_in_the_batch(ctx, net::StopSignal::Terminate); }),
	                  t::test("sigint_arrives_first_in_batch",
	                          [](t::Context& ctx) { stop_signals_arrive_first_in_the_batch(ctx, net::StopSignal::Interrupt); }),
	              });
}
