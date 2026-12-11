// SPDX-License-Identifier: AGPL-3.0-only
module;

// Stop signals and kill(2) for the process-directed test double.
#include <csignal>
#include <unistd.h>

export module engine.net:poller;

import std;
import engine.core;
import :error;
import :fact;
import :socket;
import :wait;

namespace engine::net {

/** Cross-thread wake capability borrowing its poller; the poller outlives every thread holding a waker. */
export class Waker {
public:
	auto wake() const noexcept -> void {
		net::wake(target_);
	}

private:
	explicit Waker(int target) : target_{target} {}

	/* SAFETY: descriptor borrowed from the poller, which outlives every waker it hands out */
	int target_;
	friend class Poller;
};

/** Owner-driven readiness poller: registers one-shot token interests, waits until a deadline, returns typed facts. */
export class Poller {
public:
	[[nodiscard]] static auto open() -> core::Result<Poller, NetError> {
		return Queue::open().transform([](Queue&& queue) { return Poller{std::move(queue)}; });
	}

	[[nodiscard]] auto watch(Socket const& socket, std::uint64_t token, Interest interest) -> core::Result<void, NetError> {
		core::invariant(token < token_limit);
		return queue_.watch(socket.fd_.get(), token, interest);
	}

	[[nodiscard]] auto watch(Listener const& listener, std::uint64_t token) -> core::Result<void, NetError> {
		core::invariant(token < token_limit);
		return queue_.watch(listener.fd_.get(), token, Interest::Read);
	}

	[[nodiscard]] auto stop_on_signals() -> core::Result<void, NetError> {
		return queue_.subscribe_stop();
	}

	/** Blocks until a fact or `deadline`, placing any `StopRequested` facts first in the returned batch. */
	[[nodiscard]] auto wait_until(std::optional<Deadline> deadline) -> core::Result<Facts, NetError> {
		auto facts = queue_.wait_until(deadline);
		if (facts) {
			auto const items = std::span{facts->items}.first(facts->count);
			std::ignore = std::ranges::partition(items, [](Fact const& fact) { return std::holds_alternative<StopRequested>(fact); });
		}
		return facts;
	}

	[[nodiscard]] auto waker() const -> Waker {
		return Waker{queue_.wake_target()};
	}

private:
	explicit Poller(Queue queue) : queue_{std::move(queue)} {}

	Queue queue_;
};

export enum class StopSignal : std::uint8_t { Interrupt, Terminate };

/** Process-directed SIGINT/SIGTERM test double (darwin EVFILT_SIGNAL ignores thread-directed raises of SIG_IGN). */
export auto raise_stop(StopSignal signal) -> void {
	switch (signal) {
	case StopSignal::Interrupt:
		std::ignore = ::kill(::getpid(), SIGINT);
		return;
	case StopSignal::Terminate:
		std::ignore = ::kill(::getpid(), SIGTERM);
		return;
	}
}

}
