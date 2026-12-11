// SPDX-License-Identifier: AGPL-3.0-only
export module engine.net:fact;

import std;

namespace engine::net {

export using Clock = std::chrono::steady_clock;
export using Deadline = Clock::time_point;

/** One-shot socket interest; re-armed after its fact arrives. */
export enum class Interest : std::uint8_t { Read, Write, ReadWrite };

export enum class Direction : std::uint8_t { Readable, Writable };

/** Readiness hint for `token`; callers retry I/O to observe truth, so stale facts are benign. */
export struct Ready {
	std::uint64_t token;
	Direction direction;
	[[nodiscard]] constexpr auto operator==(Ready const&) const -> bool = default;
};

export struct StopRequested {
	[[nodiscard]] constexpr auto operator==(StopRequested const&) const -> bool = default;
};

export struct Woken {
	[[nodiscard]] constexpr auto operator==(Woken const&) const -> bool = default;
};

/** Owner tokens stay below this bound; backend-internal descriptors use tokens at and above it. */
export inline constexpr std::uint64_t token_limit = std::uint64_t{1} << 63U;

export using Fact = std::variant<StopRequested, Woken, Ready>;

/**
 * Stack-allocated batch capacity returned by one `Poller::wait_until` call.
 * @limitKind provisional
 * @owner unsafe/net/fact.cc
 * @unit readiness facts
 * @scope per-wait readiness batch (`Facts::items`)
 * @guards Stack frame footprint of `Facts` while amortizing `kevent64`/`io_uring_enter` syscalls across active connections.
 * @measure Distribution of ready facts per wait iteration at peak concurrency (`c = 64`) on the Linux `io_uring` reactor.
 * @origin pre-existing reactor readiness batch size
 * @recorded 2026-12-09
 */
export inline constexpr std::size_t max_facts = 64;

export struct Facts {
	std::array<Fact, max_facts> items;
	std::size_t count;

	[[nodiscard]] auto view() const -> std::span<Fact const> {
		return std::span{items}.first(count);
	}
};

}
