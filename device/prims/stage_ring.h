// SPDX-License-Identifier: AGPL-3.0-only
//
// The phase arithmetic of a multi-stage ring guarded by two mbarriers per stage, "full" (the copy landed) and
// "empty" (every consumer is done). Pure constexpr, so the host proves the protocol on a model of the barrier and the
// device ring uses the very same cursor.
//
// An mbarrier's phase k completes when its expected arrivals are in; `test_wait.parity p` succeeds exactly when the
// phase with parity p is complete, i.e. while the barrier's current phase has the other parity. The n-th use of a
// stage (n counting from 0) waits for phase n of its full barrier, so consumers wait on parity n mod 2; the producer
// refilling it waits for phase n - 1 of its empty barrier, parity (n + 1) mod 2, which for n = 0 names the phase
// before the first and succeeds at once.
#pragma once

namespace engine::device::prims {

/** A position in a ring of `stages` stages: which stage, and the parity of its current use. */
template<int stages_>
struct StageCursor {
	static constexpr int stages = stages_;
	static_assert(stages >= 2, "a ring of one stage is a lock step, not a pipeline");

	unsigned stage;
	unsigned parity;

	[[nodiscard]] static constexpr auto start() -> StageCursor {
		return {.stage = 0, .parity = 0};
	}

	/** The next stage; the parity flips each time the ring wraps. */
	[[nodiscard]] constexpr auto next() const -> StageCursor {
		bool const wraps = stage + 1 == static_cast<unsigned>(stages);
		return {.stage = wraps ? 0U : stage + 1, .parity = wraps ? parity ^ 1U : parity};
	}

	/** The parity a consumer waits on in the stage's full barrier. */
	[[nodiscard]] constexpr auto full_parity() const -> unsigned {
		return parity;
	}

	/** The parity the producer waits on in the stage's empty barrier before refilling it. */
	[[nodiscard]] constexpr auto empty_parity() const -> unsigned {
		return parity ^ 1U;
	}

	[[nodiscard]] constexpr auto operator==(StageCursor const&) const -> bool = default;
};

/** Device- and host-safe rvalue cast for move-only typestate tokens without pulling in standard headers. */
template<class T>
[[nodiscard]] constexpr auto move(T& value) noexcept -> T&& {
	return static_cast<T&&>(value);
}

template<int stages_, unsigned fill_arrivals_, unsigned drain_arrivals_>
struct StageRing;

/** Move-only write ticket granted by `StageRing::acquire_write`; holds only `(stage, parity)` (0 extra registers). */
template<int stages_>
class [[nodiscard]] WriteTicket {
public:
	static constexpr int stages = stages_;
	WriteTicket(WriteTicket const&) = delete;
	auto operator=(WriteTicket const&) -> WriteTicket& = delete;
	constexpr WriteTicket(WriteTicket&&) noexcept = default;
	constexpr auto operator=(WriteTicket&&) noexcept -> WriteTicket& = default;

	[[nodiscard]] constexpr auto stage() const -> unsigned { return inner_.stage; }

private:
	explicit constexpr WriteTicket(StageCursor<stages_> inner) noexcept : inner_{inner} {}
	template<int, unsigned, unsigned>
	friend struct StageRing;

	StageCursor<stages_> inner_;
};

/** Move-only producer cursor with no public `.next()`; advances only through `acquire_write` -> `commit_filled`. */
template<int stages_>
class [[nodiscard]] ProducerCursor {
public:
	static constexpr int stages = stages_;
	ProducerCursor(ProducerCursor const&) = delete;
	auto operator=(ProducerCursor const&) -> ProducerCursor& = delete;
	constexpr ProducerCursor(ProducerCursor&&) noexcept = default;
	constexpr auto operator=(ProducerCursor&&) noexcept -> ProducerCursor& = default;

	[[nodiscard]] static constexpr auto start() -> ProducerCursor { return ProducerCursor{StageCursor<stages_>::start()}; }

private:
	explicit constexpr ProducerCursor(StageCursor<stages_> inner) noexcept : inner_{inner} {}
	template<int, unsigned, unsigned>
	friend struct StageRing;

	StageCursor<stages_> inner_;
};

/** Move-only read ticket granted by `StageRing::acquire_read`; holds only `(stage, parity)` (0 extra registers). */
template<int stages_>
class [[nodiscard]] ReadTicket {
public:
	static constexpr int stages = stages_;
	ReadTicket(ReadTicket const&) = delete;
	auto operator=(ReadTicket const&) -> ReadTicket& = delete;
	constexpr ReadTicket(ReadTicket&&) noexcept = default;
	constexpr auto operator=(ReadTicket&&) noexcept -> ReadTicket& = default;

	[[nodiscard]] constexpr auto stage() const -> unsigned { return inner_.stage; }

private:
	explicit constexpr ReadTicket(StageCursor<stages_> inner) noexcept : inner_{inner} {}
	template<int, unsigned, unsigned>
	friend struct StageRing;

	StageCursor<stages_> inner_;
};

/** Move-only consumer cursor with no public `.next()`; advances only through `acquire_read` -> `release_drained_warp`. */
template<int stages_>
class [[nodiscard]] ConsumerCursor {
public:
	static constexpr int stages = stages_;
	ConsumerCursor(ConsumerCursor const&) = delete;
	auto operator=(ConsumerCursor const&) -> ConsumerCursor& = delete;
	constexpr ConsumerCursor(ConsumerCursor&&) noexcept = default;
	constexpr auto operator=(ConsumerCursor&&) noexcept -> ConsumerCursor& = default;

	[[nodiscard]] static constexpr auto start() -> ConsumerCursor { return ConsumerCursor{StageCursor<stages_>::start()}; }

private:
	explicit constexpr ConsumerCursor(StageCursor<stages_> inner) noexcept : inner_{inner} {}
	template<int, unsigned, unsigned>
	friend struct StageRing;

	StageCursor<stages_> inner_;
};

static_assert(sizeof(ProducerCursor<3>) == sizeof(StageCursor<3>) && sizeof(WriteTicket<3>) == sizeof(StageCursor<3>) &&
              sizeof(ConsumerCursor<3>) == sizeof(StageCursor<3>) && sizeof(ReadTicket<3>) == sizeof(StageCursor<3>));

/** The storage of a ring's barriers: a full and an empty mbarrier (8 bytes each) per stage, in the kernel's layout. */
template<int stages>
struct StageBarriers {
	alignas(8) unsigned long long full[stages];
	alignas(8) unsigned long long empty[stages];
};

}
