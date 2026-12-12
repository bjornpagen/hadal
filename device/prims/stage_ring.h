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

// Equal stage counts do not imply equal arrival obligations. Only the matching ring can grant and retire a ticket.
template<int stages, unsigned fill, unsigned drain>
class StageProtocol {
	static_assert(fill > 0U && drain > 0U);
	using Cursor = StageCursor<stages>;
	enum class Role : unsigned char { Producer, Consumer, Write, Read };

	template<Role role>
	class [[nodiscard]] Capability {
		friend struct StageRing<stages, fill, drain>;
		static constexpr bool is_cursor = role == Role::Producer || role == Role::Consumer;
		Cursor inner_;
		explicit constexpr Capability(Cursor inner) noexcept : inner_{inner} {}

	public:
		constexpr Capability(Capability&&) noexcept = default;
		constexpr auto operator=(Capability&&) noexcept -> Capability& = default;

		[[nodiscard]] static constexpr auto start() -> Capability requires is_cursor { return Capability{Cursor::start()}; }
		[[nodiscard]] constexpr auto stage() const -> unsigned requires (!is_cursor) { return inner_.stage; }
	};

public:
	using Producer = Capability<Role::Producer>;
	using Consumer = Capability<Role::Consumer>;
	using Write = Capability<Role::Write>;
	using Read = Capability<Role::Read>;
	static_assert(sizeof(Producer) == sizeof(Cursor) && sizeof(Consumer) == sizeof(Cursor) &&
	              sizeof(Write) == sizeof(Cursor) && sizeof(Read) == sizeof(Cursor));
};

/** The storage of a ring's barriers: a full and an empty mbarrier (8 bytes each) per stage, in the kernel's layout. */
template<int stages>
struct StageBarriers {
	alignas(8) unsigned long long full[stages];
	alignas(8) unsigned long long empty[stages];
};

}
