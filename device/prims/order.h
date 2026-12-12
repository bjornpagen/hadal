// SPDX-License-Identifier: AGPL-3.0-only
//
// Memory order across SMs and across the two cards. Across SMs of one card: weak stores, then a release (a store or
// a counter increment at gpu scope); the consumer polls with acquire loads and `nanosleep` backoff. Across cards:
// push, never pull. A card stores weakly into its own receive slots in the peer's memory and then releases one
// single-writer epoch flag at system scope; the peer polls its own memory. One release per item, never per element;
// no peer atomics.
#pragma once

#if defined(__CUDA_ARCH__)
#include "prims/isa.h"
#include "prims/memory.h"
#include "prims/sync.h"
#endif

namespace engine::device::prims {

namespace nvlink {
struct PeerWitnessGrant;
}

/** Non-forgeable zero-overhead witness proving a peer's NVLink4 release was observed via `ld.acquire.sys`. */
class [[nodiscard]] PeerArrived {
	constexpr PeerArrived() noexcept = default;
	friend struct PeerInbox;
	friend struct nvlink::PeerWitnessGrant;

public:
	constexpr PeerArrived(PeerArrived const&) noexcept = default;
	constexpr auto operator=(PeerArrived const&) noexcept -> PeerArrived& = default;
};

/** Non-forgeable zero-overhead witness proving prior peer stores were published via `st.release.sys`. */
class [[nodiscard]] PeerDrained {
	constexpr PeerDrained() noexcept = default;
	friend struct PeerOutbox;
	friend struct nvlink::PeerWitnessGrant;

public:
	constexpr PeerDrained(PeerDrained const&) noexcept = default;
	constexpr auto operator=(PeerDrained const&) noexcept -> PeerDrained& = default;
};

#if defined(__CUDA_ARCH__)

static_assert(available(isa::scoped_memory_order) && available(isa::scoped_fence));

/** Who must observe the ordering: the SMs of this card, or the whole system (the peer card and the host). */
enum class Scope : unsigned char { Gpu, System };

/** An acquire load of a 64-bit word at `scope`: later loads see everything released before the value was stored. */
template<Scope scope>
[[nodiscard]] __attribute__((device)) inline auto load_acquire(unsigned long long const* word) -> unsigned long long {
	unsigned long long value = 0;
	// Why ptx: scoped acquire and release exist only as ptx qualifiers.
	if constexpr (scope == Scope::Gpu) {
		asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(word) : "memory");
	} else {
		asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(word) : "memory");
	}
	return value;
}

/** A release store of a 64-bit word at `scope`: everything this thread stored before is visible to an acquirer. */
template<Scope scope>
__attribute__((device)) inline void store_release(unsigned long long* word, unsigned long long value) {
	if constexpr (scope == Scope::Gpu) {
		asm volatile("st.release.gpu.global.u64 [%0], %1;" : : "l"(word), "l"(value) : "memory");
	} else {
		asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(word), "l"(value) : "memory");
	}
}

// The weaker forms below exist so the cross-card flag microbenchmark can measure what release and acquire cost against
// them: a relaxed store and load, ordered by explicit sequentially consistent fences (the fence-then-flag
// protocol). The engine's own protocols use `store_release` and `load_acquire`, one release per item.

/** A relaxed (morally strong, unordered) store of a 64-bit word at `scope`. */
template<Scope scope>
__attribute__((device)) inline void store_relaxed(unsigned long long* word, unsigned long long value) {
	if constexpr (scope == Scope::Gpu) {
		asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" : : "l"(word), "l"(value) : "memory");
	} else {
		asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(word), "l"(value) : "memory");
	}
}

/** A relaxed (morally strong, unordered) load of a 64-bit word at `scope`. */
template<Scope scope>
[[nodiscard]] __attribute__((device)) inline auto load_relaxed(unsigned long long const* word) -> unsigned long long {
	unsigned long long value = 0;
	if constexpr (scope == Scope::Gpu) {
		asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(word) : "memory");
	} else {
		asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(word) : "memory");
	}
	return value;
}

/** A sequentially consistent fence at `scope`: orders this thread's accesses before it against those after. */
template<Scope scope>
__attribute__((device)) inline void fence_sc() {
	if constexpr (scope == Scope::Gpu) {
		asm volatile("fence.sc.gpu;" : : : "memory");
	} else {
		asm volatile("fence.sc.sys;" : : : "memory");
	}
}

/** A release increment of a counter on this card: many producers, each publishing its own work. */
__attribute__((device)) inline void release_add(unsigned* counter, unsigned amount) {
	asm volatile("red.release.gpu.global.add.u32 [%0], %1;" : : "l"(counter), "r"(amount) : "memory");
}

/** Adds to a counter on this card and returns its previous value; relaxed: it orders nothing else. */
[[nodiscard]] __attribute__((device)) inline auto fetch_add(unsigned* counter, unsigned amount) -> unsigned {
	unsigned before = 0;
	asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(before) : "l"(counter), "r"(amount) : "memory");
	return before;
}

/** Adds to a 32-bit count on this card; relaxed, and commutative, so the order of the adds cannot show. */
__attribute__((device)) inline void count(unsigned* total, unsigned amount) {
	asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" : : "l"(total), "r"(amount) : "memory");
}

/** Adds to a 64-bit total on this card; relaxed, and commutative, so the order of the adds cannot show. */
__attribute__((device)) inline void accumulate(unsigned long long* total, unsigned long long amount) {
	asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" : : "l"(total), "l"(amount) : "memory");
}

/** An acquire load of a 32-bit counter on this card. */
[[nodiscard]] __attribute__((device)) inline auto load_acquire(unsigned const* counter) -> unsigned {
	unsigned value = 0;
	asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(counter) : "memory");
	return value;
}

/**
 * Exponential `nanosleep` backoff for cross-SM and cross-card acquire polling (`await_count`, `EpochReader::await`,
 * and NVLink4 local sentinel polling).
 * @limitKind provisional
 * @owner device/prims/order.h
 * @unit nanoseconds
 * @scope cross-SM and NVLink4 spin-wait backoff schedule
 * @guards L2/NVLink4 read contention and warp issue-slot starvation versus cross-SM/cross-card wakeup latency.
 * @measure Live 2x RTX 3090 NVLink4 flag round-trip and L2 contention microbenchmarks sweeping first_ns/ceiling_ns.
 * @origin pre-existing cross-SM/NVLink4 backoff estimate
 * @recorded 2026-12-09
 */
inline constexpr Backoff remote_backoff = {.first_ns = 64, .ceiling_ns = 1024};

/** Waits until a counter on this card reaches `target`. */
__attribute__((device)) inline void await_count(unsigned const* counter, unsigned target, Backoff backoff) {
	unsigned sleep = backoff.first_ns;
	while (load_acquire(counter) < target) {
		nanosleep(sleep);
		sleep = sleep * 2U < backoff.ceiling_ns ? sleep * 2U : backoff.ceiling_ns;
	}
}

/**
 * The writing end of a single-writer flag at `scope`: epochs only grow (64 bits never wrap), so one release store
 * of the item's epoch publishes everything stored before it.
 */
template<Scope scope>
struct EpochWriter {
	unsigned long long* flag;

	__attribute__((device)) void publish(unsigned long long epoch) const {
		store_release<scope>(flag, epoch);
	}
};

/** The reading end of a single-writer flag: the reader's own memory, polled with acquire loads. */
template<Scope scope>
struct EpochReader {
	unsigned long long const* flag;

	/** Waits until the writer has published `epoch` or later. */
	__attribute__((device)) void await(unsigned long long epoch, Backoff backoff) const {
		unsigned sleep = backoff.first_ns;
		while (load_acquire<scope>(flag) < epoch) {
			nanosleep(sleep);
			sleep = sleep * 2U < backoff.ceiling_ns ? sleep * 2U : backoff.ceiling_ns;
		}
	}
};

// One weak 128-bit write per chunk. The designated publisher releases the tile after the participating lanes converge.
__attribute__((device, always_inline)) inline void store_peer(Chunk* destination, Chunk value) {
	static_assert(ptx_isa >= 74 && sm >= 80);
	asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
	             :
	             : "l"(destination), "r"(value.word[0]), "r"(value.word[1]), "r"(value.word[2]), "r"(value.word[3])
	             : "memory");
}

/**
 * This card's receive slots in the peer's memory and the peer's flag for them. It can only be stored to: the peer
 * never pulls, and this card never reads across the link.
 */
struct PeerOutbox {
	Chunk* slots;
	EpochWriter<Scope::System> flag;

	/** A weak store of one chunk into slot `index`; ordered for the peer by the next `publish`. */
	__attribute__((device)) void push(unsigned index, Chunk value) const {
		store_peer(slots + index, value);
	}

	/** Releases every chunk this thread pushed, as item `epoch`. */
	[[nodiscard]] __attribute__((device)) auto publish(unsigned long long epoch) const -> PeerDrained {
		flag.publish(epoch);
		return PeerDrained{};
	}
};

/** The peer's receive slots in this card's memory, read only with a `PeerArrived` witness from `await`. */
struct PeerInbox {
	Chunk const* slots;
	EpochReader<Scope::System> flag;

	[[nodiscard]] __attribute__((device)) auto await(unsigned long long epoch, Backoff backoff) const -> PeerArrived {
		flag.await(epoch, backoff);
		return PeerArrived{};
	}

	/** Slot `index`, read once: evict-first, structurally gated on `PeerArrived`. */
	[[nodiscard]] __attribute__((device)) auto read(unsigned index, Policy<Eviction::First> policy, PeerArrived) const -> Chunk {
		return load(slots + index, policy);
	}
};

#endif

}
