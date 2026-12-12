// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "prims/order.h"

namespace engine::device::prims {

// Only a system-scope release can certify publication of the preceding peer stores.
class [[nodiscard]] PeerDrained {
	constexpr PeerDrained() noexcept = default;

#if defined(__CUDA_ARCH__)
public:
	[[nodiscard]] __attribute__((device)) static auto publish(unsigned long long* flag, unsigned long long epoch) -> PeerDrained {
		store_release<Scope::System>(flag, epoch);
		return PeerDrained{};
	}

	// Only the publisher touches the sentinel after all participating lanes converge.
	[[nodiscard]] __attribute__((device, always_inline)) static auto publish(unsigned* flag, unsigned generation) -> PeerDrained {
		asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(flag), "r"(generation) : "memory");
		return PeerDrained{};
	}
#endif
};

class [[nodiscard]] PeerArrived {
	constexpr PeerArrived() noexcept = default;

#if defined(__CUDA_ARCH__)
public:
	[[nodiscard]] __attribute__((device)) static auto await(unsigned long long const* flag, unsigned long long epoch) -> PeerArrived {
		EpochReader<Scope::System>{.flag = flag}.await(epoch, remote_backoff);
		return PeerArrived{};
	}

	// A 32-bit generation may wrap. Consecutive exchanges are less than half a cycle apart.
	[[nodiscard]] __attribute__((device)) static auto await(unsigned const* flag, unsigned expected) -> PeerArrived {
		remote_backoff.wait_while([&] {
			unsigned seen = 0;
			asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(flag) : "memory");
			return static_cast<int>(seen - expected) < 0;
		});
		return PeerArrived{};
	}

	// The first warp acquires each producer's word. The CTA barrier transfers those acquires to every reader.
	template<unsigned Tiles, decltype(sizeof(0)) Stride, class Sync>
	[[nodiscard]] __attribute__((device, always_inline)) static auto
	await_tiles(unsigned const* flags, unsigned expected, unsigned tid, Sync& sync) -> PeerArrived {
		static_assert(Tiles >= 1 && Tiles <= 32 && Stride > 0);
		if (tid < Tiles) {
			[[maybe_unused]] auto const arrived = await(flags + tid * Stride, expected);
		}
		sync.sync();
		return PeerArrived{};
	}

	[[nodiscard]] __attribute__((device)) auto read(Chunk const* slot, Policy<Eviction::First> policy) const -> Chunk {
		return load(slot, policy);
	}
#endif
};

static_assert(__is_empty(PeerArrived) && __is_empty(PeerDrained));
static_assert(!__is_constructible(PeerArrived) && !__is_constructible(PeerDrained));

#if defined(__CUDA_ARCH__)

static_assert(ptx_isa >= 74 && sm >= 80 && available(isa::scoped_memory_order) && available(isa::nanosleep));
static_assert(sizeof(unsigned) == 4);

// One weak 128-bit write per chunk. The designated publisher releases the tile after the participating lanes converge.
__attribute__((device, always_inline)) inline void store_peer(Chunk* destination, Chunk value) {
	static_assert(ptx_isa >= 74 && sm >= 80);
	asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
	             :
	             : "l"(destination), "r"(value.word[0]), "r"(value.word[1]), "r"(value.word[2]), "r"(value.word[3])
	             : "memory");
}

__attribute__((device, always_inline)) inline void store_both(Chunk* local, Chunk* peer, Chunk value, Policy<Eviction::Last> reused) {
	store(local, value, reused);
	store_peer(peer, value);
}

#endif

}
