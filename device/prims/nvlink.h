// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "prims/order.h"

#if defined(__CUDA_ARCH__)
namespace engine::device::prims::nvlink {

static_assert(ptx_isa >= 74 && sm >= 80 && available(isa::scoped_memory_order) && available(isa::nanosleep));
static_assert(sizeof(unsigned) == 4);

__attribute__((device, always_inline)) inline void
store_both(Chunk* local, Chunk* peer, Chunk value, Policy<Eviction::Last> reused) {
	store(local, value, reused);
	store_peer(peer, value);
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto publish_ready(unsigned* peer_flag, unsigned generation) -> PeerDrained;
[[nodiscard]] __attribute__((device)) inline auto poll_local_sentinel(unsigned const* flag, unsigned expected) -> PeerArrived;
template<unsigned Tiles, decltype(sizeof(0)) Stride, class Sync>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
await_peer_tiles_cta(unsigned const* flags, unsigned expected, unsigned tid, Sync& sync) -> PeerArrived;

struct PeerWitnessGrant {
private:
	[[nodiscard]] __attribute__((device, always_inline)) static constexpr auto arrived() noexcept -> PeerArrived { return PeerArrived{}; }
	[[nodiscard]] __attribute__((device, always_inline)) static constexpr auto drained() noexcept -> PeerDrained { return PeerDrained{}; }

	__attribute__((device)) friend auto publish_ready(unsigned*, unsigned) -> PeerDrained;
	__attribute__((device)) friend auto poll_local_sentinel(unsigned const*, unsigned) -> PeerArrived;
	template<unsigned Tiles, decltype(sizeof(0)) Stride, class Sync>
	__attribute__((device)) friend auto await_peer_tiles_cta(unsigned const*, unsigned, unsigned, Sync&) -> PeerArrived;
};

// Only the publisher touches the sentinel. Other lanes need only the destination of their chunk.
[[nodiscard]] __attribute__((device, always_inline)) inline auto publish_ready(unsigned* peer_flag, unsigned generation) -> PeerDrained {
	asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(peer_flag), "r"(generation) : "memory");
	return PeerWitnessGrant::drained();
}

/** System-scope 32-bit acquire load (`ld.acquire.sys.global.u32`): observes a peer's released tile in local VRAM. */
[[nodiscard]] __attribute__((device)) inline auto load_acquire_sys_u32(unsigned const* flag) -> unsigned {
	unsigned value = 0;
	// Why ptx: system-scope acquire load has no builtin at ptx 9.3.
	asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(flag) : "memory");
	return value;
}

/** Polls a local-VRAM monotonic 32-bit sentinel with `ld.acquire.sys` and explicit exponential `nanosleep` backoff. */
[[nodiscard]] __attribute__((device)) inline auto poll_local_sentinel(unsigned const* flag, unsigned expected)
    -> PeerArrived {
	unsigned sleep = remote_backoff.first_ns;
	while (static_cast<int>(load_acquire_sys_u32(flag) - expected) < 0) {
		nanosleep(sleep);
		sleep = sleep * 2U < remote_backoff.ceiling_ns ? sleep * 2U : remote_backoff.ceiling_ns;
	}
	return PeerWitnessGrant::arrived();
}

// The first warp acquires each producer's word. The CTA barrier transfers those acquires to every reader.
template<unsigned Tiles, decltype(sizeof(0)) Stride, class Sync>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
await_peer_tiles_cta(unsigned const* flags, unsigned expected, unsigned tid, Sync& sync) -> PeerArrived {
	static_assert(Tiles >= 1 && Tiles <= 32 && Stride > 0);
	if (tid < Tiles) {
		[[maybe_unused]] auto const arrived = poll_local_sentinel(flags + tid * Stride, expected);
	}
	sync.sync();
	return PeerWitnessGrant::arrived();
}

}
#endif
