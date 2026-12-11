// SPDX-License-Identifier: AGPL-3.0-only
//
// Inline one-sided NVLink4 sentinel protocol (`NVLinkOneSided`): 128-bit vectorized local + peer tile stores followed
// by a single system-scope 32-bit release sentinel (`st.release.sys.global.u32`), local-VRAM sentinel polling with
// `nanosleep` backoff (`ld.acquire.sys.global.u32`), and staggered L2 prefetch to warm the next Hyper-Connection
// weights without starving the NVLink4 memory controller.
#pragma once

#include "prims/chunk.h"
#include "prims/order.h"

#if defined(__CUDA_ARCH__)
#include "prims/isa.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/sync.h"
#endif

namespace engine::device::prims::nvlink {

/**
 * Provisional stagger delay before issuing L2 prefetches for the next Hyper-Connection weights so NVLink4 traffic
 * clears the memory controller.
 * @limitKind provisional
 * @owner device/prims/nvlink.h
 * @unit nanoseconds
 * @scope `staggered_l2_prefetch` delay window prior to `prefetch.global.L2`
 * @guards L2 / NVLink4 memory-controller contention versus prefetch lead time for next-layer weights.
 * @measure Live 2x RTX 3090 decode step latency and NVLink4 stall cycles sweeping delay_ns in 0..3000 ns.
 * @origin pre-existing unmeasured prefetch delay estimate
 * @recorded 2026-12-09
 */
inline constexpr unsigned default_prefetch_delay_ns = 1500U;

/**
 * NVIDIA Ampere (`sm_86`) L2 cache-line stride for `prefetch.global.L2` sweeps.
 * @limitKind published
 * @owner device/prims/nvlink.h
 * @unit bytes
 * @scope cache-line stride in `staggered_l2_prefetch`
 * @constraint NVIDIA Ampere (`sm_86`) L2 cache line = 128 bytes (4x 32-byte sectors)
 * @source NVIDIA Ampere Tuning Guide / CUDA C++ Programming Guide
 * @quote "Global memory accesses are cached in L2 with 128-byte cache lines."
 * @verified 2026-12-09
 */
inline constexpr decltype(sizeof(0)) l2_cache_line_bytes = 128U;

static_assert(sizeof(unsigned) == 4, "NVLink4 sentinel words are 32-bit");

#if defined(__CUDA_ARCH__)
static_assert(ptx_isa >= 74 && sm >= 80, "NVLinkOneSided requires PTX ISA >= 7.4 and sm_80+");
static_assert(available(isa::scoped_memory_order) && available(isa::nanosleep) && available(isa::l2_prefetch),
              "NVLinkOneSided requires system-scope release/acquire, nanosleep and L2 prefetch");

/**
 * Local-VRAM sentinel polling backoff, aliased directly to the single cross-SM/cross-card `prims::remote_backoff`.
 * @limitKind derived
 * @owner device/prims/nvlink.h
 * @unit nanoseconds
 * @scope exponential `nanosleep` backoff for NVLink4 local sentinel polling
 * @derivation `prims::remote_backoff` (`{64 ns, 1024 ns}`)
 * @from device/prims/order.h engine::device::prims::remote_backoff
 */
inline constexpr Backoff sentinel_backoff = prims::remote_backoff;

/** System-scope 32-bit release store (`st.release.sys.global.u32`): publishes all prior peer stores on NVLink4. */
__attribute__((device)) inline void store_release_sys_u32(unsigned* flag, unsigned value) {
	// Why ptx: system-scope release store has no builtin at ptx 9.3.
	asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(flag), "r"(value) : "memory");
}

template<unsigned TileBytes>
struct PeerTilePush;

[[nodiscard]] __attribute__((device, always_inline)) inline auto publish_ready(unsigned* peer_flag, unsigned generation) -> PeerDrained;
[[nodiscard]] __attribute__((device)) inline auto poll_local_sentinel(unsigned const* flag, unsigned expected, Backoff backoff) -> PeerArrived;
template<class Sync>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
await_peer_cta(unsigned const* local_flag, unsigned expected, unsigned tid, Sync& sync) -> PeerArrived;
template<unsigned NumTiles, class Sync>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
await_peer_tiles_cta(unsigned const* local_flags, unsigned stride_u32, unsigned expected, unsigned warp, unsigned lane, Sync& sync)
    -> PeerArrived;

struct PeerWitnessGrant {
private:
	[[nodiscard]] __attribute__((device, always_inline)) static constexpr auto arrived() noexcept -> PeerArrived { return PeerArrived{}; }
	[[nodiscard]] __attribute__((device, always_inline)) static constexpr auto drained() noexcept -> PeerDrained { return PeerDrained{}; }

	__attribute__((device)) friend auto publish_ready(unsigned*, unsigned) -> PeerDrained;
	__attribute__((device)) friend auto poll_local_sentinel(unsigned const*, unsigned, Backoff) -> PeerArrived;
	template<class Sync>
	__attribute__((device)) friend auto await_peer_cta(unsigned const*, unsigned, unsigned, Sync&) -> PeerArrived;
	template<unsigned NumTiles, class Sync>
	__attribute__((device)) friend auto await_peer_tiles_cta(unsigned const*, unsigned, unsigned, unsigned, unsigned, Sync&) -> PeerArrived;
	template<unsigned TileBytes>
	friend struct PeerTilePush;
};

/** Releases a peer sentinel without constructing a dummy `PeerTilePush` when chunks were already stored directly. */
[[nodiscard]] __attribute__((device, always_inline)) inline auto publish_ready(unsigned* peer_flag, unsigned generation) -> PeerDrained {
	store_release_sys_u32(peer_flag, generation);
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
[[nodiscard]] __attribute__((device)) inline auto poll_local_sentinel(unsigned const* flag, unsigned expected, Backoff backoff)
    -> PeerArrived {
	unsigned sleep = backoff.first_ns;
	while (static_cast<int>(load_acquire_sys_u32(flag) - expected) < 0) {
		nanosleep(sleep);
		sleep = sleep * 2U < backoff.ceiling_ns ? sleep * 2U : backoff.ceiling_ns;
	}
	return PeerWitnessGrant::arrived();
}

/** Polls a local-VRAM sentinel using `sentinel_backoff` (`prims::remote_backoff`); prefer the 3-arg overload for custom schedules. */
[[nodiscard]] __attribute__((device)) inline auto poll_local_sentinel(unsigned const* flag, unsigned expected) -> PeerArrived {
	return poll_local_sentinel(flag, expected, sentinel_backoff);
}

/** Polls one local sentinel on thread 0, synchronizes the CTA, and distributes a `PeerArrived` witness to all threads. */
template<class Sync>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
await_peer_cta(unsigned const* local_flag, unsigned expected, unsigned tid, Sync& sync) -> PeerArrived {
	if (tid == 0U) {
		[[maybe_unused]] PeerArrived const arrived = poll_local_sentinel(local_flag, expected);
	}
	sync.sync();
	return PeerWitnessGrant::arrived();
}

/** Polls `NumTiles <= 32` local tile sentinels in parallel on warp 0, synchronizes the CTA, and returns `PeerArrived`. */
template<unsigned NumTiles, class Sync>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
await_peer_tiles_cta(unsigned const* local_flags, unsigned stride_u32, unsigned expected, unsigned warp, unsigned lane, Sync& sync)
    -> PeerArrived {
	static_assert(NumTiles >= 1U && NumTiles <= 32U);
	if (warp == 0U && lane < NumTiles) {
		[[maybe_unused]] PeerArrived const arrived =
		    poll_local_sentinel(local_flags + static_cast<decltype(sizeof(0))>(lane) * stride_u32, expected);
	}
	sync.sync();
	return PeerWitnessGrant::arrived();
}

/**
 * Sleeps `delay_ns` via `nanosleep` so NVLink4 traffic clears the memory controller, then issues `prefetch.global.L2`
 * across every 128-byte cache line in `[addr, addr + bytes)`.
 */
__attribute__((device)) inline void staggered_l2_prefetch(void const* addr, decltype(sizeof(0)) bytes, unsigned delay_ns) {
	if (delay_ns > 0U) {
		nanosleep(delay_ns);
	}
	/* SAFETY: caller guarantees `[addr, addr + bytes)` is a readable global address range. */
	auto const* const base = static_cast<unsigned char const*>(addr);
	for (decltype(sizeof(0)) offset = 0; offset < bytes; offset += l2_cache_line_bytes) {
		/* SAFETY: `offset < bytes` stays within the caller's global allocation. */
		unsigned char const* const line = base + offset;
		// Why ptx: `prefetch.global.L2` has no builtin at ptx 9.3.
		asm volatile("{\n\t.reg .u64 gaddr;\n\tcvta.to.global.u64 gaddr, %0;\n\tprefetch.global.L2 [gaddr];\n\t}" : : "l"(line) : "memory");
	}
}

/** Staggered L2 prefetch using the provisional `default_prefetch_delay_ns` delay; prefer the 3-arg overload for custom delays. */
__attribute__((device)) inline void staggered_l2_prefetch(void const* addr, decltype(sizeof(0)) bytes) {
	staggered_l2_prefetch(addr, bytes, default_prefetch_delay_ns);
}
#endif

/**
 * One-sided NVLink4 tile push for a compile-time `TileBytes` output tile (512 B at M=1, 4 KB at M=8): exposes explicit
 * `store_peer_only_chunk` (no redundant local self-overwrite) vs `store_local_and_peer_chunk` (fused local + peer
 * epilogue write), followed by one `st.release.sys.global.u32` monotonic generation sentinel returning `PeerDrained`.
 */
template<unsigned TileBytes>
struct PeerTilePush {
	static_assert(TileBytes >= 16U && (TileBytes % 16U) == 0U, "PeerTilePush tile size must be a nonzero multiple of 16 bytes");

	static constexpr unsigned tile_bytes = TileBytes;
	static constexpr unsigned chunks = TileBytes / 16U;

	Chunk* local_tile;
	Chunk* peer_tile;
	unsigned* peer_flag;

#if defined(__CUDA_ARCH__)
	/** Writes one 128-bit chunk ONLY to peer VRAM over NVLink4 (use when `local_tile` is already resident). */
	__attribute__((device, always_inline)) void store_peer_only_chunk(unsigned chunk_index, Chunk value) const {
		// Why ptx: weak 128-bit peer store over NVLink4, ordered for the peer by the single tile sentinel release.
		asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
		             :
		             : "l"(peer_tile + chunk_index), "r"(value.word[0]), "r"(value.word[1]), "r"(value.word[2]), "r"(value.word[3])
		             : "memory");
	}

	/** Writes one 128-bit chunk to both local VRAM (under `local_policy`) and peer VRAM over NVLink4. */
	__attribute__((device, always_inline)) void store_local_and_peer_chunk(unsigned chunk_index, Chunk value,
	                                                                       Policy<Eviction::Last> local_policy) const {
		store(local_tile + chunk_index, value, local_policy);
		store_peer_only_chunk(chunk_index, value);
	}

	/** Releases all prior peer chunk stores as monotonic generation `generation` in the peer's local VRAM flag. */
	[[nodiscard]] __attribute__((device, always_inline)) auto publish(unsigned generation) const -> PeerDrained {
		store_release_sys_u32(peer_flag, generation);
		return PeerWitnessGrant::drained();
	}

	/** Single-thread helper: pushes all `chunks` 128-bit chunks from `source` to local + peer VRAM and releases `generation`. */
	[[nodiscard]] __attribute__((device)) auto push(Chunk const* source, unsigned generation) const -> PeerDrained {
		auto const reused = policy<Eviction::Last>();
#pragma unroll
		for (unsigned idx = 0U; idx < chunks; ++idx) {
			store_local_and_peer_chunk(idx, source[idx], reused);
		}
		return publish(generation);
	}

	/** Single-thread helper: pushes already-resident `source` chunks ONLY to peer VRAM and releases `generation`. */
	[[nodiscard]] __attribute__((device)) auto push_peer_only(Chunk const* source, unsigned generation) const -> PeerDrained {
		auto const reused = policy<Eviction::Last>();
#pragma unroll
		for (unsigned idx = 0U; idx < chunks; ++idx) {
			store_peer_only_chunk(idx, load(source + idx, reused));
		}
		return publish(generation);
	}
#endif
};

}
