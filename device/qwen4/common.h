// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4-35B-A3B device foundation (host-safe for layout headers): synchronization policies, L2-aligned
// workspace bump allocator, pointer/chunk helpers, active-row bitmasks, canonical 3-plane lm_head descriptors,
// PLE storage format, and atomic-free cluster L2 epoch handoff.
#pragma once

#include "model.h"
#include "prims/chunk.h"
#include "prims/numeric.h"
#include "sampling/draw.h"

#if defined(__CUDA_ARCH__)
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/order.h"
#include "prims/reduce.h"
#include "prims/shared.h"
#include "prims/sync.h"
#include "prims/thread.h"
#endif

namespace engine::device::qwen4 {

using Count = model::Count;

inline constexpr Count l2_line_bytes = model::l2_line_bytes;

inline constexpr sampling::Candidate padding = {.logit = -__builtin_inff(), .id = static_cast<int>(model::vocab)};

enum class PleStorageFormat : unsigned char { Bf16 = 0, Fp8E4m3 = 1 };
enum class HcInjectMode : unsigned char { Disabled = 0, Enabled = 1 };

/** 128-byte L2-line-aligned bump allocator for compile-time workspace layouts (zero drift vs `device/model.h`). */
struct BumpCursor {
	Count offset = 0;

	[[nodiscard]] constexpr auto reserve(Count bytes) -> Count {
		offset = model::align_l2_line(offset);
		Count const start = offset;
		offset += bytes;
		return start;
	}

	[[nodiscard]] constexpr auto total_bytes() const -> Count {
		return model::align_l2_line(offset);
	}
};

#if defined(__CUDA_ARCH__)

/** Casts a 128-byte-aligned workspace or tile pointer to `Dst*` without triggering `-Wcast-align`. */
template<class Dst, class Src>
[[nodiscard]] __attribute__((device, always_inline)) inline auto aligned_ptr(Src* ptr) -> Dst* {
	/* SAFETY: caller guarantees `ptr` points into a 128-byte-aligned buffer with `alignof(Dst) <= 128`. */
	return static_cast<Dst*>(__builtin_assume_aligned(ptr, alignof(Dst)));
}

template<class Dst, class Src>
[[nodiscard]] __attribute__((device, always_inline)) inline auto aligned_ptr(Src const* ptr) -> Dst const* {
	/* SAFETY: caller guarantees `ptr` points into a 128-byte-aligned buffer with `alignof(Dst) <= 128`. */
	return static_cast<Dst const*>(__builtin_assume_aligned(ptr, alignof(Dst)));
}

template<class T>
[[nodiscard]] __attribute__((device, always_inline)) inline auto ws_ptr(unsigned char* base, Count offset) -> T* {
	return aligned_ptr<T>(base + offset);
}
template<class T>
[[nodiscard]] __attribute__((device, always_inline)) inline auto ws_ptr(unsigned char const* base, Count offset) -> T const* {
	return aligned_ptr<T>(base + offset);
}
template<class T>
[[nodiscard]] __attribute__((device, always_inline)) inline auto ws_ptr(prims::Line* base, Count offset) -> T* {
	/* SAFETY: `offset` is a 128-byte-aligned byte offset into the `Line`-aligned workspace. */
	return aligned_ptr<T>(reinterpret_cast<unsigned char*>(base) + offset);
}
template<class T>
[[nodiscard]] __attribute__((device, always_inline)) inline auto ws_ptr(prims::Line const* base, Count offset) -> T const* {
	/* SAFETY: `offset` is a 128-byte-aligned byte offset into the `Line`-aligned workspace. */
	return aligned_ptr<T>(reinterpret_cast<unsigned char const*>(base) + offset);
}

#endif

[[nodiscard]] constexpr auto row_is_active(unsigned long long active_row_mask, unsigned row) -> bool {
	return row < static_cast<unsigned>(model::max_verify_rows) && ((active_row_mask >> row) & 1ULL) != 0ULL;
}

[[nodiscard]] constexpr auto active_slot_mask(unsigned long long active_row_mask, unsigned const* row_slots, unsigned active_rows)
    -> unsigned {
	unsigned mask = 0U;
	for (unsigned r = 0U; r < active_rows; ++r) {
		if (row_is_active(active_row_mask, r)) {
			mask |= 1U << row_slots[r];
		}
	}
	return mask;
}

/** Canonical per-row metadata for 3-plane bit-split exact BF16 `lm_head` (binary-identical to `src/bake/lm_head_split.cc`). */
struct alignas(4) LmHeadRowMeta {
	float scale, l2_err, max_err, row_l2;
	unsigned exception_begin;
	unsigned short exception_count;
	unsigned char max_exp, pad;
};

struct alignas(4) LmHeadException {
	unsigned short col, bf16_bits;
};

static_assert(sizeof(LmHeadRowMeta) == 24 && sizeof(LmHeadException) == 4);

#if defined(__CUDA_ARCH__)

template<class S>
concept SyncPolicy = requires(S& s) { { s.sync() }; };

struct BlockSync {
	__attribute__((device, always_inline)) void sync() { prims::sync_block(); }
};

template<int Id, int Warps>
struct NamedBarSync {
	__attribute__((device, always_inline)) void sync() { prims::NamedBarrier<Id, Warps>::sync(); }
};
static_assert(SyncPolicy<BlockSync> && SyncPolicy<NamedBarSync<1, 8>>);

struct Policies {
	prims::Policy<prims::Eviction::First> once;
	prims::Policy<prims::Eviction::Last> reused;
};

[[nodiscard]] __attribute__((device, always_inline)) inline auto policies() -> Policies {
	return {.once = prims::policy<prims::Eviction::First>(), .reused = prims::policy<prims::Eviction::Last>()};
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto act_as_f32(float v) -> float { return v; }
[[nodiscard]] __attribute__((device, always_inline)) inline auto act_as_f32(prims::Bf16 v) -> float { return prims::widen(v); }

template<prims::Eviction Ev>
[[nodiscard]] __attribute__((device, always_inline)) inline auto load_bf16x2_at(prims::Bf16 const* base, Count pair_idx,
                                                                                 prims::Policy<Ev> pol) -> prims::Bf16x2 {
	return {.bits = prims::load_word(aligned_ptr<unsigned>(base) + pair_idx, pol)};
}

template<prims::Eviction Ev>
__attribute__((device, always_inline)) inline void store_bf16x2_at(prims::Bf16* base, Count pair_idx, prims::Bf16x2 pair,
                                                                   prims::Policy<Ev> pol) {
	prims::store_word(aligned_ptr<unsigned>(base) + pair_idx, pair.bits, pol);
}

template<prims::Eviction Ev>
[[nodiscard]] __attribute__((device, always_inline)) inline auto load_bf16_at(prims::Bf16 const* base, Count elem_idx,
                                                                              prims::Policy<Ev> pol) -> float {
	prims::Bf16x2 const pair = load_bf16x2_at(base, elem_idx / 2, pol);
	return (elem_idx & 1U) == 0U ? prims::widen_first(pair) : prims::widen_second(pair);
}

/** Loads 4 contiguous BF16 values at 8-byte aligned `quad_idx` (`v2.u32` with L2 policy) into FP32 `out[4]`. */
template<prims::Eviction Ev>
__attribute__((device, always_inline)) inline void load_bf16_quad(prims::Bf16 const* base, Count quad_idx, prims::Policy<Ev> pol,
                                                                  float (&out)[4]) {
	prims::Word2 const raw = prims::load_v2(aligned_ptr<prims::Word2>(base) + quad_idx, pol);
	prims::Bf16x2 const p0 = {.bits = raw.word[0]}, p1 = {.bits = raw.word[1]};
	out[0] = prims::widen_first(p0); out[1] = prims::widen_second(p0);
	out[2] = prims::widen_first(p1); out[3] = prims::widen_second(p1);
}

/** Stores 4 FP32 values into 4 contiguous BF16 elements at 8-byte aligned `quad_idx` (`v2.u32` with L2 policy). */
template<prims::Eviction Ev>
__attribute__((device, always_inline)) inline void store_bf16_quad(prims::Bf16* base, Count quad_idx, float const (&in)[4],
                                                                   prims::Policy<Ev> pol) {
	prims::Word2 const packed = {.word = {prims::pack_bf16x2(in[0], in[1]).bits, prims::pack_bf16x2(in[2], in[3]).bits}};
	prims::store_v2(aligned_ptr<prims::Word2>(base) + quad_idx, packed, pol);
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto quad_max(float v) -> float {
	v = __builtin_fmaxf(v, __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, v), 1U)));
	return __builtin_fmaxf(v, __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, v), 2U)));
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto quad_sum(float v) -> float {
	v += __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, v), 1U));
	return v + __builtin_bit_cast(float, prims::exchange(__builtin_bit_cast(unsigned, v), 2U));
}

__attribute__((device, always_inline)) inline void unpack_chunk_only(prims::Chunk c, float (&out)[8]) {
#pragma unroll
	for (Count p = 0; p < 4; ++p) {
		prims::Bf16x2 const pair = {.bits = c.word[p]};
		out[2 * p] = prims::widen_first(pair);
		out[2 * p + 1] = prims::widen_second(pair);
	}
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto unpack_chunk_f32(prims::Chunk c, float (&out)[8]) -> float {
	unpack_chunk_only(c, out);
	float sq = 0.0F;
#pragma unroll
	for (Count i = 0; i < 8; ++i) { sq = __builtin_fmaf(out[i], out[i], sq); }
	return sq;
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto pack_chunk_bf16(float const (&in)[8]) -> prims::Chunk {
	prims::Chunk out{};
#pragma unroll
	for (Count p = 0; p < 4; ++p) { out.word[p] = prims::pack_bf16x2(in[2 * p], in[2 * p + 1]).bits; }
	return out;
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto fma_chunk_dot(prims::Chunk a, prims::Chunk b, float acc) -> float {
#pragma unroll
	for (Count p = 0; p < 4; ++p) {
		prims::Bf16x2 const pa = {.bits = a.word[p]}, pb = {.bits = b.word[p]};
		acc = __builtin_fmaf(prims::widen_first(pa), prims::widen_first(pb), acc);
		acc = __builtin_fmaf(prims::widen_second(pa), prims::widen_second(pb), acc);
	}
	return acc;
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto add_bf16_chunks(prims::Chunk a, prims::Chunk b) -> prims::Chunk {
	float va[8], vb[8];
	unpack_chunk_only(a, va); unpack_chunk_only(b, vb);
#pragma unroll
	for (int i = 0; i < 8; ++i) { va[i] += vb[i]; }
	return pack_chunk_bf16(va);
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto add_bf16_chunks3(prims::Chunk a, prims::Chunk b, prims::Chunk c)
    -> prims::Chunk {
	float va[8], vb[8], vc[8];
	unpack_chunk_only(a, va); unpack_chunk_only(b, vb); unpack_chunk_only(c, vc);
#pragma unroll
	for (int i = 0; i < 8; ++i) { va[i] = (va[i] + vb[i]) + vc[i]; }
	return pack_chunk_bf16(va);
}

__attribute__((device, always_inline)) inline void scale_acc(prims::Accumulator& a, float s) {
	a.reg[0] *= s; a.reg[1] *= s; a.reg[2] *= s; a.reg[3] *= s;
}

template<int N>
__attribute__((device, always_inline)) inline void zero_accs(prims::Accumulator (&a)[N]) {
#pragma unroll
	for (int i = 0; i < N; ++i) { a[i] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}}; }
}

template<class Ring, class BodyFn>
__attribute__((device, always_inline)) inline void scoped_ring(Ring ring, BodyFn&& body) {
	if (prims::thread_in_block() == 0U) { ring.init(); }
	prims::sync_block();
	body();
	prims::sync_block();
	if (prims::thread_in_block() == 0U) { ring.invalidate(); }
	prims::sync_block();
}

__attribute__((device, always_inline)) inline void cluster_publish(unsigned long long* cta_epochs, unsigned cta,
                                                                   unsigned long long epoch) {
	prims::sync_block();
	if (prims::thread_in_block() == 0U) { prims::EpochWriter<prims::Scope::Gpu>{.flag = cta_epochs + cta}.publish(epoch); }
}

template<unsigned ProducerCount>
__attribute__((device, always_inline)) inline void cluster_await(unsigned long long const* cta_epochs, unsigned first_cta,
                                                                 unsigned long long epoch) {
	static_assert(ProducerCount >= 1U && ProducerCount <= 80U);
	if (prims::warp_in_block() == 0U) {
		unsigned const ln = prims::lane();
#pragma unroll
		for (unsigned base = 0U; base < ProducerCount; base += 32U) {
			if (base + ln < ProducerCount) {
				prims::EpochReader<prims::Scope::Gpu>{.flag = cta_epochs + first_cta + base + ln}.await(epoch, prims::remote_backoff);
			}
		}
	}
	prims::sync_block();
}

template<unsigned ProducerCount>
__attribute__((device, always_inline)) inline void cluster_handoff(unsigned long long* cta_epochs, unsigned my_cta,
                                                                   unsigned long long& epoch) {
	++epoch;
	if (my_cta < ProducerCount) { cluster_publish(cta_epochs, my_cta, epoch); } else { prims::sync_block(); }
	cluster_await<ProducerCount>(cta_epochs, 0U, epoch);
}

#endif

}
