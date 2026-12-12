// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared 3-plane bit-split exact BF16 `lm_head` (`hi4` + `mid4` + `lo8` + `LmHeadRowMeta` + sorted exceptions):
// O(log E) binary-search exceptions, 0-ULP reconstruction, tiled `hi4` screening, coalesced exact dot,
// deterministic top-K merge, NVLink4 top-K exchange, and SMEM rule-based sampling.
#pragma once

#include "prims/nvlink.h"
#include "prims/sfu.h"
#include "qwen4/common.h"
#include "sampling/draw.h"

namespace engine::device::qwen4 {

inline constexpr unsigned lo12_escape_nonzero = 0xfffU, lo12_escape_zero_mag = 0x7ffU;
inline constexpr unsigned lm_head_top_k_bound = static_cast<unsigned>(sampling::top_k_bound);
inline constexpr unsigned nvlink_top64_bytes = lm_head_top_k_bound * static_cast<unsigned>(sizeof(sampling::Candidate));
static_assert(nvlink_top64_bytes == 512U && model::vocab_per_card == 124'160 && model::vocab_per_card % 32 == 0);

// A partial seed list already contains every legal token. At a finite cutoff a tie can still win by ID.
[[nodiscard]] constexpr auto can_rescore(float upper, float cutoff) -> bool {
	return cutoff > padding.logit && upper >= cutoff;
}

static_assert(!can_rescore(padding.logit, padding.logit) && !can_rescore(padding.logit, 0.0F) && can_rescore(0.0F, 0.0F));

struct LmHeadPlanes {
	prims::Chunk const *hi4, *mid4, *lo8;
	LmHeadRowMeta const* row_meta;
	LmHeadException const* exceptions;
	unsigned row_offset;
};

#if defined(__CUDA_ARCH__)

/** Structural candidate accessors unifying `sampling::Candidate` (`.logit`/`.id`) and `DraftCandidate` (`.score`/`.token_id`). */
template<class Cand>
[[nodiscard]] __attribute__((device, always_inline)) inline auto cand_score(Cand c) -> float {
	if constexpr (requires { c.logit; }) { return c.logit; } else { return c.score; }
}
template<class Cand>
[[nodiscard]] __attribute__((device, always_inline)) inline auto cand_id(Cand c) -> unsigned {
	if constexpr (requires { c.id; }) { return static_cast<unsigned>(c.id); } else { return c.token_id; }
}
template<class Cand>
[[nodiscard]] __attribute__((device, always_inline)) inline auto make_cand(float sc, unsigned id) -> Cand {
	if constexpr (requires { Cand{.logit = sc, .id = static_cast<int>(id)}; }) {
		return {.logit = sc, .id = static_cast<int>(id)};
	} else {
		return {.score = sc, .token_id = id};
	}
}
template<class Cand>
[[nodiscard]] __attribute__((device, always_inline)) inline auto cand_ranks_before(Cand a, Cand b) -> bool {
	if constexpr (requires { sampling::ranks_before(a, b); }) {
		return sampling::ranks_before(a, b);
	} else {
		return cand_score(a) > cand_score(b) || (cand_score(a) == cand_score(b) && cand_id(a) < cand_id(b));
	}
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto warp_sum_f64(double val) -> double {
	for (unsigned dist = 16U; dist != 0U; dist /= 2U) {
		unsigned long long const bits = __builtin_bit_cast(unsigned long long, val);
		unsigned const lo = prims::exchange(static_cast<unsigned>(bits & 0xffffffffULL), dist);
		unsigned const hi = prims::exchange(static_cast<unsigned>(bits >> 32U), dist);
		val += __builtin_bit_cast(double, (static_cast<unsigned long long>(hi) << 32U) | lo);
	}
	return val;
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto
load_lm_head_row_meta(LmHeadRowMeta const* row_meta, unsigned local_row, prims::Policy<prims::Eviction::First> once) -> LmHeadRowMeta {
	/* SAFETY: LmHeadRowMeta is alignas(4) and 24 bytes (6 contiguous 32-bit words). */
	auto const* const words = reinterpret_cast<unsigned const*>(row_meta + local_row);
	unsigned const w4 = prims::load_constant_u32(words + 4U, once);
	unsigned const w5 = prims::load_constant_u32(words + 5U, once);
	return {
	    .scale = __builtin_bit_cast(float, prims::load_constant_u32(words + 0U, once)),
	    .l2_err = __builtin_bit_cast(float, prims::load_constant_u32(words + 1U, once)),
	    .max_err = __builtin_bit_cast(float, prims::load_constant_u32(words + 2U, once)),
	    .row_l2 = __builtin_bit_cast(float, prims::load_constant_u32(words + 3U, once)),
	    .exception_begin = w4,
	    .exception_count = static_cast<unsigned short>(w5 & 0xffffU),
	    .max_exp = static_cast<unsigned char>((w5 >> 16U) & 0xffU),
	    .pad = static_cast<unsigned char>(w5 >> 24U),
	};
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto
lookup_exception(LmHeadException const* exceptions, unsigned begin, unsigned count, unsigned col,
                 prims::Policy<prims::Eviction::First> once) -> unsigned short {
	/* SAFETY: LmHeadException is alignas(4) and packs {col, bf16_bits} into one 32-bit word. */
	auto const* const words = reinterpret_cast<unsigned const*>(exceptions);
	unsigned lo = 0U, hi = count;
	while (lo < hi) {
		unsigned const mid = lo + (hi - lo) / 2U;
		unsigned const packed = prims::load_constant_u32(words + begin + mid, once);
		unsigned const c = packed & 0xffffU;
		if (c == col) { return static_cast<unsigned short>(packed >> 16U); }
		(c < col ? lo : hi) = (c < col ? mid + 1U : mid);
	}
	return 0U;
}

/** Exact 0-ULP BF16 reconstruction matching `engine::bake::decode_lm_head_row` bit-for-bit. */
[[nodiscard]] __attribute__((device, always_inline)) inline auto
reconstruct_bf16(unsigned hi4_nibble, unsigned mid4_nibble, unsigned lo8_byte, LmHeadRowMeta const& meta,
                 LmHeadException const* exceptions, unsigned col, prims::Policy<prims::Eviction::First> once) -> float {
	int const q4 = static_cast<int>(hi4_nibble) - 7;
	unsigned const lo12 = (mid4_nibble << 8U) | lo8_byte;
	unsigned short bits = 0U;
	if (q4 != 0) {
		bits = lo12 == lo12_escape_nonzero
		           ? lookup_exception(exceptions, meta.exception_begin, meta.exception_count, col, once)
		           : static_cast<unsigned short>(((q4 < 0 ? 1U : 0U) << 15U) | ((static_cast<unsigned>(meta.max_exp) - (lo12 >> 7U)) << 7U) | (lo12 & 0x7fU));
	} else {
		unsigned const sign = (lo12 >> 11U) & 1U, mag11 = lo12 & 0x7ffU;
		if (mag11 == 0U) { bits = static_cast<unsigned short>(sign << 15U); }
		else if (mag11 == lo12_escape_zero_mag) { bits = lookup_exception(exceptions, meta.exception_begin, meta.exception_count, col, once); }
		else {
			unsigned const base_exp = meta.max_exp >= 3U ? static_cast<unsigned>(meta.max_exp - 3U) : static_cast<unsigned>(meta.max_exp);
			unsigned const code = mag11 - 1U;
			bits = static_cast<unsigned short>((sign << 15U) | ((base_exp - (code >> 7U)) << 7U) | (code & 0x7fU));
		}
	}
	return prims::widen(prims::Bf16{.bits = bits});
}

/** Coalesced Plane-0 `hi4` warp dot across `nb <= RowTile` activation rows in SMEM (`0xffffffff` convergence). */
template<unsigned RowTile, class ActElem>
__attribute__((device, always_inline)) inline void
hi4_tile_dot_warp(prims::Chunk const* hi4_base, ActElem const (*h_rows)[model::hidden], unsigned local_row, unsigned nb, unsigned lane,
                  float (&qsum)[RowTile]) {
	auto const once = prims::policy<prims::Eviction::First>();
	prims::Chunk const* const hi4_chunks = hi4_base + static_cast<Count>(local_row) * 64;
#pragma unroll
	for (unsigned b = 0U; b < RowTile; ++b) { qsum[b] = 0.0F; }
#pragma unroll
	for (Count c = 0; c < 2; ++c) {
		Count const ci = c * 32 + lane;
		prims::Chunk const hc = prims::load_constant(hi4_chunks + ci, once);
#pragma unroll
		for (Count wi = 0; wi < 4; ++wi) {
			unsigned const w = hc.word[wi], cb = static_cast<unsigned>(ci * 32 + wi * 8);
#pragma unroll
			for (unsigned n = 0U; n < 8U; ++n) {
				float const q4f = static_cast<float>(static_cast<int>((w >> (4U * n)) & 0xfU) - 7);
#pragma unroll
				for (unsigned b = 0U; b < RowTile; ++b) {
					if (b < nb) { qsum[b] = __builtin_fmaf(act_as_f32(h_rows[b][cb + n]), q4f, qsum[b]); }
				}
			}
		}
	}
#pragma unroll
	for (unsigned b = 0U; b < RowTile; ++b) {
		if (b >= nb) { break; }
		qsum[b] = prims::warp_sum(qsum[b]);
	}
}

/** Coalesced warp-cooperative exact 0-ULP BF16 dot product for one `lm_head` row (`2048` cols, `Eviction::First`). */
template<class ActElem>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
exact_row_dot_warp(LmHeadPlanes const& planes, ActElem const* h_smem, unsigned local_row, unsigned lane) -> float {
	auto const once = prims::policy<prims::Eviction::First>();
	LmHeadRowMeta const meta = load_lm_head_row_meta(planes.row_meta, local_row, once);
	prims::Chunk const* const hi4_chunks = planes.hi4 + static_cast<Count>(local_row) * 64;
	prims::Chunk const* const mid4_chunks = planes.mid4 + static_cast<Count>(local_row) * 64;
	prims::Chunk const* const lo8_chunks = planes.lo8 + static_cast<Count>(local_row) * 128;
	float dot = 0.0F;
#pragma unroll 1
	for (Count c = 0; c < 2; ++c) {
		Count const ci = c * 32 + lane;
		prims::Chunk const h4c = prims::load_constant(hi4_chunks + ci, once), m4c = prims::load_constant(mid4_chunks + ci, once);
		prims::Chunk const l8_lo = prims::load_constant(lo8_chunks + 2 * ci, once), l8_hi = prims::load_constant(lo8_chunks + 2 * ci + 1, once);
#pragma unroll
		for (Count wi = 0; wi < 4; ++wi) {
			unsigned const hw = h4c.word[wi], mw = m4c.word[wi], cb = static_cast<unsigned>(ci * 32 + wi * 8);
			unsigned const lw0 = wi < 2 ? l8_lo.word[2 * wi] : l8_hi.word[2 * (wi - 2)];
			unsigned const lw1 = wi < 2 ? l8_lo.word[2 * wi + 1] : l8_hi.word[2 * (wi - 2) + 1];
#pragma unroll 1
			for (unsigned n = 0U; n < 8U; ++n) {
				float const wf = reconstruct_bf16((hw >> (4U * n)) & 0xfU, (mw >> (4U * n)) & 0xfU,
				                                  ((n < 4U ? lw0 : lw1) >> (8U * (n & 3U))) & 0xffU, meta, planes.exceptions, cb + n, once);
				dot = __builtin_fmaf(act_as_f32(h_smem[cb + n]), wf, dot);
			}
		}
	}
	return prims::warp_sum(dot);
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto
warp_token_allowed(unsigned const* grammar_mask, unsigned local_row, unsigned global_row, unsigned lane) -> bool {
	if (global_row >= static_cast<unsigned>(model::sampled_vocabulary)) { return false; }
	if (grammar_mask == nullptr) { return true; }
	unsigned const raw = lane == 0U ? prims::load_word(grammar_mask + (local_row >> 5U), prims::policy<prims::Eviction::Last>()) : 0U;
	return ((prims::broadcast(raw, 0U) >> (local_row & 31U)) & 1U) != 0U;
}

/** Exact FP64 activation L1 and L2 norms over `h_smem[0..2047]` across 8 warps (deterministic warp order). */
template<class ActElem, SyncPolicy Sync>
__attribute__((device, always_inline)) inline void
compute_act_norms_f64(ActElem const* h_smem, double* warp_l1, double* warp_l2, unsigned tid, unsigned warp, unsigned lane, Sync& sync,
                      double& out_l1, double& out_l2) {
	double l1_part = 0.0, l2_part = 0.0;
	for (unsigned idx = tid; idx < static_cast<unsigned>(model::hidden); idx += 256U) {
		double const v = static_cast<double>(act_as_f32(h_smem[idx]));
		l1_part += v < 0.0 ? -v : v;
		l2_part += v * v;
	}
	double const wl1 = warp_sum_f64(l1_part), wl2 = warp_sum_f64(l2_part);
	if (lane == 0U) { warp_l1[warp] = wl1; warp_l2[warp] = wl2; }
	sync.sync();
	double l1_tot = 0.0, l2_tot = 0.0;
#pragma unroll
	for (unsigned w = 0U; w < 8U; ++w) { l1_tot += warp_l1[w]; l2_tot += warp_l2[w]; }
	sync.sync();
	out_l1 = l1_tot;
	double l2 = 0.0;
	if (l2_tot > 0.0) {
		double r = static_cast<double>(prims::sfu::rsqrt_approx(static_cast<float>(l2_tot)));
		r *= 1.5 - 0.5 * l2_tot * r * r;
		r *= 1.5 - 0.5 * l2_tot * r * r;
		l2 = l2_tot * r;
	}
	out_l2 = l2;
}

/** Sound FP64 Higham + Cauchy-Schwarz/Holder upper bound from Plane-0 `hi4` dot `total_qsum` and row metadata. */
__attribute__((device, always_inline)) inline void
compute_sound_screen_bounds(float total_qsum, LmHeadRowMeta const& meta, double norm_l1, double norm_l2, float penalty,
                            float& out_approx, float& out_upper) {
	constexpr double f32_u = 0x1p-24, n_u = static_cast<double>(model::hidden + 4) * f32_u, gamma_n = n_u / (1.0 - n_u);
	double const raw = static_cast<double>(total_qsum) * static_cast<double>(meta.scale);
	double const l2_b = norm_l2 * static_cast<double>(meta.l2_err), l1_b = norm_l1 * static_cast<double>(meta.max_err);
	double const fp_slack = (2.0 * gamma_n * norm_l2 * (static_cast<double>(meta.row_l2) + static_cast<double>(meta.l2_err))) +
	                        (4.0 * f32_u * (raw < 0.0 ? -raw : raw));
	out_approx = static_cast<float>(raw) - penalty;
	out_upper = static_cast<float>((raw + (l2_b < l1_b ? l2_b : l1_b) + fp_slack) * (1.0 + 2.0 * f32_u) + 1e-6) - penalty;
}

template<unsigned TopK, class Cand, class RanksBefore>
__attribute__((device, always_inline)) inline void insert_topk_sorted(Cand* top, Cand cand, RanksBefore&& ranks_before) {
	if (!ranks_before(cand, top[TopK - 1U])) { return; }
	unsigned pos = TopK - 1U;
	while (pos > 0U && ranks_before(cand, top[pos - 1U])) { top[pos] = top[pos - 1U]; --pos; }
	top[pos] = cand;
}

template<unsigned TopK, class Cand, class RanksBefore>
__attribute__((device, always_inline)) inline void sort_topk_in_place(Cand* top, RanksBefore&& ranks_before) {
	for (unsigned i = 1U; i < TopK; ++i) {
		Cand const key = top[i];
		unsigned j = i;
		while (j > 0U && ranks_before(key, top[j - 1U])) { top[j] = top[j - 1U]; --j; }
		top[j] = key;
	}
}

template<unsigned TopK, class Cand, class RanksBefore>
__attribute__((device, always_inline)) inline void merge_sorted_topk(Cand* dst, Cand const* a, Cand const* b,
                                                                     RanksBefore&& ranks_before) {
	unsigned ia = 0U, ib = 0U;
	for (unsigned out = 0U; out < TopK; ++out) {
		dst[out] = ranks_before(a[ia], b[ib]) ? a[ia++] : b[ib++];
	}
}

template<unsigned TopK, class Cand, class RanksBefore>
__attribute__((device, always_inline)) inline void reduce_cta_topk_strided(Cand* acc, Cand* tmp, Cand const* base, unsigned count,
                                                                           Count elem_stride, RanksBefore&& ranks_before) {
	for (unsigned i = 0U; i < TopK; ++i) { acc[i] = base[i]; }
	for (unsigned c = 1U; c < count; ++c) {
		merge_sorted_topk<TopK>(tmp, acc, base + static_cast<Count>(c) * elem_stride, ranks_before);
		for (unsigned i = 0U; i < TopK; ++i) { acc[i] = tmp[i]; }
	}
}

template<unsigned TopK, class Cand, class RanksBefore>
__attribute__((device, always_inline)) inline void reduce_cta_topk(Cand* acc, Cand* tmp, Cand const* cta_topk, unsigned num_ctas,
                                                                   RanksBefore&& ranks_before) {
	reduce_cta_topk_strided<TopK>(acc, tmp, cta_topk, num_ctas, TopK, ranks_before);
}

/** 3-stage screened exact `lm_head` CTA pass for `[row_begin, row_end)` (`8` warps / `256` threads, FP64-sound bounds). */
template<unsigned TopK, class Cand, class ActElem, SyncPolicy Sync, class RowAllowedFn, class PenaltyFn>
__attribute__((device, always_inline)) inline void
screen_and_rescore_cta(LmHeadPlanes const& planes, ActElem const* h_smem, unsigned row_begin, unsigned row_end, float* approx_buf,
                       float* upper_buf, Cand* smem_topk, Cand* cta_topk_out, double* warp_l1, double* warp_l2,
                       unsigned tid, unsigned warp, unsigned lane, Sync& sync,
                       RowAllowedFn&& row_allowed, PenaltyFn&& penalty_fn) {
	auto cmp = [] __attribute__((always_inline)) (Cand a, Cand b) -> bool { return cand_ranks_before(a, b); };
	double norm_l1 = 0.0, norm_l2 = 0.0;
	compute_act_norms_f64(h_smem, warp_l1, warp_l2, tid, warp, lane, sync, norm_l1, norm_l2);
	/* SAFETY: `h_smem` points to a contiguous `model::hidden`-element row in shared memory. */
	auto const (*h_mat)[model::hidden] = reinterpret_cast<ActElem const (*)[model::hidden]>(h_smem);

	for (unsigned local_row = row_begin + warp; local_row < row_end; local_row += 8U) {
		unsigned const global_row = planes.row_offset + local_row;
		if (!row_allowed(local_row, global_row)) {
			if (lane == 0U) { approx_buf[local_row] = padding.logit; upper_buf[local_row] = padding.logit; }
			continue;
		}
		float qsum[1];
		hi4_tile_dot_warp<1U>(planes.hi4, h_mat, local_row, 1U, lane, qsum);
		if (lane == 0U) {
			float approx = padding.logit, upper = padding.logit;
			compute_sound_screen_bounds(qsum[0], load_lm_head_row_meta(planes.row_meta, local_row, prims::policy<prims::Eviction::First>()),
			                            norm_l1, norm_l2, penalty_fn(local_row, global_row), approx, upper);
			approx_buf[local_row] = approx;
			upper_buf[local_row] = upper;
		}
	}
	sync.sync();

	if (tid == 0U) {
		for (unsigned i = 0U; i < TopK; ++i) { smem_topk[i] = make_cand<Cand>(padding.logit, static_cast<unsigned>(padding.id)); }
		for (unsigned lr = row_begin; lr < row_end; ++lr) {
			if (approx_buf[lr] > padding.logit) { insert_topk_sorted<TopK>(smem_topk, make_cand<Cand>(approx_buf[lr], lr), cmp); }
		}
	}
	sync.sync();

	for (unsigned idx = warp; idx < TopK; idx += 8U) {
		unsigned const lr = cand_id(smem_topk[idx]);
		if (lr < static_cast<unsigned>(model::vocab_per_card)) {
			unsigned const gr = planes.row_offset + lr;
			float const exact = exact_row_dot_warp(planes, h_smem, lr, lane) - penalty_fn(lr, gr);
			if (lane == 0U) { smem_topk[idx] = make_cand<Cand>(exact, gr); upper_buf[lr] = padding.logit; }
		}
	}
	sync.sync();
	if (tid == 0U) {
		sort_topk_in_place<TopK>(smem_topk, cmp);
	}
	sync.sync();
	float const tau = cand_score(smem_topk[TopK - 1U]);

	for (unsigned lr = row_begin + warp; lr < row_end; lr += 8U) {
		if (can_rescore(upper_buf[lr], tau)) {
			unsigned const gr = planes.row_offset + lr;
			float const exact = exact_row_dot_warp(planes, h_smem, lr, lane) - penalty_fn(lr, gr);
			if (lane == 0U) { approx_buf[lr] = exact; }
		}
	}
	sync.sync();
	if (tid == 0U) {
		for (unsigned lr = row_begin; lr < row_end; ++lr) {
			if (can_rescore(upper_buf[lr], tau)) { insert_topk_sorted<TopK>(smem_topk, make_cand<Cand>(approx_buf[lr], planes.row_offset + lr), cmp); }
		}
		for (unsigned i = 0U; i < TopK; ++i) { cta_topk_out[i] = smem_topk[i]; }
	}
	sync.sync();
}

/** Cooperative CTA-0 NVLink4 top-K candidate exchange and deterministic merge across `num_slots` slots. */
template<unsigned TopK, unsigned PushBytes, class Cand>
__attribute__((device, always_inline)) inline void
nvlink_exchange_and_merge_topk_coop(Cand* local_top, Cand const* peer_top, Cand* global_top, prims::Chunk* remote_peer,
                                    unsigned* peer_flag, unsigned const* local_flag, unsigned gen, unsigned num_slots, unsigned tid) {
	auto cmp = [] __attribute__((always_inline)) (Cand a, Cand b) -> bool { return cand_ranks_before(a, b); };
	if (remote_peer != nullptr && peer_flag != nullptr && local_flag != nullptr) {
		auto* const loc_chunks = aligned_ptr<prims::Chunk>(local_top);
		prims::nvlink::PeerTilePush<PushBytes> const pusher = {.local_tile = loc_chunks, .peer_tile = remote_peer, .peer_flag = peer_flag};
		if (tid < prims::nvlink::PeerTilePush<PushBytes>::chunks) {
			pusher.store_peer_only_chunk(tid, prims::load(loc_chunks + tid, prims::policy<prims::Eviction::Last>()));
		}
		prims::sync_block();
		if (tid == 0U) {
			[[maybe_unused]] prims::PeerDrained const sent = pusher.publish(gen);
			[[maybe_unused]] prims::PeerArrived const arrived = prims::nvlink::poll_local_sentinel(local_flag, gen);
			for (unsigned s = 0U; s < num_slots; ++s) {
				merge_sorted_topk<TopK>(global_top + static_cast<Count>(s) * TopK, local_top + static_cast<Count>(s) * TopK,
				                        peer_top + static_cast<Count>(s) * TopK, cmp);
			}
		}
	} else if (tid == 0U) {
		for (unsigned i = 0U; i < num_slots * TopK; ++i) { global_top[i] = local_top[i]; }
	}
	prims::sync_block();
}

/** Exchanges 512 B local top-64 candidates over NVLink4 (single-thread CTA-0) and merges local + peer into `merged_out`. */
__attribute__((device, always_inline)) inline void
nvlink_exchange_and_merge_top64(sampling::Candidate const* local_src, sampling::Candidate* local_tile, sampling::Candidate* peer_dst,
                                sampling::Candidate const* local_peer_rx, unsigned* peer_flag, unsigned const* local_flag,
                                unsigned generation, sampling::Candidate* merged_out) {
	[[maybe_unused]] prims::PeerDrained const sent =
	    prims::nvlink::PeerTilePush<nvlink_top64_bytes>{
	        .local_tile = aligned_ptr<prims::Chunk>(local_tile), .peer_tile = aligned_ptr<prims::Chunk>(peer_dst), .peer_flag = peer_flag}
	        .push(aligned_ptr<prims::Chunk>(local_src), generation);
	[[maybe_unused]] prims::PeerArrived const arrived = prims::nvlink::poll_local_sentinel(local_flag, generation);
	merge_sorted_topk<lm_head_top_k_bound>(merged_out, local_src, local_peer_rx,
	                                       [] __attribute__((always_inline)) (sampling::Candidate a, sampling::Candidate b) -> bool {
		                                       return sampling::ranks_before(a, b);
	                                       });
}

/** Samples one token from `top64` using SMEM `rule` and `surv` (zero `.local` stack spill). */
[[nodiscard]] __attribute__((device, always_inline)) inline auto
sample_top64_from_rule(sampling::Rule const& rule, sampling::Candidate const* top64, unsigned pos, unsigned step,
                       sampling::Survivors& surv) -> int {
	if (rule.filter.top_k <= 1) { return top64[0].id; }
	sampling::write_survivors(top64, static_cast<int>(lm_head_top_k_bound), rule.filter, surv);
	return sampling::draw_from_survivors(surv, sampling::uniform(sampling::key(rule, pos, step, sampling::Purpose::Sample)));
}

#endif

}
