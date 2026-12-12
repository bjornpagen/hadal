// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4 Hyper-Connections (4-lane broadcast, `(1+w)` group RMSNorm, optional fused `W_inj` dot, NVLink4
// reduce + post-inject, fused inject + next RMSNorm) and Layer-2 PLE / N-gram Engram helpers.
#pragma once

#include "prims/fp8_e4m3.h"
#include "prims/sfu.h"
#include "qwen4/common.h"

namespace engine::device::qwen4 {

enum class HcPostNorm : unsigned char { InjectOnly, FuseNextNorm };

#if defined(__CUDA_ARCH__)

/** Gathers one 2048-BF16 embedding row (`Eviction::First`) and broadcasts it to all 4 HC lanes (`Eviction::Last`). */
__attribute__((device, always_inline)) inline void embed_hc_broadcast_row(prims::Bf16 const* embed_tokens, unsigned token_id,
                                                                          prims::Bf16* hc_stream_row, unsigned tid) {
	auto const [once, reused] = policies();
	prims::Chunk const val = prims::load_constant(aligned_ptr<prims::Chunk>(embed_tokens + static_cast<Count>(token_id) * model::hidden) + tid, once);
#pragma unroll
	for (Count lane_c = 0; lane_c < model::hc_count; ++lane_c) {
		prims::store(aligned_ptr<prims::Chunk>(hc_stream_row + lane_c * model::hidden) + tid, val, reused);
	}
}

/** Deterministic 4-lane `(1+w)` HC group RMSNorm on one token (`256` threads) + optional batched `W_inj` dot (`warp_scratch[32]`). */
template<SyncPolicy Sync>
__attribute__((device, always_inline)) inline void
hc_group_rmsnorm_4lane(prims::Bf16 const* h_row, prims::Bf16 const* norm_weights, prims::Bf16* hn_row, prims::Bf16 const* w_inj,
                       float* inj_row, float* warp_scratch, unsigned tid, Sync& sync) {
	auto const [once, reused] = policies();
	constexpr float inv_hidden = 1.0F / static_cast<float>(model::hidden);
	unsigned const warp = tid >> 5U, lane = tid & 31U;
	prims::Chunk h_chunks[model::hc_count];
#pragma unroll
	for (Count lane_c = 0; lane_c < model::hc_count; ++lane_c) {
		float h_val[8];
		h_chunks[lane_c] = prims::load(aligned_ptr<prims::Chunk>(h_row + lane_c * model::hidden) + tid, reused);
		float const wsum = prims::warp_sum(unpack_chunk_f32(h_chunks[lane_c], h_val));
		if (lane == 0U) { warp_scratch[lane_c * 8 + warp] = wsum; }
	}
	sync.sync();
	float inv_rms[model::hc_count];
#pragma unroll
	for (Count lane_c = 0; lane_c < model::hc_count; ++lane_c) {
		float tot = 0.0F;
#pragma unroll
		for (Count w = 0; w < 8; ++w) { tot += warp_scratch[lane_c * 8 + w]; }
		inv_rms[lane_c] = prims::sfu::rsqrt_approx(__builtin_fmaf(tot, inv_hidden, model::rms_eps));
	}
	sync.sync();

	float inj_dots[model::hc_count] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
	for (Count lane_c = 0; lane_c < model::hc_count; ++lane_c) {
		float h_val[8], w_val[8];
		unpack_chunk_only(h_chunks[lane_c], h_val);
		unpack_chunk_only(prims::load_constant(aligned_ptr<prims::Chunk>(norm_weights + lane_c * model::hidden) + tid, once), w_val);
#pragma unroll
		for (int i = 0; i < 8; ++i) { h_val[i] = h_val[i] * inv_rms[lane_c] * (1.0F + w_val[i]); }
		prims::Chunk const out_c = pack_chunk_bf16(h_val);
		prims::store(aligned_ptr<prims::Chunk>(hn_row + lane_c * model::hidden) + tid, out_c, reused);
		if (w_inj != nullptr && inj_row != nullptr) {
#pragma unroll
			for (Count dst_c = 0; dst_c < model::hc_count; ++dst_c) {
				inj_dots[dst_c] = fma_chunk_dot(
				    prims::load_constant(aligned_ptr<prims::Chunk>(w_inj + dst_c * model::hc_hidden + lane_c * model::hidden) + tid, once),
				    out_c, inj_dots[dst_c]);
			}
		}
	}
	if (w_inj != nullptr && inj_row != nullptr) {
#pragma unroll
		for (Count dst_c = 0; dst_c < model::hc_count; ++dst_c) {
			float const wdot = prims::warp_sum(inj_dots[dst_c]);
			if (lane == 0U) { warp_scratch[dst_c * 8 + warp] = wdot; }
		}
		sync.sync();
		if (tid == 0U) {
#pragma unroll
			for (Count dst_c = 0; dst_c < model::hc_count; ++dst_c) {
				float dot = 0.0F;
#pragma unroll
				for (Count w = 0; w < 8; ++w) { dot += warp_scratch[dst_c * 8 + w]; }
				inj_row[dst_c] = 2.0F * prims::sfu::fast_sigmoid(dot * 0.25F);
			}
		}
		sync.sync();
	}
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto hc_z_silu(prims::Bf16x2 raw) -> prims::Bf16x2 {
	return prims::pack_bf16x2(prims::sfu::fast_silu(prims::widen_first(raw) * 0.25F),
	                          prims::sfu::fast_silu(prims::widen_second(raw) * 0.25F));
}

__attribute__((device, always_inline)) inline void hc_z_silu_row(prims::Bf16* z_row, unsigned tid) {
	if (tid < static_cast<unsigned>(model::hc_lowrank / 2)) {
		auto const reused = prims::policy<prims::Eviction::Last>();
		store_bf16x2_at(z_row, tid, hc_z_silu(load_bf16x2_at(z_row, tid, reused)), reused);
	}
}

/** Loads local sublayer output when no peer reduction is active (single-card D3 mode). */
__attribute__((device, always_inline)) inline void hc_load_local_y(prims::Bf16 const* local_row, unsigned tid, float (&y_val)[8]) {
	unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(local_row) + tid, prims::policy<prims::Eviction::Last>()), y_val);
}

/** Loads and sums local + peer sublayer output; structurally requires a `PeerArrived` witness by value (0 regs). */
__attribute__((device, always_inline)) inline void hc_load_reduced_y(prims::Bf16 const* local_row, prims::Bf16 const* peer_row,
                                                                     unsigned tid, float (&y_val)[8], prims::PeerArrived) {
	auto const [once, reused] = policies();
	unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(local_row) + tid, reused), y_val);
	float p_val[8];
	unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(peer_row) + tid, once), p_val);
#pragma unroll
	for (int i = 0; i < 8; ++i) { y_val[i] += p_val[i]; }
}

/** Single-pass 4-lane HC post-inject, optionally fused with next-HC `(1+w)` RMSNorm (`warp_scratch[32]`). */
template<HcPostNorm Mode, SyncPolicy Sync>
__attribute__((device, always_inline)) inline void
hc_inject_4lane_impl(float const (&y_val)[8], float const* inj_row, prims::Bf16 const* next_norm_weights, prims::Bf16* h_row,
                     prims::Bf16* hn_row, float* warp_scratch, unsigned tid, Sync& sync) {
	auto const [once, reused] = policies();
	constexpr float inv_hidden = 1.0F / static_cast<float>(model::hidden);
	unsigned const warp = tid >> 5U, lane = tid & 31U;
#pragma unroll
	for (Count c = 0; c < model::hc_count; ++c) {
		float const g = inj_row[c];
		auto* const h_chunks = aligned_ptr<prims::Chunk>(h_row + c * model::hidden);
		float hv[8];
		unpack_chunk_only(prims::load(h_chunks + tid, reused), hv);
		float sq = 0.0F;
#pragma unroll
		for (int i = 0; i < 8; ++i) {
			hv[i] = __builtin_fmaf(g, y_val[i], hv[i]);
			if constexpr (Mode == HcPostNorm::FuseNextNorm) { sq = __builtin_fmaf(hv[i], hv[i], sq); }
		}
		prims::store(h_chunks + tid, pack_chunk_bf16(hv), reused);
		if constexpr (Mode == HcPostNorm::FuseNextNorm) {
			float const wsum = prims::warp_sum(sq);
			if (lane == 0U) { warp_scratch[c * 8 + warp] = wsum; }
			sync.sync();
			float tot = 0.0F;
#pragma unroll
			for (Count w = 0; w < 8; ++w) { tot += warp_scratch[c * 8 + w]; }
			float wv[8];
			unpack_chunk_only(prims::load_constant(aligned_ptr<prims::Chunk>(next_norm_weights + c * model::hidden) + tid, once), wv);
			float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(tot, inv_hidden, model::rms_eps));
#pragma unroll
			for (int i = 0; i < 8; ++i) { hv[i] = hv[i] * inv_rms * (1.0F + wv[i]); }
			prims::store(aligned_ptr<prims::Chunk>(hn_row + c * model::hidden) + tid, pack_chunk_bf16(hv), reused);
		}
	}
	if constexpr (Mode == HcPostNorm::FuseNextNorm) { sync.sync(); }
}

__attribute__((device, always_inline)) inline void hc_inject_4lane(float const (&y_val)[8], float const* inj_row, prims::Bf16* h_row,
                                                                   unsigned tid) {
	BlockSync unused_sync{};
	hc_inject_4lane_impl<HcPostNorm::InjectOnly>(y_val, inj_row, nullptr, h_row, nullptr, nullptr, tid, unused_sync);
}

template<SyncPolicy Sync>
__attribute__((device, always_inline)) inline void
hc_inject_and_rmsnorm_4lane(float const (&y_val)[8], float const* inj_row, prims::Bf16 const* next_norm_weights, prims::Bf16* h_row,
                            prims::Bf16* hn_row, float* warp_scratch, unsigned tid, Sync& sync) {
	hc_inject_4lane_impl<HcPostNorm::FuseNextNorm>(y_val, inj_row, next_norm_weights, h_row, hn_row, warp_scratch, tid, sync);
}

__attribute__((device, always_inline)) inline void
ple_unpack_row(void const* staging_host, prims::Bf16* dst_row, unsigned row, PleStorageFormat fmt, float scale, unsigned tid) {
	auto const [once, reused] = policies();
	if (fmt == PleStorageFormat::Bf16) {
		auto const* const src_chunks = aligned_ptr<prims::Chunk>(staging_host) + static_cast<Count>(row) * (model::hidden / 8);
		prims::store(aligned_ptr<prims::Chunk>(dst_row) + tid, prims::load_constant(src_chunks + tid, once), reused);
	} else {
		auto const* const src_words = aligned_ptr<unsigned>(staging_host) + static_cast<Count>(row) * (model::hidden / 4);
		for (unsigned w_idx = tid; w_idx < static_cast<unsigned>(model::hidden / 4); w_idx += 256U) {
			prims::E4m3DecodedPairs const dec = prims::decode_e4m3_x4(prims::load_word(src_words + w_idx, once));
			store_bf16x2_at(dst_row, Count{2} * w_idx, prims::pack_bf16x2(prims::widen_first(dec.lo) * scale, prims::widen_second(dec.lo) * scale), reused);
			store_bf16x2_at(dst_row, Count{2} * w_idx + 1, prims::pack_bf16x2(prims::widen_first(dec.hi) * scale, prims::widen_second(dec.hi) * scale), reused);
		}
	}
}

/** Layer-2 PLE per-lane K/Q `(1+w)` RMSNorm (batched in 1 barrier) + signed-sqrt gate + `conv_in` RMSNorm (3 barriers total, `warp_scratch[32]`). */
template<SyncPolicy Sync>
__attribute__((device, always_inline)) inline void
ple_gate_and_conv_norm_lane(prims::Bf16 const* k_lane, prims::Bf16 const* h_lane, prims::Bf16 const* v_row, prims::Bf16 const* wk_lane,
                            prims::Bf16 const* wq_lane, prims::Bf16 const* wc_lane, prims::Bf16* gv_lane_out, float* sig_g_out,
                            prims::Bf16* conv_in_lane_out, float* warp_scratch, unsigned tid, Sync& sync) {
	constexpr float inv_hidden = 1.0F / static_cast<float>(model::hidden), inv_sqrt_hidden = 0.02209708691207961F, gate_eps = 1e-6F;
	auto const [once, reused] = policies();
	unsigned const warp = tid >> 5U, lane = tid & 31U;
	auto sum8 = [&] __attribute__((always_inline)) (unsigned base) -> float {
		float tot = 0.0F;
#pragma unroll
		for (unsigned w = 0U; w < 8U; ++w) { tot += warp_scratch[base + w]; }
		return tot;
	};
	float k_val[8], q_val[8], v_val[8], wk[8], wq[8], wc[8];
	float const kw = prims::warp_sum(unpack_chunk_f32(prims::load(aligned_ptr<prims::Chunk>(k_lane) + tid, reused), k_val));
	float const qw = prims::warp_sum(unpack_chunk_f32(prims::load(aligned_ptr<prims::Chunk>(h_lane) + tid, reused), q_val));
	if (lane == 0U) { warp_scratch[warp] = kw; warp_scratch[8U + warp] = qw; }
	sync.sync();
	float const k_inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(sum8(0U), inv_hidden, model::rms_eps));
	float const q_inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(sum8(8U), inv_hidden, model::rms_eps));

	unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(v_row) + tid, reused), v_val);
	unpack_chunk_only(prims::load_constant(aligned_ptr<prims::Chunk>(wk_lane) + tid, once), wk);
	unpack_chunk_only(prims::load_constant(aligned_ptr<prims::Chunk>(wq_lane) + tid, once), wq);
	unpack_chunk_only(prims::load_constant(aligned_ptr<prims::Chunk>(wc_lane) + tid, once), wc);

	float dot_part = 0.0F;
#pragma unroll
	for (int i = 0; i < 8; ++i) { dot_part = __builtin_fmaf(k_val[i] * k_inv_rms * (1.0F + wk[i]), q_val[i] * q_inv_rms * (1.0F + wq[i]), dot_part); }
	float const wdot = prims::warp_sum(dot_part);
	if (lane == 0U) { warp_scratch[16U + warp] = wdot; }
	sync.sync();
	float const dot_scaled = sum8(16U) * inv_sqrt_hidden;
	float const abs_dot = dot_scaled < 0.0F ? -dot_scaled : dot_scaled, clamped = abs_dot > gate_eps ? abs_dot : gate_eps;
	float const sign_dot = dot_scaled > 0.0F ? 1.0F : (dot_scaled < 0.0F ? -1.0F : 0.0F);
	float const sig_g = prims::sfu::fast_sigmoid(sign_dot * (clamped * prims::sfu::rsqrt_approx(clamped)));
	if (sig_g_out != nullptr && tid == 0U) { *sig_g_out = sig_g; }

	float gv_sq = 0.0F;
#pragma unroll
	for (int i = 0; i < 8; ++i) { v_val[i] *= sig_g; gv_sq = __builtin_fmaf(v_val[i], v_val[i], gv_sq); }
	if (gv_lane_out != nullptr) { prims::store(aligned_ptr<prims::Chunk>(gv_lane_out) + tid, pack_chunk_bf16(v_val), reused); }

	float const wgv = prims::warp_sum(gv_sq);
	if (lane == 0U) { warp_scratch[24U + warp] = wgv; }
	sync.sync();
	float const gv_inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(sum8(24U), inv_hidden, model::rms_eps));
#pragma unroll
	for (int i = 0; i < 8; ++i) { v_val[i] = v_val[i] * gv_inv_rms * (1.0F + wc[i]); }
	prims::store(aligned_ptr<prims::Chunk>(conv_in_lane_out) + tid, pack_chunk_bf16(v_val), reused);
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto
ple_dilated_conv_pair_step(float const (&w0)[model::ple_conv_k], float const (&w1)[model::ple_conv_k],
                           prims::Bf16x2 (&ring)[model::ple_conv_state_len], prims::Bf16x2 x_pair, float gv0, float gv1,
                           prims::Bf16x2 h_pair) -> prims::Bf16x2 {
	float const acc0 = __builtin_fmaf(w0[3], prims::widen_first(x_pair),
	                                  __builtin_fmaf(w0[2], prims::widen_first(ring[6]),
	                                                 __builtin_fmaf(w0[1], prims::widen_first(ring[3]), w0[0] * prims::widen_first(ring[0]))));
	float const acc1 = __builtin_fmaf(w1[3], prims::widen_second(x_pair),
	                                  __builtin_fmaf(w1[2], prims::widen_second(ring[6]),
	                                                 __builtin_fmaf(w1[1], prims::widen_second(ring[3]), w1[0] * prims::widen_second(ring[0]))));
#pragma unroll
	for (Count s = 0; s + 1 < model::ple_conv_state_len; ++s) { ring[s] = ring[s + 1]; }
	ring[model::ple_conv_state_len - 1] = x_pair;
	return prims::pack_bf16x2(prims::widen_first(h_pair) + gv0 + prims::sfu::fast_silu(acc0),
	                          prims::widen_second(h_pair) + gv1 + prims::sfu::fast_silu(acc1));
}

#endif

}
