// SPDX-License-Identifier: AGPL-3.0-only
//
// 40-layer Qwen4-35B-A3B prefill organ kernels on 2x RTX 3090 (sm_86, NVLink4, PTX 9.3):
// delegates HC, PLE, GDN a/b, MoE routing/SwiGLU/combine, and screened exact lm_head + sampling to `device/qwen4/*`.
#pragma once

#include "prims/budget.h"
#include "qwen4/hc_ple.h"
#include "qwen4/lm_head.h"
#include "qwen4/mma_gemm.h"
#include "qwen4/moe_ops.h"
#include "qwen4/norm_rope.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

inline constexpr prims::Budget organ_light_budget = {.threads = 256, .registers_per_thread = 48, .shared_bytes = 0, .blocks_per_sm = 2};
inline constexpr prims::Budget organ_norm_budget = {.threads = 256, .registers_per_thread = 64, .shared_bytes = 128, .blocks_per_sm = 2};
inline constexpr prims::Budget organ_ab_budget = {.threads = 256, .registers_per_thread = 96, .shared_bytes = 4096, .blocks_per_sm = 2};
inline constexpr prims::Budget organ_moe_route_budget = {.threads = 256, .registers_per_thread = 64, .shared_bytes = 4096, .blocks_per_sm = 1};
inline constexpr prims::Budget organ_lm_head_budget = {.threads = 256, .registers_per_thread = 128, .shared_bytes = 16 * 1024, .blocks_per_sm = 1};

static_assert(prims::fits(organ_light_budget) && prims::fits(organ_norm_budget) && prims::fits(organ_ab_budget) &&
              prims::fits(organ_moe_route_budget) && prims::fits(organ_lm_head_budget));

#if defined(__CUDA_ARCH__)

namespace organ_detail {

struct NormShared { alignas(128) float warp_scratch[32]; };
struct GdnAbShared { alignas(128) float warp_acc[8][16][8]; };
struct MoeRouteShared { alignas(128) uint32_t counts[model::num_experts], tile_counts[model::num_experts]; };
struct LmHeadShared {
	alignas(128) prims::Bf16 x_smem[model::hidden];
	alignas(128) sampling::Candidate cta_top64[lm_head_top_k], tmp_top64[lm_head_top_k];
	alignas(128) sampling::Survivors surv;
	alignas(16) sampling::Rule rule_smem;
	alignas(16) double warp_l1[8], warp_l2[8];
	alignas(16) float tau_smem;
};

static_assert(sizeof(NormShared) <= static_cast<model::Count>(organ_norm_budget.shared_bytes) &&
              sizeof(GdnAbShared) <= static_cast<model::Count>(organ_ab_budget.shared_bytes) &&
              sizeof(MoeRouteShared) <= static_cast<model::Count>(organ_moe_route_budget.shared_bytes) &&
              sizeof(LmHeadShared) <= static_cast<model::Count>(organ_lm_head_budget.shared_bytes));

inline constexpr float neg_inf_score = -1.0e30F;

/** Shared NVLink4 CTA barrier + 4-lane HC injection tail used by both `run_hc_post_inject` and `run_moe_combine`. */
__attribute__((device, always_inline)) inline void nvlink_sync_and_hc_inject(uint32_t count, uint32_t tok_offset, uint32_t use_nvlink,
                                                                             uint32_t nvlink_gen, prims::Bf16 const* local_out,
                                                                             prims::Bf16 const* local_peer_rx, uint32_t* peer_flags,
                                                                             uint32_t const* local_flags, float const* hc_inj,
                                                                             prims::Bf16* hc_streams) {
	uint32_t const cta = prims::block(), n_ctas = prims::grid_blocks(), tid = prims::thread_in_block();
	bool const has_peer = use_nvlink != 0U && local_peer_rx != nullptr;
	if (has_peer && peer_flags != nullptr && local_flags != nullptr) {
		prims::sync_block();
		if (tid == 0U) {
			[[maybe_unused]] prims::PeerDrained const drained = prims::nvlink::publish_ready(peer_flags + cta, nvlink_gen);
		}
		qwen4::BlockSync sync{};
		prims::PeerArrived const arrived = prims::nvlink::await_peer_cta(local_flags + cta, nvlink_gen, tid, sync);
		for (uint32_t tok = cta; tok < count; tok += n_ctas) {
			model::Count const row_off = static_cast<model::Count>(tok) * model::hidden;
			float y_val[8];
			qwen4::hc_load_reduced_y(local_out + row_off, local_peer_rx + row_off, tid, y_val, arrived);
			uint32_t const g_tok = tok_offset + tok;
			qwen4::hc_inject_4lane(y_val, hc_inj + static_cast<model::Count>(g_tok) * model::hc_count,
			                       hc_streams + static_cast<model::Count>(g_tok) * model::hc_hidden, tid);
		}
		return;
	}
	for (uint32_t tok = cta; tok < count; tok += n_ctas) {
		model::Count const row_off = static_cast<model::Count>(tok) * model::hidden;
		float y_val[8];
		qwen4::hc_load_local_y(local_out + row_off, tid, y_val);
		uint32_t const g_tok = tok_offset + tok;
		qwen4::hc_inject_4lane(y_val, hc_inj + static_cast<model::Count>(g_tok) * model::hc_count,
		                       hc_streams + static_cast<model::Count>(g_tok) * model::hc_hidden, tid);
	}
}

}

__attribute__((device, always_inline)) inline void run_embed_hc_init(PrefillEmbedParams const& params) {
	uint32_t const tid = prims::thread_in_block();
	for (uint32_t tok = prims::block(); tok < params.chunk_tokens; tok += prims::grid_blocks()) {
		qwen4::embed_hc_broadcast_row(params.embed_tokens, params.token_ids[tok],
		                              params.hc_streams + static_cast<model::Count>(tok) * model::hc_hidden, tid);
	}
}

__attribute__((device, always_inline)) inline void run_hc_pre_norm(PrefillHcNormParams const& params) {
	auto& sh = prims::shared_layout<organ_norm_budget, organ_detail::NormShared>();
	qwen4::BlockSync sync{};
	uint32_t const tid = prims::thread_in_block();
	prims::Bf16 const* const w_inj = params.inject_mode == HcInjectMode::ComputeInject ? params.w_inj : nullptr;
	for (uint32_t tok = prims::block(); tok < params.chunk_tokens; tok += prims::grid_blocks()) {
		model::Count const off = static_cast<model::Count>(tok) * model::hc_hidden;
		float* const inj_row = w_inj != nullptr ? (params.hc_inj_out + static_cast<model::Count>(tok) * model::hc_count) : nullptr;
		qwen4::hc_group_rmsnorm_4lane(params.hc_streams + off, params.norm_weights, params.hc_norm_out + off, w_inj, inj_row,
		                              sh.warp_scratch, tid, sync);
	}
}

__attribute__((device, always_inline)) inline void run_hc_z_silu(PrefillHcZParams const& params) {
	uint32_t const tid = prims::thread_in_block();
	for (uint32_t tok = prims::block(); tok < params.chunk_tokens; tok += prims::grid_blocks()) {
		qwen4::hc_z_silu_row(params.hc_z + static_cast<model::Count>(tok) * model::hc_lowrank, tid);
	}
}

__attribute__((device, always_inline)) inline void run_hc_accum_lane(PrefillHcLaneParams const& params) {
	uint32_t const tid = prims::thread_in_block();
	auto const [once, reused] = qwen4::policies();
	int const tap_slot = model::df2_tap_slot(params.layer_idx);
	bool const capture_tap = (params.lane_c == 3U && tap_slot >= 0 && params.df2_tap_out != nullptr);
	uint32_t const tap_start =
	    params.prompt_len > static_cast<uint32_t>(model::df2_window) ? params.prompt_len - static_cast<uint32_t>(model::df2_window) : 0U;

	for (uint32_t tok = prims::block(); tok < params.chunk_tokens; tok += prims::grid_blocks()) {
		model::Count const hn_off = static_cast<model::Count>(tok) * model::hc_hidden + static_cast<model::Count>(params.lane_c) * model::hidden;
		model::Count const row_off = static_cast<model::Count>(tok) * model::hidden;
		float hnv[8], upv[8];
		qwen4::unpack_chunk_only(prims::load(qwen4::aligned_ptr<prims::Chunk>(params.hc_norm + hn_off) + tid, reused), hnv);
		qwen4::unpack_chunk_only(prims::load(qwen4::aligned_ptr<prims::Chunk>(params.hc_up_lane + row_off) + tid, once), upv);
		auto* const acc_c = qwen4::aligned_ptr<prims::Chunk>(params.sub_in_f32 + row_off) + static_cast<model::Count>(tid) * 2U;
		if (params.lane_c == 0U) {
#pragma unroll
			for (int i = 0; i < 8; ++i) { hnv[i] = 0.25F * prims::sfu::fast_sigmoid(upv[i]) * hnv[i]; }
		} else {
			prims::Chunk const a0 = prims::load(acc_c, reused), a1 = prims::load(acc_c + 1U, reused);
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				hnv[i] = __builtin_bit_cast(float, a0.word[i]) + 0.25F * prims::sfu::fast_sigmoid(upv[i]) * hnv[i];
				hnv[i + 4] = __builtin_bit_cast(float, a1.word[i]) + 0.25F * prims::sfu::fast_sigmoid(upv[i + 4]) * hnv[i + 4];
			}
		}
		if (params.lane_c < 3U) {
			prims::store(acc_c,
			             {.word = {__builtin_bit_cast(unsigned, hnv[0]), __builtin_bit_cast(unsigned, hnv[1]),
			                       __builtin_bit_cast(unsigned, hnv[2]), __builtin_bit_cast(unsigned, hnv[3])}},
			             reused);
			prims::store(acc_c + 1U,
			             {.word = {__builtin_bit_cast(unsigned, hnv[4]), __builtin_bit_cast(unsigned, hnv[5]),
			                       __builtin_bit_cast(unsigned, hnv[6]), __builtin_bit_cast(unsigned, hnv[7])}},
			             reused);
		}
		if (params.lane_c == 3U) {
			prims::Chunk const bf16_out = qwen4::pack_chunk_bf16(hnv);
			prims::store(qwen4::aligned_ptr<prims::Chunk>(params.sub_in_bf16 + row_off) + tid, bf16_out, reused);
			uint32_t const pos = params.pos0 + tok;
			if (capture_tap && pos >= tap_start && pos < params.prompt_len) {
				model::Count const tap_row = (static_cast<model::Count>(tap_slot) * model::df2_window + (pos - tap_start)) * model::hidden;
				prims::store(qwen4::aligned_ptr<prims::Chunk>(params.df2_tap_out + tap_row) + tid, bf16_out, once);
			}
		}
	}
}

__attribute__((device, always_inline)) inline void run_hc_post_inject(PrefillHcInjectParams const& params) {
	uint32_t const tid = prims::thread_in_block();
	auto const reused = prims::policy<prims::Eviction::Last>();
	if (params.use_nvlink_reduce != 0U && params.peer_sub_out_dst != nullptr) {
		for (uint32_t tok = prims::block(); tok < params.chunk_tokens; tok += prims::grid_blocks()) {
			model::Count const row_off = static_cast<model::Count>(tok) * model::hidden;
			prims::PeerOutbox{.slots = qwen4::aligned_ptr<prims::Chunk>(params.peer_sub_out_dst + row_off), .flag = {.flag = nullptr}}.push(
			    tid, prims::load(qwen4::aligned_ptr<prims::Chunk>(params.local_sub_out + row_off) + tid, reused));
		}
	}
	organ_detail::nvlink_sync_and_hc_inject(params.chunk_tokens, params.tok_offset, params.use_nvlink_reduce, params.nvlink_generation,
	                                        params.local_sub_out, params.local_peer_rx, params.peer_flags, params.local_flags,
	                                        params.hc_inj, params.hc_streams);
}

__attribute__((device, always_inline)) inline void run_ple_unpack(PrefillPleParams const& params) {
	uint32_t const tid = prims::thread_in_block();
	for (uint32_t tok = prims::block(); tok < params.chunk_tokens; tok += prims::grid_blocks()) {
		qwen4::ple_unpack_row(params.ple_staging_host, params.ple_staging_bf16 + static_cast<model::Count>(tok) * model::hidden, tok,
		                      params.ple_format, params.ple_weight_scale, tid);
	}
}

__attribute__((device, always_inline)) inline void run_ple_gate_norm(PrefillPleParams const& params) {
	auto& sh = prims::shared_layout<organ_norm_budget, organ_detail::NormShared>();
	qwen4::BlockSync sync{};
	uint32_t const tid = prims::thread_in_block(), total_lanes = params.chunk_tokens * static_cast<uint32_t>(model::hc_count);
	for (uint32_t work = prims::block(); work < total_lanes; work += prims::grid_blocks()) {
		uint32_t const tok = work / static_cast<uint32_t>(model::hc_count), lane_c = work % static_cast<uint32_t>(model::hc_count);
		model::Count const lane_off = static_cast<model::Count>(tok) * model::hc_hidden + static_cast<model::Count>(lane_c) * model::hidden;
		model::Count const w_off = static_cast<model::Count>(lane_c) * model::hidden;
		qwen4::ple_gate_and_conv_norm_lane(params.ple_k_and_conv_in + lane_off, params.hc_streams + lane_off,
		                                   params.ple_v + static_cast<model::Count>(tok) * model::hidden, params.k_norm + w_off,
		                                   params.q_norm + w_off, params.conv_norm + w_off, nullptr,
		                                   params.ple_sig_g + static_cast<model::Count>(tok) * model::hc_count + lane_c,
		                                   params.ple_k_and_conv_in + lane_off, sh.warp_scratch, tid, sync);
	}
}

__attribute__((device, always_inline)) inline void run_ple_conv(PrefillPleParams const& params) {
	uint32_t const cta = prims::block(), tid = prims::thread_in_block();
	if (cta >= static_cast<uint32_t>(model::hc_hidden / 256) || tid >= 128U) {
		return;
	}
	auto const [once, reused] = qwen4::policies();
	uint32_t const ch_pair = cta * 128U + tid, ch0 = 2U * ch_pair, lane_c = ch0 / static_cast<uint32_t>(model::hidden);
	uint32_t const v_pair = (ch0 % static_cast<uint32_t>(model::hidden)) / 2U;

	float w0[model::ple_conv_k], w1[model::ple_conv_k];
#pragma unroll
	for (model::Count k = 0; k < model::ple_conv_k; ++k) {
		w0[k] = prims::widen(params.conv_weight[static_cast<model::Count>(ch0) * model::ple_conv_k + k]);
		w1[k] = prims::widen(params.conv_weight[static_cast<model::Count>(ch0 + 1U) * model::ple_conv_k + k]);
	}
	model::Count const slot_state_base = static_cast<model::Count>(params.slot) * model::ple_conv_state_len * model::hc_hidden;
	prims::Bf16x2 ring[model::ple_conv_state_len];
#pragma unroll
	for (model::Count s = 0; s < model::ple_conv_state_len; ++s) {
		ring[s] = qwen4::load_bf16x2_at(params.ple_conv_states + slot_state_base + s * model::hc_hidden, ch_pair, once);
	}
	for (uint32_t tok = 0U; tok < params.chunk_tokens; ++tok) {
		model::Count const hc_row = static_cast<model::Count>(tok) * model::hc_hidden;
		float const sig_g = params.ple_sig_g[static_cast<model::Count>(tok) * model::hc_count + lane_c];
		prims::Bf16x2 const vp = qwen4::load_bf16x2_at(params.ple_v + static_cast<model::Count>(tok) * model::hidden, v_pair, reused);
		qwen4::store_bf16x2_at(params.hc_streams + hc_row, ch_pair,
		                       qwen4::ple_dilated_conv_pair_step(w0, w1, ring,
		                                                         qwen4::load_bf16x2_at(params.ple_k_and_conv_in + hc_row, ch_pair, reused),
		                                                         sig_g * prims::widen_first(vp), sig_g * prims::widen_second(vp),
		                                                         qwen4::load_bf16x2_at(params.hc_streams + hc_row, ch_pair, reused)),
		                       reused);
	}
#pragma unroll
	for (model::Count s = 0; s < model::ple_conv_state_len; ++s) {
		qwen4::store_bf16x2_at(params.ple_conv_states + slot_state_base + s * model::hc_hidden, ch_pair, ring[s], once);
	}
}

__attribute__((device, always_inline)) inline void run_gdn_ab(PrefillGdnAbParams const& params) {
	auto& sh = prims::shared_layout<organ_ab_budget, organ_detail::GdnAbShared>();
	uint32_t const tid = prims::thread_in_block(), warp = prims::warp_in_block(), n_tiles = (params.chunk_tokens + 7U) / 8U;
	prims::Chunk const* const w_mat = (warp >> 2U) == 0U ? params.a_proj : params.b_proj;

	for (uint32_t nt = prims::block(); nt < n_tiles; nt += prims::grid_blocks()) {
		uint32_t const tok_base = nt * 8U;
		qwen4::bf16_mma_m16_splitk_partial<4U, static_cast<unsigned>(model::hidden)>(
		    w_mat, params.sub_in, tok_base, params.chunk_tokens, warp & 3U, prims::lane(), sh.warp_acc[warp]);
		prims::sync_block();

		uint32_t const out_is_b = tid >> 7U, vh = (tid & 127U) >> 3U, col = tid & 7U;
		if (tok_base + col < params.chunk_tokens) {
			uint32_t const w0 = out_is_b * 4U;
			float const sum = (sh.warp_acc[w0][vh][col] + sh.warp_acc[w0 + 1U][vh][col]) +
			                  (sh.warp_acc[w0 + 2U][vh][col] + sh.warp_acc[w0 + 3U][vh][col]);
			(out_is_b == 0U ? params.a_out : params.b_out)[static_cast<model::Count>(tok_base + col) * model::gdn_v_heads_per_card + vh] =
			    prims::round_to_bf16(sum);
		}
		prims::sync_block();
	}
}

__attribute__((device, always_inline)) inline void run_moe_route_csr(PrefillMoeRouteParams const& params) {
	if (prims::block() != 0U || params.sub_tokens == 0U) {
		return;
	}
	auto& sh = prims::shared_layout<organ_moe_route_budget, organ_detail::MoeRouteShared>();
	uint32_t const tid = prims::thread_in_block(), warp = prims::warp_in_block(), ln = prims::lane();

	for (uint32_t tok = warp; tok < params.sub_tokens; tok += 8U) {
		model::Count const dst_base = static_cast<model::Count>(tok) * model::top_k_experts;
		qwen4::moe_router_top8_softmax_warp(params.router_logits + static_cast<model::Count>(tok) * model::num_experts, ln,
		                                    [&] __attribute__((always_inline)) (unsigned k, unsigned eid, float w) {
			                                    params.top8_ids[dst_base + k] = eid;
			                                    params.top8_weights[dst_base + k] = w;
		                                    });
	}
	prims::sync_block();

	uint32_t const total_pairs = params.sub_tokens * static_cast<uint32_t>(model::top_k_experts);
	uint32_t cnt = 0U;
	for (uint32_t i = 0U; i < total_pairs; ++i) {
		cnt += params.top8_ids[i] == tid ? 1U : 0U;
	}
	sh.counts[tid] = cnt;
	sh.tile_counts[tid] = (cnt + static_cast<uint32_t>(moe_grouped_m_tile) - 1U) / static_cast<uint32_t>(moe_grouped_m_tile);
	prims::sync_block();

	if (tid == 0U) {
		uint32_t off = 0U, t_off = 0U;
		for (uint32_t e = 0U; e < static_cast<uint32_t>(model::num_experts); ++e) {
			params.csr_offsets[e] = off;
			params.csr_tile_prefix[e] = t_off;
			off += sh.counts[e];
			t_off += sh.tile_counts[e];
		}
		params.csr_offsets[model::num_experts] = off;
		params.csr_tile_prefix[model::num_experts] = t_off;
	}
	prims::sync_block();

	uint32_t write_pos = params.csr_offsets[tid];
	for (uint32_t i = 0U; i < total_pairs; ++i) {
		if (params.top8_ids[i] == tid) {
			params.csr_tokens[write_pos] = i / static_cast<uint32_t>(model::top_k_experts);
			params.csr_slots[write_pos] = i % static_cast<uint32_t>(model::top_k_experts);
			params.csr_weights[write_pos] = params.top8_weights[i];
			++write_pos;
		}
	}
}

__attribute__((device, always_inline)) inline void run_swiglu(PrefillSwigluParams const& params) {
	qwen4::swiglu_range(params.gate_in_out, params.up_in, params.gate_in_out, params.total_elems / 8ULL,
	                    static_cast<uint64_t>(prims::block()) * 256ULL + prims::thread_in_block(),
	                    static_cast<uint64_t>(prims::grid_blocks()) * 256ULL);
}

__attribute__((device, always_inline)) inline void run_moe_combine(PrefillMoeCombineParams const& params) {
	auto& sh = prims::shared_layout<organ_norm_budget, organ_detail::NormShared>();
	qwen4::BlockSync sync{};
	uint32_t const cta = prims::block(), tid = prims::thread_in_block();
	auto const reused = prims::policy<prims::Eviction::Last>();
	prims::Chunk const sg_w =
	    prims::load_constant(qwen4::aligned_ptr<prims::Chunk>(params.shared_gate_vec) + tid, prims::policy<prims::Eviction::First>());

	for (uint32_t tok = cta; tok < params.sub_tokens; tok += prims::grid_blocks()) {
		model::Count const row_off = static_cast<model::Count>(tok) * model::hidden;
		prims::Chunk const out_c = qwen4::moe_combine_token_chunk(
		    params.sub_in + row_off, sg_w, params.shared_out + row_off, sh.warp_scratch, tid, sync,
		    [&] __attribute__((always_inline)) (unsigned k) -> float { return params.top8_weights[static_cast<model::Count>(tok) * model::top_k_experts + k]; },
		    [&] __attribute__((always_inline)) (unsigned k) -> prims::Bf16 const* {
			    return params.slot_out + (static_cast<model::Count>(tok) * model::top_k_experts + k) * model::hidden;
		    });
		auto* const loc_chunks = qwen4::aligned_ptr<prims::Chunk>(params.local_out + row_off);
		if (params.use_nvlink_reduce != 0U && params.peer_out_dst != nullptr) {
			prims::nvlink::PeerTilePush<4096U>{.local_tile = loc_chunks,
			                                   .peer_tile = qwen4::aligned_ptr<prims::Chunk>(params.peer_out_dst + row_off),
			                                   .peer_flag = params.peer_flags + cta}
			    .store_local_and_peer_chunk(tid, out_c, reused);
		} else {
			prims::store(loc_chunks + tid, out_c, reused);
		}
	}
	organ_detail::nvlink_sync_and_hc_inject(params.sub_tokens, params.tok_offset, params.use_nvlink_reduce, params.nvlink_generation,
	                                        params.local_out, params.local_peer_rx, params.peer_flags, params.local_flags,
	                                        params.hc_inj, params.hc_streams);
}

__attribute__((device, always_inline)) inline void run_lm_head_last(PrefillLmHeadParams const& params) {
	auto& sh = prims::shared_layout<organ_lm_head_budget, organ_detail::LmHeadShared>();
	qwen4::BlockSync sync{};
	uint32_t const cta = prims::block(), n_ctas = prims::grid_blocks(), tid = prims::thread_in_block(), ln = prims::lane();

	static_assert(model::hidden == 2048);
	prims::store_shared(prims::shared_address(sh.x_smem).plus(tid * 16U),
	                    prims::load(qwen4::aligned_ptr<prims::Chunk>(params.h_final) + tid, prims::policy<prims::Eviction::Last>()));
	prims::sync_block();

	qwen4::LmHeadPlanes const planes = {.hi4 = params.hi4, .mid4 = params.mid4, .lo8 = params.lo8, .row_meta = params.row_meta,
	                                    .exceptions = params.exceptions, .row_offset = params.vocab_row_offset};
	uint32_t const total_rows = static_cast<uint32_t>(model::vocab_per_card), rows_per_cta = (total_rows + n_ctas - 1U) / n_ctas;
	uint32_t const row_begin = cta * rows_per_cta, row_end = (row_begin + rows_per_cta) < total_rows ? (row_begin + rows_per_cta) : total_rows;
	constexpr uint32_t top_k = static_cast<uint32_t>(lm_head_top_k);
	auto ranks_before = [] __attribute__((always_inline)) (sampling::Candidate a, sampling::Candidate b) -> bool {
		return sampling::ranks_before(a, b);
	};

	qwen4::screen_and_rescore_cta<top_k>(
	    planes, sh.x_smem, row_begin, row_end, params.row_approx, params.row_upper, sh.cta_top64,
	    params.cta_top64 + static_cast<model::Count>(cta) * lm_head_top_k, sh.warp_l1, sh.warp_l2, &sh.tau_smem, tid, prims::warp_in_block(),
	    ln, sync, sampling::Candidate{.logit = organ_detail::neg_inf_score, .id = 0x7fffffff}, organ_detail::neg_inf_score,
	    [&] __attribute__((always_inline)) (unsigned lr, unsigned gr) -> bool { return qwen4::warp_token_allowed(params.grammar_mask, lr, gr, ln); },
	    [&] __attribute__((always_inline)) (unsigned, unsigned gr) -> float {
		    return (params.presence_bitset != nullptr && params.presence_penalty != 0.0F &&
		            ((params.presence_bitset[gr >> 5U] >> (gr & 31U)) & 1U) != 0U)
		               ? params.presence_penalty
		               : 0.0F;
	    });

	if (tid == 0U) {
		prims::release_add(params.phase_sync_counter, 1U);
		if (cta == 0U) {
			prims::await_count(params.phase_sync_counter, n_ctas, prims::remote_backoff);
		}
	}
	prims::sync_block();

	if (cta == 0U && tid == 0U) {
		qwen4::reduce_cta_topk<top_k>(sh.cta_top64, sh.tmp_top64, params.cta_top64, n_ctas, ranks_before);
		if (params.use_nvlink_merge != 0U && params.peer_top64_dst != nullptr && params.local_peer_top64 != nullptr &&
		    params.peer_top64_flag != nullptr && params.local_top64_flag != nullptr) {
			qwen4::nvlink_exchange_and_merge_top64(sh.cta_top64, params.local_top64, params.peer_top64_dst, params.local_peer_top64,
			                                       params.peer_top64_flag, params.local_top64_flag, params.nvlink_generation,
			                                       params.merged_top64);
		} else {
			for (uint32_t i = 0U; i < top_k; ++i) {
				params.merged_top64[i] = sh.cta_top64[i];
			}
		}
		if (params.top64_out != nullptr) {
			sampling::Candidate* const dst = params.top64_out + static_cast<model::Count>(params.slot) * lm_head_top_k;
			for (uint32_t i = 0U; i < top_k; ++i) { dst[i] = params.merged_top64[i]; }
		}
		if (params.settled_out != nullptr) {
			sh.rule_smem = params.rule;
			params.settled_out[params.slot] = qwen4::sample_top64_from_rule(sh.rule_smem, params.merged_top64, params.position, 0U, sh.surv);
		}
	}
}

#endif

}
