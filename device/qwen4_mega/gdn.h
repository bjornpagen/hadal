// SPDX-License-Identifier: AGPL-3.0-only
//
// 30-layer Gated DeltaNet organ (TP2 split: 8 K / 16 V heads x 128 per card) with Zero-Snapshot `ReplaySSM`:
// QKV/z/a/b projections, register-ring causal conv1d(k=4), L2-normalized Q/K, 64 KiB on-chip FP32 recurrence,
// sigmoid-gated plain-weight RMSNorm, row-parallel `out_proj` + NVLink4 push, and batched `ReplaySSM` commit.
#pragma once

#include "qwen4/mma_gemm.h"
#include "qwen4/paged_kv.h"
#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/sfu.h"
#endif

namespace engine::device::qwen4_mega::gdn {

static_assert(model::gdn_k_heads_per_card == 8 && model::gdn_v_heads_per_card == 16 && model::gdn_head_dim == 128 &&
              model::gdn_conv_k == 4 && model::gdn_conv_channels_per_card == 4096 &&
              model::gdn_output_gate == model::Gate::Sigmoid && model::gdn_norm_scale == model::NormScale::Weight);

#if defined(__CUDA_ARCH__)

[[nodiscard]] __attribute__((device, always_inline)) inline auto fp16_bits_to_f32(unsigned short bits) -> float {
	unsigned const sign = (static_cast<unsigned>(bits) & 0x8000U) << 16U, exp = (static_cast<unsigned>(bits) >> 10U) & 0x1fU,
	               mant = static_cast<unsigned>(bits) & 0x03ffU;
	if (exp == 0U) { float const mag = static_cast<float>(mant) * 0x1p-24F; return sign != 0U ? -mag : mag; }
	if (exp == 31U) { return __builtin_bit_cast(float, sign | 0x7f800000U | (mant << 13U)); }
	return __builtin_bit_cast(float, sign | ((exp + 112U) << 23U) | (mant << 13U));
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto f32_to_fp16_bits(float val) -> unsigned short {
	unsigned const bits = __builtin_bit_cast(unsigned, val), sign = (bits >> 16U) & 0x8000U, abs_bits = bits & 0x7fffffffU;
	if (abs_bits > 0x7f800000U) { return static_cast<unsigned short>(sign | 0x7e00U); }
	if (abs_bits >= 0x477fe000U) { return static_cast<unsigned short>(sign | 0x7bffU); }
	if (abs_bits < 0x38800000U) {
		// Adding 0.5f aligns FP32 ULP to 2^-24 (exact IEEE binary16 subnormal quantum) for ties-to-even rounding.
		return static_cast<unsigned short>(sign | (__builtin_bit_cast(unsigned, __builtin_bit_cast(float, abs_bits) + 0x1p-1F) - 0x3f000000U));
	}
	unsigned const exp = (abs_bits >> 23U) - 112U, mant = abs_bits & 0x007fffffU;
	return static_cast<unsigned short>(sign | ((exp << 10U) + ((mant + 0x0fffU + ((mant >> 13U) & 1U)) >> 13U)));
}

struct alignas(128) GdnRecurrentShared {
	float state[model::gdn_head_dim][model::gdn_head_dim];
	float q[model::gdn_head_dim], k[model::gdn_head_dim], v[model::gdn_head_dim], out[model::gdn_head_dim];
};
static_assert(sizeof(GdnRecurrentShared) <= sizeof(MegaShared::arena) &&
              sizeof(GdnRecurrentShared) <= static_cast<decltype(sizeof(0))>(gdn_commit_budget.shared_bytes));

enum class StateTransfer : unsigned char { Load = 0, Store = 1 };
enum class GdnStepMode : unsigned char { StateOnly = 0, StateAndOutput = 1 };

/** Transfers one 128x128 V-head state between `sh.state` and persistent VRAM (`Eviction::First`, zero bank conflicts). */
template<StateTransfer Dir>
__attribute__((device, always_inline)) inline void transfer_gdn_state_smem(GdnRecurrentShared& sh, void* gdn_states, unsigned slot,
                                                                           unsigned gdn_layer, unsigned vh, model::GdnStateFormat fmt,
                                                                           unsigned warp, unsigned lane) {
	auto const once = prims::policy<prims::Eviction::First>();
	constexpr model::Count elems_per_head = model::gdn_head_dim * model::gdn_head_dim;
	model::Count const elem_base = ((static_cast<model::Count>(slot) * model::gdn_layers + gdn_layer) * model::gdn_v_heads_per_card + vh) * elems_per_head;

	if (fmt == model::GdnStateFormat::Fp32) {
		auto* const base = aligned_ptr<prims::Chunk>(gdn_states) + elem_base / 4;
#pragma unroll 4
		for (unsigned c = 0U; c < 16U; ++c) {
			unsigned const col_v = warp * 16U + c;
			prims::Chunk* const g_ptr = base + static_cast<model::Count>(col_v) * (model::gdn_head_dim / 4) + lane;
			prims::SharedAddress const s_addr = prims::shared_address(&sh.state[col_v][static_cast<model::Count>(lane) * 4U]);
			if constexpr (Dir == StateTransfer::Load) { prims::store_shared(s_addr, prims::load(g_ptr, once)); }
			else { prims::store(g_ptr, prims::load_shared(s_addr), once); }
		}
	} else {
		auto* const base = aligned_ptr<prims::Chunk>(gdn_states) + elem_base / 8;
		unsigned const row_off = lane >> 4U, chunk_col = lane & 15U;
		model::Count const col_base = static_cast<model::Count>(chunk_col) * 8U;
#pragma unroll 4
		for (unsigned c = 0U; c < 16U; c += 2U) {
			unsigned const col_v = warp * 16U + c + row_off;
			prims::Chunk* const g_ptr = base + static_cast<model::Count>(col_v) * (model::gdn_head_dim / 8) + chunk_col;
			prims::SharedAddress const s_lo = prims::shared_address(&sh.state[col_v][col_base]);
			prims::SharedAddress const s_hi = prims::shared_address(&sh.state[col_v][col_base + 4U]);
			if constexpr (Dir == StateTransfer::Load) {
				prims::Chunk const raw = prims::load(g_ptr, once);
				prims::Chunk lo{}, hi{};
#pragma unroll
				for (model::Count w = 0; w < 2; ++w) {
					lo.word[2 * w] = __builtin_bit_cast(unsigned, fp16_bits_to_f32(static_cast<unsigned short>(raw.word[w] & 0xffffU)));
					lo.word[2 * w + 1] = __builtin_bit_cast(unsigned, fp16_bits_to_f32(static_cast<unsigned short>(raw.word[w] >> 16U)));
					hi.word[2 * w] = __builtin_bit_cast(unsigned, fp16_bits_to_f32(static_cast<unsigned short>(raw.word[w + 2] & 0xffffU)));
					hi.word[2 * w + 1] = __builtin_bit_cast(unsigned, fp16_bits_to_f32(static_cast<unsigned short>(raw.word[w + 2] >> 16U)));
				}
				prims::store_shared(s_lo, lo);
				prims::store_shared(s_hi, hi);
			} else {
				prims::Chunk const lo = prims::load_shared(s_lo), hi = prims::load_shared(s_hi);
				prims::Chunk packed{};
#pragma unroll
				for (model::Count w = 0; w < 2; ++w) {
					packed.word[w] = static_cast<unsigned>(f32_to_fp16_bits(__builtin_bit_cast(float, lo.word[2 * w]))) |
					                 (static_cast<unsigned>(f32_to_fp16_bits(__builtin_bit_cast(float, lo.word[2 * w + 1]))) << 16U);
					packed.word[w + 2] = static_cast<unsigned>(f32_to_fp16_bits(__builtin_bit_cast(float, hi.word[2 * w]))) |
					                     (static_cast<unsigned>(f32_to_fp16_bits(__builtin_bit_cast(float, hi.word[2 * w + 1]))) << 16U);
				}
				prims::store(g_ptr, packed, once);
			}
		}
	}
}

/** Advances one token step of the DeltaNet recurrence in `sh.state` (deterministic butterfly reductions per column). */
template<GdnStepMode Mode>
__attribute__((device, always_inline)) inline void step_gdn_state_smem(GdnRecurrentShared& sh, float decay, float beta, unsigned warp,
                                                                       unsigned lane) {
	float k_reg[4], q_reg[4];
#pragma unroll
	for (unsigned j = 0U; j < 4U; ++j) {
		unsigned const row_k = j * 32U + lane;
		k_reg[j] = sh.k[row_k];
		q_reg[j] = Mode == GdnStepMode::StateAndOutput ? sh.q[row_k] : 0.0F;
	}
#pragma unroll 4
	for (unsigned c = 0U; c < 16U; ++c) {
		unsigned const col_v = warp * 16U + c;
		float s_reg[4], vp_part = 0.0F, o_part = 0.0F;
#pragma unroll
		for (unsigned j = 0U; j < 4U; ++j) {
			s_reg[j] = sh.state[col_v][j * 32U + lane] * decay;
			vp_part = __builtin_fmaf(s_reg[j], k_reg[j], vp_part);
		}
		float const delta = beta * (sh.v[col_v] - prims::warp_sum(vp_part));
#pragma unroll
		for (unsigned j = 0U; j < 4U; ++j) {
			float const updated = __builtin_fmaf(k_reg[j], delta, s_reg[j]);
			sh.state[col_v][j * 32U + lane] = updated;
			if constexpr (Mode == GdnStepMode::StateAndOutput) { o_part = __builtin_fmaf(updated, q_reg[j], o_part); }
		}
		if constexpr (Mode == GdnStepMode::StateAndOutput) {
			float const o_val = prims::warp_sum(o_part);
			if (lane == 0U) { sh.out[col_v] = o_val; }
		}
	}
}

/** Runs one Gated DeltaNet layer (`gdn_layer in [0..29]`) + inline NVLink4 output tile-push. */
template<prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void run_gdn_layer(MegaExec& exec, MegaParams const& params, unsigned gdn_layer,
                                                                 unsigned nvlink_slot, unsigned nvlink_gen) {
	auto const [once, reused] = qwen4::policies();
	GdnLayerWeights const& w = params.weights->gdn[gdn_layer];
	auto ws = [&] __attribute__((always_inline)) <class T>(model::Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto const* const sub_in = ws.template operator()<prims::Bf16>(mega_workspace.hc_sub_in);
	auto* const qkv_raw = ws.template operator()<prims::Bf16>(mega_workspace.gdn_qkv_raw_ring) +
	                      static_cast<model::Count>(gdn_layer) * model::max_verify_rows * model::gdn_conv_channels_per_card;
	auto* const qkv_act = ws.template operator()<prims::Bf16>(mega_workspace.gdn_qkv_act);
	auto* const z_buf = ws.template operator()<prims::Bf16>(mega_workspace.gdn_z_buf);
	auto* const ab_buf = ws.template operator()<float>(mega_workspace.gdn_ab_buf);
	auto* const out_buf = ws.template operator()<prims::Bf16>(mega_workspace.gdn_out_buf);
	auto* const replay_ring = ws.template operator()<GdnReplayEntry>(mega_workspace.gdn_replay_ring) + static_cast<model::Count>(gdn_layer) * model::max_verify_rows;

	constexpr unsigned qkv_row_tiles = static_cast<unsigned>(model::gdn_conv_channels_per_card / 64);
	constexpr unsigned z_row_tiles = static_cast<unsigned>(model::gdn_v_heads_per_card * model::gdn_head_dim / 64);
	constexpr unsigned conv_ctas = static_cast<unsigned>(model::gdn_conv_channels_per_card / static_cast<model::Count>(mega_threads));
	static_assert(qkv_row_tiles + 2U <= persistent_ctas && z_row_tiles <= persistent_ctas && conv_ctas <= persistent_ctas);

	if (exec.cta < qkv_row_tiles) {
		warp_specialized_dense_gemm<GemmOutput::Linear, DenseDecoder, static_cast<unsigned>(model::gdn_conv_channels_per_card),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, w.qkv_proj, w.qkv_scales, qkv_raw,
		                                                                  params.active_rows, exec.cta);
	} else if (exec.cta < qkv_row_tiles + 2U) {
		struct AbShared { float warp_acc[8][16][8]; };
		auto& sh = arena_as<AbShared>(*exec.smem);
		unsigned const is_b = exec.cta - qkv_row_tiles;
		unsigned const n_tiles = (params.active_rows + static_cast<unsigned>(mma_tile_n) - 1U) / static_cast<unsigned>(mma_tile_n);
		for (unsigned nt = 0U; nt < n_tiles; ++nt) {
			unsigned const tok_base = nt * 8U;
			qwen4::bf16_mma_m16_splitk_partial<8U, static_cast<unsigned>(model::hidden)>(
			    is_b == 0U ? w.a_proj : w.b_proj, sub_in, tok_base, params.active_rows, exec.warp, exec.lane, sh.warp_acc[exec.warp]);
			exec.sync_cta();
			if (exec.tid < 16U * 8U) {
				unsigned const vh = exec.tid / 8U, col = exec.tid % 8U, row = tok_base + col;
				if (row < params.active_rows) {
					float total = 0.0F;
#pragma unroll
					for (unsigned wi = 0U; wi < 8U; ++wi) { total += sh.warp_acc[wi][vh][col]; }
					ab_buf[static_cast<model::Count>(row) * (2 * model::gdn_v_heads_per_card) +
					       static_cast<model::Count>(is_b) * model::gdn_v_heads_per_card + vh] = total;
				}
			}
			exec.sync_cta();
		}
	}
	// Z shares only immutable input with QKV and A/B. Idle CTAs can start Z immediately.
	constexpr unsigned z_begin = static_cast<unsigned>(persistent_ctas) - z_row_tiles;
	if (exec.cta >= z_begin) {
		warp_specialized_dense_gemm<GemmOutput::Linear, DenseDecoder, static_cast<unsigned>(model::gdn_v_heads_per_card * model::gdn_head_dim),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, w.z_proj, w.z_scales, z_buf, params.active_rows,
		                                                                  exec.cta - z_begin);
	}
	exec.sync_grid(params.workspace);

	if (exec.cta < conv_ctas && exec.tid < static_cast<unsigned>(mega_threads / 2)) {
		unsigned const pair = exec.cta * static_cast<unsigned>(mega_threads / 2) + exec.tid;
		float w0[4], w1[4];
#pragma unroll
		for (unsigned k = 0U; k < 4U; ++k) {
			w0[k] = load_bf16_at(w.conv_weight, static_cast<model::Count>(2U * pair) * model::gdn_conv_k + k, once);
			w1[k] = load_bf16_at(w.conv_weight, static_cast<model::Count>(2U * pair + 1U) * model::gdn_conv_k + k, once);
		}
		unsigned const slot_mask = qwen4::active_slot_mask(params.active_row_mask, params.row_slots, params.active_rows);
		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) { continue; }
			model::Count const st_base = (static_cast<model::Count>(slot) * model::gdn_layers + gdn_layer) * (model::gdn_conv_k - 1) * model::gdn_conv_channels_per_card;
			float sa[3], sb[3];
#pragma unroll
			for (model::Count s = 0; s < 3; ++s) {
				prims::Bf16x2 const ps = load_bf16x2_at(params.gdn_conv_states + st_base + s * model::gdn_conv_channels_per_card, pair, once);
				sa[s] = prims::widen_first(ps);
				sb[s] = prims::widen_second(ps);
			}
			for (unsigned row = 0U; row < params.active_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) { continue; }
				model::Count const rb = static_cast<model::Count>(row) * model::gdn_conv_channels_per_card;
				prims::Bf16x2 const xp = load_bf16x2_at(qkv_raw + rb, pair, reused);
				float const x0 = prims::widen_first(xp), x1 = prims::widen_second(xp);
				float const c0 = prims::sfu::fast_silu(__builtin_fmaf(w0[3], x0, __builtin_fmaf(w0[2], sa[2], __builtin_fmaf(w0[1], sa[1], w0[0] * sa[0]))));
				float const c1 = prims::sfu::fast_silu(__builtin_fmaf(w1[3], x1, __builtin_fmaf(w1[2], sb[2], __builtin_fmaf(w1[1], sb[1], w1[0] * sb[0]))));
				sa[0] = sa[1]; sa[1] = sa[2]; sa[2] = x0;
				sb[0] = sb[1]; sb[1] = sb[2]; sb[2] = x1;
				store_bf16x2_at(qkv_act + rb, pair, prims::pack_bf16x2(c0, c1), reused);
			}
		}
	}
	exec.sync_grid(params.workspace);

	constexpr float inv_sqrt_128 = 0.08838834764831845F;
	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		model::Count const rb = static_cast<model::Count>(row) * model::gdn_conv_channels_per_card;
		for (unsigned is_k = 0U; is_k < 2U; ++is_k) {
			model::Count const hoff = rb + (static_cast<model::Count>(is_k) * model::gdn_k_heads_per_card + exec.warp) * model::gdn_head_dim;
			float v[4];
			qwen4::load_bf16_quad(qkv_act + hoff, exec.lane, reused, v);
			float const sq = __builtin_fmaf(v[3], v[3], __builtin_fmaf(v[2], v[2], __builtin_fmaf(v[1], v[1], v[0] * v[0])));
			float const scale = prims::sfu::rsqrt_approx(prims::warp_sum(sq) + model::rms_eps) * (is_k == 0U ? inv_sqrt_128 : 1.0F);
#pragma unroll
			for (int i = 0; i < 4; ++i) { v[i] *= scale; }
			qwen4::store_bf16_quad(qkv_act + hoff, exec.lane, v, reused);
		}
	}
	exec.sync_grid(params.workspace);

	if (exec.cta < static_cast<unsigned>(model::gdn_v_heads_per_card)) {
		auto& sh = arena_as<GdnRecurrentShared>(*exec.smem);
		unsigned const vh = exec.cta, kh = vh / static_cast<unsigned>(model::gdn_v_heads_per_card / model::gdn_k_heads_per_card);
		float const neg_exp_a_log = -prims::sfu::fast_exp(w.a_log[vh]), dt_bias_val = w.dt_bias[vh];
		constexpr float inv_head_dim = 1.0F / static_cast<float>(model::gdn_head_dim);
		unsigned const slot_mask = qwen4::active_slot_mask(params.active_row_mask, params.row_slots, params.active_rows);

		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) { continue; }
			transfer_gdn_state_smem<StateTransfer::Load>(sh, params.gdn_states, slot, gdn_layer, vh, params.gdn_state_format, exec.warp, exec.lane);
			exec.sync_cta();

			for (unsigned row = 0U; row < params.active_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) { continue; }
				model::Count const row_qkv = static_cast<model::Count>(row) * model::gdn_conv_channels_per_card;
				if (exec.tid < static_cast<unsigned>(model::gdn_head_dim / 2)) {
					model::Count const t2 = model::Count{2} * exec.tid;
					prims::Bf16x2 const qp = load_bf16x2_at(qkv_act + row_qkv + static_cast<model::Count>(kh) * model::gdn_head_dim, exec.tid, reused);
					prims::Bf16x2 const kp = load_bf16x2_at(qkv_act + row_qkv + (model::gdn_k_heads_per_card + kh) * model::gdn_head_dim, exec.tid, reused);
					prims::Bf16x2 const vp = load_bf16x2_at(qkv_act + row_qkv + (2 * model::gdn_k_heads_per_card + vh) * model::gdn_head_dim, exec.tid, reused);
					sh.q[t2] = prims::widen_first(qp); sh.q[t2 + 1] = prims::widen_second(qp);
					sh.k[t2] = prims::widen_first(kp); sh.k[t2 + 1] = prims::widen_second(kp);
					sh.v[t2] = prims::widen_first(vp); sh.v[t2 + 1] = prims::widen_second(vp);
					GdnReplayEntry& rec = replay_ring[row];
					if ((vh & 1U) == 0U) { store_bf16x2_at(rec.k + static_cast<model::Count>(kh) * model::gdn_head_dim, exec.tid, kp, once); }
					store_bf16x2_at(rec.v + static_cast<model::Count>(vh) * model::gdn_head_dim, exec.tid, vp, once);
				}
				model::Count const ab_off = static_cast<model::Count>(row) * (2 * model::gdn_v_heads_per_card);
				float const decay = prims::sfu::fast_exp(neg_exp_a_log * prims::sfu::fast_softplus(ab_buf[ab_off + vh] + dt_bias_val));
				float const beta = prims::sfu::fast_sigmoid(ab_buf[ab_off + model::gdn_v_heads_per_card + vh]);
				if (exec.tid == 0U) { replay_ring[row].decay[vh] = decay; replay_ring[row].beta[vh] = beta; }
				exec.sync_cta();
				step_gdn_state_smem<GdnStepMode::StateAndOutput>(sh, decay, beta, exec.warp, exec.lane);
				exec.sync_cta();

				if (exec.warp == 0U) {
					model::Count const z_off = (static_cast<model::Count>(row) * model::gdn_v_heads_per_card + vh) * model::gdn_head_dim;
					float o[4], zv[4], nv[4], sq = 0.0F;
#pragma unroll
					for (unsigned i = 0U; i < 4U; ++i) { o[i] = sh.out[model::Count{4} * exec.lane + i]; sq = __builtin_fmaf(o[i], o[i], sq); }
					float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(prims::warp_sum(sq), inv_head_dim, model::rms_eps));
					qwen4::load_bf16_quad(z_buf + z_off, exec.lane, reused, zv);
					qwen4::load_bf16_quad(w.out_norm, exec.lane, once, nv);
#pragma unroll
					for (int i = 0; i < 4; ++i) { o[i] = o[i] * inv_rms * nv[i] * prims::sfu::fast_sigmoid(zv[i]); }
					qwen4::store_bf16_quad(out_buf + z_off, exec.lane, o, reused);
				}
				exec.sync_cta();
			}
		}
	}
	exec.sync_grid(params.workspace);

	warp_specialized_dense_gemm_and_nvlink_push<DenseDecoder, static_cast<unsigned>(model::gdn_v_heads_per_card * model::gdn_head_dim)>(
	    exec, params.workspace, params.peer_workspace, out_buf, w.out_proj, w.out_scales, params.active_rows, nvlink_slot, nvlink_gen);
}

/** Batched `ReplaySSM` commit: commits ONLY accepted tokens `0..accepted_rows-1` into GDN/PLE/Indexer persistent state. */
__attribute__((device, always_inline)) inline void run_gdn_replay_commit(GdnCommitParams const& params) {
	auto& sh = prims::shared_layout<gdn_commit_budget, GdnRecurrentShared>();
	unsigned const cta = prims::block(), tid = prims::thread_in_block(), warp = prims::warp_in_block(), lane = prims::lane();
	auto const [once, reused] = qwen4::policies();
	unsigned const slot_mask = qwen4::active_slot_mask(params.active_row_mask, params.row_slots, params.accepted_rows);

	constexpr unsigned total_heads = static_cast<unsigned>(model::gdn_layers * model::gdn_v_heads_per_card);
	for (unsigned work = cta; work < total_heads; work += static_cast<unsigned>(persistent_ctas)) {
		unsigned const gdn_layer = work / static_cast<unsigned>(model::gdn_v_heads_per_card), vh = work % static_cast<unsigned>(model::gdn_v_heads_per_card);
		unsigned const kh = vh / static_cast<unsigned>(model::gdn_v_heads_per_card / model::gdn_k_heads_per_card);
		auto const* const replay_ring = ws_ptr<GdnReplayEntry>(params.workspace, mega_workspace.gdn_replay_ring) + static_cast<model::Count>(gdn_layer) * model::max_verify_rows;
		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) { continue; }
			transfer_gdn_state_smem<StateTransfer::Load>(sh, params.gdn_states, slot, gdn_layer, vh, params.state_format, warp, lane);
			prims::NamedBarrier<1, 8>::sync();
			for (unsigned row = 0U; row < params.accepted_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) { continue; }
				GdnReplayEntry const& rec = replay_ring[row];
				if (tid < static_cast<unsigned>(model::gdn_head_dim / 2)) {
					model::Count const t2 = model::Count{2} * tid;
					prims::Bf16x2 const kp = load_bf16x2_at(rec.k + static_cast<model::Count>(kh) * model::gdn_head_dim, tid, once);
					prims::Bf16x2 const vp = load_bf16x2_at(rec.v + static_cast<model::Count>(vh) * model::gdn_head_dim, tid, once);
					sh.k[t2] = prims::widen_first(kp); sh.k[t2 + 1] = prims::widen_second(kp);
					sh.v[t2] = prims::widen_first(vp); sh.v[t2 + 1] = prims::widen_second(vp);
				}
				prims::NamedBarrier<1, 8>::sync();
				step_gdn_state_smem<GdnStepMode::StateOnly>(sh, rec.decay[vh], rec.beta[vh], warp, lane);
				prims::NamedBarrier<1, 8>::sync();
			}
			transfer_gdn_state_smem<StateTransfer::Store>(sh, params.gdn_states, slot, gdn_layer, vh, params.state_format, warp, lane);
			prims::NamedBarrier<1, 8>::sync();
		}
	}

	auto commit_conv_ring = [&] __attribute__((always_inline)) (auto* dst_state, prims::Bf16 const* raw_ring, model::Count state_len,
	                                                            model::Count channels, model::Count slot_stride, model::Count layer_off,
	                                                            model::Count pair) {
		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) { continue; }
			model::Count const st_base = static_cast<model::Count>(slot) * slot_stride + layer_off;
			for (unsigned row = 0U; row < params.accepted_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) { continue; }
				for (model::Count s = 0; s + 1 < state_len; ++s) {
					store_bf16x2_at(dst_state + st_base + s * channels, pair, load_bf16x2_at(dst_state + st_base + (s + 1) * channels, pair, once), reused);
				}
				store_bf16x2_at(dst_state + st_base + (state_len - 1) * channels, pair,
				                load_bf16x2_at(raw_ring + static_cast<model::Count>(row) * channels, pair, once), reused);
			}
		}
	};

	constexpr unsigned conv_pairs = static_cast<unsigned>(model::gdn_conv_channels_per_card / 2);
	constexpr model::Count gdn_slot_stride = model::gdn_layers * (model::gdn_conv_k - 1) * model::gdn_conv_channels_per_card;
	for (unsigned gdn_layer = cta; gdn_layer < static_cast<unsigned>(model::gdn_layers); gdn_layer += static_cast<unsigned>(persistent_ctas)) {
		auto const* const qkv_raw = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.gdn_qkv_raw_ring) +
		                            static_cast<model::Count>(gdn_layer) * model::max_verify_rows * model::gdn_conv_channels_per_card;
		model::Count const layer_off = static_cast<model::Count>(gdn_layer) * (model::gdn_conv_k - 1) * model::gdn_conv_channels_per_card;
		for (unsigned pair = tid; pair < conv_pairs; pair += static_cast<unsigned>(mega_threads)) {
			commit_conv_ring(params.gdn_conv_states, qkv_raw, model::gdn_conv_k - 1, model::gdn_conv_channels_per_card, gdn_slot_stride, layer_off, pair);
		}
	}

	if (params.ple_conv_states != nullptr && cta < static_cast<unsigned>(model::hc_hidden / static_cast<model::Count>(mega_threads)) &&
	    tid < static_cast<unsigned>(mega_threads / 2)) {
		commit_conv_ring(params.ple_conv_states, ws_ptr<prims::Bf16>(params.workspace, mega_workspace.ple_conv_in_ring),
		                 model::ple_conv_state_len, model::hc_hidden, model::ple_conv_state_len * model::hc_hidden, 0,
		                 static_cast<model::Count>(cta) * static_cast<model::Count>(mega_threads / 2) + tid);
	}

	if (params.idx_k_pool != nullptr && params.idx_k_tail != nullptr && params.block_tables != nullptr && params.row_positions != nullptr) {
		using TrunkPool = qwen4::PagedKvPool<model::qsa_layers>;
		auto const* const idx_raw_ring = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.qsa_idx_k_raw_ring);
		auto const* const idx_staged = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.qsa_idx_k_staged);
		auto const* const idx_staged_blk = ws_ptr<unsigned>(params.workspace, mega_workspace.qsa_idx_k_staged_blk);
		auto copy_128 = [&] __attribute__((always_inline)) (prims::Bf16* dst, prims::Bf16 const* src, auto store_pol) {
			store_bf16x2_at(dst, model::Count{2} * lane, load_bf16x2_at(src, model::Count{2} * lane, once), store_pol);
			store_bf16x2_at(dst, model::Count{2} * lane + 1, load_bf16x2_at(src, model::Count{2} * lane + 1, once), store_pol);
		};
		for (unsigned qsa_layer = cta; qsa_layer < static_cast<unsigned>(model::qsa_layers); qsa_layer += static_cast<unsigned>(persistent_ctas)) {
			if (warp != 0U) { continue; }
			for (unsigned row = 0U; row < params.accepted_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row)) { continue; }
				unsigned const slot = params.row_slots[row], pos = params.row_positions[row], tail_idx = pos % static_cast<unsigned>(model::idx_compress_ratio);
				model::Count const raw_off = (static_cast<model::Count>(qsa_layer) * model::max_verify_rows + row) * model::idx_head_dim;
				copy_128(params.idx_k_tail + TrunkPool::idx_k_tail_offset(slot, qsa_layer, tail_idx), idx_raw_ring + raw_off, reused);
				if (tail_idx == static_cast<unsigned>(model::idx_compress_ratio - 1)) {
					unsigned const blk_id = idx_staged_blk[static_cast<model::Count>(qsa_layer) * model::max_verify_rows + row];
					qwen4::KvAddress const addr = TrunkPool::resolve_address(params.block_tables, slot, blk_id * static_cast<unsigned>(model::idx_compress_ratio));
					copy_128(params.idx_k_pool + TrunkPool::idx_k_elem_offset(addr.phys_block, qsa_layer, addr.in_block / static_cast<unsigned>(model::idx_compress_ratio)),
					         idx_staged + raw_off, once);
				}
			}
		}
	}
}

#endif

}
