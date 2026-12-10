// SPDX-License-Identifier: AGPL-3.0-only
//
// 30-layer Gated DeltaNet organ (TP2 split: 8 K / 16 V heads x 128 per card) with Zero-Snapshot `ReplaySSM`:
// - QKV/z projections via `WeightTileDecoder<DenseDecoder>` + BF16 a/b projections
// - Causal depthwise conv1d(k=4) + fast_silu with strict active-row masking (never mutating persistent state during verify)
// - L2-normalized Q (scaled by 1/sqrt(128)) and K; `g = -exp(A_log) * fast_softplus(a + dt_bias)`; `beta = fast_sigmoid(b)`
// - On-chip 64 KiB SMEM FP32 recurrence writing compact `(k, v, decay, beta)` replay entries (ZERO 60 MiB snapshots!)
// - Sigmoid-gated RMSNorm (`rmsnorm(o) * fast_sigmoid(z)`) + row-parallel `out_proj` + inline NVLink4 tile-push
// - Batched `gdn_replay_commit` committing ONLY accepted tokens `0..accepted-1` into persistent FP32/FP16 state + conv window.
#pragma once

#include "qwen4_mega/layout.h"

#if defined(__CUDA_ARCH__)
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/reduce.h"
#include "prims/sfu.h"
#endif

namespace engine::device::qwen4_mega::gdn {

static_assert(model::gdn_k_heads_per_card == 8 && model::gdn_v_heads_per_card == 16 && model::gdn_head_dim == 128);
static_assert(model::gdn_conv_k == 4 && model::gdn_conv_channels_per_card == 4096);
static_assert(model::gdn_output_gate == model::Gate::Sigmoid, "Qwen4 GDN uses sigmoid output gate, not SiLU");
static_assert(model::gdn_norm_scale == model::NormScale::Weight, "Qwen4 GDN output RMSNorm uses plain weight scaling");

#if defined(__CUDA_ARCH__)

/** Pure software IEEE FP16 (binary16) -> FP32 bit conversion for optional FP16 GDN persistent state storage. */
[[nodiscard]] __attribute__((device)) inline auto fp16_bits_to_f32(unsigned short bits) -> float {
	unsigned const sign = (static_cast<unsigned>(bits) & 0x8000U) << 16U;
	unsigned const exp = (static_cast<unsigned>(bits) >> 10U) & 0x1fU;
	unsigned const mant = static_cast<unsigned>(bits) & 0x03ffU;
	if (exp == 0U) {
		float const mag = static_cast<float>(mant) * 0x1p-24F;
		return sign != 0U ? -mag : mag;
	}
	if (exp == 31U) {
		return __builtin_bit_cast(float, sign | 0x7f800000U | (mant << 13U));
	}
	return __builtin_bit_cast(float, sign | ((exp + 112U) << 23U) | (mant << 13U));
}

/** Pure software FP32 -> IEEE FP16 (binary16) round-to-nearest-even conversion for FP16 GDN state commits. */
[[nodiscard]] __attribute__((device)) inline auto f32_to_fp16_bits(float val) -> unsigned short {
	unsigned const bits = __builtin_bit_cast(unsigned, val);
	unsigned const sign = (bits >> 16U) & 0x8000U;
	unsigned const abs_bits = bits & 0x7fffffffU;
	if (abs_bits > 0x7f800000U) {
		return static_cast<unsigned short>(sign | 0x7e00U);
	}
	if (abs_bits >= 0x477fe000U) {
		return static_cast<unsigned short>(sign | 0x7bffU);
	}
	if (abs_bits < 0x38800000U) {
		// Adding 0.5f aligns FP32 ULP to 2^-24 (exact IEEE binary16 subnormal quantum) for ties-to-even rounding.
		constexpr float fp16_subnormal_shifter = 0x1p-1F;
		constexpr unsigned fp16_subnormal_base = 0x3f000000U;
		float const mag = __builtin_bit_cast(float, abs_bits);
		unsigned const shifted = __builtin_bit_cast(unsigned, mag + fp16_subnormal_shifter);
		return static_cast<unsigned short>(sign | (shifted - fp16_subnormal_base));
	}
	unsigned const exp = (abs_bits >> 23U) - 112U;
	unsigned const mant = abs_bits & 0x007fffffU;
	unsigned const rounded = mant + 0x0fffU + ((mant >> 13U) & 1U);
	return static_cast<unsigned short>(sign | (exp << 10U) + (rounded >> 13U));
}

/** Bank-conflict-free SMEM tile for one 128 x 128 FP32 GDN recurrent state (`col_v` major, lane-striped `row_k`). */
struct alignas(128) GdnRecurrentShared {
	float state[model::gdn_head_dim][model::gdn_head_dim];
	float q[model::gdn_head_dim];
	float k[model::gdn_head_dim];
	float v[model::gdn_head_dim];
	float out[model::gdn_head_dim];
};

static_assert(sizeof(GdnRecurrentShared) <= sizeof(MegaShared::arena), "64 KiB GDN state + 2 KiB vectors fit in MegaShared::arena");
static_assert(sizeof(GdnRecurrentShared) <= static_cast<decltype(sizeof(0))>(gdn_commit_budget.shared_bytes),
              "GdnRecurrentShared fits inside gdn_commit_budget.shared_bytes");

/** Loads one 128x128 V-head state into `sh.state` with `Eviction::First` (zero bank conflicts on `row_k = j*32 + lane`). */
__attribute__((device, always_inline)) inline void load_gdn_state_to_smem(GdnRecurrentShared& sh, void const* gdn_states, unsigned slot,
                                                           unsigned gdn_layer, unsigned vh, model::GdnStateFormat fmt, unsigned warp,
                                                           unsigned lane) {
	auto const once = prims::policy<prims::Eviction::First>();
	constexpr model::Count elems_per_head = model::gdn_head_dim * model::gdn_head_dim;
	model::Count const head_flat =
	    (static_cast<model::Count>(slot) * model::gdn_layers + gdn_layer) * model::gdn_v_heads_per_card + vh;
	model::Count const elem_base = head_flat * elems_per_head;

	if (fmt == model::GdnStateFormat::Fp32) {
		auto const* const base = reinterpret_cast<unsigned const*>(gdn_states) + elem_base;
#pragma unroll 4
		for (unsigned c = 0U; c < 16U; ++c) {
			unsigned const col_v = warp * 16U + c;
#pragma unroll
			for (unsigned j = 0U; j < 4U; ++j) {
				unsigned const row_k = j * 32U + lane;
				unsigned const raw = prims::load_word(base + static_cast<model::Count>(col_v) * model::gdn_head_dim + row_k, once);
				sh.state[col_v][row_k] = __builtin_bit_cast(float, raw);
			}
		}
	} else {
		auto const* const base = reinterpret_cast<unsigned const*>(gdn_states) + elem_base / 2;
#pragma unroll 4
		for (unsigned c = 0U; c < 16U; ++c) {
			unsigned const col_v = warp * 16U + c;
#pragma unroll
			for (model::Count j = 0; j < 2; ++j) {
				model::Count const pair_idx = j * 32 + lane;
				unsigned const raw = prims::load_word(base + static_cast<model::Count>(col_v) * (model::gdn_head_dim / 2) + pair_idx, once);
				sh.state[col_v][2 * pair_idx] = fp16_bits_to_f32(static_cast<unsigned short>(raw & 0xffffU));
				sh.state[col_v][2 * pair_idx + 1] = fp16_bits_to_f32(static_cast<unsigned short>(raw >> 16U));
			}
		}
	}
}

/** Stores one committed 128x128 V-head state from `sh.state` back to persistent VRAM (`Eviction::First`). */
__attribute__((device, always_inline)) inline void store_gdn_state_from_smem(GdnRecurrentShared const& sh, void* gdn_states, unsigned slot,
                                                              unsigned gdn_layer, unsigned vh, model::GdnStateFormat fmt, unsigned warp,
                                                              unsigned lane) {
	auto const once = prims::policy<prims::Eviction::First>();
	constexpr model::Count elems_per_head = model::gdn_head_dim * model::gdn_head_dim;
	model::Count const head_flat =
	    (static_cast<model::Count>(slot) * model::gdn_layers + gdn_layer) * model::gdn_v_heads_per_card + vh;
	model::Count const elem_base = head_flat * elems_per_head;

	if (fmt == model::GdnStateFormat::Fp32) {
		auto* const base = reinterpret_cast<unsigned*>(gdn_states) + elem_base;
#pragma unroll 4
		for (unsigned c = 0U; c < 16U; ++c) {
			unsigned const col_v = warp * 16U + c;
#pragma unroll
			for (unsigned j = 0U; j < 4U; ++j) {
				unsigned const row_k = j * 32U + lane;
				prims::store_word(base + static_cast<model::Count>(col_v) * model::gdn_head_dim + row_k,
				                  __builtin_bit_cast(unsigned, sh.state[col_v][row_k]), once);
			}
		}
	} else {
		auto* const base = reinterpret_cast<unsigned*>(gdn_states) + elem_base / 2;
#pragma unroll 4
		for (unsigned c = 0U; c < 16U; ++c) {
			unsigned const col_v = warp * 16U + c;
#pragma unroll
			for (model::Count j = 0; j < 2; ++j) {
				model::Count const pair_idx = j * 32 + lane;
				unsigned const lo = static_cast<unsigned>(f32_to_fp16_bits(sh.state[col_v][2 * pair_idx]));
				unsigned const hi = static_cast<unsigned>(f32_to_fp16_bits(sh.state[col_v][2 * pair_idx + 1]));
				prims::store_word(base + static_cast<model::Count>(col_v) * (model::gdn_head_dim / 2) + pair_idx, lo | (hi << 16U), once);
			}
		}
	}
}

/** Advances one token step of the DeltaNet recurrence in `sh.state` (deterministic butterfly reductions per column). */
__attribute__((device, always_inline)) inline void step_gdn_state_smem(GdnRecurrentShared& sh, float decay, float beta, unsigned warp, unsigned lane,
                                                        bool compute_output) {
	float k_reg[4];
	float q_reg[4];
#pragma unroll
	for (unsigned j = 0U; j < 4U; ++j) {
		unsigned const row_k = j * 32U + lane;
		k_reg[j] = sh.k[row_k];
		q_reg[j] = compute_output ? sh.q[row_k] : 0.0F;
	}

#pragma unroll 4
	for (unsigned c = 0U; c < 16U; ++c) {
		unsigned const col_v = warp * 16U + c;
		float s_reg[4];
		float vp_part = 0.0F;
#pragma unroll
		for (unsigned j = 0U; j < 4U; ++j) {
			unsigned const row_k = j * 32U + lane;
			s_reg[j] = sh.state[col_v][row_k] * decay;
			vp_part = __builtin_fmaf(s_reg[j], k_reg[j], vp_part);
		}
		float const v_pred = prims::warp_sum(vp_part);
		float const delta = beta * (sh.v[col_v] - v_pred);

		float o_part = 0.0F;
#pragma unroll
		for (unsigned j = 0U; j < 4U; ++j) {
			unsigned const row_k = j * 32U + lane;
			float const updated = __builtin_fmaf(k_reg[j], delta, s_reg[j]);
			sh.state[col_v][row_k] = updated;
			if (compute_output) {
				o_part = __builtin_fmaf(updated, q_reg[j], o_part);
			}
		}
		if (compute_output) {
			float const o_val = prims::warp_sum(o_part);
			if (lane == 0U) {
				sh.out[col_v] = o_val;
			}
		}
	}
}

/** Runs one Gated DeltaNet layer (`gdn_layer in [0..29]`) + inline NVLink4 output tile-push. */
template<prims::WeightTileDecoder DenseDecoder>
__attribute__((device, always_inline)) inline void run_gdn_layer(MegaExec& exec, MegaParams const& params, unsigned gdn_layer, unsigned nvlink_slot,
                                                  unsigned nvlink_gen) {
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	GdnLayerWeights const& w = params.weights->gdn[gdn_layer];
	auto const* const sub_in = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.hc_sub_in);
	auto* const qkv_raw = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.gdn_qkv_raw_ring) +
	                      static_cast<model::Count>(gdn_layer) * model::max_verify_rows * model::gdn_conv_channels_per_card;
	auto* const qkv_act = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.gdn_qkv_act);
	auto* const z_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.gdn_z_buf);
	auto* const ab_buf = ws_ptr<float>(params.workspace, mega_workspace.gdn_ab_buf);
	auto* const out_buf = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.gdn_out_buf);
	auto* const replay_ring =
	    ws_ptr<GdnReplayEntry>(params.workspace, mega_workspace.gdn_replay_ring) + static_cast<model::Count>(gdn_layer) * model::max_verify_rows;
	auto* const local_part = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.sublayer_local_partial) +
	                         static_cast<model::Count>(nvlink_slot) * model::max_verify_rows * model::hidden;

	// Step 1: QKV [4096 x 2048] (CTAs 0..63), z [2048 x 2048] (all CTAs strided), and sensitive BF16 a/b [16 x 2048].
	constexpr unsigned qkv_row_tiles = static_cast<unsigned>(model::gdn_conv_channels_per_card / 64);
	constexpr unsigned z_row_tiles = static_cast<unsigned>(model::gdn_v_heads_per_card * model::gdn_head_dim / 64);
	static_assert(qkv_row_tiles == 64U && z_row_tiles == 32U);

	if (exec.cta < qkv_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::gdn_conv_channels_per_card),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, w.qkv_proj, w.qkv_scales, qkv_raw,
		                                                                  params.active_rows, exec.cta, exec.cta + 1U);
	} else if (exec.cta < qkv_row_tiles + static_cast<unsigned>(model::gdn_v_heads_per_card)) {
		// CTAs 64..79 compute sensitive BF16 a_proj and b_proj for V-head `vh = cta - 64` concurrently with QKV.
		struct AbShared {
			float warp_scratch[8];
		};
		static_assert(sizeof(AbShared) <= sizeof(MegaShared::arena));
		AbShared& sh = arena_as<AbShared>(*exec.smem);
		unsigned const vh = exec.cta - qkv_row_tiles;
		auto const* const wa_chunks = aligned_ptr<prims::Chunk>(w.a_proj + static_cast<model::Count>(vh) * model::hidden);
		auto const* const wb_chunks = aligned_ptr<prims::Chunk>(w.b_proj + static_cast<model::Count>(vh) * model::hidden);

		for (unsigned row = 0U; row < params.active_rows; ++row) {
			auto const* const x_chunks = aligned_ptr<prims::Chunk>(sub_in + static_cast<model::Count>(row) * model::hidden);
			prims::Chunk const xc = prims::load(x_chunks + exec.tid, reused);
			prims::Chunk const ac = prims::load_constant(wa_chunks + exec.tid, once);
			prims::Chunk const bc = prims::load_constant(wb_chunks + exec.tid, once);
			float a_part = 0.0F;
			float b_part = 0.0F;
#pragma unroll
			for (unsigned p = 0U; p < 4U; ++p) {
				prims::Bf16x2 const xp = {.bits = xc.word[p]};
				prims::Bf16x2 const ap = {.bits = ac.word[p]};
				prims::Bf16x2 const bp = {.bits = bc.word[p]};
				float const x0 = prims::widen_first(xp);
				float const x1 = prims::widen_second(xp);
				a_part = __builtin_fmaf(prims::widen_first(ap), x0, a_part);
				a_part = __builtin_fmaf(prims::widen_second(ap), x1, a_part);
				b_part = __builtin_fmaf(prims::widen_first(bp), x0, b_part);
				b_part = __builtin_fmaf(prims::widen_second(bp), x1, b_part);
			}
			float const a_val = exec.block_sum_f32(a_part, sh.warp_scratch);
			float const b_val = exec.block_sum_f32(b_part, sh.warp_scratch);
			if (exec.tid == 0U) {
				model::Count const ab_off = static_cast<model::Count>(row) * (2 * model::gdn_v_heads_per_card);
				ab_buf[ab_off + vh] = a_val;
				ab_buf[ab_off + model::gdn_v_heads_per_card + vh] = b_val;
			}
		}
	}
	exec.sync_grid(params.workspace);

	if (exec.cta < z_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::gdn_v_heads_per_card * model::gdn_head_dim),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, w.z_proj, w.z_scales, z_buf, params.active_rows,
		                                                                  exec.cta, exec.cta + 1U);
	}
	exec.sync_grid(params.workspace);

	// Step 2: Causal depthwise conv1d(k=4) + fast_silu across 4096 channels in registers (zero persistent state mutation!).
	// 16 CTAs x 128 channel-pairs = 2048 pairs = 4096 channels.
	constexpr unsigned conv_ctas = static_cast<unsigned>(model::gdn_conv_channels_per_card / static_cast<model::Count>(mega_threads));
	static_assert(conv_ctas == 16U);
	if (exec.cta < conv_ctas && exec.tid < static_cast<unsigned>(mega_threads / 2)) {
		unsigned const pair = exec.cta * static_cast<unsigned>(mega_threads / 2) + exec.tid;
		unsigned const ch0 = 2U * pair;
		unsigned const ch1 = ch0 + 1U;

		float const w0_0 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::gdn_conv_k + 0U, once);
		float const w0_1 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::gdn_conv_k + 1U, once);
		float const w0_2 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::gdn_conv_k + 2U, once);
		float const w0_3 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch0) * model::gdn_conv_k + 3U, once);
		float const w1_0 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::gdn_conv_k + 0U, once);
		float const w1_1 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::gdn_conv_k + 1U, once);
		float const w1_2 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::gdn_conv_k + 2U, once);
		float const w1_3 = load_bf16_at(w.conv_weight, static_cast<model::Count>(ch1) * model::gdn_conv_k + 3U, once);

		unsigned slot_mask = 0U;
		for (unsigned r = 0U; r < params.active_rows; ++r) {
			if (row_is_active(params.active_row_mask, r)) {
				slot_mask |= 1U << params.row_slots[r];
			}
		}

		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) {
				continue;
			}
			model::Count const st_base =
			    (static_cast<model::Count>(slot) * model::gdn_layers + gdn_layer) * (model::gdn_conv_k - 1) * model::gdn_conv_channels_per_card;
			prims::Bf16x2 const p0 = load_bf16x2_at(params.gdn_conv_states + st_base + 0 * model::gdn_conv_channels_per_card, pair, once);
			prims::Bf16x2 const p1 = load_bf16x2_at(params.gdn_conv_states + st_base + 1 * model::gdn_conv_channels_per_card, pair, once);
			prims::Bf16x2 const p2 = load_bf16x2_at(params.gdn_conv_states + st_base + 2 * model::gdn_conv_channels_per_card, pair, once);
			float s0_a = prims::widen_first(p0);
			float s1_a = prims::widen_first(p1);
			float s2_a = prims::widen_first(p2);
			float s0_b = prims::widen_second(p0);
			float s1_b = prims::widen_second(p1);
			float s2_b = prims::widen_second(p2);

			for (unsigned row = 0U; row < params.active_rows; ++row) {
				// Essential guard: padded/inactive rows never advance the register conv window.
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) {
					continue;
				}
				model::Count const row_base = static_cast<model::Count>(row) * model::gdn_conv_channels_per_card;
				prims::Bf16x2 const xp = load_bf16x2_at(qkv_raw + row_base, pair, reused);
				float const x0 = prims::widen_first(xp);
				float const x1 = prims::widen_second(xp);
				float const c0 = prims::sfu::fast_silu(
				    __builtin_fmaf(w0_3, x0, __builtin_fmaf(w0_2, s2_a, __builtin_fmaf(w0_1, s1_a, w0_0 * s0_a))));
				float const c1 = prims::sfu::fast_silu(
				    __builtin_fmaf(w1_3, x1, __builtin_fmaf(w1_2, s2_b, __builtin_fmaf(w1_1, s1_b, w1_0 * s0_b))));
				s0_a = s1_a;
				s1_a = s2_a;
				s2_a = x0;
				s0_b = s1_b;
				s1_b = s2_b;
				s2_b = x1;
				store_bf16x2_at(qkv_act + row_base, pair, prims::pack_bf16x2(c0, c1), reused);
			}
		}
	}
	exec.sync_grid(params.workspace);

	// Step 3: Per-head L2-normalize Q (scaled by 1/sqrt(128)) and K (8 Q + 8 K = 16 heads of dim 128 per row).
	constexpr float inv_sqrt_128 = 0.08838834764831845F;
	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		model::Count const row_base = static_cast<model::Count>(row) * model::gdn_conv_channels_per_card;
		// 8 warps normalize Q heads 0..7, then K heads 0..7 (each lane owns 4 dims = 2 BF16x2 pairs).
		for (unsigned is_k = 0U; is_k < 2U; ++is_k) {
			model::Count const head_off =
			    row_base + (static_cast<model::Count>(is_k) * model::gdn_k_heads_per_card + exec.warp) * model::gdn_head_dim;
			prims::Bf16x2 const p0 = load_bf16x2_at(qkv_act + head_off, model::Count{2} * exec.lane, reused);
			prims::Bf16x2 const p1 = load_bf16x2_at(qkv_act + head_off, model::Count{2} * exec.lane + 1, reused);
			float const v0 = prims::widen_first(p0);
			float const v1 = prims::widen_second(p0);
			float const v2 = prims::widen_first(p1);
			float const v3 = prims::widen_second(p1);
			float const sq = __builtin_fmaf(v3, v3, __builtin_fmaf(v2, v2, __builtin_fmaf(v1, v1, v0 * v0)));
			float const total_sq = prims::warp_sum(sq);
			float const scale = prims::sfu::rsqrt_approx(total_sq + model::rms_eps) * (is_k == 0U ? inv_sqrt_128 : 1.0F);
			store_bf16x2_at(qkv_act + head_off, model::Count{2} * exec.lane, prims::pack_bf16x2(v0 * scale, v1 * scale),
			                reused);
			store_bf16x2_at(qkv_act + head_off, model::Count{2} * exec.lane + 1,
			                prims::pack_bf16x2(v2 * scale, v3 * scale), reused);
		}
	}
	exec.sync_grid(params.workspace);

	// Step 4: Zero-Snapshot ReplaySSM recurrence on CTAs 0..15 (1 CTA per V-head, 64 KiB on-chip SMEM state!).
	if (exec.cta < static_cast<unsigned>(model::gdn_v_heads_per_card)) {
		GdnRecurrentShared& sh = arena_as<GdnRecurrentShared>(*exec.smem);
		unsigned const vh = exec.cta;
		unsigned const kh = vh / static_cast<unsigned>(model::gdn_v_heads_per_card / model::gdn_k_heads_per_card);
		float const a_log_val = w.a_log[vh];
		float const dt_bias_val = w.dt_bias[vh];
		float const neg_exp_a_log = -prims::sfu::fast_exp(a_log_val);
		constexpr float inv_head_dim = 1.0F / static_cast<float>(model::gdn_head_dim);

		unsigned slot_mask = 0U;
		for (unsigned r = 0U; r < params.active_rows; ++r) {
			if (row_is_active(params.active_row_mask, r)) {
				slot_mask |= 1U << params.row_slots[r];
			}
		}

		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) {
				continue;
			}
			load_gdn_state_to_smem(sh, params.gdn_states, slot, gdn_layer, vh, params.gdn_state_format, exec.warp, exec.lane);
			exec.sync_cta();

			for (unsigned row = 0U; row < params.active_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) {
					continue;
				}
				model::Count const row_qkv = static_cast<model::Count>(row) * model::gdn_conv_channels_per_card;
				model::Count const q_off = row_qkv + static_cast<model::Count>(kh) * model::gdn_head_dim;
				model::Count const k_off = row_qkv + (model::gdn_k_heads_per_card + kh) * model::gdn_head_dim;
				model::Count const v_off = row_qkv + (2 * model::gdn_k_heads_per_card + vh) * model::gdn_head_dim;

				if (exec.tid < static_cast<unsigned>(model::gdn_head_dim / 2)) {
					model::Count const t2 = model::Count{2} * exec.tid;
					prims::Bf16x2 const qp = load_bf16x2_at(qkv_act + q_off, exec.tid, reused);
					prims::Bf16x2 const kp = load_bf16x2_at(qkv_act + k_off, exec.tid, reused);
					prims::Bf16x2 const vp = load_bf16x2_at(qkv_act + v_off, exec.tid, reused);
					sh.q[t2] = prims::widen_first(qp);
					sh.q[t2 + 1] = prims::widen_second(qp);
					sh.k[t2] = prims::widen_first(kp);
					sh.k[t2 + 1] = prims::widen_second(kp);
					sh.v[t2] = prims::widen_first(vp);
					sh.v[t2 + 1] = prims::widen_second(vp);

					// Record compact ReplaySSM entry (k written once per K-head by even vh; v written per vh).
					GdnReplayEntry& rec = replay_ring[row];
					if ((vh & 1U) == 0U) {
						store_bf16x2_at(rec.k + static_cast<model::Count>(kh) * model::gdn_head_dim, exec.tid, kp, once);
					}
					store_bf16x2_at(rec.v + static_cast<model::Count>(vh) * model::gdn_head_dim, exec.tid, vp, once);
				}

				model::Count const ab_off = static_cast<model::Count>(row) * (2 * model::gdn_v_heads_per_card);
				float const a_val = ab_buf[ab_off + vh];
				float const b_val = ab_buf[ab_off + model::gdn_v_heads_per_card + vh];
				float const g_val = neg_exp_a_log * prims::sfu::fast_softplus(a_val + dt_bias_val);
				float const decay = prims::sfu::fast_exp(g_val);
				float const beta = prims::sfu::fast_sigmoid(b_val);
				if (exec.tid == 0U) {
					replay_ring[row].decay[vh] = decay;
					replay_ring[row].beta[vh] = beta;
				}
				exec.sync_cta();

				step_gdn_state_smem(sh, decay, beta, exec.warp, exec.lane, true);
				exec.sync_cta();

				// Step 5: Sigmoid-gated RMSNorm (`rmsnorm(o) * fast_sigmoid(z)` with plain weight scaling) on warp 0.
				if (exec.warp == 0U) {
					model::Count const z_off =
					    (static_cast<model::Count>(row) * model::gdn_v_heads_per_card + vh) * model::gdn_head_dim;
					prims::Bf16x2 const zp0 = load_bf16x2_at(z_buf + z_off, model::Count{2} * exec.lane, reused);
					prims::Bf16x2 const zp1 = load_bf16x2_at(z_buf + z_off, model::Count{2} * exec.lane + 1, reused);
					prims::Bf16x2 const np0 = load_bf16x2_at(w.out_norm, model::Count{2} * exec.lane, once);
					prims::Bf16x2 const np1 = load_bf16x2_at(w.out_norm, model::Count{2} * exec.lane + 1, once);

					float const o0 = sh.out[model::Count{4} * exec.lane + 0];
					float const o1 = sh.out[model::Count{4} * exec.lane + 1];
					float const o2 = sh.out[model::Count{4} * exec.lane + 2];
					float const o3 = sh.out[model::Count{4} * exec.lane + 3];
					float const sq = __builtin_fmaf(o3, o3, __builtin_fmaf(o2, o2, __builtin_fmaf(o1, o1, o0 * o0)));
					float const inv_rms = prims::sfu::rsqrt_approx(__builtin_fmaf(prims::warp_sum(sq), inv_head_dim, model::rms_eps));

					float const y0 = o0 * inv_rms * prims::widen_first(np0) * prims::sfu::fast_sigmoid(prims::widen_first(zp0));
					float const y1 = o1 * inv_rms * prims::widen_second(np0) * prims::sfu::fast_sigmoid(prims::widen_second(zp0));
					float const y2 = o2 * inv_rms * prims::widen_first(np1) * prims::sfu::fast_sigmoid(prims::widen_first(zp1));
					float const y3 = o3 * inv_rms * prims::widen_second(np1) * prims::sfu::fast_sigmoid(prims::widen_second(zp1));

					store_bf16x2_at(out_buf + z_off, model::Count{2} * exec.lane, prims::pack_bf16x2(y0, y1), reused);
					store_bf16x2_at(out_buf + z_off, model::Count{2} * exec.lane + 1, prims::pack_bf16x2(y2, y3), reused);
				}
				exec.sync_cta();
			}
		}
	}
	exec.sync_grid(params.workspace);

	// Step 6: Row-parallel out_proj [2048 x 2048] -> inline NVLink4 tile-push.
	constexpr unsigned out_row_tiles = static_cast<unsigned>(model::hidden / 64);
	static_assert(out_row_tiles == 32U);
	if (exec.cta < out_row_tiles) {
		warp_specialized_dense_gemm<DenseDecoder, static_cast<unsigned>(model::hidden),
		                            static_cast<unsigned>(model::gdn_v_heads_per_card * model::gdn_head_dim)>(
		    exec, out_buf, w.out_proj, w.out_scales, local_part, params.active_rows, exec.cta, exec.cta + 1U);
	}
	exec.sync_grid(params.workspace);
	nvlink_push_output_tiles(exec, params.workspace, params.peer_workspace, nvlink_slot, params.active_rows, nvlink_gen);
}

/**
 * Batched `ReplaySSM` commit: applies ONLY accepted tokens `0..accepted_rows-1` from `gdn_replay_ring` and
 * `gdn_qkv_raw_ring` back into persistent `gdn_states` (FP32 or FP16) and `gdn_conv_states`.
 */
__attribute__((device, always_inline)) inline void run_gdn_replay_commit(GdnCommitParams const& params) {
	GdnRecurrentShared& sh = prims::shared_layout<gdn_commit_budget, GdnRecurrentShared>();
	unsigned const cta = prims::block();
	unsigned const tid = prims::thread_in_block();
	unsigned const warp = prims::warp_in_block();
	unsigned const lane = prims::lane();
	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	unsigned slot_mask = 0U;
	for (unsigned r = 0U; r < params.accepted_rows; ++r) {
		if (row_is_active(params.active_row_mask, r)) {
			slot_mask |= 1U << params.row_slots[r];
		}
	}

	// Commit all 30 x 16 = 480 (gdn_layer, v_head) persistent state matrices across the 82 CTAs.
	constexpr unsigned total_heads = static_cast<unsigned>(model::gdn_layers * model::gdn_v_heads_per_card);
	for (unsigned work = cta; work < total_heads; work += static_cast<unsigned>(persistent_ctas)) {
		unsigned const gdn_layer = work / static_cast<unsigned>(model::gdn_v_heads_per_card);
		unsigned const vh = work % static_cast<unsigned>(model::gdn_v_heads_per_card);
		unsigned const kh = vh / static_cast<unsigned>(model::gdn_v_heads_per_card / model::gdn_k_heads_per_card);
		auto const* const replay_ring =
		    ws_ptr<GdnReplayEntry>(params.workspace, mega_workspace.gdn_replay_ring) + static_cast<model::Count>(gdn_layer) * model::max_verify_rows;

		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) {
				continue;
			}
			load_gdn_state_to_smem(sh, params.gdn_states, slot, gdn_layer, vh, params.state_format, warp, lane);
			prims::NamedBarrier<1, 8>::sync();

			for (unsigned row = 0U; row < params.accepted_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) {
					continue;
				}
				GdnReplayEntry const& rec = replay_ring[row];
				if (tid < static_cast<unsigned>(model::gdn_head_dim / 2)) {
					model::Count const t2 = model::Count{2} * tid;
					prims::Bf16x2 const kp = load_bf16x2_at(rec.k + static_cast<model::Count>(kh) * model::gdn_head_dim, tid, once);
					prims::Bf16x2 const vp = load_bf16x2_at(rec.v + static_cast<model::Count>(vh) * model::gdn_head_dim, tid, once);
					sh.k[t2] = prims::widen_first(kp);
					sh.k[t2 + 1] = prims::widen_second(kp);
					sh.v[t2] = prims::widen_first(vp);
					sh.v[t2 + 1] = prims::widen_second(vp);
				}
				float const decay = rec.decay[vh];
				float const beta = rec.beta[vh];
				prims::NamedBarrier<1, 8>::sync();
				step_gdn_state_smem(sh, decay, beta, warp, lane, false);
				prims::NamedBarrier<1, 8>::sync();
			}
			store_gdn_state_from_smem(sh, params.gdn_states, slot, gdn_layer, vh, params.state_format, warp, lane);
			prims::NamedBarrier<1, 8>::sync();
		}
	}

	// Commit persistent conv1d windows for accepted tokens 0..accepted_rows-1 across all 30 GDN layers.
	constexpr unsigned conv_pairs_per_layer = static_cast<unsigned>(model::gdn_conv_channels_per_card / 2);
	for (unsigned gdn_layer = cta; gdn_layer < static_cast<unsigned>(model::gdn_layers); gdn_layer += static_cast<unsigned>(persistent_ctas)) {
		auto const* const qkv_raw = ws_ptr<prims::Bf16>(params.workspace, mega_workspace.gdn_qkv_raw_ring) +
		                            static_cast<model::Count>(gdn_layer) * model::max_verify_rows * model::gdn_conv_channels_per_card;
		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) {
				continue;
			}
			model::Count const st_base =
			    (static_cast<model::Count>(slot) * model::gdn_layers + gdn_layer) * (model::gdn_conv_k - 1) * model::gdn_conv_channels_per_card;
			for (unsigned pair = tid; pair < conv_pairs_per_layer; pair += static_cast<unsigned>(mega_threads)) {
				prims::Bf16x2 s0 = load_bf16x2_at(params.gdn_conv_states + st_base + 0 * model::gdn_conv_channels_per_card, pair, once);
				prims::Bf16x2 s1 = load_bf16x2_at(params.gdn_conv_states + st_base + 1 * model::gdn_conv_channels_per_card, pair, once);
				prims::Bf16x2 s2 = load_bf16x2_at(params.gdn_conv_states + st_base + 2 * model::gdn_conv_channels_per_card, pair, once);
				for (unsigned row = 0U; row < params.accepted_rows; ++row) {
					if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) {
						continue;
					}
					prims::Bf16x2 const x = load_bf16x2_at(qkv_raw + static_cast<model::Count>(row) * model::gdn_conv_channels_per_card, pair, once);
					s0 = s1;
					s1 = s2;
					s2 = x;
				}
				store_bf16x2_at(params.gdn_conv_states + st_base + 0 * model::gdn_conv_channels_per_card, pair, s0, reused);
				store_bf16x2_at(params.gdn_conv_states + st_base + 1 * model::gdn_conv_channels_per_card, pair, s1, reused);
				store_bf16x2_at(params.gdn_conv_states + st_base + 2 * model::gdn_conv_channels_per_card, pair, s2, reused);
			}
		}
	}
}

#endif

}
