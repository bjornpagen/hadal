// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4 Tensor-Core (`mma.sync.m16n8k16`) GEMM & matvec building blocks:
// - `matvec_m16_tile<Decoder, KDim>`: M=1 matvec across NVFP4 g16, FP8 128x128 block-scale, INT8 per-channel, and BF16
// - `bf16_mma_m16_splitk_partial<SplitWarps, KDim>`: 16-row K-split BF16 MMA (GDN `a`/`b` projections)
// - `PrefillGemmTileCore<Decoder, MTile, NTile, KTile, Stages>`: policy-parameterized warp-specialized `StageRing` +
//   `cp.async` + `Fp8BlockScaleTracker` + `ldmatrix` + MMA core unifying 128x128 dense and 64x128 grouped MoE GEMMs
#pragma once

#include "prims/budget.h"
#include "prims/fragment.h"
#include "prims/stage_ring.h"
#include "prims/tile.h"
#include "prims/tile_decode.h"
#include "qwen4/common.h"

namespace engine::device::qwen4 {

enum class StepScaleLayout : unsigned char { Absent, Present };

template<StepScaleLayout Layout, int MTile, int NTile, int KTile, int WeightChunksPerStage>
struct GemmStageStorage {
	alignas(128) prims::Chunk weights[WeightChunksPerStage];
	alignas(128) unsigned char activations[static_cast<Count>(MTile) * static_cast<Count>(KTile) * 2U];
};

template<int MTile, int NTile, int KTile, int WeightChunksPerStage>
struct GemmStageStorage<StepScaleLayout::Present, MTile, NTile, KTile, WeightChunksPerStage> {
	alignas(128) prims::Chunk weights[WeightChunksPerStage];
	alignas(16) prims::E4m3 scales[NTile / 16][KTile / 16][16];
	alignas(128) unsigned char activations[static_cast<Count>(MTile) * static_cast<Count>(KTile) * 2U];
};

struct ExpertWeightSlice {
	prims::Chunk const* w;
	void const* scales;
	float scale2;
};

template<prims::WeightTileDecoder ExpertDecoder, unsigned OutRows, unsigned InCols>
[[nodiscard]] constexpr auto select_expert_weights(prims::Chunk const* all_w, void const* all_scales, float const* all_scale2,
                                                   unsigned expert_id) -> ExpertWeightSlice {
	constexpr Count w_chunks = prims::tile::matrix_chunks<ExpertDecoder>(OutRows, InCols);
	prims::Chunk const* const w = all_w + static_cast<Count>(expert_id) * w_chunks;
	if constexpr (prims::HasGroup16StepScale<ExpertDecoder>) {
		constexpr Count sc_stride = prims::tile::nvfp4_scale_index(static_cast<Count>(OutRows) / 16U, 0U, 0U, InCols);
		return {.w = w,
		        .scales = static_cast<prims::E4m3 const*>(all_scales) + static_cast<Count>(expert_id) * sc_stride,
		        .scale2 = all_scale2 != nullptr ? all_scale2[expert_id] : 1.0F};
	} else if constexpr (prims::HasBlockScaleEpilogue<ExpertDecoder>) {
		constexpr Count blk_stride = model::divide_up(OutRows, model::fp8_scale_block) * model::divide_up(InCols, model::fp8_scale_block);
		return {.w = w, .scales = static_cast<float const*>(all_scales) + static_cast<Count>(expert_id) * blk_stride, .scale2 = 1.0F};
	} else {
		return {.w = w, .scales = nullptr, .scale2 = 1.0F};
	}
}

#if defined(__CUDA_ARCH__)

/** Compile-time-dispatched `M = 1` Tensor-Core matvec (`16` output rows x `KDim` cols) over any `WeightTileDecoder`. */
template<prims::WeightTileDecoder Decoder, unsigned KDim>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
matvec_m16_tile(prims::Chunk const* w_base, void const* scales_ptr, float scale_2, prims::Bf16 const* x_smem, unsigned rt,
                unsigned ln) -> prims::Accumulator {
	static_assert(KDim % 128U == 0U);
	constexpr unsigned chunks_per_row_tile = static_cast<unsigned>(prims::tile::k_chunks_of<Decoder>(KDim));
	auto const once = prims::policy<prims::Eviction::First>();
	unsigned const g = ln >> 2U;
	prims::Accumulator total = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};

	auto run_chunk = [&] __attribute__((always_inline)) (unsigned c) {
		typename Decoder::Decoded const dec =
		    Decoder::decode(prims::load_constant(w_base + prims::tile::chunk_index<Decoder>(rt, c, ln, KDim), once));
#pragma unroll
		for (int s = 0; s < Decoder::k_steps_per_chunk; ++s) {
			unsigned const ct = c * static_cast<unsigned>(Decoder::k_steps_per_chunk) + static_cast<unsigned>(s);
			prims::AFragment a = dec.step[s];
			if constexpr (prims::HasGroup16StepScale<Decoder>) {
				auto const* const g_scales = static_cast<prims::E4m3 const*>(scales_ptr);
				Count const scale_base = prims::tile::nvfp4_scale_index(rt, ct, 0U, KDim);
				a = Decoder::apply_step_scale(a, {.row_top = g_scales[scale_base + g], .row_bottom = g_scales[scale_base + g + 8U]});
			}
			prims::mma(total, a, prims::load_vec_b_fragment(x_smem, ct * 16U, ln));
		}
	};

	if constexpr (prims::HasBlockScaleEpilogue<Decoder>) {
		auto const* const b_scales = static_cast<float const*>(scales_ptr);
		unsigned const scale_row = (rt * 16U) / 128U;
		prims::Fp8BlockScaleTracker tracker{};
		for (unsigned kb = 0U; kb < KDim / 128U; ++kb) {
			if (!tracker.begin_block(prims::load_constant_f32(b_scales + prims::tile::fp8_block_scale_index(scale_row, kb, KDim), once),
			                         [&] __attribute__((always_inline)) (float ratio) { scale_acc(total, ratio); })) {
#pragma unroll
				for (unsigned sub = 0U; sub < 4U; ++sub) { run_chunk(kb * 4U + sub); }
			}
		}
		return Decoder::apply_epilogue(total, {.block_scale = tracker.final_scale()});
	} else {
		for (unsigned c = 0U; c < chunks_per_row_tile; ++c) { run_chunk(c); }
		if constexpr (prims::HasTensorScale2Epilogue<Decoder>) { return Decoder::apply_epilogue(total, {.scale_2 = scale_2}); }
		else if constexpr (prims::HasPerChannelEpilogue<Decoder>) {
			auto const* const rs = static_cast<float const*>(scales_ptr);
			Count const row_base = static_cast<Count>(rt) * 16U + g;
			return Decoder::apply_epilogue(
			    total, {.row_top = prims::load_constant_f32(rs + row_base, once),
			            .row_bottom = prims::load_constant_f32(rs + row_base + 8U, once)});
		} else { return total; }
	}
}

/** Emits column-0 outputs `(row_in_tile, value)` of an `M = 1` `mma.sync.m16n8k16` accumulator on lanes `t == 0`. */
template<class EmitFn>
__attribute__((device, always_inline)) inline void emit_m16_vec(prims::Accumulator acc, unsigned ln, EmitFn&& emit) {
	if ((ln & 3U) == 0U) { unsigned const g = ln >> 2U; emit(g, acc.reg[0]); emit(g + 8U, acc.reg[2]); }
}

/** Computes one K-split partial of a 16-row `Bf16Tile` MMA (`[16 x KDim]` x `[8_tok x KDim]`) into `warp_acc`. */
template<unsigned SplitWarps, unsigned KDim>
__attribute__((device, always_inline)) inline void
bf16_mma_m16_splitk_partial(prims::Chunk const* w_mat, prims::Bf16 const* input_bf16, unsigned tok_base, unsigned max_tokens,
                            unsigned kw, unsigned ln, float (&warp_acc)[16][8]) {
	constexpr unsigned k_steps_total = KDim / 16U, k_steps_per_warp = k_steps_total / SplitWarps;
	static_assert(k_steps_total % SplitWarps == 0U);
	unsigned const g = ln >> 2U, t = ln & 3U;
	auto const* const x_words = aligned_ptr<unsigned>(input_bf16 + static_cast<Count>((tok_base + g) < max_tokens ? (tok_base + g) : 0U) * KDim);
	auto const [once, reused] = policies();
	prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
	for (unsigned s = 0U; s < k_steps_per_warp; ++s) {
		unsigned const kc = kw * k_steps_per_warp + s;
		prims::AFragment const a_frag =
		    prims::Bf16Tile::decode(prims::load_constant(w_mat + prims::tile::chunk_index<prims::Bf16Tile>(0U, kc, ln, KDim), once)).step[0];
		Count const pb = static_cast<Count>(kc) * 8;
		prims::mma(acc, a_frag, {.reg = {prims::load_word(x_words + pb + t, reused), prims::load_word(x_words + pb + t + 4, reused)}});
	}
	Count const col2 = Count{2} * t;
	warp_acc[g][col2] = acc.reg[0];      warp_acc[g][col2 + 1] = acc.reg[1];
	warp_acc[g + 8U][col2] = acc.reg[2]; warp_acc[g + 8U][col2 + 1] = acc.reg[3];
}

#endif

/** Policy-parameterized warp-specialized `StageRing` + `cp.async` + `ldmatrix` + MMA core (`MTile = 128` dense or `64` MoE). */
template<prims::WeightTileDecoder Decoder, int MTile, int NTile, int KTile, int Stages>
struct PrefillGemmTileCore {
	static_assert((MTile == 64 || MTile == 128) && NTile == 128 && KTile == 64 && KTile % Decoder::tile_k_per_chunk == 0);

	static constexpr int m_tile = MTile, n_tile = NTile, k_tile = KTile, stages = Stages;
	static constexpr int producer_warps = 4, consumer_warps = 8, n_warps = 4, m_warps = 2;
	static constexpr int warp_n_blocks = (NTile / n_warps) / 16, warp_m_blocks = (MTile / m_warps) / 8;
	static constexpr int chunks_per_m16_block = KTile / Decoder::tile_k_per_chunk;
	static constexpr int weight_chunks_per_stage = (NTile / 16) * chunks_per_m16_block * 32;
	static constexpr int act_chunks_per_row = (KTile * 2) / 16, epilogue_stride = NTile + 8;
	static constexpr bool with_step_scales = prims::HasGroup16StepScale<Decoder>;

	using Producers = prims::Warps<0, producer_warps>;
	using Consumers = prims::Warps<producer_warps, consumer_warps>;
	using Ring = prims::StageRing<stages, static_cast<unsigned>(Producers::threads), static_cast<unsigned>(Consumers::count)>;
	using ActSwizzle = prims::fragment::XorSwizzle<KTile * 2, MTile>;
	using StageData =
	    GemmStageStorage<with_step_scales ? StepScaleLayout::Present : StepScaleLayout::Absent, MTile, NTile, KTile, weight_chunks_per_stage>;
	using ConsumerBarrier = prims::NamedBarrier<1, Consumers::count>;
	using AllWarpsBarrier = prims::NamedBarrier<3, producer_warps + consumer_warps>;
	static_assert(warp_n_blocks == 2 && (warp_m_blocks == 4 || warp_m_blocks == 8) && prims::fragment::conflict_free<ActSwizzle>());

	struct SharedLayout {
		alignas(128) typename Ring::Storage barriers;
		union {
			StageData stage[stages];
			alignas(128) prims::Bf16 epilogue_plain[MTile][epilogue_stride];
		};
	};

	static constexpr int smem_bytes = static_cast<int>(sizeof(SharedLayout));
	static constexpr int named_barriers_used = 3;
	static constexpr prims::Budget budget = {
	    .threads = (producer_warps + consumer_warps) * 32, .registers_per_thread = 160,
	    .shared_bytes = smem_bytes, .blocks_per_sm = 1};
	static_assert(prims::WarpSpecializedSchedule<PrefillGemmTileCore>);

#if defined(__CUDA_ARCH__)
	template<class ActRowMapper>
	__attribute__((device, always_inline)) static void
	run_producer(SharedLayout& layout, Ring ring, typename Ring::Producer& cursor, prims::Chunk const* weights,
	             prims::E4m3 const* step_scales, prims::Chunk const* act_chunks, unsigned n_tile_idx, unsigned k_dim, unsigned k_tiles,
	             unsigned act_row_chunks, unsigned p_tid, ActRowMapper&& map_act_row) {
		auto const [once, reused] = policies();
		constexpr unsigned chunks_per_sub_m16 = static_cast<unsigned>(chunks_per_m16_block) * 32U;
		constexpr unsigned row_stride = static_cast<unsigned>(Producers::threads / act_chunks_per_row);
		unsigned const chunk_in_row = p_tid % static_cast<unsigned>(act_chunks_per_row), row_base = p_tid / static_cast<unsigned>(act_chunks_per_row);

		for (unsigned kt = 0U; kt < k_tiles; ++kt) {
			auto wt = ring.acquire_write(prims::move(cursor), prims::block_backoff);
			StageData& dst = layout.stage[wt.stage()];
			prims::SharedAddress const w_dst = prims::shared_address(dst.weights), a_dst = prims::shared_address(dst.activations);
#pragma unroll
			for (unsigned idx = p_tid; idx < static_cast<unsigned>(weight_chunks_per_stage); idx += static_cast<unsigned>(Producers::threads)) {
				unsigned const sub_m16 = idx / chunks_per_sub_m16, rem = idx % chunks_per_sub_m16;
				Count const w_idx = prims::tile::chunk_index<Decoder>(
				    static_cast<Count>(n_tile_idx) * static_cast<Count>(NTile / 16) + sub_m16,
				    static_cast<Count>(kt) * static_cast<Count>(chunks_per_m16_block) + (rem >> 5U), rem & 31U, k_dim);
				prims::copy_async<prims::Prefetch::Chunk256>(w_dst.plus(idx * 16U), weights + w_idx, once);
			}
			if constexpr (with_step_scales) {
				constexpr unsigned ks_per_tile = static_cast<unsigned>(KTile / 16), scale_chunks = static_cast<unsigned>((NTile / 16) * (KTile / 16));
				if (p_tid < scale_chunks) {
					unsigned const sub_m16 = p_tid / ks_per_tile, ks = p_tid % ks_per_tile;
					Count const scale_off = prims::tile::nvfp4_scale_index(
					    static_cast<Count>(n_tile_idx) * static_cast<Count>(NTile / 16) + sub_m16, static_cast<Count>(kt) * ks_per_tile + ks, 0U, k_dim);
					prims::copy_async<prims::Prefetch::None>(prims::shared_address(dst.scales[sub_m16][ks]),
					                                         aligned_ptr<prims::Chunk>(step_scales + scale_off), once);
				}
			}
			unsigned const k_chunk_offset = kt * static_cast<unsigned>(act_chunks_per_row) + chunk_in_row;
#pragma unroll
			for (unsigned r = row_base; r < static_cast<unsigned>(MTile); r += row_stride) {
				prims::copy_async<prims::Prefetch::None>(
				    a_dst.plus(static_cast<unsigned>(ActSwizzle::offset(static_cast<int>(r), static_cast<int>(chunk_in_row)))),
				    act_chunks + map_act_row(r) * act_row_chunks + k_chunk_offset, reused);
			}
			cursor = ring.commit_filled(prims::move(wt));
		}
	}

	__attribute__((device, always_inline)) static void
	run_consumer_to_epilogue_smem(SharedLayout& layout, Ring ring, typename Ring::Consumer& cursor, float const* epilogue_scales,
	                              float tensor_scale2, unsigned n_tile_idx, unsigned k_tiles, unsigned k_blocks_128, unsigned c_rank,
	                              unsigned lane_id) {
		auto const once = prims::policy<prims::Eviction::First>();
		unsigned const n_warp = c_rank / static_cast<unsigned>(m_warps), m_warp = c_rank % static_cast<unsigned>(m_warps);
		prims::Accumulator acc[warp_n_blocks][warp_m_blocks];
#pragma unroll
		for (int nb = 0; nb < warp_n_blocks; ++nb) { zero_accs(acc[nb]); }
		prims::Fp8BlockScaleTracker fp8_tracker{};

		for (unsigned kt = 0U; kt < k_tiles; ++kt) {
			auto rt = ring.acquire_read(prims::move(cursor), prims::block_backoff);
			StageData const& src = layout.stage[rt.stage()];
			prims::SharedAddress const w_base = prims::shared_address(src.weights), a_base = prims::shared_address(src.activations);

			bool skip_stage = false;
			if constexpr (prims::HasBlockScaleEpilogue<Decoder>) {
				float const s_b = prims::load_constant_f32(epilogue_scales + static_cast<Count>(n_tile_idx) * k_blocks_128 + (kt / 2U), once);
				skip_stage = (kt % 2U) == 0U ? fp8_tracker.begin_block(s_b, [&] __attribute__((always_inline)) (float ratio) {
#pragma unroll
					for (int nb = 0; nb < warp_n_blocks; ++nb) {
#pragma unroll
						for (int mb = 0; mb < warp_m_blocks; ++mb) { scale_acc(acc[nb][mb], ratio); }
					}
				})
				                             : (s_b == 0.0F);
			}

			if (!skip_stage) {
				constexpr int m_warp_rows = MTile / m_warps, pairs = warp_m_blocks / 2;
				auto load_b_pair = [&] __attribute__((always_inline)) (int k_step, int p) -> prims::Matrices4 {
					return prims::ldmatrix_b2<ActSwizzle, prims::fragment::Transpose::Plain>(
					    a_base, static_cast<int>(m_warp) * m_warp_rows + p * 16, k_step * 16, lane_id);
				};
				unsigned const m16_0 = n_warp * static_cast<unsigned>(warp_n_blocks), m16_1 = m16_0 + 1U;
#pragma unroll
				for (int chunk_idx = 0; chunk_idx < chunks_per_m16_block; ++chunk_idx) {
					unsigned const w_off0 = (m16_0 * static_cast<unsigned>(chunks_per_m16_block) + static_cast<unsigned>(chunk_idx)) * 32U + lane_id;
					unsigned const w_off1 = (m16_1 * static_cast<unsigned>(chunks_per_m16_block) + static_cast<unsigned>(chunk_idx)) * 32U + lane_id;
					typename Decoder::Decoded const dec0 = Decoder::decode(prims::load_shared(w_base.plus(w_off0 * 16U)));
					typename Decoder::Decoded const dec1 = Decoder::decode(prims::load_shared(w_base.plus(w_off1 * 16U)));
#pragma unroll
					for (int ss = 0; ss < Decoder::k_steps_per_chunk; ++ss) {
						int const ks = chunk_idx * Decoder::k_steps_per_chunk + ss;
						prims::AFragment a0 = dec0.step[ss], a1 = dec1.step[ss];
						if constexpr (with_step_scales) {
							unsigned const g = lane_id / 4U;
							a0 = Decoder::apply_step_scale(a0, {.row_top = src.scales[m16_0][ks][g], .row_bottom = src.scales[m16_0][ks][g + 8U]});
							a1 = Decoder::apply_step_scale(a1, {.row_top = src.scales[m16_1][ks][g], .row_bottom = src.scales[m16_1][ks][g + 8U]});
						}
						prims::Matrices4 b_cur = load_b_pair(ks, 0);
#pragma unroll
						for (int p = 0; p < pairs; ++p) {
							prims::Matrices4 b_nxt{};
							if constexpr (pairs > 1) { if (p + 1 < pairs) { b_nxt = load_b_pair(ks, p + 1); } }
							prims::BFragment const b0 = {.reg = {b_cur.reg[0], b_cur.reg[1]}}, b1 = {.reg = {b_cur.reg[2], b_cur.reg[3]}};
							prims::mma(acc[0][2 * p], a0, b0);     prims::mma(acc[0][2 * p + 1], a0, b1);
							prims::mma(acc[1][2 * p], a1, b0);     prims::mma(acc[1][2 * p + 1], a1, b1);
							b_cur = b_nxt;
						}
					}
				}
			}
			cursor = ring.release_drained_warp(prims::move(rt), lane_id);
		}

		unsigned const row_g = lane_id / 4U, col_t = (lane_id % 4U) * 2U, n_base = n_tile_idx * static_cast<unsigned>(NTile);
#pragma unroll
		for (int nb = 0; nb < warp_n_blocks; ++nb) {
			typename Decoder::EpilogueScale ep{};
			if constexpr (prims::HasTensorScale2Epilogue<Decoder>) { ep = {.scale_2 = tensor_scale2}; }
			else if constexpr (prims::HasBlockScaleEpilogue<Decoder>) { ep = {.block_scale = fp8_tracker.final_scale()}; }
			else if constexpr (prims::HasPerChannelEpilogue<Decoder>) {
				unsigned const n_top = n_base + (n_warp * static_cast<unsigned>(warp_n_blocks) + static_cast<unsigned>(nb)) * 16U + row_g;
				ep = {.row_top = prims::load_constant_f32(epilogue_scales + n_top, once),
				      .row_bottom = prims::load_constant_f32(epilogue_scales + n_top + 8U, once)};
			}
#pragma unroll
			for (int mb = 0; mb < warp_m_blocks; ++mb) { acc[nb][mb] = Decoder::apply_epilogue(acc[nb][mb], ep); }
		}

		ConsumerBarrier::sync();
		constexpr unsigned m_warp_rows = static_cast<unsigned>(MTile / m_warps);
#pragma unroll
		for (int nb = 0; nb < warp_n_blocks; ++nb) {
			unsigned const n_top = (n_warp * static_cast<unsigned>(warp_n_blocks) + static_cast<unsigned>(nb)) * 16U + row_g, n_bot = n_top + 8U;
#pragma unroll
			for (int mb = 0; mb < warp_m_blocks; ++mb) {
				unsigned const m_c0 = m_warp * m_warp_rows + static_cast<unsigned>(mb) * 8U + col_t;
				layout.epilogue_plain[m_c0][n_top] = prims::round_to_bf16(acc[nb][mb].reg[0]);
				layout.epilogue_plain[m_c0 + 1U][n_top] = prims::round_to_bf16(acc[nb][mb].reg[1]);
				layout.epilogue_plain[m_c0][n_bot] = prims::round_to_bf16(acc[nb][mb].reg[2]);
				layout.epilogue_plain[m_c0 + 1U][n_bot] = prims::round_to_bf16(acc[nb][mb].reg[3]);
			}
		}
		ConsumerBarrier::sync();
	}
#endif
};

}
