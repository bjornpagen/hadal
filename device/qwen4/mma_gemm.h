// SPDX-License-Identifier: AGPL-3.0-only
//
// Shared Qwen4 Tensor-Core (`mma.sync.m16n8k16`) GEMM & matvec building blocks:
// - `matvec_m16_tile<KDim>`: BF16 router and DFlash2 matvec
// - `bf16_mma_m16_splitk_partial<SplitWarps, KDim>`: 16-row K-split BF16 MMA (GDN `a`/`b` projections)
// - `PrefillGemmTileCore<Decoder, MTile, NTile, KTile, Stages>`: policy-parameterized warp-specialized `StageRing` +
//   `cp.async` + `ldmatrix` + MMA core unifying 128x128 dense and 64x128 grouped MoE GEMMs
#pragma once

#include "prims/budget.h"
#include "prims/fragment.h"
#include "prims/stage_ring.h"
#include "prims/tile.h"
#include "prims/tile_decode.h"
#include "qwen4/common.h"

namespace engine::device::qwen4 {

enum class StepScaleLayout : unsigned char { Absent, Present };
template<prims::WeightTileDecoder Decoder>
inline constexpr auto step_layout = prims::HasGroup16StepScale<Decoder> ? StepScaleLayout::Present : StepScaleLayout::Absent;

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
	prims::E4m3 const* scales;
	float scale2;
};

template<unsigned OutRows, unsigned InCols>
[[nodiscard]] constexpr auto select_expert_weights(prims::Chunk const* all_w, prims::E4m3 const* all_scales,
                                                   float const* all_scale2, unsigned expert_id) -> ExpertWeightSlice {
	constexpr Count w_chunks = prims::tile::matrix_chunks<prims::NvFp4Tile>(OutRows, InCols);
	constexpr Count sc_stride = prims::tile::nvfp4_scale_index(OutRows / 16U, 0U, 0U, InCols);
	return {.w = all_w + expert_id * w_chunks, .scales = all_scales + expert_id * sc_stride, .scale2 = all_scale2[expert_id]};
}

#if defined(__CUDA_ARCH__)

template<prims::WeightTileDecoder Decoder>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
epilogue_scale(float const* scales, float scale2, unsigned row, prims::Policy<prims::Eviction::First> once) -> typename Decoder::EpilogueScale {
	static_assert(!prims::HasBlockScaleEpilogue<Decoder>);
	if constexpr (prims::HasPerChannelEpilogue<Decoder>) {
		return {.row_top = prims::load_constant_f32(scales + row, once), .row_bottom = prims::load_constant_f32(scales + row + 8U, once)};
	}
	if constexpr (prims::HasTensorScale2Epilogue<Decoder>) { return {.scale_2 = scale2}; }
	return {};
}

// All lanes execute each MMA. The activation source alone knows how to pad the final token tile.
template<unsigned SplitWarps, unsigned KDim, class LoadB>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
bf16_m16_partial(prims::Chunk const* w_base, unsigned rt, unsigned kw, unsigned ln, LoadB load_b) -> prims::Accumulator {
	static_assert(KDim % (16U * SplitWarps) == 0U && prims::Bf16Tile::k_steps_per_chunk == 1);
	constexpr unsigned steps = KDim / (16U * SplitWarps);
	auto const once = prims::policy<prims::Eviction::First>();
	prims::Accumulator total{};
	for (unsigned s = 0U; s < steps; ++s) {
		unsigned const kc = kw * steps + s;
		auto const idx = prims::tile::chunk_index<prims::Bf16Tile>(rt, kc, ln, KDim);
		auto const a = prims::Bf16Tile::decode(prims::load_constant(w_base + idx, once)).step[0];
		prims::mma(total, a, load_b(kc));
	}
	return total;
}

template<unsigned KDim>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
matvec_m16_tile(prims::Chunk const* w_base, prims::Bf16 const* x_smem, unsigned rt, unsigned ln) -> prims::Accumulator {
	static_assert(KDim % 128U == 0U);
	return bf16_m16_partial<1U, KDim>(w_base, rt, 0U, ln, [=] __attribute__((always_inline)) (unsigned kc) {
		return prims::load_vec_b_fragment(x_smem, kc * 16U, ln);
	});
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
	unsigned const g = ln >> 2U, t = ln & 3U;
	auto const* const x = input_bf16 + static_cast<Count>((tok_base + g) < max_tokens ? (tok_base + g) : 0U) * KDim;
	auto const reused = prims::policy<prims::Eviction::Last>();
	auto const acc = bf16_m16_partial<SplitWarps, KDim>(w_mat, 0U, kw, ln, [=] __attribute__((always_inline)) (unsigned kc) -> prims::BFragment {
		Count const pb = static_cast<Count>(kc) * 8;
		return {.reg = {load_bf16x2_at(x, pb + t, reused).bits, load_bf16x2_at(x, pb + t + 4, reused).bits}};
	});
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
	static_assert(with_step_scales == (MTile == 64) && !prims::HasBlockScaleEpilogue<Decoder>);

	using Producers = prims::Warps<0, producer_warps>;
	using Consumers = prims::Warps<producer_warps, consumer_warps>;
	using Ring = prims::StageRing<stages, static_cast<unsigned>(Producers::threads), static_cast<unsigned>(Consumers::count)>;
	using ActSwizzle = prims::fragment::XorSwizzle<KTile * 2, MTile>;
	using StageData = GemmStageStorage<step_layout<Decoder>, MTile, NTile, KTile, weight_chunks_per_stage>;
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
	             prims::E4m3 const* step_scales, prims::Chunk const* act_chunks, unsigned n_tile_idx, unsigned k_tiles,
	             unsigned p_tid, ActRowMapper&& map_act_row) {
		unsigned const k_dim = k_tiles * KTile, act_row_chunks = k_tiles * act_chunks_per_row;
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
	                              float tensor_scale2, unsigned n_tile_idx, unsigned k_tiles, unsigned c_rank, unsigned lane_id) {
		auto const once = prims::policy<prims::Eviction::First>();
		unsigned const n_warp = c_rank / static_cast<unsigned>(m_warps), m_warp = c_rank % static_cast<unsigned>(m_warps);
		prims::Accumulator acc[warp_n_blocks][warp_m_blocks];
#pragma unroll
		for (int nb = 0; nb < warp_n_blocks; ++nb) { zero_accs(acc[nb]); }

		for (unsigned kt = 0U; kt < k_tiles; ++kt) {
			auto rt = ring.acquire_read(prims::move(cursor), prims::block_backoff);
			StageData const& src = layout.stage[rt.stage()];
			prims::SharedAddress const w_base = prims::shared_address(src.weights), a_base = prims::shared_address(src.activations);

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
						if (p + 1 < pairs) { b_nxt = load_b_pair(ks, p + 1); }
						prims::BFragment const b0 = {.reg = {b_cur.reg[0], b_cur.reg[1]}}, b1 = {.reg = {b_cur.reg[2], b_cur.reg[3]}};
						prims::mma(acc[0][2 * p], a0, b0);     prims::mma(acc[0][2 * p + 1], a0, b1);
						prims::mma(acc[1][2 * p], a1, b0);     prims::mma(acc[1][2 * p + 1], a1, b1);
						b_cur = b_nxt;
					}
				}
			}
			cursor = ring.release_drained_warp(prims::move(rt), lane_id);
		}

		unsigned const row_g = lane_id / 4U, col_t = (lane_id % 4U) * 2U, n_base = n_tile_idx * static_cast<unsigned>(NTile);
#pragma unroll
		for (int nb = 0; nb < warp_n_blocks; ++nb) {
			unsigned const n_top = n_base + (n_warp * static_cast<unsigned>(warp_n_blocks) + static_cast<unsigned>(nb)) * 16U + row_g;
			auto const ep = epilogue_scale<Decoder>(epilogue_scales, tensor_scale2, n_top, once);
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
