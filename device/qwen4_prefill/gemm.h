// SPDX-License-Identifier: AGPL-3.0-only
//
// Dense and grouped prefill GEMMs share their warp-specialized tensor-core schedule.
#pragma once

#include "qwen4/mma_gemm.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

namespace detail {

enum class MoeActLayout : uint8_t { TokenRow, RoutedSlot };

struct OpSchedule {
	uint32_t k_dim, n_tiles, k_tiles, k_blocks_128, act_row_chunks, out_row_chunks;
};

template<int NTile, int KTile>
[[nodiscard]] constexpr auto make_op_schedule(GemmOp op) -> OpSchedule {
	GemmDims const d = gemm_dims(op);
	return {.k_dim = static_cast<uint32_t>(d.k),
	        .n_tiles = static_cast<uint32_t>(d.n / NTile),
	        .k_tiles = static_cast<uint32_t>(d.k / KTile),
	        .k_blocks_128 = static_cast<uint32_t>(d.k / 128),
	        .act_row_chunks = static_cast<uint32_t>((d.k * 2) / 16),
	        .out_row_chunks = static_cast<uint32_t>((d.n * 2) / 16)};
}

#if defined(__CUDA_ARCH__)

__attribute__((device, always_inline)) inline void check_invariant(bool holds) {
	if constexpr (engine::device::checks == engine::device::Checks::On) {
		if (!holds) {
			__builtin_trap();
		}
	}
}

#endif

}

template<prims::WeightTileDecoder WeightDecoder, int MTile, int NTile, int KTile>
struct PrefillGemm {
	using Core = qwen4::PrefillGemmTileCore<WeightDecoder, MTile, NTile, KTile, gemm_stages>;
	using Producers = typename Core::Producers;
	using Consumers = typename Core::Consumers;
	using Ring = typename Core::Ring;
	using SharedLayout = typename Core::SharedLayout;

	static constexpr prims::Budget budget = Core::budget;
	static_assert(MTile == 128 && NTile == 128 && KTile == 64);

#if defined(__CUDA_ARCH__)
	__attribute__((device, always_inline)) static void run_dense(PrefillParams const& params) {
		static_assert(!Core::with_step_scales && !prims::HasTensorScale2Epilogue<WeightDecoder>);
		detail::check_invariant(params.chunk_tokens > 0U && params.chunk_tokens <= default_max_chunk_tokens);
		detail::OpSchedule const sched = detail::make_op_schedule<NTile, KTile>(params.gemm_op);
		auto& layout = prims::shared_layout<budget, SharedLayout>();
		Ring const ring = Ring::at(layout.barriers);
		uint32_t const n_tiles = sched.n_tiles, rows = params.chunk_tokens;
		uint32_t const cta = prims::block(), n_ctas = prims::grid_blocks(), warp = prims::warp_in_block(), lane_id = prims::lane();
		constexpr uint32_t tile_rows = static_cast<uint32_t>(MTile), row_chunks = static_cast<uint32_t>(NTile / 8);
		uint32_t const total_tiles = ((rows + tile_rows - 1U) / tile_rows) * n_tiles;
		qwen4::scoped_ring(ring, [&] __attribute__((always_inline)) () {
			if (Producers::holds(warp)) {
				auto pcur = Ring::Producer::start();
				uint32_t const p_tid = Producers::rank(warp) * 32U + lane_id;
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
					uint32_t const base = (t / n_tiles) * tile_rows;
					Core::run_producer(
					    layout, ring, pcur, params.weights, nullptr, qwen4::aligned_ptr<prims::Chunk>(params.activations),
					    t % n_tiles, sched.k_dim, sched.k_tiles, sched.act_row_chunks, p_tid,
					    [&] __attribute__((always_inline)) (unsigned r) -> model::Count { return base + r < rows ? base + r : rows - 1U; });
					Core::AllWarpsBarrier::sync();
				}
				prims::wait_all_copies();
			} else {
				auto ccur = Ring::Consumer::start();
				uint32_t const rank = Consumers::rank(warp);
				auto const reused = prims::policy<prims::Eviction::Last>();
				auto* const output = qwen4::aligned_ptr<prims::Chunk>(params.output);
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
					uint32_t const base = (t / n_tiles) * tile_rows, n_tile = t % n_tiles;
					Core::run_consumer_to_epilogue_smem(layout, ring, ccur, params.epilogue_scales, 1.0F, n_tile,
					                                    sched.k_tiles, sched.k_blocks_128, rank, lane_id);
					for (uint32_t idx = rank * 32U + lane_id; idx < tile_rows * row_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
						uint32_t const r = idx / row_chunks, c = idx % row_chunks;
						// The final tile may end partway through the prompt.
						if (base + r < rows) {
							uint64_t const dst = static_cast<uint64_t>(base + r) * sched.out_row_chunks + static_cast<uint64_t>(n_tile) * row_chunks + c;
							prims::store(output + dst, prims::load_shared(prims::shared_address(&layout.epilogue_plain[r][c * 8U])), reused);
						}
					}
					Core::AllWarpsBarrier::sync();
				}
			}
		});
	}
#endif
};

/** Grouped multi-expert 64x128 prefill GEMM over all 256 routed experts sharing `PrefillGemmTileCore`. */
template<prims::WeightTileDecoder ExpertDecoder>
struct PrefillMoeGroupedGemm {
	using Core = qwen4::PrefillGemmTileCore<ExpertDecoder, moe_grouped_m_tile, gemm_n_tile, gemm_k_tile, gemm_stages>;
	using Producers = typename Core::Producers;
	using Consumers = typename Core::Consumers;
	using Ring = typename Core::Ring;
	using SharedLayout = typename Core::SharedLayout;

	static constexpr prims::Budget budget = Core::budget;

#if defined(__CUDA_ARCH__)
	template<uint32_t NDim, uint32_t KDim, detail::MoeActLayout ActLayout>
	__attribute__((device, always_inline)) static void run_grouped(PrefillMoeGroupedParams const& params) {
		static_assert(NDim % static_cast<uint32_t>(Core::n_tile) == 0U && KDim % static_cast<uint32_t>(Core::k_tile) == 0U);
		constexpr uint32_t n_tiles = NDim / static_cast<uint32_t>(Core::n_tile), k_tiles = KDim / static_cast<uint32_t>(Core::k_tile);
		constexpr uint32_t k_blocks_128 = KDim / 128U, act_row_chunks = (KDim * 2U) / 16U, out_row_chunks = (NDim * 2U) / 16U;

		auto& layout = prims::shared_layout<budget, SharedLayout>();
		Ring const ring = Ring::at(layout.barriers);
		uint32_t const cta = prims::block(), n_ctas = prims::grid_blocks(), warp = prims::warp_in_block(), lane_id = prims::lane();
		uint32_t const total_tiles = params.csr_tile_prefix[model::num_experts] * n_tiles;

		qwen4::scoped_ring(ring, [&] __attribute__((always_inline)) () {
			auto resolve_tile = [&] __attribute__((always_inline)) (uint32_t t, uint32_t& nt, uint32_t& e_end, uint32_t& csr_base) -> qwen4::ExpertWeightSlice {
				uint32_t const global_mt = t / n_tiles;
				nt = t % n_tiles;
				uint32_t lo = 0U, hi = static_cast<uint32_t>(model::num_experts);
#pragma unroll
				for (int step = 0; step < 8; ++step) {
					uint32_t const mid = (lo + hi) >> 1U;
					(params.csr_tile_prefix[mid] <= global_mt ? lo : hi) = mid;
				}
				uint32_t const expert_id = lo, e_begin = params.csr_offsets[expert_id];
				e_end = params.csr_offsets[expert_id + 1U];
				csr_base = e_begin + (global_mt - params.csr_tile_prefix[expert_id]) * static_cast<uint32_t>(Core::m_tile);
				return qwen4::select_expert_weights<ExpertDecoder, NDim, KDim>(
				    params.all_experts_w, params.all_experts_scales, params.all_experts_scale2, expert_id);
			};

			if (Producers::holds(warp)) {
				auto pcur = Ring::Producer::start();
				uint32_t const p_tid = Producers::rank(warp) * 32U + lane_id;
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
					uint32_t nt = 0U, e_end = 0U, csr_base = 0U;
					qwen4::ExpertWeightSlice const exp = resolve_tile(t, nt, e_end, csr_base);
					Core::run_producer(
					    layout, ring, pcur, exp.w, Core::with_step_scales ? static_cast<prims::E4m3 const*>(exp.scales) : nullptr,
					    qwen4::aligned_ptr<prims::Chunk>(params.activations), nt, KDim, k_tiles, act_row_chunks, p_tid,
					    [&] __attribute__((always_inline)) (unsigned r) -> model::Count {
						    uint32_t const s_idx = (csr_base + r) < e_end ? (csr_base + r) : (e_end - 1U);
						    if constexpr (ActLayout == detail::MoeActLayout::RoutedSlot) {
							    return params.csr_rows[s_idx];
						    } else {
							    return params.csr_rows[s_idx] / model::top_k_experts;
						    }
					    });
					Core::AllWarpsBarrier::sync();
				}
				prims::wait_all_copies();
			} else {
				auto ccur = Ring::Consumer::start();
				uint32_t const c_rank = Consumers::rank(warp);
				constexpr uint32_t tile_chunks = static_cast<uint32_t>((Core::m_tile * Core::n_tile * 2) / 16);
				constexpr uint32_t chunks_per_row = static_cast<uint32_t>((Core::n_tile * 2) / 16);
				auto const reused = prims::policy<prims::Eviction::Last>();
				auto* const out_c = qwen4::aligned_ptr<prims::Chunk>(params.output);
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
					uint32_t nt = 0U, e_end = 0U, csr_base = 0U;
					qwen4::ExpertWeightSlice const exp = resolve_tile(t, nt, e_end, csr_base);
					Core::run_consumer_to_epilogue_smem(
					    layout, ring, ccur, prims::HasBlockScaleEpilogue<ExpertDecoder> ? static_cast<float const*>(exp.scales) : nullptr,
					    exp.scale2, nt, k_tiles, k_blocks_128, c_rank, lane_id);
					uint32_t const n_base_c = (nt * static_cast<uint32_t>(Core::n_tile)) / 8U;
					for (uint32_t idx = c_rank * 32U + lane_id; idx < tile_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
						uint32_t const local_m = idx / chunks_per_row, local_c = idx % chunks_per_row, csr_idx = csr_base + local_m;
						if (csr_idx < e_end) {
							uint32_t const dst_row = params.csr_rows[csr_idx];
							prims::store(out_c + static_cast<uint64_t>(dst_row) * out_row_chunks + n_base_c + local_c,
							             prims::load_shared(prims::shared_address(&layout.epilogue_plain[local_m][local_c * 8U])), reused);
						}
					}
					Core::AllWarpsBarrier::sync();
				}
			}
		});
	}

	__attribute__((device, always_inline)) static void run(PrefillMoeGroupedParams const& params) {
		if (params.sub_tokens == 0U) {
			return;
		}
		if (params.proj == MoeProjKind::Down) {
			run_grouped<static_cast<uint32_t>(model::hidden), static_cast<uint32_t>(model::moe_inter_per_card),
			            detail::MoeActLayout::RoutedSlot>(params);
		} else {
			run_grouped<static_cast<uint32_t>(model::moe_inter_per_card), static_cast<uint32_t>(model::hidden),
			            detail::MoeActLayout::TokenRow>(params);
		}
	}
#endif
};

}
