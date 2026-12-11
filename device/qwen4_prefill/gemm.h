// SPDX-License-Identifier: AGPL-3.0-only
//
// Throughput-oriented 128x128 dense prefill GEMM (`PrefillGemm`), grouped 64x128 multi-expert MoE GEMM
// (`PrefillMoeGroupedGemm`), 2-part pipelined NVLink4 half-chunk overlap (`pov`), and D3 alternating-chunk state
// handoff (`d3_handoff`): delegates warp-specialized `StageRing` + `ldmatrix` + MMA core to `device/qwen4/mma_gemm.h`.
#pragma once

#include "prims/nvlink.h"
#include "qwen4/mma_gemm.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

namespace detail {

enum class ResidualAddMode : uint8_t { NoResidual, WithResidual };
enum class MoeActLayout : uint8_t { TokenRow, RoutedSlot };
enum class D3Transfer : uint8_t { Push, Pull };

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

[[nodiscard]] __attribute__((device, always_inline)) inline auto residual_in(PrefillParams const& p) -> prims::Bf16 const* {
	return p.residual_slot == ResidualSlot::BufferA ? p.residual_a : p.residual_b;
}

[[nodiscard]] __attribute__((device, always_inline)) inline auto residual_out(PrefillParams const& p) -> prims::Bf16* {
	return p.residual_slot == ResidualSlot::BufferA ? p.residual_b : p.residual_a;
}

/** Reduces one arrived 128x128 POV tile: polls its local VRAM sentinel, sums local + peer (+ optional residual). */
template<int MTile, int NTile, ResidualAddMode AddMode>
__attribute__((device, always_inline)) inline void reduce_pov_tile(PrefillParams const& params, OpSchedule const& sched, uint32_t tile_id,
                                                                   uint32_t m_base, uint32_t m_end, uint32_t n_base, uint32_t c_tid,
                                                                   uint32_t c_threads) {
	if (c_tid == 0U) {
		[[maybe_unused]] prims::PeerArrived const arrived = prims::nvlink::poll_local_sentinel(params.local_pov_flags + tile_id, params.pov_generation);
	}
	prims::NamedBarrier<2, 8>::sync();

	auto const [once, reused] = qwen4::policies();
	constexpr uint32_t tile_chunks = static_cast<uint32_t>((MTile * NTile * 2) / 16), chunks_per_row = static_cast<uint32_t>((NTile * 2) / 16);
	uint64_t const tile_base = static_cast<uint64_t>(tile_id) * tile_chunks;
	auto const* const res_src = qwen4::aligned_ptr<prims::Chunk>(AddMode == ResidualAddMode::WithResidual ? residual_in(params) : nullptr);
	auto* const res_dst = qwen4::aligned_ptr<prims::Chunk>(AddMode == ResidualAddMode::WithResidual ? residual_out(params) : params.output);
	auto* const out_c = qwen4::aligned_ptr<prims::Chunk>(params.output);

	for (uint32_t idx = c_tid; idx < tile_chunks; idx += c_threads) {
		uint32_t const global_m = m_base + idx / chunks_per_row;
		if (global_m < m_end) {
			uint64_t const g_idx = static_cast<uint64_t>(global_m) * sched.out_row_chunks + (n_base / 8U) + (idx % chunks_per_row);
			prims::Chunk const loc = prims::load(params.local_pov_partial + tile_base + idx, reused);
			prims::Chunk const peer = prims::load(params.local_pov_peer_rx + tile_base + idx, once);
			if constexpr (AddMode == ResidualAddMode::WithResidual) {
				prims::Chunk const sum = qwen4::add_bf16_chunks3(loc, peer, prims::load(res_src + g_idx, reused));
				prims::store(res_dst + g_idx, sum, reused);
				if (out_c != nullptr && out_c != res_dst) {
					prims::store(out_c + g_idx, sum, reused);
				}
			} else {
				prims::store(out_c + g_idx, qwen4::add_bf16_chunks(loc, peer), reused);
			}
		}
	}
}

template<D3Transfer Dir>
__attribute__((device, always_inline)) inline void transfer_d3_span(prims::Chunk const* src, prims::Chunk* dst, uint64_t count,
                                                                    uint64_t* peer_flag, uint64_t g_tid, uint64_t g_stride) {
	if (count == 0U || src == nullptr || dst == nullptr || (Dir == D3Transfer::Pull && src == dst)) {
		return;
	}
	auto const [once, reused] = qwen4::policies();
	if constexpr (Dir == D3Transfer::Push) {
		prims::PeerOutbox const outbox = {.slots = dst, .flag = {.flag = peer_flag}};
		for (uint64_t idx = g_tid; idx < count; idx += g_stride) {
			outbox.push(static_cast<unsigned>(idx), prims::load(src + idx, once));
		}
	} else {
		for (uint64_t idx = g_tid; idx < count; idx += g_stride) {
			prims::store(dst + idx, prims::load(src + idx, once), reused);
		}
	}
}

#endif

}

/** 128x128 single-accumulator dense prefill GEMM over `WeightTileDecoder<D>` with optional residual & POV push. */
template<prims::WeightTileDecoder WeightDecoder, int MTile, int NTile, int KTile>
struct PrefillGemm {
	using Core = qwen4::PrefillGemmTileCore<WeightDecoder, MTile, NTile, KTile, gemm_stages>;
	using Producers = typename Core::Producers;
	using Consumers = typename Core::Consumers;
	using Ring = typename Core::Ring;
	using ConsumerBarrier = typename Core::ConsumerBarrier;
	using SharedLayout = typename Core::SharedLayout;

	static constexpr prims::Budget budget = Core::budget;
	static_assert(MTile == 128 && NTile == 128 && KTile == 64);

#if defined(__CUDA_ARCH__)
	template<EpilogueKind Epilogue>
	__attribute__((device, always_inline)) static void run_tile_producer(PrefillParams const& params, detail::OpSchedule const& sched,
	                                                                     SharedLayout& layout, Ring ring, typename Ring::Producer& pcur,
	                                                                     uint32_t m_base, uint32_t m_end, uint32_t n_tile, uint32_t p_tid) {
		Core::run_producer(layout, ring, pcur, params.weights, params.nvfp4_step_scales, qwen4::aligned_ptr<prims::Chunk>(params.activations),
		                   n_tile, sched.k_dim, sched.k_tiles, sched.act_row_chunks, p_tid,
		                   [&] __attribute__((always_inline)) (unsigned r) -> model::Count { return (m_base + r) < m_end ? (m_base + r) : (m_end - 1U); });
	}

	template<EpilogueKind Epilogue>
	__attribute__((device, always_inline)) static void run_tile_consumer(PrefillParams const& params, detail::OpSchedule const& sched,
	                                                                     SharedLayout& layout, Ring ring, typename Ring::Consumer& ccur,
	                                                                     uint32_t m_base, uint32_t m_end, uint32_t n_tile, uint32_t tile_id,
	                                                                     uint32_t c_rank, uint32_t lane_id) {
		uint32_t const c_tid = c_rank * 32U + lane_id;
		Core::run_consumer_to_epilogue_smem(layout, ring, ccur, params.epilogue_scales, params.scale_2, n_tile, sched.k_tiles,
		                                    sched.k_blocks_128, c_rank, lane_id);

		auto const reused = prims::policy<prims::Eviction::Last>();
		constexpr uint32_t tile_chunks = static_cast<uint32_t>((MTile * NTile * 2) / 16), chunks_per_row = static_cast<uint32_t>((NTile * 2) / 16);
		uint32_t const n_base_c = (n_tile * static_cast<uint32_t>(NTile)) / 8U;

		if constexpr (Epilogue == EpilogueKind::ResidualAddPovPush || Epilogue == EpilogueKind::PovPush) {
			uint64_t const tb = static_cast<uint64_t>(tile_id) * tile_chunks;
			prims::nvlink::PeerTilePush<static_cast<unsigned>(MTile * NTile * 2)> const pusher = {
			    .local_tile = params.local_pov_partial + tb, .peer_tile = params.peer_pov_rx + tb, .peer_flag = params.peer_pov_flags + tile_id};
			for (uint32_t idx = c_tid; idx < tile_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
				pusher.store_local_and_peer_chunk(
				    idx, prims::load_shared(prims::shared_address(&layout.epilogue_plain[idx / chunks_per_row][(idx % chunks_per_row) * 8U])), reused);
			}
			ConsumerBarrier::sync();
			if (c_tid == 0U) {
				[[maybe_unused]] prims::PeerDrained const drained = pusher.publish(params.pov_generation);
			}
		} else {
			auto const* const res_src = qwen4::aligned_ptr<prims::Chunk>(Epilogue == EpilogueKind::ResidualAdd ? detail::residual_in(params) : nullptr);
			auto* const res_dst = qwen4::aligned_ptr<prims::Chunk>(Epilogue == EpilogueKind::ResidualAdd ? detail::residual_out(params) : params.output);
			auto* const out_c = qwen4::aligned_ptr<prims::Chunk>(params.output);
			for (uint32_t idx = c_tid; idx < tile_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
				uint32_t const local_m = idx / chunks_per_row, local_c = idx % chunks_per_row, gm = m_base + local_m;
				if (gm < m_end) {
					prims::Chunk val = prims::load_shared(prims::shared_address(&layout.epilogue_plain[local_m][local_c * 8U]));
					uint64_t const g_idx = static_cast<uint64_t>(gm) * sched.out_row_chunks + n_base_c + local_c;
					if constexpr (Epilogue == EpilogueKind::ResidualAdd) {
						val = qwen4::add_bf16_chunks(val, prims::load(res_src + g_idx, reused));
						prims::store(res_dst + g_idx, val, reused);
						if (out_c != nullptr && out_c != res_dst) {
							prims::store(out_c + g_idx, val, reused);
						}
					} else {
						prims::store(out_c + g_idx, val, reused);
					}
				}
			}
		}
	}

	template<EpilogueKind Epilogue>
	__attribute__((device, always_inline)) static void run_projection(PrefillParams const& params, detail::OpSchedule const& sched) {
		detail::check_invariant(params.chunk_tokens > 0U && params.chunk_tokens <= static_cast<uint32_t>(default_max_chunk_tokens));
		auto& layout = prims::shared_layout<budget, SharedLayout>();
		Ring const ring = Ring::at(layout.barriers);
		uint32_t const n_tiles = sched.n_tiles, total_m = params.chunk_tokens, cta = prims::block(), n_ctas = prims::grid_blocks(),
		               warp = prims::warp_in_block(), lane_id = prims::lane();
		constexpr uint32_t u_m = static_cast<uint32_t>(MTile), u_n = static_cast<uint32_t>(NTile);
		constexpr bool is_pov = Epilogue == EpilogueKind::ResidualAddPovPush || Epilogue == EpilogueKind::PovPush;
		constexpr detail::ResidualAddMode add_mode =
		    Epilogue == EpilogueKind::ResidualAddPovPush ? detail::ResidualAddMode::WithResidual : detail::ResidualAddMode::NoResidual;
		auto reduce_by_id = [&] __attribute__((always_inline)) (uint32_t tid_g, uint32_t m_stop) {
			detail::reduce_pov_tile<MTile, NTile, add_mode>(
			    params, sched, tid_g, (tid_g / n_tiles) * u_m, m_stop, (tid_g % n_tiles) * u_n,
			    Consumers::rank(warp) * 32U + lane_id, static_cast<uint32_t>(Consumers::threads));
		};

		uint32_t const half_m_tiles = ((total_m / 2U) + u_m - 1U) / u_m, half_m_end = half_m_tiles * u_m;
		if constexpr (is_pov) {
			if (params.mode == PrefillMode::Tp2PipelinedPov && params.pov_half == PovHalf::FullChunk &&
			    total_m >= static_cast<uint32_t>(pov_min_tokens)) {
				uint32_t const half_a_tiles = half_m_tiles * n_tiles;
				uint32_t const total_tiles = ((total_m + u_m - 1U) / u_m) * n_tiles, half_b_tiles = total_tiles - half_a_tiles;
				qwen4::scoped_ring(ring, [&] __attribute__((always_inline)) () {
					if (Producers::holds(warp)) {
						auto pcur = Ring::Producer::start();
						uint32_t const p_tid = Producers::rank(warp) * 32U + lane_id;
						for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
							run_tile_producer<Epilogue>(params, sched, layout, ring, pcur, (t / n_tiles) * u_m,
							                            t < half_a_tiles ? half_m_end : total_m, t % n_tiles, p_tid);
							Core::AllWarpsBarrier::sync();
						}
						prims::wait_all_copies();
					} else {
						auto ccur = Ring::Consumer::start();
						uint32_t const c_rank = Consumers::rank(warp);
						for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
							run_tile_consumer<Epilogue>(params, sched, layout, ring, ccur, (t / n_tiles) * u_m,
							                            t < half_a_tiles ? half_m_end : total_m, t % n_tiles, t, c_rank, lane_id);
							Core::AllWarpsBarrier::sync();
							if (t >= half_a_tiles && (t - half_a_tiles) < half_a_tiles) { reduce_by_id(t - half_a_tiles, half_m_end); }
						}
					}
				});
				if (Consumers::holds(warp)) {
					for (uint32_t a_idx = half_b_tiles + cta; a_idx < half_a_tiles; a_idx += n_ctas) { reduce_by_id(a_idx, half_m_end); }
					for (uint32_t b_idx = cta; b_idx < half_b_tiles; b_idx += n_ctas) { reduce_by_id(half_a_tiles + b_idx, total_m); }
				} else if (params.next_weights_prefetch != nullptr && prims::thread_in_block() == 0U && cta < 16U) {
					prims::nvlink::staggered_l2_prefetch(static_cast<unsigned char const*>(params.next_weights_prefetch) + static_cast<uint64_t>(cta) * 4096U, 4096U);
				}
				return;
			}
		}

		uint32_t const clamped_half = half_m_end < total_m ? half_m_end : total_m;
		uint32_t const m_start = params.pov_half == PovHalf::HalfB ? clamped_half : 0U, m_stop = params.pov_half == PovHalf::HalfA ? clamped_half : total_m;
		uint32_t const total_tiles = (((m_stop - m_start) + u_m - 1U) / u_m) * n_tiles, base_tile_id = (m_start / u_m) * n_tiles;
		qwen4::scoped_ring(ring, [&] __attribute__((always_inline)) () {
			if (Producers::holds(warp)) {
				auto pcur = Ring::Producer::start();
				uint32_t const p_tid = Producers::rank(warp) * 32U + lane_id;
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
					run_tile_producer<Epilogue>(params, sched, layout, ring, pcur, m_start + (t / n_tiles) * u_m, m_stop, t % n_tiles, p_tid);
					Core::AllWarpsBarrier::sync();
				}
				prims::wait_all_copies();
			} else {
				auto ccur = Ring::Consumer::start();
				uint32_t const c_rank = Consumers::rank(warp);
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
					run_tile_consumer<Epilogue>(params, sched, layout, ring, ccur, m_start + (t / n_tiles) * u_m, m_stop, t % n_tiles,
					                            base_tile_id + t, c_rank, lane_id);
					Core::AllWarpsBarrier::sync();
				}
			}
		});
		if constexpr (is_pov) {
			if (Consumers::holds(warp)) {
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) { reduce_by_id(base_tile_id + t, m_stop); }
			}
		}
	}

	__attribute__((device, always_inline)) static void run_dense(PrefillParams const& params) {
		detail::OpSchedule const sched = detail::make_op_schedule<NTile, KTile>(params.gemm_op);
		if (params.epilogue != EpilogueKind::Plain) {
			detail::check_invariant(params.gemm_op == GemmOp::AttnOut || params.gemm_op == GemmOp::SharedDown);
		}
		switch (params.epilogue) {
		case EpilogueKind::Plain: run_projection<EpilogueKind::Plain>(params, sched); return;
		case EpilogueKind::ResidualAdd: run_projection<EpilogueKind::ResidualAdd>(params, sched); return;
		case EpilogueKind::ResidualAddPovPush: run_projection<EpilogueKind::ResidualAddPovPush>(params, sched); return;
		case EpilogueKind::PovPush: run_projection<EpilogueKind::PovPush>(params, sched); return;
		}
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
							    return params.csr_tokens[s_idx] * static_cast<uint32_t>(model::top_k_experts) + params.csr_slots[s_idx];
						    } else {
							    return params.csr_tokens[s_idx];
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
							uint32_t const dst_row =
							    params.csr_tokens[csr_idx] * static_cast<uint32_t>(model::top_k_experts) + params.csr_slots[csr_idx];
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

inline constexpr prims::Budget d3_handoff_budget = {.threads = 256, .registers_per_thread = 48, .shared_bytes = 0, .blocks_per_sm = 2};
static_assert(prims::fits(d3_handoff_budget));

#if defined(__CUDA_ARCH__)

/** Compact state-only NVLink4 push/pull for D3 alternating-chunk prefill (`>= 8K` cold prompts). */
__attribute__((device, always_inline)) inline void run_d3_handoff(D3HandoffParams const& params) {
	uint32_t const cta = prims::block(), tid = prims::thread_in_block();
	uint64_t const g_tid = static_cast<uint64_t>(cta) * static_cast<uint64_t>(d3_handoff_budget.threads) + tid;
	uint64_t const g_stride = static_cast<uint64_t>(prims::grid_blocks()) * static_cast<uint64_t>(d3_handoff_budget.threads);
	uint64_t const kv_chunks =
	    (static_cast<uint64_t>(params.chunk_tokens) *
	     (params.kv_format == model::KvFormat::Bf16 ? d3_state_layout.kv_and_idx_bytes_per_token_bf16
	                                                : d3_state_layout.kv_and_idx_bytes_per_token_fp8)) /
	    sizeof(prims::Chunk);

	if (params.phase == D3Phase::PushToPeer || params.phase == D3Phase::ExchangeBoth) {
		uint64_t* const pf = params.peer_epoch_flags + cta;
		detail::transfer_d3_span<detail::D3Transfer::Push>(params.local_gdn_state_src, params.peer_gdn_state_dst, d3_state_layout.gdn_state_chunks, pf, g_tid, g_stride);
		detail::transfer_d3_span<detail::D3Transfer::Push>(params.local_conv_ple_src, params.peer_conv_ple_dst, d3_state_layout.conv_and_ple_chunks, pf, g_tid, g_stride);
		detail::transfer_d3_span<detail::D3Transfer::Push>(params.local_kv_chunk_src, params.peer_kv_chunk_dst, kv_chunks, pf, g_tid, g_stride);
		prims::sync_block();
		if (tid == 0U) {
			prims::EpochWriter<prims::Scope::System>{.flag = pf}.publish(params.handoff_epoch);
		}
	}
	if (params.phase == D3Phase::PullFromPeer || params.phase == D3Phase::ExchangeBoth) {
		if (tid == 0U) {
			prims::EpochReader<prims::Scope::System>{.flag = params.local_epoch_flags + cta}.await(params.handoff_epoch, prims::remote_backoff);
		}
		prims::sync_block();
		detail::transfer_d3_span<detail::D3Transfer::Pull>(params.local_gdn_state_inbox, params.local_gdn_state_dst, d3_state_layout.gdn_state_chunks, nullptr, g_tid, g_stride);
		detail::transfer_d3_span<detail::D3Transfer::Pull>(params.local_conv_ple_inbox, params.local_conv_ple_dst, d3_state_layout.conv_and_ple_chunks, nullptr, g_tid, g_stride);
		detail::transfer_d3_span<detail::D3Transfer::Pull>(params.local_kv_chunk_inbox, params.local_kv_chunk_dst, kv_chunks, nullptr, g_tid, g_stride);
	}
}

#endif

}
