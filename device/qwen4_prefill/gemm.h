// SPDX-License-Identifier: AGPL-3.0-only
//
// Throughput-oriented 128x128 single-accumulator mma.sync.m16n8k16 prefill GEMM (`PrefillGemm`), 2-part pipelined
// NVLink4 half-chunk overlap (`pov`), and D3 alternating-chunk state handoff (`d3_handoff`) for Qwen4-35B-A3B on
// 2x RTX 3090 (sm_86, NVLink4, PTX 9.3, Zagitta/gpu-unlock).
#pragma once

#include "prims/budget.h"
#include "prims/fragment.h"
#include "prims/memory.h"
#include "prims/mma.h"
#include "prims/nvlink.h"
#include "prims/order.h"
#include "prims/sfu.h"
#include "prims/shared.h"
#include "prims/sync.h"
#include "prims/thread.h"
#include "prims/tile_decode.h"
#include "qwen4_prefill/layout.h"
#include "target.h"

namespace engine::device::qwen4_prefill {

namespace detail {

// Structural concepts classifying decoder scale placement without nominal type dispatch.
template<class D>
concept HasStepScale = requires(typename D::StepScale s) {
	s.row_top;
	s.row_bottom;
};

template<class D>
concept HasKBlockScale = requires(typename D::EpilogueScale s) {
	s.block_scale;
};

template<class D>
concept HasChannelScale = requires(typename D::EpilogueScale s) {
	s.row_top;
	s.row_bottom;
};

template<class D>
concept HasTensorScale = requires(typename D::EpilogueScale s) {
	s.scale_2;
};

template<bool WithStepScales, int NTile, int KTile, int WeightChunksPerStage>
struct GemmStageStorage {
	alignas(128) prims::Chunk weights[WeightChunksPerStage];
	alignas(128) unsigned char activations[static_cast<model::Count>(NTile) * static_cast<model::Count>(KTile) * 2U];
};

template<int NTile, int KTile, int WeightChunksPerStage>
struct GemmStageStorage<true, NTile, KTile, WeightChunksPerStage> {
	alignas(128) prims::Chunk weights[WeightChunksPerStage];
	alignas(16) prims::E4m3 scales[KTile / 16][NTile];
	alignas(128) unsigned char activations[static_cast<model::Count>(NTile) * static_cast<model::Count>(KTile) * 2U];
};

/** Pre-divided compile-time schedule for one Qwen4-35B-A3B projection (zero runtime divisions or shape arguments). */
struct OpSchedule {
	uint32_t n_tiles;
	uint32_t k_tiles;
	uint32_t k_blocks_128;
	uint32_t act_row_chunks;
	uint32_t out_row_chunks;
	uint32_t silu_out_row_chunks;
	uint64_t weight_chunks_per_n_tile;
};

template<int NTile, int KTile, int WeightChunksPerStage>
[[nodiscard]] consteval auto make_op_schedule(GemmOp op) -> OpSchedule {
	GemmDims const d = gemm_dims(op);
	uint32_t const nt = static_cast<uint32_t>(d.n / NTile);
	uint32_t const kt = static_cast<uint32_t>(d.k / KTile);
	return {
	    .n_tiles = nt,
	    .k_tiles = kt,
	    .k_blocks_128 = static_cast<uint32_t>(d.k / 128),
	    .act_row_chunks = static_cast<uint32_t>((d.k * 2) / 16),
	    .out_row_chunks = static_cast<uint32_t>((d.n * 2) / 16),
	    .silu_out_row_chunks = static_cast<uint32_t>(((d.n / 2) * 2) / 16),
	    .weight_chunks_per_n_tile = static_cast<uint64_t>(kt) * static_cast<uint64_t>(WeightChunksPerStage),
	};
}

template<int NTile, int KTile, int WeightChunksPerStage>
[[nodiscard]] constexpr auto schedule_for_op(GemmOp op) -> OpSchedule {
	switch (op) {
	case GemmOp::ExpertGateUp:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::ExpertGateUp);
	case GemmOp::ExpertDown:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::ExpertDown);
	case GemmOp::GdnQkv:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::GdnQkv);
	case GemmOp::QsaQGate:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::QsaQGate);
	case GemmOp::AttnOut:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::AttnOut);
	case GemmOp::GdnZ:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::GdnZ);
	case GemmOp::QsaKv:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::QsaKv);
	case GemmOp::SharedGateUp:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::SharedGateUp);
	case GemmOp::SharedDown:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::SharedDown);
	case GemmOp::HcDown:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::HcDown);
	case GemmOp::HcUp:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::HcUp);
	case GemmOp::Router:
		return make_op_schedule<NTile, KTile, WeightChunksPerStage>(GemmOp::Router);
	}
	__builtin_unreachable();
}

/** Ungated special register read for 1D grid CTA count. */
[[nodiscard]] __attribute__((device)) inline auto grid_blocks() -> uint32_t {
	return static_cast<uint32_t>(__nvvm_read_ptx_sreg_nctaid_x());
}

/** Device-side invariant trap active only in `dev`, `asan-ubsan`, and `lint` builds. */
__attribute__((device)) inline void check_invariant(bool holds) {
	if constexpr (engine::device::checks == engine::device::Checks::On) {
		if (!holds) {
			__builtin_trap();
		}
	}
}

/** Selects the active input residual buffer for `slot`. */
[[nodiscard]] __attribute__((device)) inline auto residual_in(PrefillParams const& params) -> prims::Bf16 const* {
	return params.residual_slot == ResidualSlot::BufferA ? params.residual_a : params.residual_b;
}

/** Selects the destination ping-pong residual buffer opposite `slot`. */
[[nodiscard]] __attribute__((device)) inline auto residual_out(PrefillParams const& params) -> prims::Bf16* {
	return params.residual_slot == ResidualSlot::BufferA ? params.residual_b : params.residual_a;
}

/** Adds two packed 16-byte BF16 chunks (8 BF16 elements) in FP32 and repacks to BF16x2. */
[[nodiscard]] __attribute__((device)) inline auto add_bf16_chunks(prims::Chunk a, prims::Chunk b) -> prims::Chunk {
	prims::Chunk out{};
#pragma unroll
	for (int w = 0; w < 4; ++w) {
		prims::Bf16x2 const pa = {.bits = a.word[w]};
		prims::Bf16x2 const pb = {.bits = b.word[w]};
		float const lo = prims::widen_first(pa) + prims::widen_first(pb);
		float const hi = prims::widen_second(pa) + prims::widen_second(pb);
		out.word[w] = prims::pack_bf16x2(lo, hi).bits;
	}
	return out;
}

/** Adds three packed 16-byte BF16 chunks (local partial + peer partial + residual) in FP32. */
[[nodiscard]] __attribute__((device)) inline auto add_bf16_chunks3(prims::Chunk a, prims::Chunk b, prims::Chunk c) -> prims::Chunk {
	prims::Chunk out{};
#pragma unroll
	for (int w = 0; w < 4; ++w) {
		prims::Bf16x2 const pa = {.bits = a.word[w]};
		prims::Bf16x2 const pb = {.bits = b.word[w]};
		prims::Bf16x2 const pc = {.bits = c.word[w]};
		float const lo = (prims::widen_first(pa) + prims::widen_first(pb)) + prims::widen_first(pc);
		float const hi = (prims::widen_second(pa) + prims::widen_second(pb)) + prims::widen_second(pc);
		out.word[w] = prims::pack_bf16x2(lo, hi).bits;
	}
	return out;
}

/** Reduces one arrived 128x128 POV tile: polls its local VRAM sentinel, sums local + peer + residual into next BF16 residual. */
template<int MTile, int NTile>
__attribute__((device, always_inline)) inline void reduce_pov_tile(PrefillParams const& params, OpSchedule const& sched, uint32_t tile_id,
                                                                   uint32_t m_base, uint32_t m_end, uint32_t n_base, uint32_t c_tid,
                                                                   uint32_t c_threads) {
	using ConsumerSync = prims::NamedBarrier<2, 8>;
	if (c_tid == 0U) {
		prims::nvlink::poll_local_sentinel(params.local_pov_flags + tile_id, params.pov_generation);
	}
	ConsumerSync::sync();

	auto const reused = prims::policy<prims::Eviction::Last>();
	auto const once = prims::policy<prims::Eviction::First>();
	prims::Bf16 const* const res_src = residual_in(params);
	prims::Bf16* const res_dst = residual_out(params);

	constexpr uint32_t tile_chunks = static_cast<uint32_t>((MTile * NTile * 2) / 16);
	constexpr uint32_t chunks_per_tile_row = static_cast<uint32_t>((NTile * 2) / 16);
	uint64_t const tile_chunk_base = static_cast<uint64_t>(tile_id) * tile_chunks;

	/* SAFETY: global row pointers are 16-byte aligned (every projection N is a multiple of 128 BF16 = 256 bytes). */
	auto const* const res_src_chunks = reinterpret_cast<prims::Chunk const*>(res_src);
	auto* const res_dst_chunks = reinterpret_cast<prims::Chunk*>(res_dst);
	auto* const out_chunks = reinterpret_cast<prims::Chunk*>(params.output);

	for (uint32_t idx = c_tid; idx < tile_chunks; idx += c_threads) {
		uint32_t const local_m = idx / chunks_per_tile_row;
		uint32_t const local_c = idx % chunks_per_tile_row;
		uint32_t const global_m = m_base + local_m;
		if (global_m < m_end) {
			uint64_t const g_idx = static_cast<uint64_t>(global_m) * sched.out_row_chunks + (n_base / 8U) + local_c;
			prims::Chunk const local_part = prims::load(params.local_pov_partial + tile_chunk_base + idx, reused);
			prims::Chunk const peer_part = prims::load(params.local_pov_peer_rx + tile_chunk_base + idx, once);
			prims::Chunk const res_val = prims::load(res_src_chunks + g_idx, reused);
			prims::Chunk const summed = add_bf16_chunks3(local_part, peer_part, res_val);
			prims::store(res_dst_chunks + g_idx, summed, reused);
			if (out_chunks != nullptr && out_chunks != res_dst_chunks) {
				prims::store(out_chunks + g_idx, summed, reused);
			}
		}
	}
}

}

/**
 * 128x128 single-accumulator `mma.sync.m16n8k16` prefill GEMM templated over `WeightTileDecoder<D>`:
 * - 4 producer warps (`Warps<0, 4>`) stream weights (`Eviction::First`, `Prefetch::Chunk256`) and activations
 *   (`Eviction::Last`) through a 3-stage `cp.async.cg` ring coordinated by `prims::StageRing<3, 128, 8>`.
 * - 8 consumer warps (`Warps<4, 8>`, arranged 4 along N x 2 along M) decode weight chunks into AFragments, load
 *   BFragments via `ldmatrix.sync.aligned.m8n8.x4` from `XorSwizzle` SMEM, and register-double-buffer across K-steps.
 * - Supports plain output, register-fused `SiluMul` (gate/up interleaved per 16-row warp block), BF16 ping-pong
 *   `ResidualAdd`, and 2-part pipelined NVLink4 `pov` overlap (`ResidualAddPovPush`).
 */
template<prims::WeightTileDecoder WeightDecoder, int MTile = gemm_m_tile, int NTile = gemm_n_tile, int KTile = gemm_k_tile>
struct PrefillGemm {
	static_assert(MTile == 128 && NTile == 128 && KTile == 64, "sm_86 single-accumulator prefill GEMM targets 128x128x64 tiles");
	static_assert(KTile % WeightDecoder::tile_k_per_chunk == 0, "K_TILE must hold whole decoded weight chunks");
	static_assert(KTile % 16 == 0 && NTile % 16 == 0 && MTile % 8 == 0, "tile dimensions must match mma.sync.m16n8k16");

	static constexpr int stages = gemm_stages;
	static constexpr int producer_warps = 4;
	static constexpr int consumer_warps = 8;
	static constexpr int n_warps = 4;
	static constexpr int m_warps = 2;
	static constexpr int warp_n_blocks = (NTile / n_warps) / 16;
	static constexpr int warp_m_blocks = (MTile / m_warps) / 8;
	static constexpr int chunks_per_m16_block = KTile / WeightDecoder::tile_k_per_chunk;
	static constexpr int weight_chunks_per_stage = (NTile / 16) * chunks_per_m16_block * 32;
	static constexpr int act_chunks_per_row = (KTile * 2) / 16;
	static constexpr bool with_step_scales = detail::HasStepScale<WeightDecoder>;

	using Producers = prims::Warps<0, producer_warps>;
	using Consumers = prims::Warps<producer_warps, consumer_warps>;
	using Ring = prims::StageRing<stages, static_cast<unsigned>(Producers::threads), static_cast<unsigned>(Consumers::count)>;
	using ActSwizzle = prims::fragment::XorSwizzle<KTile * 2, MTile>;
	using StageData = detail::GemmStageStorage<with_step_scales, MTile, KTile, weight_chunks_per_stage>;
	using ConsumerBarrier = prims::NamedBarrier<1, Consumers::count>;

	static_assert(warp_n_blocks == 2 && warp_m_blocks == 8, "each consumer warp owns 32 N-rows (2 m16) x 64 M-tokens (8 n8)");
	static_assert(prims::fragment::conflict_free<ActSwizzle>(), "activation tile swizzle must be conflict-free");

	// Bank-conflict-free epilogue staging: stride 136 BF16 = 272 B (multiple of 16 B, 4 mod 32 banks).
	static constexpr int epilogue_stride = NTile + 8;

	struct SharedLayout {
		alignas(128) typename Ring::Storage barriers;
		union {
			StageData stage[stages];
			alignas(128) prims::Bf16 epilogue_plain[MTile][epilogue_stride];
		};
	};

	static constexpr int shared_bytes = static_cast<int>(sizeof(SharedLayout));

	// 12 warps (384 threads), 1 block/SM -> register_cap = 168 on sm_86; single 128x128 accumulator keeps live regs <= 160.
	static constexpr prims::Budget budget = {
	    .threads = (producer_warps + consumer_warps) * 32,
	    .registers_per_thread = 160,
	    .shared_bytes = shared_bytes,
	    .blocks_per_sm = 1,
	};

	static_assert(prims::fits(budget), "PrefillGemm budget must fit one sm_86 SM within 99 KiB SMEM and 65,536 regs");
	static_assert(prims::tiles<Producers, Consumers>(budget), "producer and consumer roles must tile the block exactly");

	/** Runs one `(m_tile, n_tile)` 128x128 GEMM tile + fused epilogue. */
	template<EpilogueKind Epilogue>
	__attribute__((device, always_inline)) static void run_tile(PrefillParams const& params, detail::OpSchedule const& sched,
	                                                            SharedLayout& layout, Ring ring, uint32_t m_base, uint32_t m_end,
	                                                            uint32_t n_tile, uint32_t tile_id) {
		uint32_t const warp = prims::warp_in_block();
		uint32_t const lane_id = prims::lane();

		if (Producers::holds(warp)) {
			uint32_t const p_tid = Producers::rank(warp) * 32U + lane_id;
			auto const once = prims::policy<prims::Eviction::First>();
			auto const reused = prims::policy<prims::Eviction::Last>();
			prims::Chunk const* const w_tile_base = params.weights + static_cast<uint64_t>(n_tile) * sched.weight_chunks_per_n_tile;
			/* SAFETY: activation rows are 16-byte aligned (every projection K is a multiple of 64 BF16 = 128 bytes). */
			auto const* const act_chunks = reinterpret_cast<prims::Chunk const*>(params.activations);

			typename Ring::Cursor cursor = Ring::Cursor::start();
			for (uint32_t kt = 0U; kt < sched.k_tiles; ++kt) {
				ring.await_free(cursor, prims::block_backoff);
				StageData& dst = layout.stage[cursor.stage];
				prims::SharedAddress const w_dst = prims::shared_address(dst.weights);
				prims::SharedAddress const a_dst = prims::shared_address(dst.activations);

				prims::Chunk const* const w_src = w_tile_base + static_cast<uint64_t>(kt) * weight_chunks_per_stage;
#pragma unroll
				for (int idx = static_cast<int>(p_tid); idx < weight_chunks_per_stage; idx += Producers::threads) {
					prims::copy_async<prims::Prefetch::Chunk256>(w_dst.plus(static_cast<unsigned>(idx) * 16U), w_src + idx, once);
				}

				if constexpr (with_step_scales) {
					// 128 rows x 4 k16 steps = 512 E4M3 bytes = 32 16-byte chunks per stage.
					constexpr uint32_t scale_chunks_per_stage = static_cast<uint32_t>((NTile * (KTile / 16)) / 16);
					if (p_tid < scale_chunks_per_stage) {
						/* SAFETY: scale table for each 128x64 tile is 512 bytes, 16-byte aligned. */
						auto const* const scale_src =
						    reinterpret_cast<prims::Chunk const*>(params.nvfp4_step_scales) +
						    (static_cast<uint64_t>(n_tile) * sched.k_tiles + kt) * scale_chunks_per_stage;
						prims::copy_async<prims::Prefetch::None>(
						    prims::shared_address(dst.scales).plus(p_tid * 16U), scale_src + p_tid, once);
					}
				}

				// Coalesced activation loads: 8 chunks/row x 128 rows = 1,024 chunks across 128 producer threads.
				uint32_t const chunk_in_row = p_tid % static_cast<uint32_t>(act_chunks_per_row);
				uint32_t const row_base = p_tid / static_cast<uint32_t>(act_chunks_per_row);
				constexpr uint32_t row_stride = static_cast<uint32_t>(Producers::threads / act_chunks_per_row);
				uint32_t const k_chunk_offset = kt * static_cast<uint32_t>(act_chunks_per_row) + chunk_in_row;
#pragma unroll
				for (uint32_t r = row_base; r < static_cast<uint32_t>(MTile); r += row_stride) {
					uint32_t const gm = m_base + r;
					uint32_t const safe_m = gm < m_end ? gm : (m_end - 1U);
					uint64_t const g_off = static_cast<uint64_t>(safe_m) * sched.act_row_chunks + k_chunk_offset;
					int const s_off = ActSwizzle::offset(static_cast<int>(r), static_cast<int>(chunk_in_row));
					prims::copy_async<prims::Prefetch::None>(a_dst.plus(static_cast<unsigned>(s_off)), act_chunks + g_off, reused);
				}

				ring.filled_on_copies(cursor);
				cursor = cursor.next();
			}
			prims::wait_all_copies();
			return;
		}

		// Consumer warps: 4 along N (32 rows = 2 m16 blocks) x 2 along M (64 tokens = 8 n8 blocks).
		uint32_t const c_rank = Consumers::rank(warp);
		uint32_t const n_warp = c_rank / static_cast<uint32_t>(m_warps);
		uint32_t const m_warp = c_rank % static_cast<uint32_t>(m_warps);
		uint32_t const c_tid = c_rank * 32U + lane_id;

		prims::Accumulator acc[warp_n_blocks][warp_m_blocks];
#pragma unroll
		for (int nb = 0; nb < warp_n_blocks; ++nb) {
#pragma unroll
			for (int mb = 0; mb < warp_m_blocks; ++mb) {
				acc[nb][mb] = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
			}
		}

		// Single-accumulator running scale for 128x128 FP8 block scales (exact without a second accumulator).
		float active_block_scale = 1.0F;
		uint32_t has_nonzero_block = 0U;

		typename Ring::Cursor cursor = Ring::Cursor::start();
		for (uint32_t kt = 0U; kt < sched.k_tiles; ++kt) {
			ring.await_filled(cursor, prims::block_backoff);
			StageData const& src = layout.stage[cursor.stage];
			prims::SharedAddress const w_base = prims::shared_address(src.weights);
			prims::SharedAddress const a_base = prims::shared_address(src.activations);

			bool skip_stage = false;
			if constexpr (detail::HasKBlockScale<WeightDecoder>) {
				// Official FP8 scales cover 128 K-columns = 2 consecutive KTile=64 stages.
				uint32_t const kb = kt / 2U;
				float const s_b = params.epilogue_scales[static_cast<uint64_t>(n_tile) * sched.k_blocks_128 + kb];
				if ((kt % 2U) == 0U) {
					// Essential branch: zero-scale FP8 blocks contribute zero and cannot be divided by.
					if (s_b == 0.0F) {
						skip_stage = true;
					} else {
						if (has_nonzero_block != 0U) {
							float const ratio = active_block_scale / s_b;
#pragma unroll
							for (int nb = 0; nb < warp_n_blocks; ++nb) {
#pragma unroll
								for (int mb = 0; mb < warp_m_blocks; ++mb) {
									acc[nb][mb].reg[0] *= ratio;
									acc[nb][mb].reg[1] *= ratio;
									acc[nb][mb].reg[2] *= ratio;
									acc[nb][mb].reg[3] *= ratio;
								}
							}
						}
						active_block_scale = s_b;
						has_nonzero_block = 1U;
					}
				} else {
					skip_stage = (s_b == 0.0F);
				}
			}

			if (!skip_stage) {
				auto load_b_pair = [&](int k_step, int pair_idx) -> prims::Matrices4 {
					int const matrix = static_cast<int>(lane_id) / 8;
					int const m_row = static_cast<int>(m_warp) * 64 + pair_idx * 16 + 8 * (matrix / 2) + (static_cast<int>(lane_id) % 8);
					int const k_chunk = k_step * 2 + (matrix % 2);
					return prims::ldmatrix_x4<prims::fragment::Transpose::Plain>(
					    a_base.plus(static_cast<unsigned>(ActSwizzle::offset(m_row, k_chunk))));
				};

				auto run_k_step = [&](int k_step, prims::AFragment const& a0, prims::AFragment const& a1) {
					// Register double-buffering across the 4 B-fragment pairs (64 M-tokens per consumer warp).
					prims::Matrices4 b_cur = load_b_pair(k_step, 0);
					prims::Matrices4 b_nxt = load_b_pair(k_step, 1);

					prims::BFragment b0 = {.reg = {b_cur.reg[0], b_cur.reg[1]}};
					prims::BFragment b1 = {.reg = {b_cur.reg[2], b_cur.reg[3]}};
					prims::mma(acc[0][0], a0, b0);
					prims::mma(acc[0][1], a0, b1);
					prims::mma(acc[1][0], a1, b0);
					prims::mma(acc[1][1], a1, b1);

					b_cur = load_b_pair(k_step, 2);
					b0 = {.reg = {b_nxt.reg[0], b_nxt.reg[1]}};
					b1 = {.reg = {b_nxt.reg[2], b_nxt.reg[3]}};
					prims::mma(acc[0][2], a0, b0);
					prims::mma(acc[0][3], a0, b1);
					prims::mma(acc[1][2], a1, b0);
					prims::mma(acc[1][3], a1, b1);

					b_nxt = load_b_pair(k_step, 3);
					b0 = {.reg = {b_cur.reg[0], b_cur.reg[1]}};
					b1 = {.reg = {b_cur.reg[2], b_cur.reg[3]}};
					prims::mma(acc[0][4], a0, b0);
					prims::mma(acc[0][5], a0, b1);
					prims::mma(acc[1][4], a1, b0);
					prims::mma(acc[1][5], a1, b1);

					b0 = {.reg = {b_nxt.reg[0], b_nxt.reg[1]}};
					b1 = {.reg = {b_nxt.reg[2], b_nxt.reg[3]}};
					prims::mma(acc[0][6], a0, b0);
					prims::mma(acc[0][7], a0, b1);
					prims::mma(acc[1][6], a1, b0);
					prims::mma(acc[1][7], a1, b1);
				};

				// Decode each weight chunk once and pipeline across its `k_steps_per_chunk` k16 steps with compile-time indices.
				uint32_t const m16_0 = n_warp * static_cast<uint32_t>(warp_n_blocks);
				uint32_t const m16_1 = m16_0 + 1U;
#pragma unroll
				for (int chunk_idx = 0; chunk_idx < chunks_per_m16_block; ++chunk_idx) {
					uint32_t const w_off0 = (m16_0 * static_cast<uint32_t>(chunks_per_m16_block) + static_cast<uint32_t>(chunk_idx)) * 32U +
					                        lane_id;
					uint32_t const w_off1 = (m16_1 * static_cast<uint32_t>(chunks_per_m16_block) + static_cast<uint32_t>(chunk_idx)) * 32U +
					                        lane_id;
					typename WeightDecoder::Decoded const dec0 = WeightDecoder::decode(prims::load_shared(w_base.plus(w_off0 * 16U)));
					typename WeightDecoder::Decoded const dec1 = WeightDecoder::decode(prims::load_shared(w_base.plus(w_off1 * 16U)));
#pragma unroll
					for (int ss = 0; ss < WeightDecoder::k_steps_per_chunk; ++ss) {
						int const ks = chunk_idx * WeightDecoder::k_steps_per_chunk + ss;
						if constexpr (with_step_scales) {
							uint32_t const row0 = m16_0 * 16U + (lane_id / 4U);
							uint32_t const row1 = m16_1 * 16U + (lane_id / 4U);
							prims::AFragment const a0 = WeightDecoder::apply_step_scale(
							    dec0.step[ss], {.row_top = src.scales[ks][row0], .row_bottom = src.scales[ks][row0 + 8U]});
							prims::AFragment const a1 = WeightDecoder::apply_step_scale(
							    dec1.step[ss], {.row_top = src.scales[ks][row1], .row_bottom = src.scales[ks][row1 + 8U]});
							run_k_step(ks, a0, a1);
						} else {
							run_k_step(ks, dec0.step[ss], dec1.step[ss]);
						}
					}
				}
			}

			prims::sync_warp();
			if (lane_id == 0U) {
				ring.drained(cursor);
			}
			cursor = cursor.next();
		}

		// Apply decoder epilogue scaling once per accumulator.
		uint32_t const n_base = n_tile * static_cast<uint32_t>(NTile);
		if constexpr (detail::HasTensorScale<WeightDecoder>) {
			typename WeightDecoder::EpilogueScale const ep = {.scale_2 = params.scale_2};
#pragma unroll
			for (int nb = 0; nb < warp_n_blocks; ++nb) {
#pragma unroll
				for (int mb = 0; mb < warp_m_blocks; ++mb) {
					acc[nb][mb] = WeightDecoder::apply_epilogue(acc[nb][mb], ep);
				}
			}
		} else if constexpr (detail::HasKBlockScale<WeightDecoder>) {
			typename WeightDecoder::EpilogueScale const ep = {.block_scale = has_nonzero_block != 0U ? active_block_scale : 0.0F};
#pragma unroll
			for (int nb = 0; nb < warp_n_blocks; ++nb) {
#pragma unroll
				for (int mb = 0; mb < warp_m_blocks; ++mb) {
					acc[nb][mb] = WeightDecoder::apply_epilogue(acc[nb][mb], ep);
				}
			}
		} else if constexpr (detail::HasChannelScale<WeightDecoder>) {
#pragma unroll
			for (int nb = 0; nb < warp_n_blocks; ++nb) {
				uint32_t const row_top = n_base + (n_warp * 2U + static_cast<uint32_t>(nb)) * 16U + (lane_id / 4U);
				typename WeightDecoder::EpilogueScale const ep = {
				    .row_top = params.epilogue_scales[row_top],
				    .row_bottom = params.epilogue_scales[row_top + 8U],
				};
#pragma unroll
				for (int mb = 0; mb < warp_m_blocks; ++mb) {
					acc[nb][mb] = WeightDecoder::apply_epilogue(acc[nb][mb], ep);
				}
			}
		}

		// Wait until every consumer has finished reading the ring before reusing SMEM for coalesced epilogue staging.
		ConsumerBarrier::sync();

		auto const reused = prims::policy<prims::Eviction::Last>();
		uint32_t const row_g = lane_id / 4U;
		uint32_t const col_t = (lane_id % 4U) * 2U;

		if constexpr (Epilogue == EpilogueKind::SiluMul) {
			// Gate sits in acc[0] and Up sits in acc[1] for identical (row, token) coordinates: fuse in registers.
#pragma unroll
			for (int mb = 0; mb < warp_m_blocks; ++mb) {
				uint32_t const m_off = m_warp * 64U + static_cast<uint32_t>(mb) * 8U + col_t;
				uint32_t const n_col0 = n_warp * 16U + row_g;
				uint32_t const n_col1 = n_col0 + 8U;
				layout.epilogue_plain[m_off][n_col0] =
				    prims::round_to_bf16(prims::sfu::fast_silu(acc[0][mb].reg[0]) * acc[1][mb].reg[0]);
				layout.epilogue_plain[m_off + 1U][n_col0] =
				    prims::round_to_bf16(prims::sfu::fast_silu(acc[0][mb].reg[1]) * acc[1][mb].reg[1]);
				layout.epilogue_plain[m_off][n_col1] =
				    prims::round_to_bf16(prims::sfu::fast_silu(acc[0][mb].reg[2]) * acc[1][mb].reg[2]);
				layout.epilogue_plain[m_off + 1U][n_col1] =
				    prims::round_to_bf16(prims::sfu::fast_silu(acc[0][mb].reg[3]) * acc[1][mb].reg[3]);
			}
			ConsumerBarrier::sync();

			constexpr int out_n_tile = NTile / 2;
			constexpr uint32_t out_tile_chunks = static_cast<uint32_t>((MTile * out_n_tile * 2) / 16);
			constexpr uint32_t chunks_per_out_tile_row = static_cast<uint32_t>((out_n_tile * 2) / 16);
			/* SAFETY: output rows are 16-byte aligned (N / 2 is a multiple of 64 BF16 = 128 bytes). */
			auto* const out_chunks = reinterpret_cast<prims::Chunk*>(params.output);
			for (uint32_t idx = c_tid; idx < out_tile_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
				uint32_t const local_m = idx / chunks_per_out_tile_row;
				uint32_t const local_c = idx % chunks_per_out_tile_row;
				uint32_t const global_m = m_base + local_m;
				if (global_m < m_end) {
					prims::SharedAddress const src_addr = prims::shared_address(&layout.epilogue_plain[local_m][local_c * 8U]);
					prims::Chunk const val = prims::load_shared(src_addr);
					uint64_t const g_idx = static_cast<uint64_t>(global_m) * sched.silu_out_row_chunks +
					                       static_cast<uint64_t>(n_tile * chunks_per_out_tile_row) + local_c;
					prims::store(out_chunks + g_idx, val, reused);
				}
			}
			return;
		}

		// Stage full 128x128 BF16 output tile into bank-conflict-free SMEM for coalesced 128-bit stores.
#pragma unroll
		for (int nb = 0; nb < warp_n_blocks; ++nb) {
			uint32_t const n_col0 = (n_warp * 2U + static_cast<uint32_t>(nb)) * 16U + row_g;
			uint32_t const n_col1 = n_col0 + 8U;
#pragma unroll
			for (int mb = 0; mb < warp_m_blocks; ++mb) {
				uint32_t const m_off = m_warp * 64U + static_cast<uint32_t>(mb) * 8U + col_t;
				layout.epilogue_plain[m_off][n_col0] = prims::round_to_bf16(acc[nb][mb].reg[0]);
				layout.epilogue_plain[m_off + 1U][n_col0] = prims::round_to_bf16(acc[nb][mb].reg[1]);
				layout.epilogue_plain[m_off][n_col1] = prims::round_to_bf16(acc[nb][mb].reg[2]);
				layout.epilogue_plain[m_off + 1U][n_col1] = prims::round_to_bf16(acc[nb][mb].reg[3]);
			}
		}
		ConsumerBarrier::sync();

		constexpr uint32_t tile_chunks = static_cast<uint32_t>((MTile * NTile * 2) / 16);
		constexpr uint32_t chunks_per_tile_row = static_cast<uint32_t>((NTile * 2) / 16);

		if constexpr (Epilogue == EpilogueKind::ResidualAddPovPush) {
			constexpr unsigned pov_tile_bytes = static_cast<unsigned>(MTile * NTile * 2);
			uint64_t const tile_chunk_base = static_cast<uint64_t>(tile_id) * tile_chunks;
			prims::nvlink::PeerTilePush<pov_tile_bytes> const pusher = {
			    .local_tile = params.local_pov_partial + tile_chunk_base,
			    .peer_tile = params.peer_pov_rx + tile_chunk_base,
			    .peer_flag = params.peer_pov_flags + tile_id,
			};
			for (uint32_t idx = c_tid; idx < tile_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
				uint32_t const local_m = idx / chunks_per_tile_row;
				uint32_t const local_c = idx % chunks_per_tile_row;
				prims::SharedAddress const src_addr = prims::shared_address(&layout.epilogue_plain[local_m][local_c * 8U]);
				prims::Chunk const val = prims::load_shared(src_addr);
				pusher.store_chunk(idx, val, reused);
			}
			ConsumerBarrier::sync();
			if (c_tid == 0U) {
				pusher.publish(params.pov_generation);
			}
		} else if constexpr (Epilogue == EpilogueKind::ResidualAdd) {
			/* SAFETY: residual and output rows are 16-byte aligned (every projection N is a multiple of 256 bytes). */
			auto const* const res_src = reinterpret_cast<prims::Chunk const*>(detail::residual_in(params));
			auto* const res_dst = reinterpret_cast<prims::Chunk*>(detail::residual_out(params));
			auto* const out_chunks = reinterpret_cast<prims::Chunk*>(params.output);
			for (uint32_t idx = c_tid; idx < tile_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
				uint32_t const local_m = idx / chunks_per_tile_row;
				uint32_t const local_c = idx % chunks_per_tile_row;
				uint32_t const global_m = m_base + local_m;
				if (global_m < m_end) {
					prims::SharedAddress const src_addr = prims::shared_address(&layout.epilogue_plain[local_m][local_c * 8U]);
					prims::Chunk const val = prims::load_shared(src_addr);
					uint64_t const g_idx = static_cast<uint64_t>(global_m) * sched.out_row_chunks + (n_base / 8U) + local_c;
					prims::Chunk const summed = detail::add_bf16_chunks(val, prims::load(res_src + g_idx, reused));
					prims::store(res_dst + g_idx, summed, reused);
					if (out_chunks != nullptr && out_chunks != res_dst) {
						prims::store(out_chunks + g_idx, summed, reused);
					}
				}
			}
		} else {
			/* SAFETY: output rows are 16-byte aligned (every projection N is a multiple of 256 bytes). */
			auto* const out_chunks = reinterpret_cast<prims::Chunk*>(params.output);
			for (uint32_t idx = c_tid; idx < tile_chunks; idx += static_cast<uint32_t>(Consumers::threads)) {
				uint32_t const local_m = idx / chunks_per_tile_row;
				uint32_t const local_c = idx % chunks_per_tile_row;
				uint32_t const global_m = m_base + local_m;
				if (global_m < m_end) {
					prims::SharedAddress const src_addr = prims::shared_address(&layout.epilogue_plain[local_m][local_c * 8U]);
					prims::Chunk const val = prims::load_shared(src_addr);
					uint64_t const g_idx = static_cast<uint64_t>(global_m) * sched.out_row_chunks + (n_base / 8U) + local_c;
					prims::store(out_chunks + g_idx, val, reused);
				}
			}
		}
	}

	/** Executes all tiles for compile-time projection `sched` and epilogue, with automatic 2-part POV overlap. */
	template<EpilogueKind Epilogue>
	__attribute__((device, always_inline)) static void run_projection(PrefillParams const& params, detail::OpSchedule const& sched) {
		detail::check_invariant(params.chunk_tokens > 0U && params.chunk_tokens <= static_cast<uint32_t>(default_max_chunk_tokens));
		auto& layout = prims::shared_layout<budget, SharedLayout>();
		Ring const ring = Ring::at(layout.barriers);

		uint32_t const n_tiles = sched.n_tiles;
		uint32_t const total_m = params.chunk_tokens;
		uint32_t const cta = prims::block();
		uint32_t const n_ctas = detail::grid_blocks();
		uint32_t const warp = prims::warp_in_block();

		// Essential branch: 2-part pipelined NVLink4 overlap engages for TP2 chunks >= pov_min_tokens (1,024).
		if constexpr (Epilogue == EpilogueKind::ResidualAddPovPush) {
			if (params.mode == PrefillMode::Tp2PipelinedPov && params.pov_half == PovHalf::FullChunk &&
			    total_m >= static_cast<uint32_t>(pov_min_tokens)) {
				uint32_t const half_a_m_tiles = ((total_m / 2U) + static_cast<uint32_t>(MTile) - 1U) / static_cast<uint32_t>(MTile);
				uint32_t const half_a_end = half_a_m_tiles * static_cast<uint32_t>(MTile);
				uint32_t const total_m_tiles = (total_m + static_cast<uint32_t>(MTile) - 1U) / static_cast<uint32_t>(MTile);
				uint32_t const half_a_tiles = half_a_m_tiles * n_tiles;
				uint32_t const total_tiles = total_m_tiles * n_tiles;
				uint32_t const half_b_tiles = total_tiles - half_a_tiles;

				// Unified tile loop: Phase 1 (t < half_a_tiles) computes & pushes Half A; Phase 2 (t >= half_a_tiles)
				// computes & pushes Half B (100% overlapping Half A's NVLink4 transit) and immediately reduces arrived Half A.
				for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
					if (prims::thread_in_block() == 0U) {
						ring.init();
					}
					prims::sync_block();
					uint32_t const mt = t / n_tiles;
					uint32_t const nt = t % n_tiles;
					uint32_t const m_stop = t < half_a_tiles ? half_a_end : total_m;
					run_tile<EpilogueKind::ResidualAddPovPush>(params, sched, layout, ring, mt * static_cast<uint32_t>(MTile), m_stop, nt, t);
					if (t >= half_a_tiles && Consumers::holds(warp)) {
						uint32_t const b_idx = t - half_a_tiles;
						if (b_idx < half_a_tiles) {
							uint32_t const a_mt = b_idx / n_tiles;
							uint32_t const a_nt = b_idx % n_tiles;
							uint32_t const c_tid = Consumers::rank(warp) * 32U + prims::lane();
							detail::reduce_pov_tile<MTile, NTile>(params, sched, b_idx, a_mt * static_cast<uint32_t>(MTile), half_a_end,
							                                      a_nt * static_cast<uint32_t>(NTile), c_tid,
							                                      static_cast<uint32_t>(Consumers::threads));
						}
					}
					prims::sync_block();
				}

				// Reduce any remaining Half A tiles (if half_a_tiles > half_b_tiles) and stagger L2 prefetch during Half B transit.
				if (Consumers::holds(warp)) {
					uint32_t const c_tid = Consumers::rank(warp) * 32U + prims::lane();
					for (uint32_t a_idx = half_b_tiles + cta; a_idx < half_a_tiles; a_idx += n_ctas) {
						uint32_t const a_mt = a_idx / n_tiles;
						uint32_t const a_nt = a_idx % n_tiles;
						detail::reduce_pov_tile<MTile, NTile>(params, sched, a_idx, a_mt * static_cast<uint32_t>(MTile), half_a_end,
						                                      a_nt * static_cast<uint32_t>(NTile), c_tid,
						                                      static_cast<uint32_t>(Consumers::threads));
					}
				} else if (params.next_weights_prefetch != nullptr && prims::thread_in_block() == 0U && cta < 16U) {
					prims::nvlink::staggered_l2_prefetch(
					    static_cast<unsigned char const*>(params.next_weights_prefetch) + static_cast<uint64_t>(cta) * 4096U, 4096U);
				}

				// Phase 3: reduce arrived Half B tiles into the ping-pong BF16 residual stream.
				if (Consumers::holds(warp)) {
					uint32_t const c_tid = Consumers::rank(warp) * 32U + prims::lane();
					for (uint32_t b_idx = cta; b_idx < half_b_tiles; b_idx += n_ctas) {
						uint32_t const tile_id = half_a_tiles + b_idx;
						uint32_t const b_mt = tile_id / n_tiles;
						uint32_t const b_nt = tile_id % n_tiles;
						detail::reduce_pov_tile<MTile, NTile>(params, sched, tile_id, b_mt * static_cast<uint32_t>(MTile), total_m,
						                                      b_nt * static_cast<uint32_t>(NTile), c_tid,
						                                      static_cast<uint32_t>(Consumers::threads));
					}
				}
				return;
			}
		}

		// Standard full-chunk or explicit HalfA / HalfB dispatch.
		uint32_t m_start = 0U;
		uint32_t m_stop = total_m;
		if (params.pov_half == PovHalf::HalfA) {
			uint32_t const half_tiles = ((total_m / 2U) + static_cast<uint32_t>(MTile) - 1U) / static_cast<uint32_t>(MTile);
			m_stop = half_tiles * static_cast<uint32_t>(MTile);
			if (m_stop > total_m) {
				m_stop = total_m;
			}
		} else if (params.pov_half == PovHalf::HalfB) {
			uint32_t const half_tiles = ((total_m / 2U) + static_cast<uint32_t>(MTile) - 1U) / static_cast<uint32_t>(MTile);
			m_start = half_tiles * static_cast<uint32_t>(MTile);
			if (m_start > total_m) {
				m_start = total_m;
			}
		}

		uint32_t const m_span = m_stop - m_start;
		uint32_t const m_tiles = (m_span + static_cast<uint32_t>(MTile) - 1U) / static_cast<uint32_t>(MTile);
		uint32_t const total_tiles = m_tiles * n_tiles;
		uint32_t const base_tile_id = (m_start / static_cast<uint32_t>(MTile)) * n_tiles;

		for (uint32_t t = cta; t < total_tiles; t += n_ctas) {
			if (prims::thread_in_block() == 0U) {
				ring.init();
			}
			prims::sync_block();
			uint32_t const mt = t / n_tiles;
			uint32_t const nt = t % n_tiles;
			run_tile<Epilogue>(params, sched, layout, ring, m_start + mt * static_cast<uint32_t>(MTile), m_stop, nt, base_tile_id + t);
			prims::sync_block();
		}
	}

	/** Dispatches routed-expert GEMMs (`ExpertGateUp`, `ExpertDown`) for Tier A NVFP4 and Tier B FP8. */
	__attribute__((device, always_inline)) static void run_routed_expert(PrefillParams const& params) {
		detail::check_invariant(params.gemm_op == GemmOp::ExpertGateUp || params.gemm_op == GemmOp::ExpertDown);
		detail::OpSchedule const sched = detail::schedule_for_op<NTile, KTile, weight_chunks_per_stage>(params.gemm_op);
		switch (params.epilogue) {
		case EpilogueKind::Plain:
			run_projection<EpilogueKind::Plain>(params, sched);
			return;
		case EpilogueKind::SiluMul:
			detail::check_invariant(params.gemm_op == GemmOp::ExpertGateUp);
			run_projection<EpilogueKind::SiluMul>(params, sched);
			return;
		case EpilogueKind::ResidualAdd:
			detail::check_invariant(params.gemm_op == GemmOp::ExpertDown);
			run_projection<EpilogueKind::ResidualAdd>(params, sched);
			return;
		case EpilogueKind::ResidualAddPovPush:
			detail::check_invariant(params.gemm_op == GemmOp::ExpertDown);
			run_projection<EpilogueKind::ResidualAddPovPush>(params, sched);
			return;
		}
	}

	/** Dispatches dense Qwen4-35B-A3B projections (`GdnQkv`, `QsaQGate`, `AttnOut`, `GdnZ`, `QsaKv`, `Shared*`, `Hc*`, `Router`). */
	__attribute__((device, always_inline)) static void run_dense(PrefillParams const& params) {
		detail::OpSchedule const sched = detail::schedule_for_op<NTile, KTile, weight_chunks_per_stage>(params.gemm_op);
		switch (params.epilogue) {
		case EpilogueKind::Plain:
			run_projection<EpilogueKind::Plain>(params, sched);
			return;
		case EpilogueKind::SiluMul:
			detail::check_invariant(params.gemm_op == GemmOp::SharedGateUp || params.gemm_op == GemmOp::ExpertGateUp);
			run_projection<EpilogueKind::SiluMul>(params, sched);
			return;
		case EpilogueKind::ResidualAdd:
			detail::check_invariant(params.gemm_op == GemmOp::AttnOut || params.gemm_op == GemmOp::SharedDown ||
			                        params.gemm_op == GemmOp::ExpertDown);
			run_projection<EpilogueKind::ResidualAdd>(params, sched);
			return;
		case EpilogueKind::ResidualAddPovPush:
			detail::check_invariant(params.gemm_op == GemmOp::AttnOut || params.gemm_op == GemmOp::SharedDown ||
			                        params.gemm_op == GemmOp::ExpertDown);
			run_projection<EpilogueKind::ResidualAddPovPush>(params, sched);
			return;
		}
	}
};

// Budget for D3 alternating-chunk state handoff (pure streaming NVLink4 128-bit copy + per-CTA system epoch release).
inline constexpr prims::Budget d3_handoff_budget = {
    .threads = 256,
    .registers_per_thread = 48,
    .shared_bytes = 0,
    .blocks_per_sm = 2,
};

static_assert(prims::fits(d3_handoff_budget), "D3 handoff budget must fit sm_86");

/**
 * Compact state-only NVLink4 push/pull for D3 alternating-chunk prefill (`>= 8K` cold prompts, zero TP all-reduces):
 * transfers the 30-layer FP32 GDN recurrent state, GDN conv1d + PLE dilated conv1d ring, and the chunk's QSA KV +
 * compressed Indexer K across all active CTAs with per-CTA system-scope 64-bit epoch flags (zero atomics).
 */
__attribute__((device, always_inline)) inline void run_d3_handoff(D3HandoffParams const& params) {
	uint32_t const cta = prims::block();
	uint32_t const n_ctas = detail::grid_blocks();
	uint32_t const tid = prims::thread_in_block();
	uint64_t const global_tid = static_cast<uint64_t>(cta) * static_cast<uint64_t>(d3_handoff_budget.threads) + tid;
	uint64_t const global_stride = static_cast<uint64_t>(n_ctas) * static_cast<uint64_t>(d3_handoff_budget.threads);

	uint64_t const kv_bytes_per_tok = params.kv_format == model::KvFormat::Bf16 ? d3_state_layout.kv_and_idx_bytes_per_token_bf16
	                                                                            : d3_state_layout.kv_and_idx_bytes_per_token_fp8;
	uint64_t const kv_chunks = (static_cast<uint64_t>(params.chunk_tokens) * kv_bytes_per_tok) / sizeof(prims::Chunk);

	auto const once = prims::policy<prims::Eviction::First>();
	auto const reused = prims::policy<prims::Eviction::Last>();

	if (params.phase == D3Phase::PushToPeer || params.phase == D3Phase::ExchangeBoth) {
		prims::PeerOutbox const gdn_out = {.slots = params.peer_gdn_state_dst, .flag = {.flag = params.peer_epoch_flags + cta}};
		for (uint64_t idx = global_tid; idx < d3_state_layout.gdn_state_chunks; idx += global_stride) {
			gdn_out.push(static_cast<unsigned>(idx), prims::load(params.local_gdn_state_src + idx, once));
		}

		prims::PeerOutbox const conv_out = {.slots = params.peer_conv_ple_dst, .flag = {.flag = params.peer_epoch_flags + cta}};
		for (uint64_t idx = global_tid; idx < d3_state_layout.conv_and_ple_chunks; idx += global_stride) {
			conv_out.push(static_cast<unsigned>(idx), prims::load(params.local_conv_ple_src + idx, once));
		}

		if (kv_chunks > 0U && params.local_kv_chunk_src != nullptr && params.peer_kv_chunk_dst != nullptr) {
			prims::PeerOutbox const kv_out = {.slots = params.peer_kv_chunk_dst, .flag = {.flag = params.peer_epoch_flags + cta}};
			for (uint64_t idx = global_tid; idx < kv_chunks; idx += global_stride) {
				kv_out.push(static_cast<unsigned>(idx), prims::load(params.local_kv_chunk_src + idx, once));
			}
		}

		prims::sync_block();
		if (tid == 0U) {
			prims::EpochWriter<prims::Scope::System>{.flag = params.peer_epoch_flags + cta}.publish(params.handoff_epoch);
		}
	}

	if (params.phase == D3Phase::PullFromPeer || params.phase == D3Phase::ExchangeBoth) {
		if (tid == 0U) {
			prims::EpochReader<prims::Scope::System>{.flag = params.local_epoch_flags + cta}.await(params.handoff_epoch,
			                                                                                       prims::remote_backoff);
		}
		prims::sync_block();

		if (params.local_gdn_state_inbox != nullptr && params.local_gdn_state_dst != nullptr &&
		    params.local_gdn_state_inbox != params.local_gdn_state_dst) {
			for (uint64_t idx = global_tid; idx < d3_state_layout.gdn_state_chunks; idx += global_stride) {
				prims::store(params.local_gdn_state_dst + idx, prims::load(params.local_gdn_state_inbox + idx, once), reused);
			}
		}

		if (params.local_conv_ple_inbox != nullptr && params.local_conv_ple_dst != nullptr &&
		    params.local_conv_ple_inbox != params.local_conv_ple_dst) {
			for (uint64_t idx = global_tid; idx < d3_state_layout.conv_and_ple_chunks; idx += global_stride) {
				prims::store(params.local_conv_ple_dst + idx, prims::load(params.local_conv_ple_inbox + idx, once), reused);
			}
		}

		if (kv_chunks > 0U && params.local_kv_chunk_inbox != nullptr && params.local_kv_chunk_dst != nullptr &&
		    params.local_kv_chunk_inbox != params.local_kv_chunk_dst) {
			for (uint64_t idx = global_tid; idx < kv_chunks; idx += global_stride) {
				prims::store(params.local_kv_chunk_dst + idx, prims::load(params.local_kv_chunk_inbox + idx, once), reused);
			}
		}
	}
}

}
