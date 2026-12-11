// SPDX-License-Identifier: AGPL-3.0-only
//
// Device-only sm_86 PTX 9.3 instantiation check for every Qwen4 primitive: WeightTileDecoder<D> across NvFp4Tile,
// Fp8E4m3Tile, Int8PerChanTile and Bf16Tile, standalone E2M1/E4M3/INT8 register decoders and FP8 KV encoder, hardware
// SFU fast math (`ex2.approx.ftz.f32`, `rsqrt.approx.f32`, `rcp.approx.f32`, `lg2.approx.ftz.f32`), FP32/FP64
// interleaved mRoPE, and the NVLinkOneSided sentinel protocol.
#include "prims/budget.h"
#include "prims/fp8_e4m3.h"
#include "prims/int8_tile.h"
#include "prims/mma.h"
#include "prims/nvfp4.h"
#include "prims/nvlink.h"
#include "prims/rope.h"
#include "prims/sfu.h"
#include "prims/thread.h"
#include "prims/tile_decode.h"

namespace prims = engine::device::prims;

namespace {

inline constexpr prims::Budget qwen4_tiles_budget = {
    .threads = 128,
    .registers_per_thread = 64,
    .shared_bytes = 0,
    .blocks_per_sm = 2,
};
static_assert(prims::fits(qwen4_tiles_budget), "qwen4 tile check budget must fit sm_86");

inline constexpr prims::Budget qwen4_nvlink_rope_budget = {
    .threads = 64,
    .registers_per_thread = 64,
    .shared_bytes = 0,
    .blocks_per_sm = 2,
};
static_assert(prims::fits(qwen4_nvlink_rope_budget), "qwen4 nvlink/rope check budget must fit sm_86");

inline constexpr prims::Budget qwen4_sfu_budget = {
    .threads = 64,
    .registers_per_thread = 32,
    .shared_bytes = 0,
    .blocks_per_sm = 2,
};
static_assert(prims::fits(qwen4_sfu_budget), "qwen4 sfu check budget must fit sm_86");

/** Generic MMA micro-step parameterized solely on the structural WeightTileDecoder<D> concept. */
template<prims::WeightTileDecoder Decoder>
[[nodiscard]] __attribute__((device)) auto run_tile_mma(prims::Chunk weight_chunk, prims::BFragment const& b,
                                                        typename Decoder::StepScale const& step_scale,
                                                        typename Decoder::EpilogueScale const& epilogue_scale) -> prims::Accumulator {
	typename Decoder::Decoded const decoded = Decoder::decode(weight_chunk);
	prims::Accumulator acc = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
	for (int s = 0; s < Decoder::k_steps_per_chunk; ++s) {
		prims::AFragment const a = Decoder::apply_step_scale(decoded.step[s], step_scale);
		prims::mma(acc, a, b);
	}
	return Decoder::apply_epilogue(acc, epilogue_scale);
}

}

struct Qwen4TileCheckParams {
	prims::Chunk const* weights;
	prims::BFragment const* activations;
	float* out;
	unsigned* kv_fp8_out;
	unsigned packed_e2m1;
	unsigned packed_e4m3;
	unsigned packed_int8;
	prims::E4m3 group_scale_top;
	prims::E4m3 group_scale_bottom;
	float scale_2;
	float block_scale;
	float chan_scale_top;
	float chan_scale_bottom;
};

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_prims_check_qwen4_tiles = qwen4_tiles_budget;

extern "C" __attribute__((global, launch_bounds(qwen4_tiles_budget.threads, qwen4_tiles_budget.blocks_per_sm))) void
prims_check_qwen4_tiles(Qwen4TileCheckParams params) {
	unsigned const tid = prims::thread_in_block();
	auto const once = prims::policy<prims::Eviction::First>();
	prims::Chunk const w = prims::load_constant(params.weights + tid, once);
	prims::BFragment const b = params.activations[prims::lane()];

	prims::Accumulator const acc_nvfp4 = run_tile_mma<prims::NvFp4Tile>(
	    w, b, {.row_top = params.group_scale_top, .row_bottom = params.group_scale_bottom}, {.scale_2 = params.scale_2});
	prims::Accumulator const acc_fp8 = run_tile_mma<prims::Fp8E4m3Tile>(w, b, {}, {.block_scale = params.block_scale});
	prims::Accumulator const acc_int8 =
	    run_tile_mma<prims::Int8PerChanTile>(w, b, {}, {.row_top = params.chan_scale_top, .row_bottom = params.chan_scale_bottom});
	prims::Accumulator const acc_bf16 = run_tile_mma<prims::Bf16Tile>(w, b, {}, {});

	prims::Bf16x2x4 const e2m1_vals = prims::decode_e2m1_x8(params.packed_e2m1 ^ tid);
	prims::E4m3DecodedPairs const e4m3_vals = prims::decode_e4m3_x4(params.packed_e4m3 ^ tid);
	prims::Int8DecodedPairs const int8_vals = prims::decode_int8_x4(params.packed_int8 ^ tid);

	unsigned const kv_packed = prims::pack_e4m3_x4(e2m1_vals.pair[0], e4m3_vals.lo);
	unsigned const kv_packed_f32 = prims::pack_e4m3_x4(acc_nvfp4.reg[0] + acc_fp8.reg[0], acc_int8.reg[0] + acc_bf16.reg[0],
	                                                   prims::widen_first(int8_vals.lo), prims::widen_second(e2m1_vals.pair[3]));
	params.kv_fp8_out[tid] = kv_packed ^ kv_packed_f32;
	params.out[tid] = acc_nvfp4.reg[0] + acc_fp8.reg[1] + acc_int8.reg[2] + acc_bf16.reg[3] + prims::widen_first(e4m3_vals.hi) +
	                  prims::widen_second(int8_vals.hi);
}

struct Qwen4NvlinkRopeParams {
	prims::Chunk const* src_tile;
	prims::Chunk* local_tile;
	prims::Chunk* peer_tile;
	unsigned* peer_flag;
	unsigned const* local_flag;
	void const* next_hc_weights;
	float* rope_out;
	unsigned generation;
	unsigned pos_low;
	unsigned pos_high;
};

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_prims_check_qwen4_nvlink_rope = qwen4_nvlink_rope_budget;

extern "C" __attribute__((global, launch_bounds(qwen4_nvlink_rope_budget.threads, qwen4_nvlink_rope_budget.blocks_per_sm))) void
prims_check_qwen4_nvlink_rope(Qwen4NvlinkRopeParams params) {
	unsigned const tid = prims::thread_in_block();
	unsigned const pair = tid % prims::rope::pairs;

	// Instantiate both FP32 (< 262,144) and FP64 (>= 262,144) RoPE plus interleaved mRoPE.
	prims::rope::Rotation const r_lo = prims::rope::rotation(params.pos_low, pair);
	prims::rope::Rotation const r_hi = prims::rope::rotation(params.pos_high, pair);
	prims::rope::Rotation const r_m =
	    prims::rope::rotation(prims::rope::Position3{.t = params.pos_high, .h = params.pos_low, .w = params.pos_low + 1U}, pair);
	prims::rope::RotatedPair const turned = prims::rope::apply_pair(r_lo.cos + r_m.cos, r_hi.sin + r_m.sin, r_hi);
	params.rope_out[tid] = turned.lo + turned.hi;

	// Instantiate PeerTilePush<512>, poll_local_sentinel, and staggered_l2_prefetch.
	if (tid == 0U) {
		prims::nvlink::PeerTilePush<512U> const pusher = {
		    .local_tile = params.local_tile,
		    .peer_tile = params.peer_tile,
		    .peer_flag = params.peer_flag,
		};
		[[maybe_unused]] prims::PeerDrained const drained = pusher.push(params.src_tile, params.generation);
		prims::nvlink::staggered_l2_prefetch(params.next_hc_weights, 512U);
		[[maybe_unused]] prims::PeerArrived const arrived = prims::nvlink::poll_local_sentinel(params.local_flag, params.generation);
	}
}

struct Qwen4SfuCheckParams {
	float const* in;
	float* out;
};

extern "C" __attribute__((device, used)) constexpr prims::Budget engine_budget_prims_check_qwen4_sfu = qwen4_sfu_budget;

extern "C" __attribute__((global, launch_bounds(qwen4_sfu_budget.threads, qwen4_sfu_budget.blocks_per_sm))) void
prims_check_qwen4_sfu(Qwen4SfuCheckParams params) {
	unsigned const tid = prims::thread_in_block();
	float const x = params.in[tid];
	float const y0 = prims::sfu::ex2_approx(x);
	float const y1 = prims::sfu::rsqrt_approx(y0 + 1.0F);
	float const y2 = prims::sfu::rcp_approx(y1 + 1.0F);
	float const y3 = prims::sfu::fast_exp(x);
	float const y4 = prims::sfu::fast_sigmoid(x);
	float const y5 = prims::sfu::fast_silu(x);
	float const y6 = prims::sfu::fast_softplus(x);
	params.out[tid] = y0 + y1 + y2 + y3 + y4 + y5 + y6;
}
