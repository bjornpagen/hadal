// SPDX-License-Identifier: AGPL-3.0-only
//
// 10-layer QSA Sparse Attention organ for persistent megakernel:
// delegates paged KV pool, per-head RMSNorm+RoPE64, Indexer scoring, 4-pass MSB radix top-512, and Split-KV
// ascending merge to `device/qwen4/{paged_kv,norm_rope,radix_top512,moe_ops}.h`.
#pragma once

#include "qwen4/moe_ops.h"
#include "qwen4/norm_rope.h"
#include "qwen4/paged_kv.h"
#include "qwen4/radix_top512.h"
#include "qwen4_mega/layout.h"

namespace engine::device::qwen4_mega::qsa {

static_assert(model::qsa_q_heads_per_card == 8 && model::qsa_kv_heads_per_card == 1 && model::qsa_head_dim == 256 &&
              model::qsa_rope_dim == 64 && model::qsa_output_gate == model::Gate::Sigmoid && model::idx_q_heads == 4 &&
              model::idx_kv_heads == 1 && model::idx_head_dim == 128 && model::idx_compress_ratio == 4 &&
              model::idx_budget_blocks == 512 && model::kv_block_tokens == 64);

using QsaTile16x64 = prims::fragment::XorSwizzle<128, 16>;
using TrunkPool = qwen4::PagedKvPool<model::qsa_layers>;
static_assert(prims::fragment::conflict_free<QsaTile16x64>());

#if defined(__CUDA_ARCH__)

/** Runs one QSA Sparse Attention layer (`qsa_layer in [0..9]`) + inline NVLink4 output tile-push. */
template<prims::WeightTileDecoder DenseDecoder, model::KvFormat KvFmt>
__attribute__((device, always_inline)) inline void run_qsa_layer(MegaExec& exec, MegaParams const& params, unsigned qsa_layer,
                                                                 unsigned nvlink_slot, unsigned nvlink_gen) {
	auto const [once, reused] = qwen4::policies();
	QsaLayerWeights const& w = params.weights->qsa[qsa_layer];
	auto ws = [&] __attribute__((always_inline)) <class T>(model::Count off) -> T* { return ws_ptr<T>(params.workspace, off); };
	auto const* const sub_in = ws.template operator()<prims::Bf16>(mega_workspace.hc_sub_in);
	auto* const q_gate_buf = ws.template operator()<prims::Bf16>(mega_workspace.qsa_q_gate_buf);
	auto* const k_buf = ws.template operator()<prims::Bf16>(mega_workspace.qsa_k_buf);
	auto* const v_buf = ws.template operator()<prims::Bf16>(mega_workspace.qsa_v_buf);
	auto* const idx_qk_buf = ws.template operator()<prims::Bf16>(mega_workspace.qsa_idx_qk_buf);
	auto* const idx_k_raw_ring = ws.template operator()<prims::Bf16>(mega_workspace.qsa_idx_k_raw_ring) + static_cast<model::Count>(qsa_layer) * model::max_verify_rows * model::idx_head_dim;
	auto* const idx_k_staged = ws.template operator()<prims::Bf16>(mega_workspace.qsa_idx_k_staged) + static_cast<model::Count>(qsa_layer) * model::max_verify_rows * model::idx_head_dim;
	auto* const idx_staged_blk = ws.template operator()<unsigned>(mega_workspace.qsa_idx_k_staged_blk) + static_cast<model::Count>(qsa_layer) * model::max_verify_rows;
	auto* const idx_staged_slot = ws.template operator()<unsigned>(mega_workspace.qsa_idx_k_staged_slot) + static_cast<model::Count>(qsa_layer) * model::max_verify_rows;
	auto* const idx_scores = ws.template operator()<unsigned>(mega_workspace.qsa_idx_scores);
	auto* const selected_blocks = ws.template operator()<SelectedBlocks>(mega_workspace.qsa_selected_blocks);
	auto* const split_partials = ws.template operator()<QsaSplitPartial>(mega_workspace.qsa_split_kv);
	auto* const attn_out_buf = ws.template operator()<prims::Bf16>(mega_workspace.qsa_attn_out);

	constexpr unsigned q_gate_tiles = static_cast<unsigned>(2 * model::qsa_q_heads_per_card * model::qsa_head_dim / 64);
	constexpr unsigned kv_tiles = static_cast<unsigned>(model::qsa_kv_heads_per_card * model::qsa_head_dim / 64);
	constexpr unsigned idx_qk_dim = static_cast<unsigned>((model::idx_q_heads + model::idx_kv_heads) * model::idx_head_dim);
	static_assert(q_gate_tiles + 2U * kv_tiles + idx_qk_dim / 64U == persistent_ctas);

	if (exec.cta < q_gate_tiles) {
		warp_specialized_dense_gemm<GemmOutput::Linear, DenseDecoder, static_cast<unsigned>(2 * model::qsa_q_heads_per_card * model::qsa_head_dim),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, w.q_gate_proj, w.q_gate_scales, q_gate_buf,
		                                                                  params.active_rows, exec.cta);
	} else if (exec.cta < q_gate_tiles + 2U * kv_tiles) {
		bool const is_v = exec.cta >= q_gate_tiles + kv_tiles;
		unsigned const tile = (exec.cta - q_gate_tiles) % kv_tiles;
		warp_specialized_dense_gemm<GemmOutput::Linear, DenseDecoder, static_cast<unsigned>(model::qsa_kv_heads_per_card * model::qsa_head_dim),
		                            static_cast<unsigned>(model::hidden)>(exec, sub_in, is_v ? w.v_proj : w.k_proj,
		                                                                  is_v ? w.v_scales : w.k_scales, is_v ? v_buf : k_buf,
		                                                                  params.active_rows, tile);
	} else {
		unsigned const tile = exec.cta - (q_gate_tiles + 2U * kv_tiles);
		warp_specialized_dense_gemm<GemmOutput::Linear, prims::Bf16Tile, idx_qk_dim, static_cast<unsigned>(model::hidden)>(
		    exec, sub_in, w.idx_qk_proj, nullptr, idx_qk_buf, params.active_rows, tile);
	}
	exec.sync_grid(params.workspace);

	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (!row_is_active(params.active_row_mask, row)) { continue; }
		unsigned const slot = params.row_slots[row], pos = params.row_positions[row];
		qwen4::KvAddress const kv_addr = TrunkPool::resolve_address(params.block_tables, slot, pos);

		qwen4::head_rmsnorm_rope_in_place<256U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(
		    q_gate_buf + (static_cast<model::Count>(row) * model::qsa_q_heads_per_card + exec.warp) * (2 * model::qsa_head_dim), w.q_norm, pos, exec.lane);
		if (exec.warp == 0U) {
			model::Count const kv_off = static_cast<model::Count>(row) * model::qsa_head_dim;
			float kv[8], vv[8];
			qwen4::unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(k_buf + kv_off) + exec.lane, reused), kv);
			qwen4::unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(v_buf + kv_off) + exec.lane, reused), vv);
			qwen4::head_rmsnorm_rope_warp<256U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(kv, w.k_norm, pos, exec.lane);
			TrunkPool::store_kv_vector_warp<KvFmt>(params.kv_pool, kv_addr.phys_block, qsa_layer, 0U, kv_addr.in_block, kv, exec.lane);
			TrunkPool::store_kv_vector_warp<KvFmt>(params.kv_pool, kv_addr.phys_block, qsa_layer, 1U, kv_addr.in_block, vv, exec.lane);
		}
		if (exec.warp >= 1U && exec.warp <= static_cast<unsigned>(model::idx_q_heads)) {
			qwen4::head_rmsnorm_rope_in_place<128U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(
			    idx_qk_buf + static_cast<model::Count>(row) * idx_qk_dim + static_cast<model::Count>(exec.warp - 1U) * model::idx_head_dim,
			    w.idx_q_norm, pos, exec.lane);
		}
		if (exec.warp == 5U) {
			model::Count const ik_src = static_cast<model::Count>(row) * idx_qk_dim + static_cast<model::Count>(model::idx_q_heads) * model::idx_head_dim;
			model::Count const ik_dst = static_cast<model::Count>(row) * model::idx_head_dim;
			store_bf16x2_at(idx_k_raw_ring + ik_dst, model::Count{2} * exec.lane, load_bf16x2_at(idx_qk_buf + ik_src, model::Count{2} * exec.lane, reused), reused);
			store_bf16x2_at(idx_k_raw_ring + ik_dst, model::Count{2} * exec.lane + 1, load_bf16x2_at(idx_qk_buf + ik_src, model::Count{2} * exec.lane + 1, reused), reused);
		}
	}
	exec.sync_grid(params.workspace);

	if (exec.cta == 0U && exec.warp == 0U) {
		for (unsigned row = exec.lane; row < params.active_rows; row += 32U) { idx_staged_blk[row] = 0xffffffffU; idx_staged_slot[row] = 0xffffffffU; }
		prims::sync_warp();
		unsigned const slot_mask = qwen4::active_slot_mask(params.active_row_mask, params.row_slots, params.active_rows);
		constexpr unsigned u_ic = static_cast<unsigned>(model::idx_compress_ratio);
		for (unsigned slot = 0U; slot < static_cast<unsigned>(model::slots); ++slot) {
			if (((slot_mask >> slot) & 1U) == 0U) { continue; }
			float tail_reg[model::idx_compress_ratio][4];
#pragma unroll
			for (unsigned t = 0U; t < u_ic; ++t) {
				qwen4::load_bf16_quad(params.idx_k_tail + TrunkPool::idx_k_tail_offset(slot, qsa_layer, t), exec.lane, once, tail_reg[t]);
			}
			for (unsigned row = 0U; row < params.active_rows; ++row) {
				if (!row_is_active(params.active_row_mask, row) || params.row_slots[row] != slot) { continue; }
				unsigned const pos = params.row_positions[row], t_slot = pos % u_ic;
				model::Count const raw_off = static_cast<model::Count>(row) * model::idx_head_dim;
				float r[4];
				qwen4::load_bf16_quad(idx_k_raw_ring + raw_off, exec.lane, reused, r);
#pragma unroll
				for (unsigned t = 0U; t < u_ic; ++t) {
					if (t_slot == t) { tail_reg[t][0] = r[0]; tail_reg[t][1] = r[1]; tail_reg[t][2] = r[2]; tail_reg[t][3] = r[3]; }
				}
				if (t_slot != u_ic - 1U) { continue; }
				unsigned const g_start = pos - (u_ic - 1U);
				float km[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
				for (unsigned t = 0U; t < u_ic; ++t) {
					km[0] += 0.25F * tail_reg[t][0]; km[1] += 0.25F * tail_reg[t][1];
					km[2] += 0.25F * tail_reg[t][2]; km[3] += 0.25F * tail_reg[t][3];
				}
				qwen4::head_rmsnorm_rope_warp<128U, 32U, model::NormScale::OnePlusWeight, qwen4::RopeLayout::ChunkedShuffle>(km, w.idx_k_norm, g_start, exec.lane);
				qwen4::store_bf16_quad(idx_k_staged + raw_off, exec.lane, km, reused);
				if (exec.lane == 0U) { idx_staged_blk[row] = g_start / u_ic; idx_staged_slot[row] = slot; }
			}
		}
	}
	exec.sync_grid(params.workspace);

	{
		struct IdxScoreShared { float q_idx[model::idx_q_heads][model::idx_head_dim]; };
		auto& sh = arena_as<IdxScoreShared>(*exec.smem);
		for (unsigned row = 0U; row < params.active_rows; ++row) {
			if (!row_is_active(params.active_row_mask, row)) { continue; }
			unsigned const slot = params.row_slots[row], total_blocks = params.row_positions[row] / static_cast<unsigned>(model::idx_compress_ratio);
			if (total_blocks <= SelectedBlocks::capacity) { continue; }
			unsigned first_batch_blk = total_blocks;
			for (unsigned r = 0U; r < row; ++r) {
				if (idx_staged_slot[r] == slot && idx_staged_blk[r] < first_batch_blk) { first_batch_blk = idx_staged_blk[r]; }
			}
			model::Count const iq_row = static_cast<model::Count>(row) * idx_qk_dim;
			for (unsigned idx = exec.tid; idx < static_cast<unsigned>(model::idx_q_heads * model::idx_head_dim / 2); idx += static_cast<unsigned>(mega_threads)) {
				prims::Bf16x2 const qp = load_bf16x2_at(idx_qk_buf + iq_row, idx, reused);
				unsigned const h = (2U * idx) / static_cast<unsigned>(model::idx_head_dim), d = (2U * idx) % static_cast<unsigned>(model::idx_head_dim);
				sh.q_idx[h][d] = prims::widen_first(qp);
				sh.q_idx[h][d + 1U] = prims::widen_second(qp);
			}
			exec.sync_cta();

			unsigned* const row_scores = idx_scores + static_cast<model::Count>(row) * qsa_max_compressed_blocks;
			for (unsigned g = exec.cta * 8U + exec.warp; g < total_blocks; g += static_cast<unsigned>(persistent_ctas) * 8U) {
				prims::Bf16 const* k_vec_ptr = nullptr;
				if (g >= first_batch_blk) {
					for (unsigned r = 0U; r < row; ++r) {
						if (idx_staged_slot[r] == slot && idx_staged_blk[r] == g) { k_vec_ptr = idx_k_staged + static_cast<model::Count>(r) * model::idx_head_dim; break; }
					}
				}
				if (k_vec_ptr == nullptr) {
					qwen4::KvAddress const addr = TrunkPool::resolve_address(params.block_tables, slot, g * static_cast<unsigned>(model::idx_compress_ratio));
					k_vec_ptr = params.idx_k_pool + TrunkPool::idx_k_elem_offset(addr.phys_block, qsa_layer, addr.in_block / static_cast<unsigned>(model::idx_compress_ratio));
				}
				unsigned const score_bits = qwen4::score_indexer_block_warp(sh.q_idx, k_vec_ptr, exec.lane);
				if (exec.lane == 0U) { prims::store_word(row_scores + g, score_bits, once); }
			}
			exec.sync_cta();
		}
	}
	exec.sync_grid(params.workspace);

	for (unsigned row = exec.cta; row < params.active_rows; row += static_cast<unsigned>(persistent_ctas)) {
		if (!row_is_active(params.active_row_mask, row)) { continue; }
		AscendingBlockWriter writer{selected_blocks[row]};
		unsigned const emitted = qwen4::select_top512_radix(
		    arena_as<qwen4::RadixTop512Shared>(*exec.smem), idx_scores + static_cast<model::Count>(row) * qsa_max_compressed_blocks,
		    params.row_positions[row] / static_cast<unsigned>(model::idx_compress_ratio), exec.tid, exec.warp, exec.lane, exec,
		    [&] __attribute__((always_inline)) (unsigned out_idx, unsigned blk_id) { writer.write_verified_ascending(out_idx, blk_id); });
		if (exec.tid == 0U) { writer.finish(emitted); }
		exec.sync_cta();
	}
	exec.sync_grid(params.workspace);

	{
		struct FlashDecodeShared {
			alignas(128) unsigned char q_tile[4][QsaTile16x64::bytes], k_tile[4][QsaTile16x64::bytes], v_tile[4][QsaTile16x64::bytes];
			alignas(128) unsigned char p_tile[QsaTile16x64::bytes];
			float s_logits[8][16], m_state[8], l_state[8], alpha[8];
			unsigned token_pos[16];
		};
		auto& sh = arena_as<FlashDecodeShared>(*exec.smem);
		constexpr float qk_scale_log2 = 0.0625F * prims::sfu::log2_e;
		unsigned const total_splits = params.active_rows * static_cast<unsigned>(qsa_kv_splits);

		for (unsigned work = exec.cta; work < total_splits; work += static_cast<unsigned>(persistent_ctas)) {
			unsigned const row = work / static_cast<unsigned>(qsa_kv_splits), split = work % static_cast<unsigned>(qsa_kv_splits);
			if (!row_is_active(params.active_row_mask, row)) { continue; }
			unsigned const slot = params.row_slots[row], pos = params.row_positions[row];
			SelectedBlocks const& sel = selected_blocks[row];
			unsigned const completed_tokens = sel.size() * static_cast<unsigned>(model::idx_compress_ratio);
			unsigned const tail_base = (pos / static_cast<unsigned>(model::idx_compress_ratio)) * static_cast<unsigned>(model::idx_compress_ratio);
			unsigned const total_sel_tokens = completed_tokens + (pos - tail_base + 1U);
			unsigned const split_chunk = (total_sel_tokens + static_cast<unsigned>(qsa_kv_splits) - 1U) / static_cast<unsigned>(qsa_kv_splits);
			unsigned const tok_begin = split * split_chunk, tok_end = tok_begin + split_chunk < total_sel_tokens ? tok_begin + split_chunk : total_sel_tokens;

			if (exec.tid < static_cast<unsigned>(model::qsa_q_heads_per_card)) { sh.m_state[exec.tid] = -__builtin_inff(); sh.l_state[exec.tid] = 0.0F; }
			prims::Accumulator o_reg[4];
			qwen4::zero_accs(o_reg);
			model::Count const q_row_base = static_cast<model::Count>(row) * (2 * model::qsa_q_heads_per_card * model::qsa_head_dim);
			for (unsigned idx = exec.tid; idx < 4U * 16U * 8U; idx += static_cast<unsigned>(mega_threads)) {
				unsigned const slice = idx / (16U * 8U), r_loc = (idx % (16U * 8U)) / 8U, c_chunk = idx % 8U;
				prims::Chunk val = {.word = {0U, 0U, 0U, 0U}};
				if (r_loc < static_cast<unsigned>(model::qsa_q_heads_per_card)) {
					val = prims::load(aligned_ptr<prims::Chunk>(q_gate_buf + q_row_base + static_cast<model::Count>(r_loc) * (2 * model::qsa_head_dim)) + model::Count{8} * slice + c_chunk, reused);
				}
				prims::store_shared(prims::shared_address(sh.q_tile[slice] + QsaTile16x64::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk))), val);
			}
			exec.sync_cta();

			for (unsigned t0 = tok_begin; t0 < tok_end; t0 += 16U) {
				unsigned const tile_len = t0 + 16U <= tok_end ? 16U : (tok_end - t0);
				if (exec.tid < 16U) {
					unsigned const sel_idx = t0 + exec.tid;
					sh.token_pos[exec.tid] = exec.tid >= tile_len ? 0U
					                                              : (sel_idx < completed_tokens
					                                                     ? sel[sel_idx / static_cast<unsigned>(model::idx_compress_ratio)] * static_cast<unsigned>(model::idx_compress_ratio) + (sel_idx % static_cast<unsigned>(model::idx_compress_ratio))
					                                                     : tail_base + (sel_idx - completed_tokens));
				}
				exec.sync_cta();
				for (unsigned idx = exec.tid; idx < 4U * 16U * 8U; idx += static_cast<unsigned>(mega_threads)) {
					unsigned const slice = idx / (16U * 8U), r_loc = (idx % (16U * 8U)) / 8U, c_chunk = idx % 8U;
					if (r_loc < tile_len) {
						qwen4::KvAddress const addr = TrunkPool::resolve_address(params.block_tables, slot, sh.token_pos[r_loc]);
						TrunkPool::load_kv_slice_to_swizzled_smem<KvFmt, QsaTile16x64>(params.kv_pool, addr.phys_block, qsa_layer, 0U, addr.in_block, slice, sh.k_tile[slice], r_loc, c_chunk);
						TrunkPool::load_kv_slice_to_swizzled_smem<KvFmt, QsaTile16x64>(params.kv_pool, addr.phys_block, qsa_layer, 1U, addr.in_block, slice, sh.v_tile[slice], r_loc, c_chunk);
					} else {
						prims::Chunk const zero = {.word = {0U, 0U, 0U, 0U}};
						int const swiz_off = QsaTile16x64::offset(static_cast<int>(r_loc), static_cast<int>(c_chunk));
						prims::store_shared(prims::shared_address(sh.k_tile[slice] + swiz_off), zero);
						prims::store_shared(prims::shared_address(sh.v_tile[slice] + swiz_off), zero);
					}
				}
				exec.sync_cta();

				if (exec.warp == 0U) {
					prims::Accumulator s0 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}}, s1 = {.reg = {0.0F, 0.0F, 0.0F, 0.0F}};
#pragma unroll
					for (unsigned slice = 0U; slice < 4U; ++slice) {
#pragma unroll
						for (int ks = 0; ks < 4; ++ks) {
							prims::AFragment const af = prims::ldmatrix_a<QsaTile16x64, prims::fragment::Transpose::Plain>(prims::shared_address(sh.q_tile[slice]), 0, ks * 16, exec.lane);
							prims::Matrices4 const kb = prims::ldmatrix_b2<QsaTile16x64, prims::fragment::Transpose::Plain>(prims::shared_address(sh.k_tile[slice]), 0, ks * 16, exec.lane);
							prims::mma(s0, af, {.reg = {kb.reg[0], kb.reg[1]}});
							prims::mma(s1, af, {.reg = {kb.reg[2], kb.reg[3]}});
						}
					}
					unsigned const g = exec.lane / 4U, t = exec.lane % 4U;
					sh.s_logits[g][2U * t] = (2U * t) < tile_len ? s0.reg[0] * qk_scale_log2 : -__builtin_inff();
					sh.s_logits[g][2U * t + 1U] = (2U * t + 1U) < tile_len ? s0.reg[1] * qk_scale_log2 : -__builtin_inff();
					sh.s_logits[g][8U + 2U * t] = (8U + 2U * t) < tile_len ? s1.reg[0] * qk_scale_log2 : -__builtin_inff();
					sh.s_logits[g][8U + 2U * t + 1U] = (8U + 2U * t + 1U) < tile_len ? s1.reg[1] * qk_scale_log2 : -__builtin_inff();
				}
				exec.sync_cta();

				{
					unsigned const qh = exec.warp;
					float const s_val = exec.lane < 16U ? sh.s_logits[qh][exec.lane] : -__builtin_inff();
					float const m_old = sh.m_state[qh], m_new = __builtin_fmaxf(m_old, prims::warp_max(s_val));
					float const alpha = m_old == -__builtin_inff() ? 0.0F : prims::sfu::ex2_approx(m_old - m_new);
					float const p_val = exec.lane < tile_len ? prims::sfu::ex2_approx(s_val - m_new) : 0.0F;
					float const tile_sum = prims::warp_sum(p_val);
					if (exec.lane == 0U) { sh.alpha[qh] = alpha; sh.m_state[qh] = m_new; sh.l_state[qh] = __builtin_fmaf(sh.l_state[qh], alpha, tile_sum); }
					unsigned const p_odd = prims::exchange(__builtin_bit_cast(unsigned, p_val), 1U);
					if (exec.lane < 16U && (exec.lane & 1U) == 0U) {
						sh.s_logits[qh][exec.lane / 2U] = __builtin_bit_cast(float, prims::pack_bf16x2(p_val, __builtin_bit_cast(float, p_odd)).bits);
					}
					prims::sync_warp();
					if (exec.lane < 2U) {
						prims::Chunk p_chunk{};
#pragma unroll
						for (unsigned wi = 0U; wi < 4U; ++wi) { p_chunk.word[wi] = __builtin_bit_cast(unsigned, sh.s_logits[qh][exec.lane * 4U + wi]); }
						prims::store_shared(prims::shared_address(sh.p_tile + QsaTile16x64::offset(static_cast<int>(qh), static_cast<int>(exec.lane))), p_chunk);
						prims::store_shared(prims::shared_address(sh.p_tile + QsaTile16x64::offset(static_cast<int>(qh + 8U), static_cast<int>(exec.lane))), prims::Chunk{.word = {0U, 0U, 0U, 0U}});
					}
				}
				exec.sync_cta();

				{
					prims::AFragment const p_frag = prims::ldmatrix_a<QsaTile16x64, prims::fragment::Transpose::Plain>(prims::shared_address(sh.p_tile), 0, 0, exec.lane);
					unsigned const g = exec.lane / 4U;
					float const alpha_g = sh.alpha[g];
#pragma unroll
					for (unsigned local_nt = 0U; local_nt < 4U; ++local_nt) {
						unsigned const nt = exec.warp * 4U + local_nt;
						prims::Matrices4 const vb = prims::ldmatrix_x4<prims::fragment::Transpose::Transposed>(
						    prims::shared_address(sh.v_tile[nt / 8U] + QsaTile16x64::offset(static_cast<int>(exec.lane % 16U), static_cast<int>(nt % 8U))));
						o_reg[local_nt].reg[0] *= alpha_g;
						o_reg[local_nt].reg[1] *= alpha_g;
						prims::mma(o_reg[local_nt], p_frag, {.reg = {vb.reg[0], vb.reg[1]}});
					}
				}
				exec.sync_cta();
			}

			unsigned const g = exec.lane / 4U, t = exec.lane % 4U;
			QsaSplitPartial& dst = split_partials[(static_cast<model::Count>(row) * model::qsa_q_heads_per_card + g) * qsa_kv_splits + split];
			if (exec.warp == 0U && t == 0U) { dst.max_logit = sh.m_state[g]; dst.sum_exp = sh.l_state[g]; }
#pragma unroll
			for (unsigned local_nt = 0U; local_nt < 4U; ++local_nt) {
				unsigned const d0 = (exec.warp * 4U + local_nt) * 8U + 2U * t;
				dst.acc[d0] = o_reg[local_nt].reg[0];
				dst.acc[d0 + 1U] = o_reg[local_nt].reg[1];
			}
			exec.sync_cta();
		}
	}
	exec.sync_grid(params.workspace);

	unsigned const total_heads = params.active_rows * static_cast<unsigned>(model::qsa_q_heads_per_card);
	for (unsigned work = exec.cta; work < total_heads; work += static_cast<unsigned>(persistent_ctas)) {
		unsigned const row = work / static_cast<unsigned>(model::qsa_q_heads_per_card), qh = work % static_cast<unsigned>(model::qsa_q_heads_per_card);
		if (!row_is_active(params.active_row_mask, row)) { continue; }
		model::Count const sb = (static_cast<model::Count>(row) * model::qsa_q_heads_per_card + qh) * qsa_kv_splits;
		float const o_norm = qwen4::split_kv_online_merge<static_cast<unsigned>(qsa_kv_splits)>(
		    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_partials[sb + s].max_logit; },
		    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_partials[sb + s].sum_exp; },
		    [&] __attribute__((always_inline)) (unsigned s) -> float { return split_partials[sb + s].acc[exec.tid]; });
		model::Count const gate_off = ((static_cast<model::Count>(row) * model::qsa_q_heads_per_card + qh) * 2 + 1) * model::qsa_head_dim;
		float const gated = o_norm * prims::sfu::fast_sigmoid(load_bf16_at(q_gate_buf + gate_off, exec.tid, reused));
		unsigned const partner = prims::exchange(__builtin_bit_cast(unsigned, gated), 1U);
		if ((exec.tid & 1U) == 0U) {
			store_bf16x2_at(attn_out_buf + (static_cast<model::Count>(row) * model::qsa_q_heads_per_card + qh) * model::qsa_head_dim,
			                exec.tid / 2U, prims::pack_bf16x2(gated, __builtin_bit_cast(float, partner)), reused);
		}
	}
	exec.sync_grid(params.workspace);

	warp_specialized_dense_gemm_and_nvlink_push<DenseDecoder, static_cast<unsigned>(model::qsa_q_heads_per_card * model::qsa_head_dim)>(
	    exec, params.workspace, params.peer_workspace, attn_out_buf, w.o_proj, w.o_scales, params.active_rows, nvlink_slot, nvlink_gen);
}

#endif

}
