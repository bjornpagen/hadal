// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "qwen4/norm_rope.h"

namespace engine::device::qwen4 {

struct KvAddress { unsigned phys_block, in_block; };

struct TrunkPool {
	static constexpr Count num_layers = model::qsa_layers, head_dim = model::qsa_head_dim, idx_head_dim = model::idx_head_dim;
	static constexpr Count idx_compress = model::idx_compress_ratio, block_tokens = model::kv_block_tokens, sub_blocks_per_page = block_tokens / idx_compress;

#if defined(__CUDA_ARCH__)
	[[nodiscard]] __attribute__((device, always_inline)) static auto resolve_address(unsigned const* block_tables, unsigned slot,
	                                                                                 unsigned pos) -> KvAddress {
		return {.phys_block = block_tables[static_cast<Count>(slot) * model::kv_table_blocks + pos / static_cast<unsigned>(block_tokens)],
		        .in_block = pos % static_cast<unsigned>(block_tokens)};
	}

	[[nodiscard]] __attribute__((device, always_inline)) static auto kv_vec_byte_offset(unsigned phys_block, unsigned layer,
	                                                                                    unsigned is_v, unsigned in_block) -> Count {
		constexpr Count vec_bytes = head_dim * sizeof(prims::Bf16), lbb = 2U * block_tokens * vec_bytes;
		return (static_cast<Count>(phys_block) * num_layers + layer) * lbb + (static_cast<Count>(is_v) * block_tokens + in_block) * vec_bytes;
	}

	static constexpr Count idx_qk_dim = (model::idx_q_heads + model::idx_kv_heads) * idx_head_dim;
	[[nodiscard]] static constexpr auto raw_key_offset(Count row) -> Count { return row * idx_qk_dim + model::idx_q_heads * idx_head_dim; }

	template<prims::Eviction Ev>
	__attribute__((device, always_inline)) static void copy_indexer_warp(prims::Bf16* dst, prims::Bf16 const* src, unsigned lane,
	                                                                   prims::Policy<Ev> read, prims::Policy<prims::Eviction::Last> write) {
		static_assert(idx_head_dim * sizeof(prims::Bf16) == 32 * sizeof(prims::Word2));
		prims::store_v2(aligned_ptr<prims::Word2>(dst) + lane, prims::load_v2(aligned_ptr<prims::Word2>(src) + lane, read), write);
	}

	template<class Params>
	[[nodiscard]] __attribute__((device, always_inline)) static auto
	indexer_key(Params const& params, unsigned slot, unsigned layer, unsigned pos) -> prims::Bf16* {
		auto const [page, token] = resolve_address(params.block_tables, slot, pos);
		Count const base = (static_cast<Count>(page) * num_layers + layer) * sub_blocks_per_page;
		return params.idx_k_pool + (base + token / static_cast<unsigned>(idx_compress)) * idx_head_dim;
	}

	[[nodiscard]] __attribute__((device, always_inline)) static auto idx_k_tail_offset(unsigned slot, unsigned layer,
	                                                                                   unsigned tail_slot) -> Count {
		return ((static_cast<Count>(slot) * num_layers + layer) * idx_compress + tail_slot) * idx_head_dim;
	}

	template<class Params, prims::Eviction Ev>
	__attribute__((device, always_inline)) static void
	store_kv_row_warp(Params const& params, unsigned slot, unsigned layer, unsigned row, unsigned pos, prims::Bf16 const* keys,
	                  prims::Bf16 const* values, prims::Bf16 const* k_norm, unsigned lane, prims::Policy<Ev> policy) {
		static_assert(head_dim * sizeof(prims::Bf16) == 32 * sizeof(prims::Chunk));
		Count const off = static_cast<Count>(row) * head_dim;
		float k[8], v[8];
		unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(keys + off) + lane, policy), k);
		unpack_chunk_only(prims::load(aligned_ptr<prims::Chunk>(values + off) + lane, policy), v);
		head_rmsnorm_rope_warp<256U, 32U, model::NormScale::OnePlusWeight, RopeLayout::ChunkedShuffle>(k, k_norm, pos, lane);
		auto const [page, token] = resolve_address(params.block_tables, slot, pos);
		auto const once = prims::policy<prims::Eviction::First>();
		auto* const pool = static_cast<unsigned char*>(params.kv_pool);
		prims::store(aligned_ptr<prims::Chunk>(pool + kv_vec_byte_offset(page, layer, 0U, token)) + lane, pack_chunk_bf16(k), once);
		prims::store(aligned_ptr<prims::Chunk>(pool + kv_vec_byte_offset(page, layer, 1U, token)) + lane, pack_chunk_bf16(v), once);
	}

	template<class Swizzle>
	__attribute__((device, always_inline)) static void load_kv_slice_to_swizzled_smem(void const* kv_pool, unsigned phys_block,
	                                                                                  unsigned layer, unsigned is_v, unsigned in_block,
	                                                                                  unsigned slice_idx, unsigned char* swiz_tile,
	                                                                                  unsigned row_in_tile, unsigned chunk_idx) {
		auto const* const src = static_cast<unsigned char const*>(kv_pool) + kv_vec_byte_offset(phys_block, layer, is_v, in_block);
		auto const* const chunk = aligned_ptr<prims::Chunk>(src) + static_cast<Count>(Swizzle::chunks_per_row) * slice_idx + chunk_idx;
		prims::store_shared(prims::shared_address(swiz_tile + Swizzle::offset(static_cast<int>(row_in_tile), static_cast<int>(chunk_idx))),
		                    prims::load(chunk, prims::policy<prims::Eviction::First>()));
	}
#endif
};

}
