// SPDX-License-Identifier: AGPL-3.0-only
//
// Parameterized Qwen4 paged KV + 4-token compressed Indexer K pool (`NumLayers = 10` for trunk QSA, `NumLayers = 1`
// for native MTP): unified logical->physical block resolution, BF16 and 5-op E4M3FN software FP8 KV load/store.
#pragma once

#include "prims/fp8_e4m3.h"
#include "qwen4/common.h"

namespace engine::device::qwen4 {

struct KvAddress { unsigned phys_block, in_block; };

template<Count NumLayers>
struct PagedKvPool {
	static_assert(NumLayers == model::qsa_layers || NumLayers == model::mtp_layers);
	static constexpr Count num_layers = NumLayers, head_dim = model::qsa_head_dim, idx_head_dim = model::idx_head_dim;
	static constexpr Count idx_compress = model::idx_compress_ratio, block_tokens = model::kv_block_tokens, sub_blocks_per_page = block_tokens / idx_compress;

#if defined(__CUDA_ARCH__)
	[[nodiscard]] __attribute__((device, always_inline)) static auto resolve_address(unsigned const* block_tables, unsigned slot,
	                                                                                 unsigned pos) -> KvAddress {
		return {.phys_block = block_tables[static_cast<Count>(slot) * model::kv_table_blocks + pos / static_cast<unsigned>(block_tokens)],
		        .in_block = pos % static_cast<unsigned>(block_tokens)};
	}

	template<model::KvFormat KvFmt>
	[[nodiscard]] __attribute__((device, always_inline)) static auto kv_vec_byte_offset(unsigned phys_block, unsigned layer,
	                                                                                    unsigned is_v, unsigned in_block) -> Count {
		constexpr Count vec_bytes = head_dim * (KvFmt == model::KvFormat::Bf16 ? sizeof(prims::Bf16) : Count{1}), lbb = 2U * block_tokens * vec_bytes;
		return (static_cast<Count>(phys_block) * num_layers + layer) * lbb + (static_cast<Count>(is_v) * block_tokens + in_block) * vec_bytes;
	}

	[[nodiscard]] __attribute__((device, always_inline)) static auto kv_vec_byte_offset(unsigned phys_block, unsigned layer,
	                                                                                    unsigned is_v, unsigned in_block,
	                                                                                    model::KvFormat format) -> Count {
		return format == model::KvFormat::Bf16 ? kv_vec_byte_offset<model::KvFormat::Bf16>(phys_block, layer, is_v, in_block)
		                                       : kv_vec_byte_offset<model::KvFormat::Fp8E4m3>(phys_block, layer, is_v, in_block);
	}

	[[nodiscard]] __attribute__((device, always_inline)) static auto idx_k_elem_offset(unsigned phys_block, unsigned layer,
	                                                                                   unsigned sub_blk) -> Count {
		return ((static_cast<Count>(phys_block) * num_layers + layer) * sub_blocks_per_page + sub_blk) * idx_head_dim;
	}

	[[nodiscard]] __attribute__((device, always_inline)) static auto idx_k_tail_offset(unsigned slot, unsigned layer,
	                                                                                   unsigned tail_slot) -> Count {
		return ((static_cast<Count>(slot) * num_layers + layer) * idx_compress + tail_slot) * idx_head_dim;
	}

	template<model::KvFormat KvFmt>
	__attribute__((device, always_inline)) static void store_kv_vector_warp(void* kv_pool, unsigned phys_block, unsigned layer,
	                                                                        unsigned is_v, unsigned in_block, float const (&vals)[8],
	                                                                        unsigned lane) {
		auto const once = prims::policy<prims::Eviction::First>();
		auto* const dst = static_cast<unsigned char*>(kv_pool) + kv_vec_byte_offset<KvFmt>(phys_block, layer, is_v, in_block);
		if constexpr (KvFmt == model::KvFormat::Bf16) {
			prims::store(aligned_ptr<prims::Chunk>(dst) + lane, pack_chunk_bf16(vals), once);
		} else {
			prims::store_v2(aligned_ptr<prims::Word2>(dst) + lane,
			                {.word = {prims::pack_e4m3_x4(vals[0], vals[1], vals[2], vals[3]),
			                          prims::pack_e4m3_x4(vals[4], vals[5], vals[6], vals[7])}},
			                once);
		}
	}

	template<model::KvFormat KvFmt>
	[[nodiscard]] __attribute__((device, always_inline)) static auto load_kv_chunk_as_bf16(void const* kv_pool, unsigned phys_block,
	                                                                                       unsigned layer, unsigned is_v,
	                                                                                       unsigned in_block, unsigned chunk_idx)
	    -> prims::Chunk {
		auto const once = prims::policy<prims::Eviction::First>();
		auto const* const src = static_cast<unsigned char const*>(kv_pool) + kv_vec_byte_offset<KvFmt>(phys_block, layer, is_v, in_block);
		if constexpr (KvFmt == model::KvFormat::Bf16) { return prims::load(aligned_ptr<prims::Chunk>(src) + chunk_idx, once); }
		prims::Word2 const raw = prims::load_v2(aligned_ptr<prims::Word2>(src) + chunk_idx, once);
		prims::E4m3DecodedPairs const p0 = prims::decode_e4m3_x4(raw.word[0]);
		prims::E4m3DecodedPairs const p1 = prims::decode_e4m3_x4(raw.word[1]);
		return {.word = {p0.lo.bits, p0.hi.bits, p1.lo.bits, p1.hi.bits}};
	}

	template<model::KvFormat KvFmt, class Swizzle>
	__attribute__((device, always_inline)) static void load_kv_slice_to_swizzled_smem(void const* kv_pool, unsigned phys_block,
	                                                                                  unsigned layer, unsigned is_v, unsigned in_block,
	                                                                                  unsigned slice_idx, unsigned char* swiz_tile,
	                                                                                  unsigned row_in_tile, unsigned chunk_idx) {
		prims::store_shared(prims::shared_address(swiz_tile + Swizzle::offset(static_cast<int>(row_in_tile), static_cast<int>(chunk_idx))),
		                    load_kv_chunk_as_bf16<KvFmt>(kv_pool, phys_block, layer, is_v, in_block, 8U * slice_idx + chunk_idx));
	}
#endif
};

}
