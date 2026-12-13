// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:snapshot;

import std;
import engine.core;
import engine.model;
import :geometry;

namespace engine::kv {

// PLE history comes from the matched token prefix. Only its convolution state needs device storage.
export struct SnapshotState {
	Count positions;
	model::KvFormat kv_format;

	[[nodiscard]] constexpr auto kv_blocks(Count block_tokens) const -> Count {
		core::invariant(block_tokens > 0);
		return model::divide_up(positions, block_tokens);
	}

	[[nodiscard]] constexpr auto indexer_blocks() const -> Count { return positions / model::idx_compress_ratio; }
	[[nodiscard]] constexpr auto indexer_tail_tokens() const -> Count { return positions % model::idx_compress_ratio; }
	[[nodiscard]] constexpr auto qsa_bytes_per_card() const -> Count {
		return positions * model::kv_bytes_per_token_per_card(kv_format) +
		       indexer_blocks() * model::idx_compress_ratio * model::indexer_k_bytes_per_token_per_card();
	}
	[[nodiscard]] constexpr auto gdn_conv_bytes_per_card() const -> Count { return model::gdn_conv_bytes_per_slot(); }
	[[nodiscard]] constexpr auto ple_conv_bytes_per_card() const -> Count { return model::ple_conv_bytes_per_slot(); }
	[[nodiscard]] constexpr auto dflash2_window_tokens() const -> Count { return std::min(positions, model::df2_window); }
	[[nodiscard]] constexpr auto dflash2_write_pos() const -> Count { return positions % model::df2_window; }
	[[nodiscard]] constexpr auto dflash2_bytes_per_card() const -> Count {
		return dflash2_window_tokens() * (model::df2_ring_bytes_per_slot() / model::df2_window);
	}
	[[nodiscard]] constexpr auto state_bytes_per_card() const -> Count {
		return model::snapshot_slot_bytes - model::df2_ring_bytes_per_slot() + dflash2_bytes_per_card();
	}
	[[nodiscard]] constexpr auto total_bytes_per_card() const -> Count { return qsa_bytes_per_card() + state_bytes_per_card(); }

	[[nodiscard]] constexpr auto operator==(SnapshotState const&) const -> bool = default;
};

}
