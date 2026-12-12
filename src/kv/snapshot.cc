// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:snapshot;

import std;
import engine.core;
import engine.model;
import :geometry;

namespace engine::kv {

/** Two-token Layer-2 PLE causal n-gram history with EOS-reset semantics; initialized to `{eos, eos}`. */
export struct PleHistory {
	static constexpr std::uint32_t eos = core::narrow<std::uint32_t>(model::eos_token);

	std::uint32_t prev1 = eos;
	std::uint32_t prev2 = eos;

	constexpr auto advance(std::uint32_t token) -> void {
		if (token == eos) {
			prev1 = eos;
			prev2 = eos;
			return;
		}
		prev2 = prev1;
		prev1 = token;
	}

	/** Exact 2-token EOS-reset history after reading `tokens`, computed in O(1) from the trailing two tokens. */
	[[nodiscard]] static constexpr auto from_tokens(std::span<std::uint32_t const> tokens) -> PleHistory {
		auto history = PleHistory{};
		if (tokens.empty() || tokens.back() == eos) {
			return history;
		}
		if (tokens.size() >= 2 && tokens[tokens.size() - 2] != eos) {
			history.prev2 = tokens[tokens.size() - 2];
		}
		history.prev1 = tokens.back();
		return history;
	}

	[[nodiscard]] constexpr auto operator==(PleHistory const&) const -> bool = default;
};

/**
 * Atomic 4-component Qwen4 hybrid session snapshot descriptor (QSA KV + 4-token compressed Indexer K, 30-layer GDN
 * recurrent + conv1d(k=4), Layer-2 PLE dilated conv1d(k=4, d=3, state_len=9) + 2-token EOS-reset history, compact
 * DFlash2 W=2,048 sliding-window KV ring). Stores only the four independent facts and derives every block count, byte
 * size, and ring offset so an inconsistent snapshot state is unrepresentable.
 */
export struct SnapshotState {
	Count positions;
	PleHistory ple_history;
	model::KvFormat kv_format;
	model::GdnStateFormat gdn_format;

	[[nodiscard]] static constexpr auto for_tokens(std::span<std::uint32_t const> tokens, model::KvFormat kv_format,
	                                               model::GdnStateFormat gdn_format) -> SnapshotState {
		return {
		    .positions = tokens.size(),
		    .ple_history = PleHistory::from_tokens(tokens),
		    .kv_format = kv_format,
		    .gdn_format = gdn_format,
		};
	}

	[[nodiscard]] constexpr auto kv_blocks(Count block_tokens) const -> Count {
		core::invariant(block_tokens > 0);
		return positions == 0 ? Count{0} : model::divide_up(positions, block_tokens);
	}

	[[nodiscard]] constexpr auto indexer_blocks() const -> Count { return positions / model::idx_compress_ratio; }
	[[nodiscard]] constexpr auto indexer_tail_tokens() const -> Count { return positions % model::idx_compress_ratio; }
	[[nodiscard]] constexpr auto qsa_bytes_per_card() const -> Count {
		return positions * model::kv_bytes_per_token_per_card(kv_format) +
		       indexer_blocks() * model::idx_compress_ratio * model::indexer_k_bytes_per_token_per_card();
	}
	[[nodiscard]] constexpr auto gdn_state_bytes_per_card() const -> Count { return model::gdn_state_bytes_per_slot(gdn_format); }
	[[nodiscard]] constexpr auto gdn_conv_bytes_per_card() const -> Count { return model::gdn_conv_bytes_per_slot(); }
	[[nodiscard]] constexpr auto ple_conv_bytes_per_card() const -> Count { return model::ple_conv_bytes_per_slot(); }
	[[nodiscard]] constexpr auto dflash2_window_tokens() const -> Count { return std::min(positions, model::df2_window); }
	[[nodiscard]] constexpr auto dflash2_write_pos() const -> Count { return positions % model::df2_window; }
	[[nodiscard]] constexpr auto dflash2_bytes_per_card() const -> Count {
		return dflash2_window_tokens() * (model::df2_ring_bytes_per_slot() / model::df2_window);
	}
	[[nodiscard]] constexpr auto state_bytes_per_card() const -> Count {
		return model::snapshot_state_bytes_per_slot(gdn_format) - model::df2_ring_bytes_per_slot() + dflash2_bytes_per_card();
	}
	[[nodiscard]] constexpr auto total_bytes_per_card() const -> Count { return qsa_bytes_per_card() + state_bytes_per_card(); }

	[[nodiscard]] constexpr auto operator==(SnapshotState const&) const -> bool = default;
};

}
