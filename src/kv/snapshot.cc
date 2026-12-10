// SPDX-License-Identifier: AGPL-3.0-only
export module engine.kv:snapshot;

import std;
import engine.core;
import engine.model;
import :geometry;

namespace engine::kv {

/** Component 1 of a Qwen4 atomic session snapshot: 10-layer QSA KV blocks + 4-token compressed Indexer K blocks. */
export struct QsaState {
	static constexpr Count layers = model::qsa_layers;
	static constexpr Count compress_ratio = model::idx_compress_ratio;

	model::KvFormat kv_format;
	Count positions;
	Count kv_blocks;
	Count indexer_blocks;
	Count indexer_tail_tokens;

	[[nodiscard]] constexpr auto bytes_per_card() const -> Count {
		return positions * (model::kv_bytes_per_token_per_card(kv_format) + model::indexer_k_bytes_per_token_per_card());
	}

	[[nodiscard]] constexpr auto operator==(QsaState const&) const -> bool = default;
};

/** Component 2 of a Qwen4 atomic session snapshot: 30-layer GDN recurrent state + causal conv1d(k=4) window. */
export struct GdnState {
	static constexpr Count layers = model::gdn_layers;
	static constexpr Count conv_k = model::gdn_conv_k;

	model::GdnStateFormat format;
	Count state_bytes_per_card;
	Count conv_bytes_per_card;

	[[nodiscard]] constexpr auto bytes_per_card() const -> Count {
		return state_bytes_per_card + conv_bytes_per_card;
	}

	[[nodiscard]] constexpr auto operator==(GdnState const&) const -> bool = default;
};

/** Two-token Layer-2 PLE causal n-gram history with EOS-reset semantics; initialized to `{eos_token, eos_token}`. */
export struct PleHistory {
	static constexpr std::uint32_t eos = core::narrow<std::uint32_t>(model::eos_token);

	std::uint32_t prev1 = eos;
	std::uint32_t prev2 = eos;

	/** Advances history by one token, resetting both prior slots to `eos` at an EOS boundary. */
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
		if (tokens.empty()) {
			return history;
		}
		auto const last = tokens.back();
		if (last == eos) {
			return history;
		}
		if (tokens.size() >= 2 && tokens[tokens.size() - 2] != eos) {
			history.prev2 = tokens[tokens.size() - 2];
		}
		history.prev1 = last;
		return history;
	}

	[[nodiscard]] constexpr auto operator==(PleHistory const&) const -> bool = default;
};

/** Component 3 of a Qwen4 atomic session snapshot: Layer-2 PLE dilated conv1d(k=4, d=3, state_len=9) + PleHistory. */
export struct PleState {
	static constexpr Count conv_k = model::ple_conv_k;
	static constexpr Count conv_dilation = model::ple_conv_dilation;
	static constexpr Count conv_state_len = model::ple_conv_state_len;

	PleHistory history;
	Count conv_bytes_per_card;

	[[nodiscard]] constexpr auto bytes_per_card() const -> Count {
		return conv_bytes_per_card;
	}

	[[nodiscard]] constexpr auto operator==(PleState const&) const -> bool = default;
};

/** Component 4 of a Qwen4 atomic session snapshot: compact DFlash2 W=2,048 sliding-window KV ring (~10 MiB/card, ~20 MiB TP2). */
export struct Dflash2RingState {
	static constexpr Count window_capacity = model::df2_window;

	Count window_tokens;
	Count write_pos;
	Count bytes_per_card;

	[[nodiscard]] constexpr auto operator==(Dflash2RingState const&) const -> bool = default;
};

static_assert(QsaState::layers == 10 && QsaState::compress_ratio == 4);
static_assert(GdnState::layers == 30 && GdnState::conv_k == 4);
static_assert(PleState::conv_k == 4 && PleState::conv_dilation == 3 && PleState::conv_state_len == 9);
static_assert(Dflash2RingState::window_capacity == 2048);

/**
 * Atomic 4-component Qwen4 hybrid session snapshot descriptor:
 * 1. QSA KV blocks (`10` layers, `KvFormat::{Bf16, Fp8E4m3}`) + 4-token compressed Indexer K blocks,
 * 2. 30-layer GDN recurrent + `conv1d(k=4)` state,
 * 3. Layer-2 PLE dilated `conv1d(k=4, d=3, state_len=9)` + 2-token EOS-reset history (`PleHistory`),
 * 4. Compact DFlash2 `W = 2,048` sliding-window KV ring (`~20 MiB` across TP2).
 *
 * All four components are captured, parked, restored, and loaded atomically so partial hybrid state is unrepresentable.
 */
export struct SnapshotState {
	QsaState qsa;
	GdnState gdn;
	PleState ple;
	Dflash2RingState dflash2;

	/** Builds a consistent 4-state descriptor for a sequence of `positions` tokens under the chosen precision formats. */
	[[nodiscard]] static constexpr auto of(Count positions, PleHistory ple_history, model::KvFormat kv_format,
	                                       model::GdnStateFormat gdn_format, Count block_tokens) -> SnapshotState {
		core::invariant(block_tokens > 0);
		return SnapshotState{
		    .qsa =
		        QsaState{
		            .kv_format = kv_format,
		            .positions = positions,
		            .kv_blocks = positions == 0 ? Count{0} : model::divide_up(positions, block_tokens),
		            .indexer_blocks = positions / model::idx_compress_ratio,
		            .indexer_tail_tokens = positions % model::idx_compress_ratio,
		        },
		    .gdn =
		        GdnState{
		            .format = gdn_format,
		            .state_bytes_per_card = model::gdn_state_bytes_per_slot(gdn_format),
		            .conv_bytes_per_card = model::gdn_conv_bytes_per_slot(),
		        },
		    .ple =
		        PleState{
		            .history = ple_history,
		            .conv_bytes_per_card = model::ple_conv_bytes_per_slot(),
		        },
		    .dflash2 =
		        Dflash2RingState{
		            .window_tokens = std::min(positions, model::df2_window),
		            .write_pos = positions % model::df2_window,
		            .bytes_per_card = model::df2_ring_bytes_per_slot(),
		        },
		};
	}

	/** Builds a consistent 4-state descriptor directly from `tokens` (deriving exact EOS-reset `PleHistory`). */
	[[nodiscard]] static constexpr auto for_tokens(std::span<std::uint32_t const> tokens, model::KvFormat kv_format,
	                                               model::GdnStateFormat gdn_format, Count block_tokens) -> SnapshotState {
		return of(tokens.size(), PleHistory::from_tokens(tokens), kv_format, gdn_format, block_tokens);
	}

	/** Non-KV recurrent/PLE/DFlash2 snapshot bytes per card (stored in the `snapshot_blocks` VRAM payload). */
	[[nodiscard]] constexpr auto state_bytes_per_card() const -> Count {
		return gdn.bytes_per_card() + ple.bytes_per_card() + dflash2.bytes_per_card;
	}

	/** Total DMA payload per card (QSA KV + compressed Indexer K + GDN + PLE + DFlash2 ring). */
	[[nodiscard]] constexpr auto total_bytes_per_card() const -> Count {
		return qsa.bytes_per_card() + state_bytes_per_card();
	}

	/** Whether every internal cross-field invariant of this 4-state descriptor holds for `block_tokens`. */
	[[nodiscard]] constexpr auto valid(Count block_tokens) const -> bool {
		if (block_tokens == 0) {
			return false;
		}
		auto const expected_kv_blocks = qsa.positions == 0 ? Count{0} : model::divide_up(qsa.positions, block_tokens);
		return qsa.kv_blocks == expected_kv_blocks && qsa.indexer_blocks == qsa.positions / model::idx_compress_ratio &&
		       qsa.indexer_tail_tokens == qsa.positions % model::idx_compress_ratio &&
		       gdn.state_bytes_per_card == model::gdn_state_bytes_per_slot(gdn.format) &&
		       gdn.conv_bytes_per_card == model::gdn_conv_bytes_per_slot() &&
		       ple.conv_bytes_per_card == model::ple_conv_bytes_per_slot() &&
		       dflash2.window_tokens == std::min(qsa.positions, model::df2_window) &&
		       dflash2.write_pos == qsa.positions % model::df2_window &&
		       dflash2.bytes_per_card == model::df2_ring_bytes_per_slot();
	}

	[[nodiscard]] constexpr auto operator==(SnapshotState const&) const -> bool = default;
};

}
