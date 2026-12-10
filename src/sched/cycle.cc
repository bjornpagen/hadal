// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sched:cycle;

import std;
import engine.core;
import engine.kv;
import engine.model;
import engine.sampling;
import :request;

namespace engine::sched {

/** Maximum target verify rows per cycle: Solo Wide-64 (`model::max_verify_rows == 64`). */
// @limitKind derived: mirrors `model::max_verify_rows` (64).
export inline constexpr Count max_verify_rows = model::max_verify_rows;

/** Maximum adaptive draft depth per slot (`0..63`, cleanly matching `engine.spec`'s `DraftPlan`). */
// @limitKind derived: 1 committed anchor row plus at most `max_verify_rows - 1` (63) drafted tokens.
export inline constexpr Count max_draft_depth = model::max_draft_tokens;

/** Tokens one slot's row can commit in a single Solo Wide-64 cycle: its committed anchor's successor + up to 63 drafts. */
// @limitKind derived: equals `max_verify_rows` (64).
export inline constexpr Count max_row_tokens = max_verify_rows;

static_assert(max_verify_rows == 64 && max_draft_depth == 63 && max_row_tokens == 64);

/**
 * Fair-share draft depth ceiling per live decoding slot under `verify_budget` (`live <= verify_budget <= 64`):
 * `live == 1` yields `verify_budget - 1` (up to 63 for Solo Wide-64); multi-stream splits rows evenly across slots.
 */
export [[nodiscard]] constexpr auto max_drafts_per_slot(Count live, Count verify_budget) -> Count {
	core::invariant(live >= 1 && live <= model::slots);
	core::invariant(verify_budget >= live && verify_budget <= max_verify_rows);
	return (verify_budget / live) - 1;
}

/** Exclusive KV write upper bound `[position, verify_extent)` for a row verifying 1 anchor + `draft_depth` drafts. */
export [[nodiscard]] constexpr auto verify_extent(Count position, Count draft_depth) -> Count {
	core::invariant(draft_depth <= max_draft_depth);
	return position + 1 + draft_depth;
}

/** How prompt prefill shares the cards with decoding. */
export struct Tuning {
	/** Prompt tokens one prefill chunk reads at most. */
	Count chunk_tokens;
	/** The share of the cards' time prefill takes while slots decode. */
	model::Share share;
};

export [[nodiscard]] constexpr auto sound(Tuning tuning) -> bool {
	return tuning.chunk_tokens > 0 && tuning.share.numerator > 0 && tuning.share.numerator <= tuning.share.denominator;
}

// @limitKind provisional
// @guards Decode tail-latency stall per prefill chunk and prefill vs decode GPU time share on 2x RTX 3090 NVLink4.
// @measure Sweep chunk_tokens in {1024, 2048, 4096, 8192} and share in {1/4, 1/3, 1/2} on Linux 2x 3090 + gpu-unlock
//          measuring concurrent decode ITL p99 and cold prefill tok/s.
export inline constexpr Tuning tuning = {.chunk_tokens = 2048, .share = {.numerator = 1, .denominator = 4}};

static_assert(sound(tuning));

/** One decoding slot's work in a cycle: its committed anchor at `position` plus `draft_depth` (`0..63`) drafts. */
export struct Row {
	kv::Slot slot;
	RequestHandle request;
	/** The slot's kv and 4-state session hold positions [0, position); the cycle reads this row first. */
	Count position;
	Token token;
	sampling::Rule rule;
	/** Adaptive draft depth assigned to this slot for this cycle (`0..63`, matching `engine.spec::DraftPlan`). */
	Count draft_depth;
	/**
	 * Tokens the row may commit, 1 to `1 + draft_depth`: what is left of the request's limit. Acceptance also stops at
	 * an end-of-turn token, which is then the row's last. So a row never commits past its request's end, and the state
	 * of a finished request has read exactly its sequence but the last token.
	 */
	Count most;
};

/**
 * The decoding slots of a cycle, in slot order, with variable verify batch width up to `VerifyRows` (`<= 64`, Solo
 * Wide-64) and per-row adaptive draft depth (`0..63`). `verify_rows == sum(1 + row.draft_depth) <= VerifyRows`.
 */
export struct Batch {
	Count verify_rows;
	Count max_depth;
	std::vector<Row> rows;
};

/** Whether a chunk reads the last token of the slot's sequence. */
export enum class Read : std::uint8_t {
	/** More of the sequence follows; nothing is sampled. */
	Part,
	/** The last row's logits are sampled with `rule` (the slot's first token). */
	Last,
};

/**
 * One slot reads `tokens` at positions [from, from + size). At `from == 0` its 4-state session starts empty; otherwise
 * it is the state after [0, from), resumed from VRAM/`HostSlab` or left by the slot's previous chunk.
 */
export struct Chunk {
	kv::Slot slot;
	RequestHandle request;
	Count from;
	std::vector<Token> tokens;
	Read read;
	sampling::Rule rule;
};

/** A decode cycle, then a prefill chunk of a slot outside it. */
export struct Both {
	Batch batch;
	Chunk chunk;
};

/**
 * What the cards run next. The kv commands the scheduler issued while planning it are applied before it; those it
 * issues while settling it, after it.
 */
export using Cycle = std::variant<Batch, Chunk, Both>;

/**
 * What one row committed: the token after its committed one, then the token after each accepted draft, in order;
 * `count` is the accepted drafts plus one (`1..max_row_tokens`), at most the row's `most`, and only the last may end
 * the turn. The slot's state then holds the row and its accepted drafts: every committed token but the last.
 */
export struct Accepted {
	std::array<Token, max_row_tokens> tokens;
	Count count;

	[[nodiscard]] auto view() const -> std::span<Token const> {
		core::invariant(count <= max_row_tokens);
		return std::span{tokens}.first(count);
	}

	[[nodiscard]] constexpr auto operator==(Accepted const&) const -> bool = default;
};

/** A batch's outcome: one `Accepted` per row, in the batch's order, and the time the cards spent on it. */
export struct BatchDone {
	std::vector<Accepted> rows;
	std::chrono::nanoseconds took;

	[[nodiscard]] auto operator==(BatchDone const&) const -> bool = default;
};

/** A chunk's outcome: the token its last row sampled when it was `Read::Last`, and the time it took. */
export struct ChunkDone {
	std::optional<Token> sampled;
	std::chrono::nanoseconds took;

	[[nodiscard]] constexpr auto operator==(ChunkDone const&) const -> bool = default;
};

export struct BothDone {
	BatchDone batch;
	ChunkDone chunk;

	[[nodiscard]] auto operator==(BothDone const&) const -> bool = default;
};

/** What the cards read back for a cycle: the alternative matching the cycle's. */
export using Done = std::variant<BatchDone, ChunkDone, BothDone>;

}
