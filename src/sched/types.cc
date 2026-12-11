// SPDX-License-Identifier: AGPL-3.0-only
export module engine.sched:types;

import std;
import engine.core;
import engine.http;
import engine.kv;
import engine.model;
import engine.sampling;
import engine.tokenizer;

namespace engine::sched {

export using kv::Count;
export using Token = tokenizer::Id;

export struct RequestHandle {
	std::uint64_t bits;
	[[nodiscard]] constexpr auto operator==(RequestHandle const&) const -> bool = default;
};

// @limitKind derived: 1 active request per open connection (`http::max_connections == 128`).
export inline constexpr Count max_requests = http::max_connections;
static_assert(max_requests == 128);

export struct UntilContextFull {
	[[nodiscard]] constexpr auto operator==(UntilContextFull const&) const -> bool = default;
};

export struct AtMost {
	Count tokens;
	[[nodiscard]] constexpr auto operator==(AtMost const&) const -> bool = default;
};

export using Limit = std::variant<UntilContextFull, AtMost>;

/** Chat-layer prompt offsets (`<|im_start|>` boundaries) where 4-state snapshots are placed. */
export struct Marks {
	std::optional<Count> system_end = std::nullopt;
	std::optional<Count> last_user_start = std::nullopt;
	std::optional<Count> generation_start = std::nullopt;
	[[nodiscard]] constexpr auto operator==(Marks const&) const -> bool = default;
};

export struct Submission {
	std::vector<Token> prompt;
	Marks marks;
	sampling::Params sampling;
	Limit limit;
};

export struct Submitted {
	RequestHandle request;
	Count prompt_tokens;
	[[nodiscard]] constexpr auto operator==(Submitted const&) const -> bool = default;
};

export struct PromptTooLong {
	Count prompt_tokens;
	[[nodiscard]] constexpr auto operator==(PromptTooLong const&) const -> bool = default;
};

export struct Full {
	[[nodiscard]] constexpr auto operator==(Full const&) const -> bool = default;
};

export struct [[nodiscard]] SubmitError {
	std::variant<PromptTooLong, Full> cause;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return std::holds_alternative<Full>(cause) ? core::Retry::Transient : core::Retry::Permanent;
	}
	[[nodiscard]] constexpr auto operator==(SubmitError const&) const -> bool = default;
};

export struct Stopped {
	std::vector<Token> sequence;
	[[nodiscard]] auto operator==(Stopped const&) const -> bool = default;
};

export struct Truncated {
	std::vector<Token> sequence;
	[[nodiscard]] auto operator==(Truncated const&) const -> bool = default;
};

export struct Kept {
	std::vector<Token> sequence;
	[[nodiscard]] auto operator==(Kept const&) const -> bool = default;
};

export struct Dropped {
	[[nodiscard]] constexpr auto operator==(Dropped const&) const -> bool = default;
};

export struct Cancelled {
	std::variant<Kept, Dropped> state;
	[[nodiscard]] auto operator==(Cancelled const&) const -> bool = default;
};

export using Ending = std::variant<Stopped, Truncated, Cancelled>;

export struct Usage {
	Count prompt_tokens;
	Count cached_tokens;
	Count generated_tokens;
	[[nodiscard]] constexpr auto operator==(Usage const&) const -> bool = default;
};

export struct Admitted {
	RequestHandle request;
	kv::Slot slot;
	Count cached;
	[[nodiscard]] constexpr auto operator==(Admitted const&) const -> bool = default;
};

export struct Generated {
	RequestHandle request;
	std::vector<Token> tokens;
	[[nodiscard]] auto operator==(Generated const&) const -> bool = default;
};

export struct Paused {
	RequestHandle request;
	[[nodiscard]] constexpr auto operator==(Paused const&) const -> bool = default;
};

export struct Finished {
	RequestHandle request;
	Ending ending;
	Usage usage;
	[[nodiscard]] auto operator==(Finished const&) const -> bool = default;
};

export using Event = std::variant<Admitted, Generated, Paused, Finished>;

export [[nodiscard]] constexpr auto ends_turn(Token token) -> bool {
	return token == tokenizer::id(tokenizer::Added::im_end) || token == tokenizer::id(tokenizer::Added::endoftext);
}

export struct Vacant {
	[[nodiscard]] constexpr auto operator==(Vacant const&) const -> bool = default;
};

export struct Prefilling {
	RequestHandle request;
	Count prompt_tokens;
	Count cached_tokens;
	Count prefilled_tokens;
	[[nodiscard]] constexpr auto operator==(Prefilling const&) const -> bool = default;
};

export struct Decoding {
	RequestHandle request;
	Count prompt_tokens;
	Count cached_tokens;
	Count generated_tokens;
	[[nodiscard]] constexpr auto operator==(Decoding const&) const -> bool = default;
};

export struct Finishing {
	RequestHandle request;
	[[nodiscard]] constexpr auto operator==(Finishing const&) const -> bool = default;
};

export using SlotFacts = std::variant<Vacant, Prefilling, Decoding, Finishing>;

export struct PoolFacts {
	Count blocks;
	Count used_blocks;
	Count cached_blocks;
	[[nodiscard]] constexpr auto operator==(PoolFacts const&) const -> bool = default;
};

export struct Counters {
	std::uint64_t cycles;
	std::uint64_t drafted_tokens;
	std::uint64_t accepted_tokens;
	std::uint64_t prefill_chunks;
	std::uint64_t prefill_tokens;
	std::uint64_t preemptions;
	std::uint64_t snapshots_refused;
	[[nodiscard]] constexpr auto operator==(Counters const&) const -> bool = default;
};

export struct Facts {
	std::array<SlotFacts, model::slots> slots;
	Count queued;
	PoolFacts pool;
	Counters counters;
	[[nodiscard]] constexpr auto operator==(Facts const&) const -> bool = default;
};

// @limitKind derived: mirrors `model::max_verify_rows` (64), `model::max_draft_tokens` (63), and Solo Wide-64 row cap.
export inline constexpr Count max_verify_rows = model::max_verify_rows;
export inline constexpr Count max_draft_depth = model::max_draft_tokens;
export inline constexpr Count max_row_tokens = max_verify_rows;
static_assert(max_verify_rows == 64 && max_draft_depth == 63 && max_row_tokens == 64);

export [[nodiscard]] constexpr auto max_drafts_per_slot(Count live, Count verify_budget) -> Count {
	core::invariant(live >= 1 && live <= model::slots && verify_budget >= live && verify_budget <= max_verify_rows);
	return (verify_budget / live) - 1;
}

export [[nodiscard]] constexpr auto verify_extent(Count position, Count draft_depth) -> Count {
	core::invariant(draft_depth <= max_draft_depth);
	return position + 1 + draft_depth;
}

export struct Tuning {
	Count chunk_tokens;
	model::Share share;
};

export [[nodiscard]] constexpr auto sound(Tuning t) -> bool {
	return t.chunk_tokens > 0 && t.share.numerator > 0 && t.share.numerator <= t.share.denominator;
}

// @limitKind provisional
// @guards Decode tail-latency stall per prefill chunk and prefill vs decode GPU time share on 2x RTX 3090 NVLink4.
// @measure Sweep chunk_tokens in {1024, 2048, 4096, 8192} and share in {1/4, 1/3, 1/2} on Linux 2x 3090 + gpu-unlock.
export inline constexpr Tuning tuning = {.chunk_tokens = 2048, .share = {.numerator = 1, .denominator = 4}};
static_assert(sound(tuning));

export struct Row {
	kv::Slot slot;
	RequestHandle request;
	Count position;
	Token token;
	sampling::Rule rule;
	Count draft_depth;
	Count most;
};

export struct Batch {
	Count verify_rows;
	Count max_depth;
	std::vector<Row> rows;
};

export enum class Read : std::uint8_t { Part, Last };

export struct Chunk {
	kv::Slot slot;
	RequestHandle request;
	Count from;
	std::vector<Token> tokens;
	Read read;
	sampling::Rule rule;
};

export struct Both {
	Batch batch;
	Chunk chunk;
};

export using Cycle = std::variant<Batch, Chunk, Both>;

export struct Accepted {
	std::array<Token, max_row_tokens> tokens;
	Count count;

	[[nodiscard]] auto view() const -> std::span<Token const> {
		core::invariant(count <= max_row_tokens);
		return std::span{tokens}.first(count);
	}
	[[nodiscard]] constexpr auto operator==(Accepted const&) const -> bool = default;
};

export struct BatchDone {
	std::vector<Accepted> rows;
	std::chrono::nanoseconds took;
	[[nodiscard]] auto operator==(BatchDone const&) const -> bool = default;
};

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

export using Done = std::variant<BatchDone, ChunkDone, BothDone>;

}
