// SPDX-License-Identifier: AGPL-3.0-only
export module engine.ple:hash;

import std;
import engine.core;
import engine.exec;
import engine.model;
import :error;

namespace engine::ple {

export inline constexpr std::uint32_t vocab_size = core::narrow<std::uint32_t>(model::vocab);
export inline constexpr std::uint32_t eos_id = core::narrow<std::uint32_t>(model::eos_token);

export inline constexpr std::size_t layer_index = model::ple_layer_idx;
export inline constexpr std::size_t ple_layer_index = 0;
export inline constexpr std::size_t ngram_size = model::ple_ngram_size;
export inline constexpr std::size_t heads_per_ngram = model::ple_heads_per_ngram;
export inline constexpr std::size_t num_heads = model::ple_num_heads;
export inline constexpr std::size_t head_dim = model::ple_head_dim;
export inline constexpr std::size_t hidden_dim = model::hidden;

export inline constexpr std::uint64_t seed = model::ple_seed;
export inline constexpr std::uint64_t prime_1 = model::ple_prime_1;
export inline constexpr std::uint64_t gamma = 0x9E3779B97F4A7C15ULL;
export inline constexpr std::uint64_t mix_m1 = 0xBF58476D1CE4E5B9ULL;
export inline constexpr std::uint64_t mix_m2 = 0x94D049BB133111EBULL;
export inline constexpr std::uint64_t base_prime_threshold = model::ple_base_prime - 1;
export inline constexpr std::uint64_t row_divisor = model::ple_divisor;

export inline constexpr std::uint64_t half_bound = (((std::uint64_t{1} << 63U) - 1ULL) / std::uint64_t{vocab_size}) / 2ULL;

[[nodiscard]] consteval auto is_prime(std::uint64_t value) -> bool {
	if (value < 2) {
		return false;
	}
	if (value == 2 || value == 3) {
		return true;
	}
	if (value % 2 == 0 || value % 3 == 0) {
		return false;
	}
	for (auto factor = std::uint64_t{5}; factor <= value / factor; factor += 6) {
		if (value % factor == 0 || value % (factor + 2) == 0) {
			return false;
		}
	}
	return true;
}

/** Generates the `num_heads` consecutive primes strictly greater than `strictly_above`. */
export [[nodiscard]] consteval auto generate_primes(std::uint64_t strictly_above) -> std::array<std::uint32_t, num_heads> {
	auto result = std::array<std::uint32_t, num_heads>{};
	auto candidate = strictly_above + 1;
	for (auto head = std::size_t{0}; head < num_heads; ++head) {
		while (!is_prime(candidate)) {
			++candidate;
		}
		result.at(head) = core::narrow<std::uint32_t>(candidate);
		++candidate;
	}
	return result;
}

export inline constexpr auto primes = generate_primes(base_prime_threshold);

/** Exclusive prefix sums stacking the 16 per-head hash tables end-to-end inside the single PLE table. */
[[nodiscard]] consteval auto compute_offsets(std::array<std::uint32_t, num_heads> const& head_primes)
    -> std::array<std::uint32_t, num_heads> {
	auto offsets = std::array<std::uint32_t, num_heads>{};
	auto running = std::uint64_t{0};
	for (auto head = std::size_t{0}; head < num_heads; ++head) {
		offsets.at(head) = core::narrow<std::uint32_t>(running);
		running += head_primes.at(head);
	}
	return offsets;
}

export inline constexpr auto head_offsets = compute_offsets(primes);

export inline constexpr std::uint32_t unpadded_rows = head_offsets.back() + primes.back();
export inline constexpr std::uint32_t padded_rows =
    core::narrow<std::uint32_t>(((std::uint64_t{unpadded_rows} + row_divisor - 1ULL) / row_divisor) * row_divisor);

static_assert(num_heads == 16);
static_assert(hidden_dim == 2048);
static_assert(primes[0] == 10'000'019, "first prime strictly greater than 9,999,999");
static_assert(primes[15] == 10'000'339, "16th consecutive prime strictly greater than 9,999,999");
static_assert(unpadded_rows == 160'003'086);
static_assert(padded_rows == 160'003'584, "total PLE rows padded up to a multiple of 512");
static_assert(padded_rows % row_divisor == 0);

/** SplitMix64 finalizer matching Hugging Face's Qwen4 PLE multiplier mixer. */
export [[nodiscard]] constexpr auto splitmix64(std::uint64_t state) -> std::uint64_t {
	auto mixed = state;
	mixed = (mixed ^ (mixed >> 30U)) * mix_m1;
	mixed = (mixed ^ (mixed >> 27U)) * mix_m2;
	return mixed ^ (mixed >> 31U);
}

/** Generates the odd signed 64-bit n-gram multipliers for `layer_idx` so `tok * mult` never overflows int64. */
export [[nodiscard]] consteval auto generate_multipliers(std::uint64_t base_seed, std::uint64_t layer_idx)
    -> std::array<std::int64_t, ngram_size> {
	auto const layer_seed = base_seed + (prime_1 * layer_idx);
	auto result = std::array<std::int64_t, ngram_size>{};
	for (auto pos = std::size_t{0}; pos < ngram_size; ++pos) {
		auto const mixed = splitmix64(layer_seed + (gamma * (pos + 1)));
		auto const odd = (2ULL * (mixed % half_bound)) + 1ULL;
		result.at(pos) = core::narrow<std::int64_t>(odd);
	}
	return result;
}

export inline constexpr auto multipliers = generate_multipliers(seed, ple_layer_index);

[[nodiscard]] consteval auto multipliers_in_bounds() -> bool {
	auto constexpr max_int64 = (std::uint64_t{1} << 63U) - 1ULL;
	for (auto const mult : multipliers) {
		if (mult <= 0 || mult % 2 == 0) {
			return false;
		}
		if (static_cast<std::uint64_t>(mult) >= 2ULL * half_bound) {
			return false;
		}
		if (static_cast<std::uint64_t>(mult) * std::uint64_t{vocab_size - 1} > max_int64) {
			return false;
		}
	}
	return true;
}

static_assert(multipliers_in_bounds(), "all PLE multipliers are positive odd int64 values that never overflow tok * mult");

/** Two-token causal n-gram history with EOS-reset semantics; initialized to `{eos_id, eos_id}`. */
export struct PleHistory {
	std::uint32_t prev1 = eos_id;
	std::uint32_t prev2 = eos_id;

	/** Advances history by one token, resetting both prior slots to `eos_id` after an EOS boundary. */
	constexpr auto advance(std::uint32_t token) -> void {
		if (token == eos_id) {
			prev1 = eos_id;
			prev2 = eos_id;
			return;
		}
		prev2 = prev1;
		prev1 = token;
	}

	[[nodiscard]] constexpr auto operator==(PleHistory const&) const -> bool = default;
};

/** The 16 PLE table row indices (8 bigram heads followed by 8 trigram heads) for one token. */
export using RowIds = std::array<std::uint32_t, num_heads>;

/**
 * Computes the 16 exact PLE row IDs for `tok` against `history`, then advances `history` with EOS-reset semantics.
 * All three token IDs must be valid Qwen4 tokens (`< vocab_size`).
 */
export [[nodiscard]] constexpr auto hash_token(PleHistory& history, std::uint32_t tok) -> RowIds {
	core::invariant(tok < vocab_size);
	core::invariant(history.prev1 < vocab_size);
	core::invariant(history.prev2 < vocab_size);
	auto const t0 = std::uint64_t{tok};
	auto const t1 = std::uint64_t{history.prev1};
	// Any token preceding an EOS boundary belongs to a prior document and is replaced by EOS.
	auto const t2 = std::uint64_t{history.prev1 == eos_id ? eos_id : history.prev2};
	auto const term0 = t0 * static_cast<std::uint64_t>(multipliers[0]);
	auto const term1 = t1 * static_cast<std::uint64_t>(multipliers[1]);
	auto const term2 = t2 * static_cast<std::uint64_t>(multipliers[2]);
	auto const mix2 = term0 ^ term1;
	auto const mix3 = mix2 ^ term2;
	auto rows = RowIds{};
	for (auto head = std::size_t{0}; head < heads_per_ngram; ++head) {
		rows.at(head) = core::narrow<std::uint32_t>((mix2 % primes.at(head)) + head_offsets.at(head));
	}
	for (auto head = heads_per_ngram; head < num_heads; ++head) {
		rows.at(head) = core::narrow<std::uint32_t>((mix3 % primes.at(head)) + head_offsets.at(head));
	}
	history.advance(tok);
	return rows;
}

/** Validates every token ID first (failure-transparent), then hashes the batch and updates `history`. */
export [[nodiscard]] auto hash_batch(PleHistory& history, std::span<std::uint32_t const> tokens)
    -> core::Result<std::vector<RowIds>, PleError> {
	if (history.prev1 >= vocab_size || history.prev2 >= vocab_size) {
		return std::unexpected(PleError{.failure = Failure::TokenOutOfRange});
	}
	for (auto const tok : tokens) {
		if (tok >= vocab_size) {
			return std::unexpected(PleError{.failure = Failure::TokenOutOfRange});
		}
	}
	auto next = history;
	auto rows = std::vector<RowIds>{};
	rows.reserve(tokens.size());
	for (auto const tok : tokens) {
		rows.push_back(hash_token(next, tok));
	}
	history = next;
	return rows;
}

/** Owning outcome of an asynchronous PLE batch hash, safe to cross sender boundaries. */
export struct HashedBatch {
	std::vector<RowIds> rows;
	PleHistory next_history;

	[[nodiscard]] auto operator==(HashedBatch const&) const -> bool = default;
};

/** Owning sender resolving a `core::Result<T, PleError>` onto the value or typed error channel. */
export template<class T>
struct ResultSender {
	using sender_concept = exec::sender_t;
	using completion_signatures = exec::completion_signatures<exec::set_value_t(T), exec::set_error_t(PleError)>;

	core::Result<T, PleError> outcome;

	template<class Receiver>
	struct Operation {
		Receiver receiver;
		core::Result<T, PleError> outcome;

		auto start() & noexcept -> void {
			if (outcome) {
				exec::set_value(std::move(receiver), std::move(*outcome));
				return;
			}
			exec::set_error(std::move(receiver), outcome.error());
		}
	};

	template<class Receiver>
	[[nodiscard]] auto connect(Receiver receiver) && noexcept -> Operation<Receiver> {
		return Operation<Receiver>{.receiver = std::move(receiver), .outcome = std::move(outcome)};
	}
};

/** Composable sender computing `hash_batch` on owning inputs; completes with `HashedBatch` or error `PleError`. */
export [[nodiscard]] auto hash_batch_sender(PleHistory history, std::vector<std::uint32_t> tokens) {
	return exec::just(history, std::move(tokens)) | exec::let_value([](PleHistory current, std::vector<std::uint32_t> batch) {
		       auto hashed = hash_batch(current, batch);
		       if (!hashed) {
			       return ResultSender<HashedBatch>{.outcome = std::unexpected(hashed.error())};
		       }
		       return ResultSender<HashedBatch>{.outcome = HashedBatch{.rows = std::move(*hashed), .next_history = current}};
	       });
}

}
