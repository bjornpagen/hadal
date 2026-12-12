// SPDX-License-Identifier: AGPL-3.0-only
export module engine.ple;

import std;
import engine.core;
import engine.exec;
import engine.model;
import engine.thread_pool;

namespace engine::ple {

/** Why a PLE hash or prefetch request could not be satisfied. */
export enum class Failure : std::uint8_t { TokenOutOfRange, TableSizeMismatch, RowOutOfRange, DestinationTooSmall };

export struct [[nodiscard]] PleError {
	Failure failure;
	[[nodiscard]] constexpr auto retry() const -> core::Retry { return core::Retry::Permanent; }
	[[nodiscard]] constexpr auto operator==(PleError const&) const -> bool = default;
};

template<std::integral To, std::integral From, model::Count N>
[[nodiscard]] consteval auto narrow_model_array(model::Array<From, N> const& src) -> std::array<To, N> {
	auto out = std::array<To, N>{};
	for (auto i = std::size_t{0}; i < N; ++i) { out.at(i) = core::narrow<To>(src[i]); }
	return out;
}

export inline constexpr std::uint32_t vocab_size = core::narrow<std::uint32_t>(model::vocab);
export inline constexpr std::uint32_t eos_id = core::narrow<std::uint32_t>(model::eos_token);
export inline constexpr std::size_t layer_index = model::ple_layer_idx;
export inline constexpr std::size_t ngram_size = model::ple_ngram_size;
export inline constexpr std::size_t heads_per_ngram = model::ple_heads_per_ngram;
export inline constexpr std::size_t num_heads = model::ple_num_heads;
export inline constexpr std::size_t head_dim = model::ple_head_dim;
export inline constexpr std::size_t hidden_dim = model::hidden;
export inline constexpr auto primes = narrow_model_array<std::uint32_t>(model::ple_primes);
export inline constexpr auto head_offsets = narrow_model_array<std::uint32_t>(model::ple_head_offsets);
export inline constexpr auto multipliers = narrow_model_array<std::int64_t>(model::ple_layer_multipliers);
export inline constexpr std::uint32_t unpadded_rows = core::narrow<std::uint32_t>(model::ple_unpadded_rows);
export inline constexpr std::uint32_t padded_rows = core::narrow<std::uint32_t>(model::ple_total_rows);

// Fused gathers skip row validation because every residue lands in the unpadded table.
static_assert(unpadded_rows <= padded_rows);
static_assert(std::ranges::all_of(std::views::iota(std::size_t{0}, num_heads), [](std::size_t h) {
	return primes[h] > 0 && std::uint64_t{head_offsets[h]} + primes[h] <= unpadded_rows;
}));

/** Two-token causal n-gram history with EOS-reset semantics; initialized to `{eos_id, eos_id}`. */
export struct PleHistory {
	std::uint32_t prev1 = eos_id;
	std::uint32_t prev2 = eos_id;
	constexpr auto advance(std::uint32_t token) -> void { prev2 = token == eos_id ? eos_id : prev1; prev1 = token; }
	[[nodiscard]] constexpr auto operator==(PleHistory const&) const -> bool = default;
};

/** The 16 PLE table row indices (8 bigram heads followed by 8 trigram heads) for one token. */
export using RowIds = std::array<std::uint32_t, num_heads>;

[[nodiscard]] constexpr auto hash_rows(PleHistory history, std::uint32_t tok) -> RowIds {
	// Any token preceding an EOS boundary belongs to a prior document and is replaced by EOS.
	auto const t2 = std::uint64_t{history.prev1 == eos_id ? eos_id : history.prev2};
	auto const mix2 = (std::uint64_t{tok} * static_cast<std::uint64_t>(multipliers[0])) ^
	                  (std::uint64_t{history.prev1} * static_cast<std::uint64_t>(multipliers[1]));
	auto const mix3 = mix2 ^ (t2 * static_cast<std::uint64_t>(multipliers[2]));
	// Pack-unrolling keeps every prime divisor a compile-time constant so codegen emits magic-multiplier multiplies, never divq.
	return [&]<std::size_t... H>(std::index_sequence<H...>) {
		return RowIds{static_cast<std::uint32_t>((((H < heads_per_ngram) ? mix2 : mix3) % primes[H]) + head_offsets[H])...};
	}(std::make_index_sequence<num_heads>{});
}

export [[nodiscard]] constexpr auto history_after(PleHistory initial, std::span<std::uint32_t const> prefix) -> PleHistory {
	// Only the last two IDs can affect a trigram, even when the prefix crosses a batch boundary.
	if (prefix.size() >= 2) { initial.prev1 = prefix[prefix.size() - 2]; }
	if (!prefix.empty()) { initial.advance(prefix.back()); }
	return initial;
}

[[nodiscard]] constexpr auto hash_at(PleHistory initial, std::span<std::uint32_t const> tokens, std::size_t index) -> RowIds {
	return hash_rows(history_after(initial, tokens.first(index)), tokens[index]);
}

[[nodiscard]] auto all_tokens_valid(PleHistory history, std::span<std::uint32_t const> tokens) -> bool {
	auto max_tok = std::max(history.prev1, history.prev2);
	for (auto const tok : tokens) { max_tok = std::max(max_tok, tok); }
	return max_tok < vocab_size;
}

/** Computes the 16 exact PLE row IDs for `tok` against `history`, then advances `history` with EOS-reset semantics. */
export [[nodiscard]] constexpr auto hash_token(PleHistory& history, std::uint32_t tok) -> RowIds {
	core::invariant(tok < vocab_size && history.prev1 < vocab_size && history.prev2 < vocab_size);
	auto const rows = hash_rows(history, tok);
	history.advance(tok);
	return rows;
}

/** Validates every token ID first (failure-transparent), then hashes the batch and updates `history`. */
export [[nodiscard]] auto hash_batch(PleHistory& history, std::span<std::uint32_t const> tokens)
    -> core::Result<std::vector<RowIds>, PleError> {
	if (!all_tokens_valid(history, tokens)) {
		return std::unexpected(PleError{.failure = Failure::TokenOutOfRange});
	}
	// The sized range constructs each 16-head row directly in the final allocation.
	auto rows = std::views::iota(std::size_t{0}, tokens.size()) |
	            std::views::transform([history, tokens](std::size_t i) { return hash_at(history, tokens, i); }) |
	            std::ranges::to<std::vector>();
	history = history_after(history, tokens);
	return rows;
}

/** Owning outcome of an asynchronous PLE batch hash, safe to cross sender boundaries. */
export struct HashedBatch {
	std::vector<RowIds> rows;
	PleHistory next_history;
	[[nodiscard]] auto operator==(HashedBatch const&) const -> bool = default;
};

/** Composable sender computing `hash_batch` on owning inputs; completes with `HashedBatch` or error `PleError`. */
export [[nodiscard]] auto hash_batch_sender(PleHistory history, std::vector<std::uint32_t> tokens) {
	return exec::from_result<HashedBatch, PleError>([history, batch = std::move(tokens)] -> core::Result<HashedBatch, PleError> {
		auto current = history;
		auto hashed = hash_batch(current, batch);
		return hashed ? core::Result<HashedBatch, PleError>{HashedBatch{.rows = std::move(*hashed), .next_history = current}}
		              : std::unexpected(hashed.error());
	});
}

/** Storage element format of the host-RAM Layer-2 PLE embedding table. */
export enum class PleFormat : std::uint8_t { Bf16, Fp8E4m3 };

export [[nodiscard]] constexpr auto element_bytes(PleFormat fmt) -> std::size_t { return fmt == PleFormat::Bf16 ? 2 : 1; }
export [[nodiscard]] constexpr auto row_bytes(PleFormat fmt) -> std::size_t { return head_dim * element_bytes(fmt); }
export [[nodiscard]] constexpr auto token_bytes(PleFormat fmt) -> std::size_t { return num_heads * row_bytes(fmt); }
export [[nodiscard]] constexpr auto table_bytes(PleFormat fmt) -> std::size_t { return std::size_t{padded_rows} * row_bytes(fmt); }

static_assert(row_bytes(PleFormat::Bf16) == 256 && row_bytes(PleFormat::Fp8E4m3) == 128);
static_assert(token_bytes(PleFormat::Bf16) == 4096 && token_bytes(PleFormat::Fp8E4m3) == 2048);

template<class Fn>
constexpr auto dispatch_stride(PleFormat fmt, Fn&& fn) -> decltype(auto) {
	switch (fmt) {
	case PleFormat::Bf16: return std::forward<Fn>(fn).template operator()<row_bytes(PleFormat::Bf16)>();
	case PleFormat::Fp8E4m3: return std::forward<Fn>(fn).template operator()<row_bytes(PleFormat::Fp8E4m3)>();
	}
	std::unreachable();
}

template<std::size_t Stride>
[[nodiscard]] constexpr auto staging_bytes(std::size_t tokens, std::size_t capacity) -> core::Result<std::size_t, PleError> {
	constexpr auto limit = core::narrow<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
	constexpr auto per_token = num_heads * Stride;
	if (tokens > std::min(capacity, limit) / per_token) { return std::unexpected(PleError{.failure = Failure::DestinationTooSmall}); }
	return tokens * per_token;
}

template<std::size_t Stride>
auto gather_token_fixed(std::span<std::byte const> table, RowIds const& rows,
                        std::span<std::byte> staging, std::size_t idx) -> void {
	auto const table_base = table.begin();
	auto const dst_tok = std::next(staging.begin(), static_cast<std::ptrdiff_t>(idx * num_heads * Stride));
	// Validation proved every row index and destination offset in bounds, and table/staging are disjoint; fixed-Stride
	// memcpy lowers to unrolled ascending vector loads/stores with zero per-head branches or calls.
	for (auto h = std::size_t{0}; h < num_heads; ++h) {
		auto const src_off = core::narrow<std::ptrdiff_t>(std::size_t{rows[h]} * Stride);
		auto const dst_off = static_cast<std::ptrdiff_t>(h * Stride);
		std::memcpy(std::to_address(std::next(dst_tok, dst_off)), std::to_address(std::next(table_base, src_off)), Stride);
	}
}

template<std::size_t Stride, class Policy, class Storage>
[[nodiscard]] auto gather_rows_fixed(Policy&& policy, std::span<std::byte const> table, std::span<RowIds const> rows, Storage& out)
    -> core::Result<std::size_t, PleError> {
	if (table.size() % Stride != 0) { return std::unexpected(PleError{.failure = Failure::TableSizeMismatch}); }
	constexpr auto resizable = requires { out.max_size(); out.resize(std::size_t{}); };
	auto const capacity = [&] {
		if constexpr (resizable) { return out.max_size(); }
		else { return out.size(); }
	}();
	auto const bytes = staging_bytes<Stride>(rows.size(), capacity);
	if (!bytes) { return bytes; }
	// Validate the entire batch before allocating or writing any destination bytes.
	auto max_row = std::uint32_t{0};
	for (auto const& ids : rows) {
		for (auto const r : ids) { max_row = std::max(max_row, r); }
	}
	if (!rows.empty() && max_row >= table.size() / Stride) { return std::unexpected(PleError{.failure = Failure::RowOutOfRange}); }
	if constexpr (resizable) { out.resize(*bytes); }
	std::forward<Policy>(policy).share(rows.size(), [table, rows, staging = std::span{out}](std::size_t idx) {
		gather_token_fixed<Stride>(table, rows[idx], staging, idx);
	});
	return bytes;
}

template<std::size_t Stride, class Policy>
[[nodiscard]] auto gather_fixed(Policy&& policy, std::span<std::byte const> table,
                                std::span<std::uint32_t const> tokens, PleHistory& history,
                                std::span<std::byte> staging) -> core::Result<std::size_t, PleError> {
	if (table.size() < std::size_t{padded_rows} * Stride || table.size() % Stride != 0) {
		return std::unexpected(PleError{.failure = Failure::TableSizeMismatch});
	}
	if (!all_tokens_valid(history, tokens)) {
		return std::unexpected(PleError{.failure = Failure::TokenOutOfRange});
	}
	auto const bytes = staging_bytes<Stride>(tokens.size(), staging.size());
	if (!bytes) { return bytes; }
	std::forward<Policy>(policy).share(tokens.size(), [table, tokens, history, staging](std::size_t idx) {
		gather_token_fixed<Stride>(table, hash_at(history, tokens, idx), staging, idx);
	});
	history = history_after(history, tokens);
	return bytes;
}

struct SerialPolicy {
	template<class Fn>
	auto share(std::size_t n, Fn const& fn) const -> void { for (auto i = std::size_t{0}; i < n; ++i) { fn(i); } }
};

/** Stateless Layer-2 PLE gather engine borrowing disjoint table and staging storage for one synchronous call. */
export class Prefetcher {
public:
	explicit constexpr Prefetcher(PleFormat format) : format_{format} {}
	[[nodiscard]] constexpr auto format() const -> PleFormat { return format_; }

	[[nodiscard]] auto gather_rows(std::span<std::byte const> table, std::span<RowIds const> rows, std::span<std::byte> out) const
	    -> core::Result<std::size_t, PleError> {
		return dispatch_stride(format_, [&]<std::size_t S> { return gather_rows_fixed<S>(SerialPolicy{}, table, rows, out); });
	}
	[[nodiscard]] auto gather_rows_parallel(thread_pool::Pool& pool, std::span<std::byte const> table, std::span<RowIds const> rows,
	                                        std::span<std::byte> out) const -> core::Result<std::size_t, PleError> {
		return dispatch_stride(format_, [&]<std::size_t S> { return gather_rows_fixed<S>(pool, table, rows, out); });
	}
	[[nodiscard]] auto gather(std::span<std::byte const> table, std::span<std::uint32_t const> tokens, PleHistory& history,
	                          std::span<std::byte> out) const -> core::Result<std::size_t, PleError> {
		return dispatch_stride(format_, [&]<std::size_t S> { return gather_fixed<S>(SerialPolicy{}, table, tokens, history, out); });
	}
	[[nodiscard]] auto gather_parallel(thread_pool::Pool& pool, std::span<std::byte const> table, std::span<std::uint32_t const> tokens,
	                                   PleHistory& history, std::span<std::byte> out) const -> core::Result<std::size_t, PleError> {
		return dispatch_stride(format_, [&]<std::size_t S> { return gather_fixed<S>(pool, table, tokens, history, out); });
	}

private:
	PleFormat format_;
};

/** Owning sender that gathers `batch_rows` from an owned table slice into a fresh staging vector. */
export [[nodiscard]] auto gather_owned_sender(PleFormat format, std::vector<std::byte> table, std::vector<RowIds> batch_rows) {
	return exec::from_result<std::vector<std::byte>, PleError>(
	    [format, owned_table = std::move(table), rows = std::move(batch_rows)] -> core::Result<std::vector<std::byte>, PleError> {
		    auto staging = std::vector<std::byte>{};
		    auto const ok = dispatch_stride(format, [&]<std::size_t S> { return gather_rows_fixed<S>(SerialPolicy{}, owned_table, rows, staging); });
		    if (!ok) { return std::unexpected(ok.error()); }
		    return staging;
	    });
}

enum class LeaseState : std::uint8_t { Consumed, Live };

/** Lifecycle state of one pinned host-to-GPU PLE DMA staging slot. */
export enum class SlotState : std::uint8_t { Free, Writing, InFlight };

export template<std::size_t Slots>
class StagingRing;

/** Move-only linear token for one staging ring slot in `Phase`; dropping a live lease aborts immediately. */
export template<SlotState Phase>
class [[nodiscard]] SlotLease {
	static_assert(Phase == SlotState::Writing || Phase == SlotState::InFlight);
	using ViewByte = std::conditional_t<Phase == SlotState::Writing, std::byte, std::byte const>;

public:
	SlotLease(SlotLease const&) = delete;
	auto operator=(SlotLease const&) -> SlotLease& = delete;
	constexpr SlotLease(SlotLease&& other) noexcept
	    : slot_{other.slot_}, byte_offset_{other.byte_offset_}, bytes_{other.bytes_},
	      state_{std::exchange(other.state_, LeaseState::Consumed)} {}
	constexpr auto operator=(SlotLease&& other) noexcept -> SlotLease& {
		if (this != &other) {
			core::invariant(state_ == LeaseState::Consumed);
			slot_ = other.slot_; byte_offset_ = other.byte_offset_; bytes_ = other.bytes_;
			state_ = std::exchange(other.state_, LeaseState::Consumed);
		}
		return *this;
	}
	constexpr ~SlotLease() { core::invariant(state_ == LeaseState::Consumed); }

	[[nodiscard]] constexpr auto active() const noexcept -> bool { return state_ == LeaseState::Live; }
	[[nodiscard]] constexpr auto slot() const -> std::size_t { core::invariant(active()); return slot_; }
	[[nodiscard]] constexpr auto byte_offset() const -> std::size_t { core::invariant(active()); return byte_offset_; }
	[[nodiscard]] constexpr auto bytes() const -> std::size_t { core::invariant(active()); return bytes_; }
	[[nodiscard]] constexpr auto view(std::span<ViewByte> backing) const -> std::span<ViewByte> {
		core::invariant(active() && backing.size() >= byte_offset_ && backing.size() - byte_offset_ >= bytes_);
		return backing.subspan(byte_offset_, bytes_);
	}

private:
	template<std::size_t>
	friend class StagingRing;
	constexpr SlotLease(std::size_t slot, std::size_t byte_offset, std::size_t bytes) noexcept
	    : slot_{slot}, byte_offset_{byte_offset}, bytes_{bytes} {}
	constexpr auto consume() noexcept -> void { state_ = LeaseState::Consumed; }

	std::size_t slot_;
	std::size_t byte_offset_;
	std::size_t bytes_;
	LeaseState state_{LeaseState::Live};
};

export using WriteLease = SlotLease<SlotState::Writing>;
export using InFlightLease = SlotLease<SlotState::InFlight>;

/** Fixed-capacity linear state machine governing host-to-GPU PLE DMA staging slots with zero stored borrows. */
export template<std::size_t Slots>
class StagingRing {
	static_assert(Slots > 0, "staging ring must hold at least one slot");

public:
	static constexpr std::size_t capacity = Slots;

	explicit constexpr StagingRing(std::size_t slot_bytes) : slot_bytes_{slot_bytes} {
		core::invariant(slot_bytes_ > 0 && slot_bytes_ <= std::numeric_limits<std::size_t>::max() / Slots);
	}
	StagingRing(StagingRing const&) = delete;
	auto operator=(StagingRing const&) -> StagingRing& = delete;
	constexpr StagingRing(StagingRing&& other) noexcept
	    : slot_bytes_{other.slot_bytes_}, next_slot_{other.next_slot_}, states_{other.states_} { other.states_.fill(SlotState::Free); }
	constexpr auto operator=(StagingRing&& other) noexcept -> StagingRing& {
		if (this != &other) {
			core::invariant(count(SlotState::Free) == Slots);
			slot_bytes_ = other.slot_bytes_; next_slot_ = other.next_slot_; states_ = other.states_;
			other.states_.fill(SlotState::Free);
		}
		return *this;
	}
	constexpr ~StagingRing() { core::invariant(count(SlotState::Free) == Slots); }

	[[nodiscard]] constexpr auto slot_bytes() const noexcept -> std::size_t { return slot_bytes_; }
	[[nodiscard]] constexpr auto total_bytes() const noexcept -> std::size_t { return Slots * slot_bytes_; }
	[[nodiscard]] constexpr auto state(std::size_t slot) const -> SlotState { core::invariant(slot < Slots); return states_[slot]; }
	[[nodiscard]] constexpr auto count(SlotState target) const noexcept -> std::size_t {
		return static_cast<std::size_t>(std::ranges::count(states_, target));
	}

	[[nodiscard]] constexpr auto acquire_write() -> std::optional<WriteLease> {
		for (auto step = std::size_t{0}; step < Slots; ++step) {
			auto const idx = (next_slot_ + step) % Slots;
			if (states_[idx] == SlotState::Free) {
				states_[idx] = SlotState::Writing;
				next_slot_ = (idx + 1) % Slots;
				return WriteLease{idx, idx * slot_bytes_, slot_bytes_};
			}
		}
		return std::nullopt;
	}

	[[nodiscard]] constexpr auto commit_for_dma(WriteLease lease, std::size_t bytes) -> InFlightLease {
		core::invariant(bytes <= slot_bytes_);
		auto const idx = consume_slot(lease);
		states_[idx] = SlotState::InFlight;
		return InFlightLease{idx, idx * slot_bytes_, bytes};
	}

	constexpr auto abort_write(WriteLease lease) -> void { states_[consume_slot(lease)] = SlotState::Free; }
	constexpr auto complete_dma(InFlightLease lease) -> void { states_[consume_slot(lease)] = SlotState::Free; }

private:
	template<SlotState Phase>
	[[nodiscard]] constexpr auto consume_slot(SlotLease<Phase>& lease) -> std::size_t {
		auto const bytes_ok = Phase == SlotState::Writing ? (lease.bytes_ == slot_bytes_) : (lease.bytes_ <= slot_bytes_);
		core::invariant(lease.active() && lease.slot_ < Slots && states_[lease.slot_] == Phase &&
		                lease.byte_offset_ == lease.slot_ * slot_bytes_ && bytes_ok);
		auto const idx = lease.slot_;
		lease.consume();
		return idx;
	}

	std::size_t slot_bytes_;
	std::size_t next_slot_ = 0;
	std::array<SlotState, Slots> states_{};
};

}
