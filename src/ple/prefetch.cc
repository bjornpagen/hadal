// SPDX-License-Identifier: AGPL-3.0-only
export module engine.ple:prefetch;

import std;
import engine.core;
import engine.exec;
import engine.thread_pool;
import :error;
import :hash;

namespace engine::ple {

/** Storage element format of the host-RAM Layer-2 PLE embedding table. */
export enum class PleFormat : std::uint8_t {
	Bf16,
	Fp8E4m3,
};

export [[nodiscard]] constexpr auto element_bytes(PleFormat format) -> std::size_t {
	switch (format) {
	case PleFormat::Bf16:
		return 2;
	case PleFormat::Fp8E4m3:
		return 1;
	}
	std::unreachable();
}

export [[nodiscard]] constexpr auto row_bytes(PleFormat format) -> std::size_t {
	return head_dim * element_bytes(format);
}

export [[nodiscard]] constexpr auto token_bytes(PleFormat format) -> std::size_t {
	return num_heads * row_bytes(format);
}

export [[nodiscard]] constexpr auto table_bytes(PleFormat format) -> std::size_t {
	return std::size_t{padded_rows} * row_bytes(format);
}

static_assert(row_bytes(PleFormat::Bf16) == 256);
static_assert(row_bytes(PleFormat::Fp8E4m3) == 128);
static_assert(token_bytes(PleFormat::Bf16) == 4096);
static_assert(token_bytes(PleFormat::Fp8E4m3) == 2048);

[[nodiscard]] auto validate_gather(PleFormat format, std::span<std::byte const> table, std::span<RowIds const> batch_rows,
                                   std::span<std::byte> staging) -> core::Result<std::size_t, PleError> {
	auto const stride = row_bytes(format);
	if (table.size() % stride != 0) {
		return std::unexpected(PleError{.failure = Failure::TableSizeMismatch});
	}
	auto const table_rows = table.size() / stride;
	auto const per_token = token_bytes(format);
	if (batch_rows.size() > std::numeric_limits<std::size_t>::max() / per_token) {
		return std::unexpected(PleError{.failure = Failure::DestinationTooSmall});
	}
	auto const required = batch_rows.size() * per_token;
	if (staging.size() < required) {
		return std::unexpected(PleError{.failure = Failure::DestinationTooSmall});
	}
	for (auto const& rows : batch_rows) {
		for (auto const row : rows) {
			if (std::size_t{row} >= table_rows) {
				return std::unexpected(PleError{.failure = Failure::RowOutOfRange});
			}
		}
	}
	return required;
}

auto copy_token_rows(PleFormat format, std::span<std::byte const> table, RowIds const& rows, std::span<std::byte> destination) -> void {
	auto const stride = row_bytes(format);
	for (auto head = std::size_t{0}; head < num_heads; ++head) {
		auto const src_offset = std::size_t{rows.at(head)} * stride;
		auto const dst_offset = head * stride;
		std::ranges::copy(table.subspan(src_offset, stride), destination.subspan(dst_offset, stride).begin());
	}
}

/**
 * Stateless Layer-2 PLE gather engine configured for one element format. Borrows read-only table storage and
 * caller-owned staging memory only for the duration of a synchronous call, keeping memory ownership at the boundary.
 */
export class Prefetcher {
public:
	explicit constexpr Prefetcher(PleFormat format) : format_{format} {}

	[[nodiscard]] constexpr auto format() const -> PleFormat {
		return format_;
	}

	/** Gathers precomputed `batch_rows` (`16 x 128` elements per token) into `staging`, returning bytes written. */
	[[nodiscard]] auto gather_rows(std::span<std::byte const> table, std::span<RowIds const> batch_rows, std::span<std::byte> staging) const
	    -> core::Result<std::size_t, PleError> {
		auto const required = validate_gather(format_, table, batch_rows, staging);
		if (!required) {
			return std::unexpected(required.error());
		}
		auto const per_token = token_bytes(format_);
		for (auto index = std::size_t{0}; index < batch_rows.size(); ++index) {
			copy_token_rows(format_, table, batch_rows[index], staging.subspan(index * per_token, per_token));
		}
		return *required;
	}

	/** Parallel `gather_rows` across `pool`; every token writes its own disjoint slice of `staging`. */
	[[nodiscard]] auto gather_rows_parallel(thread_pool::Pool& pool, std::span<std::byte const> table, std::span<RowIds const> batch_rows,
	                                        std::span<std::byte> staging) const -> core::Result<std::size_t, PleError> {
		auto const required = validate_gather(format_, table, batch_rows, staging);
		if (!required) {
			return std::unexpected(required.error());
		}
		auto const per_token = token_bytes(format_);
		auto const format = format_;
		pool.share(batch_rows.size(), [format, table, batch_rows, staging, per_token](std::size_t index) {
			copy_token_rows(format, table, batch_rows[index], staging.subspan(index * per_token, per_token));
		});
		return *required;
	}

	/** Hashes `tokens` against `history` and gathers their rows from a full-size PLE table into `staging`. */
	[[nodiscard]] auto gather(std::span<std::byte const> table, std::span<std::uint32_t const> tokens, PleHistory& history,
	                          std::span<std::byte> staging) const -> core::Result<std::size_t, PleError> {
		if (table.size() < table_bytes(format_) || table.size() % row_bytes(format_) != 0) {
			return std::unexpected(PleError{.failure = Failure::TableSizeMismatch});
		}
		auto next = history;
		auto const batch_rows = hash_batch(next, tokens);
		if (!batch_rows) {
			return std::unexpected(batch_rows.error());
		}
		auto const written = gather_rows(table, *batch_rows, staging);
		if (!written) {
			return std::unexpected(written.error());
		}
		history = next;
		return *written;
	}

	/** Parallel version of `gather` distributing token copies across `pool`. */
	[[nodiscard]] auto gather_parallel(thread_pool::Pool& pool, std::span<std::byte const> table, std::span<std::uint32_t const> tokens,
	                                   PleHistory& history, std::span<std::byte> staging) const -> core::Result<std::size_t, PleError> {
		if (table.size() < table_bytes(format_) || table.size() % row_bytes(format_) != 0) {
			return std::unexpected(PleError{.failure = Failure::TableSizeMismatch});
		}
		auto next = history;
		auto const batch_rows = hash_batch(next, tokens);
		if (!batch_rows) {
			return std::unexpected(batch_rows.error());
		}
		auto const written = gather_rows_parallel(pool, table, *batch_rows, staging);
		if (!written) {
			return std::unexpected(written.error());
		}
		history = next;
		return *written;
	}

private:
	PleFormat format_;
};

/** Owning sender that gathers `batch_rows` from an owned table slice into a fresh staging vector. */
export [[nodiscard]] auto gather_owned_sender(PleFormat format, std::vector<std::byte> table, std::vector<RowIds> batch_rows) {
	return exec::just(format, std::move(table), std::move(batch_rows)) |
	       exec::let_value([](PleFormat fmt, std::vector<std::byte> owned_table, std::vector<RowIds> rows) {
		       auto staging = std::vector<std::byte>(rows.size() * token_bytes(fmt));
		       auto const prefetcher = Prefetcher{fmt};
		       auto const gathered = prefetcher.gather_rows(owned_table, rows, staging);
		       if (!gathered) {
			       return ResultSender<std::vector<std::byte>>{.outcome = std::unexpected(gathered.error())};
		       }
		       return ResultSender<std::vector<std::byte>>{.outcome = std::move(staging)};
	       });
}

}
