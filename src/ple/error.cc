// SPDX-License-Identifier: AGPL-3.0-only
export module engine.ple:error;

import std;
import engine.core;

namespace engine::ple {

/** Why a PLE hash or prefetch request could not be satisfied. */
export enum class Failure : std::uint8_t {
	/** A token identifier is at or above the Qwen4 vocabulary size. */
	TokenOutOfRange,
	/** The PLE table byte span is not aligned to whole rows or is too small for the indexed rows. */
	TableSizeMismatch,
	/** A computed or supplied row index lies past the end of the table. */
	RowOutOfRange,
	/** Caller staging buffer cannot hold all gathered token rows. */
	DestinationTooSmall,
};

export struct [[nodiscard]] PleError {
	Failure failure;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::TokenOutOfRange:
		case Failure::TableSizeMismatch:
		case Failure::RowOutOfRange:
		case Failure::DestinationTooSmall:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(PleError const&) const -> bool = default;
};

}
