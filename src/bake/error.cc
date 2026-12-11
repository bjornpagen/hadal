// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:error;

import std;
import engine.core;

namespace engine::bake {

/** Why baking, manifest decoding, repacking, or TP2 shard planning refused an input. */
export enum class Failure : std::uint8_t {
	TruncatedImage, BadMagic, UnsupportedVersion, CorruptHeader, MisalignedEntry, OutOfBoundsEntry,
	OverlappingEntries, DigestMismatch, DuplicateTensor, InvalidShape, BufferSizeMismatch, NonFiniteWeight,
	NonFiniteScale, IndexOutOfRange, UnknownTensor, MissingTensor, ShapeMismatch, DtypeMismatch,
};

export struct [[nodiscard]] BakeError {
	Failure failure;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::TruncatedImage: case Failure::BadMagic: case Failure::UnsupportedVersion: case Failure::CorruptHeader:
		case Failure::MisalignedEntry: case Failure::OutOfBoundsEntry: case Failure::OverlappingEntries: case Failure::DigestMismatch:
		case Failure::DuplicateTensor: case Failure::InvalidShape: case Failure::BufferSizeMismatch: case Failure::NonFiniteWeight:
		case Failure::NonFiniteScale: case Failure::IndexOutOfRange: case Failure::UnknownTensor: case Failure::MissingTensor:
		case Failure::ShapeMismatch: case Failure::DtypeMismatch:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}
	[[nodiscard]] constexpr auto operator==(BakeError const&) const -> bool = default;
};

[[nodiscard]] constexpr auto refuse(Failure failure) -> std::unexpected<BakeError> { return std::unexpected(BakeError{.failure = failure}); }

}
