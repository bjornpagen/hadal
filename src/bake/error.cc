// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake:error;

import std;
import engine.core;

namespace engine::bake {

/** Why baking, manifest decoding, repacking, or TP2 shard planning refused an input. */
export enum class Failure : std::uint8_t {
	/** Binary image is shorter than the fixed header or declared size. */
	TruncatedImage,
	/** Binary image does not begin with the `"QW4I"` magic bytes. */
	BadMagic,
	/** Binary image version is not supported by this engine build. */
	UnsupportedVersion,
	/** Header fields contain an invalid enum encoding or inconsistent offsets. */
	CorruptHeader,
	/** A tensor entry offset is not 128-byte aligned. */
	MisalignedEntry,
	/** A tensor entry byte range extends past the end of the image. */
	OutOfBoundsEntry,
	/** Two tensor entries overlap in payload storage. */
	OverlappingEntries,
	/** Computed SHA-256 content digest does not match the manifest digest. */
	DigestMismatch,
	/** Two tensors share the same canonical name or name hash. */
	DuplicateTensor,
	/** A tensor shape violates tile-alignment or model dimension requirements. */
	InvalidShape,
	/** Input buffer byte or element length does not match the declared shape. */
	BufferSizeMismatch,
	/** A weight contains NaN or Inf (including E4M3 NaN codes 0x7F and 0xFF). */
	NonFiniteWeight,
	/** A quantization scale or activation contains NaN or Inf. */
	NonFiniteScale,
	/** A row or column index is outside the tensor dimensions. */
	IndexOutOfRange,
	/** Checkpoint contains a non-visual tensor outside the Qwen4-35B-A3B inventory. */
	UnknownTensor,
	/** Checkpoint is missing a required tensor for the chosen tier and draft configuration. */
	MissingTensor,
	/** Checkpoint tensor shape disagrees with the Qwen4-35B-A3B specification. */
	ShapeMismatch,
	/** Checkpoint tensor dtype disagrees with the chosen precision tier. */
	DtypeMismatch,
};

export struct [[nodiscard]] BakeError {
	Failure failure;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::TruncatedImage:
		case Failure::BadMagic:
		case Failure::UnsupportedVersion:
		case Failure::CorruptHeader:
		case Failure::MisalignedEntry:
		case Failure::OutOfBoundsEntry:
		case Failure::OverlappingEntries:
		case Failure::DigestMismatch:
		case Failure::DuplicateTensor:
		case Failure::InvalidShape:
		case Failure::BufferSizeMismatch:
		case Failure::NonFiniteWeight:
		case Failure::NonFiniteScale:
		case Failure::IndexOutOfRange:
		case Failure::UnknownTensor:
		case Failure::MissingTensor:
		case Failure::ShapeMismatch:
		case Failure::DtypeMismatch:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(BakeError const&) const -> bool = default;
};

[[nodiscard]] constexpr auto refuse(Failure failure) -> std::unexpected<BakeError> {
	return std::unexpected(BakeError{.failure = failure});
}

}
