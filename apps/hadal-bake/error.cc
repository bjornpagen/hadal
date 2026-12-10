// SPDX-License-Identifier: AGPL-3.0-only
export module engine.bake_app:error;

import std;
import engine.core;
import engine.bake;
import engine.file;
import engine.file_write;
import engine.safetensors;

namespace engine::bake_app {

/** Why a `hadal-bake` CLI parse, checkpoint bake, or `"QW4I"` verification refused to proceed. */
export enum class Failure : std::uint8_t {
	/** Command-line arguments were missing, unknown, duplicated, or incompatible. */
	InvalidArguments,
	/** An input checkpoint or DFlash2 directory does not exist or is not a directory. */
	InputDirectoryMissing,
	/** No `.safetensors` shard files were found in an input directory. */
	NoSafetensorsFound,
	/** Opening or mapping an input file failed permanently. */
	FileReadFailed,
	/** Opening or mapping an input file failed due to transient descriptor or address-space exhaustion. */
	FileReadTransient,
	/** Decoding a safetensors shard header or layout failed. */
	SafetensorsInvalid,
	/** Shard planning, MMA repacking, 3-plane lm_head encoding, or `"QW4I"` manifest decoding failed. */
	BakeFailed,
	/** Creating the parent directory for an output image failed. */
	OutputDirectoryFailed,
	/** Writing or atomically committing an output `"QW4I"` image failed permanently. */
	FileWriteFailed,
	/** Writing or committing an output `"QW4I"` image failed transiently (no space or descriptor exhaustion). */
	FileWriteTransient,
	/** A verified `"QW4I"` image's tensor directory does not match the expected Qwen4-35B-A3B inventory. */
	InventoryMismatch,
};

export struct [[nodiscard]] Error {
	Failure failure;
	std::string detail;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::FileReadTransient:
		case Failure::FileWriteTransient:
			return core::Retry::Transient;
		case Failure::InvalidArguments:
		case Failure::InputDirectoryMissing:
		case Failure::NoSafetensorsFound:
		case Failure::FileReadFailed:
		case Failure::SafetensorsInvalid:
		case Failure::BakeFailed:
		case Failure::OutputDirectoryFailed:
		case Failure::FileWriteFailed:
		case Failure::InventoryMismatch:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] auto operator==(Error const&) const -> bool = default;
};

export [[nodiscard]] auto fail(Failure failure, std::string detail) -> std::unexpected<Error> {
	return std::unexpected(Error{.failure = failure, .detail = std::move(detail)});
}

export [[nodiscard]] auto describe_bake_failure(bake::Failure failure) -> std::string_view {
	switch (failure) {
	case bake::Failure::TruncatedImage:
		return "truncated image";
	case bake::Failure::BadMagic:
		return "bad magic (expected \"QW4I\")";
	case bake::Failure::UnsupportedVersion:
		return "unsupported image version";
	case bake::Failure::CorruptHeader:
		return "corrupt image header or directory";
	case bake::Failure::MisalignedEntry:
		return "misaligned tensor entry (must be 128-byte aligned)";
	case bake::Failure::OutOfBoundsEntry:
		return "out-of-bounds tensor entry";
	case bake::Failure::OverlappingEntries:
		return "overlapping tensor entries";
	case bake::Failure::DigestMismatch:
		return "SHA-256 content digest mismatch";
	case bake::Failure::DuplicateTensor:
		return "duplicate tensor name or hash";
	case bake::Failure::InvalidShape:
		return "invalid tensor shape";
	case bake::Failure::BufferSizeMismatch:
		return "tensor byte length mismatch";
	case bake::Failure::NonFiniteWeight:
		return "non-finite weight value (NaN or Inf)";
	case bake::Failure::NonFiniteScale:
		return "non-finite quantization scale";
	case bake::Failure::IndexOutOfRange:
		return "tensor row or column index out of range";
	case bake::Failure::UnknownTensor:
		return "unknown non-visual tensor outside Qwen4-35B-A3B inventory";
	case bake::Failure::MissingTensor:
		return "missing required Qwen4-35B-A3B tensor";
	case bake::Failure::ShapeMismatch:
		return "checkpoint tensor shape disagrees with Qwen4-35B-A3B specification";
	case bake::Failure::DtypeMismatch:
		return "checkpoint tensor dtype disagrees with chosen precision tier";
	}
	std::unreachable();
}

export [[nodiscard]] auto describe_safetensors_failure(safetensors::Failure failure) -> std::string_view {
	switch (failure) {
	case safetensors::Failure::Truncated:
		return "truncated safetensors file";
	case safetensors::Failure::HeaderTooLarge:
		return "safetensors header exceeds maximum bound";
	case safetensors::Failure::HeaderNotJson:
		return "safetensors header is not valid JSON";
	case safetensors::Failure::MalformedEntry:
		return "malformed safetensors tensor entry";
	case safetensors::Failure::UnknownDtype:
		return "unsupported safetensors dtype";
	case safetensors::Failure::DuplicateName:
		return "duplicate tensor name in safetensors header";
	case safetensors::Failure::ShapeOverflow:
		return "safetensors shape byte count overflow";
	case safetensors::Failure::SizeMismatch:
		return "safetensors data range length disagrees with shape";
	case safetensors::Failure::Untiled:
		return "safetensors data ranges do not tile the data section";
	case safetensors::Failure::MalformedMetadata:
		return "malformed safetensors __metadata__ object";
	}
	std::unreachable();
}

export [[nodiscard]] auto describe_write_failure(file_write::Failure failure) -> std::string_view {
	switch (failure) {
	case file_write::Failure::NotFound:
		return "destination parent directory does not exist";
	case file_write::Failure::Permission:
		return "permission denied writing destination";
	case file_write::Failure::NoSpace:
		return "no space left on device";
	case file_write::Failure::Exhausted:
		return "process descriptor limit exhausted";
	case file_write::Failure::IsDirectory:
		return "destination path is an existing directory";
	case file_write::Failure::Io:
		return "filesystem I/O error";
	}
	std::unreachable();
}

export [[nodiscard]] auto from_file_error(std::filesystem::path const& path, file::FileError error) -> Error {
	auto const kind = error.retry() == core::Retry::Transient ? Failure::FileReadTransient : Failure::FileReadFailed;
	return Error{.failure = kind, .detail = std::format("'{}': {}", path.string(), file::describe(error))};
}

export [[nodiscard]] auto from_write_error(std::filesystem::path const& path, file_write::WriteError error) -> Error {
	auto const kind = error.retry() == core::Retry::Transient ? Failure::FileWriteTransient : Failure::FileWriteFailed;
	return Error{.failure = kind, .detail = std::format("'{}': {}", path.string(), describe_write_failure(error.failure))};
}

}
