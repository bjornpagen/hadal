// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:error;

import std;
import engine.bake;
import engine.core;
import engine.driver;
import engine.file;
import engine.hugepage;
import engine.net;
import engine.ple;
import engine.spec;

namespace engine::engine {

/** Closed taxonomy of runtime bring-up, image, hardware, execution, serving, and CLI failures. */
export enum class EngineFault : std::uint8_t {
	ImageInvalid,
	TierMismatch,
	DriverUnavailable,
	WrongMachine,
	PeerAccessFailed,
	KernelLoadFailed,
	AllocationFailed,
	RuntimeFailed,
	BindFailed,
	CliInvalid,
};

/** Classified engine boundary error satisfying `core::Classified` and `openai::Describable`. */
export struct [[nodiscard]] EngineError {
	EngineFault fault;
	std::string detail;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (fault) {
		case EngineFault::AllocationFailed:
		case EngineFault::BindFailed:
			return core::Retry::Transient;
		case EngineFault::ImageInvalid:
		case EngineFault::TierMismatch:
		case EngineFault::DriverUnavailable:
		case EngineFault::WrongMachine:
		case EngineFault::PeerAccessFailed:
		case EngineFault::KernelLoadFailed:
		case EngineFault::RuntimeFailed:
		case EngineFault::CliInvalid:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] auto operator==(EngineError const&) const -> bool = default;
};

static_assert(core::Classified<EngineError>);

export [[nodiscard]] constexpr auto fault_name(EngineFault fault) -> std::string_view {
	switch (fault) {
	case EngineFault::ImageInvalid:
		return "ImageInvalid";
	case EngineFault::TierMismatch:
		return "TierMismatch";
	case EngineFault::DriverUnavailable:
		return "DriverUnavailable";
	case EngineFault::WrongMachine:
		return "WrongMachine";
	case EngineFault::PeerAccessFailed:
		return "PeerAccessFailed";
	case EngineFault::KernelLoadFailed:
		return "KernelLoadFailed";
	case EngineFault::AllocationFailed:
		return "AllocationFailed";
	case EngineFault::RuntimeFailed:
		return "RuntimeFailed";
	case EngineFault::BindFailed:
		return "BindFailed";
	case EngineFault::CliInvalid:
		return "CliInvalid";
	}
	std::unreachable();
}

export [[nodiscard]] auto describe(EngineError const& error) -> std::string {
	if (error.detail.empty()) {
		return std::string{fault_name(error.fault)};
	}
	return std::format("{}: {}", fault_name(error.fault), error.detail);
}

export [[nodiscard]] auto make_error(EngineFault fault, std::string detail) -> EngineError {
	return EngineError{.fault = fault, .detail = std::move(detail)};
}

export [[nodiscard]] auto refuse(EngineFault fault, std::string detail) -> std::unexpected<EngineError> {
	return std::unexpected(make_error(fault, std::move(detail)));
}

[[nodiscard]] constexpr auto bake_failure_name(bake::Failure failure) -> std::string_view {
	switch (failure) {
	case bake::Failure::TruncatedImage:
		return "truncated image";
	case bake::Failure::BadMagic:
		return "bad magic (expected QW4I)";
	case bake::Failure::UnsupportedVersion:
		return "unsupported QW4I version";
	case bake::Failure::CorruptHeader:
		return "corrupt QW4I header";
	case bake::Failure::MisalignedEntry:
		return "misaligned tensor entry";
	case bake::Failure::OutOfBoundsEntry:
		return "tensor entry out of bounds";
	case bake::Failure::OverlappingEntries:
		return "overlapping tensor entries";
	case bake::Failure::DigestMismatch:
		return "SHA-256 content digest mismatch";
	case bake::Failure::DuplicateTensor:
		return "duplicate tensor entry";
	case bake::Failure::InvalidShape:
		return "invalid tensor shape";
	case bake::Failure::BufferSizeMismatch:
		return "buffer size mismatch";
	case bake::Failure::NonFiniteWeight:
		return "non-finite weight";
	case bake::Failure::NonFiniteScale:
		return "non-finite scale";
	case bake::Failure::IndexOutOfRange:
		return "index out of range";
	case bake::Failure::UnknownTensor:
		return "unknown tensor";
	case bake::Failure::MissingTensor:
		return "missing tensor";
	case bake::Failure::ShapeMismatch:
		return "shape mismatch";
	case bake::Failure::DtypeMismatch:
		return "dtype mismatch";
	}
	std::unreachable();
}

export [[nodiscard]] auto from_file_error(std::string_view path, file::FileError const& error) -> EngineError {
	return make_error(EngineFault::ImageInvalid, std::format("cannot map '{}': {}", path, file::describe(error)));
}

export [[nodiscard]] auto from_bake_error(std::string_view path, bake::BakeError const& error) -> EngineError {
	return make_error(EngineFault::ImageInvalid, std::format("invalid QW4I image '{}': {}", path, bake_failure_name(error.failure)));
}

export [[nodiscard]] auto from_net_error(EngineFault fault, net::NetError const& error) -> EngineError {
	return make_error(fault, net::describe(error));
}

export [[nodiscard]] auto from_ple_error(ple::PleError const& error) -> EngineError {
	return make_error(EngineFault::RuntimeFailed,
	                  std::format("PLE prefetcher failure code {}", std::to_underlying(error.failure)));
}

export [[nodiscard]] auto from_spec_error(spec::ControllerError const& error) -> EngineError {
	return make_error(EngineFault::RuntimeFailed,
	                  std::format("speculation controller fault {}", std::to_underlying(error.fault)));
}

export [[nodiscard]] auto from_device_error(driver::DeviceError const& error) -> EngineError {
	struct Visitor {
		[[nodiscard]] auto operator()(driver::DriverUnavailable const& e) const -> EngineError {
			auto const lib = e.library == driver::Library::Cuda ? "CUDA" : "NVML";
			auto const stage = e.stage == driver::LoadStage::Open ? "opening library" : "resolving symbol";
			return make_error(EngineFault::DriverUnavailable,
			                  std::format("{} driver unavailable while {} '{}'", lib, stage, e.name));
		}

		[[nodiscard]] auto operator()(driver::DriverTooOld const& e) const -> EngineError {
			return make_error(EngineFault::WrongMachine,
			                  std::format("CUDA driver version {} is older than required {}", e.found, e.required));
		}

		[[nodiscard]] auto operator()(driver::CardCount const& e) const -> EngineError {
			return make_error(EngineFault::WrongMachine,
			                  std::format("expected 2 RTX 3090 GPUs, found {}", e.found));
		}

		[[nodiscard]] auto operator()(driver::WrongCard const& e) const -> EngineError {
			return make_error(EngineFault::WrongMachine,
			                  std::format("GPU {} failed machine check (fact={}, found={})", e.ordinal, std::to_underlying(e.fact), e.found));
		}

		[[nodiscard]] auto operator()(driver::PeerUnreachable const& e) const -> EngineError {
			return make_error(EngineFault::PeerAccessFailed,
			                  std::format("GPU {} cannot access peer GPU {}", e.from, e.to));
		}

		[[nodiscard]] auto operator()(driver::NotNvlink const& e) const -> EngineError {
			return make_error(EngineFault::PeerAccessFailed,
			                  std::format("GPU {} NVLink {} fault ({})", e.ordinal, e.link, std::to_underlying(e.fault)));
		}

		[[nodiscard]] auto operator()(driver::Failure const& e) const -> EngineError {
			auto const fault = e.status == driver::Status::OutOfMemory            ? EngineFault::AllocationFailed
			                   : e.status == driver::Status::PeerAccessUnsupported ? EngineFault::PeerAccessFailed
			                                                                       : EngineFault::RuntimeFailed;
			return make_error(fault, std::format("CUDA call '{}' failed with status {}", e.symbol, std::to_underlying(e.status)));
		}

		[[nodiscard]] auto operator()(driver::ManagementFailure const& e) const -> EngineError {
			return make_error(EngineFault::WrongMachine,
			                  std::format("NVML call '{}' failed with status {}", e.symbol, std::to_underlying(e.status)));
		}

		[[nodiscard]] auto operator()(driver::ModuleRejected const& e) const -> EngineError {
			return make_error(EngineFault::KernelLoadFailed,
			                  std::format("PTX module rejected (status {}): {}", std::to_underlying(e.status), e.log));
		}

		[[nodiscard]] auto operator()(driver::KernelMissing const& e) const -> EngineError {
			return make_error(EngineFault::KernelLoadFailed, std::format("kernel entry '{}' missing from PTX image", e.entry));
		}

		[[nodiscard]] auto operator()(driver::KernelSignature const& e) const -> EngineError {
			return make_error(EngineFault::KernelLoadFailed,
			                  std::format("kernel '{}' ABI signature mismatch (expected {} bytes)", e.entry, e.expected));
		}

		[[nodiscard]] auto operator()(hugepage::HugepageError const& e) const -> EngineError {
			auto const reason = e.failure == hugepage::Failure::Exhausted ? "hugepage pool exhausted" : "hugepage allocation refused";
			return make_error(EngineFault::AllocationFailed, std::string{reason});
		}
	};
	return std::visit(Visitor{}, error.reason);
}

}
