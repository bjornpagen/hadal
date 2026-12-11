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

constexpr auto fault_names = core::EnumMap<EngineFault, 10>{{{
    {"ImageInvalid", EngineFault::ImageInvalid},
    {"TierMismatch", EngineFault::TierMismatch},
    {"DriverUnavailable", EngineFault::DriverUnavailable},
    {"WrongMachine", EngineFault::WrongMachine},
    {"PeerAccessFailed", EngineFault::PeerAccessFailed},
    {"KernelLoadFailed", EngineFault::KernelLoadFailed},
    {"AllocationFailed", EngineFault::AllocationFailed},
    {"RuntimeFailed", EngineFault::RuntimeFailed},
    {"BindFailed", EngineFault::BindFailed},
    {"CliInvalid", EngineFault::CliInvalid},
}}};

constexpr auto bake_failure_names = core::EnumMap<bake::Failure, 18>{{{
    {"truncated image", bake::Failure::TruncatedImage},
    {"bad magic (expected QW4I)", bake::Failure::BadMagic},
    {"unsupported QW4I version", bake::Failure::UnsupportedVersion},
    {"corrupt QW4I header", bake::Failure::CorruptHeader},
    {"misaligned tensor entry", bake::Failure::MisalignedEntry},
    {"tensor entry out of bounds", bake::Failure::OutOfBoundsEntry},
    {"overlapping tensor entries", bake::Failure::OverlappingEntries},
    {"SHA-256 content digest mismatch", bake::Failure::DigestMismatch},
    {"duplicate tensor entry", bake::Failure::DuplicateTensor},
    {"invalid tensor shape", bake::Failure::InvalidShape},
    {"buffer size mismatch", bake::Failure::BufferSizeMismatch},
    {"non-finite weight", bake::Failure::NonFiniteWeight},
    {"non-finite scale", bake::Failure::NonFiniteScale},
    {"index out of range", bake::Failure::IndexOutOfRange},
    {"unknown tensor", bake::Failure::UnknownTensor},
    {"missing tensor", bake::Failure::MissingTensor},
    {"shape mismatch", bake::Failure::ShapeMismatch},
    {"dtype mismatch", bake::Failure::DtypeMismatch},
}}};

static_assert(fault_names.valid_unique() && bake_failure_names.valid_unique());

export [[nodiscard]] constexpr auto fault_name(EngineFault fault) -> std::string_view {
	return fault_names.name(fault);
}

export [[nodiscard]] auto describe(EngineError const& error) -> std::string {
	return error.detail.empty() ? std::string{fault_name(error.fault)} : std::format("{}: {}", fault_name(error.fault), error.detail);
}

export [[nodiscard]] auto make_error(EngineFault fault, std::string detail) -> EngineError {
	return EngineError{.fault = fault, .detail = std::move(detail)};
}

export [[nodiscard]] auto refuse(EngineFault fault, std::string detail) -> std::unexpected<EngineError> {
	return std::unexpected(make_error(fault, std::move(detail)));
}

export [[nodiscard]] auto from_file_error(std::string_view path, file::FileError const& error) -> EngineError {
	return make_error(EngineFault::ImageInvalid, std::format("cannot map '{}': {}", path, file::describe(error)));
}

export [[nodiscard]] auto from_bake_error(std::string_view path, bake::BakeError const& error) -> EngineError {
	return make_error(EngineFault::ImageInvalid,
	                  std::format("invalid QW4I image '{}': {}", path, bake_failure_names.name(error.failure)));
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
	return core::match(
	    error.reason,
	    [](driver::DriverUnavailable const& e) {
		    auto const lib = e.library == driver::Library::Cuda ? "CUDA" : "NVML";
		    auto const stage = e.stage == driver::LoadStage::Open ? "opening library" : "resolving symbol";
		    return make_error(EngineFault::DriverUnavailable,
		                      std::format("{} driver unavailable while {} '{}'", lib, stage, e.name));
	    },
	    [](driver::DriverTooOld const& e) {
		    return make_error(EngineFault::WrongMachine,
		                      std::format("CUDA driver version {} is older than required {}", e.found, e.required));
	    },
	    [](driver::CardCount const& e) {
		    return make_error(EngineFault::WrongMachine, std::format("expected 2 RTX 3090 GPUs, found {}", e.found));
	    },
	    [](driver::WrongCard const& e) {
		    return make_error(EngineFault::WrongMachine,
		                      std::format("GPU {} failed machine check (fact={}, found={})", e.ordinal, std::to_underlying(e.fact), e.found));
	    },
	    [](driver::PeerUnreachable const& e) {
		    return make_error(EngineFault::PeerAccessFailed, std::format("GPU {} cannot access peer GPU {}", e.from, e.to));
	    },
	    [](driver::NotNvlink const& e) {
		    return make_error(EngineFault::PeerAccessFailed,
		                      std::format("GPU {} NVLink {} fault ({})", e.ordinal, e.link, std::to_underlying(e.fault)));
	    },
	    [](driver::Failure const& e) {
		    auto const fault = e.status == driver::Status::OutOfMemory            ? EngineFault::AllocationFailed
		                       : e.status == driver::Status::PeerAccessUnsupported ? EngineFault::PeerAccessFailed
		                                                                           : EngineFault::RuntimeFailed;
		    return make_error(fault, std::format("CUDA call '{}' failed with status {}", e.symbol, std::to_underlying(e.status)));
	    },
	    [](driver::ManagementFailure const& e) {
		    return make_error(EngineFault::WrongMachine,
		                      std::format("NVML call '{}' failed with status {}", e.symbol, std::to_underlying(e.status)));
	    },
	    [](driver::ModuleRejected const& e) {
		    return make_error(EngineFault::KernelLoadFailed,
		                      std::format("PTX module rejected (status {}): {}", std::to_underlying(e.status), e.log));
	    },
	    [](driver::KernelMissing const& e) {
		    return make_error(EngineFault::KernelLoadFailed, std::format("kernel entry '{}' missing from PTX image", e.entry));
	    },
	    [](driver::KernelSignature const& e) {
		    return make_error(EngineFault::KernelLoadFailed,
		                      std::format("kernel '{}' ABI signature mismatch (expected {} bytes)", e.entry, e.expected));
	    },
	    [](hugepage::HugepageError const& e) {
		    auto const reason = e.failure == hugepage::Failure::Exhausted ? "hugepage pool exhausted" : "hugepage allocation refused";
		    return make_error(EngineFault::AllocationFailed, std::string{reason});
	    });
}

}
