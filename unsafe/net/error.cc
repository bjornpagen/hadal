// SPDX-License-Identifier: AGPL-3.0-only
module;

// errno values are macros: the boundary maps them to a closed cause once.
#include <cerrno>

export module engine.net:error;

import std;
import engine.core;

namespace engine::net {

export enum class Stage : std::uint8_t { Socket, Option, Bind, Listen, Resolve, Accept, Connect, Queue, Watch, Wait, Signal };

export enum class Cause : std::uint8_t { Exhausted, AddressInUse, Refused, Denied, Invalid };

export struct [[nodiscard]] NetError {
	Stage stage;
	Cause cause;
	/** The system's error number, for rendering only; decisions read `cause`. */
	std::int32_t code;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (cause) {
		case Cause::Exhausted:
		case Cause::AddressInUse:
		case Cause::Refused:
			return core::Retry::Transient;
		case Cause::Denied:
		case Cause::Invalid:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] constexpr auto operator==(NetError const&) const -> bool = default;
};

constexpr auto stage_names = std::array<std::string_view, 11>{
    "opening a socket",       "setting a socket option",      "binding the listening address", "listening",
    "resolving an address",   "accepting a connection",       "connecting",                    "opening the readiness queue",
    "watching a descriptor",  "waiting for readiness",        "subscribing to the stop signals",
};
static_assert(std::to_underlying(Stage::Signal) + 1 == stage_names.size());

constexpr auto cause_names = std::array<std::string_view, 5>{
    "descriptors, buffers or memory ran out", "the address is still in use", "nothing listens at the address",
    "the process lacks the privilege",        "the system refused the call",
};
static_assert(std::to_underlying(Cause::Invalid) + 1 == cause_names.size());

export [[nodiscard]] auto describe(NetError const& error) -> std::string {
	return std::format("{} failed: {} (errno {})", stage_names.at(std::to_underlying(error.stage)),
	                   cause_names.at(std::to_underlying(error.cause)), error.code);
}

[[nodiscard]] auto cause_of(int code) -> Cause {
	switch (code) {
	case EMFILE:
	case ENFILE:
	case ENOBUFS:
	case ENOMEM:
		return Cause::Exhausted;
	case EADDRINUSE:
		return Cause::AddressInUse;
	case ECONNREFUSED:
		return Cause::Refused;
	case EACCES:
	case EPERM:
		return Cause::Denied;
	default:
		return Cause::Invalid;
	}
}

[[nodiscard]] auto failure(Stage stage, int code) -> NetError {
	return NetError{.stage = stage, .cause = cause_of(code), .code = code};
}

[[nodiscard]] auto failed(Stage stage, int code) -> std::unexpected<NetError> {
	return std::unexpected(failure(stage, code));
}

}
