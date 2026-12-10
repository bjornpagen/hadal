// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:error;

import std;
import engine.core;

namespace engine::tune_app {

/** Why a `hadal-tune` CLI parse or BAR0 telemetry read failed. */
export enum class Failure : std::uint8_t {
	/** Command-line arguments were missing, unknown, duplicated, or invalid. */
	InvalidArguments,
	/** Expected BAR0 sysfs telemetry file does not exist (`hadal_bar0.ko` not loaded or GPU absent). */
	Bar0NotFound,
	/** Reading a BAR0 sysfs telemetry file failed permanently. */
	Bar0ReadFailed,
	/** Reading a BAR0 sysfs telemetry file failed transiently due to descriptor or memory exhaustion. */
	Bar0ReadTransient,
	/** BAR0 sysfs telemetry payload could not be parsed as an integer Celsius temperature. */
	Bar0Malformed,
	/** Parsed BAR0 temperature lies outside the GA102 UQ7.5 sensor range `[0, 127]` C. */
	Bar0OutOfRange,
};

export struct [[nodiscard]] Error {
	Failure failure;
	std::string detail;

	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		switch (failure) {
		case Failure::Bar0ReadTransient:
			return core::Retry::Transient;
		case Failure::InvalidArguments:
		case Failure::Bar0NotFound:
		case Failure::Bar0ReadFailed:
		case Failure::Bar0Malformed:
		case Failure::Bar0OutOfRange:
			return core::Retry::Permanent;
		}
		std::unreachable();
	}

	[[nodiscard]] auto operator==(Error const&) const -> bool = default;
};

export [[nodiscard]] auto fail(Failure failure, std::string detail) -> std::unexpected<Error> {
	return std::unexpected(Error{.failure = failure, .detail = std::move(detail)});
}

}
