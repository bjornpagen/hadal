// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:error;

import std;
import engine.core;
import engine.hugepage;
import :abi;

namespace engine::driver {

export enum class Library : std::uint8_t { Cuda, Management };
export enum class LoadStage : std::uint8_t { Open, EntryPoint };
export enum class CardFact : std::uint8_t { ComputeCapability, SmCount, MemorySize };
export enum class LinkFault : std::uint8_t { Missing, Down, Elsewhere };

export struct DriverUnavailable {
	Library library; LoadStage stage; std::string_view name;
	[[nodiscard]] constexpr auto operator==(DriverUnavailable const&) const -> bool = default;
};
export struct DriverTooOld {
	int found; int required;
	[[nodiscard]] constexpr auto operator==(DriverTooOld const&) const -> bool = default;
};
export struct CardCount {
	int found;
	[[nodiscard]] constexpr auto operator==(CardCount const&) const -> bool = default;
};
export struct WrongCard {
	CUdevice ordinal; CardFact fact; std::int64_t found;
	[[nodiscard]] constexpr auto operator==(WrongCard const&) const -> bool = default;
};
export struct PeerUnreachable {
	CUdevice from; CUdevice to;
	[[nodiscard]] constexpr auto operator==(PeerUnreachable const&) const -> bool = default;
};
export struct NotNvlink {
	CUdevice ordinal; std::uint32_t link; LinkFault fault;
	[[nodiscard]] constexpr auto operator==(NotNvlink const&) const -> bool = default;
};

/** CUDA driver call error; only `OutOfMemory` is transient because external VRAM pressure can clear. */
export struct Failure {
	std::string_view symbol;
	Status status;
	[[nodiscard]] constexpr auto retry() const -> core::Retry {
		return status == Status::OutOfMemory ? core::Retry::Transient : core::Retry::Permanent;
	}
	[[nodiscard]] constexpr auto operator==(Failure const&) const -> bool = default;
};

export struct ManagementFailure {
	std::string_view symbol; ManagementStatus status;
	[[nodiscard]] constexpr auto operator==(ManagementFailure const&) const -> bool = default;
};
export struct ModuleRejected {
	Status status; std::string log;
	[[nodiscard]] auto operator==(ModuleRejected const&) const -> bool = default;
};
export struct KernelMissing {
	std::string_view entry;
	[[nodiscard]] constexpr auto operator==(KernelMissing const&) const -> bool = default;
};
export struct KernelSignature {
	std::string_view entry; std::size_t expected; std::optional<std::size_t> first; std::optional<std::size_t> second;
	[[nodiscard]] constexpr auto operator==(KernelSignature const&) const -> bool = default;
};

/** Every way bringing up or using the two cards can fail. */
export struct [[nodiscard]] DeviceError {
	std::variant<DriverUnavailable, DriverTooOld, CardCount, WrongCard, PeerUnreachable, NotNvlink, Failure, ManagementFailure,
	             ModuleRejected, KernelMissing, KernelSignature, hugepage::HugepageError>
	    reason;

	[[nodiscard]] auto retry() const -> core::Retry {
		return core::match(
		    reason,
		    [](Failure const& f) { return f.retry(); },
		    [](hugepage::HugepageError const& e) { return e.retry(); },
		    [](DriverUnavailable const&) { return core::Retry::Permanent; },
		    [](DriverTooOld const&) { return core::Retry::Permanent; },
		    [](CardCount const&) { return core::Retry::Permanent; },
		    [](WrongCard const&) { return core::Retry::Permanent; },
		    [](PeerUnreachable const&) { return core::Retry::Permanent; },
		    [](NotNvlink const&) { return core::Retry::Permanent; },
		    [](ManagementFailure const&) { return core::Retry::Permanent; },
		    [](ModuleRejected const&) { return core::Retry::Permanent; },
		    [](KernelMissing const&) { return core::Retry::Permanent; },
		    [](KernelSignature const&) { return core::Retry::Permanent; });
	}

	[[nodiscard]] auto operator==(DeviceError const&) const -> bool = default;
};

/** Calls a CUDA or NVML entry point and maps non-success statuses into `DeviceError`. */
template<Symbol Name, class Ret, class... Parameters, class... Arguments>
[[nodiscard]] auto call(Entry<Name, Ret(Parameters...)> const& entry, Arguments... arguments) -> core::Result<void, DeviceError> {
	auto const status = entry(arguments...);
	if constexpr (std::same_as<Ret, Status>) {
		if (status != Status::Success) {
			return std::unexpected(DeviceError{.reason = Failure{.symbol = entry.symbol, .status = status}});
		}
	} else {
		static_assert(std::same_as<Ret, ManagementStatus>);
		if (status != ManagementStatus::Success) {
			return std::unexpected(DeviceError{.reason = ManagementFailure{.symbol = entry.symbol, .status = status}});
		}
	}
	return {};
}

/** Unique move-only RAII holder running `Release(state)` before clearing or reassigning. */
template<class State, auto Release>
class Owned {
public:
	Owned() = default;
	explicit Owned(State state) noexcept : state_{std::move(state)} {}
	Owned(Owned const&) = delete;
	auto operator=(Owned const&) -> Owned& = delete;
	Owned(Owned&& other) noexcept : state_{std::exchange(other.state_, State{})} {}
	auto operator=(Owned&& other) noexcept -> Owned& {
		if (this != &other) {
			release();
			state_ = std::exchange(other.state_, State{});
		}
		return *this;
	}
	~Owned() { release(); }

	[[nodiscard]] auto get() -> State& { return state_; }
	[[nodiscard]] auto get() const -> State const& { return state_; }
	[[nodiscard]] auto operator->() -> State* { return &state_; }
	[[nodiscard]] auto operator->() const -> State const* { return &state_; }

	auto release() noexcept -> void {
		Release(state_);
		state_ = State{};
	}

private:
	State state_{};
};

/** Polls `step()` at 50 us intervals until `done(outcome)` or `deadline` passes. */
template<class Step, class Done>
[[nodiscard]] auto poll_until(std::chrono::steady_clock::time_point deadline, Step&& step, Done&& done) {
	constexpr auto interval = std::chrono::microseconds{50};
	for (;;) {
		auto outcome = step();
		if (done(outcome) || std::chrono::steady_clock::now() >= deadline) {
			return outcome;
		}
		std::this_thread::sleep_until(std::min(std::chrono::steady_clock::now() + interval, deadline));
	}
}

}
