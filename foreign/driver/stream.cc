// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:stream;

import std;
import engine.core;
import :abi;
import :error;

namespace engine::driver {

export class Context;
export enum class Timing : std::uint8_t { Off, On };
export enum class EventState : std::uint8_t { Pending, Complete };

export template<Timing T>
class Marker;

struct StreamState {
	decltype(Api::stream_destroy) destroy{};
	decltype(Api::stream_wait_event) wait_event{};
	CUdevice ordinal = 0;
	CUstream handle = nullptr;
};

auto release_stream(StreamState& s) noexcept -> void {
	if (s.destroy.function != nullptr) {
		std::ignore = s.destroy(s.handle);
	}
}

/** Non-blocking stream of one card: ordered work, never synchronizing with the legacy default stream. */
export class Stream {
public:
	template<Timing T>
	[[nodiscard]] auto wait(Marker<T> const& marker) const -> core::Result<void, DeviceError>;
	[[nodiscard]] auto ordinal() const -> CUdevice { return state_->ordinal; }

private:
	friend class Context;
	template<Timing T>
	friend class Marker;
	Stream(Api const& api, CUdevice ordinal, CUstream handle) noexcept
	    : state_{{.destroy = api.stream_destroy, .wait_event = api.stream_wait_event, .ordinal = ordinal, .handle = handle}} {}
	Owned<StreamState, release_stream> state_;
};

struct MarkerState {
	decltype(Api::event_destroy) destroy{};
	decltype(Api::event_record) record{};
	decltype(Api::event_query) query{};
	decltype(Api::event_elapsed_time) elapsed{};
	CUdevice ordinal = 0;
	CUevent handle = nullptr;
};

auto release_marker(MarkerState& m) noexcept -> void {
	if (m.destroy.function != nullptr) {
		std::ignore = m.destroy(m.handle);
	}
}

/** Completion marker of one card; `Timing::On` additionally records timestamps for profiler spans. */
export template<Timing T>
class Marker {
public:
	[[nodiscard]] auto record(Stream const& stream) const -> core::Result<void, DeviceError> {
		core::invariant(stream.state_->ordinal == state_->ordinal);
		return call(state_->record, state_->handle, stream.state_->handle);
	}

	[[nodiscard]] auto query() const -> core::Result<EventState, DeviceError> {
		if (auto const status = state_->query(state_->handle); status == Status::NotReady) {
			return EventState::Pending;
		} else if (status != Status::Success) {
			return std::unexpected(DeviceError{.reason = Failure{.symbol = state_->query.symbol, .status = status}});
		}
		return EventState::Complete;
	}

	[[nodiscard]] auto wait_until(std::chrono::steady_clock::time_point deadline) const -> core::Result<EventState, DeviceError> {
		return poll_until(deadline, [&] { return query(); }, [](auto const& s) { return !s || *s == EventState::Complete; });
	}

	[[nodiscard]] auto since(Marker const& start) const
	    -> core::Result<std::optional<std::chrono::duration<float, std::milli>>, DeviceError>
	    requires(T == Timing::On)
	{
		core::invariant(start.state_->ordinal == state_->ordinal);
		auto ms = 0.0F;
		if (auto const status = state_->elapsed(&ms, start.state_->handle, state_->handle); status == Status::NotReady) {
			return std::optional<std::chrono::duration<float, std::milli>>{};
		} else if (status != Status::Success) {
			return std::unexpected(DeviceError{.reason = Failure{.symbol = state_->elapsed.symbol, .status = status}});
		}
		return std::optional{std::chrono::duration<float, std::milli>{ms}};
	}

	[[nodiscard]] auto ordinal() const -> CUdevice { return state_->ordinal; }

private:
	friend class Context;
	friend class Stream;
	template<Timing U>
	friend class Marker;
	Marker(Api const& api, CUdevice ordinal, CUevent handle) noexcept
	    : state_{{.destroy = api.event_destroy, .record = api.event_record, .query = api.event_query,
	              .elapsed = api.event_elapsed_time, .ordinal = ordinal, .handle = handle}} {}
	Owned<MarkerState, release_marker> state_;
};

export using Event = Marker<Timing::Off>;
export using TimedEvent = Marker<Timing::On>;

template<Timing T>
auto Stream::wait(Marker<T> const& marker) const -> core::Result<void, DeviceError> {
	return call(state_->wait_event, state_->handle, marker.state_->handle, 0U);
}

}
