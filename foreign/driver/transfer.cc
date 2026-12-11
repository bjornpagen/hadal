// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:transfer;

import std;
import engine.core;
import :abi;
import :error;
import :stream;

namespace engine::driver {

/** Finished transfer outcome: both moved-in owners plus whether the copy succeeded. */
export template<class Destination, class Source>
struct Delivered {
	Destination destination;
	Source source;
	core::Result<void, DeviceError> copied;
};

export class Context;

/**
 * In-flight async copy owning both buffers until its completion event fires, preventing host use or deallocation under
 * active DMA. Destroying a still-pending transfer is an invariant violation; failed enqueues finish immediately and
 * still return both owners.
 */
export template<class Destination, class Source>
class Transfer {
public:
	Transfer(Transfer const&) = delete;
	auto operator=(Transfer const&) -> Transfer& = delete;
	Transfer(Transfer&& other) noexcept : owners_{std::exchange(other.owners_, std::nullopt)}, progress_{std::move(other.progress_)} {}

	auto operator=(Transfer&& other) noexcept -> Transfer& {
		std::swap(owners_, other.owners_);
		std::swap(progress_, other.progress_);
		return *this;
	}

	~Transfer() {
		// Freeing a buffer the copy engine is still reading or writing is undefined on the card: the owner must wait.
		if (owners_) {
			core::invariant(poll() == EventState::Complete);
		}
	}

	[[nodiscard]] auto poll() -> EventState {
		auto const* const event = std::get_if<Event>(&progress_);
		if (event == nullptr) {
			return EventState::Complete;
		}
		auto const state = event->query();
		if (!state) {
			progress_ = state.error();
			return EventState::Complete;
		}
		return *state;
	}

	[[nodiscard]] auto wait_until(std::chrono::steady_clock::time_point deadline) -> EventState {
		return poll_until(
		    deadline, [&] { return poll(); }, [](EventState state) { return state == EventState::Complete; });
	}

	[[nodiscard]] auto try_finish() -> std::optional<Delivered<Destination, Source>> {
		if (!owners_ || poll() == EventState::Pending) {
			return std::nullopt;
		}
		auto owners = std::exchange(owners_, std::nullopt);
		auto copied = std::holds_alternative<DeviceError>(progress_)
		                  ? core::Result<void, DeviceError>{std::unexpected(std::get<DeviceError>(progress_))}
		                  : core::Result<void, DeviceError>{};
		return Delivered<Destination, Source>{
		    .destination = std::move(owners->destination),
		    .source = std::move(owners->source),
		    .copied = std::move(copied),
		};
	}

private:
	friend class Context;

	struct Owners {
		Destination destination;
		Source source;
	};

	Transfer(Destination destination, Source source, std::variant<Event, DeviceError> progress)
	    : owners_{Owners{.destination = std::move(destination), .source = std::move(source)}}, progress_{std::move(progress)} {}

	std::optional<Owners> owners_;
	std::variant<Event, DeviceError> progress_;
};

}
