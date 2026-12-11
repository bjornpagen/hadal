// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver_double:ring;

import std;
import engine.core;
import engine.driver;

namespace engine::driver_double {

export enum class Served : std::uint8_t { Idle, Ran, Exited };

/** Card half of the resident ring in host C++ against the same slot layout (unified addressing under the double). */
export template<driver::Wire D, driver::Wire R, std::size_t Capacity>
class RingDevice {
public:
	explicit RingDevice(driver::CUdeviceptr base)
	    : /* SAFETY: under the fake the device address of mapped memory is its host address, and the ring outlives this. */
	      slots_{reinterpret_cast<device::ring::Slot<D, R>*>(base)} {}

	template<class Body>
	[[nodiscard]] auto step(Body& body) -> Served {
		auto& slot = slots_[device::ring::index(next_, Capacity)];
		if (std::atomic_ref{slot.request.ticket}.load(std::memory_order_acquire) != next_) {
			return Served::Idle;
		}
		auto const command = slot.request.command;
		core::invariant(command == device::ring::Command::Run || command == device::ring::Command::Exit);
		if (command == device::ring::Command::Run) {
			slot.response.result = body(slot.request.descriptor);
		}
		std::atomic_ref{slot.response.ticket}.store(next_, std::memory_order_release);
		++next_;
		return command == device::ring::Command::Run ? Served::Ran : Served::Exited;
	}

private:
	device::ring::Slot<D, R>* slots_;
	std::uint64_t next_ = 1;
};

/** Modelled persistent kernel serving tickets on its own `jthread` until `Exit` or destruction. */
export template<driver::Wire D, driver::Wire R, std::size_t Capacity, class Body>
class RingKernel {
public:
	RingKernel(driver::CUdeviceptr base, Body serve)
	    : thread_{[device = RingDevice<D, R, Capacity>{base}, body = std::move(serve)](std::stop_token const& stop) mutable {
		      while (!stop.stop_requested()) {
			      if (device.step(body) == Served::Exited) {
				      return;
			      }
			      std::this_thread::yield();
		      }
	      }} {}

private:
	std::jthread thread_;
};

}
