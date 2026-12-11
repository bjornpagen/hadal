// SPDX-License-Identifier: AGPL-3.0-only
//
// Host half of the resident ring: re-exports the device header verbatim and adds release/acquire publication.
export module engine.driver:ring;

import std;

export extern "C++" {
#include "ring/ring.h"
}

namespace engine::driver {

export template<class D, class R>
auto publish_run(device::ring::Slot<D, R>& slot, std::uint64_t ticket, D const& descriptor) -> void {
	slot.request.command = device::ring::Command::Run;
	slot.request.descriptor = descriptor;
	std::atomic_ref{slot.request.ticket}.store(ticket, std::memory_order_release);
}

export template<class D, class R>
auto publish_exit(device::ring::Slot<D, R>& slot, std::uint64_t ticket) -> void {
	slot.request.command = device::ring::Command::Exit;
	std::atomic_ref{slot.request.ticket}.store(ticket, std::memory_order_release);
}

export template<class D, class R>
[[nodiscard]] auto answered(device::ring::Slot<D, R>& slot) -> std::uint64_t {
	return std::atomic_ref{slot.response.ticket}.load(std::memory_order_acquire);
}

}
