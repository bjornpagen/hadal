// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver_double:cuda_device;

import std;
import engine.core;
import engine.driver;
import :machine;
import :ledger;

namespace engine::driver_double {

auto fake_init(unsigned int flags) -> Status {
	if (flags != 0) {
		return Status::InvalidValue;
	}
	auto& m = state();
	m.initialized = m.machine.init == Status::Success;
	return m.machine.init;
}

auto fake_driver_get_version(int* version) -> Status { *version = state().machine.driver_version; return Status::Success; }

auto fake_device_get_count(int* count) -> Status {
	if (!state().initialized) {
		return Status::NotInitialized;
	}
	*count = core::narrow<int>(state().machine.cards.size());
	return Status::Success;
}

auto fake_device_get(CUdevice* device, int ordinal) -> Status {
	if (!card_exists(ordinal)) {
		return Status::InvalidDevice;
	}
	*device = ordinal;
	return Status::Success;
}

auto fake_device_get_attribute(int* value, driver::Attribute attribute, CUdevice device) -> Status {
	if (!card_exists(device)) {
		return Status::InvalidDevice;
	}
	auto const& model = card(device);
	auto const pci = pci_of(device);
	switch (attribute) {
	case driver::Attribute::HostNumaId: *value = model.host_numa_id; return Status::Success;
	case driver::Attribute::MultiprocessorCount: *value = model.sm_count; return Status::Success;
	case driver::Attribute::PciBusId: *value = core::narrow<int>(pci.bus); return Status::Success;
	case driver::Attribute::PciDeviceId: *value = core::narrow<int>(pci.device); return Status::Success;
	case driver::Attribute::PciDomainId: *value = core::narrow<int>(pci.domain); return Status::Success;
	case driver::Attribute::ComputeCapabilityMajor: *value = model.compute_major; return Status::Success;
	case driver::Attribute::ComputeCapabilityMinor: *value = model.compute_minor; return Status::Success;
	case driver::Attribute::MaxPersistingL2CacheSize: *value = model.max_persisting_l2_bytes; return Status::Success;
	case driver::Attribute::MaxAccessPolicyWindowSize: *value = model.max_access_policy_window_bytes; return Status::Success;
	}
	return Status::InvalidValue;
}

auto fake_device_total_mem(std::size_t* bytes, CUdevice device) -> Status {
	if (!card_exists(device)) {
		return Status::InvalidDevice;
	}
	*bytes = card(device).memory_bytes;
	return Status::Success;
}

auto fake_device_can_access_peer(int* can, CUdevice from, CUdevice to) -> Status {
	if (!card_exists(from) || !card_exists(to) || from == to) {
		return Status::InvalidDevice;
	}
	*can = card(from).reaches_peer ? 1 : 0;
	return Status::Success;
}

auto fake_device_get_p2p_attribute(int* value, driver::PeerAttribute attribute, CUdevice from, CUdevice to) -> Status {
	if (!card_exists(from) || !card_exists(to) || from == to) {
		return Status::InvalidDevice;
	}
	auto const& model = card(from);
	switch (attribute) {
	case driver::PeerAttribute::PerformanceRank: *value = model.peer_performance_rank; return Status::Success;
	case driver::PeerAttribute::AccessSupported: *value = model.reaches_peer ? 1 : 0; return Status::Success;
	case driver::PeerAttribute::NativeAtomicSupported: *value = model.native_atomics ? 1 : 0; return Status::Success;
	}
	return Status::InvalidValue;
}

auto fake_primary_ctx_retain(CUcontext* context, CUdevice device) -> Status {
	if (!card_exists(device)) {
		return Status::InvalidDevice;
	}
	auto& record = state().contexts[static_cast<std::size_t>(device)];
	++record.retains;
	*context = reinterpret_cast<CUcontext>(&record);
	return Status::Success;
}

auto fake_primary_ctx_release(CUdevice device) -> Status {
	if (!card_exists(device)) {
		return Status::InvalidDevice;
	}
	auto& record = state().contexts[static_cast<std::size_t>(device)];
	if (record.retains == 0) {
		violate(Violation::DoubleRelease);
		return Status::InvalidContext;
	}
	if (--record.retains == 0) {
		destroy_context(device);
	}
	return Status::Success;
}

auto fake_ctx_set_current(CUcontext context) -> Status {
	if (context == nullptr) {
		state().current.reset();
		return Status::Success;
	}
	auto const ordinal = context_ordinal(context);
	if (!ordinal) {
		return Status::InvalidContext;
	}
	state().current = *ordinal;
	return Status::Success;
}

auto fake_ctx_set_limit(driver::Limit limit, std::size_t value) -> Status {
	auto const ordinal = current();
	if (!ordinal) {
		return Status::InvalidContext;
	}
	if (limit != driver::Limit::StackSize && limit != driver::Limit::PersistingL2CacheSize) {
		return Status::InvalidValue;
	}
	state().contexts[static_cast<std::size_t>(*ordinal)].limits[limit] = value;
	return Status::Success;
}

auto fake_ctx_enable_peer_access(CUcontext peer_context, unsigned int flags) -> Status {
	auto const from = current();
	auto const to = from ? context_ordinal(peer_context) : std::nullopt;
	if (!from || !to) {
		return Status::InvalidContext;
	}
	if (flags != 0 || *to == *from) {
		return Status::InvalidValue;
	}
	if (!card(*from).reaches_peer) {
		return Status::PeerAccessUnsupported;
	}
	return state().peers.insert({*from, *to}).second ? Status::Success : Status::PeerAccessAlreadyEnabled;
}

}
