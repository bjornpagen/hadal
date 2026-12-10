// SPDX-License-Identifier: AGPL-3.0-only
//
// The fake driver's device and pinned host memory.
export module engine.driver_double:cuda_memory;

import std;
import engine.core;
import engine.driver;
import :machine;
import :ledger;

namespace engine::driver_double {

using driver::CUcontext;
using driver::CUdevice;
using driver::CUdeviceptr;
using driver::CUevent;
using driver::CUfunction;
using driver::CUmodule;
using driver::CUstream;
using driver::Status;

auto fake_mem_alloc(CUdeviceptr* address, std::size_t bytes) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto const ordinal = current();
	if (!ordinal) {
		return Status::InvalidContext;
	}
	auto& machine = state();
	auto in_use = std::uint64_t{0};
	for (auto const& [start, block] : machine.device_blocks) {
		in_use += block.ordinal == *ordinal && block.life == Life::Live ? block.bytes : 0;
	}
	for (auto const& [handle, phys] : machine.vmm_handles) {
		in_use += phys.ordinal == *ordinal && phys.life == Life::Live ? phys.bytes : 0;
	}
	if (bytes == 0 || bytes > card(*ordinal).memory_bytes - in_use) {
		return bytes == 0 ? Status::InvalidValue : Status::OutOfMemory;
	}
	*address = machine.next_address;
	machine.device_blocks.emplace(*address, DeviceBlock{.ordinal = *ordinal, .bytes = bytes, .life = Life::Live, .contents = {}});
	machine.next_address += (bytes + 0xffff) & ~std::uint64_t{0xffff};
	return Status::Success;
}

auto fake_mem_free(CUdeviceptr address) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto& machine = state();
	auto const found = machine.device_blocks.find(address);
	if (found == machine.device_blocks.end()) {
		violate(Violation::UnknownHandle);
		return Status::InvalidValue;
	}
	return release(found->second);
}

auto fake_mem_get_allocation_granularity(std::size_t* granularity, driver::MemAllocationProp const* prop,
                                         driver::MemAllocationGranularity option) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	if (granularity == nullptr || prop == nullptr || prop->type != driver::MemAllocationType::Pinned ||
	    prop->location.type != driver::MemLocationType::Device || !card_exists(prop->location.id) ||
	    (option != driver::MemAllocationGranularity::Minimum && option != driver::MemAllocationGranularity::Recommended)) {
		return Status::InvalidValue;
	}
	*granularity = card(prop->location.id).vmm_granularity_bytes;
	return Status::Success;
}

auto fake_mem_create(driver::CUmemGenericAllocationHandle* handle, std::size_t size, driver::MemAllocationProp const* prop,
                     unsigned long long flags) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	if (handle == nullptr || prop == nullptr || flags != 0ULL || prop->type != driver::MemAllocationType::Pinned ||
	    prop->location.type != driver::MemLocationType::Device || !card_exists(prop->location.id)) {
		return Status::InvalidValue;
	}
	auto const ordinal = prop->location.id;
	auto const gran = card(ordinal).vmm_granularity_bytes;
	if (size == 0 || size % gran != 0) {
		return Status::InvalidValue;
	}
	auto& machine = state();
	auto in_use = std::uint64_t{0};
	for (auto const& [start, block] : machine.device_blocks) {
		in_use += block.ordinal == ordinal && block.life == Life::Live ? block.bytes : 0;
	}
	for (auto const& [id, phys] : machine.vmm_handles) {
		in_use += phys.ordinal == ordinal && phys.life == Life::Live ? phys.bytes : 0;
	}
	if (size > card(ordinal).memory_bytes - in_use) {
		return Status::OutOfMemory;
	}
	auto const id = machine.next_vmm_handle++;
	machine.vmm_handles.emplace(id, VmmPhysical{.ordinal = ordinal, .bytes = size, .life = Life::Live, .mappings = 0});
	*handle = id;
	return Status::Success;
}

auto fake_mem_address_reserve(CUdeviceptr* ptr, std::size_t size, std::size_t alignment, CUdeviceptr addr, unsigned long long flags)
    -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto const ordinal = current();
	if (!ordinal) {
		return Status::InvalidContext;
	}
	if (ptr == nullptr || size == 0 || flags != 0ULL || addr != 0 || (alignment != 0 && (alignment & (alignment - 1)) != 0)) {
		return Status::InvalidValue;
	}
	auto& machine = state();
	auto const align = std::max<std::size_t>(alignment, card(*ordinal).vmm_granularity_bytes);
	auto const aligned_start = (machine.next_vmm_address + align - 1) & ~static_cast<CUdeviceptr>(align - 1);
	auto const step = ((size + align - 1) / align) * align;
	machine.vmm_ranges.emplace(
	    aligned_start, VmmRange{.ordinal = *ordinal, .bytes = size, .life = Life::Live, .mapped_handle = std::nullopt, .access = {}});
	machine.next_vmm_address = aligned_start + step;
	*ptr = aligned_start;
	return Status::Success;
}

auto fake_mem_map(CUdeviceptr ptr, std::size_t size, std::size_t offset, driver::CUmemGenericAllocationHandle handle,
                  unsigned long long flags) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	if (flags != 0ULL || offset != 0) {
		return Status::InvalidValue;
	}
	auto& machine = state();
	auto const range_it = machine.vmm_ranges.find(ptr);
	auto const phys_it = machine.vmm_handles.find(handle);
	if (range_it == machine.vmm_ranges.end() || phys_it == machine.vmm_handles.end()) {
		violate(Violation::UnknownHandle);
		return Status::InvalidValue;
	}
	auto& range = range_it->second;
	auto& phys = phys_it->second;
	if (range.life != Life::Live || phys.life != Life::Live || range.bytes != size || phys.bytes != size ||
	    range.mapped_handle.has_value()) {
		return Status::InvalidValue;
	}
	range.mapped_handle = handle;
	range.ordinal = phys.ordinal;
	++phys.mappings;
	return Status::Success;
}

auto fake_mem_set_access(CUdeviceptr ptr, std::size_t size, driver::MemAccessDesc const* desc, std::size_t count) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	if (desc == nullptr || count == 0) {
		return Status::InvalidValue;
	}
	auto& machine = state();
	auto const range_it = machine.vmm_ranges.find(ptr);
	if (range_it == machine.vmm_ranges.end()) {
		violate(Violation::UnknownHandle);
		return Status::InvalidValue;
	}
	auto& range = range_it->second;
	if (range.life != Life::Live || range.bytes != size || !range.mapped_handle.has_value()) {
		return Status::InvalidValue;
	}
	for (auto const& entry : std::span{desc, count}) {
		if (entry.location.type != driver::MemLocationType::Device || !card_exists(entry.location.id)) {
			return Status::InvalidValue;
		}
		if (entry.location.id != range.ordinal && entry.flags != driver::MemAccessFlags::None && !card(entry.location.id).reaches_peer) {
			return Status::PeerAccessUnsupported;
		}
	}
	for (auto const& entry : std::span{desc, count}) {
		range.access[entry.location.id] = entry.flags;
	}
	return Status::Success;
}

auto fake_mem_unmap(CUdeviceptr ptr, std::size_t size) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto& machine = state();
	auto const range_it = machine.vmm_ranges.find(ptr);
	if (range_it == machine.vmm_ranges.end()) {
		violate(Violation::UnknownHandle);
		return Status::InvalidValue;
	}
	auto& range = range_it->second;
	if (range.life != Life::Live || range.bytes != size || !range.mapped_handle.has_value()) {
		violate(Violation::DoubleRelease);
		return Status::InvalidValue;
	}
	auto const handle = *range.mapped_handle;
	range.mapped_handle.reset();
	range.access.clear();
	if (auto const phys_it = machine.vmm_handles.find(handle); phys_it != machine.vmm_handles.end() && phys_it->second.mappings > 0) {
		--phys_it->second.mappings;
	}
	return Status::Success;
}

auto fake_mem_release(driver::CUmemGenericAllocationHandle handle) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto& machine = state();
	auto const found = machine.vmm_handles.find(handle);
	if (found == machine.vmm_handles.end()) {
		violate(Violation::UnknownHandle);
		return Status::InvalidValue;
	}
	return release(found->second);
}

auto fake_mem_address_free(CUdeviceptr ptr, std::size_t size) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto& machine = state();
	auto const found = machine.vmm_ranges.find(ptr);
	if (found == machine.vmm_ranges.end()) {
		violate(Violation::UnknownHandle);
		return Status::InvalidValue;
	}
	if (found->second.bytes != size || found->second.mapped_handle.has_value()) {
		violate(Violation::OutOfBounds);
		return Status::InvalidValue;
	}
	return release(found->second);
}

/** The live block holding `[address, address + bytes)` on `ordinal`, with its contents materialized. */
[[nodiscard]] auto device_range(CUdeviceptr address, std::size_t bytes, CUdevice ordinal) -> std::optional<std::span<std::byte>> {
	auto& blocks = state().device_blocks;
	auto found = blocks.upper_bound(address);
	if (found == blocks.begin()) {
		violate(Violation::OutOfBounds);
		return std::nullopt;
	}
	--found;
	auto& [start, block] = *found;
	auto const offset = address - start;
	if (block.life != Life::Live || block.ordinal != ordinal || offset > block.bytes || block.bytes - offset < bytes) {
		violate(block.ordinal != ordinal ? Violation::WrongContext : Violation::OutOfBounds);
		return std::nullopt;
	}
	block.contents.resize(block.bytes);
	return std::span{block.contents}.subspan(core::narrow<std::size_t>(offset), bytes);
}

/** Whether `[host, host + bytes)` lies inside one live registration: the copies the engine makes are all pinned. */
[[nodiscard]] auto pinned_range(void const* host, std::size_t bytes) -> bool {
	auto const& registrations = state().registrations;
	auto const address = std::bit_cast<std::uintptr_t>(host);
	for (auto const& [base, registration] : registrations) {
		auto const start = std::bit_cast<std::uintptr_t>(base);
		if (registration.life == Life::Live && address >= start && address - start <= registration.bytes &&
		    registration.bytes - (address - start) >= bytes) {
			return true;
		}
	}
	violate(Violation::Unpinned);
	return false;
}

auto fake_mem_host_register(void* host, std::size_t bytes, unsigned int flags) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto const ordinal = current();
	if (!ordinal) {
		return Status::InvalidContext;
	}
	constexpr auto known = driver::host_register_portable | driver::host_register_device_map | driver::host_register_read_only;
	if (host == nullptr || bytes == 0 || (flags & ~known) != 0) {
		return Status::InvalidValue;
	}
	auto& registrations = state().registrations;
	auto const start = std::bit_cast<std::uintptr_t>(host);
	auto const overlaps = std::ranges::any_of(registrations, [&](auto const& entry) {
		auto const other = std::bit_cast<std::uintptr_t>(entry.first);
		return entry.second.life == Life::Live && start < other + entry.second.bytes && other < start + bytes;
	});
	if (overlaps) {
		return Status::HostMemoryAlreadyRegistered;
	}
	registrations.insert_or_assign(host, Registration{.ordinal = *ordinal, .bytes = bytes, .flags = flags, .life = Life::Live});
	return Status::Success;
}

auto fake_mem_host_unregister(void* host) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto& registrations = state().registrations;
	auto const found = registrations.find(host);
	if (found == registrations.end()) {
		violate(Violation::UnknownHandle);
		return Status::HostMemoryNotRegistered;
	}
	return release(found->second);
}

auto fake_mem_host_get_device_pointer(CUdeviceptr* device, void* host, unsigned int flags) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto const ordinal = current();
	if (!ordinal) {
		return Status::InvalidContext;
	}
	auto& registrations = state().registrations;
	auto const found = registrations.find(host);
	if (flags != 0 || found == registrations.end() || found->second.life != Life::Live ||
	    (found->second.flags & driver::host_register_device_map) == 0) {
		return Status::InvalidValue;
	}
	if (found->second.ordinal != *ordinal && (found->second.flags & driver::host_register_portable) == 0) {
		violate(Violation::WrongContext);
		return Status::InvalidValue;
	}
	// Unified addressing: the card reaches pinned memory at the host's own address.
	*device = std::bit_cast<CUdeviceptr>(host);
	return Status::Success;
}

/** The ordinal of a live stream that belongs to the current context. */
[[nodiscard]] auto stream_ordinal(CUstream stream) -> std::optional<CUdevice> {
	auto const ordinal = current();
	auto const* const queue = find_object(stream, Kind::Stream);
	if (!ordinal || !live_object(queue)) {
		return std::nullopt;
	}
	if (queue->ordinal != *ordinal) {
		violate(Violation::WrongContext);
		return std::nullopt;
	}
	return ordinal;
}

// The fake's copies happen when enqueued: the fake runs no work, so ordering is moot and completion is the events'.

auto fake_memcpy_htod_async(CUdeviceptr destination, void const* source, std::size_t bytes, CUstream stream) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto const ordinal = stream_ordinal(stream);
	if (!ordinal) {
		return Status::InvalidHandle;
	}
	auto const to = device_range(destination, bytes, *ordinal);
	if (!to || !pinned_range(source, bytes)) {
		return Status::InvalidValue;
	}
	std::ranges::copy(std::span{static_cast<std::byte const*>(source), bytes}, to->begin());
	advance_clock();
	return Status::Success;
}

auto fake_memcpy_dtoh_async(void* destination, CUdeviceptr source, std::size_t bytes, CUstream stream) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto const ordinal = stream_ordinal(stream);
	if (!ordinal) {
		return Status::InvalidHandle;
	}
	auto const from = device_range(source, bytes, *ordinal);
	if (!from || !pinned_range(destination, bytes)) {
		return Status::InvalidValue;
	}
	std::ranges::copy(*from, static_cast<std::byte*>(destination));
	advance_clock();
	return Status::Success;
}

[[nodiscard]] auto context_ordinal(CUcontext context) -> std::optional<CUdevice> {
	auto& contexts = state().contexts;
	for (auto index = std::size_t{0}; index < contexts.size(); ++index) {
		if (reinterpret_cast<CUcontext>(&contexts[index]) == context && contexts[index].retains > 0) {
			return core::narrow<CUdevice>(index);
		}
	}
	violate(Violation::UnknownHandle);
	return std::nullopt;
}

auto fake_memcpy_peer_async(CUdeviceptr destination, CUcontext destination_context, CUdeviceptr source, CUcontext source_context,
                            std::size_t bytes, CUstream stream) -> Status {
	if (injected()) {
		return Status::Unknown;
	}
	auto const ordinal = stream_ordinal(stream);
	auto const to_card = context_ordinal(destination_context);
	auto const from_card = context_ordinal(source_context);
	if (!ordinal || !to_card || !from_card) {
		return Status::InvalidHandle;
	}
	auto const to = device_range(destination, bytes, *to_card);
	auto const from = device_range(source, bytes, *from_card);
	if (!to || !from) {
		return Status::InvalidValue;
	}
	std::ranges::copy(*from, to->begin());
	advance_clock();
	return Status::Success;
}

}
