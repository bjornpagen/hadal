// SPDX-License-Identifier: AGPL-3.0-only
//
// Fake driver device memory, sparse 4 KiB page-backed VMM slabs, pinned host memory, and async DMA/memset simulation.
export module engine.driver_double:cuda_memory;

import std;
import engine.core;
import engine.driver;
import :machine;
import :ledger;

namespace engine::driver_double {

using driver::CUstream;

enum class AccessMode : std::uint8_t { Read, Write };

[[nodiscard]] auto bytes_in_use(CUdevice ordinal) -> std::uint64_t {
	auto const& m = state();
	auto sum = std::uint64_t{0};
	for (auto const& b : m.device_blocks | std::views::values) { sum += b.ordinal == ordinal && b.life == Life::Live ? b.bytes : 0; }
	for (auto const& p : m.vmm_handles | std::views::values) { sum += p.ordinal == ordinal && p.life == Life::Live ? p.bytes : 0; }
	return sum;
}

template<class Fn>
auto for_each_vmm_page(std::size_t offset, std::size_t bytes, Fn&& fn) -> void {
	for (auto done = std::size_t{0}; done < bytes;) {
		auto const pos = offset + done;
		auto const chunk = std::min(bytes - done, fake_page_bytes - (pos % fake_page_bytes));
		fn(pos / fake_page_bytes, pos % fake_page_bytes, done, chunk);
		done += chunk;
	}
}

auto vmm_read(VmmPhysical const& phys, std::size_t offset, std::span<std::byte> out) -> void {
	for_each_vmm_page(offset, out.size(), [&](std::size_t page, std::size_t in_page, std::size_t done, std::size_t chunk) {
		auto const dst = out.subspan(done, chunk);
		if (auto const it = phys.pages.find(page); it != phys.pages.end()) {
			std::ranges::copy(std::span{it->second}.subspan(in_page, chunk), dst.begin());
		} else {
			std::ranges::fill(dst, std::byte{0});
		}
	});
}

auto vmm_write(VmmPhysical& phys, std::size_t offset, std::span<std::byte const> src) -> void {
	for_each_vmm_page(offset, src.size(), [&](std::size_t page, std::size_t in_page, std::size_t done, std::size_t chunk) {
		std::ranges::copy(src.subspan(done, chunk), std::span{phys.pages[page]}.subspan(in_page, chunk).begin());
	});
}

auto vmm_fill(VmmPhysical& phys, std::size_t offset, std::size_t bytes, std::byte value) -> void {
	for_each_vmm_page(offset, bytes, [&](std::size_t page, std::size_t in_page, std::size_t, std::size_t chunk) {
		if (value == std::byte{0}) {
			if (auto const it = phys.pages.find(page); it != phys.pages.end()) {
				if (in_page == 0 && chunk == fake_page_bytes) {
					phys.pages.erase(it);
				} else {
					std::ranges::fill(std::span{it->second}.subspan(in_page, chunk), std::byte{0});
				}
			}
		} else {
			std::ranges::fill(std::span{phys.pages[page]}.subspan(in_page, chunk), value);
		}
	});
}

struct DeviceSlice {
	DeviceBlock* block = nullptr;
	VmmPhysical* vmm = nullptr;
	std::size_t offset = 0;
	std::size_t bytes = 0;

	auto read_into(std::span<std::byte> out) const -> void {
		if (vmm != nullptr) { vmm_read(*vmm, offset, out); return; }
		block->contents.resize(block->bytes);
		std::ranges::copy(std::span{block->contents}.subspan(offset, bytes), out.begin());
	}

	auto write_from(std::span<std::byte const> src) const -> void {
		if (vmm != nullptr) { vmm_write(*vmm, offset, src); return; }
		block->contents.resize(block->bytes);
		std::ranges::copy(src, std::span{block->contents}.subspan(offset, bytes).begin());
	}

	auto fill(std::byte value) const -> void {
		if (vmm != nullptr) { vmm_fill(*vmm, offset, bytes, value); return; }
		block->contents.resize(block->bytes);
		std::ranges::fill(std::span{block->contents}.subspan(offset, bytes), value);
	}
};

[[nodiscard]] auto resolve_device_slice(CUdeviceptr address, std::size_t bytes, CUdevice ordinal, AccessMode mode)
    -> std::optional<DeviceSlice> {
	auto& m = state();
	if (auto it = m.vmm_ranges.upper_bound(address); it != m.vmm_ranges.begin()) {
		--it;
		auto& [start, range] = *it;
		auto const off = address - start;
		if (off <= range.bytes && bytes <= range.bytes - off) {
			if (range.life != Life::Live || !range.mapped_handle) {
				violate(Violation::OutOfBounds);
				return std::nullopt;
			}
			auto const acc = range.access.find(ordinal);
			auto const perm = acc == range.access.end() ? driver::MemAccessFlags::None : acc->second;
			auto const ok = mode == AccessMode::Write ? (perm == driver::MemAccessFlags::ReadWrite)
			                                          : (perm == driver::MemAccessFlags::Read || perm == driver::MemAccessFlags::ReadWrite);
			if (!ok) {
				violate(Violation::WrongContext);
				return std::nullopt;
			}
			auto const phys = m.vmm_handles.find(*range.mapped_handle);
			if (phys == m.vmm_handles.end() || phys->second.life != Life::Live) {
				violate(Violation::OutOfBounds);
				return std::nullopt;
			}
			return DeviceSlice{.vmm = &phys->second, .offset = core::narrow<std::size_t>(off), .bytes = bytes};
		}
	}
	if (auto it = m.device_blocks.upper_bound(address); it != m.device_blocks.begin()) {
		--it;
		auto& [start, block] = *it;
		auto const off = address - start;
		if (block.life != Life::Live || block.ordinal != ordinal || off > block.bytes || block.bytes - off < bytes) {
			violate(block.ordinal != ordinal ? Violation::WrongContext : Violation::OutOfBounds);
			return std::nullopt;
		}
		return DeviceSlice{.block = &block, .offset = core::narrow<std::size_t>(off), .bytes = bytes};
	}
	violate(Violation::OutOfBounds);
	return std::nullopt;
}

[[nodiscard]] auto read_vmm_snapshot(State const& m, CUdeviceptr address, std::size_t bytes) -> std::optional<std::vector<std::byte>> {
	auto it = m.vmm_ranges.upper_bound(address);
	if (it == m.vmm_ranges.begin()) {
		return std::nullopt;
	}
	--it;
	auto const& [start, range] = *it;
	auto const off = address - start;
	if (range.life != Life::Live || !range.mapped_handle || off > range.bytes || bytes > range.bytes - off) {
		return std::nullopt;
	}
	auto const phys = m.vmm_handles.find(*range.mapped_handle);
	if (phys == m.vmm_handles.end() || phys->second.life != Life::Live) {
		return std::nullopt;
	}
	auto out = std::vector<std::byte>(bytes);
	vmm_read(phys->second, core::narrow<std::size_t>(off), out);
	return out;
}

auto fake_mem_alloc(CUdeviceptr* address, std::size_t bytes) -> Status {
	auto const ordinal = current();
	if (!ordinal) { return Status::InvalidContext; }
	if (bytes == 0) { return Status::InvalidValue; }
	if (bytes > card(*ordinal).memory_bytes - bytes_in_use(*ordinal)) { return Status::OutOfMemory; }
	auto& m = state();
	*address = m.next_address;
	m.device_blocks.emplace(*address, DeviceBlock{.ordinal = *ordinal, .bytes = bytes, .life = Life::Live, .contents = {}});
	m.next_address += (bytes + 0xffff) & ~std::uint64_t{0xffff};
	return Status::Success;
}

auto fake_mem_free(CUdeviceptr address) -> Status {
	auto* const block = lookup(state().device_blocks, address);
	return block == nullptr ? Status::InvalidValue : release(*block);
}

[[nodiscard]] auto valid_vmm_prop(driver::MemAllocationProp const* prop) -> bool {
	return prop != nullptr && prop->type == driver::MemAllocationType::Pinned && prop->location.type == driver::MemLocationType::Device &&
	       card_exists(prop->location.id);
}

auto fake_mem_get_allocation_granularity(std::size_t* granularity, driver::MemAllocationProp const* prop,
                                         driver::MemAllocationGranularity option) -> Status {
	if (granularity == nullptr || !valid_vmm_prop(prop) ||
	    (option != driver::MemAllocationGranularity::Minimum && option != driver::MemAllocationGranularity::Recommended)) {
		return Status::InvalidValue;
	}
	*granularity = card(prop->location.id).vmm_granularity_bytes;
	return Status::Success;
}

auto fake_mem_create(driver::CUmemGenericAllocationHandle* handle, std::size_t size, driver::MemAllocationProp const* prop,
                     unsigned long long flags) -> Status {
	if (handle == nullptr || flags != 0ULL || !valid_vmm_prop(prop)) { return Status::InvalidValue; }
	auto const ordinal = prop->location.id;
	if (size == 0 || size % card(ordinal).vmm_granularity_bytes != 0) { return Status::InvalidValue; }
	if (size > card(ordinal).memory_bytes - bytes_in_use(ordinal)) { return Status::OutOfMemory; }
	auto& m = state();
	auto const id = m.next_vmm_handle++;
	m.vmm_handles.emplace(id, VmmPhysical{.ordinal = ordinal, .bytes = size, .life = Life::Live, .mappings = 0, .pages = {}});
	*handle = id;
	return Status::Success;
}

auto fake_mem_address_reserve(CUdeviceptr* ptr, std::size_t size, std::size_t alignment, CUdeviceptr addr, unsigned long long flags)
    -> Status {
	auto const ordinal = current();
	if (!ordinal) { return Status::InvalidContext; }
	if (ptr == nullptr || size == 0 || flags != 0ULL || addr != 0 || (alignment != 0 && (alignment & (alignment - 1)) != 0)) {
		return Status::InvalidValue;
	}
	auto& m = state();
	auto const align = std::max<std::size_t>(alignment, card(*ordinal).vmm_granularity_bytes);
	auto const start = (m.next_vmm_address + align - 1) & ~static_cast<CUdeviceptr>(align - 1);
	m.vmm_ranges.emplace(start, VmmRange{.ordinal = *ordinal, .bytes = size, .life = Life::Live, .mapped_handle = std::nullopt, .access = {}});
	m.next_vmm_address = start + ((size + align - 1) / align) * align;
	*ptr = start;
	return Status::Success;
}

auto fake_mem_map(CUdeviceptr ptr, std::size_t size, std::size_t offset, driver::CUmemGenericAllocationHandle handle,
                  unsigned long long flags) -> Status {
	if (flags != 0ULL || offset != 0) { return Status::InvalidValue; }
	auto& m = state();
	auto* const range = lookup(m.vmm_ranges, ptr);
	auto* const phys = lookup(m.vmm_handles, handle);
	if (range == nullptr || phys == nullptr || range->life != Life::Live || phys->life != Life::Live || range->bytes != size ||
	    phys->bytes != size || range->mapped_handle.has_value()) {
		return Status::InvalidValue;
	}
	range->mapped_handle = handle;
	range->ordinal = phys->ordinal;
	++phys->mappings;
	return Status::Success;
}

auto fake_mem_set_access(CUdeviceptr ptr, std::size_t size, driver::MemAccessDesc const* desc, std::size_t count) -> Status {
	if (desc == nullptr || count == 0) { return Status::InvalidValue; }
	auto* const range = lookup(state().vmm_ranges, ptr);
	if (range == nullptr || range->life != Life::Live || range->bytes != size || !range->mapped_handle) { return Status::InvalidValue; }
	for (auto const& e : std::span{desc, count}) {
		if (e.location.type != driver::MemLocationType::Device || !card_exists(e.location.id)) { return Status::InvalidValue; }
		if (e.location.id != range->ordinal && e.flags != driver::MemAccessFlags::None && !card(e.location.id).reaches_peer) {
			return Status::PeerAccessUnsupported;
		}
	}
	for (auto const& e : std::span{desc, count}) { range->access[e.location.id] = e.flags; }
	return Status::Success;
}

auto fake_mem_unmap(CUdeviceptr ptr, std::size_t size) -> Status {
	auto& m = state();
	auto* const range = lookup(m.vmm_ranges, ptr);
	if (range == nullptr) { return Status::InvalidValue; }
	if (range->life != Life::Live || range->bytes != size || !range->mapped_handle) {
		violate(Violation::DoubleRelease);
		return Status::InvalidValue;
	}
	auto const handle = *range->mapped_handle;
	range->mapped_handle.reset();
	range->access.clear();
	if (auto const phys = m.vmm_handles.find(handle); phys != m.vmm_handles.end() && phys->second.mappings > 0) { --phys->second.mappings; }
	return Status::Success;
}

auto fake_mem_release(driver::CUmemGenericAllocationHandle handle) -> Status {
	auto* const phys = lookup(state().vmm_handles, handle);
	return phys == nullptr ? Status::InvalidValue : release(*phys);
}

auto fake_mem_address_free(CUdeviceptr ptr, std::size_t size) -> Status {
	auto* const range = lookup(state().vmm_ranges, ptr);
	if (range == nullptr) { return Status::InvalidValue; }
	if (range->bytes != size || range->mapped_handle.has_value()) {
		violate(Violation::OutOfBounds);
		return Status::InvalidValue;
	}
	return release(*range);
}

[[nodiscard]] auto pinned_range(void const* host, std::size_t bytes, AccessMode mode) -> bool {
	auto const addr = std::bit_cast<std::uintptr_t>(host);
	for (auto const& [base, reg] : state().registrations) {
		auto const start = std::bit_cast<std::uintptr_t>(base);
		auto const writable_ok = mode == AccessMode::Read || (reg.flags & driver::host_register_read_only) == 0;
		if (reg.life == Life::Live && writable_ok && addr >= start && addr - start <= reg.bytes && reg.bytes - (addr - start) >= bytes) {
			return true;
		}
	}
	violate(Violation::Unpinned);
	return false;
}

auto fake_mem_host_register(void* host, std::size_t bytes, unsigned int flags) -> Status {
	auto const ordinal = current();
	if (!ordinal) { return Status::InvalidContext; }
	constexpr auto known = driver::host_register_portable | driver::host_register_device_map | driver::host_register_read_only;
	if (host == nullptr || bytes == 0 || (flags & ~known) != 0) { return Status::InvalidValue; }
	auto& regs = state().registrations;
	auto const start = std::bit_cast<std::uintptr_t>(host);
	auto const overlaps = std::ranges::any_of(regs, [&](auto const& e) {
		auto const other = std::bit_cast<std::uintptr_t>(e.first);
		return e.second.life == Life::Live && start < other + e.second.bytes && other < start + bytes;
	});
	if (overlaps) { return Status::HostMemoryAlreadyRegistered; }
	regs.insert_or_assign(host, Registration{.ordinal = *ordinal, .bytes = bytes, .flags = flags, .life = Life::Live});
	return Status::Success;
}

auto fake_mem_host_unregister(void* host) -> Status {
	auto* const reg = lookup(state().registrations, host);
	return reg == nullptr ? Status::HostMemoryNotRegistered : release(*reg);
}

auto fake_mem_host_get_device_pointer(CUdeviceptr* device, void* host, unsigned int flags) -> Status {
	auto const ordinal = current();
	if (!ordinal) { return Status::InvalidContext; }
	auto const found = state().registrations.find(host);
	if (flags != 0 || found == state().registrations.end() || found->second.life != Life::Live ||
	    (found->second.flags & driver::host_register_device_map) == 0) {
		return Status::InvalidValue;
	}
	if (found->second.ordinal != *ordinal && (found->second.flags & driver::host_register_portable) == 0) {
		violate(Violation::WrongContext);
		return Status::InvalidValue;
	}
	*device = std::bit_cast<CUdeviceptr>(host);
	return Status::Success;
}

[[nodiscard]] auto stream_ordinal(CUstream stream) -> std::optional<CUdevice> {
	auto const ordinal = current();
	auto const* const queue = find_object(stream, Kind::Stream);
	if (!ordinal || !live_object(queue)) { return std::nullopt; }
	if (queue->ordinal != *ordinal) { violate(Violation::WrongContext); return std::nullopt; }
	return ordinal;
}

auto record_transfer(TransferKind kind, CUdevice ordinal, CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, std::uint8_t fill) -> void {
	state().transfers.push_back({.kind = kind, .ordinal = ordinal, .destination = dst, .source = src, .bytes = bytes, .fill_value = fill});
	advance_clock();
}

[[nodiscard]] auto copy_device_to_device(TransferKind kind, CUdevice ordinal, CUdeviceptr dst, CUdevice dst_card, CUdeviceptr src,
                                         CUdevice src_card, std::size_t bytes) -> Status {
	auto const to = resolve_device_slice(dst, bytes, dst_card, AccessMode::Write);
	auto const from = resolve_device_slice(src, bytes, src_card, AccessMode::Read);
	if (!to || !from) { return Status::InvalidValue; }
	auto staging = std::vector<std::byte>(bytes);
	from->read_into(staging);
	to->write_from(staging);
	record_transfer(kind, ordinal, dst, src, bytes, 0);
	return Status::Success;
}

auto fake_memcpy_htod_async(CUdeviceptr dst, void const* src, std::size_t bytes, CUstream stream) -> Status {
	auto const ordinal = stream_ordinal(stream);
	if (!ordinal) { return Status::InvalidHandle; }
	auto const to = resolve_device_slice(dst, bytes, *ordinal, AccessMode::Write);
	if (!to || !pinned_range(src, bytes, AccessMode::Read)) { return Status::InvalidValue; }
	to->write_from(std::span{static_cast<std::byte const*>(src), bytes});
	record_transfer(TransferKind::HtoD, *ordinal, dst, std::bit_cast<CUdeviceptr>(src), bytes, 0);
	return Status::Success;
}

auto fake_memcpy_dtoh_async(void* dst, CUdeviceptr src, std::size_t bytes, CUstream stream) -> Status {
	auto const ordinal = stream_ordinal(stream);
	if (!ordinal) { return Status::InvalidHandle; }
	auto const from = resolve_device_slice(src, bytes, *ordinal, AccessMode::Read);
	if (!from || !pinned_range(dst, bytes, AccessMode::Write)) { return Status::InvalidValue; }
	from->read_into(std::span{static_cast<std::byte*>(dst), bytes});
	record_transfer(TransferKind::DtoH, *ordinal, std::bit_cast<CUdeviceptr>(dst), src, bytes, 0);
	return Status::Success;
}

auto fake_memcpy_dtod_async(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes, CUstream stream) -> Status {
	auto const ordinal = stream_ordinal(stream);
	return ordinal ? copy_device_to_device(TransferKind::DtoD, *ordinal, dst, *ordinal, src, *ordinal, bytes) : Status::InvalidHandle;
}

auto fake_memcpy_peer_async(CUdeviceptr dst, CUcontext dst_ctx, CUdeviceptr src, CUcontext src_ctx, std::size_t bytes, CUstream stream)
    -> Status {
	auto const ordinal = stream_ordinal(stream);
	auto const to_card = context_ordinal(dst_ctx);
	auto const from_card = context_ordinal(src_ctx);
	return ordinal && to_card && from_card ? copy_device_to_device(TransferKind::Peer, *ordinal, dst, *to_card, src, *from_card, bytes)
	                                       : Status::InvalidHandle;
}

auto fake_memset_d8_async(CUdeviceptr dst, unsigned char value, std::size_t bytes, CUstream stream) -> Status {
	auto const ordinal = stream_ordinal(stream);
	if (!ordinal) { return Status::InvalidHandle; }
	auto const to = resolve_device_slice(dst, bytes, *ordinal, AccessMode::Write);
	if (!to) { return Status::InvalidValue; }
	to->fill(static_cast<std::byte>(value));
	record_transfer(TransferKind::Memset, *ordinal, dst, 0, bytes, static_cast<std::uint8_t>(value));
	return Status::Success;
}

}
