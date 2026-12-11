// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:memory;

import std;
import engine.core;
import engine.hugepage;
import :abi;
import :error;

namespace engine::driver {

export template<class T>
concept Wire = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>;

export template<class Owner>
concept HostBytes = std::movable<Owner> && requires(Owner const& owner) {
	{ owner.bytes() } -> std::convertible_to<std::span<std::byte const>>;
};

export template<class Source>
concept PinnedBytes = std::movable<Source> && requires(Source const& source) {
	{ source.pinned() } -> std::convertible_to<std::span<std::byte const>>;
};

export template<class Destination>
concept WritablePinnedBytes = PinnedBytes<Destination> && requires(Destination& destination) {
	{ destination.host_bytes() } -> std::convertible_to<std::span<std::byte>>;
};

export class Context;

struct DeviceAlloc {
	decltype(Api::mem_free) free{};
	CUdevice ordinal = 0;
	CUdeviceptr address = 0;
};

auto release_device_alloc(DeviceAlloc& alloc) noexcept -> void {
	if (alloc.free.function != nullptr) {
		std::ignore = alloc.free(alloc.address);
	}
}

/** Device memory holding `Count` values of `T` on one card, freed on destruction. */
export template<Wire T, std::size_t Count>
class DeviceArray {
public:
	static_assert(Count > 0, "device memory is planned at build time; an empty array is a planning error");
	static constexpr std::size_t bytes = sizeof(T) * Count;

	[[nodiscard]] auto address() const -> CUdeviceptr { return state_->address; }
	[[nodiscard]] auto ordinal() const -> CUdevice { return state_->ordinal; }

private:
	friend class Context;
	explicit DeviceArray(DeviceAlloc alloc) noexcept : state_{alloc} {}
	Owned<DeviceAlloc, release_device_alloc> state_;
};

struct VmmState {
	decltype(Api::mem_unmap) unmap{};
	decltype(Api::mem_address_free) address_free{};
	decltype(Api::mem_release) release{};
	CUdevice ordinal = 0;
	std::optional<CUdevice> peer{};
	CUdeviceptr address = 0;
	std::size_t bytes = 0;
	CUmemGenericAllocationHandle handle = 0;
};

auto release_vmm(VmmState& vmm) noexcept -> void {
	if (vmm.unmap.function != nullptr) {
		std::ignore = vmm.unmap(vmm.address, vmm.bytes);
	}
	if (vmm.address_free.function != nullptr) {
		std::ignore = vmm.address_free(vmm.address, vmm.bytes);
	}
	if (vmm.release.function != nullptr) {
		std::ignore = vmm.release(vmm.handle);
	}
}

/** 2 MiB-granular contiguous VRAM allocation backed by CUDA VMM (`cuMemCreate`/`cuMemMap`/`cuMemSetAccess`). */
export class VmmBuffer {
public:
	[[nodiscard]] auto address() const -> CUdeviceptr { return state_->address; }
	[[nodiscard]] auto bytes() const -> std::size_t { return state_->bytes; }
	[[nodiscard]] auto ordinal() const -> CUdevice { return state_->ordinal; }
	[[nodiscard]] auto peer() const -> std::optional<CUdevice> { return state_->peer; }
	[[nodiscard]] auto accessible_from(CUdevice card) const -> bool {
		return state_->bytes > 0 && (card == state_->ordinal || state_->peer == card);
	}

private:
	friend class Context;
	explicit VmmBuffer(VmmState state) noexcept : state_{state} {}
	Owned<VmmState, release_vmm> state_;
};

struct SlabState {
	std::optional<hugepage::Region> region{};
	decltype(Api::mem_host_unregister) unregister{};
	CUdeviceptr device = 0;
	std::size_t requested_bytes = 0;
};

auto release_slab(SlabState& slab) noexcept -> void {
	// Unpin before releasing the hugepage mapping so the driver never observes an unmapped host address.
	if (slab.unregister.function != nullptr && slab.region) {
		std::ignore = slab.unregister(slab.region->bytes().data());
	}
	slab.region.reset();
}

/** Dynamic-size host hugepage slab pinned and mapped into both cards' address spaces (`PORTABLE | DEVICEMAP`). */
export class MappedSlab {
public:
	[[nodiscard]] auto host() -> std::span<std::byte> {
		auto& s = state_.get();
		return s.region ? s.region->bytes().first(s.requested_bytes) : std::span<std::byte>{};
	}
	[[nodiscard]] auto host() const -> std::span<std::byte const> {
		auto const& s = state_.get();
		return s.region ? s.region->bytes().first(s.requested_bytes) : std::span<std::byte const>{};
	}
	[[nodiscard]] auto host_bytes() -> std::span<std::byte> { return host(); }
	[[nodiscard]] auto pinned() const -> std::span<std::byte const> { return host(); }
	[[nodiscard]] auto mapped_bytes() const -> std::size_t {
		auto const& s = state_.get();
		return s.region ? s.region->bytes().size() : std::size_t{0};
	}
	[[nodiscard]] auto device_address() const -> CUdeviceptr { return state_->device; }
	[[nodiscard]] auto policy() const -> hugepage::AllocationPolicy { return state_->region.value().policy(); }

private:
	friend class Context;
	explicit MappedSlab(SlabState state) noexcept : state_{std::move(state)} {}
	Owned<SlabState, release_slab> state_;
};

/** `Count` value-initialized `T` elements in pinned, device-mapped host hugepage memory backed by `MappedSlab`. */
export template<Wire T, std::size_t Count>
class MappedArray {
public:
	static_assert(Count > 0, "pinned memory is planned at build time; an empty array is a planning error");
	static_assert(alignof(T) <= hugepage::page_bytes, "pinned memory is page-aligned");
	static constexpr std::size_t bytes = sizeof(T) * Count;

	[[nodiscard]] auto host() -> std::span<T, Count> {
		/* SAFETY: constructor value-constructed `Count` aligned `T` objects in `slab_`. */
		return std::span<T, Count>{reinterpret_cast<T*>(slab_.host().data()), Count};
	}
	[[nodiscard]] auto host() const -> std::span<T const, Count> {
		/* SAFETY: constructor value-constructed `Count` aligned `T` objects in `slab_`. */
		return std::span<T const, Count>{reinterpret_cast<T const*>(slab_.host().data()), Count};
	}
	[[nodiscard]] auto host_bytes() -> std::span<std::byte> { return slab_.host(); }
	[[nodiscard]] auto pinned() const -> std::span<std::byte const> { return slab_.pinned(); }
	[[nodiscard]] auto device_address() const -> CUdeviceptr { return slab_.device_address(); }

private:
	friend class Context;
	explicit MappedArray(MappedSlab slab) : slab_{std::move(slab)} {
		core::invariant(slab_.host().size() == bytes);
		/* SAFETY: `slab_` holds at least `bytes` page-aligned bytes; create the `Wire` values before any access. */
		std::uninitialized_value_construct_n(reinterpret_cast<T*>(slab_.host().data()), Count);
	}
	MappedSlab slab_;
};

template<HostBytes Owner>
struct PinnedState {
	std::optional<Owner> owner{};
	decltype(Api::mem_host_unregister) unregister{};
	void* base = nullptr;
};

template<HostBytes Owner>
auto release_pinned(PinnedState<Owner>& state) noexcept -> void {
	if (state.unregister.function != nullptr && state.owner) {
		core::invariant(static_cast<void const*>(state.owner->bytes().data()) == state.base);
		std::ignore = state.unregister(state.base);
	}
	state.owner.reset();
}

/** Read-only pinned host owner readable directly over PCIe; `unpin()` releases the pin and hands `Owner` back. */
export template<HostBytes Owner>
class PinnedSource {
public:
	[[nodiscard]] auto pinned() const -> std::span<std::byte const> {
		auto const& s = state_.get();
		return s.owner ? s.owner->bytes() : std::span<std::byte const>{};
	}
	[[nodiscard]] auto unpin() && -> Owner {
		auto& s = state_.get();
		if (s.unregister.function != nullptr && s.owner) {
			core::invariant(static_cast<void const*>(s.owner->bytes().data()) == s.base);
			std::ignore = std::exchange(s.unregister, {})(std::exchange(s.base, nullptr));
		}
		auto out = std::move(s.owner.value());
		s.owner.reset();
		return out;
	}

private:
	friend class Context;
	explicit PinnedSource(PinnedState<Owner> state) noexcept : state_{std::move(state)} {}
	Owned<PinnedState<Owner>, release_pinned<Owner>> state_;
};

}
