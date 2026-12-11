// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:context;

import std;
import engine.core;
import engine.ptx;
import engine.hugepage;
import :abi;
import :error;
import :memory;
import :stream;
import :program;
import :transfer;

namespace engine::driver {

inline constexpr std::size_t jit_log_bytes = std::size_t{16} * 1024;

struct ContextState {
	Api api{};
	CUdevice ordinal = 0;
	CUcontext handle = nullptr;
};

auto release_context(ContextState& ctx) noexcept -> void {
	if (ctx.api.primary_ctx_release.function != nullptr) {
		std::ignore = ctx.api.primary_ctx_release(ctx.ordinal);
	}
}

/** Retained primary context of one card and sole factory for streams, events, programs, and allocations on it. */
export class Context {
public:
	[[nodiscard]] static auto retain(Api const& api, CUdevice ordinal) -> core::Result<Context, DeviceError> {
		auto handle = CUcontext{};
		return call(api.primary_ctx_retain, &handle, ordinal).transform([&] { return Context{api, ordinal, handle}; });
	}

	[[nodiscard]] auto ordinal() const -> CUdevice { return state_->ordinal; }

	[[nodiscard]] auto enable_peer_access(Context const& peer) const -> core::Result<void, DeviceError> {
		return on_current([&] { return call(state_->api.ctx_enable_peer_access, peer.state_->handle, 0U); });
	}

	/** Sets per-thread device stack reservation (zero reclaims ~123 MiB per card when kernels do not recurse). */
	[[nodiscard]] auto set_stack_size_limit(std::size_t bytes) const -> core::Result<void, DeviceError> {
		return on_current([&] { return call(state_->api.ctx_set_limit, Limit::StackSize, bytes); });
	}

	[[nodiscard]] auto allocate_vmm(std::size_t bytes) const -> core::Result<VmmBuffer, DeviceError> {
		return allocate_vmm_impl(bytes, std::nullopt);
	}

	[[nodiscard]] auto allocate_vmm(std::size_t bytes, Context const& peer) const -> core::Result<VmmBuffer, DeviceError> {
		core::invariant(peer.state_->ordinal != state_->ordinal);
		return allocate_vmm_impl(bytes, peer.state_->ordinal);
	}

	[[nodiscard]] auto allocate_mapped_slab(std::size_t bytes, hugepage::AllocationPolicy policy) const
	    -> core::Result<MappedSlab, DeviceError> {
		core::invariant(bytes > 0);
		auto region = hugepage::Region::allocate(bytes, policy);
		if (!region) {
			return std::unexpected(DeviceError{.reason = region.error()});
		}
		auto slab = MappedSlab{SlabState{.region = std::move(*region), .requested_bytes = bytes}};
		auto const mapped_span = slab.state_->region.value().bytes();
		auto* const base = static_cast<void*>(mapped_span.data());
		auto const mapped = mapped_span.size();
		if (auto const pinned = on_current([&] {
			    return call(state_->api.mem_host_register, base, mapped, host_register_portable | host_register_device_map);
		    });
		    !pinned) {
			return std::unexpected(pinned.error());
		}
		slab.state_->unregister = state_->api.mem_host_unregister;
		return call(state_->api.mem_host_get_device_pointer, &slab.state_->device, base, 0U).transform([&] { return std::move(slab); });
	}

	template<Wire T, std::size_t Count>
	[[nodiscard]] auto allocate() const -> core::Result<DeviceArray<T, Count>, DeviceError> {
		auto address = CUdeviceptr{};
		return on_current([&] { return call(state_->api.mem_alloc, &address, DeviceArray<T, Count>::bytes); }).transform([&] {
			return DeviceArray<T, Count>{DeviceAlloc{.free = state_->api.mem_free, .ordinal = state_->ordinal, .address = address}};
		});
	}

	template<Wire T, std::size_t Count>
	[[nodiscard]] auto allocate_mapped(hugepage::AllocationPolicy policy) const -> core::Result<MappedArray<T, Count>, DeviceError> {
		return allocate_mapped_slab(MappedArray<T, Count>::bytes, policy).transform([](MappedSlab slab) {
			return MappedArray<T, Count>{std::move(slab)};
		});
	}

	template<HostBytes Owner>
	[[nodiscard]] auto pin(Owner owner) const -> core::Result<PinnedSource<Owner>, DeviceError> {
		auto source = PinnedSource<Owner>{PinnedState<Owner>{.owner = std::move(owner)}};
		auto const bytes = source.pinned();
		core::invariant(!bytes.empty());
		/* SAFETY: read-only registration (`host_register_read_only`); the driver only reads these bytes. */
		auto* const base = const_cast<std::byte*>(bytes.data());
		if (auto const pinned = on_current([&] {
			    return call(state_->api.mem_host_register, static_cast<void*>(base), bytes.size(),
			                host_register_portable | host_register_read_only);
		    });
		    !pinned) {
			return std::unexpected(pinned.error());
		}
		source.state_->unregister = state_->api.mem_host_unregister;
		source.state_->base = base;
		return source;
	}

	template<Wire T, std::size_t Count, PinnedBytes Source>
	[[nodiscard]] auto upload(Stream const& stream, DeviceArray<T, Count> destination, Source source, std::size_t offset) const
	    -> Transfer<DeviceArray<T, Count>, Source> {
		constexpr auto bytes = DeviceArray<T, Count>::bytes;
		auto const pinned = source.pinned();
		core::invariant(stream.state_->ordinal == state_->ordinal && destination.ordinal() == state_->ordinal);
		core::invariant(in_bounds(pinned.size(), offset, bytes));
		auto const to = destination.address();
		auto const* const from = pinned.subspan(offset, bytes).data();
		return enqueue(stream, std::move(destination), std::move(source), [&] {
			return call(state_->api.memcpy_htod_async, to, static_cast<void const*>(from), bytes, stream.state_->handle);
		});
	}

	template<Wire T, std::size_t Count>
	[[nodiscard]] auto download(Stream const& stream, MappedArray<T, Count> destination, DeviceArray<T, Count> source) const
	    -> Transfer<MappedArray<T, Count>, DeviceArray<T, Count>> {
		core::invariant(stream.state_->ordinal == state_->ordinal && source.ordinal() == state_->ordinal);
		auto* const to = static_cast<void*>(destination.host().data());
		auto const from = source.address();
		return enqueue(stream, std::move(destination), std::move(source), [&] {
			return call(state_->api.memcpy_dtoh_async, to, from, DeviceArray<T, Count>::bytes, stream.state_->handle);
		});
	}

	template<Wire T, std::size_t Count>
	[[nodiscard]] auto copy_from_peer(Stream const& stream, DeviceArray<T, Count> destination, Context const& peer,
	                                  DeviceArray<T, Count> source) const -> Transfer<DeviceArray<T, Count>, DeviceArray<T, Count>> {
		core::invariant(peer.state_->ordinal != state_->ordinal && stream.state_->ordinal == state_->ordinal);
		core::invariant(destination.ordinal() == state_->ordinal && source.ordinal() == peer.state_->ordinal);
		auto const to = destination.address();
		auto const from = source.address();
		return enqueue(stream, std::move(destination), std::move(source), [&] {
			return call(state_->api.memcpy_peer_async, to, state_->handle, from, peer.state_->handle, DeviceArray<T, Count>::bytes,
			            stream.state_->handle);
		});
	}

	/** Async bounds-checked HtoD copy from pinned host `src[src_offset..]` into VMM `dst[dst_offset..]` on `stream`. */
	template<PinnedBytes Source>
	[[nodiscard]] auto copy_htod_vmm(Stream const& stream, VmmBuffer const& dst, std::size_t dst_offset, Source const& src,
	                                 std::size_t src_offset, std::size_t bytes) const -> core::Result<void, DeviceError> {
		auto const pinned = src.pinned();
		auto const ok = dst.accessible_from(state_->ordinal) && in_bounds(dst.bytes(), dst_offset, bytes) &&
		                in_bounds(pinned.size(), src_offset, bytes);
		return vmm_call(stream, ok, state_->api.memcpy_htod_async.symbol, bytes, [&] {
			return call(state_->api.memcpy_htod_async, dst.address() + dst_offset,
			            static_cast<void const*>(pinned.subspan(src_offset, bytes).data()), bytes, stream.state_->handle);
		});
	}

	/** Async bounds-checked DtoH copy from VMM `src[src_offset..]` into writable pinned `dst[dst_offset..]` on `stream`. */
	template<WritablePinnedBytes Destination>
	[[nodiscard]] auto copy_dtoh_vmm(Stream const& stream, Destination& dst, std::size_t dst_offset, VmmBuffer const& src,
	                                 std::size_t src_offset, std::size_t bytes) const -> core::Result<void, DeviceError> {
		auto const host = dst.host_bytes();
		auto const ok = src.accessible_from(state_->ordinal) && in_bounds(host.size(), dst_offset, bytes) &&
		                in_bounds(src.bytes(), src_offset, bytes);
		return vmm_call(stream, ok, state_->api.memcpy_dtoh_async.symbol, bytes, [&] {
			return call(state_->api.memcpy_dtoh_async, static_cast<void*>(host.subspan(dst_offset, bytes).data()),
			            src.address() + src_offset, bytes, stream.state_->handle);
		});
	}

	/** Async bounds-checked DtoD copy from VMM `src[src_offset..]` into VMM `dst[dst_offset..]` on `stream`. */
	[[nodiscard]] auto copy_dtod_vmm(Stream const& stream, VmmBuffer const& dst, std::size_t dst_offset, VmmBuffer const& src,
	                                 std::size_t src_offset, std::size_t bytes) const -> core::Result<void, DeviceError> {
		auto const ok = dst.accessible_from(state_->ordinal) && src.accessible_from(state_->ordinal) &&
		                in_bounds(dst.bytes(), dst_offset, bytes) && in_bounds(src.bytes(), src_offset, bytes);
		return vmm_call(stream, ok, state_->api.memcpy_dtod_async.symbol, bytes, [&] {
			return call(state_->api.memcpy_dtod_async, dst.address() + dst_offset, src.address() + src_offset, bytes,
			            stream.state_->handle);
		});
	}

	/** Async bounds-checked byte fill of VMM `dst[dst_offset..dst_offset + bytes)` with `value` on `stream`. */
	[[nodiscard]] auto memset_vmm(Stream const& stream, VmmBuffer const& dst, std::size_t dst_offset, std::uint8_t value,
	                              std::size_t bytes) const -> core::Result<void, DeviceError> {
		auto const ok = dst.accessible_from(state_->ordinal) && in_bounds(dst.bytes(), dst_offset, bytes);
		return vmm_call(stream, ok, state_->api.memset_d8_async.symbol, bytes, [&] {
			return call(state_->api.memset_d8_async, dst.address() + dst_offset, static_cast<unsigned char>(value), bytes,
			            stream.state_->handle);
		});
	}

	[[nodiscard]] auto create_stream() const -> core::Result<Stream, DeviceError> {
		auto handle = CUstream{};
		return on_current([&] { return call(state_->api.stream_create, &handle, stream_non_blocking); })
		    .transform([&] { return Stream{state_->api, state_->ordinal, handle}; });
	}

	[[nodiscard]] auto create_event() const -> core::Result<Event, DeviceError> { return create_marker<Timing::Off>(event_disable_timing); }
	[[nodiscard]] auto create_timed_event() const -> core::Result<TimedEvent, DeviceError> { return create_marker<Timing::On>(0U); }

	/** JIT-loads the program's PTX image and verifies every declared kernel's exact by-value parameter ABI. */
	template<Kernel... Ks>
	[[nodiscard]] auto load() const -> core::Result<Program<Ks...>, DeviceError> {
		if (auto current = make_current(); !current) {
			return std::unexpected(current.error());
		}
		auto log = std::string(jit_log_bytes, '\0');
		auto options = std::array{JitOption::ErrorLogBuffer, JitOption::ErrorLogBufferSizeBytes};
		// The JIT reads the log buffer size option as an integer carried in the pointer-sized slot.
		auto values = std::array<void*, 2>{log.data(), std::bit_cast<void*>(std::uintptr_t{log.size()})};
		auto module = CUmodule{};
		if (auto const status = state_->api.module_load_data_ex(&module, Program<Ks...>::image.text.data(),
		                                                        core::narrow<unsigned int>(options.size()), options.data(), values.data());
		    status != Status::Success) {
			log.resize(std::min(log.find('\0'), log.size()));
			return std::unexpected(DeviceError{.reason = ModuleRejected{.status = status, .log = std::move(log)}});
		}
		auto program = Program<Ks...>{state_->api, state_->ordinal, module};
		auto found = core::Result<void, DeviceError>{};
		auto const look_up = [&]<Kernel K>() {
			if (found) {
				found = find<K>(program);
			}
		};
		(look_up.template operator()<Ks>(), ...);
		return found.transform([&] { return std::move(program); });
	}

	/** Typed launch primitive: geometry, residency, and shared memory come strictly from `K`. */
	template<Kernel K, Kernel... Ks>
	[[nodiscard]] auto launch(Program<Ks...> const& program, Stream const& stream, typename K::Params const& params) const
	    -> core::Result<void, DeviceError> {
		core::invariant(program.ordinal() == state_->ordinal && stream.state_->ordinal == state_->ordinal);
		auto argument = params;
		auto arguments = std::array<void*, 1>{&argument};
		auto const fn = program.functions_[Program<Ks...>::template position<K>()];
		return on_current([&] {
			if constexpr (K::residency == Residency::CoResident) {
				return call(state_->api.launch_cooperative_kernel, fn, K::grid.x, K::grid.y, K::grid.z, block_of<K>.x, block_of<K>.y,
				            block_of<K>.z, shared_of<K>, stream.state_->handle, arguments.data());
			} else {
				return call(state_->api.launch_kernel, fn, K::grid.x, K::grid.y, K::grid.z, block_of<K>.x, block_of<K>.y, block_of<K>.z,
				            shared_of<K>, stream.state_->handle, arguments.data(), static_cast<void**>(nullptr));
			}
		});
	}

private:
	Context(Api const& api, CUdevice ordinal, CUcontext handle) noexcept : state_{{.api = api, .ordinal = ordinal, .handle = handle}} {}

	[[nodiscard]] static constexpr auto in_bounds(std::size_t limit, std::size_t offset, std::size_t bytes) -> bool {
		return offset <= limit && bytes <= limit - offset;
	}

	[[nodiscard]] auto make_current() const -> core::Result<void, DeviceError> { return call(state_->api.ctx_set_current, state_->handle); }

	template<class Fn>
	[[nodiscard]] auto on_current(Fn&& fn) const -> core::Result<void, DeviceError> {
		return make_current().and_then(std::forward<Fn>(fn));
	}

	template<class Fn>
	[[nodiscard]] auto vmm_call(Stream const& stream, bool valid, std::string_view symbol, std::size_t bytes, Fn&& fn) const
	    -> core::Result<void, DeviceError> {
		core::invariant(stream.state_->ordinal == state_->ordinal);
		if (!valid) {
			return std::unexpected(DeviceError{.reason = Failure{.symbol = symbol, .status = Status::InvalidValue}});
		}
		return bytes == 0 ? core::Result<void, DeviceError>{} : on_current(std::forward<Fn>(fn));
	}

	[[nodiscard]] auto allocate_vmm_impl(std::size_t bytes, std::optional<CUdevice> peer) const -> core::Result<VmmBuffer, DeviceError> {
		core::invariant(bytes > 0);
		if (auto current = make_current(); !current) {
			return std::unexpected(current.error());
		}
		auto const& api = state_->api;
		auto const prop = MemAllocationProp{.type = MemAllocationType::Pinned,
		                                    .requested_handle_types = MemAllocationHandleType::None,
		                                    .location = {.type = MemLocationType::Device, .id = state_->ordinal},
		                                    .win32_handle_metadata = nullptr,
		                                    .alloc_flags = {}};
		auto gran = std::size_t{0};
		if (auto got = call(api.mem_get_allocation_granularity, &gran, &prop, MemAllocationGranularity::Minimum); !got) {
			return std::unexpected(got.error());
		}
		core::invariant(gran > 0 && bytes <= std::numeric_limits<std::size_t>::max() - (gran - 1));
		auto const aligned = (bytes + gran - 1) / gran * gran;

		auto vmm = VmmBuffer{VmmState{.ordinal = state_->ordinal, .peer = peer, .bytes = aligned}};
		if (auto r = call(api.mem_create, &vmm.state_->handle, aligned, &prop, 0ULL); !r) {
			return std::unexpected(r.error());
		}
		vmm.state_->release = api.mem_release;
		if (auto r = call(api.mem_address_reserve, &vmm.state_->address, aligned, gran, CUdeviceptr{0}, 0ULL); !r) {
			return std::unexpected(r.error());
		}
		vmm.state_->address_free = api.mem_address_free;
		if (auto r = call(api.mem_map, vmm.state_->address, aligned, std::size_t{0}, vmm.state_->handle, 0ULL); !r) {
			return std::unexpected(r.error());
		}
		vmm.state_->unmap = api.mem_unmap;
		auto descs = std::array{
		    MemAccessDesc{.location = {.type = MemLocationType::Device, .id = state_->ordinal}, .flags = MemAccessFlags::ReadWrite},
		    MemAccessDesc{.location = {.type = MemLocationType::Device, .id = peer.value_or(state_->ordinal)},
		                  .flags = MemAccessFlags::ReadWrite},
		};
		if (auto r = call(api.mem_set_access, vmm.state_->address, aligned, descs.data(), peer ? std::size_t{2} : std::size_t{1}); !r) {
			return std::unexpected(r.error());
		}
		return vmm;
	}

	template<class Destination, class Source, class Copy>
	[[nodiscard]] auto enqueue(Stream const& stream, Destination destination, Source source, Copy copy) const
	    -> Transfer<Destination, Source> {
		auto event = create_event();
		auto const started = event.and_then([&](Event const&) { return copy(); }).and_then([&] { return event->record(stream); });
		if (!started) {
			return Transfer<Destination, Source>{std::move(destination), std::move(source), started.error()};
		}
		return Transfer<Destination, Source>{std::move(destination), std::move(source), std::move(*event)};
	}

	template<Timing T>
	[[nodiscard]] auto create_marker(unsigned int flags) const -> core::Result<Marker<T>, DeviceError> {
		auto handle = CUevent{};
		return on_current([&] { return call(state_->api.event_create, &handle, flags); })
		    .transform([&] { return Marker<T>{state_->api, state_->ordinal, handle}; });
	}

	[[nodiscard]] auto parameter_bytes(CUfunction fn, std::size_t index) const -> core::Result<std::optional<std::size_t>, DeviceError> {
		auto offset = std::size_t{0};
		auto size = std::size_t{0};
		if (auto const status = state_->api.func_get_param_info(fn, index, &offset, &size); status == Status::InvalidValue) {
			return std::optional<std::size_t>{};
		} else if (status != Status::Success) {
			return std::unexpected(DeviceError{.reason = Failure{.symbol = state_->api.func_get_param_info.symbol, .status = status}});
		}
		return std::optional{size};
	}

	template<Kernel K, Kernel... Ks>
	[[nodiscard]] auto find(Program<Ks...>& program) const -> core::Result<void, DeviceError> {
		auto fn = CUfunction{};
		if (auto const status = state_->api.module_get_function(&fn, program.mod_->module, std::string_view{K::entry}.data());
		    status == Status::NotFound) {
			return std::unexpected(DeviceError{.reason = KernelMissing{.entry = K::entry}});
		} else if (status != Status::Success) {
			return std::unexpected(DeviceError{.reason = Failure{.symbol = state_->api.module_get_function.symbol, .status = status}});
		}
		auto const first = parameter_bytes(fn, 0);
		auto const second = first.and_then([&](auto) { return parameter_bytes(fn, 1); });
		if (!second) {
			return std::unexpected(second.error());
		}
		if (*first != sizeof(typename K::Params) || second->has_value()) {
			return std::unexpected(DeviceError{.reason = KernelSignature{
			                                       .entry = K::entry, .expected = sizeof(typename K::Params), .first = *first, .second = *second}});
		}
		return call(state_->api.func_set_attribute, fn, FunctionAttribute::MaxDynamicSharedSizeBytes, K::budget.shared_bytes)
		    .transform([&] { program.functions_[Program<Ks...>::template position<K>()] = fn; });
	}

	Owned<ContextState, release_context> state_;
};

template<class P>
struct ProgramLoader;

template<Kernel... Ks>
struct ProgramLoader<Program<Ks...>> {
	[[nodiscard]] static auto load(Context const& context) -> core::Result<Program<Ks...>, DeviceError> { return context.load<Ks...>(); }
};

export template<class P>
[[nodiscard]] auto load_program(Context const& context) -> core::Result<P, DeviceError> {
	return ProgramLoader<P>::load(context);
}

export template<Kernel K, Kernel... Ks>
[[nodiscard]] auto launch(Context const& context, Program<Ks...> const& program, Stream const& stream, typename K::Params const& params)
    -> core::Result<void, DeviceError> {
	return context.launch<K>(program, stream, params);
}

export template<Kernel K>
struct Launcher {
	template<Kernel... Ks>
	[[nodiscard]] auto operator()(Context const& context, Program<Ks...> const& program, Stream const& stream,
	                              typename K::Params const& params) const -> core::Result<void, DeviceError> {
		return context.launch<K>(program, stream, params);
	}
};

export template<Kernel K>
inline constexpr Launcher<K> launcher{};

}
