// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver_double:fake;

import std;
import engine.core;
import engine.driver;
import :machine;
import :ledger;
import :cuda_device;
import :cuda_memory;
import :cuda_work;
import :nvml;

namespace engine::driver_double {

using driver::CUcontext;
using driver::CUdevice;
using driver::CUdeviceptr;
using driver::CUevent;
using driver::CUfunction;
using driver::CUmodule;
using driver::CUstream;

/**
 * The fake driver, installed for this owner's lifetime: at most one exists at a time. Tests build the engine over
 * `driver()` exactly as the product builds it over the loaded libraries, then read back what the driver saw.
 */
export class Fake {
public:
	explicit Fake(Machine machine) : state_{std::make_unique<State>()} {
		core::invariant(installed == nullptr);
		state_->contexts.assign(machine.cards.size(), ContextRecord{.retains = 0, .limits = {}});
		for (auto ordinal = 0; std::cmp_less(ordinal, machine.cards.size()); ++ordinal) {
			state_->nvml_cards.push_back(NvmlCard{.ordinal = ordinal});
		}
		state_->machine = std::move(machine);
		installed = state_.get();
	}

	Fake(Fake const&) = delete;
	Fake(Fake&&) = delete;
	auto operator=(Fake const&) -> Fake& = delete;
	auto operator=(Fake&&) -> Fake& = delete;

	~Fake() {
		installed = nullptr;
	}

	[[nodiscard]] auto driver() const -> driver::Driver {
		return driver::Driver{
		    .cuda =
		        {
		            .init = {.function = fake_init},
		            .driver_get_version = {.function = fake_driver_get_version},
		            .device_get_count = {.function = fake_device_get_count},
		            .device_get = {.function = fake_device_get},
		            .device_get_attribute = {.function = fake_device_get_attribute},
		            .device_total_mem = {.function = fake_device_total_mem},
		            .device_can_access_peer = {.function = fake_device_can_access_peer},
		            .device_get_p2p_attribute = {.function = fake_device_get_p2p_attribute},
		            .primary_ctx_retain = {.function = fake_primary_ctx_retain},
		            .primary_ctx_release = {.function = fake_primary_ctx_release},
		            .ctx_set_current = {.function = fake_ctx_set_current},
		            .ctx_set_limit = {.function = fake_ctx_set_limit},
		            .ctx_enable_peer_access = {.function = fake_ctx_enable_peer_access},
		            .mem_alloc = {.function = fake_mem_alloc},
		            .mem_free = {.function = fake_mem_free},
		            .mem_get_allocation_granularity = {.function = fake_mem_get_allocation_granularity},
		            .mem_create = {.function = fake_mem_create},
		            .mem_address_reserve = {.function = fake_mem_address_reserve},
		            .mem_map = {.function = fake_mem_map},
		            .mem_set_access = {.function = fake_mem_set_access},
		            .mem_unmap = {.function = fake_mem_unmap},
		            .mem_release = {.function = fake_mem_release},
		            .mem_address_free = {.function = fake_mem_address_free},
		            .mem_host_register = {.function = fake_mem_host_register},
		            .mem_host_unregister = {.function = fake_mem_host_unregister},
		            .mem_host_get_device_pointer = {.function = fake_mem_host_get_device_pointer},
		            .memcpy_htod_async = {.function = fake_memcpy_htod_async},
		            .memcpy_dtoh_async = {.function = fake_memcpy_dtoh_async},
		            .memcpy_peer_async = {.function = fake_memcpy_peer_async},
		            .stream_create = {.function = fake_stream_create},
		            .stream_destroy = {.function = fake_stream_destroy},
		            .stream_wait_event = {.function = fake_stream_wait_event},
		            .event_create = {.function = fake_event_create},
		            .event_destroy = {.function = fake_event_destroy},
		            .event_record = {.function = fake_event_record},
		            .event_query = {.function = fake_event_query},
		            .event_elapsed_time = {.function = fake_event_elapsed_time},
		            .module_load_data_ex = {.function = fake_module_load_data_ex},
		            .module_unload = {.function = fake_module_unload},
		            .module_get_function = {.function = fake_module_get_function},
		            .func_get_param_info = {.function = fake_func_get_param_info},
		            .func_set_attribute = {.function = fake_func_set_attribute},
		            .launch_kernel = {.function = fake_launch_kernel},
		            .launch_cooperative_kernel = {.function = fake_launch_cooperative_kernel},
		        },
		    .management =
		        {
		            .init = {.function = fake_nvml_init},
		            .shutdown = {.function = fake_nvml_shutdown},
		            .device_by_pci_bus_id = {.function = fake_nvml_device_by_pci_bus_id},
		            .nvlink_state = {.function = fake_nvml_nvlink_state},
		            .nvlink_remote_pci_info = {.function = fake_nvml_nvlink_remote_pci_info},
		            .clock_info = {.function = fake_nvml_clock_info},
		            .performance_state = {.function = fake_nvml_performance_state},
		            .power_usage = {.function = fake_nvml_power_usage},
		            .enforced_power_limit = {.function = fake_nvml_enforced_power_limit},
		            .clocks_event_reasons = {.function = fake_nvml_clocks_event_reasons},
		            .field_values = {.function = fake_nvml_field_values},
		            .temperature = {.function = fake_nvml_temperature},
		            .nvlink_version = {.function = fake_nvml_nvlink_version},
		        },
		};
	}

	/** How many vendor calls the engine has made so far. */
	[[nodiscard]] auto calls() const -> std::size_t {
		return state_->calls;
	}

	/** How many resources of a kind are alive: retained contexts count once per card. */
	[[nodiscard]] auto live(Kind kind) const -> std::size_t {
		auto const is_live = [](auto const& record) {
			return record.life == Life::Live;
		};
		switch (kind) {
		case Kind::Context:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->contexts, [](ContextRecord const& record) {
				return record.retains > 0;
			}));
		case Kind::DeviceMemory:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->device_blocks | std::views::values, is_live));
		case Kind::VmmAllocation:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->vmm_handles | std::views::values, is_live));
		case Kind::VmmAddressRange:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->vmm_ranges | std::views::values, is_live));
		case Kind::VmmMapping:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->vmm_ranges | std::views::values, [](VmmRange const& range) {
				return range.life == Life::Live && range.mapped_handle.has_value();
			}));
		case Kind::HostMemory:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->registrations | std::views::values, is_live));
		case Kind::Stream:
		case Kind::Event:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->objects, [&](Object const& object) {
				return object.kind == kind && object.life == Life::Live;
			}));
		case Kind::Module:
			return core::narrow<std::size_t>(std::ranges::count_if(state_->modules, is_live));
		case Kind::ManagementSession:
			return core::narrow<std::size_t>(state_->sessions);
		}
		return 0;
	}

	/** Every resource kind's live count is zero: nothing the engine acquired is left. */
	[[nodiscard]] auto nothing_live() const -> bool {
		constexpr auto kinds =
		    std::array{Kind::Context,    Kind::DeviceMemory, Kind::VmmAllocation, Kind::VmmAddressRange, Kind::VmmMapping,
			           Kind::HostMemory, Kind::Stream,       Kind::Event,         Kind::Module,          Kind::ManagementSession};
		return std::ranges::all_of(kinds, [&](Kind kind) {
			return live(kind) == 0;
		});
	}

	[[nodiscard]] auto violations() const -> std::span<Violation const> {
		return state_->violations;
	}

	[[nodiscard]] auto launches() const -> std::span<Launch const> {
		return state_->launches;
	}

	/** Whether `from` has `to`'s memory mapped. */
	[[nodiscard]] auto peer_access(CUdevice from, CUdevice to) const -> bool {
		return state_->peers.contains({from, to});
	}

	/** The limit value last configured on card `ordinal` via `cuCtxSetLimit`, if any. */
	[[nodiscard]] auto limit(CUdevice ordinal, driver::Limit which) const -> std::optional<std::size_t> {
		if (ordinal < 0 || !std::cmp_less(ordinal, state_->contexts.size())) {
			return std::nullopt;
		}
		auto const& limits = state_->contexts[static_cast<std::size_t>(ordinal)].limits;
		auto const found = limits.find(which);
		return found == limits.end() ? std::nullopt : std::optional{found->second};
	}

	/** The VMM access permission currently configured on `address` for card `ordinal`, if mapped. */
	[[nodiscard]] auto vmm_access(CUdeviceptr address, CUdevice ordinal) const -> std::optional<driver::MemAccessFlags> {
		auto const found = state_->vmm_ranges.find(address);
		if (found == state_->vmm_ranges.end() || found->second.life != Life::Live) {
			return std::nullopt;
		}
		auto const access = found->second.access.find(ordinal);
		return access == found->second.access.end() ? std::nullopt : std::optional{access->second};
	}

private:
	std::unique_ptr<State> state_;
};

}
