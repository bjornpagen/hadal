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

/** Installed test double exposing `driver::Driver` C tables and post-run inspection of leaks, violations, launches, and DMA. */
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
	~Fake() { installed = nullptr; }

	[[nodiscard]] auto driver() const -> driver::Driver {
		return {
		    .cuda = {
		        .init = {guarded<fake_init>},
		        .driver_get_version = {guarded<fake_driver_get_version>},
		        .device_get_count = {guarded<fake_device_get_count>},
		        .device_get = {guarded<fake_device_get>},
		        .device_get_attribute = {guarded<fake_device_get_attribute>},
		        .device_total_mem = {guarded<fake_device_total_mem>},
		        .device_can_access_peer = {guarded<fake_device_can_access_peer>},
		        .device_get_p2p_attribute = {guarded<fake_device_get_p2p_attribute>},
		        .primary_ctx_retain = {guarded<fake_primary_ctx_retain>},
		        .primary_ctx_release = {guarded<fake_primary_ctx_release>},
		        .ctx_set_current = {guarded<fake_ctx_set_current>},
		        .ctx_set_limit = {guarded<fake_ctx_set_limit>},
		        .ctx_enable_peer_access = {guarded<fake_ctx_enable_peer_access>},
		        .mem_alloc = {guarded<fake_mem_alloc>},
		        .mem_free = {guarded<fake_mem_free>},
		        .mem_get_allocation_granularity = {guarded<fake_mem_get_allocation_granularity>},
		        .mem_create = {guarded<fake_mem_create>},
		        .mem_address_reserve = {guarded<fake_mem_address_reserve>},
		        .mem_map = {guarded<fake_mem_map>},
		        .mem_set_access = {guarded<fake_mem_set_access>},
		        .mem_unmap = {guarded<fake_mem_unmap>},
		        .mem_release = {guarded<fake_mem_release>},
		        .mem_address_free = {guarded<fake_mem_address_free>},
		        .mem_host_register = {guarded<fake_mem_host_register>},
		        .mem_host_unregister = {guarded<fake_mem_host_unregister>},
		        .mem_host_get_device_pointer = {guarded<fake_mem_host_get_device_pointer>},
		        .memcpy_htod_async = {guarded<fake_memcpy_htod_async>},
		        .memcpy_dtoh_async = {guarded<fake_memcpy_dtoh_async>},
		        .memcpy_dtod_async = {guarded<fake_memcpy_dtod_async>},
		        .memcpy_peer_async = {guarded<fake_memcpy_peer_async>},
		        .memset_d8_async = {guarded<fake_memset_d8_async>},
		        .stream_create = {guarded<fake_stream_create>},
		        .stream_destroy = {guarded<fake_stream_destroy>},
		        .stream_wait_event = {guarded<fake_stream_wait_event>},
		        .event_create = {guarded<fake_event_create>},
		        .event_destroy = {guarded<fake_event_destroy>},
		        .event_record = {guarded<fake_event_record>},
		        .event_query = {guarded<fake_event_query>},
		        .event_elapsed_time = {guarded<fake_event_elapsed_time>},
		        .module_load_data_ex = {guarded<fake_module_load_data_ex>},
		        .module_unload = {guarded<fake_module_unload>},
		        .module_get_function = {guarded<fake_module_get_function>},
		        .func_get_param_info = {guarded<fake_func_get_param_info>},
		        .func_set_attribute = {guarded<fake_func_set_attribute>},
		        .launch_kernel = {guarded<fake_launch_kernel>},
		        .launch_cooperative_kernel = {guarded<fake_launch_cooperative_kernel>},
		    },
		    .management = {
		        .init = {guarded<fake_nvml_init>},
		        .shutdown = {guarded<fake_nvml_shutdown>},
		        .device_by_pci_bus_id = {guarded<fake_nvml_device_by_pci_bus_id>},
		        .nvlink_state = {guarded<fake_nvml_nvlink_state>},
		        .nvlink_remote_pci_info = {guarded<fake_nvml_nvlink_remote_pci_info>},
		        .clock_info = {guarded<fake_nvml_clock_info>},
		        .performance_state = {guarded<fake_nvml_card_field<&CardModel::performance_state, int>>},
		        .power_usage = {guarded<fake_nvml_card_field<&CardModel::power_draw_milliwatts, unsigned int>>},
		        .enforced_power_limit = {guarded<fake_nvml_card_field<&CardModel::power_limit_milliwatts, unsigned int>>},
		        .clocks_event_reasons = {guarded<fake_nvml_card_field<&CardModel::clocks_event_reasons, unsigned long long>>},
		        .field_values = {guarded<fake_nvml_field_values>},
		        .temperature = {guarded<fake_nvml_temperature>},
		        .nvlink_version = {guarded<fake_nvml_nvlink_version>},
		    },
		};
	}

	[[nodiscard]] auto calls() const -> std::size_t { return state_->calls; }

	[[nodiscard]] auto live(Kind kind) const -> std::size_t {
		auto const count = [](auto&& range, auto&& pred) { return core::narrow<std::size_t>(std::ranges::count_if(range, pred)); };
		auto const is_live = [](auto const& r) { return r.life == Life::Live; };
		switch (kind) {
		case Kind::Context: return count(state_->contexts, [](ContextRecord const& r) { return r.retains > 0; });
		case Kind::DeviceMemory: return count(state_->device_blocks | std::views::values, is_live);
		case Kind::VmmAllocation: return count(state_->vmm_handles | std::views::values, is_live);
		case Kind::VmmAddressRange: return count(state_->vmm_ranges | std::views::values, is_live);
		case Kind::VmmMapping:
			return count(state_->vmm_ranges | std::views::values, [](VmmRange const& r) { return r.life == Life::Live && r.mapped_handle; });
		case Kind::HostMemory: return count(state_->registrations | std::views::values, is_live);
		case Kind::Stream:
		case Kind::Event: return count(state_->objects, [&](Object const& o) { return o.kind == kind && o.life == Life::Live; });
		case Kind::Module: return count(state_->modules, is_live);
		case Kind::ManagementSession: return core::narrow<std::size_t>(state_->sessions);
		}
		return 0;
	}

	[[nodiscard]] auto nothing_live() const -> bool {
		constexpr auto kinds = std::array{Kind::Context, Kind::DeviceMemory, Kind::VmmAllocation, Kind::VmmAddressRange, Kind::VmmMapping,
		                                  Kind::HostMemory, Kind::Stream, Kind::Event, Kind::Module, Kind::ManagementSession};
		return std::ranges::all_of(kinds, [&](Kind kind) { return live(kind) == 0; });
	}

	[[nodiscard]] auto violations() const -> std::span<Violation const> { return state_->violations; }
	[[nodiscard]] auto launches() const -> std::span<Launch const> { return state_->launches; }
	[[nodiscard]] auto transfers() const -> std::span<TransferRecord const> { return state_->transfers; }
	[[nodiscard]] auto peer_access(CUdevice from, CUdevice to) const -> bool { return state_->peers.contains({from, to}); }

	[[nodiscard]] auto limit(CUdevice ordinal, driver::Limit which) const -> std::optional<std::size_t> {
		if (ordinal < 0 || !std::cmp_less(ordinal, state_->contexts.size())) { return std::nullopt; }
		auto const& limits = state_->contexts[static_cast<std::size_t>(ordinal)].limits;
		auto const found = limits.find(which);
		return found == limits.end() ? std::nullopt : std::optional{found->second};
	}

	[[nodiscard]] auto vmm_access(CUdeviceptr address, CUdevice ordinal) const -> std::optional<driver::MemAccessFlags> {
		auto const found = state_->vmm_ranges.find(address);
		if (found == state_->vmm_ranges.end() || found->second.life != Life::Live) { return std::nullopt; }
		auto const access = found->second.access.find(ordinal);
		return access == found->second.access.end() ? std::nullopt : std::optional{access->second};
	}

	[[nodiscard]] auto read_vmm(CUdeviceptr address, std::size_t bytes) const -> std::optional<std::vector<std::byte>> {
		return read_vmm_snapshot(*state_, address, bytes);
	}

private:
	std::unique_ptr<State> state_;
};

}
