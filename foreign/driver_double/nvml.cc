// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver_double:nvml;

import std;
import engine.core;
import engine.driver;
import :machine;
import :ledger;

namespace engine::driver_double {

using driver::ManagementStatus;

auto fake_nvml_init() -> ManagementStatus { ++state().sessions; return ManagementStatus::Success; }

auto fake_nvml_shutdown() -> ManagementStatus {
	if (state().sessions == 0) { violate(Violation::DoubleRelease); return ManagementStatus::Uninitialized; }
	--state().sessions;
	return ManagementStatus::Success;
}

[[nodiscard]] auto session_card_entry(driver::nvmlDevice_t device) -> NvmlCard const* {
	auto const* const found = find_record(state().nvml_cards, device);
	return found == nullptr || state().sessions == 0 ? nullptr : found;
}

[[nodiscard]] auto session_card(driver::nvmlDevice_t device) -> CardModel const* {
	auto const* const found = session_card_entry(device);
	return found == nullptr ? nullptr : &card(found->ordinal);
}

template<auto Field, class Out>
auto fake_nvml_card_field(driver::nvmlDevice_t device, Out* out) -> ManagementStatus {
	auto const* const model = session_card(device);
	if (model == nullptr) { return ManagementStatus::InvalidArgument; }
	*out = static_cast<Out>(model->*Field);
	return ManagementStatus::Success;
}

auto fake_nvml_device_by_pci_bus_id(char const* bus_id, driver::nvmlDevice_t* device) -> ManagementStatus {
	auto& m = state();
	if (m.sessions == 0) { return ManagementStatus::Uninitialized; }
	for (auto& candidate : m.nvml_cards) {
		auto const pci = pci_of(candidate.ordinal);
		if (std::format("{:08x}:{:02x}:{:02x}.0", pci.domain, pci.bus, pci.device) == bus_id) {
			*device = reinterpret_cast<driver::nvmlDevice_t>(&candidate);
			return ManagementStatus::Success;
		}
	}
	return ManagementStatus::NotFound;
}

[[nodiscard]] auto link_model(driver::nvmlDevice_t device, unsigned int link) -> std::optional<LinkModel> {
	auto const* const model = session_card(device);
	return model == nullptr ? std::nullopt : std::optional{link < model->links.size() ? model->links[link] : LinkModel::Missing};
}

auto fake_nvml_nvlink_state(driver::nvmlDevice_t device, unsigned int link, driver::EnableState* active) -> ManagementStatus {
	auto const model = link_model(device, link);
	if (!model) { return ManagementStatus::InvalidArgument; }
	switch (*model) {
	case LinkModel::ToPeer:
	case LinkModel::Elsewhere: *active = driver::EnableState::Enabled; return ManagementStatus::Success;
	case LinkModel::Down: *active = driver::EnableState::Disabled; return ManagementStatus::Success;
	case LinkModel::Missing: return ManagementStatus::NotSupported;
	}
	return ManagementStatus::Unknown;
}

auto fake_nvml_nvlink_remote_pci_info(driver::nvmlDevice_t device, unsigned int link, driver::PciInfo* info) -> ManagementStatus {
	auto const* const entry = session_card_entry(device);
	auto const model = link_model(device, link);
	if (entry == nullptr || !model || (*model != LinkModel::ToPeer && *model != LinkModel::Elsewhere)) {
		return ManagementStatus::InvalidArgument;
	}
	auto const peer = (entry->ordinal + 1) % core::narrow<int>(state().machine.cards.size());
	auto const remote = *model == LinkModel::ToPeer ? pci_of(peer) : elsewhere;
	*info = {.bus_id_legacy = {}, .domain = remote.domain, .bus = remote.bus, .device = remote.device,
	         .pci_device_id = 0, .pci_subsystem_id = 0, .bus_id = {}};
	return ManagementStatus::Success;
}

auto fake_nvml_clock_info(driver::nvmlDevice_t device, driver::ClockType type, unsigned int* clock) -> ManagementStatus {
	auto const* const model = session_card(device);
	if (model == nullptr) { return ManagementStatus::InvalidArgument; }
	switch (type) {
	case driver::ClockType::Memory: *clock = model->memory_clock; return ManagementStatus::Success;
	case driver::ClockType::Sm: *clock = model->sm_clock; return ManagementStatus::Success;
	case driver::ClockType::Graphics:
	case driver::ClockType::Video: return ManagementStatus::NotSupported;
	}
	return ManagementStatus::InvalidArgument;
}

auto fake_nvml_temperature(driver::nvmlDevice_t device, driver::Temperature* reading) -> ManagementStatus {
	auto const* const model = session_card(device);
	if (model == nullptr || reading == nullptr || reading->sensor != driver::TemperatureSensor::Gpu) {
		return ManagementStatus::InvalidArgument;
	}
	if (reading->version != driver::temperature_v1) { return ManagementStatus::ArgumentVersionMismatch; }
	reading->celsius = model->gpu_celsius;
	return ManagementStatus::Success;
}

auto fake_nvml_nvlink_version(driver::nvmlDevice_t device, unsigned int link, unsigned int* version) -> ManagementStatus {
	auto const* const model = session_card(device);
	auto const link_state = link_model(device, link);
	if (model == nullptr || !link_state) { return ManagementStatus::InvalidArgument; }
	if (*link_state == LinkModel::Missing) { return ManagementStatus::NotSupported; }
	*version = model->nvlink_version;
	return ManagementStatus::Success;
}

auto answer(driver::FieldValue& field, std::optional<std::uint64_t> count, driver::ValueType type) -> void {
	if (!count) { field.status = ManagementStatus::NotSupported; return; }
	field.status = ManagementStatus::Success;
	field.value_type = type;
	field.value = {};
	if (type == driver::ValueType::UnsignedInt) {
		std::ranges::copy(std::bit_cast<std::array<std::byte, 4>>(core::narrow<unsigned int>(*count)), field.value.begin());
	} else {
		field.value = std::bit_cast<std::array<std::byte, 8>>(static_cast<unsigned long long>(*count));
	}
}

auto fake_nvml_field_values(driver::nvmlDevice_t device, int count, driver::FieldValue* values) -> ManagementStatus {
	auto const* const model = session_card(device);
	if (model == nullptr || count < 0 || values == nullptr) { return ManagementStatus::InvalidArgument; }
	constexpr auto first_speed = std::to_underlying(driver::Field::NvlinkSpeedLink0);
	using CounterField = std::pair<driver::Field, std::optional<std::chrono::nanoseconds> driver::ClocksEventCounters::*>;
	constexpr auto counter_fields = std::array<CounterField, 5>{{
	    {driver::Field::SwPowerCap, &driver::ClocksEventCounters::sw_power_cap},
	    {driver::Field::SyncBoost, &driver::ClocksEventCounters::sync_boost},
	    {driver::Field::SwThermalSlowdown, &driver::ClocksEventCounters::sw_thermal_slowdown},
	    {driver::Field::HwThermalSlowdown, &driver::ClocksEventCounters::hw_thermal_slowdown},
	    {driver::Field::HwPowerBrakeSlowdown, &driver::ClocksEventCounters::hw_power_brake_slowdown},
	}};
	for (auto& field : std::span{values, static_cast<std::size_t>(count)}) {
		auto const id = std::to_underlying(field.field);
		if (id >= first_speed && id < first_speed + 6) {
			auto const link = id - first_speed;
			auto const present = link < model->links.size() && model->links[link] != LinkModel::Missing;
			answer(field, present ? std::optional<std::uint64_t>{model->nvlink_megabytes_per_second} : std::nullopt,
			       driver::ValueType::UnsignedInt);
			continue;
		}
		for (auto const& [tag, member] : counter_fields) {
			if (field.field == tag) {
				auto const ns = (model->clocks_event_counters.*member).transform([](auto v) { return core::narrow<std::uint64_t>(v.count()); });
				answer(field, ns, driver::ValueType::UnsignedLongLong);
				break;
			}
		}
	}
	return ManagementStatus::Success;
}

}
