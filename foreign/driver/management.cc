// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:management;

import std;
import engine.core;
import :abi;
import :error;

namespace engine::driver {

export struct LinkMissing { [[nodiscard]] constexpr auto operator==(LinkMissing const&) const -> bool = default; };
export struct LinkDown { [[nodiscard]] constexpr auto operator==(LinkDown const&) const -> bool = default; };
export struct LinkUp { PciAddress remote; [[nodiscard]] constexpr auto operator==(LinkUp const&) const -> bool = default; };
export using LinkReading = std::variant<LinkMissing, LinkDown, LinkUp>;

/** NVML performance states; P0 is highest, GeForce Ampere runs CUDA work in P2. */
export enum class PerformanceState : std::uint8_t { P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15 };

export struct MemoryClock {
	std::uint32_t megahertz;
	std::optional<PerformanceState> state;
	[[nodiscard]] constexpr auto operator==(MemoryClock const&) const -> bool = default;
};
export struct SmClock { std::uint32_t megahertz; [[nodiscard]] constexpr auto operator==(SmClock const&) const -> bool = default; };
export struct Power {
	std::uint32_t draw_milliwatts;
	std::uint32_t limit_milliwatts;
	[[nodiscard]] constexpr auto operator==(Power const&) const -> bool = default;
};
export struct GpuTemperature { std::int32_t celsius; [[nodiscard]] constexpr auto operator==(GpuTemperature const&) const -> bool = default; };
export struct ClocksEventReasons {
	std::uint64_t bits;
	[[nodiscard]] constexpr auto contains(ClocksEventReason reason) const -> bool { return (bits & std::to_underlying(reason)) != 0; }
	[[nodiscard]] constexpr auto operator==(ClocksEventReasons const&) const -> bool = default;
};
export struct ClocksEventCounters {
	std::optional<std::chrono::nanoseconds> sw_power_cap, sync_boost, sw_thermal_slowdown, hw_thermal_slowdown, hw_power_brake_slowdown;
	[[nodiscard]] constexpr auto operator==(ClocksEventCounters const&) const -> bool = default;
};
export struct NvlinkLinkReading {
	NvlinkVersion version;
	std::optional<std::uint32_t> megabytes_per_second;
	[[nodiscard]] constexpr auto operator==(NvlinkLinkReading const&) const -> bool = default;
};

template<class T>
[[nodiscard]] auto leading(std::array<std::byte, 8> const& bytes) -> T {
	auto part = std::array<std::byte, sizeof(T)>{};
	std::ranges::copy_n(bytes.begin(), sizeof(T), part.begin());
	return std::bit_cast<T>(part);
}

[[nodiscard]] auto count_of(FieldValue const& field) -> std::optional<std::uint64_t> {
	if (field.status != ManagementStatus::Success) {
		return std::nullopt;
	}
	auto const non_neg = [](auto v) -> std::optional<std::uint64_t> { return v < 0 ? std::nullopt : std::optional{static_cast<std::uint64_t>(v)}; };
	switch (field.value_type) {
	case ValueType::UnsignedInt: return leading<unsigned int>(field.value);
	case ValueType::UnsignedLong: return leading<unsigned long>(field.value);
	case ValueType::UnsignedLongLong: return leading<unsigned long long>(field.value);
	case ValueType::UnsignedShort: return leading<unsigned short>(field.value);
	case ValueType::SignedLongLong: return non_neg(leading<long long>(field.value));
	case ValueType::SignedInt: return non_neg(leading<int>(field.value));
	case ValueType::Double: return std::nullopt;
	}
	return std::nullopt;
}

[[nodiscard]] auto nanoseconds_of(FieldValue const& field) -> std::optional<std::chrono::nanoseconds> {
	return count_of(field).transform([](std::uint64_t count) {
		return std::chrono::nanoseconds{core::narrow<std::chrono::nanoseconds::rep>(count)};
	});
}

auto release_management(Management& api) noexcept -> void {
	if (api.shutdown.function != nullptr) {
		std::ignore = api.shutdown();
	}
}

/** Initialized NVML session querying cards by PCI address so no vendor device handle outlives the session. */
export class ManagementSession {
public:
	[[nodiscard]] static auto open(Management const& api) -> core::Result<ManagementSession, DeviceError> {
		return call(api.init).transform([&] { return ManagementSession{api}; });
	}

	[[nodiscard]] auto link(PciAddress card, std::uint32_t link) const -> core::Result<LinkReading, DeviceError> {
		return with_device(card, [&](nvmlDevice_t device) -> core::Result<LinkReading, DeviceError> {
			auto state = EnableState::Disabled;
			// NVML answers `NotSupported` for a link index the card lacks or a card without NVLink.
			if (auto const status = api_->nvlink_state(device, link, &state); status == ManagementStatus::NotSupported) {
				return LinkReading{LinkMissing{}};
			} else if (status != ManagementStatus::Success) {
				return std::unexpected(DeviceError{.reason = ManagementFailure{.symbol = api_->nvlink_state.symbol, .status = status}});
			}
			if (state != EnableState::Enabled) {
				return LinkReading{LinkDown{}};
			}
			auto remote = PciInfo{};
			return call(api_->nvlink_remote_pci_info, device, link, &remote).transform([&] {
				return LinkReading{LinkUp{.remote = {.domain = remote.domain, .bus = remote.bus, .device = remote.device}}};
			});
		});
	}

	[[nodiscard]] auto memory_clock(PciAddress card) const -> core::Result<MemoryClock, DeviceError> {
		auto megahertz = 0U;
		auto state = 0;
		return with_device(card, [&](nvmlDevice_t device) {
			return call(api_->clock_info, device, ClockType::Memory, &megahertz)
			    .and_then([&] { return call(api_->performance_state, device, &state); })
			    .transform([&] {
				    return MemoryClock{.megahertz = megahertz,
				                       .state = state >= 0 && state <= 15 ? std::optional{static_cast<PerformanceState>(state)} : std::nullopt};
			    });
		});
	}

	[[nodiscard]] auto sm_clock(PciAddress card) const -> core::Result<SmClock, DeviceError> {
		auto mhz = 0U;
		return with_device(card, [&](nvmlDevice_t d) {
			return call(api_->clock_info, d, ClockType::Sm, &mhz).transform([&] { return SmClock{.megahertz = mhz}; });
		});
	}

	[[nodiscard]] auto power(PciAddress card) const -> core::Result<Power, DeviceError> {
		auto draw = 0U;
		auto limit = 0U;
		return with_device(card, [&](nvmlDevice_t d) {
			return call(api_->power_usage, d, &draw)
			    .and_then([&] { return call(api_->enforced_power_limit, d, &limit); })
			    .transform([&] { return Power{.draw_milliwatts = draw, .limit_milliwatts = limit}; });
		});
	}

	[[nodiscard]] auto gpu_temperature(PciAddress card) const -> core::Result<GpuTemperature, DeviceError> {
		auto r = Temperature{.version = temperature_v1, .sensor = TemperatureSensor::Gpu, .celsius = 0};
		return with_device(card, [&](nvmlDevice_t d) {
			return call(api_->temperature, d, &r).transform([&] { return GpuTemperature{.celsius = r.celsius}; });
		});
	}

	[[nodiscard]] auto clocks_event_reasons(PciAddress card) const -> core::Result<ClocksEventReasons, DeviceError> {
		auto bits = 0ULL;
		return with_device(card, [&](nvmlDevice_t d) {
			return call(api_->clocks_event_reasons, d, &bits).transform([&] { return ClocksEventReasons{.bits = bits}; });
		});
	}

	[[nodiscard]] auto clocks_event_counters(PciAddress card) const -> core::Result<ClocksEventCounters, DeviceError> {
		auto f = std::array{request(Field::SwPowerCap), request(Field::SyncBoost), request(Field::SwThermalSlowdown),
		                    request(Field::HwThermalSlowdown), request(Field::HwPowerBrakeSlowdown)};
		return with_device(card, [&](nvmlDevice_t d) {
			return call(api_->field_values, d, core::narrow<int>(f.size()), f.data()).transform([&] {
				return ClocksEventCounters{.sw_power_cap = nanoseconds_of(f[0]),
				                           .sync_boost = nanoseconds_of(f[1]),
				                           .sw_thermal_slowdown = nanoseconds_of(f[2]),
				                           .hw_thermal_slowdown = nanoseconds_of(f[3]),
				                           .hw_power_brake_slowdown = nanoseconds_of(f[4])};
			});
		});
	}

	[[nodiscard]] auto nvlink(PciAddress card, std::uint32_t link) const -> core::Result<NvlinkLinkReading, DeviceError> {
		core::invariant(link < 6);
		auto version = 0U;
		auto f = std::array{request(nvlink_speed_field(link))};
		return with_device(card, [&](nvmlDevice_t d) {
			return call(api_->field_values, d, 1, f.data())
			    .and_then([&] { return call(api_->nvlink_version, d, link, &version); })
			    .transform([&] {
				    return NvlinkLinkReading{
				        .version = static_cast<NvlinkVersion>(version),
				        .megabytes_per_second = count_of(f[0]).transform([](std::uint64_t v) { return core::narrow<std::uint32_t>(v); }),
				    };
			    });
		});
	}

private:
	explicit ManagementSession(Management const& api) : api_{api} {}

	[[nodiscard]] static constexpr auto request(Field field) -> FieldValue {
		return {.field = field, .scope = 0, .timestamp_microseconds = 0, .latency_microseconds = 0,
		        .value_type = ValueType::UnsignedLongLong, .status = ManagementStatus::Unknown, .value = {}};
	}

	template<class Fn>
	[[nodiscard]] auto with_device(PciAddress card, Fn&& fn) const -> std::invoke_result_t<Fn, nvmlDevice_t> {
		auto const bus_id = std::format("{:08x}:{:02x}:{:02x}.0", card.domain, card.bus, card.device);
		auto* device = nvmlDevice_t{};
		return call(api_->device_by_pci_bus_id, bus_id.c_str(), &device)
		    .transform([&] { return device; })
		    .and_then(std::forward<Fn>(fn));
	}

	Owned<Management, release_management> api_;
};

}
