// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver_double:machine;

import std;
import engine.driver;
import engine.prims;
import engine.ptx;

namespace engine::driver_double {

export enum class LinkModel : std::uint8_t { ToPeer, Elsewhere, Down, Missing };

/** Modelled GPU card; defaults represent an RTX 3090 bridged to its peer over four NVLink links in P2. */
export struct CardModel {
	int compute_major = ptx::abi.header.sm / 10;
	int compute_minor = ptx::abi.header.sm % 10;
	int host_numa_id = 0;
	int sm_count = device::prims::sm86.sms;
	std::uint64_t memory_bytes = 25'447'170'048;
	std::array<LinkModel, 4> links = {LinkModel::ToPeer, LinkModel::ToPeer, LinkModel::ToPeer, LinkModel::ToPeer};
	bool reaches_peer = true;
	std::uint32_t memory_clock = 9501;
	int performance_state = 2;
	std::uint32_t sm_clock = 1695;
	int gpu_celsius = 41;
	std::uint32_t power_draw_milliwatts = 300'000;
	std::uint32_t power_limit_milliwatts = 350'000;
	std::uint64_t clocks_event_reasons = 0x4;
	driver::ClocksEventCounters clocks_event_counters = {
	    .sw_power_cap = std::chrono::nanoseconds{1'500'000}, .sync_boost = std::chrono::nanoseconds{0},
	    .sw_thermal_slowdown = std::chrono::nanoseconds{0}, .hw_thermal_slowdown = std::chrono::nanoseconds{0},
	    .hw_power_brake_slowdown = std::nullopt,
	};
	unsigned int nvlink_version = 4;
	std::uint32_t nvlink_megabytes_per_second = 14'062;
	int peer_performance_rank = 0;
	bool native_atomics = false;
	int max_persisting_l2_bytes = 3 * 1024 * 1024;
	int max_access_policy_window_bytes = 134'213'632;
	std::size_t vmm_granularity_bytes = std::size_t{2} << 20U;
};

export struct JitAccepts {};
export struct JitRejects { driver::Status status; std::string log; };

export struct Machine {
	int driver_version = 13030;
	driver::Status init = driver::Status::Success;
	std::vector<CardModel> cards = {CardModel{}, CardModel{}};
	std::optional<std::size_t> failing_call = std::nullopt;
	std::variant<JitAccepts, JitRejects> jit = JitAccepts{};
	std::size_t pending_queries = 0;
	float milliseconds_per_operation = 1.0F;
};

export enum class Kind : std::uint8_t {
	Context, DeviceMemory, VmmAllocation, VmmAddressRange, VmmMapping, HostMemory, Stream, Event, Module, ManagementSession,
};

export enum class Violation : std::uint8_t {
	UnknownHandle, DoubleRelease, ReleasedAfterContext, OutlivedContext, NoCurrentContext, DestroyedCurrentContext,
	WrongContext, Unpinned, OutOfBounds,
};

export struct Launch {
	driver::CUdevice ordinal;
	std::string entry;
	driver::Dim grid;
	driver::Dim block;
	std::uint32_t shared_bytes;
	driver::Residency residency;
	std::vector<std::byte> parameters;
};

export enum class TransferKind : std::uint8_t { HtoD, DtoH, DtoD, Peer, Memset };

export struct TransferRecord {
	TransferKind kind;
	driver::CUdevice ordinal;
	driver::CUdeviceptr destination;
	driver::CUdeviceptr source;
	std::size_t bytes;
	std::uint8_t fill_value;
};

export [[nodiscard]] constexpr auto pci_of(int ordinal) -> driver::PciAddress {
	return {.domain = 0, .bus = 0x01 + 0x40 * static_cast<std::uint32_t>(ordinal), .device = 0};
}

export inline constexpr driver::PciAddress elsewhere = {.domain = 0, .bus = 0xee, .device = 0};

}
