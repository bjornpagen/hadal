// SPDX-License-Identifier: AGPL-3.0-only
export module engine.driver:probe;

import std;
import engine.core;
import :abi;
import :error;

namespace engine::driver {

export inline constexpr int required_cuda_driver_version = 13030;
export inline constexpr std::uint32_t nvlink_links_per_card = 4;

export struct CardFacts {
	CUdevice ordinal;
	int compute_major;
	int compute_minor;
	int sm_count;
	std::uint64_t memory_bytes;
	PciAddress pci;
	int host_numa;

	[[nodiscard]] constexpr auto operator==(CardFacts const&) const -> bool = default;
};

export struct Census {
	int driver_version;
	std::vector<CardFacts> cards;
};

export struct PeerFacts {
	int performance_rank;
	bool native_atomics;

	[[nodiscard]] constexpr auto operator==(PeerFacts const&) const -> bool = default;
};

export struct L2Persistence {
	std::uint64_t max_persisting_bytes;
	std::uint64_t max_access_policy_window_bytes;

	[[nodiscard]] constexpr auto operator==(L2Persistence const&) const -> bool = default;
};

template<Attribute... Which>
[[nodiscard]] auto attributes(Api const& api, CUdevice device) -> core::Result<std::array<int, sizeof...(Which)>, DeviceError> {
	auto out = std::array<int, sizeof...(Which)>{};
	auto idx = std::size_t{0};
	auto ok = core::Result<void, DeviceError>{};
	auto const read = [&](Attribute which) {
		if (ok) {
			ok = call(api.device_get_attribute, &out[idx++], which, device);
		}
	};
	(read(Which), ...);
	return ok.transform([&] { return out; });
}

[[nodiscard]] auto card_facts(Api const& api, int ordinal) -> core::Result<CardFacts, DeviceError> {
	auto device = CUdevice{};
	auto memory = std::size_t{0};
	if (auto got = call(api.device_get, &device, ordinal).and_then([&] { return call(api.device_total_mem, &memory, device); }); !got) {
		return std::unexpected(got.error());
	}
	return attributes<Attribute::ComputeCapabilityMajor, Attribute::ComputeCapabilityMinor, Attribute::MultiprocessorCount,
	                  Attribute::PciDomainId, Attribute::PciBusId, Attribute::PciDeviceId, Attribute::HostNumaId>(api, device)
	    .transform([&](auto const& a) {
		    return CardFacts{
		        .ordinal = device,
		        .compute_major = a[0],
		        .compute_minor = a[1],
		        .sm_count = a[2],
		        .memory_bytes = memory,
		        .pci = {.domain = core::narrow<std::uint32_t>(a[3]),
		                .bus = core::narrow<std::uint32_t>(a[4]),
		                .device = core::narrow<std::uint32_t>(a[5])},
		        .host_numa = a[6],
		    };
	    });
}

/** Initializes the driver and reads the machine's census. */
export [[nodiscard]] auto census(Api const& api) -> core::Result<Census, DeviceError> {
	auto version = 0;
	if (auto got = call(api.driver_get_version, &version); !got) {
		return std::unexpected(got.error());
	}
	// CUDA reports zero GPUs as `NoDevice` from `cuInit`; treat it as an empty census.
	if (auto const status = api.init(0); status == Status::NoDevice) {
		return Census{.driver_version = version, .cards = {}};
	} else if (status != Status::Success) {
		return std::unexpected(DeviceError{.reason = Failure{.symbol = api.init.symbol, .status = status}});
	}
	auto count = 0;
	if (auto got = call(api.device_get_count, &count); !got) {
		return std::unexpected(got.error());
	}
	auto result = Census{.driver_version = version, .cards = {}};
	result.cards.reserve(core::narrow<std::size_t>(count));
	for (auto ordinal = 0; ordinal < count; ++ordinal) {
		auto facts = card_facts(api, ordinal);
		if (!facts) {
			return std::unexpected(facts.error());
		}
		result.cards.push_back(*facts);
	}
	return result;
}

export [[nodiscard]] auto peer_facts(Api const& api, CUdevice from, CUdevice to) -> core::Result<PeerFacts, DeviceError> {
	auto rank = 0;
	auto atomics = 0;
	return call(api.device_get_p2p_attribute, &rank, PeerAttribute::PerformanceRank, from, to)
	    .and_then([&] { return call(api.device_get_p2p_attribute, &atomics, PeerAttribute::NativeAtomicSupported, from, to); })
	    .transform([&] { return PeerFacts{.performance_rank = rank, .native_atomics = atomics == 1}; });
}

export [[nodiscard]] auto l2_persistence(Api const& api, CUdevice device) -> core::Result<L2Persistence, DeviceError> {
	return attributes<Attribute::MaxPersistingL2CacheSize, Attribute::MaxAccessPolicyWindowSize>(api, device).transform([](auto const& a) {
		return L2Persistence{
		    .max_persisting_bytes = core::narrow<std::uint64_t>(a[0]),
		    .max_access_policy_window_bytes = core::narrow<std::uint64_t>(a[1]),
		};
	});
}

export [[nodiscard]] auto can_access_peer(Api const& api, CUdevice from, CUdevice to) -> core::Result<bool, DeviceError> {
	auto can = 0;
	return call(api.device_can_access_peer, &can, from, to).transform([&] { return can == 1; });
}

}
