// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:check;

import std;
import engine.core;
import engine.driver;
import engine.file;
import engine.hugepage;
import engine.json;
import engine.model;
import engine.ptx;
import :bar0;
import :budget;
import :cli;

namespace engine::tune_app {

/**
 * Trained NVLink links per RTX 3090 card on a GA102 NVLink4 bridge.
 * @limitKind published
 * @owner apps/hadal-tune/check.cc
 * @unit links per GPU
 * @scope NVLink4 peer topology verification across both RTX 3090 cards
 * @source NVIDIA GA102 / GeForce RTX 3090 NVLink bridge specification (4 links/card -> 8 links across TP2)
 */
export inline constexpr std::uint32_t nvlink_links_per_card = 4;

/**
 * Linux sysfs NUMA node 0 1 GiB hugepage pool directory.
 * @limitKind published
 * @owner apps/hadal-tune/check.cc
 * @unit filesystem path
 * @scope live NUMA node-0 1 GiB hugepage reservation inspection
 * @source Linux kernel sysfs NUMA hugetlb ABI (`/sys/devices/system/node/node0/hugepages/hugepages-1048576kB`)
 */
export inline constexpr std::string_view default_node0_hugepages_dir = "/sys/devices/system/node/node0/hugepages/hugepages-1048576kB";

/**
 * Minimum CUDA-reported usable VRAM per RTX 3090 card derived from physical 24 GiB less the engine's driver reserve.
 * Real 24 GiB RTX 3090 cards report ~25,447,170,048 B (~23.70 GiB) via `cuDeviceTotalMem_v2` after firmware carveouts,
 * strictly above `card_memory_bytes - driver_reserve_bytes` (25,392,316,416 B).
 * @limitKind derived
 * @owner apps/hadal-tune/check.cc
 * @unit bytes
 * @scope per-card usable VRAM readiness floor in `inspect_driver`
 * @derivation `model::card_memory_bytes - model::driver_reserve_bytes` (`24 GiB - 360 MiB`)
 * @from device/model.h engine::model::{card_memory_bytes, driver_reserve_bytes}
 */
export inline constexpr std::uint64_t min_usable_vram_bytes = model::card_memory_bytes - model::driver_reserve_bytes;

/** Driver load state observed during topology probing. */
export enum class DriverPresence : std::uint8_t {
	Available,
	Unavailable,
	QueryFailed,
};

/** Dual-GPU NVLink4 peer topology verdict. */
export enum class PeerTopology : std::uint8_t {
	Nvlink4Ready,
	Degraded,
	Unavailable,
};

/** Outcome of one `engine.hugepage::Region::allocate` capability probe. */
export enum class AllocationProbe : std::uint8_t {
	Supported,
	Exhausted,
	Refused,
};

/** Observed per-card hardware facts returned by the CUDA driver and NVML. */
export struct CardSummary {
	int ordinal;
	int sm;
	int sm_count;
	std::uint64_t memory_bytes;
	std::uint32_t active_nvlink_links;
	std::optional<std::int32_t> gpu_die_temp_c;
	std::optional<std::uint32_t> power_limit_mw;
};

/** GPU driver, card count, `sm_86`, VRAM >= 24 GiB, and NVLink4 P2P topology probe report. */
export struct DriverCheck {
	CheckStatus status;
	DriverPresence presence;
	PeerTopology peer_topology;
	std::optional<int> driver_version;
	std::vector<CardSummary> cards;
	std::string summary;
};

/** Host hugepage capability and NUMA node-0 1 GiB pool probe report. */
export struct HugepageCheck {
	CheckStatus status;
	AllocationProbe probe_2mib;
	AllocationProbe probe_1gib_node0;
	std::optional<std::size_t> node0_1gib_total;
	std::optional<std::size_t> node0_1gib_free;
	std::size_t required_1gib_bf16;
	std::size_t required_1gib_fp8;
	std::string summary;
};

/** Complete host readiness preflight report emitted by `hadal-tune check`. */
export struct CheckReport {
	CheckStatus overall;
	DriverCheck driver_check;
	HugepageCheck hugepage_check;
	Bar0Report bar0_check;
};

[[nodiscard]] constexpr auto status_name(CheckStatus status) -> std::string_view {
	switch (status) {
	case CheckStatus::Pass:
		return "pass";
	case CheckStatus::Warn:
		return "warn";
	case CheckStatus::Fail:
		return "fail";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto presence_name(DriverPresence presence) -> std::string_view {
	switch (presence) {
	case DriverPresence::Available:
		return "available";
	case DriverPresence::Unavailable:
		return "driver_unavailable";
	case DriverPresence::QueryFailed:
		return "query_failed";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto peer_name(PeerTopology peer) -> std::string_view {
	switch (peer) {
	case PeerTopology::Nvlink4Ready:
		return "nvlink4_ready";
	case PeerTopology::Degraded:
		return "degraded";
	case PeerTopology::Unavailable:
		return "unavailable";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto alloc_probe_name(AllocationProbe probe) -> std::string_view {
	switch (probe) {
	case AllocationProbe::Supported:
		return "supported";
	case AllocationProbe::Exhausted:
		return "exhausted";
	case AllocationProbe::Refused:
		return "refused";
	}
	std::unreachable();
}

[[nodiscard]] constexpr auto thermal_name(ThermalState state) -> std::string_view {
	switch (state) {
	case ThermalState::Normal:
		return "normal";
	case ThermalState::Warning:
		return "warning";
	case ThermalState::Critical:
		return "critical";
	}
	std::unreachable();
}

[[nodiscard]] auto describe_device_error(driver::DeviceError const& error) -> std::string {
	if (auto const unavailable = core::alternative<driver::DriverUnavailable>(error.reason)) {
		auto const lib = unavailable->library == driver::Library::Cuda ? "CUDA" : "NVML";
		auto const stage = unavailable->stage == driver::LoadStage::Open ? "dlopen" : "dlsym";
		return std::format("DriverUnavailable: {} {} failed for '{}'", lib, stage, unavailable->name);
	}
	if (auto const failed = core::alternative<driver::Failure>(error.reason)) {
		return std::format("CUDA call '{}' returned status {}", failed->symbol, std::to_underlying(failed->status));
	}
	if (auto const mgmt = core::alternative<driver::ManagementFailure>(error.reason)) {
		return std::format("NVML call '{}' returned status {}", mgmt->symbol, std::to_underlying(mgmt->status));
	}
	return "device driver query failed";
}

/**
 * Inspects a loaded (or failed-to-load) `engine.driver::Driver` for the locked 2x RTX 3090 (`sm_86`, 82 SMs,
 * >= 24 GiB/card, bidirectional NVLink4 P2P) topology. Accepts a fake driver from `engine.driver_double` in tests.
 */
export [[nodiscard]] auto inspect_driver(core::Result<driver::Driver, driver::DeviceError> loaded) -> DriverCheck {
	if (!loaded) {
		auto const is_unavailable = std::holds_alternative<driver::DriverUnavailable>(loaded.error().reason);
		return DriverCheck{
		    .status = CheckStatus::Fail,
		    .presence = is_unavailable ? DriverPresence::Unavailable : DriverPresence::QueryFailed,
		    .peer_topology = PeerTopology::Unavailable,
		    .driver_version = std::nullopt,
		    .cards = {},
		    .summary = describe_device_error(loaded.error()),
		};
	}

	auto const& drv = *loaded;
	auto const cen = driver::census(drv.cuda);
	if (!cen) {
		return DriverCheck{
		    .status = CheckStatus::Fail,
		    .presence = DriverPresence::QueryFailed,
		    .peer_topology = PeerTopology::Unavailable,
		    .driver_version = std::nullopt,
		    .cards = {},
		    .summary = describe_device_error(cen.error()),
		};
	}

	auto const mgmt = driver::ManagementSession::open(drv.management);
	auto summaries = std::vector<CardSummary>{};
	summaries.reserve(cen->cards.size());

	auto constexpr expected_sm = ptx::abi.header.sm;
	auto constexpr expected_sms = core::narrow<int>(model::sm86_sms);
	auto problems = std::vector<std::string>{};

	if (cen->cards.size() != model::cards) {
		problems.push_back(std::format("expected {} GPUs, found {}", model::cards, cen->cards.size()));
	}

	for (auto idx = std::size_t{0}; idx < cen->cards.size(); ++idx) {
		auto const& card = cen->cards.at(idx);
		auto const sm = (card.compute_major * 10) + card.compute_minor;
		if (sm != expected_sm) {
			problems.push_back(std::format("gpu{}: expected sm_{}, found sm_{}", idx, expected_sm, sm));
		}
		if (card.sm_count != expected_sms) {
			problems.push_back(std::format("gpu{}: expected {} SMs, found {}", idx, expected_sms, card.sm_count));
		}
		if (card.memory_bytes < min_usable_vram_bytes) {
			problems.push_back(std::format("gpu{}: usable VRAM {} B < required floor {} B (24 GiB - driver reserve)", idx,
			                               card.memory_bytes, min_usable_vram_bytes));
		}

		auto active_links = std::uint32_t{0};
		auto die_temp = std::optional<std::int32_t>{};
		auto power_limit = std::optional<std::uint32_t>{};
		if (mgmt) {
			if (auto const temp = mgmt->gpu_temperature(card.pci)) {
				die_temp = temp->celsius;
			}
			if (auto const pwr = mgmt->power(card.pci)) {
				power_limit = pwr->limit_milliwatts;
			}
			if (cen->cards.size() == model::cards) {
				auto const peer_pci = cen->cards.at(idx == 0 ? 1 : 0).pci;
				for (auto link = std::uint32_t{0}; link < nvlink_links_per_card; ++link) {
					auto const reading = mgmt->link(card.pci, link);
					if (reading) {
						if (auto const up = core::alternative<driver::LinkUp>(*reading); up && up->remote == peer_pci) {
							++active_links;
						}
					}
				}
			}
		}
		summaries.push_back(CardSummary{
		    .ordinal = card.ordinal,
		    .sm = sm,
		    .sm_count = card.sm_count,
		    .memory_bytes = card.memory_bytes,
		    .active_nvlink_links = active_links,
		    .gpu_die_temp_c = die_temp,
		    .power_limit_mw = power_limit,
		});
	}

	auto peer_state = PeerTopology::Unavailable;
	if (cen->cards.size() == model::cards) {
		auto const c0 = cen->cards.at(0).ordinal;
		auto const c1 = cen->cards.at(1).ordinal;
		auto const p01 = driver::can_access_peer(drv.cuda, c0, c1);
		auto const p10 = driver::can_access_peer(drv.cuda, c1, c0);
		auto const p2p_ok = p01.value_or(false) && p10.value_or(false);
		auto const expected_links = nvlink_links_per_card * core::narrow<std::uint32_t>(model::cards);
		auto const observed_links = summaries.at(0).active_nvlink_links + summaries.at(1).active_nvlink_links;
		if (!p2p_ok) {
			peer_state = PeerTopology::Degraded;
			problems.emplace_back("bidirectional CUDA P2P peer access between GPU0 and GPU1 is unavailable");
		} else if (!mgmt) {
			peer_state = PeerTopology::Degraded;
			problems.push_back(std::format("NVML session failed ({})", describe_device_error(mgmt.error())));
		} else if (observed_links < expected_links) {
			peer_state = PeerTopology::Degraded;
			problems.push_back(std::format("NVLink4 active peer links {}/{} (expected {})", observed_links, expected_links, expected_links));
		} else {
			peer_state = PeerTopology::Nvlink4Ready;
		}
	}

	if (problems.empty()) {
		return DriverCheck{
		    .status = CheckStatus::Pass,
		    .presence = DriverPresence::Available,
		    .peer_topology = peer_state,
		    .driver_version = cen->driver_version,
		    .cards = std::move(summaries),
		    .summary = std::format("OK: 2x sm_{} ({} SMs, 24 GiB class), NVLink4 P2P ready (8/8 peer links, CUDA driver {})", expected_sm,
		                           expected_sms, cen->driver_version),
		};
	}

	auto joined = std::string{};
	for (auto idx = std::size_t{0}; idx < problems.size(); ++idx) {
		if (idx > 0) {
			joined.append("; ");
		}
		joined.append(problems.at(idx));
	}
	return DriverCheck{
	    .status = CheckStatus::Fail,
	    .presence = DriverPresence::Available,
	    .peer_topology = peer_state,
	    .driver_version = cen->driver_version,
	    .cards = std::move(summaries),
	    .summary = std::move(joined),
	};
}

[[nodiscard]] auto run_allocation_probe(hugepage::PageSize size, hugepage::NumaPolicy numa) -> AllocationProbe {
	auto const policy = hugepage::AllocationPolicy{
	    .page_size = size,
	    .numa = numa,
	    .lock = hugepage::MemoryLock::None,
	};
	auto const region = hugepage::Region::allocate(hugepage::page_bytes_for(size), policy);
	if (region) {
		return AllocationProbe::Supported;
	}
	return region.error().failure == hugepage::Failure::Exhausted ? AllocationProbe::Exhausted : AllocationProbe::Refused;
}

[[nodiscard]] auto read_sysfs_count(std::filesystem::path const& path) -> std::optional<std::size_t> {
	auto const mapped = file::Mapping::open(path);
	if (!mapped) {
		return std::nullopt;
	}
	auto const bytes = mapped->bytes();
	if (bytes.size() > max_sysfs_attribute_bytes) {
		return std::nullopt;
	}
	auto text = std::string{};
	text.reserve(bytes.size());
	for (auto const byte : bytes) {
		text.push_back(std::bit_cast<char>(byte));
	}
	auto view = std::string_view{text};
	while (!view.empty() && (view.front() == ' ' || view.front() == '\t' || view.front() == '\r' || view.front() == '\n')) {
		view.remove_prefix(1);
	}
	while (!view.empty() && (view.back() == ' ' || view.back() == '\t' || view.back() == '\r' || view.back() == '\n')) {
		view.remove_suffix(1);
	}
	if (view.empty()) {
		return std::nullopt;
	}
	auto value = std::size_t{0};
	auto const res = std::from_chars(view.data(), std::to_address(view.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(view.end())) {
		return std::nullopt;
	}
	return value;
}

/** Probes `engine.hugepage` allocation policies and optional Linux NUMA node-0 1 GiB hugetlbfs sysfs pool counts. */
export [[nodiscard]] auto probe_hugepages(std::filesystem::path const& node0_sysfs_dir) -> HugepageCheck {
	auto const probe_2m = run_allocation_probe(hugepage::PageSize::Size2MiB, hugepage::NumaPolicy::Any);
	auto const probe_1g = run_allocation_probe(hugepage::PageSize::Size1GiB, hugepage::NumaPolicy::Node0);
	auto const total = read_sysfs_count(node0_sysfs_dir / "nr_hugepages");
	auto const free = read_sysfs_count(node0_sysfs_dir / "free_hugepages");

	if (probe_2m != AllocationProbe::Supported || probe_1g != AllocationProbe::Supported) {
		return HugepageCheck{
		    .status = CheckStatus::Fail,
		    .probe_2mib = probe_2m,
		    .probe_1gib_node0 = probe_1g,
		    .node0_1gib_total = total,
		    .node0_1gib_free = free,
		    .required_1gib_bf16 = min_hugepages_1g_bf16,
		    .required_1gib_fp8 = min_hugepages_1g_fp8,
		    .summary = std::format("hugepage allocation probe failed (2MiB={}, 1GiB-node0={}; required >= {} BF16 / {} FP8)",
		                           alloc_probe_name(probe_2m), alloc_probe_name(probe_1g), min_hugepages_1g_bf16, min_hugepages_1g_fp8),
		};
	}

	if (total) {
		if (*total >= min_hugepages_1g_bf16) {
			return HugepageCheck{
			    .status = CheckStatus::Pass,
			    .probe_2mib = probe_2m,
			    .probe_1gib_node0 = probe_1g,
			    .node0_1gib_total = total,
			    .node0_1gib_free = free,
			    .required_1gib_bf16 = min_hugepages_1g_bf16,
			    .required_1gib_fp8 = min_hugepages_1g_fp8,
			    .summary = std::format("OK: NUMA node 0 has {} x 1 GiB hugepages ({} free; meets BF16 floor {} and FP8 floor {})", *total,
			                           free.value_or(0), min_hugepages_1g_bf16, min_hugepages_1g_fp8),
			};
		}
		if (*total >= min_hugepages_1g_fp8) {
			return HugepageCheck{
			    .status = CheckStatus::Warn,
			    .probe_2mib = probe_2m,
			    .probe_1gib_node0 = probe_1g,
			    .node0_1gib_total = total,
			    .node0_1gib_free = free,
			    .required_1gib_bf16 = min_hugepages_1g_bf16,
			    .required_1gib_fp8 = min_hugepages_1g_fp8,
			    .summary = std::format("WARN: NUMA node 0 has {} x 1 GiB hugepages (meets FP8 floor {}, below BF16 floor {})", *total,
			                           min_hugepages_1g_fp8, min_hugepages_1g_bf16),
			};
		}
		return HugepageCheck{
		    .status = CheckStatus::Fail,
		    .probe_2mib = probe_2m,
		    .probe_1gib_node0 = probe_1g,
		    .node0_1gib_total = total,
		    .node0_1gib_free = free,
		    .required_1gib_bf16 = min_hugepages_1g_bf16,
		    .required_1gib_fp8 = min_hugepages_1g_fp8,
		    .summary = std::format("FAIL: NUMA node 0 has only {} x 1 GiB hugepages (need >= {} FP8 / {} BF16)", *total,
		                           min_hugepages_1g_fp8, min_hugepages_1g_bf16),
		};
	}

	return HugepageCheck{
	    .status = CheckStatus::Warn,
	    .probe_2mib = probe_2m,
	    .probe_1gib_node0 = probe_1g,
	    .node0_1gib_total = std::nullopt,
	    .node0_1gib_free = std::nullopt,
	    .required_1gib_bf16 = min_hugepages_1g_bf16,
	    .required_1gib_fp8 = min_hugepages_1g_fp8,
	    .summary = std::format("WARN: host allocation probes passed (2MiB/1GiB), Linux node0 hugetlbfs sysfs not present (floors: {} BF16 / {} FP8)",
	                           min_hugepages_1g_bf16, min_hugepages_1g_fp8),
	};
}

[[nodiscard]] constexpr auto worst_status(CheckStatus lhs, CheckStatus rhs) -> CheckStatus {
	if (lhs == CheckStatus::Fail || rhs == CheckStatus::Fail) {
		return CheckStatus::Fail;
	}
	if (lhs == CheckStatus::Warn || rhs == CheckStatus::Warn) {
		return CheckStatus::Warn;
	}
	return CheckStatus::Pass;
}

/** Runs all preflight checks with explicit injected dependencies (used by both production CLI and unit tests). */
export [[nodiscard]] auto run_check_with(core::Result<driver::Driver, driver::DeviceError> loaded_driver,
                                         std::filesystem::path const& bar0_root, std::filesystem::path const& node0_hugepages_dir)
    -> CheckReport {
	auto driver_res = inspect_driver(std::move(loaded_driver));
	auto hugepage_res = probe_hugepages(node0_hugepages_dir);
	auto bar0_res = probe_bar0(bar0_root);
	auto const overall = worst_status(worst_status(driver_res.status, hugepage_res.status), bar0_res.status);
	return CheckReport{
	    .overall = overall,
	    .driver_check = std::move(driver_res),
	    .hugepage_check = std::move(hugepage_res),
	    .bar0_check = std::move(bar0_res),
	};
}

/** Runs live host readiness probes using `driver::load()`, Linux NUMA node-0 hugepage sysfs, and `options.bar0_root`. */
export [[nodiscard]] auto run_check(CheckOptions const& options) -> CheckReport {
	return run_check_with(driver::load(), options.bar0_root, std::filesystem::path{default_node0_hugepages_dir});
}

/** Formats a `CheckReport` as an operator-facing human table. */
export [[nodiscard]] auto format_check_text(CheckReport const& report) -> std::string {
	auto out = std::format(
	    "hadal-tune Host Readiness Check — 2x RTX 3090 (sm_86, NVLink4)\n"
	    "==============================================================\n"
	    "Overall Status: {}\n"
	    "\n"
	    "  [{}] GPU Driver & Topology: {}\n"
	    "  [{}] Hugepages (1 GiB):     {}\n"
	    "  [{}] BAR0 GDDR6X Thermal:   {}\n",
	    status_name(report.overall), status_name(report.driver_check.status), report.driver_check.summary,
	    status_name(report.hugepage_check.status), report.hugepage_check.summary, status_name(report.bar0_check.status),
	    report.bar0_check.summary);

	if (!report.driver_check.cards.empty()) {
		out.append("\nDetected GPUs:\n");
		for (auto const& card : report.driver_check.cards) {
			out.append(std::format("  gpu{}: sm_{}, {} SMs, {} B VRAM, {}/{} NVLink4 peer links", card.ordinal, card.sm, card.sm_count,
			                       card.memory_bytes, card.active_nvlink_links, nvlink_links_per_card));
			if (card.gpu_die_temp_c) {
				out.append(std::format(", die={} C", *card.gpu_die_temp_c));
			}
			if (card.power_limit_mw) {
				out.append(std::format(", pl={} W", *card.power_limit_mw / 1000U));
			}
			out.push_back('\n');
		}
	}

	out.append("\nBAR0 GDDR6X Sensors (Micron T_OP=95 C, T_jmax=110 C):\n");
	for (auto const& gpu : report.bar0_check.gpus) {
		if (gpu.outcome) {
			out.append(std::format("  gpu{}: {} C ({}) [{}]\n", gpu.gpu_index, gpu.outcome->celsius, thermal_name(gpu.outcome->state),
			                       gpu.path.string()));
		} else {
			out.append(std::format("  gpu{}: error ({}) [{}]\n", gpu.gpu_index, gpu.outcome.error().detail, gpu.path.string()));
		}
	}
	return out;
}

/** Serializes a `CheckReport` as strict JSON via `engine.json`. */
export [[nodiscard]] auto format_check_json(CheckReport const& report) -> std::string {
	return json::encode([&](auto& sink) {
		json::write_object(sink, [&](auto& root) {
			root.string("overall", status_name(report.overall));
			root.object("driver", [&](auto& drv) {
				drv.string("status", status_name(report.driver_check.status));
				drv.string("presence", presence_name(report.driver_check.presence));
				drv.string("peer_topology", peer_name(report.driver_check.peer_topology));
				if (report.driver_check.driver_version) {
					drv.integer("driver_version", *report.driver_check.driver_version);
				} else {
					drv.null("driver_version");
				}
				drv.string("summary", report.driver_check.summary);
				drv.array("cards", [&](auto& cards) {
					for (auto const& card : report.driver_check.cards) {
						cards.object([&](auto& item) {
							item.integer("ordinal", card.ordinal);
							item.integer("sm", card.sm);
							item.integer("sm_count", card.sm_count);
							item.integer("memory_bytes", card.memory_bytes);
							item.integer("active_nvlink_links", card.active_nvlink_links);
							if (card.gpu_die_temp_c) {
								item.integer("gpu_die_temp_c", *card.gpu_die_temp_c);
							} else {
								item.null("gpu_die_temp_c");
							}
							if (card.power_limit_mw) {
								item.integer("power_limit_mw", *card.power_limit_mw);
							} else {
								item.null("power_limit_mw");
							}
						});
					}
				});
			});
			root.object("hugepages", [&](auto& hp) {
				hp.string("status", status_name(report.hugepage_check.status));
				hp.string("probe_2mib", alloc_probe_name(report.hugepage_check.probe_2mib));
				hp.string("probe_1gib_node0", alloc_probe_name(report.hugepage_check.probe_1gib_node0));
				if (report.hugepage_check.node0_1gib_total) {
					hp.integer("node0_1gib_total", *report.hugepage_check.node0_1gib_total);
				} else {
					hp.null("node0_1gib_total");
				}
				if (report.hugepage_check.node0_1gib_free) {
					hp.integer("node0_1gib_free", *report.hugepage_check.node0_1gib_free);
				} else {
					hp.null("node0_1gib_free");
				}
				hp.integer("required_1gib_bf16", report.hugepage_check.required_1gib_bf16);
				hp.integer("required_1gib_fp8", report.hugepage_check.required_1gib_fp8);
				hp.string("summary", report.hugepage_check.summary);
			});
			root.object("bar0", [&](auto& b0) {
				b0.string("status", status_name(report.bar0_check.status));
				b0.string("root", report.bar0_check.root.string());
				b0.integer("warning_threshold_c", gddr6x_warning_c);
				b0.integer("tjmax_ceiling_c", gddr6x_tjmax_c);
				b0.string("summary", report.bar0_check.summary);
				b0.array("gpus", [&](auto& gpus) {
					for (auto const& gpu : report.bar0_check.gpus) {
						gpus.object([&](auto& item) {
							item.integer("gpu_index", gpu.gpu_index);
							item.string("path", gpu.path.string());
							if (gpu.outcome) {
								item.integer("gddr6x_temp_c", gpu.outcome->celsius);
								item.string("thermal_state", thermal_name(gpu.outcome->state));
								item.null("error");
							} else {
								item.null("gddr6x_temp_c");
								item.null("thermal_state");
								item.string("error", gpu.outcome.error().detail);
							}
						});
					}
				});
			});
		});
	});
}

}
