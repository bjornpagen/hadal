// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:check;

import std;
import engine.cli;
import engine.core;
import engine.driver;
import engine.hugepage;
import engine.json;
import engine.model;
import engine.ptx;
import :bar0;
import :budget;
import :cli;

namespace engine::tune_app {

// @limitKind published; GA102 NVLink4 (4 links/card) and Linux NUMA node0 1 GiB hugetlbfs sysfs path
export inline constexpr std::uint32_t nvlink_links_per_card = 4;
export inline constexpr std::string_view default_node0_hugepages_dir = "/sys/devices/system/node/node0/hugepages/hugepages-1048576kB";
// @limitKind derived; model::card_memory_bytes - model::driver_reserve_bytes (24 GiB - 360 MiB)
export inline constexpr std::uint64_t min_usable_vram_bytes = model::card_memory_bytes - model::driver_reserve_bytes;

export enum class DriverPresence : std::uint8_t { Available, Unavailable, QueryFailed };
export enum class PeerTopology : std::uint8_t { Nvlink4Ready, Degraded, Unavailable };
export enum class AllocationProbe : std::uint8_t { Supported, Exhausted, Refused };

export struct CardSummary {
	int ordinal; int sm; int sm_count; std::uint64_t memory_bytes; std::uint32_t active_nvlink_links;
	std::optional<std::int32_t> gpu_die_temp_c; std::optional<std::uint32_t> power_limit_mw;
};
export struct DriverCheck {
	CheckStatus status; DriverPresence presence; PeerTopology peer_topology;
	std::optional<int> driver_version; std::vector<CardSummary> cards; std::string summary;
};
export struct HugepageCheck {
	CheckStatus status; AllocationProbe probe_2mib; AllocationProbe probe_1gib_node0;
	std::optional<std::size_t> node0_1gib_total; std::optional<std::size_t> node0_1gib_free;
	std::size_t required_1gib_bf16; std::size_t required_1gib_fp8; std::string summary;
};
export struct CheckReport { CheckStatus overall; DriverCheck driver_check; HugepageCheck hugepage_check; Bar0Report bar0_check; };

constexpr auto status_names = core::EnumMap<CheckStatus, 3>{{{{"pass", CheckStatus::Pass}, {"warn", CheckStatus::Warn}, {"fail", CheckStatus::Fail}}}};
constexpr auto presence_names = core::EnumMap<DriverPresence, 3>{{{
    {"available", DriverPresence::Available}, {"driver_unavailable", DriverPresence::Unavailable}, {"query_failed", DriverPresence::QueryFailed},
}}};
constexpr auto peer_names = core::EnumMap<PeerTopology, 3>{{{
    {"nvlink4_ready", PeerTopology::Nvlink4Ready}, {"degraded", PeerTopology::Degraded}, {"unavailable", PeerTopology::Unavailable},
}}};
constexpr auto alloc_probe_names = core::EnumMap<AllocationProbe, 3>{{{
    {"supported", AllocationProbe::Supported}, {"exhausted", AllocationProbe::Exhausted}, {"refused", AllocationProbe::Refused},
}}};
constexpr auto thermal_names = core::EnumMap<ThermalState, 3>{{{
    {"normal", ThermalState::Normal}, {"warning", ThermalState::Warning}, {"critical", ThermalState::Critical},
}}};
static_assert(status_names.valid_unique() && presence_names.valid_unique() && peer_names.valid_unique() && alloc_probe_names.valid_unique() &&
              thermal_names.valid_unique());

[[nodiscard]] auto describe_device_error(driver::DeviceError const& error) -> std::string {
	return core::match(
	    error.reason,
	    [](driver::DriverUnavailable const& u) {
		    return std::format("DriverUnavailable: {} {} failed for '{}'", u.library == driver::Library::Cuda ? "CUDA" : "NVML",
		                       u.stage == driver::LoadStage::Open ? "dlopen" : "dlsym", u.name);
	    },
	    [](driver::Failure const& f) { return std::format("CUDA call '{}' returned status {}", f.symbol, std::to_underlying(f.status)); },
	    [](driver::ManagementFailure const& m) { return std::format("NVML call '{}' returned status {}", m.symbol, std::to_underlying(m.status)); },
	    [](auto const&) { return std::string{"device driver query failed"}; });
}

/** Inspects a loaded (or failed) `driver::Driver` for 2x RTX 3090 (`sm_86`, 82 SMs, >= 24 GiB, NVLink4 P2P). */
export [[nodiscard]] auto inspect_driver(core::Result<driver::Driver, driver::DeviceError> loaded) -> DriverCheck {
	auto const fail_driver = [](DriverPresence p, std::string msg) -> DriverCheck {
		return {.status = CheckStatus::Fail, .presence = p, .peer_topology = PeerTopology::Unavailable,
		        .driver_version = std::nullopt, .cards = {}, .summary = std::move(msg)};
	};
	if (!loaded) {
		auto const p = std::holds_alternative<driver::DriverUnavailable>(loaded.error().reason) ? DriverPresence::Unavailable : DriverPresence::QueryFailed;
		return fail_driver(p, describe_device_error(loaded.error()));
	}
	auto const& drv = *loaded;
	auto const cen = driver::census(drv.cuda);
	if (!cen) { return fail_driver(DriverPresence::QueryFailed, describe_device_error(cen.error())); }

	auto const mgmt = driver::ManagementSession::open(drv.management);
	auto summaries = std::vector<CardSummary>{};
	summaries.reserve(cen->cards.size());
	auto constexpr expected_sm = ptx::abi.header.sm;
	auto constexpr expected_sms = core::narrow<int>(model::sm86_sms);
	auto problems = std::vector<std::string>{};
	if (cen->cards.size() != model::cards) { problems.push_back(std::format("expected {} GPUs, found {}", model::cards, cen->cards.size())); }

	for (auto idx = std::size_t{0}; idx < cen->cards.size(); ++idx) {
		auto const& card = cen->cards.at(idx);
		auto const sm = (card.compute_major * 10) + card.compute_minor;
		if (sm != expected_sm) { problems.push_back(std::format("gpu{}: expected sm_{}, found sm_{}", idx, expected_sm, sm)); }
		if (card.sm_count != expected_sms) { problems.push_back(std::format("gpu{}: expected {} SMs, found {}", idx, expected_sms, card.sm_count)); }
		if (card.memory_bytes < min_usable_vram_bytes) {
			problems.push_back(std::format("gpu{}: usable VRAM {} B < required floor {} B (24 GiB - driver reserve)", idx,
			                               card.memory_bytes, min_usable_vram_bytes));
		}
		auto active_links = std::uint32_t{0};
		auto die_temp = std::optional<std::int32_t>{};
		auto power_limit = std::optional<std::uint32_t>{};
		if (mgmt) {
			if (auto const t = mgmt->gpu_temperature(card.pci)) { die_temp = t->celsius; }
			if (auto const p = mgmt->power(card.pci)) { power_limit = p->limit_milliwatts; }
			if (cen->cards.size() == model::cards) {
				auto const peer_pci = cen->cards.at(idx == 0 ? 1 : 0).pci;
				for (auto link = std::uint32_t{0}; link < nvlink_links_per_card; ++link) {
					if (auto const r = mgmt->link(card.pci, link)) {
						if (auto const up = core::alternative<driver::LinkUp>(*r); up && up->remote == peer_pci) { ++active_links; }
					}
				}
			}
		}
		summaries.push_back({.ordinal = card.ordinal, .sm = sm, .sm_count = card.sm_count, .memory_bytes = card.memory_bytes,
		                     .active_nvlink_links = active_links, .gpu_die_temp_c = die_temp, .power_limit_mw = power_limit});
	}

	auto peer_state = PeerTopology::Unavailable;
	if (cen->cards.size() == model::cards) {
		auto const c0 = cen->cards.at(0).ordinal;
		auto const c1 = cen->cards.at(1).ordinal;
		auto const p2p_ok = driver::can_access_peer(drv.cuda, c0, c1).value_or(false) &&
		                    driver::can_access_peer(drv.cuda, c1, c0).value_or(false);
		auto const expected_links = nvlink_links_per_card * core::narrow<std::uint32_t>(model::cards);
		auto const observed_links = summaries.at(0).active_nvlink_links + summaries.at(1).active_nvlink_links;
		if (!p2p_ok) { peer_state = PeerTopology::Degraded; problems.emplace_back("bidirectional CUDA P2P peer access between GPU0 and GPU1 is unavailable"); }
		else if (!mgmt) { peer_state = PeerTopology::Degraded; problems.push_back(std::format("NVML session failed ({})", describe_device_error(mgmt.error()))); }
		else if (observed_links < expected_links) {
			peer_state = PeerTopology::Degraded;
			problems.push_back(std::format("NVLink4 active peer links {}/{} (expected {})", observed_links, expected_links, expected_links));
		} else { peer_state = PeerTopology::Nvlink4Ready; }
	}

	auto summary = problems.empty()
	                   ? std::format("OK: 2x sm_{} ({} SMs, 24 GiB class), NVLink4 P2P ready (8/8 peer links, CUDA driver {})", expected_sm,
	                                 expected_sms, cen->driver_version)
	                   : std::string{};
	for (auto i = std::size_t{0}; i < problems.size(); ++i) {
		if (i > 0) { summary.append("; "); }
		summary.append(problems.at(i));
	}
	return {.status = problems.empty() ? CheckStatus::Pass : CheckStatus::Fail, .presence = DriverPresence::Available,
	        .peer_topology = peer_state, .driver_version = cen->driver_version, .cards = std::move(summaries), .summary = std::move(summary)};
}

[[nodiscard]] auto run_allocation_probe(hugepage::PageSize size, hugepage::NumaPolicy numa) -> AllocationProbe {
	auto const region = hugepage::Region::allocate(hugepage::page_bytes_for(size), {.page_size = size, .numa = numa, .lock = hugepage::MemoryLock::None});
	if (region) { return AllocationProbe::Supported; }
	return region.error().failure == hugepage::Failure::Exhausted ? AllocationProbe::Exhausted : AllocationProbe::Refused;
}

[[nodiscard]] auto read_sysfs_count(std::filesystem::path const& path) -> std::optional<std::size_t> {
	auto const loaded = cli::read_small_text_file(path, max_sysfs_attribute_bytes);
	return loaded ? cli::parse_uint<std::size_t>(core::trim_ascii(*loaded)) : std::nullopt;
}

/** Probes `engine.hugepage` allocation policies and Linux NUMA node-0 1 GiB hugetlbfs sysfs pool counts. */
export [[nodiscard]] auto probe_hugepages(std::filesystem::path const& node0_sysfs_dir) -> HugepageCheck {
	auto const p2m = run_allocation_probe(hugepage::PageSize::Size2MiB, hugepage::NumaPolicy::Any);
	auto const p1g = run_allocation_probe(hugepage::PageSize::Size1GiB, hugepage::NumaPolicy::Node0);
	auto const total = read_sysfs_count(node0_sysfs_dir / "nr_hugepages");
	auto const free_hp = read_sysfs_count(node0_sysfs_dir / "free_hugepages");
	auto status = CheckStatus::Warn;
	auto summary = std::string{};
	if (p2m != AllocationProbe::Supported || p1g != AllocationProbe::Supported) {
		status = CheckStatus::Fail;
		summary = std::format("hugepage allocation probe failed (2MiB={}, 1GiB-node0={}; required >= {} BF16 / {} FP8)",
		                      alloc_probe_names.name(p2m), alloc_probe_names.name(p1g), min_hugepages_1g_bf16, min_hugepages_1g_fp8);
	} else if (!total) {
		summary = std::format("WARN: host allocation probes passed (2MiB/1GiB), Linux node0 hugetlbfs sysfs not present (floors: {} BF16 / {} FP8)",
		                      min_hugepages_1g_bf16, min_hugepages_1g_fp8);
	} else if (*total >= min_hugepages_1g_bf16) {
		status = CheckStatus::Pass;
		summary = std::format("OK: NUMA node 0 has {} x 1 GiB hugepages ({} free; meets BF16 floor {} and FP8 floor {})", *total,
		                      free_hp.value_or(0), min_hugepages_1g_bf16, min_hugepages_1g_fp8);
	} else if (*total >= min_hugepages_1g_fp8) {
		summary = std::format("WARN: NUMA node 0 has {} x 1 GiB hugepages (meets FP8 floor {}, below BF16 floor {})", *total,
		                      min_hugepages_1g_fp8, min_hugepages_1g_bf16);
	} else {
		status = CheckStatus::Fail;
		summary = std::format("FAIL: NUMA node 0 has only {} x 1 GiB hugepages (need >= {} FP8 / {} BF16)", *total,
		                      min_hugepages_1g_fp8, min_hugepages_1g_bf16);
	}
	return {.status = status, .probe_2mib = p2m, .probe_1gib_node0 = p1g, .node0_1gib_total = total, .node0_1gib_free = free_hp,
	        .required_1gib_bf16 = min_hugepages_1g_bf16, .required_1gib_fp8 = min_hugepages_1g_fp8, .summary = std::move(summary)};
}

[[nodiscard]] constexpr auto worst_status(CheckStatus a, CheckStatus b) -> CheckStatus {
	return static_cast<CheckStatus>(std::max(std::to_underlying(a), std::to_underlying(b)));
}

export [[nodiscard]] auto run_check_with(core::Result<driver::Driver, driver::DeviceError> loaded_driver,
                                         std::filesystem::path const& bar0_root, std::filesystem::path const& node0_hugepages_dir) -> CheckReport {
	auto d = inspect_driver(std::move(loaded_driver));
	auto h = probe_hugepages(node0_hugepages_dir);
	auto b = probe_bar0(bar0_root);
	auto const overall = worst_status(worst_status(d.status, h.status), b.status);
	return {.overall = overall, .driver_check = std::move(d), .hugepage_check = std::move(h), .bar0_check = std::move(b)};
}

export [[nodiscard]] auto run_check(CheckOptions const& options) -> CheckReport {
	return run_check_with(driver::load(), options.bar0_root, std::filesystem::path{default_node0_hugepages_dir});
}

export [[nodiscard]] auto format_check_text(CheckReport const& r) -> std::string {
	auto out = std::format(
	    "hadal-tune Host Readiness Check — 2x RTX 3090 (sm_86, NVLink4)\n"
	    "==============================================================\n"
	    "Overall Status: {}\n\n"
	    "  [{}] GPU Driver & Topology: {}\n  [{}] Hugepages (1 GiB):     {}\n  [{}] BAR0 GDDR6X Thermal:   {}\n",
	    status_names.name(r.overall), status_names.name(r.driver_check.status), r.driver_check.summary,
	    status_names.name(r.hugepage_check.status), r.hugepage_check.summary, status_names.name(r.bar0_check.status), r.bar0_check.summary);
	if (!r.driver_check.cards.empty()) {
		out.append("\nDetected GPUs:\n");
		for (auto const& c : r.driver_check.cards) {
			out.append(std::format("  gpu{}: sm_{}, {} SMs, {} B VRAM, {}/{} NVLink4 peer links", c.ordinal, c.sm, c.sm_count,
			                       c.memory_bytes, c.active_nvlink_links, nvlink_links_per_card));
			if (c.gpu_die_temp_c) { out.append(std::format(", die={} C", *c.gpu_die_temp_c)); }
			if (c.power_limit_mw) { out.append(std::format(", pl={} W", *c.power_limit_mw / 1000U)); }
			out.push_back('\n');
		}
	}
	out.append("\nBAR0 GDDR6X Sensors (Micron T_OP=95 C, T_jmax=110 C):\n");
	for (auto const& g : r.bar0_check.gpus) {
		out.append(g.outcome ? std::format("  gpu{}: {} C ({}) [{}]\n", g.gpu_index, g.outcome->celsius, thermal_names.name(g.outcome->state), g.path.string())
		                     : std::format("  gpu{}: error ({}) [{}]\n", g.gpu_index, g.outcome.error().detail, g.path.string()));
	}
	return out;
}

export [[nodiscard]] auto format_check_json(CheckReport const& r) -> std::string {
	auto const opt_int = [](auto& obj, std::string_view key, auto const& val) {
		if (val) { obj.integer(key, *val); } else { obj.null(key); }
	};
	return json::encode([&](auto& sink) {
		json::write_object(sink, [&](auto& root) {
			root.string("overall", status_names.name(r.overall));
			root.object("driver", [&](auto& d) {
				d.string("status", status_names.name(r.driver_check.status)); d.string("presence", presence_names.name(r.driver_check.presence));
				d.string("peer_topology", peer_names.name(r.driver_check.peer_topology)); opt_int(d, "driver_version", r.driver_check.driver_version);
				d.string("summary", r.driver_check.summary);
				d.array("cards", [&](auto& cards) {
					for (auto const& c : r.driver_check.cards) {
						cards.object([&](auto& o) {
							o.integer("ordinal", c.ordinal); o.integer("sm", c.sm); o.integer("sm_count", c.sm_count);
							o.integer("memory_bytes", c.memory_bytes); o.integer("active_nvlink_links", c.active_nvlink_links);
							opt_int(o, "gpu_die_temp_c", c.gpu_die_temp_c); opt_int(o, "power_limit_mw", c.power_limit_mw);
						});
					}
				});
			});
			root.object("hugepages", [&](auto& h) {
				h.string("status", status_names.name(r.hugepage_check.status));
				h.string("probe_2mib", alloc_probe_names.name(r.hugepage_check.probe_2mib));
				h.string("probe_1gib_node0", alloc_probe_names.name(r.hugepage_check.probe_1gib_node0));
				opt_int(h, "node0_1gib_total", r.hugepage_check.node0_1gib_total); opt_int(h, "node0_1gib_free", r.hugepage_check.node0_1gib_free);
				h.integer("required_1gib_bf16", r.hugepage_check.required_1gib_bf16); h.integer("required_1gib_fp8", r.hugepage_check.required_1gib_fp8);
				h.string("summary", r.hugepage_check.summary);
			});
			root.object("bar0", [&](auto& b) {
				b.string("status", status_names.name(r.bar0_check.status)); b.string("root", r.bar0_check.root.string());
				b.integer("warning_threshold_c", gddr6x_warning_c); b.integer("tjmax_ceiling_c", gddr6x_tjmax_c);
				b.string("summary", r.bar0_check.summary);
				b.array("gpus", [&](auto& gpus) {
					for (auto const& g : r.bar0_check.gpus) {
						gpus.object([&](auto& o) {
							o.integer("gpu_index", g.gpu_index); o.string("path", g.path.string());
							if (g.outcome) {
								o.integer("gddr6x_temp_c", g.outcome->celsius); o.string("thermal_state", thermal_names.name(g.outcome->state)); o.null("error");
							} else {
								o.null("gddr6x_temp_c"); o.null("thermal_state"); o.string("error", g.outcome.error().detail);
							}
						});
					}
				});
			});
		});
	});
}

}
