// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:check;

import std;
import engine.cli;
import engine.core;
import engine.driver;
import engine.hugepage;
import engine.json;
import engine.kv;
import engine.model;
import engine.ptx;
import :bar0;
import :cli;

namespace engine::tune_app {

using driver::nvlink_links_per_card;
constexpr std::string_view node0_hugepages_dir = "/sys/devices/system/node/node0/hugepages";
export inline constexpr std::uint64_t min_usable_vram_bytes = model::card_memory_bytes - model::driver_reserve_bytes;

export enum class DriverPresence : std::uint8_t { Available, Unavailable, QueryFailed };
export enum class PeerTopology : std::uint8_t { Nvlink4Ready, Degraded, Unavailable };

export struct CardSummary {
	int ordinal; int sm; int sm_count; int host_numa; std::uint64_t memory_bytes; std::uint32_t active_nvlink_links;
	std::optional<std::int32_t> gpu_die_temp_c; std::optional<std::uint32_t> power_limit_mw;
};
export struct DriverCheck {
	CheckStatus status; DriverPresence presence; PeerTopology peer_topology;
	std::optional<int> driver_version; std::vector<CardSummary> cards; std::string summary;
};
export struct HugepageCheck {
	CheckStatus status;
	std::optional<std::size_t> node0_1gib_free;
	std::optional<std::size_t> node0_2mib_free;
	std::string summary;
};
export struct CheckReport { CheckStatus overall; DriverCheck driver_check; HugepageCheck hugepage_check; Bar0Report bar0_check; };

constexpr auto status_names = core::EnumMap<CheckStatus, 3>{{{{"pass", CheckStatus::Pass}, {"warn", CheckStatus::Warn}, {"fail", CheckStatus::Fail}}}};
constexpr auto presence_names = core::EnumMap<DriverPresence, 3>{{{
    {"available", DriverPresence::Available}, {"driver_unavailable", DriverPresence::Unavailable}, {"query_failed", DriverPresence::QueryFailed},
}}};
constexpr auto peer_names = core::EnumMap<PeerTopology, 3>{{{
    {"nvlink4_ready", PeerTopology::Nvlink4Ready}, {"degraded", PeerTopology::Degraded}, {"unavailable", PeerTopology::Unavailable},
}}};
constexpr auto thermal_names = core::EnumMap<ThermalState, 3>{{{
    {"normal", ThermalState::Normal}, {"warning", ThermalState::Warning}, {"critical", ThermalState::Critical},
}}};
static_assert(status_names.valid_unique() && presence_names.valid_unique() && peer_names.valid_unique() && thermal_names.valid_unique());

export [[nodiscard]] auto describe_device_error(driver::DeviceError const& error) -> std::string {
	return core::match(
	    error.reason,
	    [](driver::DriverUnavailable const& u) {
		    return std::format("DriverUnavailable: {} {} failed for '{}'", u.library == driver::Library::Cuda ? "CUDA" : "NVML",
		                       u.stage == driver::LoadStage::Open ? "dlopen" : "dlsym", u.name);
	    },
	    [](driver::Failure const& f) { return std::format("CUDA call '{}' returned status {}", f.symbol, std::to_underlying(f.status)); },
	    [](driver::ManagementFailure const& m) { return std::format("NVML call '{}' returned status {}", m.symbol, std::to_underlying(m.status)); },
	    [](driver::ModuleRejected const& m) { return std::format("CUDA JIT status {}: {}", std::to_underlying(m.status), m.log); },
	    [](hugepage::HugepageError const& e) {
		    return std::string{e.failure == hugepage::Failure::Exhausted ? "node 0 needs free 2 MiB hugepages" :
		                                                                 "node 0 hugepage mapping, binding or locking refused"};
	    },
	    [](auto const&) { return std::string{"device driver query failed"}; });
}

/** Inspects a loaded (or failed) `driver::Driver` for 2x RTX 3090 (`sm_86`, 82 SMs, >= 24 GiB, NVLink4 P2P). */
export [[nodiscard]] auto inspect_driver(core::Result<driver::Driver, driver::DeviceError> const& loaded) -> DriverCheck {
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
	if (cen->driver_version < driver::required_cuda_driver_version) {
		problems.push_back(std::format("CUDA driver {} below {}", cen->driver_version, driver::required_cuda_driver_version));
	}
	if (cen->cards.size() != model::cards) { problems.push_back(std::format("expected {} GPUs, found {}", model::cards, cen->cards.size())); }

	for (auto idx = std::size_t{0}; idx < cen->cards.size(); ++idx) {
		auto const& card = cen->cards.at(idx);
		auto const sm = (card.compute_major * 10) + card.compute_minor;
		if (card.host_numa != 0) { problems.push_back(std::format("gpu{}: expected NUMA node 0, found {}", idx, card.host_numa)); }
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
		summaries.push_back({.ordinal = card.ordinal, .sm = sm, .sm_count = card.sm_count, .host_numa = card.host_numa, .memory_bytes = card.memory_bytes,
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
	                   ? std::format("OK: 2x sm_{} on NUMA node 0 ({} SMs, 24 GiB class), NVLink4 P2P ready (CUDA driver {})", expected_sm,
	                                 expected_sms, cen->driver_version)
	                   : std::string{};
	for (auto i = std::size_t{0}; i < problems.size(); ++i) {
		if (i > 0) { summary.append("; "); }
		summary.append(problems.at(i));
	}
	return {.status = problems.empty() ? CheckStatus::Pass : CheckStatus::Fail, .presence = DriverPresence::Available,
	        .peer_topology = peer_state, .driver_version = cen->driver_version, .cards = std::move(summaries), .summary = std::move(summary)};
}

// DMA must finish before either allocation can be released. A watchdog can stop the standalone probe process.
template<class D, class S>
[[nodiscard]] auto drain_probe(driver::Transfer<D, S> transfer) -> core::Result<driver::Delivered<D, S>, driver::DeviceError> {
	std::ignore = transfer.wait_until(std::chrono::steady_clock::time_point::max());
	if (auto result = transfer.try_finish()) {
		if (!result->copied) { return std::unexpected(result->copied.error()); }
		return std::move(*result);
	}
	// The probe owns a fresh transfer and never abandons an outstanding copy.
	core::invariant(false);
	std::unreachable();
}

constexpr auto probe_words = hugepage::page_bytes / sizeof(std::uint32_t);

/** Poison the receiver and readback separately so stale allocations and skipped copies cannot pass. */
[[nodiscard]] auto verify_direction(driver::Context const& from, driver::Context const& to, hugepage::AllocationPolicy policy)
    -> core::Result<std::optional<std::size_t>, driver::DeviceError> {
	auto tx = from.create_stream();
	if (!tx) { return std::unexpected(tx.error()); }
	auto rx = to.create_stream();
	if (!rx) { return std::unexpected(rx.error()); }
	auto source = from.allocate<std::uint32_t, probe_words>();
	if (!source) { return std::unexpected(source.error()); }
	auto target = to.allocate<std::uint32_t, probe_words>();
	if (!target) { return std::unexpected(target.error()); }
	auto host = from.allocate_mapped<std::uint32_t, probe_words>(policy);
	if (!host) { return std::unexpected(host.error()); }
	// The two directions use disjoint position tags, including the high bits of the offset.
	auto const word = [base = core::narrow<std::uint32_t>(from.ordinal()) * core::narrow<std::uint32_t>(probe_words)](std::size_t i) {
		return (base + core::narrow<std::uint32_t>(i) + 1U) * 0x9e3779b9U;
	};
	for (auto i = 0UZ; i < probe_words; ++i) { host->host()[i] = word(i); }
	auto sent = drain_probe(from.upload(*tx, std::move(*source), std::move(*host), 0));
	if (!sent) { return std::unexpected(sent.error()); }
	std::ranges::fill(sent->source.host(), 0U);
	auto cleared = drain_probe(to.upload(*rx, std::move(*target), std::move(sent->source), 0));
	if (!cleared) { return std::unexpected(cleared.error()); }
	auto copied = drain_probe(to.copy_from_peer(*rx, std::move(cleared->destination), from, std::move(sent->destination)));
	if (!copied) { return std::unexpected(copied.error()); }
	std::ranges::fill(cleared->source.host(), 0xffffffffU);
	auto back = drain_probe(to.download(*rx, std::move(cleared->source), std::move(copied->destination)));
	if (!back) { return std::unexpected(back.error()); }
	auto const values = back->destination.host();
	for (auto i = 0UZ; i < probe_words; ++i) {
		if (values[i] != word(i)) { return i; }
	}
	return std::nullopt;
}

export struct PeerReport { CheckStatus status; std::string summary; };

export template<class Verify>
    requires std::invocable<Verify&, driver::Context const&, driver::Context const&, hugepage::AllocationPolicy>
[[nodiscard]] auto probe_peer_with(core::Result<driver::Driver, driver::DeviceError> const& loaded,
                                  hugepage::AllocationPolicy policy, Verify verify) -> PeerReport {
	auto const topology = inspect_driver(loaded);
	auto const failed = [](std::string detail) { return PeerReport{.status = CheckStatus::Fail, .summary = std::move(detail)}; };
	if (!loaded || topology.status != CheckStatus::Pass) { return failed(topology.summary); }
	auto a = driver::Context::retain(loaded->cuda, topology.cards[0].ordinal);
	if (!a) { return failed(describe_device_error(a.error())); }
	auto b = driver::Context::retain(loaded->cuda, topology.cards[1].ordinal);
	if (!b) { return failed(describe_device_error(b.error())); }
	if (auto r = a->enable_peer_access(*b); !r) { return failed(describe_device_error(r.error())); }
	if (auto r = b->enable_peer_access(*a); !r) { return failed(describe_device_error(r.error())); }
	for (auto const [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
		auto const result = src == 0 ? verify_direction(*a, *b, policy) : verify_direction(*b, *a, policy);
		if (!result) { return failed(std::format("GPU {} -> {} failed: {}", src, dst, describe_device_error(result.error()))); }
		if (*result) { return failed(std::format("GPU {} -> {} mismatch at word {}", src, dst, **result)); }
	}
	auto result = verify(*a, *b, policy);
	result.summary = std::format("{}\nVerified {} bytes per direction via CUDA peer copies\n{}", topology.summary, hugepage::page_bytes,
	                             result.summary);
	return result;
}

[[nodiscard]] auto free_pages(std::filesystem::path const& root, std::size_t page_bytes) -> std::optional<std::size_t> {
	auto const path = root / std::format("hugepages-{}kB", page_bytes / 1024) / "free_hugepages";
	auto const loaded = cli::read_small_text_file(path, max_sysfs_attribute_bytes);
	return loaded ? cli::parse_uint<std::size_t>(core::trim_ascii(*loaded)) : std::nullopt;
}

export [[nodiscard]] auto probe_hugepages(std::filesystem::path const& root) -> HugepageCheck {
	auto const large = free_pages(root, hugepage::page_bytes_1gib);
	auto const small = free_pages(root, hugepage::page_bytes);
	auto const ready = large && small && *large >= kv::host_snapshot_pages_1g && *small >= kv::host_aux_pages_2m;
	auto const display = [](auto count) { return count ? std::to_string(*count) : std::string{"unavailable"}; };
	return {.status = ready ? CheckStatus::Pass : CheckStatus::Fail, .node0_1gib_free = large, .node0_2mib_free = small,
	        .summary = std::format("{} NUMA node 0 free/required pages (1 GiB {}/{}, 2 MiB {}/{})", ready ? "OK" : "FAIL",
	                               display(large), kv::host_snapshot_pages_1g, display(small), kv::host_aux_pages_2m)};
}

export [[nodiscard]] auto probe_host() -> std::pair<DriverCheck, HugepageCheck> {
	return {inspect_driver(driver::load()), probe_hugepages(node0_hugepages_dir)};
}

export [[nodiscard]] auto check_report(DriverCheck d, HugepageCheck h, Bar0Report b) -> CheckReport {
	return {.overall = std::max({d.status, h.status, b.status}), .driver_check = std::move(d),
	        .hugepage_check = std::move(h), .bar0_check = std::move(b)};
}

export [[nodiscard]] auto run_check(CheckOptions const& options) -> CheckReport {
	auto [d, h] = probe_host();
	return check_report(std::move(d), std::move(h), probe_bar0(options.bar0_root));
}

export [[nodiscard]] auto format_check_text(CheckReport const& r) -> std::string {
	auto out = std::format(
	    "hadal-tune Host Readiness Check — 2x RTX 3090 (sm_86, NVLink4)\n"
	    "==============================================================\n"
	    "Overall Status: {}\n\n"
	    "  [{}] GPU Driver & Topology: {}\n  [{}] Free hugepages:        {}\n  [{}] BAR0 GDDR6X Thermal:   {}\n",
	    status_names.name(r.overall), status_names.name(r.driver_check.status), r.driver_check.summary,
	    status_names.name(r.hugepage_check.status), r.hugepage_check.summary, status_names.name(r.bar0_check.status), r.bar0_check.summary);
	if (!r.driver_check.cards.empty()) {
		out.append("\nDetected GPUs:\n");
		for (auto const& c : r.driver_check.cards) {
			out.append(std::format("  gpu{}: sm_{}, {} SMs, node {}, {} B VRAM, {}/{} NVLink4 peer links", c.ordinal, c.sm, c.sm_count, c.host_numa,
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
							o.integer("host_numa", c.host_numa); o.integer("memory_bytes", c.memory_bytes); o.integer("active_nvlink_links", c.active_nvlink_links);
							opt_int(o, "gpu_die_temp_c", c.gpu_die_temp_c); opt_int(o, "power_limit_mw", c.power_limit_mw);
						});
					}
				});
			});
			root.object("hugepages", [&](auto& h) {
				h.string("status", status_names.name(r.hugepage_check.status));
				opt_int(h, "node0_1gib_free", r.hugepage_check.node0_1gib_free);
				opt_int(h, "node0_2mib_free", r.hugepage_check.node0_2mib_free);
				h.integer("required_1gib", kv::host_snapshot_pages_1g);
				h.integer("required_2mib", kv::host_aux_pages_2m);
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
