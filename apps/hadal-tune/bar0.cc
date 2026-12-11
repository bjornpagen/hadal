// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:bar0;

import std;
import engine.cli;
import engine.core;
import engine.file;
import engine.model;
import :cli;

namespace engine::tune_app {

// @limitKind published; Micron MT61K256M32JE GDDR6X (T_OP <= 95 C, T_jmax = 110 C), GA102 UQ7.5 [0, 127] C, Linux sysfs PAGE_SIZE = 4096
export inline constexpr std::int32_t gddr6x_warning_c = 95;
export inline constexpr std::int32_t gddr6x_tjmax_c = 110;
export inline constexpr std::int32_t gddr6x_sensor_min_c = 0;
export inline constexpr std::int32_t gddr6x_sensor_max_c = 127;
export inline constexpr std::size_t max_sysfs_attribute_bytes = 4096;
static_assert(gddr6x_sensor_min_c < gddr6x_warning_c && gddr6x_warning_c < gddr6x_tjmax_c && gddr6x_tjmax_c <= gddr6x_sensor_max_c);

export enum class ThermalState : std::uint8_t { Normal, Warning, Critical };
export enum class CheckStatus : std::uint8_t { Pass, Warn, Fail };

export struct Bar0Reading {
	std::int32_t celsius;
	ThermalState state;
	[[nodiscard]] constexpr auto operator==(Bar0Reading const&) const -> bool = default;
};

export struct Bar0GpuProbe {
	std::size_t gpu_index;
	std::filesystem::path path;
	core::Result<Bar0Reading, Error> outcome;
};

export struct Bar0Report {
	CheckStatus status;
	std::filesystem::path root;
	std::array<Bar0GpuProbe, model::cards> gpus;
	std::string summary;
};

export [[nodiscard]] constexpr auto classify_gddr6x_temp(std::int32_t celsius) -> ThermalState {
	if (celsius >= gddr6x_tjmax_c) { return ThermalState::Critical; }
	return celsius >= gddr6x_warning_c ? ThermalState::Warning : ThermalState::Normal;
}

/** Pure parser for one `gddr6x_temp_c` sysfs text payload. */
export [[nodiscard]] auto parse_bar0_temp_c(std::string_view text) -> core::Result<Bar0Reading, Error> {
	auto const trimmed = core::trim_ascii(text);
	if (trimmed.empty()) { return fail(Failure::Bar0Malformed, "empty BAR0 temperature payload"); }
	auto const value = cli::parse_int<std::int32_t>(trimmed);
	if (!value) { return fail(Failure::Bar0Malformed, std::format("malformed BAR0 temperature '{}'", trimmed)); }
	if (*value < gddr6x_sensor_min_c || *value > gddr6x_sensor_max_c) {
		return fail(Failure::Bar0OutOfRange, std::format("BAR0 temperature {} C outside GA102 UQ7.5 sensor range [{}, {}] C",
		                                                 *value, gddr6x_sensor_min_c, gddr6x_sensor_max_c));
	}
	return Bar0Reading{.celsius = *value, .state = classify_gddr6x_temp(*value)};
}

/** Reads one BAR0 `gddr6x_temp_c` sysfs attribute via `open`/`read`/`close` (sysfs rejects `mmap` with `ENODEV`). */
export [[nodiscard]] auto read_bar0_temp_file(std::filesystem::path const& path) -> core::Result<Bar0Reading, Error> {
	// Call `file::read_small_file` directly rather than `cli::read_small_text_file` to preserve typed `Bar0NotFound`/`Bar0ReadTransient`.
	auto const loaded = file::read_small_file(path, max_sysfs_attribute_bytes);
	if (!loaded) {
		auto const err = loaded.error();
		auto const kind = err.failure == file::Failure::NotFound ? Failure::Bar0NotFound
		                  : err.retry() == core::Retry::Transient ? Failure::Bar0ReadTransient
		                                                          : Failure::Bar0ReadFailed;
		return fail(kind, std::format("'{}': {}", path.string(), file::describe(err)));
	}
	return parse_bar0_temp_c(*loaded);
}

/** Probes `/sys/class/hadal_bar0/gpu0/gddr6x_temp_c` and `gpu1/gddr6x_temp_c` (or an overridden root). */
export [[nodiscard]] auto probe_bar0(std::filesystem::path const& root) -> Bar0Report {
	auto const p0 = root / "gpu0" / "gddr6x_temp_c";
	auto const p1 = root / "gpu1" / "gddr6x_temp_c";
	auto probes = std::array<Bar0GpuProbe, model::cards>{{
	    {.gpu_index = 0, .path = p0, .outcome = read_bar0_temp_file(p0)},
	    {.gpu_index = 1, .path = p1, .outcome = read_bar0_temp_file(p1)},
	}};
	auto overall = CheckStatus::Pass;
	auto peak_c = std::optional<std::int32_t>{};
	auto failed = std::size_t{0};
	auto critical = std::size_t{0};
	auto warning = std::size_t{0};
	for (auto const& probe : probes) {
		if (!probe.outcome) { overall = CheckStatus::Fail; ++failed; continue; }
		auto const r = *probe.outcome;
		peak_c = peak_c ? std::max(*peak_c, r.celsius) : r.celsius;
		if (r.state == ThermalState::Critical) { ++critical; overall = CheckStatus::Fail; }
		else if (r.state == ThermalState::Warning) { ++warning; if (overall == CheckStatus::Pass) { overall = CheckStatus::Warn; } }
	}
	auto summary = failed > 0 ? std::format("{}/{} BAR0 GDDR6X sensors unavailable or invalid under '{}' (load hadal_bar0.ko on bare-metal Linux)",
	                                        failed, model::cards, root.string())
	               : critical > 0 ? std::format("FAIL-CLOSED: peak GDDR6X junction {} C reached Micron T_jmax ({} C) on {} card(s)",
	                                            peak_c.value_or(0), gddr6x_tjmax_c, critical)
	               : warning > 0 ? std::format("WARNING: peak GDDR6X junction {} C at/above Micron T_OP ({} C, T_jmax={} C) on {} card(s)",
	                                           peak_c.value_or(0), gddr6x_warning_c, gddr6x_tjmax_c, warning)
	                             : std::format("OK: peak GDDR6X junction {} C (< {} C T_OP warning, < {} C T_jmax)",
	                                           peak_c.value_or(0), gddr6x_warning_c, gddr6x_tjmax_c);
	return {.status = overall, .root = root, .gpus = std::move(probes), .summary = std::move(summary)};
}

}
