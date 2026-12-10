// SPDX-License-Identifier: AGPL-3.0-only
export module engine.tune_app:bar0;

import std;
import engine.core;
import engine.file;
import engine.model;
import :error;

namespace engine::tune_app {

/**
 * Micron MT61K256M32JE GDDR6X maximum recommended operating junction temperature (`T_OP <= 95 C`).
 * @limitKind published
 * @owner apps/hadal-tune/bar0.cc
 * @unit degC
 * @scope GDDR6X thermal warning threshold
 * @source Micron MT61K256M32JE GDDR6X datasheet (`T_OP <= 95 C`, absolute `T_jmax = 110 C`)
 */
export inline constexpr std::int32_t gddr6x_warning_c = 95;

/**
 * Micron MT61K256M32JE GDDR6X absolute maximum junction temperature (`T_jmax = 110 C`).
 * @limitKind published
 * @owner apps/hadal-tune/bar0.cc
 * @unit degC
 * @scope GDDR6X fail-closed thermal ceiling
 * @source Micron MT61K256M32JE GDDR6X datasheet (`T_jmax = 110 C`)
 */
export inline constexpr std::int32_t gddr6x_tjmax_c = 110;

/**
 * Minimum and maximum integer temperatures representable by GA102 BAR0 `0xe2a8` UQ7.5 (`(0x0fff >> 5) = 127 C`).
 * @limitKind published
 * @owner apps/hadal-tune/bar0.cc
 * @unit degC
 * @scope physical sensor sanity bounds for BAR0 sysfs readings
 * @source NVIDIA GA102 BAR0 `0xe2a8` 12-bit unsigned UQ7.5 thermal sensor format (`linux/tune/hadal_bar0.c`)
 */
export inline constexpr std::int32_t gddr6x_sensor_min_c = 0;
export inline constexpr std::int32_t gddr6x_sensor_max_c = 127;

/**
 * Maximum sysfs attribute size read by the BAR0 parser (one x86_64/arm64 kernel page).
 * @limitKind published
 * @owner apps/hadal-tune/bar0.cc
 * @unit bytes
 * @scope bounded read size for sysfs telemetry files
 * @source Linux sysfs `sysfs_emit()` single-page attribute buffer contract (`PAGE_SIZE = 4096`)
 */
export inline constexpr std::size_t max_sysfs_attribute_bytes = 4096;

static_assert(gddr6x_sensor_min_c < gddr6x_warning_c && gddr6x_warning_c < gddr6x_tjmax_c && gddr6x_tjmax_c <= gddr6x_sensor_max_c);

/** Thermal classification of one GDDR6X junction temperature reading. */
export enum class ThermalState : std::uint8_t {
	/** Strictly below Micron `95 C` `T_OP` warning threshold. */
	Normal,
	/** At or above `95 C` `T_OP` and strictly below `110 C` `T_jmax`. */
	Warning,
	/** At or above `110 C` `T_jmax`: fail-closed thermal ceiling breached. */
	Critical,
};

/** Parsed GDDR6X junction temperature reading and its thermal classification. */
export struct Bar0Reading {
	std::int32_t celsius;
	ThermalState state;

	[[nodiscard]] constexpr auto operator==(Bar0Reading const&) const -> bool = default;
};

/** Per-GPU BAR0 telemetry probe entry. */
export struct Bar0GpuProbe {
	std::size_t gpu_index;
	std::filesystem::path path;
	core::Result<Bar0Reading, Error> outcome;
};

/** Overall status vocabulary shared by all `hadal-tune` preflight probes. */
export enum class CheckStatus : std::uint8_t {
	Pass,
	Warn,
	Fail,
};

/** Aggregated dual-GPU BAR0 GDDR6X telemetry probe report. */
export struct Bar0Report {
	CheckStatus status;
	std::filesystem::path root;
	std::array<Bar0GpuProbe, model::cards> gpus;
	std::string summary;
};

[[nodiscard]] constexpr auto is_ascii_space(char ch) -> bool {
	return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
}

[[nodiscard]] constexpr auto trim_ascii(std::string_view text) -> std::string_view {
	while (!text.empty() && is_ascii_space(text.front())) {
		text.remove_prefix(1);
	}
	while (!text.empty() && is_ascii_space(text.back())) {
		text.remove_suffix(1);
	}
	return text;
}

/** Classifies a validated GDDR6X junction temperature against Micron `T_OP` (`95 C`) and `T_jmax` (`110 C`). */
export [[nodiscard]] constexpr auto classify_gddr6x_temp(std::int32_t celsius) -> ThermalState {
	if (celsius >= gddr6x_tjmax_c) {
		return ThermalState::Critical;
	}
	if (celsius >= gddr6x_warning_c) {
		return ThermalState::Warning;
	}
	return ThermalState::Normal;
}

/** Pure parser for one `gddr6x_temp_c` sysfs text payload. */
export [[nodiscard]] auto parse_bar0_temp_c(std::string_view text) -> core::Result<Bar0Reading, Error> {
	auto const trimmed = trim_ascii(text);
	if (trimmed.empty()) {
		return fail(Failure::Bar0Malformed, "empty BAR0 temperature payload");
	}
	auto value = std::int32_t{0};
	auto const res = std::from_chars(trimmed.data(), std::to_address(trimmed.end()), value);
	if (std::make_error_code(res.ec) || res.ptr != std::to_address(trimmed.end())) {
		return fail(Failure::Bar0Malformed, std::format("malformed BAR0 temperature '{}'", trimmed));
	}
	if (value < gddr6x_sensor_min_c || value > gddr6x_sensor_max_c) {
		return fail(Failure::Bar0OutOfRange,
		            std::format("BAR0 temperature {} C outside GA102 UQ7.5 sensor range [{}, {}] C", value, gddr6x_sensor_min_c,
		                        gddr6x_sensor_max_c));
	}
	return Bar0Reading{.celsius = value, .state = classify_gddr6x_temp(value)};
}

/** Reads and parses one BAR0 `gddr6x_temp_c` file via `engine.file::Mapping`. */
export [[nodiscard]] auto read_bar0_temp_file(std::filesystem::path const& path) -> core::Result<Bar0Reading, Error> {
	auto const mapped = file::Mapping::open(path);
	if (!mapped) {
		auto const err = mapped.error();
		if (err.failure == file::Failure::NotFound) {
			return fail(Failure::Bar0NotFound, std::format("'{}': {}", path.string(), file::describe(err)));
		}
		if (err.retry() == core::Retry::Transient) {
			return fail(Failure::Bar0ReadTransient, std::format("'{}': {}", path.string(), file::describe(err)));
		}
		return fail(Failure::Bar0ReadFailed, std::format("'{}': {}", path.string(), file::describe(err)));
	}
	auto const bytes = mapped->bytes();
	if (bytes.size() > max_sysfs_attribute_bytes) {
		return fail(Failure::Bar0Malformed,
		            std::format("'{}': attribute size {} exceeds {} B sysfs limit", path.string(), bytes.size(),
		                        max_sysfs_attribute_bytes));
	}
	auto text = std::string{};
	text.reserve(bytes.size());
	for (auto const byte : bytes) {
		text.push_back(std::bit_cast<char>(byte));
	}
	return parse_bar0_temp_c(text);
}

/** Probes `/sys/class/hadal_bar0/gpu0/gddr6x_temp_c` and `gpu1/gddr6x_temp_c` (or an overridden root). */
export [[nodiscard]] auto probe_bar0(std::filesystem::path const& root) -> Bar0Report {
	auto const gpu0_path = root / "gpu0" / "gddr6x_temp_c";
	auto const gpu1_path = root / "gpu1" / "gddr6x_temp_c";
	auto probes = std::array<Bar0GpuProbe, model::cards>{
	    Bar0GpuProbe{.gpu_index = 0, .path = gpu0_path, .outcome = read_bar0_temp_file(gpu0_path)},
	    Bar0GpuProbe{.gpu_index = 1, .path = gpu1_path, .outcome = read_bar0_temp_file(gpu1_path)},
	};

	auto overall = CheckStatus::Pass;
	auto peak_c = std::optional<std::int32_t>{};
	auto failed_reads = std::size_t{0};
	auto critical_cards = std::size_t{0};
	auto warning_cards = std::size_t{0};

	for (auto const& probe : probes) {
		if (!probe.outcome) {
			overall = CheckStatus::Fail;
			++failed_reads;
			continue;
		}
		auto const reading = *probe.outcome;
		peak_c = peak_c ? std::max(*peak_c, reading.celsius) : reading.celsius;
		switch (reading.state) {
		case ThermalState::Normal:
			break;
		case ThermalState::Warning:
			++warning_cards;
			if (overall == CheckStatus::Pass) {
				overall = CheckStatus::Warn;
			}
			break;
		case ThermalState::Critical:
			++critical_cards;
			overall = CheckStatus::Fail;
			break;
		}
	}

	auto summary = std::string{};
	if (failed_reads > 0) {
		summary = std::format("{}/{} BAR0 GDDR6X sensors unavailable or invalid under '{}' (load hadal_bar0.ko on bare-metal Linux)",
		                      failed_reads, model::cards, root.string());
	} else if (critical_cards > 0) {
		summary = std::format("FAIL-CLOSED: peak GDDR6X junction {} C reached Micron T_jmax ({} C) on {} card(s)", peak_c.value_or(0),
		                      gddr6x_tjmax_c, critical_cards);
	} else if (warning_cards > 0) {
		summary = std::format("WARNING: peak GDDR6X junction {} C at/above Micron T_OP ({} C, T_jmax={} C) on {} card(s)",
		                      peak_c.value_or(0), gddr6x_warning_c, gddr6x_tjmax_c, warning_cards);
	} else {
		summary = std::format("OK: peak GDDR6X junction {} C (< {} C T_OP warning, < {} C T_jmax)", peak_c.value_or(0), gddr6x_warning_c,
		                      gddr6x_tjmax_c);
	}

	return Bar0Report{
	    .status = overall,
	    .root = root,
	    .gpus = std::move(probes),
	    .summary = std::move(summary),
	};
}

}
