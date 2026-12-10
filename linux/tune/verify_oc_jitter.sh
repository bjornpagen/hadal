#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# ECC-clean overclock jitter & BAR0 thermal validation for hadal on 2x RTX 3090 (sm_86, NVLink4).
# Verifies step-time (p99 - p50) / p50 spread across sustained decode batches, BAR0 GDDR6X junction temperature
# within Micron operating limits, GPU die temperature / tlimit headroom, zero thermal/power-brake throttling, and
# zero new NVRM Xid errors.

set -euo pipefail

# --- Published, Derived, and Provisional Constants ---

# Sysfs class directory created by hadal_bar0.ko for read-only GA102 BAR0 telemetry.
# @limitKind published
# @owner linux/tune/verify_oc_jitter.sh
# @unit filesystem path
# @scope BAR0 GDDR6X junction temperature polling
# @source linux/tune/hadal_bar0.c (/sys/class/hadal_bar0/gpu<N>/)
readonly BAR0_SYSFS_ROOT="/sys/class/hadal_bar0"

# Micron MT61K256M32JE GDDR6X maximum recommended operating temperature (T_OP <= 95 C).
# @limitKind published
# @owner linux/tune/verify_oc_jitter.sh
# @unit degC
# @scope default BAR0 GDDR6X junction temperature ceiling (overridable via --max-gddr6x-temp-c)
# @source Micron MT61K256M32JE GDDR6X datasheet (T_OP <= 95 C, absolute T_jmax = 110 C)
readonly DEFAULT_MAX_GDDR6X_TEMP_C=95

# Micron MT61K256M32JE GDDR6X absolute maximum junction temperature (T_jmax = 110 C).
# @limitKind published
# @owner linux/tune/verify_oc_jitter.sh
# @unit degC
# @scope hard upper bound rejecting unsafe --max-gddr6x-temp-c overrides
# @source Micron MT61K256M32JE GDDR6X datasheet (T_jmax = 110 C)
readonly GDDR6X_TJMAX_C=110

# NVIDIA GeForce RTX 3090 published maximum GPU die temperature (T_jmax = 93 C).
# @limitKind published
# @owner linux/tune/verify_oc_jitter.sh
# @unit degC
# @scope hard upper bound rejecting unsafe --max-gpu-temp-c overrides and fallback when tlimit is unavailable
# @source NVIDIA GeForce RTX 3090 official specifications (Maximum GPU Temperature = 93 C)
readonly RTX3090_DIE_TJMAX_C=93

# Provisional water-loop GPU die temperature target for dual water-cooled RTX 3090 cards.
# @limitKind provisional
# @owner linux/tune/verify_oc_jitter.sh
# @unit degC
# @scope default GPU die temperature ceiling (overridable via --max-gpu-temp-c, bounded <= RTX3090_DIE_TJMAX_C)
# @guards Water-block mount degradation, pump/coolant faults, and GPU Boost bin downclocking under sustained load.
# @measure Record steady-state coolant and die temperatures over 10-minute 2x RTX 3090 decode runs and tighten to observed ceiling.
readonly DEFAULT_MAX_GPU_TEMP_C=65

# Default live telemetry polling window.
# @limitKind provisional
# @owner linux/tune/verify_oc_jitter.sh
# @unit seconds
# @scope validation window duration (overridable via --duration-sec)
# @guards Sufficient thermal and memory-controller soak duration to expose GDDR6X ECC replays and boost droop.
# @measure Compare time-to-first-ECC-replay and thermal plateau across 30s, 60s, and 180s runs on 2x RTX 3090.
readonly DEFAULT_DURATION_SEC=60

# Default sleep interval between nvidia-smi and BAR0 sysfs telemetry samples.
# @limitKind provisional
# @owner linux/tune/verify_oc_jitter.sh
# @unit seconds
# @scope telemetry sampling cadence (overridable via --sample-interval-sec)
# @guards Catching transient throttle spikes without adding measurable host polling overhead.
# @measure Verify nvidia-smi polling adds < 0.1% step jitter at 0.5s, 1s, and 2s intervals on bare-metal Linux.
readonly DEFAULT_SAMPLE_INTERVAL_SEC=1

# Minimum step-latency observations required for a non-degenerate (p99 - p50) jitter computation.
# @limitKind derived
# @owner linux/tune/verify_oc_jitter.sh
# @unit samples
# @scope hard lower bound rejecting degenerate --min-samples overrides
# @formula 2 observations required for distinct order statistics (p50 vs p99)
readonly MIN_SAMPLES_FLOOR=2

# Default minimum numeric step-latency sample count required in --step-log.
# @limitKind provisional
# @owner linux/tune/verify_oc_jitter.sh
# @unit samples
# @scope minimum step count for jitter evaluation (overridable via --min-samples)
# @guards Avoiding false passes on truncated benchmark logs or statistically empty p99 estimates.
# @measure Confirm step count emitted in a 60s sustained decode run and raise floor toward observed steady-state count.
readonly DEFAULT_MIN_SAMPLES=10

# Default maximum allowed (p99 - p50) / p50 step-time spread in percent.
# @limitKind provisional
# @owner linux/tune/verify_oc_jitter.sh
# @unit percent
# @scope step-time jitter gate (overridable via --max-jitter-pct)
# @guards Silent GDDR6X ECC replay stalls and clock oscillation caused by unstable memory or core overclocks.
# @measure Measure baseline stock-clock (p99 - p50) / p50 spread vs +1000..+2200 MHz GDDR6X offsets on 2x RTX 3090.
readonly DEFAULT_MAX_JITTER_PCT="1.0"

# --- Pure Helpers ---

usage() {
	cat <<EOF
Usage: verify_oc_jitter.sh [--duration-sec SEC] [--sample-interval-sec SEC] [--min-samples COUNT]
                           [--max-jitter-pct PCT] [--max-gddr6x-temp-c C] [--max-gpu-temp-c C]
                           [--bench-cmd COMMAND | --step-log FILE]

Options:
  --duration-sec SEC         Telemetry polling window in seconds (default: ${DEFAULT_DURATION_SEC}).
  --sample-interval-sec SEC  Interval between telemetry polls in seconds (default: ${DEFAULT_SAMPLE_INTERVAL_SEC}).
  --min-samples COUNT        Minimum numeric step latency samples required in log (default: ${DEFAULT_MIN_SAMPLES}, min: ${MIN_SAMPLES_FLOOR}).
  --max-jitter-pct PCT       Maximum allowed (p99 - p50) / p50 step-time spread in percent (default: ${DEFAULT_MAX_JITTER_PCT}).
  --max-gddr6x-temp-c C      Maximum BAR0 GDDR6X junction temperature in C (default: ${DEFAULT_MAX_GDDR6X_TEMP_C}, max: ${GDDR6X_TJMAX_C}).
  --max-gpu-temp-c C         Maximum GPU die temperature in C (default: ${DEFAULT_MAX_GPU_TEMP_C}, max: ${RTX3090_DIE_TJMAX_C}; also enforces tlimit > 0 when reported).
  --bench-cmd COMMAND        Sustained workload writing one step latency (ms) per line to stdout (mutually exclusive with --step-log).
  --step-log FILE            Existing file of step latencies (ms, one per line) to validate alongside live telemetry.
  -h, --help                 Show this help text and exit.
EOF
}

validate_pos_int() {
	local flag_name="$1"
	local value="$2"
	local min_val="$3"
	local max_val="${4:-}"
	if ! [[ "${value}" =~ ^[0-9]+$ ]]; then
		printf '[hadal] error: %s must be an integer (got %q)\n' "${flag_name}" "${value}" >&2
		return 2
	fi
	if ((value < min_val)); then
		printf '[hadal] error: %s must be >= %d (got %s)\n' "${flag_name}" "${min_val}" "${value}" >&2
		return 2
	fi
	if [[ -n "${max_val}" ]] && ((value > max_val)); then
		printf '[hadal] error: %s must be <= %d (got %s)\n' "${flag_name}" "${max_val}" "${value}" >&2
		return 2
	fi
}

validate_pos_decimal() {
	local flag_name="$1"
	local value="$2"
	if ! [[ "${value}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
		printf '[hadal] error: %s must be a positive number (got %q)\n' "${flag_name}" "${value}" >&2
		return 2
	fi
	if ! awk -v v="${value}" 'BEGIN { exit !((v + 0.0) > 0.0) }'; then
		printf '[hadal] error: %s must be > 0 (got %q)\n' "${flag_name}" "${value}" >&2
		return 2
	fi
}

validate_step_jitter_log() {
	local log_file="$1"
	local max_pct="$2"
	local min_samples="$3"

	if [[ ! -r "${log_file}" ]]; then
		printf '[hadal][FAIL] Step latency log %q is not readable\n' "${log_file}" >&2
		return 1
	fi

	awk -v max_pct="${max_pct}" -v min_samples="${min_samples}" '
		/^[[:space:]]*[0-9]+(\.[0-9]+)?[[:space:]]*$/ {
			vals[++n] = $1 + 0.0
		}
		END {
			if (n + 0 < min_samples + 0) {
				printf("[hadal][FAIL] Fewer than %d numeric step latency samples in log (got %d)\n", min_samples, n + 0) > "/dev/stderr"
				exit 1
			}
			# Insertion sort for exact nearest-rank p50 and p99.
			for (i = 2; i <= n; i++) {
				key = vals[i]
				j = i - 1
				while (j >= 1 && vals[j] > key) {
					vals[j + 1] = vals[j]
					j--
				}
				vals[j + 1] = key
			}
			p50 = vals[int((n + 1) / 2)]
			p99_idx = int((99 * n + 99) / 100)
			if (p99_idx > n) p99_idx = n
			p99 = vals[p99_idx]
			if (p50 <= 0.0) {
				printf("[hadal][FAIL] Non-positive median step time %.6f\n", p50) > "/dev/stderr"
				exit 1
			}
			spread_pct = ((p99 - p50) / p50) * 100.0
			if (spread_pct > max_pct + 0.0) {
				printf("[hadal][FAIL] Step-time jitter %.3f%% exceeded %.3f%% (n=%d p50=%.3fms p99=%.3fms max=%.3fms; check GDDR6X ECC replays!)\n",
					spread_pct, max_pct, n, p50, p99, vals[n]) > "/dev/stderr"
				exit 1
			}
			printf("[hadal][OK]   Step-time jitter %.3f%% <= %.3f%% (n=%d p50=%.3fms p99=%.3fms max=%.3fms)\n",
				spread_pct, max_pct, n, p50, p99, vals[n])
		}
	' "${log_file}"
}

update_mem_clk_bounds() {
	local clk_mem="$1"
	if [[ -z "${MIN_MEM_CLK}" ]] || ((clk_mem < MIN_MEM_CLK)); then
		MIN_MEM_CLK="${clk_mem}"
	fi
	if [[ -z "${MAX_MEM_CLK}" ]] || ((clk_mem > MAX_MEM_CLK)); then
		MAX_MEM_CLK="${clk_mem}"
	fi
}

# --- Main ---

DURATION_SEC="${DEFAULT_DURATION_SEC}"
SAMPLE_INTERVAL_SEC="${DEFAULT_SAMPLE_INTERVAL_SEC}"
MIN_SAMPLES="${DEFAULT_MIN_SAMPLES}"
MAX_JITTER_PCT="${DEFAULT_MAX_JITTER_PCT}"
MAX_GDDR6X_TEMP_C="${DEFAULT_MAX_GDDR6X_TEMP_C}"
MAX_GPU_TEMP_C="${DEFAULT_MAX_GPU_TEMP_C}"
BENCH_CMD=""
STEP_LOG=""

TMP_DIR=""
BENCH_PID=""
MIN_MEM_CLK=""
MAX_MEM_CLK=""

cleanup() {
	if [[ -n "${BENCH_PID}" ]] && kill -0 "${BENCH_PID}" 2>/dev/null; then
		kill "${BENCH_PID}" 2>/dev/null || true
		wait "${BENCH_PID}" 2>/dev/null || true
	fi
	if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
		rm -rf "${TMP_DIR}"
	fi
}

main() {
	while [[ $# -gt 0 ]]; do
		case "$1" in
		--duration-sec)
			DURATION_SEC="${2:?missing value for --duration-sec}"
			shift 2
			;;
		--sample-interval-sec)
			SAMPLE_INTERVAL_SEC="${2:?missing value for --sample-interval-sec}"
			shift 2
			;;
		--min-samples)
			MIN_SAMPLES="${2:?missing value for --min-samples}"
			shift 2
			;;
		--max-jitter-pct)
			MAX_JITTER_PCT="${2:?missing value for --max-jitter-pct}"
			shift 2
			;;
		--max-gddr6x-temp-c)
			MAX_GDDR6X_TEMP_C="${2:?missing value for --max-gddr6x-temp-c}"
			shift 2
			;;
		--max-gpu-temp-c)
			MAX_GPU_TEMP_C="${2:?missing value for --max-gpu-temp-c}"
			shift 2
			;;
		--bench-cmd)
			BENCH_CMD="${2:?missing value for --bench-cmd}"
			shift 2
			;;
		--step-log)
			STEP_LOG="${2:?missing value for --step-log}"
			shift 2
			;;
		-h | --help)
			usage
			exit 0
			;;
		*)
			printf '[hadal] error: unknown option %s\n' "$1" >&2
			usage >&2
			exit 2
			;;
		esac
	done

	validate_pos_int "--duration-sec" "${DURATION_SEC}" 1 || exit $?
	validate_pos_decimal "--sample-interval-sec" "${SAMPLE_INTERVAL_SEC}" || exit $?
	validate_pos_int "--min-samples" "${MIN_SAMPLES}" "${MIN_SAMPLES_FLOOR}" || exit $?
	validate_pos_decimal "--max-jitter-pct" "${MAX_JITTER_PCT}" || exit $?
	validate_pos_int "--max-gddr6x-temp-c" "${MAX_GDDR6X_TEMP_C}" 1 "${GDDR6X_TJMAX_C}" || exit $?
	validate_pos_int "--max-gpu-temp-c" "${MAX_GPU_TEMP_C}" 1 "${RTX3090_DIE_TJMAX_C}" || exit $?

	if [[ -n "${BENCH_CMD}" && -n "${STEP_LOG}" ]]; then
		printf '[hadal] error: --bench-cmd and --step-log are mutually exclusive\n' >&2
		exit 2
	fi

	if [[ -n "${STEP_LOG}" && ! -r "${STEP_LOG}" ]]; then
		printf '[hadal] error: --step-log %q is not readable\n' "${STEP_LOG}" >&2
		exit 2
	fi

	if [[ "$(uname -s)" != "Linux" ]]; then
		printf '[hadal] error: verify_oc_jitter.sh requires bare-metal Linux with NVIDIA GPUs\n' >&2
		exit 1
	fi

	if ! command -v nvidia-smi >/dev/null 2>&1; then
		printf '[hadal] error: nvidia-smi not found\n' >&2
		exit 1
	fi

	TMP_DIR="$(mktemp -d)"
	trap cleanup EXIT

	local xid_before=0
	if command -v dmesg >/dev/null 2>&1; then
		xid_before="$(dmesg 2>/dev/null | grep -c 'NVRM: Xid' || true)"
	fi

	if [[ -n "${BENCH_CMD}" ]]; then
		STEP_LOG="${TMP_DIR}/steps.log"
		bash -c "${BENCH_CMD}" >"${STEP_LOG}" 2>"${TMP_DIR}/bench.err" &
		BENCH_PID="$!"
	fi

	local bar0_present=0
	if [[ -d "${BAR0_SYSFS_ROOT}/gpu0" ]]; then
		bar0_present=1
	else
		printf '[hadal][WARN] %s/gpu0 not found; load hadal_bar0.ko for GDDR6X junction telemetry\n' "${BAR0_SYSFS_ROOT}" >&2
	fi

	# Probe whether the installed NVIDIA driver exposes temperature.gpu.tlimit (headroom to hardware T.Limit).
	local tlimit_supported=0
	local tlimit_probe=""
	if tlimit_probe="$(nvidia-smi --query-gpu=temperature.gpu.tlimit --format=csv,noheader,nounits 2>/dev/null)"; then
		if printf '%s\n' "${tlimit_probe}" | grep -Eq '^[[:space:]]*-?[0-9]+[[:space:]]*$'; then
			tlimit_supported=1
		fi
	fi
	if ((tlimit_supported == 0)); then
		printf '[hadal][WARN] nvidia-smi temperature.gpu.tlimit unavailable; enforcing die ceiling %dC (RTX 3090 T_jmax=%dC)\n' \
			"${MAX_GPU_TEMP_C}" "${RTX3090_DIE_TJMAX_C}" >&2
	fi

	local query_fields="index,temperature.gpu,clocks.current.memory,clocks.current.sm,power.draw,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown"
	if ((tlimit_supported == 1)); then
		query_fields="${query_fields},temperature.gpu.tlimit"
	fi

	local peak_gpu_temp=""
	local min_gpu_tlimit=""
	local peak_gddr6x_temp=""
	local throttle_events=0
	local smi_query_failures=0
	local samples=0
	MIN_MEM_CLK=""
	MAX_MEM_CLK=""

	printf '=== [hadal] ECC-Clean OC Jitter & BAR0 Thermal Validator (%ss window, interval=%ss, jitter<=%s%%, min-samples=%s, GDDR6X<=%sC, die<=%sC) ===\n' \
		"${DURATION_SEC}" "${SAMPLE_INTERVAL_SEC}" "${MAX_JITTER_PCT}" "${MIN_SAMPLES}" "${MAX_GDDR6X_TEMP_C}" "${MAX_GPU_TEMP_C}"

	local start_epoch end_epoch
	start_epoch="$(date +%s)"
	end_epoch=$((start_epoch + DURATION_SEC))

	while (($(date +%s) < end_epoch)); do
		local smi_out=""
		if ! smi_out="$(nvidia-smi --query-gpu="${query_fields}" --format=csv,noheader,nounits)"; then
			smi_query_failures=$((smi_query_failures + 1))
			printf '[hadal][FAIL] nvidia-smi telemetry query failed\n' >&2
		else
			local idx temp_gpu clk_mem clk_sm power_w hw_slow hw_therm sw_therm hw_brake tlimit
			while IFS=',' read -r idx temp_gpu clk_mem clk_sm power_w hw_slow hw_therm sw_therm hw_brake tlimit; do
				idx="${idx//[[:space:]]/}"
				temp_gpu="${temp_gpu//[[:space:]]/}"
				clk_mem="${clk_mem//[[:space:]]/}"
				clk_sm="${clk_sm//[[:space:]]/}"
				power_w="${power_w//[[:space:]]/}"
				hw_slow="${hw_slow//[[:space:]]/}"
				hw_therm="${hw_therm//[[:space:]]/}"
				sw_therm="${sw_therm//[[:space:]]/}"
				hw_brake="${hw_brake//[[:space:]]/}"
				tlimit="${tlimit//[[:space:]]/}"
				[[ -z "${idx}" ]] && continue

				if [[ "${temp_gpu}" =~ ^[0-9]+$ ]]; then
					if [[ -z "${peak_gpu_temp}" ]] || ((temp_gpu > peak_gpu_temp)); then
						peak_gpu_temp="${temp_gpu}"
					fi
				fi
				if ((tlimit_supported == 1)) && [[ "${tlimit}" =~ ^-?[0-9]+$ ]]; then
					if [[ -z "${min_gpu_tlimit}" ]] || ((tlimit < min_gpu_tlimit)); then
						min_gpu_tlimit="${tlimit}"
					fi
				fi
				if [[ "${clk_mem}" =~ ^[0-9]+$ ]]; then
					update_mem_clk_bounds "${clk_mem}"
				fi
				if [[ "${hw_slow}" == "Active" || "${hw_therm}" == "Active" || "${sw_therm}" == "Active" || "${hw_brake}" == "Active" ]]; then
					throttle_events=$((throttle_events + 1))
					printf '[hadal][FAIL] GPU%s throttle active: hw_slow=%s hw_therm=%s sw_therm=%s hw_brake=%s (sm=%sMHz mem=%sMHz %sW)\n' \
						"${idx}" "${hw_slow}" "${hw_therm}" "${sw_therm}" "${hw_brake}" "${clk_sm}" "${clk_mem}" "${power_w}" >&2
				fi
			done <<<"${smi_out}"
		fi

		if ((bar0_present == 1)); then
			local local_gpu tj
			for local_gpu in "${BAR0_SYSFS_ROOT}"/gpu*; do
				[[ -r "${local_gpu}/gddr6x_temp_c" ]] || continue
				tj="$(tr -d ' \t\r\n' <"${local_gpu}/gddr6x_temp_c")"
				if [[ "${tj}" =~ ^[0-9]+$ ]]; then
					if [[ -z "${peak_gddr6x_temp}" ]] || ((tj > peak_gddr6x_temp)); then
						peak_gddr6x_temp="${tj}"
					fi
				fi
			done
		fi

		samples=$((samples + 1))
		sleep "${SAMPLE_INTERVAL_SEC}"
	done

	if [[ -n "${BENCH_PID}" ]] && kill -0 "${BENCH_PID}" 2>/dev/null; then
		kill "${BENCH_PID}" 2>/dev/null || true
		wait "${BENCH_PID}" 2>/dev/null || true
		BENCH_PID=""
	fi

	local failures=0

	if ((smi_query_failures > 0)); then
		printf '[hadal][FAIL] %d nvidia-smi telemetry query failure(s)\n' "${smi_query_failures}" >&2
		failures=$((failures + 1))
	fi

	local xid_after="${xid_before}"
	if command -v dmesg >/dev/null 2>&1; then
		xid_after="$(dmesg 2>/dev/null | grep -c 'NVRM: Xid' || true)"
	fi
	local xid_delta=$((xid_after - xid_before))
	if ((xid_delta > 0)); then
		printf '[hadal][FAIL] %d new NVRM Xid error(s) logged in dmesg during validation\n' "${xid_delta}" >&2
		failures=$((failures + 1))
	else
		printf '[hadal][OK]   0 new NVRM Xid errors in dmesg\n'
	fi

	if [[ -z "${peak_gpu_temp}" ]]; then
		printf '[hadal][FAIL] No numeric GPU die temperature samples captured\n' >&2
		failures=$((failures + 1))
	elif ((peak_gpu_temp > MAX_GPU_TEMP_C)); then
		printf '[hadal][FAIL] Peak GPU die temperature %dC exceeded limit %dC (RTX 3090 T_jmax=%dC)\n' \
			"${peak_gpu_temp}" "${MAX_GPU_TEMP_C}" "${RTX3090_DIE_TJMAX_C}" >&2
		failures=$((failures + 1))
	else
		printf '[hadal][OK]   Peak GPU die temperature: %dC (limit %dC, RTX 3090 T_jmax=%dC)\n' \
			"${peak_gpu_temp}" "${MAX_GPU_TEMP_C}" "${RTX3090_DIE_TJMAX_C}"
	fi

	if ((tlimit_supported == 1)); then
		if [[ -z "${min_gpu_tlimit}" ]]; then
			printf '[hadal][FAIL] No numeric temperature.gpu.tlimit samples captured\n' >&2
			failures=$((failures + 1))
		elif ((min_gpu_tlimit <= 0)); then
			printf '[hadal][FAIL] Minimum GPU thermal headroom temperature.gpu.tlimit=%dC (reached hardware thermal limit)\n' \
				"${min_gpu_tlimit}" >&2
			failures=$((failures + 1))
		else
			printf '[hadal][OK]   Minimum GPU thermal headroom (temperature.gpu.tlimit): +%dC\n' "${min_gpu_tlimit}"
		fi
	fi

	if ((bar0_present == 1)); then
		if [[ -z "${peak_gddr6x_temp}" ]]; then
			printf '[hadal][FAIL] BAR0 sysfs present at %s but no numeric gddr6x_temp_c samples captured\n' "${BAR0_SYSFS_ROOT}" >&2
			failures=$((failures + 1))
		elif ((peak_gddr6x_temp > MAX_GDDR6X_TEMP_C)); then
			printf '[hadal][FAIL] Peak BAR0 GDDR6X junction temperature %dC exceeded limit %dC (Micron T_jmax=%dC)\n' \
				"${peak_gddr6x_temp}" "${MAX_GDDR6X_TEMP_C}" "${GDDR6X_TJMAX_C}" >&2
			failures=$((failures + 1))
		else
			printf '[hadal][OK]   Peak BAR0 GDDR6X junction temperature: %dC (limit %dC, Micron T_jmax=%dC)\n' \
				"${peak_gddr6x_temp}" "${MAX_GDDR6X_TEMP_C}" "${GDDR6X_TJMAX_C}"
		fi
	fi

	if ((throttle_events > 0)); then
		printf '[hadal][FAIL] Observed %d thermal/power-brake throttle sample(s)\n' "${throttle_events}" >&2
		failures=$((failures + 1))
	elif [[ -z "${MIN_MEM_CLK}" || -z "${MAX_MEM_CLK}" ]]; then
		printf '[hadal][FAIL] No numeric memory clock samples captured across %d poll(s)\n' "${samples}" >&2
		failures=$((failures + 1))
	else
		printf '[hadal][OK]   0 thermal/power-brake throttle events across %d samples (mem clk %d..%d MHz)\n' \
			"${samples}" "${MIN_MEM_CLK}" "${MAX_MEM_CLK}"
	fi

	if [[ -n "${STEP_LOG}" ]]; then
		if ! validate_step_jitter_log "${STEP_LOG}" "${MAX_JITTER_PCT}" "${MIN_SAMPLES}"; then
			failures=$((failures + 1))
		fi
	fi

	if ((failures > 0)); then
		printf '\n[hadal] ECC-clean OC validation FAILED (%d failure(s)). Reduce GDDR6X/core clock offset and re-test.\n' "${failures}" >&2
		exit 1
	fi
	printf '\n[hadal] ECC-clean OC validation PASSED (%ss telemetry clean).\n' "${DURATION_SEC}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
	main "$@"
fi
