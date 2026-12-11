#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# ECC-clean overclock jitter & BAR0 thermal validation for hadal on 2x RTX 3090 (sm_86, NVLink4).

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# Thermal limits: Micron GDDR6X (T_OP=95C, T_jmax=110C) and RTX 3090 die (T_jmax=93C).
readonly BAR0_SYSFS_ROOT="/sys/class/hadal_bar0"
readonly DEFAULT_MAX_GDDR6X_TEMP_C=95
readonly GDDR6X_TJMAX_C=110
readonly RTX3090_DIE_TJMAX_C=93
readonly DEFAULT_MAX_GPU_TEMP_C=65
readonly DEFAULT_DURATION_SEC=60
readonly DEFAULT_SAMPLE_INTERVAL_SEC=1
# At least 2 samples are required for distinct p50 and p99 order statistics.
readonly MIN_SAMPLES_FLOOR=2
readonly DEFAULT_MIN_SAMPLES=10
readonly DEFAULT_MAX_JITTER_PCT="1.0"

usage() {
	cat <<EOF
Usage: verify_oc_jitter.sh [--duration-sec SEC] [--sample-interval-sec SEC] [--min-samples COUNT]
                           [--max-jitter-pct PCT] [--max-gddr6x-temp-c C] [--max-gpu-temp-c C]
                           [--bench-cmd COMMAND | --step-log FILE] [--strict]
  --duration-sec SEC         Telemetry polling window in seconds (default: ${DEFAULT_DURATION_SEC}).
  --sample-interval-sec SEC  Interval between telemetry polls in seconds (default: ${DEFAULT_SAMPLE_INTERVAL_SEC}).
  --min-samples COUNT        Minimum step latency samples required (default: ${DEFAULT_MIN_SAMPLES}, min: ${MIN_SAMPLES_FLOOR}).
  --max-jitter-pct PCT       Max (p99 - p50) / p50 spread percent (default: ${DEFAULT_MAX_JITTER_PCT}).
  --max-gddr6x-temp-c C      Max BAR0 GDDR6X junction temp C (default: ${DEFAULT_MAX_GDDR6X_TEMP_C}, max: ${GDDR6X_TJMAX_C}).
  --max-gpu-temp-c C         Max GPU die temp C (default: ${DEFAULT_MAX_GPU_TEMP_C}, max: ${RTX3090_DIE_TJMAX_C}).
  --bench-cmd COMMAND        Sustained workload printing one step latency (ms) per line (exclusive with --step-log).
  --step-log FILE            File of step latencies (ms, one per line) to validate alongside live telemetry.
  --strict                   Fail closed if hadal_bar0.ko, readable dmesg, or --bench-cmd/--step-log is missing.
  -h, --help                 Show help and exit.
EOF
}

validate_step_jitter_log() {
	local log_file="$1" max_pct="$2" min_samples="$3"
	[[ -r "${log_file}" ]] || { printf '[hadal][FAIL] Step latency log %q is not readable\n' "${log_file}" >&2; return 1; }
	awk -v max_pct="${max_pct}" -v min_samples="${min_samples}" '
		/^[[:space:]]*[0-9]+(\.[0-9]+)?[[:space:]]*$/ { vals[++n] = $1 + 0.0 }
		END {
			if (n + 0 < min_samples + 0) {
				printf("[hadal][FAIL] Fewer than %d step samples in log (got %d)\n", min_samples, n + 0) > "/dev/stderr"
				exit 1
			}
			for (i = 2; i <= n; i++) {
				key = vals[i]; j = i - 1
				while (j >= 1 && vals[j] > key) { vals[j + 1] = vals[j]; j-- }
				vals[j + 1] = key
			}
			p50 = vals[int((n + 1) / 2)]
			p99_idx = int((99 * n + 99) / 100); if (p99_idx > n) p99_idx = n
			p99 = vals[p99_idx]
			if (p50 <= 0.0) { printf("[hadal][FAIL] Non-positive median step time %.6f\n", p50) > "/dev/stderr"; exit 1 }
			spread = ((p99 - p50) / p50) * 100.0
			if (spread > max_pct + 0.0) {
				printf("[hadal][FAIL] Step-time jitter %.3f%% > %.3f%% (n=%d p50=%.3fms p99=%.3fms max=%.3fms; check GDDR6X ECC!)\n",
					spread, max_pct, n, p50, p99, vals[n]) > "/dev/stderr"
				exit 1
			}
			printf("[hadal][OK]   Step-time jitter %.3f%% <= %.3f%% (n=%d p50=%.3fms p99=%.3fms max=%.3fms)\n",
				spread, max_pct, n, p50, p99, vals[n])
		}
	' "${log_file}"
}

update_mem_clk_bounds() {
	local clk_mem="$1"
	if [[ -z "${MIN_MEM_CLK}" ]] || ((clk_mem < MIN_MEM_CLK)); then MIN_MEM_CLK="${clk_mem}"; fi
	if [[ -z "${MAX_MEM_CLK}" ]] || ((clk_mem > MAX_MEM_CLK)); then MAX_MEM_CLK="${clk_mem}"; fi
}

DURATION_SEC="${DEFAULT_DURATION_SEC}"
SAMPLE_INTERVAL_SEC="${DEFAULT_SAMPLE_INTERVAL_SEC}"
MIN_SAMPLES="${DEFAULT_MIN_SAMPLES}"
MAX_JITTER_PCT="${DEFAULT_MAX_JITTER_PCT}"
MAX_GDDR6X_TEMP_C="${DEFAULT_MAX_GDDR6X_TEMP_C}"
MAX_GPU_TEMP_C="${DEFAULT_MAX_GPU_TEMP_C}"
BENCH_CMD=""
STEP_LOG=""
STRICT=0
TMP_DIR=""
BENCH_PID=""
MIN_MEM_CLK=""
MAX_MEM_CLK=""

cleanup() {
	if [[ -n "${BENCH_PID}" ]] && kill -0 "${BENCH_PID}" 2>/dev/null; then
		kill "${BENCH_PID}" 2>/dev/null || true
		wait "${BENCH_PID}" 2>/dev/null || true
	fi
	if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then rm -rf "${TMP_DIR}"; fi
}

main() {
	FAILURES=0
	while [[ $# -gt 0 ]]; do
		case "$1" in
		--duration-sec) DURATION_SEC="${2:?missing value for --duration-sec}"; shift 2 ;;
		--sample-interval-sec) SAMPLE_INTERVAL_SEC="${2:?missing value for --sample-interval-sec}"; shift 2 ;;
		--min-samples) MIN_SAMPLES="${2:?missing value for --min-samples}"; shift 2 ;;
		--max-jitter-pct) MAX_JITTER_PCT="${2:?missing value for --max-jitter-pct}"; shift 2 ;;
		--max-gddr6x-temp-c) MAX_GDDR6X_TEMP_C="${2:?missing value for --max-gddr6x-temp-c}"; shift 2 ;;
		--max-gpu-temp-c) MAX_GPU_TEMP_C="${2:?missing value for --max-gpu-temp-c}"; shift 2 ;;
		--bench-cmd) BENCH_CMD="${2:?missing value for --bench-cmd}"; shift 2 ;;
		--step-log) STEP_LOG="${2:?missing value for --step-log}"; shift 2 ;;
		--strict) STRICT=1; shift ;;
		-h | --help) usage; exit 0 ;;
		*) printf '[hadal] error: unknown option %s\n' "$1" >&2; usage >&2; exit 2 ;;
		esac
	done

	validate_pos_int "--duration-sec" "${DURATION_SEC}" 1 || exit $?
	validate_pos_decimal "--sample-interval-sec" "${SAMPLE_INTERVAL_SEC}" || exit $?
	validate_pos_int "--min-samples" "${MIN_SAMPLES}" "${MIN_SAMPLES_FLOOR}" || exit $?
	validate_pos_decimal "--max-jitter-pct" "${MAX_JITTER_PCT}" || exit $?
	validate_pos_int "--max-gddr6x-temp-c" "${MAX_GDDR6X_TEMP_C}" 1 "${GDDR6X_TJMAX_C}" || exit $?
	validate_pos_int "--max-gpu-temp-c" "${MAX_GPU_TEMP_C}" 1 "${RTX3090_DIE_TJMAX_C}" || exit $?

	if [[ -n "${BENCH_CMD}" && -n "${STEP_LOG}" ]]; then die 2 "--bench-cmd and --step-log are mutually exclusive"; fi
	if [[ -n "${STEP_LOG}" && ! -r "${STEP_LOG}" ]]; then die 2 "--step-log '${STEP_LOG}' is not readable"; fi
	if ((STRICT == 1)) && [[ -z "${BENCH_CMD}" && -z "${STEP_LOG}" ]]; then die 2 "--strict requires --bench-cmd or --step-log"; fi
	if [[ "$(uname -s)" != "Linux" ]]; then die 1 "verify_oc_jitter.sh requires bare-metal Linux with NVIDIA GPUs"; fi
	if ! command -v nvidia-smi >/dev/null 2>&1; then die 1 "nvidia-smi not found"; fi

	local dmesg_ok=0 xid_before=0 dmesg_out=""
	if command -v dmesg >/dev/null 2>&1 && dmesg_out="$(dmesg 2>/dev/null)"; then
		dmesg_ok=1
		xid_before="$(grep -c 'NVRM: Xid' <<<"${dmesg_out}" || true)"
	elif ((STRICT == 1)); then
		die 1 "dmesg unavailable or unreadable (root/CAP_SYSLOG required under --strict)"
	else
		warn "dmesg unavailable or unreadable; skipping NVRM Xid check"
	fi

	local bar0_present=0
	if [[ -d "${BAR0_SYSFS_ROOT}/gpu0" ]]; then
		bar0_present=1
	elif ((STRICT == 1)); then
		die 1 "${BAR0_SYSFS_ROOT}/gpu0 not found; hadal_bar0.ko is required under --strict"
	else
		warn "${BAR0_SYSFS_ROOT}/gpu0 not found; load hadal_bar0.ko for GDDR6X junction telemetry"
	fi

	TMP_DIR="$(mktemp -d)"
	trap cleanup EXIT
	if [[ -n "${BENCH_CMD}" ]]; then
		STEP_LOG="${TMP_DIR}/steps.log"
		bash -c "${BENCH_CMD}" >"${STEP_LOG}" 2>"${TMP_DIR}/bench.err" &
		BENCH_PID="$!"
	fi

	local tlimit_supported=0 tlimit_probe=""
	if tlimit_probe="$(nvidia-smi --query-gpu=temperature.gpu.tlimit --format=csv,noheader,nounits 2>/dev/null)" &&
		printf '%s\n' "${tlimit_probe}" | grep -Eq '^[[:space:]]*-?[0-9]+[[:space:]]*$'; then
		tlimit_supported=1
	else
		warn "temperature.gpu.tlimit unavailable; enforcing die ceiling ${MAX_GPU_TEMP_C}C (T_jmax=${RTX3090_DIE_TJMAX_C}C)"
	fi

	local query_fields="index,temperature.gpu,clocks.current.memory,clocks.current.sm,power.draw,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown"
	if ((tlimit_supported == 1)); then query_fields="${query_fields},temperature.gpu.tlimit"; fi

	local peak_gpu_temp="" min_gpu_tlimit="" peak_gddr6x_temp="" throttle_events=0 smi_failures=0 samples=0
	MIN_MEM_CLK=""; MAX_MEM_CLK=""
	printf '=== [hadal] OC Jitter & BAR0 Validator (%ss, interval=%ss, jitter<=%s%%, GDDR6X<=%sC, die<=%sC, strict=%s) ===\n' \
		"${DURATION_SEC}" "${SAMPLE_INTERVAL_SEC}" "${MAX_JITTER_PCT}" "${MAX_GDDR6X_TEMP_C}" "${MAX_GPU_TEMP_C}" "${STRICT}"

	local end_epoch=$(($(date +%s) + DURATION_SEC))
	while (($(date +%s) < end_epoch)); do
		local smi_out=""
		if ! smi_out="$(nvidia-smi --query-gpu="${query_fields}" --format=csv,noheader,nounits | tr -d ' \t')"; then
			smi_failures=$((smi_failures + 1))
			printf '[hadal][FAIL] nvidia-smi telemetry query failed\n' >&2
		else
			local idx temp_gpu clk_mem clk_sm power_w hw_slow hw_therm sw_therm hw_brake tlimit
			while IFS=',' read -r idx temp_gpu clk_mem clk_sm power_w hw_slow hw_therm sw_therm hw_brake tlimit; do
				[[ -z "${idx}" ]] && continue
				if [[ "${temp_gpu}" =~ ^[0-9]+$ ]] && { [[ -z "${peak_gpu_temp}" ]] || ((temp_gpu > peak_gpu_temp)); }; then
					peak_gpu_temp="${temp_gpu}"
				fi
				if ((tlimit_supported == 1)) && [[ "${tlimit}" =~ ^-?[0-9]+$ ]] && { [[ -z "${min_gpu_tlimit}" ]] || ((tlimit < min_gpu_tlimit)); }; then
					min_gpu_tlimit="${tlimit}"
				fi
				if [[ "${clk_mem}" =~ ^[0-9]+$ ]]; then update_mem_clk_bounds "${clk_mem}"; fi
				if [[ "${hw_slow}" == "Active" || "${hw_therm}" == "Active" || "${sw_therm}" == "Active" || "${hw_brake}" == "Active" ]]; then
					throttle_events=$((throttle_events + 1))
					printf '[hadal][FAIL] GPU%s throttle: hw_slow=%s hw_therm=%s sw_therm=%s hw_brake=%s (sm=%sMHz mem=%sMHz %sW)\n' \
						"${idx}" "${hw_slow}" "${hw_therm}" "${sw_therm}" "${hw_brake}" "${clk_sm}" "${clk_mem}" "${power_w}" >&2
				fi
			done <<<"${smi_out}"
		fi
		if ((bar0_present == 1)); then
			local local_gpu tj
			for local_gpu in "${BAR0_SYSFS_ROOT}"/gpu*; do
				[[ -r "${local_gpu}/gddr6x_temp_c" ]] || continue
				tj="$(tr -d ' \t\r\n' <"${local_gpu}/gddr6x_temp_c")"
				if [[ "${tj}" =~ ^[0-9]+$ ]] && { [[ -z "${peak_gddr6x_temp}" ]] || ((tj > peak_gddr6x_temp)); }; then
					peak_gddr6x_temp="${tj}"
				fi
			done
		fi
		samples=$((samples + 1))
		sleep "${SAMPLE_INTERVAL_SEC}"
	done

	if [[ -n "${BENCH_PID}" ]] && kill -0 "${BENCH_PID}" 2>/dev/null; then
		kill "${BENCH_PID}" 2>/dev/null || true; wait "${BENCH_PID}" 2>/dev/null || true; BENCH_PID=""
	fi

	if ((smi_failures > 0)); then fail "${smi_failures} nvidia-smi telemetry query failure(s)"; fi
	if ((dmesg_ok == 1)); then
		if ! dmesg_out="$(dmesg 2>/dev/null)"; then
			fail "dmesg became unreadable during validation"
		else
			local xid_delta=$(($(grep -c 'NVRM: Xid' <<<"${dmesg_out}" || true) - xid_before))
			if ((xid_delta > 0)); then fail "${xid_delta} new NVRM Xid error(s) in dmesg"
			else ok "0 new NVRM Xid errors in dmesg"; fi
		fi
	fi

	if [[ -z "${peak_gpu_temp}" ]]; then fail "No numeric GPU die temperature samples captured"
	elif ((peak_gpu_temp > MAX_GPU_TEMP_C)); then fail "Peak GPU die ${peak_gpu_temp}C > ${MAX_GPU_TEMP_C}C (T_jmax=${RTX3090_DIE_TJMAX_C}C)"
	else ok "Peak GPU die temp: ${peak_gpu_temp}C (limit ${MAX_GPU_TEMP_C}C)"; fi

	if ((tlimit_supported == 1)); then
		if [[ -z "${min_gpu_tlimit}" ]]; then fail "No numeric temperature.gpu.tlimit samples captured"
		elif ((min_gpu_tlimit <= 0)); then fail "Minimum thermal headroom tlimit=${min_gpu_tlimit}C (at hardware limit)"
		else ok "Minimum GPU thermal headroom (tlimit): +${min_gpu_tlimit}C"; fi
	fi

	if ((bar0_present == 1)); then
		if [[ -z "${peak_gddr6x_temp}" ]]; then fail "BAR0 present at ${BAR0_SYSFS_ROOT} but no numeric gddr6x_temp_c samples"
		elif ((peak_gddr6x_temp > MAX_GDDR6X_TEMP_C)); then fail "Peak GDDR6X ${peak_gddr6x_temp}C > ${MAX_GDDR6X_TEMP_C}C (T_jmax=${GDDR6X_TJMAX_C}C)"
		else ok "Peak BAR0 GDDR6X temp: ${peak_gddr6x_temp}C (limit ${MAX_GDDR6X_TEMP_C}C)"; fi
	fi

	if ((throttle_events > 0)); then fail "Observed ${throttle_events} thermal/power-brake throttle sample(s)"
	elif [[ -z "${MIN_MEM_CLK}" || -z "${MAX_MEM_CLK}" ]]; then fail "No numeric memory clock samples across ${samples} poll(s)"
	else ok "0 throttle events across ${samples} samples (mem clk ${MIN_MEM_CLK}..${MAX_MEM_CLK} MHz)"; fi

	if [[ -n "${STEP_LOG}" ]]; then
		validate_step_jitter_log "${STEP_LOG}" "${MAX_JITTER_PCT}" "${MIN_SAMPLES}" || FAILURES=$((FAILURES + 1))
	fi
	if ((FAILURES > 0)); then
		printf '\n[hadal] ECC-clean OC validation FAILED (%d failure(s)).\n' "${FAILURES}" >&2
		exit 1
	fi
	printf '\n[hadal] ECC-clean OC validation PASSED (%ss telemetry clean).\n' "${DURATION_SEC}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then main "$@"; fi
