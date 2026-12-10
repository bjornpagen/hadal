#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Bare-metal Linux x86_64 host bring-up and verification for hadal on 2x RTX 3090 (sm_86, NVLink4).
# Defaults to read-only inspection (--check); pass --apply as root to write GRUB/modprobe config and apply live
# GPU persistence mode and VBIOS-validated power limits.

set -euo pipefail

# --- Published, Derived, and Configuration Constants ---

# Expected tensor-parallel GPU count.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit GPUs
# @scope host GPU topology validation
# @formula device/model.h engine::model::cards (= 2)
readonly EXPECTED_GPU_COUNT=2

# PCI vendor:device ID for NVIDIA GA102 GeForce RTX 3090.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit PCI vendor:device ID
# @scope lspci BAR1 Resizable BAR enumeration
# @source PCI SIG / NVIDIA GA102 GeForce RTX 3090 device ID table (10de:2204)
readonly RTX3090_PCI_ID="10de:2204"

# Active NVLink links exposed per RTX 3090 card over an NVLink4 bridge.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit links per GPU
# @scope NVLink4 bridge and topology check
# @source NVIDIA GA102 / GeForce RTX 3090 NVLink bridge specification (4 links per card -> NV4)
readonly NVLINK_LINKS_PER_CARD=4

# Highest zero-based NVLink link index on one RTX 3090 card.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit link index
# @scope nvidia-smi nvlink status parsing
# @formula NVLINK_LINKS_PER_CARD - 1 (= 3)
readonly NVLINK_MAX_LINK_INDEX=$((NVLINK_LINKS_PER_CARD - 1))

# Total trained NVLink link entries expected across both GPUs.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit links
# @scope dual-card NVLink4 readiness check
# @formula EXPECTED_GPU_COUNT * NVLINK_LINKS_PER_CARD (= 8)
readonly EXPECTED_NVLINK_ACTIVE_LINKS=$((EXPECTED_GPU_COUNT * NVLINK_LINKS_PER_CARD))

# Valid Resizable BAR BAR1 aperture sizes for a 24 GiB RTX 3090 (non-ReBAR default is 256M).
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit BAR1 aperture size regex
# @scope lspci BAR1 Resizable BAR verification
# @source PCIe Resizable BAR capability for 24 GiB GA102 VRAM (32G full aperture or 16G BIOS cap)
readonly REBAR_BAR1_SIZE_REGEX="16G|32G"

# Maximum ACPI processor C-state on isolated cores (C1 halt avoids core power-gating and cache flush latency).
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit ACPI C-state level
# @scope kernel boot parameter processor.max_cstate
# @source ACPI Processor Power States specification (C1 = halt without L1/L2 flush)
readonly MAX_PROCESSOR_CSTATE=1

# Linux x86_64 1 GiB hugepage sysfs granule in KiB.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit KiB
# @scope sysfs 1 GiB hugetlbfs pool path
# @source Linux x86_64 1 GiB hugepage sysfs ABI (hugepages-1048576kB = 1024 * 1024 KiB)
readonly HUGEPAGE_1G_KIB=1048576

# Qwen4-35B-A3B padded PLE table row count from device/model.h.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit rows
# @scope 1 GiB hugepage minimum derivation
# @formula device/model.h engine::model::ple_total_rows (= 160,003,584)
readonly MODEL_PLE_TOTAL_ROWS=160003584

# Qwen4-35B-A3B PLE per-head dimension from device/model.h.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit elements
# @scope 1 GiB hugepage minimum derivation
# @formula device/model.h engine::model::ple_head_dim (= 128)
readonly MODEL_PLE_HEAD_DIM=128

# Qwen4-35B-A3B vocabulary row count from device/model.h.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit rows
# @scope 1 GiB hugepage minimum derivation
# @formula device/model.h engine::model::vocab (= 248,320)
readonly MODEL_VOCAB=248320

# Qwen4-35B-A3B hidden dimension from device/model.h.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit elements
# @scope 1 GiB hugepage minimum derivation
# @formula device/model.h engine::model::hidden (= 2,048)
readonly MODEL_HIDDEN=2048

# Element byte width for BF16 tensors.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit bytes per element
# @scope host table byte sizing
# @source IEEE / bfloat16 16-bit storage format (2 bytes)
readonly BF16_ELEMENT_BYTES=2

# Element byte width for FP8 E4M3 tensors.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit bytes per element
# @scope host table byte sizing
# @source OCP FP8 E4M3 8-bit storage format (1 byte)
readonly FP8_ELEMENT_BYTES=1

# SI gigabyte divisor (10^9 B < 2^30 B) used for conservative 1 GiB hugepage ceiling bounds.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit bytes per GB
# @scope conservative 1 GiB hugepage page-count rounding (yields 1-2 extra GiB headroom over exact 2^30 B)
# @source SI decimal gigabyte definition (10^9 bytes)
readonly DECIMAL_GB_BYTES=1000000000

# Host BF16 PLE table byte size from device/model.h.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit bytes
# @scope BF16 PLE 1 GiB hugepage reservation
# @formula MODEL_PLE_TOTAL_ROWS * MODEL_PLE_HEAD_DIM * BF16_ELEMENT_BYTES (= 40,960,917,504 B)
readonly PLE_HOST_BYTES_BF16=$((MODEL_PLE_TOTAL_ROWS * MODEL_PLE_HEAD_DIM * BF16_ELEMENT_BYTES))

# Host FP8 PLE table byte size from device/model.h.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit bytes
# @scope FP8 PLE 1 GiB hugepage reservation
# @formula MODEL_PLE_TOTAL_ROWS * MODEL_PLE_HEAD_DIM * FP8_ELEMENT_BYTES (= 20,480,458,752 B)
readonly PLE_HOST_BYTES_FP8=$((MODEL_PLE_TOTAL_ROWS * MODEL_PLE_HEAD_DIM * FP8_ELEMENT_BYTES))

# Host BF16 embed_tokens table byte size from device/model.h.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit bytes
# @scope embedding + DMA staging 1 GiB hugepage reservation
# @formula MODEL_VOCAB * MODEL_HIDDEN * BF16_ELEMENT_BYTES (= 1,017,118,720 B)
readonly EMBED_HOST_BYTES=$((MODEL_VOCAB * MODEL_HIDDEN * BF16_ELEMENT_BYTES))

# Minimum 1 GiB hugepages for BF16 PLE table (ceil 40.96 GB -> 41 pages; covers 38.15 GiB exact + alignment headroom).
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit 1 GiB hugepages
# @scope --ple-format bf16 hugepage minimum
# @formula ceil(PLE_HOST_BYTES_BF16 / DECIMAL_GB_BYTES) (= 41)
readonly HUGEPAGES_1G_PLE_BF16=$(((PLE_HOST_BYTES_BF16 + DECIMAL_GB_BYTES - 1) / DECIMAL_GB_BYTES))

# Minimum 1 GiB hugepages for FP8 PLE table (ceil 20.48 GB -> 21 pages; covers 19.07 GiB exact + alignment headroom).
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit 1 GiB hugepages
# @scope --ple-format fp8 hugepage minimum
# @formula ceil(PLE_HOST_BYTES_FP8 / DECIMAL_GB_BYTES) (= 21)
readonly HUGEPAGES_1G_PLE_FP8=$(((PLE_HOST_BYTES_FP8 + DECIMAL_GB_BYTES - 1) / DECIMAL_GB_BYTES))

# Minimum 1 GiB hugepages for BF16 embed_tokens (1 page for 0.95 GiB) + DMA staging/WC rings (1 page).
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit 1 GiB hugepages
# @scope host embedding and staging ring hugepage reservation
# @formula ceil(EMBED_HOST_BYTES / DECIMAL_GB_BYTES) (= 2: 1 page embed_tokens + 1 page staging/WC rings)
readonly HUGEPAGES_1G_EMBED_AND_RINGS=$(((EMBED_HOST_BYTES + DECIMAL_GB_BYTES - 1) / DECIMAL_GB_BYTES))

# Derived minimum 1 GiB hugepage count for --ple-format bf16.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit 1 GiB hugepages
# @scope default --ple-format bf16 reservation and lower bound
# @formula HUGEPAGES_1G_PLE_BF16 + HUGEPAGES_1G_EMBED_AND_RINGS (= 43)
readonly MIN_HUGEPAGES_1G_BF16=$((HUGEPAGES_1G_PLE_BF16 + HUGEPAGES_1G_EMBED_AND_RINGS))

# Derived minimum 1 GiB hugepage count for --ple-format fp8.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit 1 GiB hugepages
# @scope --ple-format fp8 reservation and lower bound
# @formula HUGEPAGES_1G_PLE_FP8 + HUGEPAGES_1G_EMBED_AND_RINGS (= 23)
readonly MIN_HUGEPAGES_1G_FP8=$((HUGEPAGES_1G_PLE_FP8 + HUGEPAGES_1G_EMBED_AND_RINGS))

# Default PLE host storage precision format (lossless BF16).
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit format name
# @scope default --ple-format selection
# @source Qwen4-35B-A3B default Tier A lossless BF16 host PLE configuration
readonly DEFAULT_PLE_FORMAT="bf16"

# System GRUB defaults configuration path.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit filesystem path
# @scope GRUB kernel boot command-line updates
# @source GNU GRUB 2 /etc/default/grub configuration path
readonly GRUB_FILE="/etc/default/grub"

# Modprobe configuration file enforcing gpu_unlock pre-load and NVIDIA Resizable BAR.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit filesystem path
# @scope kernel module ordering and parameters
# @source Linux kmod modprobe.d(5) directory (/etc/modprobe.d/hadal-nvidia.conf)
readonly MODPROBE_FILE="/etc/modprobe.d/hadal-nvidia.conf"

# Linux sysfs NUMA node 0 CPU list path.
# @limitKind published
# @owner linux/tune/setup_host.sh
# @unit filesystem path
# @scope NUMA node 0 CPU isolation auto-discovery
# @source Linux kernel sysfs NUMA ABI (/sys/devices/system/node/node0/cpulist)
readonly NODE0_CPULIST_FILE="/sys/devices/system/node/node0/cpulist"

# Linux sysfs NUMA node 0 1 GiB hugepage pool directory.
# @limitKind derived
# @owner linux/tune/setup_host.sh
# @unit filesystem path
# @scope NUMA node 0 1 GiB hugepage reservation check
# @formula /sys/devices/system/node/node0/hugepages/hugepages-${HUGEPAGE_1G_KIB}kB
readonly NODE0_HUGEPAGES_1G_DIR="/sys/devices/system/node/node0/hugepages/hugepages-${HUGEPAGE_1G_KIB}kB"

# --- Pure Helpers ---

usage() {
	cat <<EOF
Usage: setup_host.sh [--check | --apply] [--ple-format bf16|fp8] [--hugepages-1g COUNT]
                     [--power-limit-w WATTS] [--isolcpus CPULIST]

Options:
  --check                  Verify kernel cmdline, gpu-unlock, 1 GiB hugepages, ReBAR, NVLink4, and GPU VBIOS power limits (default).
  --apply                  Apply GRUB kernel cmdline, ${MODPROBE_FILE}, persistence mode, and VBIOS-validated GPU power limits (root).
  --ple-format FORMAT      Host PLE precision format: bf16 (default, min ${MIN_HUGEPAGES_1G_BF16} x 1 GiB pages) or fp8 (min ${MIN_HUGEPAGES_1G_FP8} x 1 GiB pages).
  --hugepages-1g COUNT     Number of 1 GiB hugepages to reserve at boot (default: derived minimum for --ple-format; refuses values below minimum).
  --power-limit-w WATTS    Target GPU power limit in watts; validated per card against VBIOS [power.min_limit, power.max_limit] (default: each card's reported power.max_limit).
  --isolcpus CPULIST       Explicit CPU list for isolcpus/nohz_full/rcu_nocbs (default: auto-detect NUMA node 0 minus CPU 0; fails closed if unreadable).
  -h, --help               Show this help text and exit.
EOF
}

derive_min_hugepages_1g() {
	local fmt="$1"
	case "${fmt}" in
	bf16)
		printf '%d\n' "${MIN_HUGEPAGES_1G_BF16}"
		;;
	fp8)
		printf '%d\n' "${MIN_HUGEPAGES_1G_FP8}"
		;;
	*)
		printf '[hadal] error: unsupported --ple-format %q (expected bf16 or fp8)\n' "${fmt}" >&2
		return 2
		;;
	esac
}

validate_hugepages_1g() {
	local fmt="$1"
	local requested="$2"
	local min_pages
	min_pages="$(derive_min_hugepages_1g "${fmt}")" || return $?
	if [[ -z "${requested}" ]]; then
		printf '%d\n' "${min_pages}"
		return 0
	fi
	if ! [[ "${requested}" =~ ^[0-9]+$ ]]; then
		printf '[hadal] error: --hugepages-1g must be a non-negative integer (got %q)\n' "${requested}" >&2
		return 2
	fi
	if ((requested < min_pages)); then
		printf '[hadal] error: --hugepages-1g %s is below derived minimum %d for --ple-format %s\n' \
			"${requested}" "${min_pages}" "${fmt}" >&2
		return 2
	fi
	printf '%d\n' "${requested}"
}

validate_positive_decimal() {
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

validate_cpulist_syntax() {
	local cpulist="$1"
	if ! [[ "${cpulist}" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
		printf '[hadal] error: invalid CPU list %q (expected comma-separated CPUs or ranges, e.g. 1-63)\n' "${cpulist}" >&2
		return 2
	fi
}

detect_node0_isolcpus() {
	local cpulist_file="${1:-${NODE0_CPULIST_FILE}}"
	if [[ ! -r "${cpulist_file}" ]]; then
		printf '[hadal] error: cannot read %s to auto-detect NUMA node 0 CPUs; pass --isolcpus <list> explicitly\n' \
			"${cpulist_file}" >&2
		return 1
	fi
	local raw
	raw="$(tr -d ' \t\r\n' <"${cpulist_file}")"
	if [[ -z "${raw}" ]] || ! [[ "${raw}" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
		printf '[hadal] error: unreadable or malformed NUMA node 0 cpulist %q in %s; pass --isolcpus <list> explicitly\n' \
			"${raw}" "${cpulist_file}" >&2
		return 1
	fi
	# Reserve CPU 0 for OS housekeeping and isolate the remainder of NUMA node 0 for engine worker threads.
	if [[ "${raw}" == "0" || "${raw}" == "0-0" ]]; then
		printf '[hadal] error: NUMA node 0 cpulist %q has no worker CPUs after reserving CPU 0; pass --isolcpus <list> explicitly\n' \
			"${raw}" >&2
		return 1
	fi
	if [[ "${raw}" =~ ^0-([0-9]+)(.*)$ ]]; then
		local end="${BASH_REMATCH[1]}"
		local rest="${BASH_REMATCH[2]}"
		if ((end == 1)); then
			printf '1%s\n' "${rest}"
			return 0
		elif ((end > 1)); then
			printf '1-%s%s\n' "${end}" "${rest}"
			return 0
		fi
		printf '[hadal] error: invalid range in NUMA node 0 cpulist %q; pass --isolcpus <list> explicitly\n' "${raw}" >&2
		return 1
	elif [[ "${raw}" =~ ^0,(.+)$ ]]; then
		printf '%s\n' "${BASH_REMATCH[1]}"
		return 0
	fi
	printf '%s\n' "${raw}"
}

validate_power_limit_against_vbios() {
	local gpu_idx="$1"
	local requested="$2"
	local pmin="$3"
	local pdef="$4"
	local pmax="$5"

	if ! [[ "${pmin}" =~ ^[0-9]+(\.[0-9]+)?$ && "${pdef}" =~ ^[0-9]+(\.[0-9]+)?$ && "${pmax}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
		printf '[hadal][FAIL] GPU%s: nvidia-smi did not report numeric VBIOS power limits (min=%q default=%q max=%q)\n' \
			"${gpu_idx}" "${pmin}" "${pdef}" "${pmax}" >&2
		return 1
	fi

	if [[ -z "${requested}" ]]; then
		printf '%s\n' "${pmax}"
		return 0
	fi

	if ! awk -v req="${requested}" -v lo="${pmin}" -v hi="${pmax}" \
		'BEGIN { exit !((req + 0.0) >= (lo + 0.0) && (req + 0.0) <= (hi + 0.0)) }'; then
		printf '[hadal][FAIL] GPU%s: requested --power-limit-w %s W is outside VBIOS-reported range [%s, %s] W (default %s W)\n' \
			"${gpu_idx}" "${requested}" "${pmin}" "${pmax}" "${pdef}" >&2
		return 1
	fi

	printf '%s\n' "${requested}"
}

# --- Host Operations ---

APPLY=0
PLE_FORMAT="${DEFAULT_PLE_FORMAT}"
HUGEPAGES_1G_ARG=""
HUGEPAGES_1G=""
POWER_LIMIT_W=""
ISOLCPUS=""
DESIRED_KPARAMS=()
FAILURES=0

ok() { printf '[hadal][OK]   %s\n' "$1"; }
warn() { printf '[hadal][WARN] %s\n' "$1"; }
fail() {
	printf '[hadal][FAIL] %s\n' "$1" >&2
	FAILURES=$((FAILURES + 1))
}

configure_grub() {
	if [[ ! -f "${GRUB_FILE}" ]]; then
		fail "${GRUB_FILE} not found; cannot configure kernel boot parameters"
		return
	fi
	local current_line=""
	current_line="$(grep -E '^GRUB_CMDLINE_LINUX_DEFAULT=' "${GRUB_FILE}" | tail -n 1 || true)"
	local current_val=""
	if [[ "${current_line}" =~ ^GRUB_CMDLINE_LINUX_DEFAULT=\"(.*)\"$ ]]; then
		current_val="${BASH_REMATCH[1]}"
	fi

	# Strip any existing copies of keys we manage so updates stay idempotent.
	local current_tokens=()
	if [[ -n "${current_val}" ]]; then
		read -r -a current_tokens <<<"${current_val}"
	fi
	local filtered=()
	local token
	if ((${#current_tokens[@]} > 0)); then
		for token in "${current_tokens[@]}"; do
			case "${token}" in
			iommu=* | pcie_aspm=* | amd_iommu=* | hugepagesz=* | hugepages=* | default_hugepagesz=* | \
				transparent_hugepage=* | isolcpus=* | nohz_full=* | rcu_nocbs=* | processor.max_cstate=*)
				continue
				;;
			*)
				filtered+=("${token}")
				;;
			esac
		done
	fi

	local merged=""
	if ((${#filtered[@]} > 0)); then
		merged="${filtered[*]}"
	fi
	local param
	for param in "${DESIRED_KPARAMS[@]}"; do
		merged="${merged:+${merged} }${param}"
	done

	if ((APPLY == 1)); then
		cp -a "${GRUB_FILE}" "${GRUB_FILE}.hadal.bak"
		local tmp
		tmp="$(mktemp)"
		awk -v newline="GRUB_CMDLINE_LINUX_DEFAULT=\"${merged}\"" '
			BEGIN { replaced = 0 }
			/^GRUB_CMDLINE_LINUX_DEFAULT=/ { print newline; replaced = 1; next }
			{ print }
			END { if (!replaced) print newline }
		' "${GRUB_FILE}" >"${tmp}"
		install -m 0644 "${tmp}" "${GRUB_FILE}"
		rm -f "${tmp}"
		if command -v update-grub >/dev/null 2>&1; then
			update-grub
		elif command -v grub2-mkconfig >/dev/null 2>&1 && [[ -f /boot/grub2/grub.cfg ]]; then
			grub2-mkconfig -o /boot/grub2/grub.cfg
		else
			warn "GRUB config updated in ${GRUB_FILE}, but neither update-grub nor grub2-mkconfig was found"
		fi
		ok "Updated ${GRUB_FILE} (backup at ${GRUB_FILE}.hadal.bak; reboot required if live /proc/cmdline differs)"
	else
		printf '[hadal] Desired GRUB_CMDLINE_LINUX_DEFAULT:\n  "%s"\n' "${merged}"
	fi
}

check_cmdline() {
	if [[ ! -r /proc/cmdline ]]; then
		fail "Cannot read /proc/cmdline"
		return
	fi
	local cmdline
	cmdline="$(cat /proc/cmdline)"
	local missing=()
	local param
	for param in "${DESIRED_KPARAMS[@]}"; do
		if [[ " ${cmdline} " != *" ${param} "* ]]; then
			missing+=("${param}")
		fi
	done
	if ((${#missing[@]} == 0)); then
		ok "Live /proc/cmdline has all required bare-metal parameters"
	else
		warn "Live /proc/cmdline missing: ${missing[*]}"
	fi
}

configure_modprobe() {
	local desired
	desired="$(cat <<'EOF'
# SPDX-License-Identifier: AGPL-3.0-only
# Load Zagitta/gpu-unlock before nvidia so GA102 GSP firmware unlocks full-rate BF16->FP32 tensor cores.
softdep nvidia pre: gpu_unlock
options nvidia NVreg_EnableResizableBar=1
EOF
)"
	if ((APPLY == 1)); then
		printf '%s\n' "${desired}" >"${MODPROBE_FILE}"
		chmod 0644 "${MODPROBE_FILE}"
		ok "Wrote ${MODPROBE_FILE} (gpu_unlock pre-load + NVreg_EnableResizableBar=1)"
	else
		if [[ -f "${MODPROBE_FILE}" ]] && grep -q 'NVreg_EnableResizableBar=1' "${MODPROBE_FILE}"; then
			ok "${MODPROBE_FILE} configures NVreg_EnableResizableBar=1 and gpu_unlock pre-load"
		else
			warn "${MODPROBE_FILE} missing or incomplete (run with --apply)"
		fi
	fi
}

check_gpu_unlock() {
	if ! [[ -r /proc/modules ]]; then
		warn "Cannot read /proc/modules to inspect Zagitta/gpu-unlock status"
		return
	fi
	if awk '$1 == "gpu_unlock" || $1 == "gpu-unlock" { found = 1 } END { exit !found }' /proc/modules; then
		ok "Zagitta/gpu-unlock kernel module is loaded"
		if command -v dmesg >/dev/null 2>&1; then
			local unlock_line nvidia_line
			unlock_line="$(dmesg 2>/dev/null | grep -n -E 'gpu[_-]unlock' | head -n 1 | cut -d: -f1 || true)"
			nvidia_line="$(dmesg 2>/dev/null | grep -n -E 'NVRM: loading NVIDIA' | head -n 1 | cut -d: -f1 || true)"
			if [[ -n "${unlock_line}" && -n "${nvidia_line}" ]]; then
				if ((unlock_line < nvidia_line)); then
					ok "Verified gpu_unlock initialized before nvidia (dmesg line ${unlock_line} < ${nvidia_line})"
				else
					fail "gpu_unlock loaded AFTER nvidia (dmesg line ${unlock_line} >= ${nvidia_line}); must load before nvidia"
				fi
			fi
		fi
	else
		fail "Zagitta/gpu-unlock module is NOT loaded (install and load before nvidia.ko for full-rate sm_86 tensor cores)"
	fi
}

check_hugepages() {
	if [[ ! -d "${NODE0_HUGEPAGES_1G_DIR}" ]]; then
		fail "1 GiB hugepages not active in sysfs (${NODE0_HUGEPAGES_1G_DIR} missing)"
		return
	fi
	local total free
	total="$(cat "${NODE0_HUGEPAGES_1G_DIR}/nr_hugepages")"
	free="$(cat "${NODE0_HUGEPAGES_1G_DIR}/free_hugepages")"
	if ((total >= HUGEPAGES_1G)); then
		ok "NUMA node 0 has ${total} x 1 GiB hugepages reserved (${free} free; required >= ${HUGEPAGES_1G} for --ple-format ${PLE_FORMAT})"
	else
		fail "NUMA node 0 has only ${total} x 1 GiB hugepages (need >= ${HUGEPAGES_1G} for --ple-format ${PLE_FORMAT})"
	fi
}

check_and_tune_gpus() {
	if ! command -v nvidia-smi >/dev/null 2>&1; then
		fail "nvidia-smi not found"
		return
	fi

	local gpu_names
	if ! gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader)"; then
		fail "nvidia-smi failed to enumerate GPUs"
		return
	fi
	local gpu_count
	gpu_count="$(printf '%s\n' "${gpu_names}" | grep -c '[^[:space:]]' || true)"
	if ((gpu_count != EXPECTED_GPU_COUNT)); then
		fail "Expected exactly ${EXPECTED_GPU_COUNT} RTX 3090 GPUs, found ${gpu_count}"
	else
		ok "Detected ${EXPECTED_GPU_COUNT} NVIDIA GPUs"
	fi

	if command -v lspci >/dev/null 2>&1; then
		local rebar_ok=0
		local bdf
		while IFS= read -r bdf; do
			[[ -z "${bdf}" ]] && continue
			if lspci -vvv -s "${bdf}" | grep -Eq "Region 1: Memory .* \\[size=(${REBAR_BAR1_SIZE_REGEX})\\]"; then
				rebar_ok=$((rebar_ok + 1))
			else
				fail "GPU ${bdf} BAR1 does not match [${REBAR_BAR1_SIZE_REGEX}] (Resizable BAR disabled in BIOS or NVreg_EnableResizableBar=1 not active)"
			fi
		done < <(lspci -Dn -d "${RTX3090_PCI_ID}" | awk '{print $1}')
		if ((rebar_ok == EXPECTED_GPU_COUNT)); then
			ok "Resizable BAR active on all ${EXPECTED_GPU_COUNT} RTX 3090 cards (BAR1 matches ${REBAR_BAR1_SIZE_REGEX})"
		fi
	else
		warn "lspci not installed; skipping BAR1 Resizable BAR check"
	fi

	local active_links
	active_links="$(nvidia-smi nvlink --status 2>/dev/null | grep -cE "Link [0-${NVLINK_MAX_LINK_INDEX}]: [0-9]+\\.[0-9]+ GB/s" || true)"
	if ((active_links >= EXPECTED_NVLINK_ACTIVE_LINKS)); then
		ok "NVLink4 bridge active (${active_links} trained links reported across ${EXPECTED_GPU_COUNT} cards)"
	else
		fail "NVLink4 links missing or inactive (found ${active_links} trained links; expected ${EXPECTED_NVLINK_ACTIVE_LINKS})"
	fi

	if nvidia-smi topo -m 2>/dev/null | grep -q "NV${NVLINK_LINKS_PER_CARD}"; then
		ok "nvidia-smi topo confirms NV${NVLINK_LINKS_PER_CARD} P2P topology"
	else
		fail "nvidia-smi topo does not report NV${NVLINK_LINKS_PER_CARD} between GPU0 and GPU1"
	fi

	# Query each GPU's VBIOS power limits rather than guessing fixed watt bounds.
	local power_csv
	if ! power_csv="$(nvidia-smi --query-gpu=index,power.min_limit,power.default_limit,power.max_limit,power.limit --format=csv,noheader,nounits)"; then
		fail "nvidia-smi failed to query GPU VBIOS power limits"
		return
	fi

	local gpu_indices=()
	local gpu_targets=()
	local power_valid=1
	local idx pmin pdef pmax pcur target
	while IFS=',' read -r idx pmin pdef pmax pcur; do
		idx="${idx//[[:space:]]/}"
		pmin="${pmin//[[:space:]]/}"
		pdef="${pdef//[[:space:]]/}"
		pmax="${pmax//[[:space:]]/}"
		pcur="${pcur//[[:space:]]/}"
		[[ -z "${idx}" ]] && continue

		if target="$(validate_power_limit_against_vbios "${idx}" "${POWER_LIMIT_W}" "${pmin}" "${pdef}" "${pmax}")"; then
			gpu_indices+=("${idx}")
			gpu_targets+=("${target}")
			ok "GPU${idx}: VBIOS power limits min=${pmin}W default=${pdef}W max=${pmax}W (current=${pcur}W, target=${target}W)"
		else
			FAILURES=$((FAILURES + 1))
			power_valid=0
		fi
	done <<<"${power_csv}"

	if ((${#gpu_indices[@]} == 0)); then
		fail "nvidia-smi returned no GPU power-limit records"
		return
	fi

	if ((APPLY == 1)); then
		if ((power_valid == 0)); then
			fail "Refusing to apply GPU power limits because one or more GPUs failed VBIOS range validation"
			return
		fi
		nvidia-smi -pm 1
		local i
		for ((i = 0; i < ${#gpu_indices[@]}; ++i)); do
			nvidia-smi -i "${gpu_indices[i]}" -pl "${gpu_targets[i]}"
			ok "GPU${gpu_indices[i]}: enabled persistence mode and applied VBIOS-validated power limit ${gpu_targets[i]} W"
		done
	else
		nvidia-smi --query-gpu=index,name,persistence_mode,power.limit,power.min_limit,power.default_limit,power.max_limit,temperature.gpu --format=csv
	fi
}

main() {
	while [[ $# -gt 0 ]]; do
		case "$1" in
		--apply)
			APPLY=1
			shift
			;;
		--check)
			APPLY=0
			shift
			;;
		--ple-format)
			PLE_FORMAT="${2:?missing value for --ple-format}"
			shift 2
			;;
		--hugepages-1g)
			HUGEPAGES_1G_ARG="${2:?missing value for --hugepages-1g}"
			shift 2
			;;
		--power-limit-w)
			POWER_LIMIT_W="${2:?missing value for --power-limit-w}"
			shift 2
			;;
		--isolcpus)
			ISOLCPUS="${2:?missing value for --isolcpus}"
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

	HUGEPAGES_1G="$(validate_hugepages_1g "${PLE_FORMAT}" "${HUGEPAGES_1G_ARG}")" || exit $?

	if [[ -n "${POWER_LIMIT_W}" ]]; then
		validate_positive_decimal "--power-limit-w" "${POWER_LIMIT_W}" || exit $?
	fi

	if [[ -n "${ISOLCPUS}" ]]; then
		validate_cpulist_syntax "${ISOLCPUS}" || exit $?
	fi

	if [[ "$(uname -s)" != "Linux" ]] || [[ "$(uname -m)" != "x86_64" ]]; then
		printf '[hadal] error: setup_host.sh targets bare-metal Linux x86_64 (got %s %s)\n' "$(uname -s)" "$(uname -m)" >&2
		exit 1
	fi

	if ((APPLY == 1)) && [[ "${EUID}" -ne 0 ]]; then
		printf '[hadal] error: --apply requires root privileges\n' >&2
		exit 1
	fi

	if [[ -z "${ISOLCPUS}" ]]; then
		ISOLCPUS="$(detect_node0_isolcpus)" || exit 1
	fi

	DESIRED_KPARAMS=(
		"iommu=pt"
		"pcie_aspm=off"
		"amd_iommu=off"
		"hugepagesz=1G"
		"hugepages=${HUGEPAGES_1G}"
		"default_hugepagesz=1G"
		"transparent_hugepage=always"
		"isolcpus=${ISOLCPUS}"
		"nohz_full=${ISOLCPUS}"
		"rcu_nocbs=${ISOLCPUS}"
		"processor.max_cstate=${MAX_PROCESSOR_CSTATE}"
	)

	local power_desc="${POWER_LIMIT_W:-vbios-max}"
	printf '=== [hadal] Bare-Metal Linux Host Setup (mode=%s, power=%s, ple=%s, 1G-hugepages=%s, isolcpus=%s) ===\n' \
		"$([[ ${APPLY} -eq 1 ]] && echo apply || echo check)" "${power_desc}" "${PLE_FORMAT}" "${HUGEPAGES_1G}" "${ISOLCPUS}"

	configure_grub
	check_cmdline
	configure_modprobe
	check_gpu_unlock
	check_hugepages
	check_and_tune_gpus

	if ((FAILURES > 0)); then
		printf '\n[hadal] Host check completed with %d failure(s).\n' "${FAILURES}" >&2
		exit 1
	fi
	printf '\n[hadal] Host setup/verification passed with 0 failures.\n'
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
	main "$@"
fi
