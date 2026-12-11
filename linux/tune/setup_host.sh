#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Bare-metal Linux x86_64 host bring-up and verification for hadal on 2x RTX 3090 (sm_86, NVLink4).

set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

# Hardware topology (device/model.h) and ACPI/hugepage constants.
readonly EXPECTED_GPU_COUNT=2
readonly RTX3090_PCI_ID="10de:2204"
readonly NVLINK_LINKS_PER_CARD=4
readonly NVLINK_MAX_LINK_INDEX=$((NVLINK_LINKS_PER_CARD - 1))
readonly EXPECTED_NVLINK_ACTIVE_LINKS=$((EXPECTED_GPU_COUNT * NVLINK_LINKS_PER_CARD))
readonly REBAR_BAR1_SIZE_REGEX="16G|32G"
# C1 halt avoids core power-gating and L1/L2 flush latency on isolated worker cores.
readonly MAX_PROCESSOR_CSTATE=1
readonly HUGEPAGE_1G_KIB=1048576

# Derived 1 GiB hugepage floors from device/model.h (PLE 160,003,584x128 + embed 248,320x2048);
# SI 10^9 B divisor provides 1-2 GiB alignment headroom above exact 2^30 B pages.
readonly DECIMAL_GB_BYTES=1000000000
ceil_gb() { printf '%d\n' $((($1 + DECIMAL_GB_BYTES - 1) / DECIMAL_GB_BYTES)); }
readonly EMBED_PAGES=$(ceil_gb $((248320 * 2048 * 2)))
readonly MIN_HUGEPAGES_1G_BF16=$(($(ceil_gb $((160003584 * 128 * 2))) + EMBED_PAGES))
readonly MIN_HUGEPAGES_1G_FP8=$(($(ceil_gb $((160003584 * 128))) + EMBED_PAGES))
readonly DEFAULT_PLE_FORMAT="bf16"

readonly GRUB_FILE="/etc/default/grub"
readonly MODPROBE_FILE="/etc/modprobe.d/hadal-nvidia.conf"
readonly NODE0_CPULIST_FILE="/sys/devices/system/node/node0/cpulist"
readonly NODE0_HUGEPAGES_1G_DIR="/sys/devices/system/node/node0/hugepages/hugepages-${HUGEPAGE_1G_KIB}kB"

usage() {
	cat <<EOF
Usage: setup_host.sh [--check | --apply] [--ple-format bf16|fp8] [--hugepages-1g COUNT]
                     [--power-limit-w WATTS] [--isolcpus CPULIST]
  --check                  Verify kernel cmdline, gpu-unlock, 1 GiB hugepages, ReBAR, NVLink4, power limits (default).
  --apply                  Apply GRUB cmdline, ${MODPROBE_FILE}, persistence mode, and VBIOS-validated power limits (root).
  --ple-format FORMAT      Host PLE precision: bf16 (default, min ${MIN_HUGEPAGES_1G_BF16}) or fp8 (min ${MIN_HUGEPAGES_1G_FP8}).
  --hugepages-1g COUNT     1 GiB hugepages at boot (default: derived minimum; refuses lower values).
  --power-limit-w WATTS    Target GPU power limit validated against VBIOS [min, max] (default: card max).
  --isolcpus CPULIST       CPU list for isolcpus/nohz_full/rcu_nocbs (default: NUMA node 0 minus CPU 0).
  -h, --help               Show help and exit.
EOF
}

derive_min_hugepages_1g() {
	case "$1" in
	bf16) printf '%d\n' "${MIN_HUGEPAGES_1G_BF16}" ;;
	fp8) printf '%d\n' "${MIN_HUGEPAGES_1G_FP8}" ;;
	*) printf '[hadal] error: unsupported --ple-format %q (expected bf16 or fp8)\n' "$1" >&2; return 2 ;;
	esac
}

validate_hugepages_1g() {
	local min_pages
	min_pages="$(derive_min_hugepages_1g "$1")" || return $?
	if [[ -z "$2" ]]; then
		printf '%d\n' "${min_pages}"
		return 0
	fi
	validate_pos_int "--hugepages-1g" "$2" "${min_pages}" || return $?
	printf '%d\n' "$2"
}

validate_cpulist_syntax() {
	[[ "$1" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] && return 0
	printf '[hadal] error: invalid CPU list %q (expected e.g. 1-63)\n' "$1" >&2
	return 2
}

detect_node0_isolcpus() {
	local file="${1:-${NODE0_CPULIST_FILE}}" raw
	[[ -r "${file}" ]] || { printf '[hadal] error: cannot read %s; pass --isolcpus <list>\n' "${file}" >&2; return 1; }
	raw="$(tr -d ' \t\r\n' <"${file}")"
	if [[ -z "${raw}" || "${raw}" == "0" || "${raw}" == "0-0" ]] || ! validate_cpulist_syntax "${raw}" 2>/dev/null; then
		printf '[hadal] error: unusable NUMA node 0 cpulist %q in %s; pass --isolcpus <list>\n' "${raw}" "${file}" >&2
		return 1
	fi
	# Reserve CPU 0 for OS housekeeping and isolate the remainder of NUMA node 0 for engine workers.
	if [[ "${raw}" =~ ^0-([0-9]+)(.*)$ ]]; then
		local end="${BASH_REMATCH[1]}" rest="${BASH_REMATCH[2]}"
		if ((end == 1)); then printf '1%s\n' "${rest}"; return 0; fi
		if ((end > 1)); then printf '1-%s%s\n' "${end}" "${rest}"; return 0; fi
		printf '[hadal] error: invalid range in cpulist %q\n' "${raw}" >&2
		return 1
	elif [[ "${raw}" =~ ^0,(.+)$ ]]; then
		printf '%s\n' "${BASH_REMATCH[1]}"
		return 0
	fi
	printf '%s\n' "${raw}"
}

validate_power_limit_against_vbios() {
	local gpu_idx="$1" req="$2" pmin="$3" pdef="$4" pmax="$5"
	if ! [[ "${pmin}" =~ ^[0-9]+(\.[0-9]+)?$ && "${pdef}" =~ ^[0-9]+(\.[0-9]+)?$ && "${pmax}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
		printf '[hadal][FAIL] GPU%s: non-numeric VBIOS power limits (min=%q def=%q max=%q)\n' "${gpu_idx}" "${pmin}" "${pdef}" "${pmax}" >&2
		return 1
	fi
	if [[ -z "${req}" ]]; then
		printf '%s\n' "${pmax}"
		return 0
	fi
	if ! awk -v req="${req}" -v lo="${pmin}" -v hi="${pmax}" 'BEGIN { exit !((req+0) >= (lo+0) && (req+0) <= (hi+0)) }'; then
		printf '[hadal][FAIL] GPU%s: --power-limit-w %s W outside VBIOS [%s, %s] W (default %s W)\n' "${gpu_idx}" "${req}" "${pmin}" "${pmax}" "${pdef}" >&2
		return 1
	fi
	printf '%s\n' "${req}"
}

APPLY=0
PLE_FORMAT="${DEFAULT_PLE_FORMAT}"
HUGEPAGES_1G_ARG=""
HUGEPAGES_1G=""
POWER_LIMIT_W=""
ISOLCPUS=""
DESIRED_KPARAMS=()

configure_grub() {
	[[ -f "${GRUB_FILE}" ]] || { fail "${GRUB_FILE} not found"; return; }
	local current_line current_val="" current_tokens=() filtered=() token merged="" param
	current_line="$(grep -E '^GRUB_CMDLINE_LINUX_DEFAULT=' "${GRUB_FILE}" | tail -n 1 || true)"
	if [[ "${current_line}" =~ ^GRUB_CMDLINE_LINUX_DEFAULT=\"(.*)\"$ ]]; then current_val="${BASH_REMATCH[1]}"; fi
	if [[ -n "${current_val}" ]]; then read -r -a current_tokens <<<"${current_val}"; fi
	# Strip managed keys (and legacy contradictory amd_iommu=*) so updates remain idempotent across upgrades.
	if ((${#current_tokens[@]} > 0)); then
		for token in "${current_tokens[@]}"; do
			case "${token}" in
			iommu=* | pcie_aspm=* | amd_iommu=* | hugepagesz=* | hugepages=* | default_hugepagesz=* | \
				transparent_hugepage=* | isolcpus=* | nohz_full=* | rcu_nocbs=* | processor.max_cstate=*) ;;
			*) filtered+=("${token}") ;;
			esac
		done
	fi
	if ((${#filtered[@]} > 0)); then merged="${filtered[*]}"; fi
	for param in "${DESIRED_KPARAMS[@]}"; do merged="${merged:+${merged} }${param}"; done

	if ((APPLY == 1)); then
		cp -a "${GRUB_FILE}" "${GRUB_FILE}.hadal.bak"
		local tmp
		tmp="$(mktemp)"
		awk -v line="GRUB_CMDLINE_LINUX_DEFAULT=\"${merged}\"" '
			/^GRUB_CMDLINE_LINUX_DEFAULT=/ { print line; seen = 1; next }
			{ print }
			END { if (!seen) print line }
		' "${GRUB_FILE}" >"${tmp}"
		install -m 0644 "${tmp}" "${GRUB_FILE}"
		rm -f "${tmp}"
		if command -v update-grub >/dev/null 2>&1; then
			update-grub
		elif command -v grub2-mkconfig >/dev/null 2>&1 && [[ -f /boot/grub2/grub.cfg ]]; then
			grub2-mkconfig -o /boot/grub2/grub.cfg
		else
			warn "Updated ${GRUB_FILE}, but neither update-grub nor grub2-mkconfig found"
		fi
		ok "Updated ${GRUB_FILE} (backup ${GRUB_FILE}.hadal.bak; reboot if /proc/cmdline differs)"
	else
		printf '[hadal] Desired GRUB_CMDLINE_LINUX_DEFAULT:\n  "%s"\n' "${merged}"
	fi
}

check_cmdline() {
	[[ -r /proc/cmdline ]] || { fail "Cannot read /proc/cmdline"; return; }
	local cmdline missing=() param
	cmdline="$(cat /proc/cmdline)"
	for param in "${DESIRED_KPARAMS[@]}"; do
		[[ " ${cmdline} " == *" ${param} "* ]] || missing+=("${param}")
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
	elif [[ -f "${MODPROBE_FILE}" ]] && grep -q 'NVreg_EnableResizableBar=1' "${MODPROBE_FILE}"; then
		ok "${MODPROBE_FILE} configures NVreg_EnableResizableBar=1 and gpu_unlock pre-load"
	else
		warn "${MODPROBE_FILE} missing or incomplete (run with --apply)"
	fi
}

check_gpu_unlock() {
	[[ -r /proc/modules ]] || { warn "Cannot read /proc/modules"; return; }
	if ! awk '$1 == "gpu_unlock" || $1 == "gpu-unlock" { f = 1 } END { exit !f }' /proc/modules; then
		fail "Zagitta/gpu-unlock module NOT loaded (must load before nvidia.ko)"
		return
	fi
	ok "Zagitta/gpu-unlock kernel module is loaded"
	if command -v dmesg >/dev/null 2>&1; then
		local u_line n_line
		u_line="$(dmesg 2>/dev/null | grep -n -E 'gpu[_-]unlock' | head -n 1 | cut -d: -f1 || true)"
		n_line="$(dmesg 2>/dev/null | grep -n -E 'NVRM: loading NVIDIA' | head -n 1 | cut -d: -f1 || true)"
		if [[ -n "${u_line}" && -n "${n_line}" ]]; then
			if ((u_line < n_line)); then ok "gpu_unlock initialized before nvidia (dmesg ${u_line} < ${n_line})"
			else fail "gpu_unlock loaded AFTER nvidia (dmesg ${u_line} >= ${n_line})"; fi
		fi
	fi
}

check_hugepages() {
	[[ -d "${NODE0_HUGEPAGES_1G_DIR}" ]] || { fail "1 GiB hugepages missing (${NODE0_HUGEPAGES_1G_DIR})"; return; }
	local total free
	total="$(cat "${NODE0_HUGEPAGES_1G_DIR}/nr_hugepages")"
	free="$(cat "${NODE0_HUGEPAGES_1G_DIR}/free_hugepages")"
	if ((total >= HUGEPAGES_1G)); then
		ok "NUMA node 0: ${total} x 1 GiB hugepages (${free} free; required >= ${HUGEPAGES_1G} for ${PLE_FORMAT})"
	else
		fail "NUMA node 0 has ${total} x 1 GiB hugepages (need >= ${HUGEPAGES_1G} for ${PLE_FORMAT})"
	fi
}

check_and_tune_gpus() {
	command -v nvidia-smi >/dev/null 2>&1 || { fail "nvidia-smi not found"; return; }
	local gpu_names gpu_count
	gpu_names="$(nvidia-smi --query-gpu=name --format=csv,noheader)" || { fail "nvidia-smi failed"; return; }
	gpu_count="$(printf '%s\n' "${gpu_names}" | grep -c '[^[:space:]]' || true)"
	if ((gpu_count != EXPECTED_GPU_COUNT)); then fail "Expected ${EXPECTED_GPU_COUNT} RTX 3090 GPUs, found ${gpu_count}"
	else ok "Detected ${EXPECTED_GPU_COUNT} NVIDIA GPUs"; fi

	if command -v lspci >/dev/null 2>&1; then
		local rebar_ok=0 bdf
		while IFS= read -r bdf; do
			[[ -z "${bdf}" ]] && continue
			if lspci -vvv -s "${bdf}" | grep -Eq "Region 1: Memory .* \\[size=(${REBAR_BAR1_SIZE_REGEX})\\]"; then
				rebar_ok=$((rebar_ok + 1))
			else
				fail "GPU ${bdf} BAR1 does not match [${REBAR_BAR1_SIZE_REGEX}] (Resizable BAR inactive)"
			fi
		done < <(lspci -Dn -d "${RTX3090_PCI_ID}" | awk '{print $1}')
		if ((rebar_ok == EXPECTED_GPU_COUNT)); then ok "Resizable BAR active on all ${EXPECTED_GPU_COUNT} GPUs"; fi
	else
		warn "lspci not installed; skipping BAR1 Resizable BAR check"
	fi

	local active_links
	active_links="$(nvidia-smi nvlink --status 2>/dev/null | grep -cE "Link [0-${NVLINK_MAX_LINK_INDEX}]: [0-9]+\\.[0-9]+ GB/s" || true)"
	if ((active_links >= EXPECTED_NVLINK_ACTIVE_LINKS)); then ok "NVLink4 active (${active_links} links)"
	else fail "NVLink4 links inactive (found ${active_links}; expected ${EXPECTED_NVLINK_ACTIVE_LINKS})"; fi

	if nvidia-smi topo -m 2>/dev/null | grep -q "NV${NVLINK_LINKS_PER_CARD}"; then ok "nvidia-smi topo confirms NV${NVLINK_LINKS_PER_CARD}"
	else fail "nvidia-smi topo missing NV${NVLINK_LINKS_PER_CARD} between GPU0 and GPU1"; fi

	local power_csv
	power_csv="$(nvidia-smi --query-gpu=index,power.min_limit,power.default_limit,power.max_limit,power.limit --format=csv,noheader,nounits | tr -d ' \t')" || {
		fail "nvidia-smi failed to query GPU VBIOS power limits"; return
	}
	local gpu_indices=() gpu_targets=() power_valid=1 idx pmin pdef pmax pcur target
	while IFS=',' read -r idx pmin pdef pmax pcur; do
		[[ -z "${idx}" ]] && continue
		if target="$(validate_power_limit_against_vbios "${idx}" "${POWER_LIMIT_W}" "${pmin}" "${pdef}" "${pmax}")"; then
			gpu_indices+=("${idx}"); gpu_targets+=("${target}")
			ok "GPU${idx}: VBIOS power [${pmin}, ${pmax}]W (def=${pdef}W cur=${pcur}W target=${target}W)"
		else
			FAILURES=$((FAILURES + 1)); power_valid=0
		fi
	done <<<"${power_csv}"
	((${#gpu_indices[@]} > 0)) || { fail "nvidia-smi returned no GPU power records"; return; }

	if ((APPLY == 1)); then
		((power_valid == 1)) || { fail "Refusing to apply power limits after VBIOS range failure"; return; }
		nvidia-smi -pm 1
		local i
		for ((i = 0; i < ${#gpu_indices[@]}; ++i)); do
			nvidia-smi -i "${gpu_indices[i]}" -pl "${gpu_targets[i]}"
			ok "GPU${gpu_indices[i]}: persistence mode on, power limit ${gpu_targets[i]} W"
		done
	else
		nvidia-smi --query-gpu=index,name,persistence_mode,power.limit,power.min_limit,power.default_limit,power.max_limit,temperature.gpu --format=csv
	fi
}

main() {
	FAILURES=0
	while [[ $# -gt 0 ]]; do
		case "$1" in
		--apply) APPLY=1; shift ;;
		--check) APPLY=0; shift ;;
		--ple-format) PLE_FORMAT="${2:?missing value for --ple-format}"; shift 2 ;;
		--hugepages-1g) HUGEPAGES_1G_ARG="${2:?missing value for --hugepages-1g}"; shift 2 ;;
		--power-limit-w) POWER_LIMIT_W="${2:?missing value for --power-limit-w}"; shift 2 ;;
		--isolcpus) ISOLCPUS="${2:?missing value for --isolcpus}"; shift 2 ;;
		-h | --help) usage; exit 0 ;;
		*) printf '[hadal] error: unknown option %s\n' "$1" >&2; usage >&2; exit 2 ;;
		esac
	done

	HUGEPAGES_1G="$(validate_hugepages_1g "${PLE_FORMAT}" "${HUGEPAGES_1G_ARG}")" || exit $?
	if [[ -n "${POWER_LIMIT_W}" ]]; then validate_pos_decimal "--power-limit-w" "${POWER_LIMIT_W}" || exit $?; fi
	if [[ -n "${ISOLCPUS}" ]]; then validate_cpulist_syntax "${ISOLCPUS}" || exit $?; fi
	if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
		die 1 "setup_host.sh targets bare-metal Linux x86_64 (got $(uname -s) $(uname -m))"
	fi
	if ((APPLY == 1)) && [[ "${EUID}" -ne 0 ]]; then die 1 "--apply requires root privileges"; fi
	if [[ -z "${ISOLCPUS}" ]]; then ISOLCPUS="$(detect_node0_isolcpus)" || exit 1; fi

	# Keep iommu=pt (DMA passthrough) without contradictory amd_iommu=off.
	DESIRED_KPARAMS=(
		"iommu=pt" "pcie_aspm=off"
		"hugepagesz=1G" "hugepages=${HUGEPAGES_1G}" "default_hugepagesz=1G" "transparent_hugepage=always"
		"isolcpus=${ISOLCPUS}" "nohz_full=${ISOLCPUS}" "rcu_nocbs=${ISOLCPUS}"
		"processor.max_cstate=${MAX_PROCESSOR_CSTATE}"
	)
	printf '=== [hadal] Linux Host Setup (mode=%s, power=%s, ple=%s, 1G-pages=%s, isolcpus=%s) ===\n' \
		"$([[ ${APPLY} -eq 1 ]] && echo apply || echo check)" "${POWER_LIMIT_W:-vbios-max}" "${PLE_FORMAT}" "${HUGEPAGES_1G}" "${ISOLCPUS}"

	configure_grub; check_cmdline; configure_modprobe; check_gpu_unlock; check_hugepages; check_and_tune_gpus
	if ((FAILURES > 0)); then
		printf '\n[hadal] Host check completed with %d failure(s).\n' "${FAILURES}" >&2
		exit 1
	fi
	printf '\n[hadal] Host setup/verification passed with 0 failures.\n'
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then main "$@"; fi
