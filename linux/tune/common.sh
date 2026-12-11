# SPDX-License-Identifier: AGPL-3.0-only
# Shared logging, failure tracking, and numeric validation helpers for linux/tune scripts.

FAILURES="${FAILURES:-0}"

ok() { printf '[hadal][OK]   %s\n' "$1"; }
warn() { printf '[hadal][WARN] %s\n' "$1" >&2; }
fail() {
	printf '[hadal][FAIL] %s\n' "$1" >&2
	FAILURES=$((FAILURES + 1))
}
die() {
	local code="$1"
	shift
	printf '[hadal] error: %s\n' "$*" >&2
	exit "${code}"
}

validate_pos_int() {
	local flag_name="$1" value="$2" min_val="$3" max_val="${4:-}"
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
	local flag_name="$1" value="$2"
	if ! [[ "${value}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
		printf '[hadal] error: %s must be a positive number (got %q)\n' "${flag_name}" "${value}" >&2
		return 2
	fi
	if ! awk -v v="${value}" 'BEGIN { exit !((v + 0.0) > 0.0) }'; then
		printf '[hadal] error: %s must be > 0 (got %q)\n' "${flag_name}" "${value}" >&2
		return 2
	fi
}
