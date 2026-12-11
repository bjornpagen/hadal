#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# M5 bare-metal Linux 2x RTX 3090 verification & world-record ledger orchestrator.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

SERVER="" TIER="" API="chat" MODEL="Qwen4-35B-A3B" HADAL_BENCH="" OUT_DIR=""
TEACHER_MODEL="Qwen/Qwen4-35B-A3B" TEACHER_CACHE="" TEACHER_PROMPTS="" TEACHER_MAX_TOKENS="2048"
TOKENIZER_PATH="" OC_DURATION="60" OC_BENCH_CMD="" OC_STEP_LOG=""
NO_STATUS=0 SKIP_TEACHER=0 SKIP_NEEDLE=0 SKIP_OC_JITTER=0 DRY_RUN=0

usage() {
	cat <<'EOF'
Usage: run_world_record_ledger.sh --server <ip:port> --tier <A|B> [options]
  --server <ip:port>         Running hadal-server IPv4:port or localhost:port (required).
  --tier <A|B>               Weight tier: A (NVFP4/W4A16) or B (Official FP8) (required).
  --hadal-bench <path>       Path to `hadal-bench` (default: build/release/bench/hadal/hadal-bench).
  --api <chat|responses>     Endpoint for hadal-bench (default: chat).
  --model <id>               Model id (default: Qwen4-35B-A3B).
  --out-dir <dir>            Output directory (default: out/bench/world_record_<UTC>).
  --teacher-prompts <path>   Prompts corpus (.jsonl) for verify_teacher.py (required unless --skip-teacher).
  --teacher-model <hf-id>    HF BF16 teacher model/path (default: Qwen/Qwen4-35B-A3B).
  --teacher-cache <path>     Precomputed BF16 teacher oracle JSON.
  --teacher-max-tokens <n>   Max tokens per sequence for verify_teacher.py (default: 2048).
  --tokenizer-path <path>    Optional local HF Qwen4 tokenizer for needle_1m.py.
  --oc-duration <sec>        Duration for verify_oc_jitter.sh (default: 60).
  --bench-cmd <cmd>          Sustained step-latency workload forwarded to verify_oc_jitter.sh.
  --step-log <path>          Step latency log forwarded to verify_oc_jitter.sh (exclusive with --bench-cmd).
  --no-status                Pass --no-status to hadal-bench.
  --skip-teacher|--skip-needle|--skip-oc-jitter  Skip stage (recorded SKIPPED_BY_OPERATOR; marks PARTIAL).
  --dry-run                  Print unified stage command matrix without live GPU calls.
  -h, --help                 Show help and exit 0.
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
	--server) SERVER="${2:?missing --server}"; shift 2 ;;
	--tier) TIER="${2:?missing --tier}"; shift 2 ;;
	--hadal-bench) HADAL_BENCH="${2:?missing --hadal-bench}"; shift 2 ;;
	--api) API="${2:?missing --api}"; shift 2 ;;
	--model) MODEL="${2:?missing --model}"; shift 2 ;;
	--out-dir) OUT_DIR="${2:?missing --out-dir}"; shift 2 ;;
	--teacher-prompts) TEACHER_PROMPTS="${2:?missing --teacher-prompts}"; shift 2 ;;
	--teacher-model) TEACHER_MODEL="${2:?missing --teacher-model}"; shift 2 ;;
	--teacher-cache) TEACHER_CACHE="${2:?missing --teacher-cache}"; shift 2 ;;
	--teacher-max-tokens) TEACHER_MAX_TOKENS="${2:?missing --teacher-max-tokens}"; shift 2 ;;
	--tokenizer-path) TOKENIZER_PATH="${2:?missing --tokenizer-path}"; shift 2 ;;
	--oc-duration) OC_DURATION="${2:?missing --oc-duration}"; shift 2 ;;
	--bench-cmd) OC_BENCH_CMD="${2:?missing --bench-cmd}"; shift 2 ;;
	--step-log) OC_STEP_LOG="${2:?missing --step-log}"; shift 2 ;;
	--no-status) NO_STATUS=1; shift ;;
	--skip-teacher) SKIP_TEACHER=1; shift ;;
	--skip-needle) SKIP_NEEDLE=1; shift ;;
	--skip-oc-jitter) SKIP_OC_JITTER=1; shift ;;
	--dry-run) DRY_RUN=1; shift ;;
	-h | --help) usage; exit 0 ;;
	*) printf 'ERROR: unknown option %s\n' "$1" >&2; usage >&2; exit 2 ;;
	esac
done

[[ -n "${SERVER}" ]] || { printf 'ERROR: missing required --server <ip:port>\n' >&2; exit 2; }
[[ "${TIER}" == "A" || "${TIER}" == "B" ]] || { printf 'ERROR: --tier must be A or B (got "%s")\n' "${TIER}" >&2; exit 2; }
HADAL_BENCH="${HADAL_BENCH:-${REPO_ROOT}/build/release/bench/hadal/hadal-bench}"
if ((DRY_RUN == 0)) && [[ ! -x "${HADAL_BENCH}" ]]; then
	printf 'ERROR: hadal-bench not executable at %s (pass --hadal-bench PATH)\n' "${HADAL_BENCH}" >&2; exit 2
fi
if ((SKIP_TEACHER == 0)) && [[ -z "${TEACHER_PROMPTS}" ]]; then
	printf 'ERROR: --teacher-prompts <path> is required unless --skip-teacher is passed\n' >&2; exit 2
fi
if [[ -n "${OC_BENCH_CMD}" && -n "${OC_STEP_LOG}" ]]; then
	printf 'ERROR: --bench-cmd and --step-log are mutually exclusive\n' >&2; exit 2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/out/bench/world_record_${STAMP}}"
SERVER_URL="http://${SERVER}"
COMMON_BENCH_ARGS=(--server "${SERVER}" --api "${API}" --model "${MODEL}")
if ((NO_STATUS == 1)); then COMMON_BENCH_ARGS+=(--no-status); fi
FAILURES=0 SKIPPED=0 STAGE_IDX=0 STAGES_LOG="${OUT_DIR}/stages.tsv"

record_stage() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >>"${STAGES_LOG}"; }

# Single unified stage runner driving both --dry-run and live execution without duplicating commands.
stage() {
	local name="$1" artifact="$2" skip="$3" tee_log="$4" rc=0
	shift 4
	STAGE_IDX=$((STAGE_IDX + 1))
	if ((skip == 1)); then
		if ((DRY_RUN == 1)); then printf '[%d] %-19s SKIPPED_BY_OPERATOR\n' "${STAGE_IDX}" "${name}:"
		else record_stage "${name}" "SKIPPED_BY_OPERATOR" ""; SKIPPED=$((SKIPPED + 1)); fi
		return
	fi
	if ((DRY_RUN == 1)); then
		printf '[%d] %-19s' "${STAGE_IDX}" "${name}:"; printf ' %q' "$@"; printf '\n'
		return
	fi
	printf '\n=== [%d] %s ===\n' "${STAGE_IDX}" "${name}"
	if ((tee_log == 1)); then
		# Enforce pipefail inside the subshell so tee never masks a non-zero stage exit.
		(set -o pipefail; "$@" 2>&1 | tee "${artifact}") || rc=$?
	else
		"$@" || rc=$?
	fi
	if ((rc == 0)); then record_stage "${name}" "PASSED" "${artifact}"
	else record_stage "${name}" "FAILED" "${artifact}"; FAILURES=$((FAILURES + 1)); printf '[FAIL] Stage %s exited %d\n' "${name}" "${rc}" >&2; fi
}

bench_stage() {
	local name="$1" file="${OUT_DIR}/$2"
	shift 2
	stage "${name}" "${file}" 0 0 "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" "$@" --out "${file}"
}

if ((DRY_RUN == 1)); then
	printf '=== DRY RUN: M5 World-Record Ledger Plan (tier=%s server=%s out=%s) ===\n' "${TIER}" "${SERVER}" "${OUT_DIR}"
else
	mkdir -p "${OUT_DIR}"
	: >"${STAGES_LOG}"
	{
		printf 'timestamp_utc=%s\nuname=%s\ngit_commit=%s\ngit_dirty=%s\n' "${STAMP}" "$(uname -a)" \
			"$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || printf 'unknown')" \
			"$(git -C "${REPO_ROOT}" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
		if command -v nvidia-smi >/dev/null 2>&1; then
			nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,power.limit --format=csv
			nvidia-smi nvlink --status || true
		fi
	} >"${OUT_DIR}/00_hardware.txt"
	if command -v curl >/dev/null 2>&1; then
		curl -fsS --max-time 10 "${SERVER_URL}/health" >"${OUT_DIR}/00_health.json" || { printf 'ERROR: %s/health failed\n' "${SERVER_URL}" >&2; exit 1; }
	fi
fi

TEACHER_ARGS=(--tier "${TIER}" --server-url "${SERVER_URL}" --model "${MODEL}" --prompts-file "${TEACHER_PROMPTS}"
	--teacher-model "${TEACHER_MODEL}" --max-eval-tokens "${TEACHER_MAX_TOKENS}" --out "${OUT_DIR}/02_verify_teacher.json")
if [[ -n "${TEACHER_CACHE}" ]]; then TEACHER_ARGS+=(--teacher-cache "${TEACHER_CACHE}"); fi
NEEDLE_ARGS=(--server-url "${SERVER_URL}" --model "${MODEL}" --out "${OUT_DIR}/03_needle_1m.json")
if [[ -n "${TOKENIZER_PATH}" ]]; then NEEDLE_ARGS+=(--tokenizer-path "${TOKENIZER_PATH}"); fi
OC_ARGS=(--duration-sec "${OC_DURATION}" --strict)
if [[ -n "${OC_BENCH_CMD}" ]]; then OC_ARGS+=(--bench-cmd "${OC_BENCH_CMD}"); fi
if [[ -n "${OC_STEP_LOG}" ]]; then OC_ARGS+=(--step-log "${OC_STEP_LOG}"); fi

bench_stage repeat_check       01_repeat_check.json       --preset plan-m5-repeat-check
stage       verify_teacher     "${OUT_DIR}/02_verify_teacher.json" "${SKIP_TEACHER}" 0 python3 "${SCRIPT_DIR}/verify_teacher.py" "${TEACHER_ARGS[@]}"
stage       needle_1m          "${OUT_DIR}/03_needle_1m.json"      "${SKIP_NEEDLE}"  0 python3 "${SCRIPT_DIR}/needle_1m.py" "${NEEDLE_ARGS[@]}"
bench_stage cold_prefill       04_cold_prefill.json       --preset plan-m5-prefill
bench_stage prefix_cache       05_prefix_cache.json       --preset plan-m5-prefix-cache
bench_stage decode_plain_c1    06_decode_plain_c1.json    --preset lmx-c1 --workload plain
bench_stage decode_prose_c1    07_decode_prose_c1.json    --preset lmx-r1
bench_stage decode_code_c1     08_decode_code_c1.json     --preset lmx-c1
bench_stage decode_wide64_c1   09_decode_wide64_c1.json   --preset lmx-c1 --workload wide64
bench_stage decode_multistream 10_decode_multistream.json --preset plan-m5-decode
bench_stage grammar_json_c1    11_grammar_json_c1.json    --preset lmx-c1 --workload grammar-json
bench_stage grammar_tool_c1    12_grammar_tool_c1.json    --preset lmx-c1 --workload grammar-tool
stage       verify_oc_jitter   "${OUT_DIR}/13_verify_oc_jitter.log" "${SKIP_OC_JITTER}" 1 bash "${REPO_ROOT}/linux/tune/verify_oc_jitter.sh" "${OC_ARGS[@]}"

if ((DRY_RUN == 1)); then
	printf '[%d] %-19s %s/ledger.json + %s/ledger.md\n' "$((STAGE_IDX + 1))" "synthesize:" "${OUT_DIR}" "${OUT_DIR}"
	exit 0
fi

python3 - "${OUT_DIR}" "${TIER}" "${STAMP}" "${SERVER}" "${MODEL}" "${FAILURES}" "${SKIPPED}" <<'PYEOF'
import json, pathlib, sys
out_dir, tier, stamp, server, model = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
failures, skipped = int(sys.argv[6]), int(sys.argv[7])
targets = {
    "A": {"plain_c1": "420-530 tok/s", "prose_c1": "520-680 tok/s", "code_c1": "950-1,350+ tok/s", "wide64_c1": "1,800-2,500+ tok/s",
          "multi_c4": "1,600-2,200 tok/s", "multi_c64": "4,000+ tok/s", "cold_prefill": "19-25K+ tok/s", "delta_nll": "<= +0.008"},
    "B": {"plain_c1": "330-400 tok/s", "prose_c1": "400-520 tok/s", "code_c1": "700-920+ tok/s", "wide64_c1": "1,400-1,900+ tok/s",
          "multi_c4": "1,200-1,600 tok/s", "multi_c64": "tier-b c64", "cold_prefill": "18-23K+ tok/s", "delta_nll": "<= +0.004"},
}[tier]
stage_targets = {
    "repeat_check": "100% deterministic (24..1M)", "verify_teacher": targets["delta_nll"], "needle_1m": "100% exact (16K..1M)",
    "cold_prefill": targets["cold_prefill"], "prefix_cache": "50-150 ms warm TTFT",
    "decode_plain_c1": targets["plain_c1"], "decode_prose_c1": targets["prose_c1"], "decode_code_c1": targets["code_c1"],
    "decode_wide64_c1": targets["wide64_c1"], "decode_multistream": f"c4: {targets['multi_c4']}; c64: {targets['multi_c64']}",
}
stages = []
for line in (out_dir / "stages.tsv").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    name, status, art = (line.split("\t") + ["", "", ""])[:3]
    data = json.loads(pathlib.Path(art).read_text(encoding="utf-8")) if art.endswith(".json") and pathlib.Path(art).is_file() else None
    stages.append({"stage": name, "status": status, "artifact": art, "data": data})

overall = "FAILED" if failures > 0 else ("PARTIAL" if skipped > 0 else "PASSED")
ledger = {"schema_version": 1, "timestamp_utc": stamp, "status": overall, "tier": tier, "server": server, "model": model,
          "plan_targets": targets, "failures": failures, "skipped_by_operator": skipped, "stages": stages}
(out_dir / "ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

md = [f"# Qwen4-35B-A3B M5 World-Record Ledger ({stamp})", "", f"- **Verdict:** `{overall}` (failures={failures}, skipped={skipped})",
      f"- **Tier:** Tier {tier}", f"- **Server:** `{server}` (`{model}`)", "", "| Stage | Status | Key Metric | PLAN.md Target |", "|---|---|---|---|"]
for st in stages:
    name, status, data = st["stage"], st["status"], st["data"] or {}
    metric = "—"
    if name == "verify_teacher" and "delta_nll" in data: metric = f"ΔNLL={data['delta_nll']:+.6f}"
    elif name == "needle_1m" and "passed_cells" in data: metric = f"{data['passed_cells']}/{data['total_cells']} exact"
    elif name == "repeat_check" and "records" in data: metric = f"{sum(1 for r in data['records'] if r.get('status') == 'passed')}/{len(data['records'])} deterministic"
    elif name == "cold_prefill" and data.get("records"): metric = f"peak {max(r.get('prefill_tok_s', 0.0) for r in data['records']):,.1f} tok/s"
    elif name == "prefix_cache" and len(data.get("records", [])) >= 2:
        warm = [r["ttft_ms"]["p50"] for r in data["records"][1:]]
        metric = f"warm TTFT {min(warm):.2f}..{max(warm):.2f} ms"
    elif (name.startswith("decode_") or name.startswith("grammar_")) and data.get("records"):
        metric = "; ".join(f"c={r['concurrency']}: {r['decode_tok_s_best']:.1f} tok/s (ITL p50={r['itl_ms']['p50']:.2f}ms)" for r in data["records"])
    md.append(f"| `{name}` | `{status}` | {metric} | {stage_targets.get(name, '—')} |")

(out_dir / "ledger.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"\nUnified ledger written: {out_dir}/ledger.{{json,md}} (Verdict: {overall})")
PYEOF
((FAILURES == 0))
