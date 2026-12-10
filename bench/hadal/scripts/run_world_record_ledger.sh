#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
#
# Full M5 Bare-Metal Linux 2x RTX 3090 (NVLink4) Verification & World-Record Ledger Orchestrator.
# Runs:
#   1. Deterministic T=0 repeat-check (24..1,048,576 tokens)
#   2. Official HF Qwen/Qwen4-35B-A3B BF16 teacher NLL/KL parity gate (verify_teacher.py)
#   3. 1,048,576-token Needle-in-a-Haystack 4x3 recall gate (needle_1m.py)
#   4. Cold Prefill ladder (1K, 10K, 64K, 128K, 512K, 1M)
#   5. Warm Prefix-Cache multi-turn coding-agent TTFT
#   6. Decode workloads: plain c1, prose c1 (LMX R1), code c1 (LMX C1), Wide-64 code edit,
#      multi-stream c=1,2,4,16,64, Grammar Jump-Forward (strict JSON + forced tool call)
#   7. ECC-clean OC jitter & BAR0 GDDR6X thermal validator (linux/tune/verify_oc_jitter.sh)
# Writes one unified timestamped JSON + Markdown ledger comparing results against PLAN.md §0.3 bars.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

SERVER=""
TIER=""
API="chat"
MODEL="Qwen4-35B-A3B"
HADAL_BENCH=""
OUT_DIR=""
TEACHER_MODEL="Qwen/Qwen4-35B-A3B"
TEACHER_CACHE=""
TEACHER_PROMPTS=""
TEACHER_MAX_TOKENS="2048"
TOKENIZER_PATH=""
OC_DURATION="60"
NO_STATUS=0
SKIP_TEACHER=0
SKIP_NEEDLE=0
SKIP_OC_JITTER=0
DRY_RUN=0

usage() {
	cat <<'EOF'
Usage: run_world_record_ledger.sh --server <ip:port> --tier <A|B> [options]

Required:
  --server <ip:port>           Running hadal-server IPv4:port or localhost:port.
  --tier <A|B>                 Compile-time weight tier (A: NVFP4/W4A16, B: Official FP8).

Options:
  --hadal-bench <path>         Path to built `hadal-bench` binary (default: build/release/bench/hadal/hadal-bench).
  --api <chat|responses>       Endpoint for hadal-bench runs (default: chat).
  --model <id>                 Model identifier (default: Qwen4-35B-A3B).
  --out-dir <dir>              Ledger output directory (default: out/bench/world_record_<UTC-stamp>).
  --teacher-prompts <path>     Prompts corpus (.jsonl) for verify_teacher.py (required unless --skip-teacher).
  --teacher-model <hf-id>      Official BF16 teacher model/path (default: Qwen/Qwen4-35B-A3B).
  --teacher-cache <path>       Precomputed BF16 teacher oracle JSON for verify_teacher.py.
  --teacher-max-tokens <n>     Max tokens per sequence for verify_teacher.py (default: 2048).
  --tokenizer-path <path>      Optional local HF Qwen4 tokenizer passed to needle_1m.py.
  --oc-duration <sec>          Duration for linux/tune/verify_oc_jitter.sh (published default: 60).
  --no-status                  Pass --no-status to hadal-bench (for external servers without /status).
  --skip-teacher               Explicitly skip verify_teacher.py (recorded as SKIPPED_BY_OPERATOR; marks ledger PARTIAL).
  --skip-needle                Explicitly skip needle_1m.py (recorded as SKIPPED_BY_OPERATOR; marks ledger PARTIAL).
  --skip-oc-jitter             Explicitly skip verify_oc_jitter.sh (recorded as SKIPPED_BY_OPERATOR; marks ledger PARTIAL).
  --dry-run                    Print exact stage command matrix without executing live GPU calls.
  -h, --help                   Show this help and exit 0.
EOF
}

while [[ $# -gt 0 ]]; do
	case "$1" in
	--server)
		SERVER="${2:?missing value for --server}"
		shift 2
		;;
	--tier)
		TIER="${2:?missing value for --tier}"
		shift 2
		;;
	--hadal-bench)
		HADAL_BENCH="${2:?missing value for --hadal-bench}"
		shift 2
		;;
	--api)
		API="${2:?missing value for --api}"
		shift 2
		;;
	--model)
		MODEL="${2:?missing value for --model}"
		shift 2
		;;
	--out-dir)
		OUT_DIR="${2:?missing value for --out-dir}"
		shift 2
		;;
	--teacher-prompts)
		TEACHER_PROMPTS="${2:?missing value for --teacher-prompts}"
		shift 2
		;;
	--teacher-model)
		TEACHER_MODEL="${2:?missing value for --teacher-model}"
		shift 2
		;;
	--teacher-cache)
		TEACHER_CACHE="${2:?missing value for --teacher-cache}"
		shift 2
		;;
	--teacher-max-tokens)
		TEACHER_MAX_TOKENS="${2:?missing value for --teacher-max-tokens}"
		shift 2
		;;
	--tokenizer-path)
		TOKENIZER_PATH="${2:?missing value for --tokenizer-path}"
		shift 2
		;;
	--oc-duration)
		OC_DURATION="${2:?missing value for --oc-duration}"
		shift 2
		;;
	--no-status)
		NO_STATUS=1
		shift
		;;
	--skip-teacher)
		SKIP_TEACHER=1
		shift
		;;
	--skip-needle)
		SKIP_NEEDLE=1
		shift
		;;
	--skip-oc-jitter)
		SKIP_OC_JITTER=1
		shift
		;;
	--dry-run)
		DRY_RUN=1
		shift
		;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		printf 'ERROR: unknown option %s\n' "$1" >&2
		usage >&2
		exit 2
		;;
	esac
done

if [[ -z "${SERVER}" ]]; then
	printf 'ERROR: missing required --server <ip:port>\n' >&2
	exit 2
fi

if [[ "${TIER}" != "A" && "${TIER}" != "B" ]]; then
	printf 'ERROR: --tier must be A or B (got "%s")\n' "${TIER}" >&2
	exit 2
fi

if [[ -z "${HADAL_BENCH}" ]]; then
	HADAL_BENCH="${REPO_ROOT}/build/release/bench/hadal/hadal-bench"
fi

if ((DRY_RUN == 0)) && [[ ! -x "${HADAL_BENCH}" ]]; then
	printf 'ERROR: hadal-bench binary not executable at %s (pass --hadal-bench PATH)\n' "${HADAL_BENCH}" >&2
	exit 2
fi

if ((SKIP_TEACHER == 0)) && [[ -z "${TEACHER_PROMPTS}" ]]; then
	printf 'ERROR: --teacher-prompts <path> is required unless --skip-teacher is explicitly passed\n' >&2
	exit 2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -z "${OUT_DIR}" ]]; then
	OUT_DIR="${REPO_ROOT}/out/bench/world_record_${STAMP}"
fi
SERVER_URL="http://${SERVER}"

COMMON_BENCH_ARGS=(--server "${SERVER}" --api "${API}" --model "${MODEL}")
if ((NO_STATUS == 1)); then
	COMMON_BENCH_ARGS+=(--no-status)
fi

if ((DRY_RUN == 1)); then
	printf '=== DRY RUN: M5 World-Record Ledger Plan (tier=%s server=%s out=%s) ===\n' "${TIER}" "${SERVER}" "${OUT_DIR}"
	printf '[1] repeat_check:      %s %s --preset plan-m5-repeat-check --out %s/01_repeat_check.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	if ((SKIP_TEACHER == 1)); then
		printf '[2] verify_teacher:    SKIPPED_BY_OPERATOR\n'
	else
		printf '[2] verify_teacher:    python3 %s/verify_teacher.py --tier %s --server-url %s --prompts-file %s --max-eval-tokens %s --out %s/02_verify_teacher.json\n' "${SCRIPT_DIR}" "${TIER}" "${SERVER_URL}" "${TEACHER_PROMPTS}" "${TEACHER_MAX_TOKENS}" "${OUT_DIR}"
	fi
	if ((SKIP_NEEDLE == 1)); then
		printf '[3] needle_1m:         SKIPPED_BY_OPERATOR\n'
	else
		printf '[3] needle_1m:         python3 %s/needle_1m.py --server-url %s --model %s --out %s/03_needle_1m.json\n' "${SCRIPT_DIR}" "${SERVER_URL}" "${MODEL}" "${OUT_DIR}"
	fi
	printf '[4] cold_prefill:      %s %s --preset plan-m5-prefill --out %s/04_cold_prefill.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[5] prefix_cache:      %s %s --preset plan-m5-prefix-cache --out %s/05_prefix_cache.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[6] decode_plain_c1:   %s %s --preset lmx-c1 --workload plain --out %s/06_decode_plain_c1.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[7] decode_prose_c1:   %s %s --preset lmx-r1 --out %s/07_decode_prose_c1.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[8] decode_code_c1:    %s %s --preset lmx-c1 --out %s/08_decode_code_c1.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[9] decode_wide64_c1:  %s %s --preset lmx-c1 --workload wide64 --out %s/09_decode_wide64_c1.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[10] decode_multi:     %s %s --preset plan-m5-decode --out %s/10_decode_multistream.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[11] grammar_json_c1:  %s %s --preset lmx-c1 --workload grammar-json --out %s/11_grammar_json_c1.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	printf '[12] grammar_tool_c1:  %s %s --preset lmx-c1 --workload grammar-tool --out %s/12_grammar_tool_c1.json\n' "${HADAL_BENCH}" "${COMMON_BENCH_ARGS[*]}" "${OUT_DIR}"
	if ((SKIP_OC_JITTER == 1)); then
		printf '[13] verify_oc_jitter: SKIPPED_BY_OPERATOR\n'
	else
		printf '[13] verify_oc_jitter: bash %s/linux/tune/verify_oc_jitter.sh --duration %s\n' "${REPO_ROOT}" "${OC_DURATION}"
	fi
	printf '[14] synthesize:       %s/ledger.json + %s/ledger.md\n' "${OUT_DIR}" "${OUT_DIR}"
	exit 0
fi

mkdir -p "${OUT_DIR}"
STAGES_LOG="${OUT_DIR}/stages.tsv"
: >"${STAGES_LOG}"

record_stage() {
	local stage_name="$1"
	local stage_status="$2"
	local artifact_path="$3"
	printf '%s\t%s\t%s\n' "${stage_name}" "${stage_status}" "${artifact_path}" >>"${STAGES_LOG}"
}

run_stage() {
	local stage_name="$1"
	local artifact_path="$2"
	shift 2
	printf '\n=== [%s] ===\n' "${stage_name}"
	if "$@"; then
		record_stage "${stage_name}" "PASSED" "${artifact_path}"
	else
		record_stage "${stage_name}" "FAILED" "${artifact_path}"
		FAILURES=$((FAILURES + 1))
		printf '[FAIL] Stage %s failed\n' "${stage_name}" >&2
	fi
}

FAILURES=0
SKIPPED=0

# Capture bare-metal hardware & repository provenance.
{
	printf 'timestamp_utc=%s\n' "${STAMP}"
	printf 'uname=%s\n' "$(uname -a)"
	printf 'git_commit=%s\n' "$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || printf 'unknown')"
	printf 'git_dirty=%s\n' "$(git -C "${REPO_ROOT}" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
	if command -v nvidia-smi >/dev/null 2>&1; then
		nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.max.sm,clocks.max.memory,power.limit --format=csv
		nvidia-smi nvlink --status || true
	fi
} >"${OUT_DIR}/00_hardware.txt"

# Verify server health before launching benchmark stages.
if command -v curl >/dev/null 2>&1; then
	if ! curl -fsS --max-time 10 "${SERVER_URL}/health" >"${OUT_DIR}/00_health.json"; then
		printf 'ERROR: %s/health check failed; start hadal-server before running the M5 ledger\n' "${SERVER_URL}" >&2
		exit 1
	fi
fi

# 1. Deterministic repeat_check gate (24..1M tokens, T=0)
run_stage "repeat_check" "${OUT_DIR}/01_repeat_check.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset plan-m5-repeat-check --out "${OUT_DIR}/01_repeat_check.json"

# 2. Teacher-forced BF16 NLL & KL parity gate
if ((SKIP_TEACHER == 1)); then
	record_stage "verify_teacher" "SKIPPED_BY_OPERATOR" ""
	SKIPPED=$((SKIPPED + 1))
else
	TEACHER_ARGS=(
		--tier "${TIER}"
		--server-url "${SERVER_URL}"
		--model "${MODEL}"
		--prompts-file "${TEACHER_PROMPTS}"
		--teacher-model "${TEACHER_MODEL}"
		--max-eval-tokens "${TEACHER_MAX_TOKENS}"
		--out "${OUT_DIR}/02_verify_teacher.json"
	)
	if [[ -n "${TEACHER_CACHE}" ]]; then
		TEACHER_ARGS+=(--teacher-cache "${TEACHER_CACHE}")
	fi
	run_stage "verify_teacher" "${OUT_DIR}/02_verify_teacher.json" \
		python3 "${SCRIPT_DIR}/verify_teacher.py" "${TEACHER_ARGS[@]}"
fi

# 3. 1,048,576-token Needle-in-a-Haystack 4x3 recall gate
if ((SKIP_NEEDLE == 1)); then
	record_stage "needle_1m" "SKIPPED_BY_OPERATOR" ""
	SKIPPED=$((SKIPPED + 1))
else
	NEEDLE_ARGS=(
		--server-url "${SERVER_URL}"
		--model "${MODEL}"
		--out "${OUT_DIR}/03_needle_1m.json"
	)
	if [[ -n "${TOKENIZER_PATH}" ]]; then
		NEEDLE_ARGS+=(--tokenizer-path "${TOKENIZER_PATH}")
	fi
	run_stage "needle_1m" "${OUT_DIR}/03_needle_1m.json" \
		python3 "${SCRIPT_DIR}/needle_1m.py" "${NEEDLE_ARGS[@]}"
fi

# 4. Cold Prefill ladder (1K, 10K, 64K, 128K, 512K, 1M)
run_stage "cold_prefill" "${OUT_DIR}/04_cold_prefill.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset plan-m5-prefill --out "${OUT_DIR}/04_cold_prefill.json"

# 5. Warm Prefix-Cache multi-turn TTFT
run_stage "prefix_cache" "${OUT_DIR}/05_prefix_cache.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset plan-m5-prefix-cache --out "${OUT_DIR}/05_prefix_cache.json"

# 6..12. Decode workloads: plain, prose (LMX R1), code (LMX C1), Wide-64, multi-stream c=1..64, Grammar Jump-Forward
run_stage "decode_plain_c1" "${OUT_DIR}/06_decode_plain_c1.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset lmx-c1 --workload plain --out "${OUT_DIR}/06_decode_plain_c1.json"

run_stage "decode_prose_c1" "${OUT_DIR}/07_decode_prose_c1.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset lmx-r1 --out "${OUT_DIR}/07_decode_prose_c1.json"

run_stage "decode_code_c1" "${OUT_DIR}/08_decode_code_c1.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset lmx-c1 --out "${OUT_DIR}/08_decode_code_c1.json"

run_stage "decode_wide64_c1" "${OUT_DIR}/09_decode_wide64_c1.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset lmx-c1 --workload wide64 --out "${OUT_DIR}/09_decode_wide64_c1.json"

run_stage "decode_multistream" "${OUT_DIR}/10_decode_multistream.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset plan-m5-decode --out "${OUT_DIR}/10_decode_multistream.json"

run_stage "grammar_json_c1" "${OUT_DIR}/11_grammar_json_c1.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset lmx-c1 --workload grammar-json --out "${OUT_DIR}/11_grammar_json_c1.json"

run_stage "grammar_tool_c1" "${OUT_DIR}/12_grammar_tool_c1.json" \
	"${HADAL_BENCH}" "${COMMON_BENCH_ARGS[@]}" --preset lmx-c1 --workload grammar-tool --out "${OUT_DIR}/12_grammar_tool_c1.json"

# 13. ECC-clean OC jitter & BAR0 GDDR6X thermal validation
if ((SKIP_OC_JITTER == 1)); then
	record_stage "verify_oc_jitter" "SKIPPED_BY_OPERATOR" ""
	SKIPPED=$((SKIPPED + 1))
else
	OC_LOG="${OUT_DIR}/13_verify_oc_jitter.log"
	run_stage "verify_oc_jitter" "${OC_LOG}" \
		bash -c "bash '${REPO_ROOT}/linux/tune/verify_oc_jitter.sh' --duration '${OC_DURATION}' | tee '${OC_LOG}'"
fi

# 14. Synthesize unified JSON + Markdown ledger comparing against PLAN.md §0.3 Target Bars.
python3 - "${OUT_DIR}" "${TIER}" "${STAMP}" "${SERVER}" "${MODEL}" "${FAILURES}" "${SKIPPED}" <<'PYEOF'
import json
import pathlib
import sys

out_dir = pathlib.Path(sys.argv[1])
tier = sys.argv[2]
stamp = sys.argv[3]
server = sys.argv[4]
model = sys.argv[5]
failures = int(sys.argv[6])
skipped = int(sys.argv[7])

targets = {
    "A": {
        "plain_c1": "420-530 tok/s",
        "prose_c1": "520-680 tok/s",
        "code_c1": "950-1,350+ tok/s",
        "wide64_c1": "1,800-2,500+ tok/s",
        "multi_c4": "1,600-2,200 tok/s",
        "multi_c64": "4,000+ tok/s",
        "cold_prefill": "19-25K+ tok/s",
        "delta_nll": "<= +0.008",
    },
    "B": {
        "plain_c1": "330-400 tok/s",
        "prose_c1": "400-520 tok/s",
        "code_c1": "700-920+ tok/s",
        "wide64_c1": "1,400-1,900+ tok/s",
        "multi_c4": "1,200-1,600 tok/s",
        "multi_c64": "tier-b c64",
        "cold_prefill": "18-23K+ tok/s",
        "delta_nll": "<= +0.004",
    },
}[tier]

stages = []
for line in (out_dir / "stages.tsv").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    name, status, artifact = (line.split("\t") + ["", "", ""])[:3]
    payload = None
    if artifact and artifact.endswith(".json") and pathlib.Path(artifact).is_file():
        payload = json.loads(pathlib.Path(artifact).read_text(encoding="utf-8"))
    stages.append({"stage": name, "status": status, "artifact": artifact, "data": payload})

overall = "FAILED" if failures > 0 else ("PARTIAL" if skipped > 0 else "PASSED")
ledger = {
    "schema_version": 1,
    "timestamp_utc": stamp,
    "status": overall,
    "tier": tier,
    "server": server,
    "model": model,
    "plan_targets": targets,
    "failures": failures,
    "skipped_by_operator": skipped,
    "stages": stages,
}

ledger_json = out_dir / "ledger.json"
ledger_json.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

md_lines = [
    f"# Qwen4-35B-A3B M5 World-Record Ledger ({stamp})",
    "",
    f"- **Verdict:** `{overall}` (failures={failures}, skipped_by_operator={skipped})",
    f"- **Tier:** Tier {tier}",
    f"- **Server:** `{server}` (`{model}`)",
    "",
    "## Stage Outcomes",
    "",
    "| Stage | Status | Key Metric | PLAN.md Target |",
    "|---|---|---|---|",
]

for st in stages:
    name = st["stage"]
    status = st["status"]
    data = st["data"] or {}
    metric = "—"
    target = "—"
    if name == "verify_teacher" and "delta_nll" in data:
        metric = f"ΔNLL={data['delta_nll']:+.6f}"
        target = targets["delta_nll"]
    elif name == "needle_1m" and "passed_cells" in data:
        metric = f"{data['passed_cells']}/{data['total_cells']} exact"
        target = "100% exact (16K..1M)"
    elif name == "repeat_check" and "records" in data:
        passed = sum(1 for r in data["records"] if r.get("status") == "passed")
        metric = f"{passed}/{len(data['records'])} lengths deterministic"
        target = "100% deterministic (24..1M)"
    elif name == "cold_prefill" and data.get("records"):
        best_pf = max(r.get("prefill_tok_s", 0.0) for r in data["records"])
        metric = f"peak {best_pf:,.1f} tok/s"
        target = targets["cold_prefill"]
    elif name == "prefix_cache" and len(data.get("records", [])) >= 2:
        warm = [r["ttft_ms"]["p50"] for r in data["records"][1:]]
        metric = f"warm TTFT {min(warm):.2f}..{max(warm):.2f} ms"
        target = "50-150 ms warm TTFT"
    elif name.startswith("decode_") or name.startswith("grammar_"):
        recs = data.get("records") or []
        if recs:
            parts = [
                f"c={r['concurrency']}: {r['decode_tok_s_best']:.1f} tok/s (ITL p50={r['itl_ms']['p50']:.2f}ms)"
                for r in recs
            ]
            metric = "; ".join(parts)
            target = targets.get(name.replace("decode_", ""), "—")
    md_lines.append(f"| `{name}` | `{status}` | {metric} | {target} |")

ledger_md = out_dir / "ledger.md"
ledger_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print(f"\nUnified ledger written:\n  JSON: {ledger_json}\n  MD:   {ledger_md}\n  Verdict: {overall}")
PYEOF

if ((FAILURES > 0)); then
	exit 1
fi
exit 0
