#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
exec python3 -B - "$0" "$@" <<'PY'
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import urllib.request

sys.argv.pop(0)
scripts = Path(sys.argv[0]).resolve().parent
root = scripts.parents[2]
sys.path.insert(0, str(scripts))
from _common import DEFAULT_MODEL_ID, MODEL_MAX_POSITIONS, utc_stamp, write_json

stamp = utc_stamp()
p = argparse.ArgumentParser(description="Run the Hadal measurement ledger. Skipping a stage marks it partial.")
p.add_argument("--server", required=True, metavar="IP:PORT")
p.add_argument("--tier", required=True, choices=("A",))
p.add_argument("--api", default="chat", choices=("chat", "responses"))
p.add_argument("--model", default=DEFAULT_MODEL_ID, choices=(DEFAULT_MODEL_ID,))
p.add_argument("--hadal-bench", type=Path, default=root / "build/release/bench/hadal/hadal-bench")
p.add_argument("--out-dir", type=Path, default=root / f"out/bench/ledger_{stamp}")
p.add_argument("--teacher-prompts", help="JSONL corpus with id and token_ids")
p.add_argument("--teacher-cache", help="BF16 scores from verify_teacher.py --dump-teacher-only")
p.add_argument("--student-logprobs", help="Tier scores for the same token prefixes")
p.add_argument("--teacher-model")
p.add_argument("--max-kl", type=float, help="frozen maximum renormalized teacher top-k KL")
p.add_argument("--teacher-max-tokens", type=int)
p.add_argument("--oc-duration", type=int, default=60)
oc = p.add_mutually_exclusive_group(required=True)
oc.add_argument("--bench-cmd")
oc.add_argument("--step-log")
oc.add_argument("--skip-oc-jitter", action="store_true")
for flag in ("skip-teacher", "skip-needle", "no-status", "dry-run"):
    p.add_argument("--" + flag, action="store_true")
a = p.parse_args()
out, url = a.out_dir, "http://" + a.server
inputs = (a.teacher_prompts, a.teacher_cache, a.student_logprobs)
if not a.skip_teacher and not all(inputs):
    p.error("provide --teacher-prompts, --teacher-cache and --student-logprobs or --skip-teacher")

if not a.skip_teacher and (a.max_kl is None or not 0 <= a.max_kl < math.inf):
    p.error("provide a finite nonnegative --max-kl for teacher comparison")

if a.teacher_max_tokens is not None and not 2 <= a.teacher_max_tokens <= MODEL_MAX_POSITIONS:
    p.error("invalid --teacher-max-tokens")
if not a.skip_oc_jitter and (a.oc_duration < 1 or not (a.step_log or a.bench_cmd)):
    p.error("jitter checks require positive duration and a command or step log")
bench = [a.hadal_bench, "--server", a.server, "--api", a.api, "--model", a.model]
if a.no_status:
    bench.append("--no-status")
teacher = [sys.executable, "-B", scripts / "verify_teacher.py", "--tier", a.tier, "--model", a.model,
           "--prompts-file", a.teacher_prompts, "--teacher-cache", a.teacher_cache, "--student-logprobs", a.student_logprobs,
           "--max-kl", str(a.max_kl)]
if a.teacher_model:
    teacher += ["--teacher-model", a.teacher_model]
if a.teacher_max_tokens is not None:
    teacher += ["--max-eval-tokens", str(a.teacher_max_tokens)]
needle = [sys.executable, "-B", scripts / "needle_1m.py", "--server-url", url, "--model", a.model]
jitter = ["bash", root / "linux/tune/verify_oc_jitter.sh", "--duration-sec", str(a.oc_duration), "--strict"]
jitter += ["--step-log", a.step_log] if a.step_log else ["--bench-cmd", a.bench_cmd]
plan = [
    ("verify_teacher", None if a.skip_teacher else teacher),
    ("repeat_check", bench + ["--preset", "plan-m5-repeat-check"]),
    ("needle_1m", None if a.skip_needle else needle),
    ("cold_prefill", bench + ["--preset", "plan-m5-prefill"]),
    ("prefix_cache", bench + ["--preset", "plan-m5-prefix-cache"]),
    ("decode_plain_c1", bench + ["--preset", "lmx-c1", "--workload", "plain"]),
    ("decode_prose_c1", bench + ["--preset", "lmx-r1"]),
    ("decode_code_c1", bench + ["--preset", "lmx-c1"]),
    ("decode_wide64_c1", bench + ["--preset", "lmx-c1", "--workload", "wide64"]),
    ("decode_multistream", bench + ["--preset", "plan-m5-decode"]),
    ("grammar_json_c1", bench + ["--preset", "lmx-c1", "--workload", "grammar-json"]),
    ("grammar_tool_c1", bench + ["--preset", "lmx-c1", "--workload", "grammar-tool"]),
    ("verify_oc_jitter", None if a.skip_oc_jitter else jitter),
]


def metric(name, data):
    if data["schema_version"] != 2 or data["status"] != "passed":
        raise ValueError("expected passing v2 report")
    if name == "verify_teacher":
        if data["kl_positions"] != data["total_scored_tokens"] or not 0 <= data["kl_topk_mean"] <= a.max_kl:
            raise ValueError("incomplete or failing teacher KL")
        return f"ΔNLL {data['delta_nll']:+.6f}, restricted KL {data['kl_topk_mean']:.6f} over {data['total_scored_tokens']} tokens"
    if name == "needle_1m":
        return f"{data['passed_cells']}/{data['total_cells']} exact"
    records = data["records"]
    if not records or any(r["status"] != "passed" or min(r["usage"]["prompt_tokens"], r["usage"]["output_tokens"]) <= 0 for r in records):
        raise ValueError("missing successful measurements")
    if name == "repeat_check":
        return f"{len(records)} repeat groups"
    if name == "cold_prefill":
        return f"peak {max(r['prefill_tok_s'] for r in records):,.1f} uncached tok/s"
    if name == "prefix_cache":
        warm = [r["ttft_ms"]["p50"] for r in records[1:]]
        return f"warm TTFT {min(warm):.2f}–{max(warm):.2f} ms"
    rates = []
    for r in records:
        gap = r["inter_chunk_ms"]
        timing = f", p50 chunk gap {gap['p50']:.2f} ms" if gap["count"] else ""
        rates.append(f"c={r['concurrency']} mean {r['decode_tok_s_aggregate']:.1f} tok/s{timing}")
    return ", ".join(rates)


def checkpoint(artifact):
    with urllib.request.urlopen(url + "/status", timeout=10) as response:
        status = json.load(response)
    write_json(out / artifact, status)
    return status["engine"]["sources_sha256"]


if a.dry_run and not a.skip_teacher:
    teacher += ["--sources-sha256", "<read from /status>"]
if not a.dry_run:
    if not os.access(a.hadal_bench, os.X_OK):
        p.error(f"cannot execute {a.hadal_bench}")
    if not a.skip_teacher and not all(Path(f).is_file() for f in inputs):
        p.error("missing corpus or score file")
    if a.step_log and not Path(a.step_log).is_file():
        p.error("missing OC step log")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        p.error(f"output directory must be empty: {out}")
    with urllib.request.urlopen(url + "/health", timeout=10) as response:
        health = json.load(response)
        if health["status"] != "ok":
            p.error("server is not ready")
        write_json(out / "00_health.json", health)
    sources = None if a.no_status and a.skip_teacher else checkpoint("00_status.json")
    if not a.skip_teacher:
        teacher += ["--sources-sha256", sources]
    with (out / "00_hardware.txt").open("w") as log:
        print(stamp, os.uname(), file=log, flush=True)
        subprocess.run(["git", "-C", root, "describe", "--always", "--dirty"], stdout=log, timeout=10)
        if shutil.which("nvidia-smi"):
            subprocess.run(["nvidia-smi"], stdout=log, timeout=10)

stages = []
for i, (name, cmd) in enumerate(plan, 1):
    stage = {"stage": name, "status": "SKIPPED_BY_OPERATOR"}
    stages.append(stage)
    if cmd is None:
        print(f"[{i}] {name} skipped")
        continue
    artifact = out / f"{i:02}_{name}.{'log' if name == 'verify_oc_jitter' else 'json'}"
    if artifact.suffix == ".json":
        cmd += ["--out", artifact]
    print(f"[{i}] {name}   {shlex.join(map(str, cmd))}", flush=True)
    if a.dry_run:
        continue
    try:
        if artifact.suffix == ".log":
            with artifact.open("w") as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=10800)
        else:
            subprocess.run(cmd, check=True, timeout=10800)
            stage["metric"] = metric(name, json.loads(artifact.read_text()))
        stage["status"] = "PASSED"
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        stage.update(status="FAILED", error=str(exc))
        print(f"{name} failed: {exc}", file=sys.stderr)
    if artifact.is_file():
        stage["artifact"] = artifact.name
    # No subsequent measurement can substantiate a run against a failing reference.
    if name == "verify_teacher" and stage["status"] == "FAILED":
        break

if a.dry_run:
    sys.exit(0)
if sources is not None and checkpoint("99_status.json") != sources:
    stages.append({"stage": "checkpoint_identity", "status": "FAILED", "error": "source changed during measurement"})
failed = sum(s["status"] == "FAILED" for s in stages)
skipped = sum(s["status"] == "SKIPPED_BY_OPERATOR" for s in stages)
status = "FAILED" if failed else "PARTIAL" if skipped else "PASSED"
write_json(out / "ledger.json", {"schema_version": 2, "timestamp_utc": stamp, "server": a.server, "tier": a.tier,
           "model": a.model, "sources_sha256": sources, "status": status, "failures": failed, "skipped_by_operator": skipped, "stages": stages})
md = [f"# {a.model} · Tier {a.tier} · {status}", "", f"{stamp} · {a.server}", "",
      "| Stage | Status | Measurement |", "|---|---|---|"]
for s in stages:
    label = f"[{s['stage']}]({s['artifact']})" if "artifact" in s else s["stage"]
    md.append(f"| {label} | {s['status']} | {s.get('metric', '—')} |")
(out / "ledger.md").write_text("\n".join(md) + "\n")
print(f"{status} · {out / 'ledger.md'}")
sys.exit(int(failed > 0))
PY
