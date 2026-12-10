#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Teacher-forced NLL & KL divergence verification gate for Qwen4-35B-A3B.

Compares live `hadal-server` (or exported student) per-token logprobs against the official
Hugging Face `Qwen/Qwen4-35B-A3B` BF16 teacher oracle.

Published parity gates (PLAN.md §3.3 & AGENTS.md §17.4):
  - Tier A (NVFP4/W4A16 routed experts + INT8 dense): delta_nll <= +0.008
  - Tier B (Official FP8 routed experts + INT8/BF16 dense): delta_nll <= +0.004

Zero silent skips: missing logprobs, token misalignment, HTTP refusals, or missing
dependencies when live teacher evaluation is requested all fail closed with non-zero exit.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import pathlib
import sys
import urllib.error
import urllib.request
from typing import Any

# Published model/protocol constants from device/model.h and PLAN.md §3.3.
MODEL_MAX_POSITIONS = 1_048_576
DEFAULT_MODEL_ID = "Qwen4-35B-A3B"
DEFAULT_TEACHER_MODEL = "Qwen/Qwen4-35B-A3B"
PUBLISHED_TIER_NLL_GATES: dict[str, float] = {
    "A": 0.008,
    "B": 0.004,
}

# @limitKind provisional
# @guards Bounded OpenAI top_logprobs width supported across inference servers (OpenAI API cap = 20).
# @measure Live 2x 3090 KL stability for top_k in {8, 16, 20}.
PROVISIONAL_TOP_K = 20

# @limitKind provisional
# @guards Per-request HTTP timeout during teacher-forced logprob evaluation.
# @measure Live 2x 3090 latency of teacher-forced prompt logprob passes on evaluation corpora.
PROVISIONAL_TIMEOUT_SEC = 300.0


def fail_closed(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def load_prompts(path: pathlib.Path) -> tuple[list[dict[str, str]], str]:
    if not path.is_file():
        fail_closed(f"prompts file not found: {path}")
    raw = path.read_bytes()
    if not raw:
        fail_closed(f"prompts file is empty: {path}")
    corpus_sha256 = hashlib.sha256(raw).hexdigest()
    text = raw.decode("utf-8")

    prompts: list[dict[str, str]] = []
    if path.suffix.lower() == ".jsonl":
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                fail_closed(f"invalid JSON on {path}:{line_no}: {exc}")
            if not isinstance(obj, dict) or "text" not in obj or not isinstance(obj["text"], str) or not obj["text"]:
                fail_closed(f"{path}:{line_no} must be a JSON object with non-empty string field 'text'")
            pid = str(obj.get("id", f"seq_{len(prompts):04d}"))
            prompts.append({"id": pid, "text": obj["text"]})
    else:
        chunks = [c.strip() for c in text.split("\n\n---\n\n") if c.strip()]
        for idx, chunk in enumerate(chunks):
            prompts.append({"id": f"seq_{idx:04d}", "text": chunk})

    if not prompts:
        fail_closed(f"no prompts parsed from {path}")
    return prompts, corpus_sha256


def compute_bf16_teacher_oracle(
    teacher_model: str,
    prompts: list[dict[str, str]],
    max_eval_tokens: int,
    top_k: int,
) -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        fail_closed(
            f"live BF16 teacher computation requires `torch` and `transformers` ({exc}); "
            "install them on the Linux evaluation host or supply --teacher-cache"
        )

    tokenizer = AutoTokenizer.from_pretrained(teacher_model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model.eval()

    sequences: list[dict[str, Any]] = []
    for item in prompts:
        encoded = tokenizer(item["text"], add_special_tokens=True, truncation=True, max_length=max_eval_tokens)
        token_ids: list[int] = list(encoded["input_ids"])
        if len(token_ids) < 2:
            fail_closed(f"prompt '{item['id']}' tokenized to fewer than 2 tokens; cannot evaluate next-token NLL")

        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=model.device)
        with torch.no_grad():
            outputs = model(input_ids=input_tensor)
            logits = outputs.logits[0, :-1, :].float()
            log_probs = torch.log_softmax(logits, dim=-1)

            targets = input_tensor[0, 1:]
            target_logps = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            topk_vals, topk_ids = torch.topk(log_probs, k=min(top_k, log_probs.shape[-1]), dim=-1)

        token_pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in token_ids]
        seq_records: list[dict[str, Any]] = []
        for pos in range(len(token_ids) - 1):
            seq_records.append(
                {
                    "target_id": int(token_ids[pos + 1]),
                    "target_token": token_pieces[pos + 1],
                    "target_logprob": float(target_logps[pos].item()),
                    "topk": [
                        [int(topk_ids[pos, k].item()), float(topk_vals[pos, k].item())]
                        for k in range(topk_vals.shape[-1])
                    ],
                }
            )
        sequences.append(
            {
                "id": item["id"],
                "text": tokenizer.decode(token_ids, skip_special_tokens=False),
                "token_ids": token_ids,
                "positions": seq_records,
            }
        )

    return {
        "schema_version": 1,
        "teacher_model": teacher_model,
        "dtype": "bfloat16",
        "max_eval_tokens": max_eval_tokens,
        "top_k": top_k,
        "sequences": sequences,
    }


def query_student_logprobs(
    server_url: str,
    endpoint_kind: str,
    model_id: str,
    text: str,
    top_k: int,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    base = server_url.rstrip("/")
    if endpoint_kind == "completions":
        url = f"{base}/v1/completions"
        payload: dict[str, Any] = {
            "model": model_id,
            "prompt": text,
            "max_tokens": 0,
            "temperature": 0.0,
            "echo": True,
            "logprobs": top_k,
        }
    else:
        url = f"{base}/v1/chat/completions"
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": text}],
            "max_completion_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": top_k,
            "prompt_logprobs": top_k,
        }

    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = resp.status
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        fail_closed(f"student server rejected logprob request ({url} HTTP {exc.code}): {err_body}", code=1)
    except urllib.error.URLError as exc:
        fail_closed(f"cannot reach student server ({url}): {exc}", code=1)

    if status != 200:
        fail_closed(f"unexpected HTTP {status} from {url}: {body}", code=1)

    try:
        doc = json.loads(body)
    except json.JSONDecodeError as exc:
        fail_closed(f"student server returned invalid JSON from {url}: {exc}", code=1)

    choices = doc.get("choices")
    if not isinstance(choices, list) or not choices:
        fail_closed(f"student response missing 'choices': {body[:300]}", code=1)
    choice0 = choices[0]

    # Standard /v1/completions echo+logprobs shape:
    logprobs = choice0.get("logprobs")
    if isinstance(logprobs, dict) and isinstance(logprobs.get("token_logprobs"), list):
        tok_lps = logprobs["token_logprobs"]
        top_lps = logprobs.get("top_logprobs") or []
        tokens = logprobs.get("tokens") or []
        if len(tok_lps) < 2:
            fail_closed("student returned fewer than 2 token_logprobs entries", code=1)
        out: list[dict[str, Any]] = []
        for idx in range(1, len(tok_lps)):
            lp = tok_lps[idx]
            if lp is None or not isinstance(lp, (int, float)) or not math.isfinite(float(lp)):
                fail_closed(f"student returned null/non-finite token_logprob at position {idx}", code=1)
            top_map = top_lps[idx] if idx < len(top_lps) and isinstance(top_lps[idx], dict) else {}
            tok_str = tokens[idx] if idx < len(tokens) else ""
            out.append({"token": tok_str, "logprob": float(lp), "top_logprobs": top_map})
        return out

    # Alternative prompt_logprobs list-of-dicts shape (vLLM / custom server extension):
    prompt_lps = doc.get("prompt_logprobs") or choice0.get("prompt_logprobs")
    if isinstance(prompt_lps, list) and len(prompt_lps) >= 2:
        out = []
        for idx in range(1, len(prompt_lps)):
            entry = prompt_lps[idx]
            if not isinstance(entry, dict) or not entry:
                fail_closed(f"student returned empty prompt_logprobs entry at position {idx}", code=1)
            by_id: dict[int, float] = {}
            for key, val in entry.items():
                if isinstance(val, dict) and "logprob" in val:
                    by_id[int(key)] = float(val["logprob"])
                elif isinstance(val, (int, float)):
                    by_id[int(key)] = float(val)
            out.append({"by_id": by_id})
        return out

    fail_closed(
        "student response did not include teacher-forced prompt logprobs (`choices[0].logprobs.token_logprobs` "
        "or `prompt_logprobs`); refusing to silently skip NLL/KL verification",
        code=1,
    )
    return []


def load_student_logprobs_file(path: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        fail_closed(f"student logprobs file not found: {path}")
    mapping: dict[str, list[dict[str, Any]]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            fail_closed(f"invalid JSON in {path}:{line_no}: {exc}")
        if not isinstance(obj, dict) or "id" not in obj or "positions" not in obj:
            fail_closed(f"{path}:{line_no} must contain 'id' and 'positions'")
        mapping[str(obj["id"])] = list(obj["positions"])
    return mapping


def evaluate_sequence(
    teacher_seq: dict[str, Any],
    student_positions: list[dict[str, Any]],
) -> dict[str, Any]:
    t_positions: list[dict[str, Any]] = teacher_seq["positions"]
    if len(student_positions) != len(t_positions):
        fail_closed(
            f"token count mismatch on '{teacher_seq['id']}': "
            f"teacher has {len(t_positions)} scored positions, student returned {len(student_positions)}",
            code=1,
        )

    t_nll_sum = 0.0
    s_nll_sum = 0.0
    kl_sum = 0.0
    kl_positions = 0
    top1_matches = 0
    max_abs_diff = 0.0

    for idx, (t_pos, s_pos) in enumerate(zip(t_positions, student_positions)):
        t_tid = int(t_pos["target_id"])
        t_lp = float(t_pos["target_logprob"])
        t_topk: list[list[Any]] = t_pos["topk"]

        if "target_logprob" in s_pos:
            s_lp = float(s_pos["target_logprob"])
        elif "logprob" in s_pos:
            s_lp = float(s_pos["logprob"])
        elif "by_id" in s_pos and t_tid in s_pos["by_id"]:
            s_lp = float(s_pos["by_id"][t_tid])
        else:
            fail_closed(f"missing student target logprob at '{teacher_seq['id']}' pos {idx} (token_id={t_tid})", code=1)

        if not math.isfinite(s_lp) or not math.isfinite(t_lp):
            fail_closed(f"non-finite logprob at '{teacher_seq['id']}' pos {idx}", code=1)

        t_nll_sum += -t_lp
        s_nll_sum += -s_lp
        max_abs_diff = max(max_abs_diff, abs(s_lp - t_lp))

        # Top-K KL(P_teacher || P_student) when student provides top_k / by_id map.
        s_by_id: dict[int, float] | None = None
        if isinstance(s_pos.get("by_id"), dict):
            s_by_id = {int(k): float(v) for k, v in s_pos["by_id"].items()}
        elif isinstance(s_pos.get("topk"), list):
            s_by_id = {int(tid): float(lp) for tid, lp in s_pos["topk"]}

        if s_by_id is not None and t_topk:
            teacher_top1 = int(t_topk[0][0])
            student_top1 = max(s_by_id.items(), key=lambda kv: kv[1])[0]
            if student_top1 == teacher_top1:
                top1_matches += 1

            # Renormalize teacher top-K probabilities and evaluate KL(P_T || P_S) over the top-K support.
            t_probs = [math.exp(float(lp)) for _, lp in t_topk]
            z = sum(t_probs)
            if z > 0.0:
                min_s = min(s_by_id.values()) - 1.0
                kl_val = 0.0
                for (tid, t_k_lp), p_raw in zip(t_topk, t_probs):
                    p_t = p_raw / z
                    s_k_lp = s_by_id.get(int(tid), min_s)
                    kl_val += p_t * (math.log(p_t) - s_k_lp)
                kl_sum += max(0.0, kl_val)
                kl_positions += 1

    count = len(t_positions)
    t_nll = t_nll_sum / count
    s_nll = s_nll_sum / count
    return {
        "id": teacher_seq["id"],
        "scored_tokens": count,
        "teacher_nll": t_nll,
        "student_nll": s_nll,
        "delta_nll": s_nll - t_nll,
        "kl_topk_mean": (kl_sum / kl_positions) if kl_positions > 0 else None,
        "kl_positions": kl_positions,
        "top1_agreement": (top1_matches / kl_positions) if kl_positions > 0 else None,
        "max_abs_logprob_diff": max_abs_diff,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Teacher-forced NLL & KL divergence gate vs official Hugging Face Qwen/Qwen4-35B-A3B BF16 teacher."
    )
    parser.add_argument("--tier", choices=("A", "B"), required=True, help="Precision tier: A (<=0.008 dNLL) or B (<=0.004 dNLL).")
    parser.add_argument("--prompts-file", type=pathlib.Path, required=True, help="Evaluation corpus (.jsonl or --- separated text).")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Output JSON verification ledger path.")
    parser.add_argument("--server-url", type=str, default=None, help="Live student server base URL (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--student-logprobs", type=pathlib.Path, default=None, help="Offline student logprobs JSONL (alternative to --server-url).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help=f"Student model id (default: {DEFAULT_MODEL_ID}).")
    parser.add_argument(
        "--logprob-endpoint",
        choices=("completions", "chat"),
        default="completions",
        help="Student endpoint for teacher-forced logprobs (default: completions).",
    )
    parser.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL, help=f"HF BF16 teacher model/path (default: {DEFAULT_TEACHER_MODEL}).")
    parser.add_argument("--teacher-cache", type=pathlib.Path, default=None, help="Precomputed exact BF16 teacher cache JSON.")
    parser.add_argument("--save-teacher-cache", type=pathlib.Path, default=None, help="Write computed BF16 teacher oracle JSON to path.")
    parser.add_argument("--dump-teacher-only", action="store_true", help="Compute and save --save-teacher-cache without querying student.")
    parser.add_argument("--max-eval-tokens", type=int, required=True, help=f"Max tokens per sequence (1..{MODEL_MAX_POSITIONS}).")
    parser.add_argument("--top-k", type=int, default=PROVISIONAL_TOP_K, help=f"Top-K logprobs for KL divergence (provisional default: {PROVISIONAL_TOP_K}).")
    parser.add_argument("--max-kl", type=float, default=None, help="Optional explicit maximum allowed mean KL divergence gate.")
    parser.add_argument("--timeout-sec", type=float, default=PROVISIONAL_TIMEOUT_SEC, help=f"Per-request HTTP timeout seconds (provisional default: {PROVISIONAL_TIMEOUT_SEC}).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.max_eval_tokens < 2 or args.max_eval_tokens > MODEL_MAX_POSITIONS:
        fail_closed(f"--max-eval-tokens must be in [2, {MODEL_MAX_POSITIONS}]")
    if args.top_k < 1:
        fail_closed("--top-k must be >= 1")
    if args.timeout_sec <= 0.0:
        fail_closed("--timeout-sec must be > 0")
    if args.dump_teacher_only and args.save_teacher_cache is None:
        fail_closed("--dump-teacher-only requires --save-teacher-cache")
    if not args.dump_teacher_only and args.server_url is None and args.student_logprobs is None:
        fail_closed("specify --server-url or --student-logprobs (or --dump-teacher-only)")

    prompts, corpus_sha256 = load_prompts(args.prompts_file)

    if args.teacher_cache is not None:
        if not args.teacher_cache.is_file():
            fail_closed(f"teacher cache not found: {args.teacher_cache}")
        oracle = json.loads(args.teacher_cache.read_text(encoding="utf-8"))
        if oracle.get("corpus_sha256") != corpus_sha256:
            fail_closed(
                f"teacher cache corpus_sha256 ({oracle.get('corpus_sha256')}) does not match "
                f"{args.prompts_file} ({corpus_sha256}); refusing stale oracle"
            )
    else:
        oracle = compute_bf16_teacher_oracle(args.teacher_model, prompts, args.max_eval_tokens, args.top_k)
        oracle["corpus_sha256"] = corpus_sha256
        if args.save_teacher_cache is not None:
            args.save_teacher_cache.parent.mkdir(parents=True, exist_ok=True)
            args.save_teacher_cache.write_text(json.dumps(oracle, indent=2) + "\n", encoding="utf-8")
            print(f"Saved BF16 teacher oracle cache: {args.save_teacher_cache}")

    if args.dump_teacher_only:
        return 0

    offline_student = load_student_logprobs_file(args.student_logprobs) if args.student_logprobs else None
    seq_results: list[dict[str, Any]] = []

    for teacher_seq in oracle["sequences"]:
        seq_id = str(teacher_seq["id"])
        if offline_student is not None:
            if seq_id not in offline_student:
                fail_closed(f"student logprobs file missing sequence '{seq_id}'", code=1)
            student_pos = offline_student[seq_id]
        else:
            assert args.server_url is not None
            student_pos = query_student_logprobs(
                args.server_url,
                args.logprob_endpoint,
                args.model,
                teacher_seq["text"],
                args.top_k,
                args.timeout_sec,
            )
        seq_results.append(evaluate_sequence(teacher_seq, student_pos))

    total_tokens = sum(r["scored_tokens"] for r in seq_results)
    if total_tokens == 0:
        fail_closed("zero scored tokens evaluated", code=1)

    teacher_nll = sum(r["teacher_nll"] * r["scored_tokens"] for r in seq_results) / total_tokens
    student_nll = sum(r["student_nll"] * r["scored_tokens"] for r in seq_results) / total_tokens
    delta_nll = student_nll - teacher_nll

    kl_total_pos = sum(r["kl_positions"] for r in seq_results)
    kl_mean = (
        sum((r["kl_topk_mean"] or 0.0) * r["kl_positions"] for r in seq_results) / kl_total_pos
        if kl_total_pos > 0
        else None
    )
    top1_agreement = (
        sum((r["top1_agreement"] or 0.0) * r["kl_positions"] for r in seq_results) / kl_total_pos
        if kl_total_pos > 0
        else None
    )
    max_abs_diff = max(r["max_abs_logprob_diff"] for r in seq_results)

    nll_gate = PUBLISHED_TIER_NLL_GATES[args.tier]
    nll_passed = delta_nll <= nll_gate
    kl_passed = True if args.max_kl is None else (kl_mean is not None and kl_mean <= args.max_kl)
    overall_passed = nll_passed and kl_passed

    report = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "status": "passed" if overall_passed else "failed",
        "tier": args.tier,
        "published_delta_nll_gate": nll_gate,
        "max_kl_gate": args.max_kl,
        "teacher_model": oracle.get("teacher_model", args.teacher_model),
        "student_model": args.model,
        "server_url": args.server_url,
        "corpus_sha256": corpus_sha256,
        "total_scored_tokens": total_tokens,
        "teacher_nll": teacher_nll,
        "student_nll": student_nll,
        "delta_nll": delta_nll,
        "kl_topk_mean": kl_mean,
        "top1_agreement": top1_agreement,
        "max_abs_logprob_diff": max_abs_diff,
        "nll_gate_passed": nll_passed,
        "kl_gate_passed": kl_passed,
        "sequences": seq_results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"verify_teacher | tier={args.tier} | tokens={total_tokens} | "
        f"teacher_nll={teacher_nll:.6f} | student_nll={student_nll:.6f} | "
        f"delta_nll={delta_nll:+.6f} (gate <= +{nll_gate:.4f}) | "
        f"kl_mean={f'{kl_mean:.6f}' if kl_mean is not None else 'n/a'} | "
        f"status={report['status']}"
    )
    print(f"Report written: {args.out}")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
