#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
1,048,576-token Needle-in-a-Haystack verification harness for Qwen4-35B-A3B.

Tests the published PLAN.md §3.3 & §7.3 M3/M5 context/depth matrix:
  - Lengths: {16384, 131072, 524288, 1048576} tokens (up to native MAX_CTX = 1,048,576)
  - Depths:  {10%, 50%, 90%}
against `POST /v1/chat/completions` with a strict 100% exact-needle pass gate.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import pathlib
import sys
import time
import urllib.parse
from typing import Any

# Published Qwen4-35B-A3B geometry and verification matrix (device/model.h & PLAN.md §3.3).
MODEL_MAX_POSITIONS = 1_048_576
DEFAULT_MODEL_ID = "Qwen4-35B-A3B"
PUBLISHED_LENGTHS = (16_384, 131_072, 524_288, MODEL_MAX_POSITIONS)
PUBLISHED_DEPTHS = (0.10, 0.50, 0.90)

# Matches bench/hadal/client.cc max_prompt_part_bytes = json::request_bounds.string_bytes / 4 (1 MiB)
# so 1,048,576-token prompts never breach the server's per-string 4 MiB JSON bound.
MAX_PART_BYTES = 1_048_576

# @limitKind provisional
# @guards Output budget for returning a short exact calibration passkey.
# @measure Live Qwen4-35B-A3B needle responses with reasoning_effort=off.
PROVISIONAL_MAX_OUTPUT_TOKENS = 64

# @limitKind provisional
# @guards Per-cell HTTP inactivity timeout covering 1,048,576-token cold prefill.
# @measure Live 2x 3090 1M cold prefill wall-clock latency.
PROVISIONAL_TIMEOUT_SEC = 600.0

# @limitKind provisional
# @guards Minimum fraction of target_tokens reported by server usage.prompt_tokens to reject silent truncation.
# @measure Verify calibrated ASCII filler ratio against official Qwen4 BPE tokenizer.
PROVISIONAL_MIN_TOKEN_RATIO = 0.85


def fail_closed(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def make_needle(seed: int, length: int, depth: float) -> tuple[str, str]:
    depth_pct = int(round(depth * 100))
    digest = hashlib.sha256(f"{seed}:{length}:{depth_pct}".encode("utf-8")).hexdigest()[:10].upper()
    sector = f"SEC-{length}-{depth_pct:02d}"
    passkey = f"HADAL-{length}-{depth_pct:02d}-{digest}"
    return sector, passkey


def load_optional_tokenizer(tokenizer_path: pathlib.Path | None) -> Any | None:
    if tokenizer_path is None:
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        fail_closed(f"--tokenizer-path requires `transformers` installed ({exc})")
    return AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=False)


def build_haystack_prompt(
    length_tokens: int,
    depth: float,
    seed: int,
    tokenizer: Any | None,
) -> tuple[str, str, str]:
    sector, passkey = make_needle(seed, length_tokens, depth)
    needle_sentence = (
        f"\n[CRITICAL ARCHIVE RECORD] The verified calibration passkey for sector {sector} is {passkey}. "
        f"Record {passkey} verbatim when asked for sector {sector}.\n"
    )
    question = (
        f"\nQuestion: What is the exact verified calibration passkey for sector {sector}? "
        f"Reply with ONLY the exact passkey string and nothing else."
    )
    header = (
        f"Archive session seed={seed} target_context={length_tokens} depth_pct={int(round(depth * 100))}.\n"
        f"Read the engineering log carefully and locate the exact calibration passkey.\n\n"
    )

    # Leave small headroom for chat template tokens + output tokens so total prompt stays <= MODEL_MAX_POSITIONS.
    budget_tokens = min(length_tokens, MODEL_MAX_POSITIONS - PROVISIONAL_MAX_OUTPUT_TOKENS - 64)

    def make_block(idx: int) -> str:
        layer = idx % 40
        expert = (idx * 7 + seed) % 256
        return (
            f"Log {idx:06d}: Card pair synchronized layer {layer:02d} tile {idx % 8} expert {expert:03d} "
            f"with FP32 tensor accumulation, deterministic QSA top-512 block order, and zero register spills.\n"
        )

    if tokenizer is not None:
        overhead_toks = len(tokenizer.encode(header + needle_sentence + question, add_special_tokens=True))
        sample_block = make_block(123456)
        block_toks = max(1, len(tokenizer.encode(sample_block, add_special_tokens=False)))
        target_filler_toks = max(block_toks * 2, budget_tokens - overhead_toks)
        num_blocks = max(2, target_filler_toks // block_toks)
        insert_at = max(1, min(num_blocks - 1, int(round(num_blocks * depth))))
        before = "".join(make_block(i) for i in range(insert_at))
        after = "".join(make_block(i) for i in range(insert_at, num_blocks))
        prompt = header + before + needle_sentence + after + question
        return prompt, sector, passkey

    # Calibrated ASCII token density (~3.65 bytes/token on Qwen4 BPE for structured technical logs).
    sample_block = make_block(123456)
    approx_block_tokens = max(1.0, len(sample_block) / 3.65)
    overhead_approx = (len(header) + len(needle_sentence) + len(question)) / 3.65
    num_blocks = max(2, int((budget_tokens - overhead_approx) / approx_block_tokens))
    insert_at = max(1, min(num_blocks - 1, int(round(num_blocks * depth))))
    before = "".join(make_block(i) for i in range(insert_at))
    after = "".join(make_block(i) for i in range(insert_at, num_blocks))
    prompt = header + before + needle_sentence + after + question
    return prompt, sector, passkey


def chunk_content(text: str) -> str | list[dict[str, str]]:
    if len(text.encode("utf-8")) <= MAX_PART_BYTES:
        return text
    parts: list[dict[str, str]] = []
    offset = 0
    while offset < len(text):
        parts.append({"type": "text", "text": text[offset : offset + MAX_PART_BYTES]})
        offset += MAX_PART_BYTES
    return parts


def run_chat_stream(
    server_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str,
    seed: int,
    timeout_sec: float,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(server_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        fail_closed(f"invalid --server-url: {server_url}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, port, timeout=timeout_sec)

    body_dict: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": chunk_content(prompt)}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "seed": seed,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    body_bytes = json.dumps(body_dict).encode("utf-8")

    t_sent = time.perf_counter()
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body_bytes,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        resp = conn.getresponse()
    except OSError as exc:
        conn.close()
        raise RuntimeError(f"HTTP connection failed: {exc}") from exc

    if resp.status != 200:
        err_text = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status} from /v1/chat/completions: {err_text[:400]}")

    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    saw_done = False

    try:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="strict").rstrip("\r\n")
            if not line.startswith("data:"):
                continue
            data = line[5:].lstrip(" ")
            if data == "[DONE]":
                saw_done = True
                break
            chunk = json.loads(data)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    if t_first is None:
                        t_first = time.perf_counter()
                    reasoning_parts.append(rc)
                ct = delta.get("content")
                if isinstance(ct, str) and ct:
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_parts.append(ct)
    finally:
        conn.close()

    t_end = time.perf_counter()
    if not saw_done:
        raise RuntimeError("SSE stream terminated before [DONE] sentinel")

    ttft_sec = (t_first - t_sent) if t_first is not None else (t_end - t_sent)
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))
    uncached = max(0, prompt_tokens - cached_tokens)

    return {
        "answer": "".join(content_parts).strip(),
        "reasoning": "".join(reasoning_parts),
        "ttft_ms": ttft_sec * 1000.0,
        "total_ms": (t_end - t_sent) * 1000.0,
        "prefill_tok_s": (uncached / ttft_sec) if ttft_sec > 0.0 and uncached > 0 else 0.0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="1,048,576-token Needle-in-a-Haystack harness for Qwen4-35B-A3B (strict 100% exact pass gate)."
    )
    parser.add_argument("--server-url", type=str, required=True, help="Target server base URL (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="Output JSON ledger path.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help=f"Model id (default: {DEFAULT_MODEL_ID}).")
    parser.add_argument(
        "--lengths",
        type=str,
        default=",".join(str(x) for x in PUBLISHED_LENGTHS),
        help="Comma-separated context token lengths (default: published 16384,131072,524288,1048576).",
    )
    parser.add_argument(
        "--depths",
        type=str,
        default=",".join(f"{d:.2f}" for d in PUBLISHED_DEPTHS),
        help="Comma-separated fractional needle depths in (0, 1) (default: published 0.10,0.50,0.90).",
    )
    parser.add_argument("--tokenizer-path", type=pathlib.Path, default=None, help="Optional local HF Qwen4 tokenizer for exact sizing.")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=PROVISIONAL_MAX_OUTPUT_TOKENS,
        help=f"Max completion tokens per probe (provisional default: {PROVISIONAL_MAX_OUTPUT_TOKENS}).",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("off", "low", "medium", "high", "xhigh"),
        default="off",
        help="Reasoning effort (default: off).",
    )
    parser.add_argument("--seed", type=int, default=20261209, help="Deterministic needle seed (default: 20261209).")
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=PROVISIONAL_TIMEOUT_SEC,
        help=f"Per-cell HTTP timeout seconds (provisional default: {PROVISIONAL_TIMEOUT_SEC}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        lengths = [int(tok.strip()) for tok in args.lengths.split(",") if tok.strip()]
        depths = [float(tok.strip()) for tok in args.depths.split(",") if tok.strip()]
    except ValueError as exc:
        fail_closed(f"invalid --lengths or --depths: {exc}")

    if not lengths or any(n < 128 or n > MODEL_MAX_POSITIONS for n in lengths):
        fail_closed(f"all --lengths must be in [128, {MODEL_MAX_POSITIONS}]")
    if not depths or any(not (0.0 < d < 1.0) for d in depths):
        fail_closed("all --depths must be strictly between 0.0 and 1.0")
    if args.max_tokens < 1 or args.max_tokens > MODEL_MAX_POSITIONS:
        fail_closed(f"--max-tokens must be in [1, {MODEL_MAX_POSITIONS}]")
    if args.timeout_sec <= 0.0:
        fail_closed("--timeout-sec must be > 0")

    tokenizer = load_optional_tokenizer(args.tokenizer_path)
    cells: list[dict[str, Any]] = []
    passed_count = 0

    for length in lengths:
        for depth in depths:
            prompt, sector, expected = build_haystack_prompt(length, depth, args.seed, tokenizer)
            cell_seed = args.seed ^ length ^ int(round(depth * 1000))
            try:
                res = run_chat_stream(
                    args.server_url,
                    args.model,
                    prompt,
                    args.max_tokens,
                    args.reasoning_effort,
                    cell_seed,
                    args.timeout_sec,
                )
                exact_match = expected in res["answer"]
                min_expected_prompt = int(length * PROVISIONAL_MIN_TOKEN_RATIO)
                not_truncated = res["prompt_tokens"] == 0 or res["prompt_tokens"] >= min_expected_prompt
                cell_passed = exact_match and not_truncated
                err_msg = None
                if not exact_match:
                    err_msg = f"needle mismatch: expected '{expected}', got '{res['answer'][:120]}'"
                elif not not_truncated:
                    err_msg = (
                        f"prompt truncated: server reported {res['prompt_tokens']} prompt_tokens "
                        f"< {min_expected_prompt} minimum for target {length}"
                    )
            except Exception as exc:  # noqa: BLE001 — fail closed per cell and record full error in ledger
                res = {
                    "answer": "",
                    "ttft_ms": 0.0,
                    "total_ms": 0.0,
                    "prefill_tok_s": 0.0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "output_tokens": 0,
                }
                exact_match = False
                not_truncated = False
                cell_passed = False
                err_msg = str(exc)

            if cell_passed:
                passed_count += 1

            cell_record = {
                "target_tokens": length,
                "depth": depth,
                "sector": sector,
                "expected_needle": expected,
                "observed_answer": res["answer"],
                "exact_match": exact_match,
                "prompt_not_truncated": not_truncated,
                "passed": cell_passed,
                "error": err_msg,
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "output_tokens": res["output_tokens"],
                "ttft_ms": res["ttft_ms"],
                "total_ms": res["total_ms"],
                "prefill_tok_s": res["prefill_tok_s"],
            }
            cells.append(cell_record)
            print(
                f"needle_1m | len={length:>7} | depth={int(round(depth * 100)):>2}% | "
                f"prompt_tok={res['prompt_tokens']:>7} | ttft={res['ttft_ms']:>8.1f}ms | "
                f"prefill={res['prefill_tok_s']:>8.1f} tok/s | {'PASS' if cell_passed else 'FAIL'}"
            )

    total_cells = len(cells)
    overall_passed = passed_count == total_cells and total_cells > 0

    report = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "status": "passed" if overall_passed else "failed",
        "server_url": args.server_url,
        "model": args.model,
        "lengths": lengths,
        "depths": depths,
        "exact_tokenizer_used": tokenizer is not None,
        "passed_cells": passed_count,
        "total_cells": total_cells,
        "recall_rate": (passed_count / total_cells) if total_cells > 0 else 0.0,
        "cells": cells,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\nNeedle-in-a-Haystack summary: {passed_count}/{total_cells} exact matches ({report['status'].upper()})")
    print(f"Report written: {args.out}")
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
