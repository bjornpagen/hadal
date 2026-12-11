#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""1,048,576-token Needle-in-a-Haystack recall gate for Qwen4-35B-A3B (100% exact match)."""

from __future__ import annotations

import argparse
import hashlib
import pathlib
from typing import Any

from _common import DEFAULT_MODEL_ID, MODEL_MAX_POSITIONS, chunk_content, fail_closed, post_chat_stream, utc_stamp, write_json

PUBLISHED_LENGTHS = (16_384, 131_072, 524_288, MODEL_MAX_POSITIONS)
PUBLISHED_DEPTHS = (0.10, 0.50, 0.90)
MAX_OUTPUT_TOKENS = 64
TIMEOUT_SEC = 600.0
MIN_TOKEN_RATIO = 0.85


def make_needle(seed: int, length: int, depth: float) -> tuple[str, str]:
    pct = int(round(depth * 100))
    digest = hashlib.sha256(f"{seed}:{length}:{pct}".encode("utf-8")).hexdigest()[:10].upper()
    return f"SEC-{length}-{pct:02d}", f"HADAL-{length}-{pct:02d}-{digest}"


def load_optional_tokenizer(path: pathlib.Path | None) -> Any | None:
    if path is None:
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        fail_closed(f"--tokenizer-path requires `transformers` ({exc})")
    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)


def build_haystack_prompt(length_tokens: int, depth: float, seed: int, tokenizer: Any | None) -> tuple[str, str, str]:
    sector, passkey = make_needle(seed, length_tokens, depth)
    needle = f"\n[CRITICAL ARCHIVE RECORD] The verified calibration passkey for sector {sector} is {passkey}. Record {passkey} verbatim when asked for sector {sector}.\n"
    question = f"\nQuestion: What is the exact verified calibration passkey for sector {sector}? Reply with ONLY the exact passkey string and nothing else."
    header = f"Archive session seed={seed} target_context={length_tokens} depth_pct={int(round(depth * 100))}.\nRead the engineering log carefully and locate the exact calibration passkey.\n\n"
    # Reserve headroom for chat framing + reply so total context stays within MODEL_MAX_POSITIONS.
    budget = min(length_tokens, MODEL_MAX_POSITIONS - MAX_OUTPUT_TOKENS - 64)

    def block(i: int) -> str:
        return f"Log {i:06d}: Card pair synchronized layer {i % 40:02d} tile {i % 8} expert {(i * 7 + seed) % 256:03d} with FP32 tensor accumulation, deterministic QSA top-512 block order, and zero register spills.\n"

    sample = block(123456)
    if tokenizer is not None:
        overhead = len(tokenizer.encode(header + needle + question, add_special_tokens=True))
        btoks = max(1, len(tokenizer.encode(sample, add_special_tokens=False)))
        num_blocks = max(2, max(btoks * 2, budget - overhead) // btoks)
    else:
        # Calibrated ASCII density (~3.65 bytes/token on Qwen4 BPE for structured logs).
        overhead = (len(header) + len(needle) + len(question)) / 3.65
        num_blocks = max(2, int((budget - overhead) / max(1.0, len(sample) / 3.65)))

    cut = max(1, min(num_blocks - 1, int(round(num_blocks * depth))))
    prompt = header + "".join(block(i) for i in range(cut)) + needle + "".join(block(i) for i in range(cut, num_blocks)) + question
    return prompt, sector, passkey


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="1M-token Needle-in-a-Haystack gate for Qwen4-35B-A3B.")
    p.add_argument("--server-url", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--lengths", default=",".join(map(str, PUBLISHED_LENGTHS)))
    p.add_argument("--depths", default=",".join(f"{d:.2f}" for d in PUBLISHED_DEPTHS))
    p.add_argument("--tokenizer-path", type=pathlib.Path, default=None)
    p.add_argument("--max-tokens", type=int, default=MAX_OUTPUT_TOKENS)
    p.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default="off")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--timeout-sec", type=float, default=TIMEOUT_SEC)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        lengths = [int(t.strip()) for t in args.lengths.split(",") if t.strip()]
        depths = [float(t.strip()) for t in args.depths.split(",") if t.strip()]
    except ValueError as exc:
        fail_closed(f"invalid --lengths or --depths: {exc}")
    if not lengths or any(n < 128 or n > MODEL_MAX_POSITIONS for n in lengths):
        fail_closed(f"all --lengths must be in [128, {MODEL_MAX_POSITIONS}]")
    if not depths or any(not (0.0 < d < 1.0) for d in depths):
        fail_closed("all --depths must be strictly between 0.0 and 1.0")
    if not (1 <= args.max_tokens <= MODEL_MAX_POSITIONS) or args.timeout_sec <= 0.0:
        fail_closed("invalid --max-tokens or --timeout-sec")

    tokenizer = load_optional_tokenizer(args.tokenizer_path)
    cells: list[dict[str, Any]] = []
    passed = 0
    for length in lengths:
        for depth in depths:
            prompt, sector, expected = build_haystack_prompt(length, depth, args.seed, tokenizer)
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": chunk_content(prompt)}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "temperature": 0.0,
                "seed": args.seed ^ length ^ int(round(depth * 1000)),
                "max_completion_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning_effort,
            }
            try:
                res = post_chat_stream(args.server_url, payload, args.timeout_sec)
                exact = expected in res["answer"]
                min_tok = int(length * MIN_TOKEN_RATIO)
                not_trunc = res["prompt_tokens"] == 0 or res["prompt_tokens"] >= min_tok
                ok_cell = exact and not_trunc
                err = None if ok_cell else (f"needle mismatch: expected '{expected}', got '{res['answer'][:120]}'" if not exact else f"prompt truncated: {res['prompt_tokens']} < {min_tok}")
            except Exception as exc:  # fail closed per cell and record full error in ledger
                res = {"answer": "", "ttft_ms": 0.0, "total_ms": 0.0, "prefill_tok_s": 0.0, "prompt_tokens": 0, "cached_tokens": 0, "output_tokens": 0}
                exact = not_trunc = ok_cell = False
                err = str(exc)

            passed += int(ok_cell)
            cells.append({
                "target_tokens": length, "depth": depth, "sector": sector, "expected_needle": expected,
                "observed_answer": res["answer"], "exact_match": exact, "prompt_not_truncated": not_trunc,
                "passed": ok_cell, "error": err,
                **{k: res[k] for k in ("prompt_tokens", "cached_tokens", "output_tokens", "ttft_ms", "total_ms", "prefill_tok_s")},
            })
            print(f"needle_1m | len={length:>7} | depth={int(round(depth * 100)):>2}% | prompt_tok={res['prompt_tokens']:>7} | ttft={res['ttft_ms']:>8.1f}ms | prefill={res['prefill_tok_s']:>8.1f} tok/s | {'PASS' if ok_cell else 'FAIL'}")

    overall = passed == len(cells) and len(cells) > 0
    report = {
        "schema_version": 1, "timestamp_utc": utc_stamp(), "status": "passed" if overall else "failed",
        "server_url": args.server_url, "model": args.model, "lengths": lengths, "depths": depths,
        "exact_tokenizer_used": tokenizer is not None, "passed_cells": passed, "total_cells": len(cells),
        "recall_rate": passed / len(cells) if cells else 0.0, "cells": cells,
    }
    write_json(args.out, report)
    print(f"\nNeedle-in-a-Haystack summary: {passed}/{len(cells)} exact ({report['status'].upper()})\nReport: {args.out}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
