#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Measure exact archive key recall. Context lengths include 64 reserved reply tokens."""

from __future__ import annotations

import argparse
import http.client
import itertools
import json
import math
import pathlib
import random
import urllib.request

from _common import DEFAULT_MODEL_ID, MODEL_MAX_POSITIONS, fail_closed, fresh, utc_stamp, write_json

REPLY = 64


def read_answer(response: http.client.HTTPResponse, model: str) -> dict:
    if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
        raise ValueError("expected HTTP 200 text/event-stream")

    def frame() -> bytes:
        line = response.readline()
        if not line.startswith(b"data: ") or response.readline() not in (b"\n", b"\r\n"):
            raise ValueError("missing or incomplete Chat event")
        return line[6:].rstrip(b"\r\n")

    def chunk() -> dict:
        event = json.loads(frame())
        if "error" in event or event["model"] != model or event["object"] != "chat.completion.chunk":
            raise ValueError(f"unexpected Chat event {event}")
        return event

    pieces = []
    for i in itertools.count():
        event = chunk()
        choice, = event["choices"]
        if "usage" in event or choice["index"] != 0:
            raise ValueError("expected one Chat choice before usage")
        delta, reason = choice["delta"], choice["finish_reason"]
        if reason is not None:
            if reason != "stop" or delta != {} or not pieces:
                raise ValueError(f"incomplete reply ({reason})")
            break
        if i == 0:
            if delta != {"role": "assistant", "content": ""}:
                raise ValueError("missing assistant role")
        elif delta.keys() == {"content"} and isinstance(delta["content"], str) and delta["content"]:
            pieces.append(delta["content"])
        else:
            raise ValueError("expected answer text")
    tail = chunk()
    if tail["choices"] != [] or frame() != b"[DONE]" or response.read(1):
        raise ValueError("expected usage then [DONE] at end of stream")
    usage = tail["usage"]
    prompt, output, total = usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
    if (any(type(n) is not int for n in (prompt, output, total, cached, reasoning))
            or not 0 <= cached <= prompt or prompt <= 0 or not 0 < output <= REPLY or reasoning != 0
            or not prompt + output == total <= MODEL_MAX_POSITIONS):
        raise ValueError(f"inconsistent token usage {usage}")
    return {"observed_answer": "".join(pieces), "prompt_tokens": prompt, "cached_tokens": cached, "output_tokens": output}


def ask(args: argparse.Namespace, left: str, key: str, right: str) -> dict:
    prompt = f"{left}\nArchive key: {key}\n{right}\nReply with only the exact archive key, including HADAL-."
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "reasoning_effort": "off", "max_completion_tokens": REPLY, "stream": True, "stream_options": {"include_usage": True}}
    request = urllib.request.Request(args.server_url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=args.timeout_sec) as response:
        return read_answer(response, args.model)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-url", required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--lengths", type=lambda s: list(map(int, s.split(","))), default=f"16384,131072,524288,{MODEL_MAX_POSITIONS}")
    p.add_argument("--depths", type=lambda s: list(map(float, s.split(","))), default="0.10,0.50,0.90")
    p.add_argument("--seed", type=int, default=20261209)
    p.add_argument("--timeout-sec", type=float, default=600)
    args = p.parse_args()
    fresh(args.out)
    if not all(128 <= n <= MODEL_MAX_POSITIONS for n in args.lengths) or not all(0 < d < 1 for d in args.depths):
        p.error(f"lengths must be in [128, {MODEL_MAX_POSITIONS}] and depths in (0, 1)")
    if not 0 < args.timeout_sec < math.inf:
        p.error("timeout must be positive and finite")

    # Qwen splits each decimal digit into a single token. Measure the fixed framing with a separate key.
    errors = (OSError, http.client.HTTPException, ValueError, TypeError, AttributeError, KeyError)
    try:
        overhead = ask(args, "0", "HADAL-000000000000", "0")["prompt_tokens"] - 2
    except errors as exc:
        fail_closed(f"cannot measure prompt framing: {exc}")
    cells = []
    for length, depth in itertools.product(args.lengths, args.depths):
        size = length - REPLY - overhead
        cut = round(size * depth)
        if not 0 < cut < size:
            p.error(f"context {length} cannot accommodate depth {depth}")
        rng = random.Random(f"{args.seed}:{length}:{depth}")
        key = f"HADAL-{rng.randrange(1, 10**12):012d}"
        digits = "".join(rng.choices("0123456789", k=size))
        cell = {"context_tokens": length, "depth": depth, "expected_needle": key}
        try:
            cell.update(ask(args, digits[:cut], key, digits[cut:]))
            cell["passed"] = cell["observed_answer"] == key and cell["prompt_tokens"] == length - REPLY
        except errors as exc:
            cell.update(passed=False, error=str(exc))
        cells.append(cell)
        print(f"{length} tokens at {depth:.0%} | {'PASS' if cell['passed'] else 'FAIL'}", flush=True)

    passed = sum(c["passed"] for c in cells)
    status = "passed" if passed == len(cells) else "failed"
    write_json(args.out, {"schema_version": 2, "timestamp_utc": utc_stamp(), "model": args.model, "server_url": args.server_url,
                          "status": status, "reserved_output_tokens": REPLY, "seed": args.seed,
                          "passed_cells": passed, "total_cells": len(cells), "cells": cells})
    return int(status == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
