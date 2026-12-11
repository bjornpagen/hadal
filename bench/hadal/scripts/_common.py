# SPDX-License-Identifier: AGPL-3.0-only
"""Shared constants, fail-closed helpers, JSON/JSONL I/O, and HTTP/SSE clients for hadal scripts."""

from __future__ import annotations

import datetime as dt
import http.client
import json
import pathlib
import sys
import time
import urllib.parse
from typing import Any, NoReturn

MODEL_MAX_POSITIONS = 1_048_576
DEFAULT_MODEL_ID = "Qwen4-35B-A3B"
DEFAULT_TEACHER_MODEL = "Qwen/Qwen4-35B-A3B"
# Keeps 1M-token prompts under hadal-server's per-string 4 MiB JSON bound (matches bench/hadal/client.cc).
MAX_PART_BYTES = 1_048_576


def fail_closed(message: str, code: int = 2) -> NoReturn:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def read_json(path: pathlib.Path, label: str = "JSON file") -> Any:
    if not path.is_file():
        fail_closed(f"{label} not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        fail_closed(f"invalid JSON in {label} ({path}): {exc}")


def read_jsonl(path: pathlib.Path) -> list[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        fail_closed(f"file not found: {path}")
    rows: list[tuple[int, dict[str, Any]]] = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not (s := line.strip()):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            fail_closed(f"invalid JSON at {path}:{ln}: {exc}")
        if not isinstance(obj, dict):
            fail_closed(f"{path}:{ln} must be a JSON object")
        rows.append((ln, obj))
    return rows


def chunk_content(text: str) -> str | list[dict[str, str]]:
    if len(text.encode("utf-8")) <= MAX_PART_BYTES:
        return text
    return [{"type": "text", "text": text[i : i + MAX_PART_BYTES]} for i in range(0, len(text), MAX_PART_BYTES)]


def _post_open(server_url: str, path: str, payload: dict[str, Any], timeout_sec: float) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse, str]:
    parsed = urllib.parse.urlparse(server_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        fail_closed(f"invalid --server-url: {server_url}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = (http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection)(parsed.hostname, port, timeout=timeout_sec)
    target = f"{parsed.path.rstrip('/')}{path}"
    try:
        conn.request("POST", target, body=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json", "Connection": "close"})
        resp = conn.getresponse()
    except OSError as exc:
        conn.close()
        raise RuntimeError(f"HTTP connection failed ({target}): {exc}") from exc
    if resp.status != 200:
        err = resp.read().decode("utf-8", errors="replace")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status} from {target}: {err[:400]}")
    return conn, resp, target


def post_json(server_url: str, path: str, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
    conn, resp, target = _post_open(server_url, path, payload, timeout_sec)
    try:
        raw = resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from {target}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"expected JSON object from {target}")
    return doc


def post_chat_stream(server_url: str, payload: dict[str, Any], timeout_sec: float) -> dict[str, Any]:
    t_sent = time.perf_counter()
    conn, resp, _ = _post_open(server_url, "/v1/chat/completions", payload, timeout_sec)
    t_first: float | None = None
    content: list[str] = []
    reasoning: list[str] = []
    usage: dict[str, Any] = {}
    saw_done = False
    try:
        while raw_line := resp.readline():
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
            if choices := chunk.get("choices"):
                delta = choices[0].get("delta") or {}
                for key, sink in (("reasoning_content", reasoning), ("content", content)):
                    if isinstance(piece := delta.get(key), str) and piece:
                        t_first = t_first if t_first is not None else time.perf_counter()
                        sink.append(piece)
    finally:
        conn.close()

    t_end = time.perf_counter()
    if not saw_done:
        raise RuntimeError("SSE stream terminated before [DONE] sentinel")
    ttft_sec = (t_first - t_sent) if t_first is not None else (t_end - t_sent)
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    uncached = max(0, prompt_tokens - cached_tokens)
    return {
        "answer": "".join(content).strip(), "reasoning": "".join(reasoning),
        "ttft_ms": ttft_sec * 1000.0, "total_ms": (t_end - t_sent) * 1000.0,
        "prefill_tok_s": (uncached / ttft_sec) if ttft_sec > 0.0 and uncached > 0 else 0.0,
        "prompt_tokens": prompt_tokens, "cached_tokens": cached_tokens, "output_tokens": int(usage.get("completion_tokens", 0)),
    }
