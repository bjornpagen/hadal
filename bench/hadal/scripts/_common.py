# SPDX-License-Identifier: AGPL-3.0-only
"""Shared constants, fail-closed helpers, and JSON/JSONL I/O for hadal scripts."""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
from typing import Any, NoReturn

MODEL_MAX_POSITIONS = 1_048_576
DEFAULT_MODEL_ID = "Qwen4-35B-A3B"
DEFAULT_TEACHER_MODEL = "Qwen/Qwen4-35B-A3B"


def fail_closed(message: str, code: int = 2) -> NoReturn:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def fresh(path: pathlib.Path) -> None:
    if path.exists() or path.is_symlink():
        fail_closed(f"refusing to replace an existing artifact: {path}")


def write_json(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        fail_closed("duplicate JSON key")
    return result


def read_json(path: pathlib.Path, label: str = "JSON file") -> Any:
    if not path.is_file():
        fail_closed(f"{label} not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    except ValueError as exc:
        fail_closed(f"invalid JSON in {label} ({path}): {exc}")


def read_jsonl(path: pathlib.Path) -> list[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        fail_closed(f"file not found: {path}")
    rows: list[tuple[int, dict[str, Any]]] = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not (s := line.strip()):
            continue
        try:
            obj = json.loads(s, object_pairs_hook=unique_keys)
        except ValueError as exc:
            fail_closed(f"invalid JSON at {path}:{ln}: {exc}")
        if not isinstance(obj, dict):
            fail_closed(f"{path}:{ln} must be a JSON object")
        rows.append((ln, obj))
    return rows
