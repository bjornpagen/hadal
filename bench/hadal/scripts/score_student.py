# SPDX-License-Identifier: AGPL-3.0-only
"""Score teacher support and actual targets with Hadal's offline two-card LM head."""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import struct
import subprocess
import tempfile

from _common import DEFAULT_MODEL_ID, DEFAULT_TEACHER_MODEL, MODEL_MAX_POSITIONS, fail_closed, write_json
from verify_teacher import load_prompts, read_row, read_scores


def pack(ids: list[int]) -> bytes:
    if any(i > 0xFFFFFFFF for i in ids):
        fail_closed("token outside the scorer's integer range")
    return struct.pack(f"<I{len(ids)}I", len(ids), *ids)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scorer", type=pathlib.Path, required=True)
    p.add_argument("--image", type=pathlib.Path, required=True)
    p.add_argument("--prompts-file", type=pathlib.Path, required=True)
    p.add_argument("--teacher-cache", type=pathlib.Path, required=True)
    p.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--model", default=DEFAULT_MODEL_ID, choices=[DEFAULT_MODEL_ID])
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    prompts = load_prompts(args.prompts_file, MODEL_MAX_POSITIONS)
    digest = hashlib.sha256(args.prompts_file.read_bytes()).hexdigest()
    teacher = read_scores(args.teacher_cache, args.teacher_model, "BF16", digest, prompts)
    sequences = {}
    with tempfile.TemporaryDirectory() as directory:
        request = pathlib.Path(directory) / "prefixes"
        output = pathlib.Path(directory) / "scores"
        with request.open("wb") as stream:
            for sid, ids in prompts.items():
                stream.write(pack(ids))
                for pos, target in enumerate(ids[1:]):
                    support = read_row(teacher[sid][pos], target, f"teacher {sid}[{pos}]")
                    stream.write(pack(sorted(support)))
        with output.open("wb") as stream:
            result = subprocess.run([args.scorer.resolve(), args.image, request], stdout=stream, check=False)
        if result.returncode:
            with output.open("rb") as stream:
                stream.seek(max(0, output.stat().st_size - 1024))
                fail_closed(f"hadal-score exited {result.returncode}: {stream.read().decode(errors='replace')}")
        with output.open(encoding="ascii") as stream:
            sources = stream.readline().strip()
            if not re.fullmatch("[0-9a-f]{64}", sources):
                fail_closed("scorer omitted the verified source identity")
            for sid, ids in prompts.items():
                rows = []
                for pos, target in enumerate(ids[1:]):
                    row = []
                    for token in sorted(pair[0] for pair in teacher[sid][pos]):
                        fields = stream.readline().split()
                        if len(fields) != 2 or fields[0] != str(token):
                            fail_closed(f"unexpected scorer output at {sid}[{pos}] for token {token}")
                        row.append([token, float(fields[1])])
                    read_row(row, target, f"student {sid}[{pos}]")
                    rows.append(row)
                sequences[sid] = rows
            if stream.readline():
                fail_closed("extra scorer output")
    write_json(args.out, {"schema_version": 2, "model": args.model, "tier": "A", "sources_sha256": sources,
                          "corpus_sha256": digest, "sequences": sequences})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        fail_closed(str(exc))
