# SPDX-License-Identifier: AGPL-3.0-only
"""Convert one isolated nvidia-smi process capture to a Glimmer memory report."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def convert(args):
    backend, ranks = {"hadal": ("hadal-qwen4", 2), "muse": ("muse-glimmer", 1)}[args.label]
    require(args.pid > 0 and len(args.gpu) == len(set(args.gpu)) == ranks,
            f"{backend} requires a positive PID and {ranks} distinct GPU UUIDs in rank order")
    stem = args.directory / args.label
    raw = stem.with_suffix(".json").read_bytes()
    run = json.loads(raw)
    require(isinstance(run, dict) and run.get("schema_version") == 1 and run.get("backend") == backend
            and run.get("source_mode") == "live" and run.get("measurement_class") == "real_run"
            and isinstance(run.get("trials"), list) and run["trials"], "expected original live recording")
    machine = run.get("machine_id")
    for gpu in args.gpu:
        require(re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", gpu)
                and isinstance(machine, str) and gpu in machine, "invalid GPU UUID or wrong machine")
    digest = hashlib.sha256(raw).hexdigest()
    capture = stem.with_suffix(".csv").read_bytes()
    rows = list(csv.reader(io.StringIO(capture.decode("ascii")), skipinitialspace=True, strict=True))
    require(rows and rows.pop() == ["recording_sha256", digest], "incomplete capture or recording mismatch")
    peaks = dict.fromkeys(args.gpu, 0)
    stamps, seen = [], set()
    for row in rows:
        if len(row) == 2 and row[0] == "poll":
            require(not stamps or seen == peaks.keys(), "incomplete GPU coverage in poll")
            require(row[1].isdigit() and (not stamps or int(row[1]) > stamps[-1]), "invalid poll time")
            stamps.append(int(row[1]))
            seen.clear()
            continue
        require(stamps and len(row) == 3, "expected poll marker or GPU UUID, PID, MiB")
        gpu, pid, mib = row
        require(gpu in peaks and pid == str(args.pid), "unexpected GPU or compute process")
        require(gpu not in seen, "duplicate process sample on one GPU")
        require(mib.isdigit() and 0 < int(mib) <= 24 * 1024, "invalid per-process VRAM in MiB")
        peaks[gpu] = max(peaks[gpu], int(mib))
        seen.add(gpu)
    require(len(stamps) >= 2 and seen == peaks.keys(), "need complete polls before and after the run")
    gap = max(b - a for a, b in zip(stamps, stamps[1:]))
    source = (f"nvidia-smi used_gpu_memory MiB pid={args.pid} rank_order={','.join(args.gpu)} "
              f"polls={len(stamps)} max_gap_ms={gap} capture_sha256={hashlib.sha256(capture).hexdigest()}")
    report = {"recording_sha256": digest, "source": source}
    report.update({f"peak_vram_mib_rank{i}": peaks[gpu] for i, gpu in enumerate(args.gpu)})
    with (args.directory / f"{args.label}-memory.json").open("x", encoding="utf-8") as output:
        print(json.dumps(report, indent=2), file=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("label", choices=("hadal", "muse"))
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--gpu", required=True, nargs="+", metavar="UUID")
    try:
        convert(parser.parse_args())
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
