#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Offline sm_86 schedule sweep over qwen4_prefill/{gemm,qsa_fa2,gdn_wy} via Clang ValidKernelSchedule + ptxas."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import itertools
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

SM86_MAX_SMEM, SM86_RESERVED, SM86_REGS_PER_SCHED, SM86_REG_UNIT, SM86_MAX_WARPS = 100 * 1024, 1024, 16384, 256, 48
CLANG_CANDIDATES = ("/opt/local/libexec/llvm-23/bin/clang++", "clang++-23", "clang++")


@dataclass(frozen=True)
class Candidate:
    kernel: str
    m_tile: int
    n_tile: int
    k_tile: int
    stages: int
    producer_warps: int
    consumer_warps: int
    blocks_per_sm: int
    v_heads_per_cta: int
    regs_per_thread: int
    smem_bytes: int
    named_barriers: int

    @property
    def total_warps(self) -> int:
        return self.producer_warps + self.consumer_warps

    @property
    def active_warps_per_sm(self) -> int:
        return self.total_warps * self.blocks_per_sm


def align_up(v: int, u: int) -> int:
    return ((v + u - 1) // u) * u


def sm86_analytical_fits(c: Candidate) -> tuple[bool, str]:
    if c.total_warps < 1 or c.total_warps * 32 > 1024:
        return False, "threads_per_block"
    if c.active_warps_per_sm > SM86_MAX_WARPS:
        return False, "warps_per_sm"
    wps = c.blocks_per_sm * (align_up(c.total_warps, 4) // 4)
    reg_cap = min(255, ((SM86_REGS_PER_SCHED // wps) // SM86_REG_UNIT) * SM86_REG_UNIT // 32)
    if c.regs_per_thread > reg_cap:
        return False, f"regs({c.regs_per_thread}>{reg_cap})"
    smem_per_sm = c.blocks_per_sm * (align_up(c.smem_bytes, 128) + SM86_RESERVED)
    if c.smem_bytes > SM86_MAX_SMEM - SM86_RESERVED or smem_per_sm > SM86_MAX_SMEM:
        return False, f"smem({smem_per_sm}>{SM86_MAX_SMEM})"
    return True, "fits"


def generate_candidates(kernels: set[str]) -> list[Candidate]:
    out: list[Candidate] = []
    if "gemm" in kernels:
        for mt, nt, kt, st, pw, cw, bps in itertools.product(
            (64, 128), (64, 128), (64, 128), (2, 3), (2, 4), (4, 8), (1, 2)
        ):
            stage_b = align_up((nt * kt * 2) + (mt * kt * 2), 128)
            epi_b = align_up(mt * (nt + 8) * 2, 128)
            smem = 128 + max(st * stage_b, epi_b)
            out.append(Candidate("gemm", mt, nt, kt, st, pw, cw, bps, 0, 160 if bps == 1 else 96, smem, 3))
    if "qsa_fa2" in kernels:
        for mt, nt, st, cw, bps in itertools.product((32, 64), (32, 64), (2, 3), (4, 8), (1, 2)):
            smem = 128 + mt * 512 + (st + 1) * nt * 512 + mt * nt * 4 + mt * (nt + 8) * 2
            out.append(Candidate("qsa_fa2", mt, nt, 256, st, 0, cw, bps, 0, 192 if bps == 1 else 128, smem, 5))
    if "gdn_wy" in kernels:
        for mt, st, vh, wpv, bps in itertools.product((16, 32), (2, 3), (1, 2), (2, 4), (1, 2)):
            tile_b = mt * 256
            smem = 128 + st * (2 + vh) * tile_b + vh * (tile_b + mt * mt * 4 + mt * (mt + 8) * 2 + mt * 8) + 2048
            out.append(Candidate("gdn_wy", mt, 128, 128, st, 0, vh * wpv, bps, vh, 248 if bps == 1 else 128, smem, vh + 1))
    return out


def render_probe_cu(c: Candidate) -> str:
    swiz_bytes = 512 if c.kernel == "qsa_fa2" else c.k_tile * 2
    concept = "prims::WarpSpecializedSchedule" if c.kernel == "gemm" else "prims::ValidKernelSchedule"
    ws_body = (
        f"\tstatic constexpr int stages = {c.stages};\n"
        f"\tusing Producers = prims::Warps<0, {c.producer_warps}>;\n"
        f"\tusing Consumers = prims::Warps<{c.producer_warps}, {c.consumer_warps}>;\n"
        f"\tusing ActSwizzle = prims::fragment::XorSwizzle<{swiz_bytes}, {c.m_tile}>;\n"
        if c.kernel == "gemm"
        else ""
    )
    extra = (
        f"static_assert(prims::fragment::conflict_free<prims::fragment::XorSwizzle<{swiz_bytes}, {c.m_tile}>>());\n"
        if c.kernel in ("qsa_fa2", "gdn_wy")
        else ""
    )
    return (
        '#include "prims/budget.h"\n#include "prims/fragment.h"\n'
        "using namespace engine::device;\nstruct CandidateSchedule {\n"
        f"\tstatic constexpr prims::Budget budget = {{.threads = {c.total_warps * 32}, "
        f".registers_per_thread = {c.regs_per_thread}, .shared_bytes = {c.smem_bytes}, .blocks_per_sm = {c.blocks_per_sm}}};\n"
        f"\tstatic constexpr int smem_bytes = {c.smem_bytes};\n\tstatic constexpr int named_barriers_used = {c.named_barriers};\n"
        f"{ws_body}}};\nstatic_assert({concept}<CandidateSchedule>);\n{extra}"
        f'extern "C" __attribute__((global, launch_bounds({c.total_warps * 32}, {c.blocks_per_sm}))) '
        "void sweep_probe(unsigned* out) { if (out != nullptr) { *out = static_cast<unsigned>(CandidateSchedule::smem_bytes); } }\n"
    )


def find_clang(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in CLANG_CANDIDATES:
        if found := shutil.which(cand):
            return found
    raise SystemExit("clang++ 23 not found; pass --clang /path/to/clang++")


def evaluate_candidate(c: Candidate, repo: Path, clang: str, ptxas: str | None, dry_run: bool) -> dict[str, object]:
    fits, reason = sm86_analytical_fits(c)
    rec: dict[str, object] = {**asdict(c), "active_warps_per_sm": c.active_warps_per_sm, "status": reason, "local_spills": 0, "ptxas_regs": None}
    if not fits or dry_run:
        rec["status"] = "analytical_ok" if fits else f"reject:{reason}"
        return rec
    with tempfile.TemporaryDirectory(prefix="hadal_sweep_") as td:
        cu, ptx, cubin = Path(td) / "probe.cu", Path(td) / "probe.ptx", Path(td) / "probe.cubin"
        cu.write_text(render_probe_cu(c))
        cmd = [
            clang, "-x", "cuda", "--cuda-gpu-arch=sm_86", "--cuda-device-only", "-nocudainc", "-nocudalib",
            "-std=c++26", "-fno-exceptions", "-fno-rtti", "-O3", "-Xclang", "-target-feature", "-Xclang", "+ptx93",
            "-DENGINE_PTX_ISA=93", "-DENGINE_DEVICE_CHECKS=0", "-DENGINE_DEVICE_PROFILER=0",
            f"-I{repo / 'device'}", "-Werror", "-S", "-o", str(ptx), str(cu),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            err = next((ln.strip() for ln in res.stderr.splitlines() if "error:" in ln), "clang_fail")
            rec["status"] = f"reject:{err[:72]}"
            return rec
        rec["local_spills"] = len(re.findall(r"\.local\b", ptx.read_text()))
        if ptxas is None:
            rec["status"] = "ptx_ok" if rec["local_spills"] == 0 else "reject:ptx_local_spill"
            return rec
        pres = subprocess.run([ptxas, "-arch=sm_86", "-v", "--warn-on-spills", "--Werror", "-o", str(cubin), str(ptx)],
                              capture_output=True, text=True, check=False)
        if pres.returncode != 0:
            rec["status"] = "reject:ptxas_fail"
            return rec
        if m := re.search(r"Used\s+(\d+)\s+registers", pres.stderr):
            rec["ptxas_regs"] = int(m.group(1))
        rec["status"] = "ptxas_ok"
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description="SM86 ValidKernelSchedule + ptxas offline schedule sweep.")
    ap.add_argument("--kernels", default="gemm,qsa_fa2,gdn_wy")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ptx-only", action="store_true")
    ap.add_argument("--clang", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", dest="json_out", type=Path, default=None)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parents[3]
    cands = generate_candidates(set(args.kernels.split(",")))
    if args.limit > 0:
        cands = cands[: args.limit]
    clang = "" if args.dry_run else find_clang(args.clang)
    ptxas = None if (args.dry_run or args.ptx_only) else shutil.which("ptxas")

    results = [evaluate_candidate(c, repo, clang, ptxas, args.dry_run) for c in cands]
    passed = sorted((r for r in results if not str(r["status"]).startswith("reject:")),
                    key=lambda r: (str(r["kernel"]), -int(r["active_warps_per_sm"]), -int(r["smem_bytes"]), int(r["regs_per_thread"])))
    mode = "dry-run" if args.dry_run else ("ptx-only" if ptxas is None else "ptxas")
    print(f"Evaluated {len(results)} candidates ({len(passed)} passed, mode={mode})")
    print(f"{'kernel':8s} {'tile':11s} {'stg':>3s} {'warps':>7s} {'bps':>3s} {'vh':>2s} {'smem':>7s} {'reg':>4s} {'w/sm':>4s} {'status'}")
    for r in passed[:30]:
        tile, warps = f"{r['m_tile']}x{r['n_tile']}x{r['k_tile']}", f"{r['producer_warps']}+{r['consumer_warps']}"
        print(f"{r['kernel']:8s} {tile:11s} {r['stages']:3d} {warps:>7s} {r['blocks_per_sm']:3d} {r['v_heads_per_cta']:2d} {r['smem_bytes']:7d} {r['regs_per_thread']:4d} {r['active_warps_per_sm']:4d} {r['status']}")
    if args.json_out:
        args.json_out.write_text(json.dumps({"passed": passed, "total": len(results)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
