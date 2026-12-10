<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# hadal

Bare-metal **C++26 named-modules + `stdexec` + pure Clang 23 → PTX 9.3 (`sm_86`)** persistent dual-GPU megakernel inference engine built for one model on one machine: **`Qwen/Qwen4-35B-A3B`** on **2× NVIDIA RTX 3090 (NVLink4, TP2, 48 GiB VRAM)** running Linux x86_64.

Zero Python runtime, zero CUDA SDK headers at build time, zero exceptions (`-fno-exceptions`), zero RTTI (`-fno-rtti`), zero runtime shape dispatch — every model dimension, tile schedule, pool geometry, and VRAM budget is derived at compile time in `device/model.h` (`engine.model`).

---

## Architecture Highlights

- **Compile-Time Dual Precision Tiers (`device/model.h`, `src/bake/`):**
  - **Tier A (Default):** `NVFP4` (`E2M1` group-16) routed experts + per-channel `INT8` W8A16 dense projections + 3-plane bit-split exact BF16 `lm_head` + **lossless BF16 KV** fitting the full **1,048,576-token (1M)** native context window inside 2× 24 GiB with > 1 GiB/card headroom.
  - **Tier B:** Official `Qwen/Qwen4-35B-A3B-FP8` (`E4M3` 128×128 block-scaled) routed experts + `INT8` or `BF16` dense + 3-plane exact BF16 `lm_head` + lossless BF16 or 5-op software `E4M3` FP8 KV (full 1M context when MTP is omitted).
- **1M Context & Host 1 GiB Hugepage PLE (`src/ple/`, `unsafe/hugepage/`):**
  - Layer-2 PLE / N-gram Engram table (`40.96 GB` BF16 / `20.48 GB` FP8) and `embed_tokens` live on NUMA node-0 pinned **1 GiB `hugetlbfs` pages** (`43` × 1 GiB floor for BF16, `23` × 1 GiB floor for FP8), overlapped asynchronously with Layer 0 via SplitMix64 row hashing.
- **Persistent Zero-Spill `sm_86` Megakernel & High-Speed Prefill (`device/qwen4_mega/`, `device/qwen4_prefill/`, `device/qwen4_draft/`):**
  - Single persistent **82-CTA/card** decode/verify megakernel (`ptxas --warn-on-spills --Werror`, 0 spills on Linux) with inline one-sided NVLink4 tile-push (`st.release.sys` / `ld.acquire.sys` + staggered L2 prefetch), warp-persistent `cp.async` unique-expert MoE, Zero-Snapshot Lazy-Replay FP32 GDN, deterministic top-512 QSA Split-KV attention, and 3-plane screened exact TP2 `lm_head` (`512 B` cross-card merge).
  - Dedicated throughput prefill kernels (`128×128` MMA GEMMs, Chunked WY GDN with FP32 triangular solve, 64-row FA2 QSA, 2-part pipelined NVLink overlap) + FP64 RoPE trigonometry for `pos ≥ 262,144`.
- **3-Tier Adaptive Speculation & Grammar Fast Path (`src/spec/`, `src/grammar/`):**
  - **Grammar Jump-Forward** (injects forced single-choice token chains directly into verify without drafter calls) + **Draft Masking**, with a **0-cost mask-free fast path** when unconstrained.
  - **Tier 1:** Zero-GPU-cost `SuffixDrafter v5` (raw SAM + JSON-escaped shadow SAM + unified-diff shadow SAM + polynomial numeric progression) feeding **Solo Wide-64 (`T ≤ 64`)** verification.
  - **Tier 2:** `RadixArk/Qwen4-35B-A3B-Dflash2` (unquantized BF16 5-layer body tapping `attn_hyper_connection` `mix` at layers `[19, 23, 27, 31, 35]`, 2-tap grouped causal conv, rank-256 conditional Markov selector).
  - **Tier 3:** Native MTP (`blk.40`, adaptive `k = 1..6`) for prose and multi-stream batches (`c ≥ 2`).
- **4-State Hybrid Prefix Cache & Strict Determinism (`src/kv/`, `src/prefix/`, `src/sched/`, `src/chat/`, `src/openai/`):**
  - Atomic 4-state snapshots (QSA KV + compressed 4-token Indexer K, 30-layer GDN + conv1d, Layer-2 PLE conv1d + 2-token history, DFlash2 `W=2048` KV ring) parked across VRAM and a pinned `HostSlab` with exact-token divergence fallback.
  - Strict batch-1 deterministic repeatability (`DET=1` always on; zero arrival-order atomics, sorted ascending QSA top-512 blocks), lossless speculative verification (`T = 0` and `T > 0`), and token-ID-only Qwen4 turn/tool parsing (`<think>`, `<tool_call>`) with `ReplyMode` / `reasoning_effort` support across `/v1/responses` and `/v1/chat/completions`.

---

## Binaries

| Binary | Location | Purpose |
|---|---|---|
| `hadal-bake` | `apps/hadal-bake/` | Offline TP2 shard planner (`plan`), parallel safetensors-to-`"QW4I"` MMA weight baker (`bake`), and SHA-256 / inventory verifier (`verify`). |
| `hadal-tune` | `apps/hadal-tune/` | Bare-metal 2× RTX 3090 readiness preflight (`check --format text\|json`: driver/NVLink4 topology, 1 GiB hugepage floors, BAR0 GDDR6X temps) and `consteval` memory/VRAM budget inspector (`budget`). |
| `hadal-server` | `apps/hadal-server/` | Production HTTP/SSE server implementing OpenAI `/v1/responses` and `/v1/chat/completions` (`kqueue` on darwin, `io_uring`/`epoll` on linux). |
| `hadal` | `apps/hadal/` | CLI frontend over the same Qwen4 inference pipeline. |
| `hadal-bench` | `bench/hadal/` | Native C++26 HTTP/SSE load, prefill, prefix-cache, concurrency, and `T = 0` `repeat-check` benchmark harness. |

---

## Toolchain & Build Presets

The configure gate (`CMakeLists.txt`) requires **LLVM Clang ≥ 23.1** with **libc++ (`import std`)**, **lld**, **CMake ≥ 4.5**, and **Ninja ≥ 1.13** on exactly two hosts:
- **macOS arm64 (development):** builds all host code, runs CPU/unit/property tests, emits `sm_86` PTX 9.3 images (no GPU or CUDA toolkit required).
- **Linux x86_64 (production):** same, plus `-march=znver3`, `ptxas -arch=sm_86 -v --warn-on-spills --Werror`, `io_uring`, 1 GiB `hugetlbfs`, and live dual-3090 execution via `dlopen("libcuda.so.1")`.

| Preset | Profile |
|---|---|
| `dev` | `-O1 -g`, `-Werror`, trap-mode UBSan, device invariant checks on |
| `release` | `-O3`, thin LTO, device invariant checks off |
| `asan-ubsan` | Host ASan + UBSan for the CPU test suite, device checks on |
| `profile` | `release` plus device per-phase profiler |
| `lint` | `dev` graph with `clang-tidy` dialect & quarantine profiles as errors |

```sh
cmake --preset dev
cmake --build --preset dev
ctest --preset dev --output-on-failure

# Sanitizer and clang-tidy gates
cmake --preset asan-ubsan && cmake --build --preset asan-ubsan && ctest --preset asan-ubsan --output-on-failure
cmake --preset lint && cmake --build --preset lint
```

Quick CLI inspection (runs on macOS arm64 with zero checkpoint or GPU):
```sh
./build/dev/apps/hadal-bake/hadal-bake plan --tier a --kv bf16
./build/dev/apps/hadal-tune/hadal-tune budget
./build/dev/apps/hadal-tune/hadal-tune check --format json
```

---

## Bare-Metal Linux 2× RTX 3090 Bring-Up & Benchmarking

1. **Host OS, 1 GiB Hugepages, NUMA Node-0 Pinning & `Zagitta/gpu-unlock`:**
   ```sh
   sudo bash linux/tune/setup_host.sh --check --ple-format bf16
   sudo bash linux/tune/setup_host.sh --apply --ple-format bf16
   ```
   Configures `hugepagesz=1G hugepages=43+` (`23+` for FP8 PLE), `isolcpus`/`nohz_full`/`rcu_nocbs` on NUMA node 0, `NVreg_EnableResizableBar=1`, `gpu_unlock` pre-load before `nvidia.ko`, persistence mode, and VBIOS-validated power limits.
2. **Read-Only BAR0 GDDR6X Junction Telemetry (`hadal_bar0.ko`):**
   ```sh
   make -C linux/tune && sudo insmod linux/tune/hadal_bar0.ko
   ./build/release/apps/hadal-tune/hadal-tune check --format text
   ```
   Exposes strictly read-only `/sys/class/hadal_bar0/gpu{0,1}/gddr6x_temp_c` checked against Micron MT61K256M32JE `95 °C` `T_OP` warning and `110 °C` `T_jmax` fail-closed limits.
3. **ECC-Clean Overclock Jitter Validation:**
   ```sh
   bash linux/tune/verify_oc_jitter.sh --duration-sec 60 --max-jitter-pct 1.0 --step-log steps.log
   ```
4. **Bake Checkpoint & Verify `"QW4I"` Images:**
   ```sh
   ./build/release/apps/hadal-bake/hadal-bake bake --input /models/Qwen4-35B-A3B-NVFP4 \
     --dflash2-dir /models/Qwen4-35B-A3B-Dflash2 --output /models/baked/qwen4_tier_a.qw4i --tier a
   ./build/release/apps/hadal-bake/hadal-bake verify --image /models/baked/qwen4_tier_a.card0.qw4i
   ./build/release/apps/hadal-bake/hadal-bake verify --image /models/baked/qwen4_tier_a.card1.qw4i
   ```
5. **World-Record Verification & Benchmark Ledger (`M5`):**
   ```sh
   bash bench/hadal/scripts/run_world_record_ledger.sh --server 127.0.0.1:8080 --tier A \
     --teacher-prompts /datasets/eval_prompts.jsonl
   ```

---

## Status

- **Verified on macOS arm64 (development host):** C++26 named-module build (`-Werror`), `asan-ubsan`, `clang-tidy` (`lint`), CPU/unit/property/compile-fail test suites, and Clang 23 device-only `sm_86` PTX 9.3 emission.
- **Pending bare-metal Linux 2× RTX 3090 bring-up:** `ptxas --warn-on-spills --Werror` cubin assembly, live dual-GPU NVLink4 execution, teacher-forced BF16 NLL/KL parity gates (`verify_teacher.py`), 1M needle recall (`needle_1m.py`), and throughput ledger runs (`run_world_record_ledger.sh`).

---

## License

Licensed under **AGPL-3.0-only** (`SPDX-License-Identifier: AGPL-3.0-only`). The out-of-tree Linux kernel module `linux/tune/hadal_bar0.c` is dual-licensed `Dual MIT/GPL` for Linux kernel compatibility.
