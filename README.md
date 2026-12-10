<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# hadal

**`hadal`** is a bare-metal inference engine built from scratch in **C++26 named modules**, **`stdexec`**, and **Clang 23 → PTX 9.3 (`sm_86`)** for one model on one machine:

> **`Qwen/Qwen4-35B-A3B`** (native **1,048,576-token** context) on **2× NVIDIA RTX 3090 (NVLink4, TP2, 48 GiB VRAM)** running Linux x86_64.

There is **no Python runtime**, **no PyTorch/CUDA SDK header dependency at build time**, **no exceptions** (`-fno-exceptions`), **no RTTI** (`-fno-rtti`), and **no runtime shape dispatch**. Every model dimension, tensor-parallel split, tile schedule, workspace offset, KV block geometry, and 24 GiB per-card VRAM budget is derived once at compile time in [`device/model.h`](device/model.h) and checked with `static_assert`.

---

## Table of Contents

1. [Why Build a Single-Model Bare-Metal Engine? (First Principles)](#1-why-build-a-single-model-bare-metal-engine-first-principles)
2. [How `Qwen4-35B-A3B` Works — and How `hadal` Runs One Token](#2-how-qwen4-35b-a3b-works--and-how-hadal-runs-one-token)
3. [Compile-Time Precision Tiers & Memory Budgets](#3-compile-time-precision-tiers--memory-budgets)
4. [GPU Kernel Architecture (Pure Clang 23 → PTX 9.3)](#4-gpu-kernel-architecture-pure-clang-23--ptx-93)
5. [Speculative Decoding, Constrained Generation, & 4-State Prefix Cache](#5-speculative-decoding-constrained-generation--4-state-prefix-cache)
6. [Codebase Architecture: C++26 Modules & Quarantine Zones](#6-codebase-architecture-c26-modules--quarantine-zones)
7. [Bare-Metal Linux Host Setup & Required Kernel Modules](#7-bare-metal-linux-host-setup--required-kernel-modules)
8. [Building & Running the Test Suite (Parallel by Default)](#8-building--running-the-test-suite-parallel-by-default)
9. [End-to-End Usage: Plan, Bake, Serve, Chat, Benchmark](#9-end-to-end-usage-plan-bake-serve-chat-benchmark)
10. [Verification Status & License](#10-verification-status--license)

---

## 1. Why Build a Single-Model Bare-Metal Engine? (First Principles)

### The Physics of LLM Inference
Large-language-model serving splits into two completely different hardware regimes:

1. **Decode (generating tokens one step at a time)** is **memory-bandwidth bound**. To emit a single token for a sparse Mixture-of-Experts model, the GPUs read `~3.32B` active parameters out of GDDR6X and perform only a handful of floating-point operations per byte loaded. Every kernel launch gap, Python/C++ dispatch stall, or PCIe synchronization wait shows up directly as lost tokens/second.
2. **Prefill (reading the prompt) and Speculative Verification (scoring `T = 8..64` candidate tokens in parallel)** are **compute bound**. Once the GPUs process 16–64 tokens simultaneously, the same weight read feeds full `mma.sync.m16n8k16` tensor-core tiles, turning idle ALUs into free tokens.

### Why 2× RTX 3090 + NVLink4 Beats Much Newer Single Cards
Two water-cooled GA102 RTX 3090s connected by an NVLink4 bridge form a remarkably balanced hardware target:

| Hardware Resource | Per RTX 3090 (`sm_86`) | Dual-Card TP2 Aggregate | Why It Matters |
|---|---:|---:|---|
| **VRAM** | `24 GiB` GDDR6X | **`48 GiB`** | Fits the entire active model + drafters + **full 1,048,576-token lossless BF16 KV cache** (Tier A) with `> 1.3 GiB/card` headroom. |
| **Memory Bandwidth** | `936 GB/s` stock (`~1,050–1,080 GB/s` ECC-clean OC) | **`1,872 GB/s`** stock (**`~2,100–2,160 GB/s`** OC) | **Higher raw VRAM bandwidth than a single RTX 5090 (`1,792 GB/s`).** |
| **BF16→FP32 Tensor Cores** | `71 TFLOPS` stock → **`~120–135 TFLOPS`** unlocked | **`142 TFLOPS`** stock → **`~240–270 TFLOPS`** unlocked | GeForce GA102 artificially caps FP32-accumulate tensor throughput at half rate; [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) restores full hardware speed at driver init with zero VBIOS flash and bit-identical results. |
| **Card-to-Card Interconnect** | 4× NVLink Gen3 links (`NV4`) | **`52.6 GB/s` bidirectional**, `~1–2 µs` latency | Enables **inline one-sided peer stores** (`st.release.sys` / `ld.acquire.sys`) directly inside the persistent decode kernel — no NCCL launches, no host round-trips, no PCIe bounce. |
| **Host RAM (EPYC 7v13, NUMA 0)** | `≥ 128 GiB` DDR4 ECC | **`43 × 1 GiB` hugepages** (BF16 PLE) / **`23 × 1 GiB`** (FP8 PLE) | Holds the huge but sparsely accessed Layer-2 PLE N-gram table (`38.15 GiB` BF16) and `embed_tokens` (`0.95 GiB`) pinned on NUMA node 0 without consuming a single byte of GPU VRAM. |

### Why Generic Stacks Leave Performance on the Table
Generic serving engines (Python + vLLM / SGLang / PyTorch) pay for generality at every layer:
- **Hundreds of separate kernel launches per token** across 40 layers × (Hyper-Connections + GDN/QSA + MoE + NVLink all-reduces + sampling).
- **Generic NCCL collectives** instead of inline 4 KiB–256 KiB one-sided peer tile pushes overlapped with compute.
- **Runtime shape branches, dynamic scratch allocation, and regex/text-scan parsers** on the hot path.

`hadal` eliminates all of them by specializing completely to **`Qwen4-35B-A3B` on 2× RTX 3090**:
- One persistent **82-CTA/card** decode/verify megakernel runs an entire step across all 40 layers without returning to the host.
- Weights are offline-packed by `hadal-bake` into 128-byte-aligned, MMA-pre-permuted `"QW4I"` images ready for direct `cp.async` + register dequantization into `mma.sync.m16n8k16`.
- Host orchestration uses lock-free `stdexec` senders (`engine.exec`) over an `io_uring` (Linux) / `kqueue` (macOS) event loop — zero Python anywhere in the serving path.

---

## 2. How `Qwen4-35B-A3B` Works — and How `hadal` Runs One Token

`Qwen4-35B-A3B` is a **56.82B-parameter** hybrid sparse architecture with **`~3.32B` active arithmetic parameters per token** and a **1,048,576-token (1M)** native context window:
- **`20.48B`** — Layer-2 **PLE / N-gram Engram** lookup table (lives in **host 1 GiB hugepage RAM**, only 16 tiny rows fetched per token).
- **`35.04B`** — 40-layer decoder trunk (**30 Gated DeltaNet** recurrent layers + **10 Qwen Sparse Attention** layers, every layer paired with a **256-expert top-8 MoE + 1 shared expert**, linked by **4-lane Hyper-Connections**).
- **`0.86B`** — Native **Multi-Token Prediction (`blk.40`)** layer (1 QSA + MoE block sharing `embed_tokens` and `lm_head`).
- **`0.45B`** — Vision encoder (text-only today; `inputs_embeds` hook reserved).
- Plus **`RadixArk/Qwen4-35B-A3B-Dflash2`** — a 5-layer unquantized BF16 speculative drafter that taps internal hidden states from the trunk to draft 7 tokens in a single parallel block.

### End-to-End Forward Pass (TP2 Across GPU 0 & GPU 1)

```text
  Host NUMA Node-0 (Pinned 1 GiB Hugepages)
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. embed_tokens[tok] (4 KiB/tok)  ──► broadcast to 4 HC lanes       │
  │ 2. SplitMix64 bigram+trigram hash ──► async gather 16 PLE rows      │
  │    (4 KiB/tok BF16 or 2 KiB FP8)      overlapped with Layer 0       │
  └──────────────────────────────────────────────┬──────────────────────┘
                                                 ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 40 Decoder Layers (h[0..3] = 4 × 2048 Hyper-Connection residual)    │
  │                                                                     │
  │  Layer 1 (1-indexed Layer 2) ONLY:                                  │
  │    PLE projection -> signed-sqrt gate -> dilated causal conv1d      │
  │    (k=4, d=3, state_len=9) -> inject into h[0..3]                   │
  │                                                                     │
  │  For each layer l = 0..39:                                          │
  │    (a) attn_hyper_connection mix: h[0..3] ──► sub_in [2048]         │
  │        └─ at l ∈ {19,23,27,31,35}: save sub_in tap for DFlash2      │
  │                                                                     │
  │    (b) Token Mixer (3:1 hybrid cadence):                            │
  │        • l % 4 != 3 (30 layers): Gated DeltaNet (GDN)               │
  │            TP2 split: 8 K / 16 V heads/card, conv1d(k=4)+SiLU,      │
  │            FP32 recurrent state S (30 MiB/slot/card), sigmoid gate  │
  │        • l % 4 == 3 (10 layers): Qwen Sparse Attention (QSA)        │
  │            TP2 split: 8 Q / 1 KV head/card, dim 256, mRoPE 64       │
  │            (FP64 trig for pos ≥ 262,144), replicated 4-tok Indexer  │
  │            selecting deterministic top-512 blocks (≤ 2,051 tokens)  │
  │        ──► inline NVLink4 one-sided peer tile reduce ──► HC inject  │
  │                                                                     │
  │    (c) mlp_hyper_connection mix: h[0..3] ──► sub_in [2048]          │
  │                                                                     │
  │    (d) Mixture of Experts (every layer):                            │
  │        • Router (BF16, replicated): top-8 of 256 experts (low-ID    │
  │          tie-break, renormalized weights)                           │
  │        • Routed experts + shared expert (TP2 width-split: 256/card) │
  │        ──► inline NVLink4 one-sided peer tile reduce ──► HC inject  │
  └──────────────────────────────────────────────┬──────────────────────┘
                                                 ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Final Hyper-Connection Mixer (no extra final RMSNorm) -> h [2048]   │
  │ Vocab-parallel 3-plane exact BF16 lm_head (124,160 rows/card):      │
  │   hi4 screen (>99% rows pruned) -> exact lo12 refine -> 512 B       │
  │   NVLink4 top-64 merge -> deterministic lossless sample / verify    │
  └─────────────────────────────────────────────────────────────────────┘
```

### Key Architectural Details Enforced in Code (`device/model.h`)
- **Hyper-Connections (`hc_count = 4`, `hc_hidden = 8192`, `hc_lowrank = 256`):** Four parallel residual streams replicated on both GPUs so mixer matmuls need zero cross-card communication. Every RMSNorm uses `(1 + w)` centering (`NormScale::OnePlusWeight`, `eps = 1e-6`), except GDN's internal norm which uses plain `w`.
- **Layer-2 PLE / N-gram Engram (`src/ple/`):** Uses SplitMix64 hash multipliers with EOS-reset 2-token history (`EOS = 248,044`) modulo 16 consecutive primes above `10,000,000` (`10,000,019 .. 10,000,339`), padded to `160,003,584` rows (`× 128` elements/row = `40,960,917,504 B` in BF16 or `20,480,458,752 B` in FP8). The gather is launched asynchronously before Layer 0 begins and lands in GPU staging before Layer 1 needs it.
- **30 GDN Layers + Zero-Snapshot Lazy-Replay:** Each live slot holds a fixed `30 MiB/card` FP32 recurrent state (plus `conv1d` history), regardless of whether the sequence is 100 tokens or 1,000,000 tokens long. During speculative verification (`T ≤ 64`), the kernel never clones the 30 MiB state — it updates scratch and replays only the accepted prefix (`hadal_gdn_replay_commit`).
- **10 QSA Sparse Attention Layers + FP64 RoPE at Long Context:** A tiny replicated Indexer averages every 4 consecutive K vectors (`640 B/tok/card` = `640 MiB` at 1M context) and scores all blocks with ReLU dot products, picking the **top-512 blocks** (breaking ties to the lowest block ID and sorting ascending for deterministic summation) plus the `0..3` incomplete tail tokens. That caps attention work at `≤ 2,051` tokens even at 1M context. At `pos ≥ 262,144` (`2^(24 - 6)` where FP32 phase quantization exceeds `2^-6 rad`), RoPE `cos`/`sin` switches automatically to **FP64** (`device/prims/rope.h`).
- **3-Plane Bit-Split Exact BF16 `lm_head`:** The `248,320 × 2048` output head is split evenly (`124,160` rows/card) and stored in the exact same `2 bytes/element` as plain BF16, reorganized into high-4-bit and low-12-bit planes. A fast coarse screening pass prunes `> 99%` of vocabulary rows, and only surviving rows load the remaining 12 bits to produce **bit-exact BF16 logits**, exchanging just `512 B` of top-64 candidates over NVLink4.

---

## 3. Compile-Time Precision Tiers & Memory Budgets

All memory budgets are computed by `consteval` functions in `device/model.h` (`engine::model::vram_budget`) rounded to `2 MiB` CUDA VMM pages and verified at compile time with `static_assert`. You can inspect them at any time without a GPU or checkpoint by running `hadal-tune budget` or `hadal-bake plan`.

### Per-Card VRAM Budgets (24.00 GiB / Card, 8 Concurrent Live Slots, FP32 GDN State)

| Profile | Routed Experts | Dense Body | QSA KV Cache | Fixed VRAM / Card | Free for KV / Card | Max KV Tokens | Headroom @ 1M | Fits Full 1M? |
|---|---|---|---|---:|---:|---:|---:|:---:|
| **Tier A (Default)** | `NVFP4` (`E2M1` g16) | Per-channel `INT8` | **Lossless `BF16`** (`10 KiB/tok`) | `12.00 GiB` | `12.00 GiB` | **`1,184,448`** | **`1.38 GiB`** | **YES** |
| **Tier A (BF16 dense)** | `NVFP4` (`E2M1` g16) | Lossless `BF16` | **Lossless `BF16`** (`10 KiB/tok`) | `12.98 GiB` | `11.02 GiB` | **`1,087,104`** | **`0.39 GiB`** | **YES** |
| **Tier B (Official FP8, +MTP)** | Official `FP8` (`E4M3` 128×128) | Per-channel `INT8` | 5-op SW `E4M3 FP8` (`5 KiB/tok`) | `18.73 GiB` | `5.27 GiB` | `983,040` | `0.00 GiB` | Partial (983K) |
| **Tier B (Official FP8, no MTP)** | Official `FP8` (`E4M3` 128×128) | Per-channel `INT8` | 5-op SW `E4M3 FP8` (`5 KiB/tok`) | `18.33 GiB` | `5.67 GiB` | **`1,057,280`** | **`0.05 GiB`** | **YES** |
| **Tier B (BF16 KV, +MTP)** | Official `FP8` (`E4M3` 128×128) | Per-channel `INT8` | **Lossless `BF16`** (`10 KiB/tok`) | `18.73 GiB` | `5.27 GiB` | `520,384` | `0.00 GiB` | Partial (520K) |

Inside **Tier A (Default)**'s `12.00 GiB` fixed footprint per card:
- **Weights (`10.80 GiB`):** `8.65 GiB` NVFP4 routed experts + `1.11 GiB` INT8 dense & sensitive BF16/FP32 weights + `486 MiB` 3-plane exact BF16 `lm_head` + `584 MiB` unquantized BF16 DFlash2 drafter + selector + 2K ring.
- **Live Slot State (`420 MiB`):** 8 slots × (30 MiB FP32 GDN state + GDN conv1d + PLE conv1d + 10 MiB DFlash2 ring + replay commit ring).
- **Workspace (`442 MiB`):** Derived `max(qwen4_mega ~171.2 MiB, qwen4_prefill M_max=8192 ~440.0 MiB)`, rounded to 2 MiB VMM pages.
- **Driver Reserve (`360 MiB`):** CUDA context & JIT PTX with `cudaLimitStackSize = 0`.
- **Unified KV Pool (`12.00 GiB`):** `18,507` blocks × `64` tokens/block (`10 KiB/tok` BF16 KV + `640 B/tok` compressed Indexer K), holding up to **`1,184,448` tokens** and up to **`74` parked 4-state prefix snapshots** (`1/4` pool share).

### Host NUMA Node-0 RAM & 1 GiB Hugepage Sizing

| Table | Precision | Exact Size | Exact 1 GiB Pages | Reserved Boot Floor (`setup_host.sh`) |
|---|---|---:|---:|---:|
| Layer-2 PLE Table | **BF16** (default) | `38.15 GiB` (`40,960,917,504 B`) | `39` | **`43 × 1 GiB`** (`41` PLE + `2` embed/rings) |
| Layer-2 PLE Table | **FP8 E4M3** | `19.07 GiB` (`20,480,458,752 B`) | `20` | **`23 × 1 GiB`** (`21` PLE + `2` embed/rings) |
| `embed_tokens` | **BF16** | `0.95 GiB` (`1,017,118,720 B`) | `1` | Included in the `43` / `23` floor above |

### What Never Gets Quantized (Lossless Numerics Contract)
Sensitive weights stay full **BF16/FP32** across every tier: MoE routers, QSA indexers, PLE `W_key`/`W_val`, all RMSNorms, GDN `A_log`/`dt_bias`/`conv1d`, the entire 5-layer **DFlash2** body, and **FP32 tensor-core accumulation** (`mma.sync.m16n8k16` `bf16 × bf16 → fp32`). There is no `dp4a`, no INT8/FP8 activations, no FP16-accumulate matmuls, and no compressed cross-card partial sums.

---

## 4. GPU Kernel Architecture (Pure Clang 23 → PTX 9.3)

### Zero CUDA SDK Headers at Build Time
Every `.cu` file under `device/` compiles directly with LLVM Clang 23 in device-only mode:

```text
clang++ -x cuda --cuda-gpu-arch=sm_86 --cuda-device-only -nocudainc -nocudalib \
  -std=c++26 -fno-exceptions -fno-rtti -O3 -ffp-contract=fast \
  -Xclang -target-feature -Xclang +ptx93 -S
```

This means **macOS arm64 builds the exact same PTX 9.3 images as Linux x86_64** with zero CUDA SDK installed. Each PTX file is `#embed`ded into a `foreign/` C++26 module and checked by `consteval` header validation (`engine::ptx::image`). At runtime, `foreign/driver/` dynamically loads `libcuda.so.1` via `dlopen` and JIT-loads the embedded PTX through `cuModuleLoadData`. On Linux, the build graph also runs `ptxas -arch=sm_86 -v --warn-on-spills --Werror` so any register spill or budget mismatch fails compilation.

### The 3 PTX 9.3 Kernel Families (`17` Entry Points, `0` Local Spills)

| PTX Image | Kernel Entries | Role & `sm_86` Idioms |
|---|---|---|
| **`qwen4_mega.ptx`** (`device/qwen4_mega/`) | `hadal_mega_step_tier_a_bf16kv`<br>`hadal_mega_step_tier_b_bf16kv`<br>`hadal_mega_step_tier_b_fp8kv`<br>`hadal_gdn_replay_commit` | Single persistent **82-CTA/card** decode/verify megakernel (`1` CTA per SM, `≤ 99 KiB` smem). Uses `cp.async.cg` + mbarriers, L2 `createpolicy.fractional` (`evict_first` for weights/KV/GDN state, `evict_last` for activations/HC/flags), register tile decoders (`NvFp4Tile`, 5-op `Fp8E4m3Tile`, 3-op `Int8PerChanTile`) feeding XOR-swizzled `ldmatrix` + `mma.sync.m16n8k16`, warp-persistent unique-expert MoE, deterministic top-512 Split-KV QSA, and inline NVLink4 `st.release.sys` / `ld.acquire.sys` peer tile pushes. |
| **`qwen4_prefill.ptx`** (`device/qwen4_prefill/`) | `hadal_prefill_gemm_{nvfp4,fp8,int8,bf16}`<br>`hadal_prefill_gdn_wy`<br>`hadal_prefill_qsa_fa2_{bf16kv,fp8kv}`<br>`hadal_prefill_d3_handoff` | High-throughput chunked prefill (`M_max = 8,192`): `128×128` MMA GEMMs across all 4 weight formats, Chunked WY GDN with FP32 triangular solves (`chunk = 32`), 64-row FlashAttention-2 QSA (BF16 & FP8 KV), and 2-part pipelined NVLink overlap (`d3_handoff`). |
| **`qwen4_draft.ptx`** (`device/qwen4_draft/`) | `hadal_dflash2_inject_taps`<br>`hadal_dflash2_draft_block8`<br>`hadal_mtp_kv_catchup`<br>`hadal_mtp_draft_step_tier_{a,b}` | Unquantized BF16 5-layer **DFlash2** block-8 parallel drafter (with 2-tap dynamic grouped causal conv and rank-256 conditional Markov selector) + **Native MTP (`blk.40`)** KV catch-up and adaptive `k = 1..6` drafter. |

### Strict Batch-1 Determinism (`DET=1` Always On)
`hadal` never uses arrival-order atomics (no atomic split-K reductions, no atomic MoE route scattering). Every reduction uses fixed butterfly/split ordering, MoE routing builds deterministic route-order CSR tables, and QSA top-512 selection breaks ties to the lowest block ID and sorts selected blocks ascending before attention. Greedy decoding (`T = 0`) is bit-repeatable across runs from 24 tokens to 1,048,576 tokens.

---

## 5. Speculative Decoding, Constrained Generation, & 4-State Prefix Cache

### 3-Tier Adaptive Speculation (`src/spec/`, `src/sampling/`)
Because reading active MoE weights for `M = 1` token costs nearly the same memory time as reading them for `M = 8..64` tokens, speculative decoding turns idle tensor cores into multiplicative decode speedups with **mathematically lossless verification** (zero distribution shift at both `T = 0` and `T > 0`):

1. **Tier 1 — Zero-GPU-Cost `SuffixDrafter v5` + Solo Wide-64 (`T ≤ 64`):** Combines a raw Suffix Automaton (SAM) with JSON-escaped and unified-diff shadow SAMs plus polynomial numeric progression detection. On code edits, refactors, log lookups, and repetitive structure, it proposes up to **63 draft tokens** with zero GPU drafter calls and verifies all 64 rows in one megakernel step.
2. **Tier 2 — `RadixArk/Qwen4-35B-A3B-Dflash2`:** Unquantized BF16 5-layer block-diffusion drafter tapping `attn_hyper_connection` `mix` (`sub_in`, never `mean(h)`) at layers `[19, 23, 27, 31, 35]` to draft 7 tokens at a time into a `W = 2,048` sliding-window KV ring.
3. **Tier 3 — Native MTP (`blk.40`, adaptive `k = 1..6`):** Single-layer QSA + MoE drafter sharing target `embed_tokens` and `lm_head`, automatically selected for prose and multi-stream batches (`c ≥ 2`).

### Constrained Generation & Token-ID Parsing (`src/grammar/`, `src/chat/`)
- **0-Cost Mask-Free Fast Path:** Requests without a structured-output grammar (JSON Schema, regex, or Lark) or forced tool call pay **zero** mask-construction or logit-masking overhead.
- **Grammar Jump-Forward & Draft Masking:** When a grammar is active, forced single-choice token chains (boilerplate JSON keys, punctuation, delimiters) are injected straight into the verify batch without wasting drafter steps, and drafter proposals are masked before verification.
- **Token-ID Turn & Tool Parsing:** `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` boundaries are parsed strictly by special token IDs — never by substring-scanning decoded UTF-8 prose.

### Atomic 4-State Hybrid Prefix Cache (`src/kv/`, `src/prefix/`, `src/sched/`)
Hybrid GDN + QSA + PLE + DFlash2 models cannot reuse a prefix by caching KV blocks alone — every recurrent state must match the exact token boundary. `hadal` parks **atomic 4-state snapshots** across VRAM (`1/4` unified KV pool) and a pinned `HostSlab`, with exact-token divergence fallback:
1. Paged **QSA KV + 4-token compressed Indexer K** blocks (`64` tokens/block, copy-on-write refcounted).
2. **30-layer GDN** FP32 recurrent state + `conv1d(k=4)` state.
3. **Layer-2 PLE** dilated `conv1d(k=4, d=3)` state + 2-token EOS-reset history.
4. **DFlash2** `W = 2,048` sliding-window KV + position ring.

---

## 6. Codebase Architecture: C++26 Modules & Quarantine Zones

The codebase enforces a strict separation between **dialect code** (pure C++26 named modules, zero `#include`, zero macros, zero raw pointers, zero exceptions, zero RTTI, `Result<T, E>` with exhaustive `Retry` classification, `[[nodiscard]]` everywhere) and **quarantine zones** (confined to unavoidable OS, hardware, and vendor C ABI boundaries). See [`AGENTS.md`](AGENTS.md) for the full law and [`PINS.md`](PINS.md) for pinned toolchain details.

```text
hadal/
├── device/            [quarantine]  Single source of truth (`model.h`), PTX 9.3 primitives
│   ├── model.h                      All compile-time dimensions, splits, & VRAM budgets
│   ├── prims/                       Inline PTX 9.3 ops: cp.async, mbarriers, mma, NVLink4, RoPE, FP4/FP8/INT8 tiles
│   ├── qwen4_mega/                  82-CTA persistent decode/verify megakernel
│   ├── qwen4_prefill/               Chunked GEMM, WY GDN, FA2 QSA, pipelined NVLink prefill
│   └── qwen4_draft/                 DFlash2 & Native MTP draft kernels
├── foreign/           [quarantine]  Vendor/ABI adapters exporting typed C++26 modules:
│   │                                `engine.driver` (dlopen libcuda.so.1), `engine.exec` (stdexec),
│   │                                `engine.simdjson`, `engine.gtest`, embedded PTX & model re-exports
├── unsafe/            [quarantine]  OS primitives: `io_uring` (Linux) / `kqueue` (macOS) reactor,
│                                    1 GiB `hugetlbfs` + `mbind(node=0)` + `mlockall`, mmap, process/abort
├── src/               [dialect]     Core engine modules (`engine.<name>`):
│   │                                `bake`, `chat`, `core`, `engine`, `file`, `file_write`, `grammar`,
│   │                                `handle`, `http`, `json`, `kv`, `openai`, `ple`, `prefix`,
│   │                                `safetensors`, `sampling`, `sched`, `sha256`, `spec`, `store`,
│   │                                `thread_pool`, `tokenizer`
├── apps/              [dialect]     Operator executables: `hadal-server`, `hadal`, `hadal-bake`, `hadal-tune`
├── bench/             [dialect]     `hadal-bench` native C++26 HTTP/SSE client + M5 verification scripts
├── linux/tune/        [host/kernel] `setup_host.sh`, `hadal_bar0.c` (out-of-tree BAR0 module), `verify_oc_jitter.sh`
├── tests/             [dialect]     Unit, property, fuzz, exhaustive, death, & compile-fail tests (`engine.testing`)
└── cmake/                           Shared CMake rules (`engine.cmake`, `ptx_gate.cmake`, quarantine clang-tidy)
```

---

## 7. Bare-Metal Linux Host Setup & Required Kernel Modules

Development, compilation, CPU tests, and PTX 9.3 emission run on macOS arm64 without a GPU. **Production serving runs on bare-metal Linux x86_64 with root access**, where several kernel modules, BIOS features, and boot parameters are required for full speed and thermal safety.

### 7.1 BIOS / Hardware Prerequisites
Before installing OS modules, verify in motherboard BIOS/UEFI:
- **Above 4G Decoding:** `Enabled`
- **Resizable BAR Support:** `Enabled` (maps each RTX 3090's full `16G`/`32G` BAR1 aperture instead of the legacy `256M` window)
- **Physical NVLink4 Bridge:** Seated across both RTX 3090s (PCI ID `10de:2204`), exposing 4 trained links per card (`NV4` in `nvidia-smi topo -m`)
- **NUMA Placement:** Both GPUs and ≥ `64 GiB` host RAM (≥ `128 GiB` recommended) attached to **NUMA node 0**

### 7.2 Required System Packages & Toolchain (Linux x86_64)
Install kernel build headers, PCI/NUMA utilities, and the C++26 toolchain:

```sh
# Kernel headers & host utilities (Debian/Ubuntu example)
sudo apt-get update
sudo apt-get install -y \
  "linux-headers-$(uname -r)" build-essential dkms git pciutils numactl

# Required build toolchain (enforced by CMakeLists.txt configure gate):
#   - LLVM Clang >= 23.1 with libc++ (std.cppm + libc++.modules.json), clang-tidy, lld
#   - CMake >= 4.5.0
#   - Ninja >= 1.13
#   - NVIDIA CUDA Toolkit `ptxas` (for the Linux zero-spill cubin assembly gate)
```

> **Secure Boot note:** If UEFI Secure Boot is enabled, Linux refuses unsigned out-of-tree kernel modules (`gpu_unlock.ko` and `hadal_bar0.ko`). Either disable Secure Boot in BIOS or sign both `.ko` modules with an enrolled Machine Owner Key (`mokutil --import` + `scripts/sign-file`).

### 7.3 Required Kernel Modules

`hadal` relies on **three kernel-module layers** plus **four built-in Linux kernel subsystems**:

| Module / Subsystem | Kind | Required? | Purpose |
|---|---|---|---|
| **NVIDIA Driver R610+** (`nvidia`, `nvidia-uvm`, `nvidia-drm`, `nvidia-modeset`, `nvidia-persistenced`) | Vendor kernel modules | **Required** | Provides `libcuda.so.1` and JIT-compiles **PTX 9.3** (`sm_86`) embedded in `hadal`. Requires `NVreg_EnableResizableBar=1`. |
| **`Zagitta/gpu-unlock`** (`gpu_unlock.ko`) | Out-of-tree kernel module | **Required for peak prefill / Wide-64** | Must load **strictly before `nvidia.ko`**. Unlocks GA102 GeForce's half-rate BF16→FP32 tensor-core cap at GSP init (`142` → `~240–270 TFLOPS`, bit-identical output, zero VBIOS flash). |
| **`hadal_bar0.ko`** (`linux/tune/hadal_bar0.c`) | Out-of-tree kernel module (in-repo, `Dual MIT/GPL`) | **Recommended / required for thermal OC gates** | Strictly **read-only** PCI BAR0 MMIO telemetry for 2× RTX 3090 (`10de:2204`). Never claims `nvidia.ko`'s PCI slot and never writes a register; exposes GDDR6X junction temperature (`0xe2a8`, UQ7.5) under `/sys/class/hadal_bar0/gpu{0,1}/`. |
| **`hugetlbfs` (1 GiB pages)** | Built-in Linux kernel (`CONFIG_HUGETLBFS`) | **Required** | Pins the `38.15 GiB` BF16 PLE table (`43 × 1 GiB` floor) or `19.07 GiB` FP8 PLE table (`23 × 1 GiB` floor) and `embed_tokens` on NUMA node 0 via `mmap(MAP_HUGETLB \| MAP_HUGE_1GB)` + `mbind(MPOL_BIND)` + `mlockall`, eliminating TLB misses on random N-gram gathers. |
| **`io_uring`** (`IORING_SETUP_COOP_TASKRUN`) | Built-in Linux kernel (≥ 5.19; raw syscalls, zero `liburing`) | **Required** | Drives the single-owner HTTP/SSE reactor in `unsafe/net/wait.linux.cc` with `eventfd`, `signalfd`, and `SO_BUSY_POLL`. |

#### Step 1 — Install NVIDIA Driver (R610+)
Install the NVIDIA Linux driver from the **R610+ branch** (needed to JIT PTX 9.3; see [`PINS.md`](PINS.md)) along with `nvidia-persistenced` and the CUDA Toolkit (`ptxas`). Confirm `libcuda.so.1`, `nvidia-smi`, and `ptxas --version` are available.

#### Step 2 — Build & Install `Zagitta/gpu-unlock` (`gpu_unlock.ko`)
Clone and install [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) against your running kernel headers (using DKMS if available so it rebuilds on kernel upgrades), then ensure it **always loads before `nvidia.ko`**:

```sh
# 1. Build and install gpu_unlock.ko (refer to Zagitta/gpu-unlock for its build/DKMS steps), then:
sudo depmod -a

# 2. Enforce pre-load ordering and Resizable BAR (also written automatically by setup_host.sh --apply):
sudo tee /etc/modprobe.d/hadal-nvidia.conf <<'EOF'
# SPDX-License-Identifier: AGPL-3.0-only
# Load Zagitta/gpu-unlock before nvidia so GA102 GSP firmware unlocks full-rate BF16->FP32 tensor cores.
softdep nvidia pre: gpu_unlock
options nvidia NVreg_EnableResizableBar=1
EOF

# 3. Rebuild initramfs if nvidia is loaded early at boot (Debian/Ubuntu):
sudo update-initramfs -u
# (On Fedora/RHEL/Arch, run `sudo dracut --regenerate-all --force` or `sudo mkinitcpio -P`.)
```

After reboot, `setup_host.sh --check` verifies both `/proc/modules` and `dmesg` line ordering (`gpu_unlock` initialized strictly before `NVRM: loading NVIDIA`).

#### Step 3 — Build, Install, & Auto-Load `hadal_bar0.ko`
`linux/tune/hadal_bar0.c` is a minimal, strictly read-only kernel module that maps only the first page-aligned BAR0 window (`0x00000..0x21000`) of up to two RTX 3090s (`10de:2204`) and exports six read-only sysfs attributes per card:
- `/sys/class/hadal_bar0/gpu{0,1}/pci_bdf` — PCI Bus:Device.Function address
- `/sys/class/hadal_bar0/gpu{0,1}/pmc_boot0` — `NV_PMC_BOOT_0` (`0x00000000`) architecture ID
- `/sys/class/hadal_bar0/gpu{0,1}/gddr6x_raw` — raw `GA102_REG_GDDR6X_TJ` (`0x0000e2a8`) UQ7.5 word
- `/sys/class/hadal_bar0/gpu{0,1}/gddr6x_temp_c` — decoded integer GDDR6X junction temperature in °C
- `/sys/class/hadal_bar0/gpu{0,1}/gpu_temp_raw` — raw die temperature register (`0x00020400`)
- `/sys/class/hadal_bar0/gpu{0,1}/throttle_status` — `event_trig`, `therm_use`, and `clk_status` bitfields

Build, install, and enable at boot:

```sh
# Build against /lib/modules/$(uname -r)/build
make -C linux/tune

# Install into /lib/modules/$(uname -r)/extra/ and update module dependencies
sudo make -C linux/tune install

# Load immediately and enable automatic loading on reboot
sudo modprobe hadal_bar0
echo hadal_bar0 | sudo tee /etc/modules-load.d/hadal-bar0.conf

# Verify read-only sysfs telemetry
cat /sys/class/hadal_bar0/gpu0/pci_bdf /sys/class/hadal_bar0/gpu0/gddr6x_temp_c
cat /sys/class/hadal_bar0/gpu1/pci_bdf /sys/class/hadal_bar0/gpu1/gddr6x_temp_c
```

`hadal-tune check` and `linux/tune/verify_oc_jitter.sh` check `gddr6x_temp_c` directly against Micron MT61K256M32JE GDDR6X datasheet limits (**`95 °C` `T_OP` ceiling**, **`110 °C` `T_jmax` hard cap**) and RTX 3090 die limits (**`65 °C`** default water-loop ceiling, **`93 °C` `T_jmax` hard cap**).

#### Step 4 — Kernel Boot Parameters, Hugepages, NUMA Isolation, & `mlockall`
Run `linux/tune/setup_host.sh` first in read-only `--check` mode, then `--apply` as root:

```sh
# Read-only audit (safe anytime)
sudo bash linux/tune/setup_host.sh --check --ple-format bf16

# Apply GRUB cmdline, /etc/modprobe.d/hadal-nvidia.conf, persistence mode, and VBIOS-validated power limits
sudo bash linux/tune/setup_host.sh --apply --ple-format bf16
# (Pass --ple-format fp8 to reserve 23 x 1 GiB hugepages instead of 43 x 1 GiB.)
```

What `setup_host.sh --apply` configures in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`, backing up the original to `/etc/default/grub.hadal.bak`):

| Boot Parameter | Why It Is Set |
|---|---|
| `hugepagesz=1G hugepages=43 default_hugepagesz=1G` | Pre-allocates `43 × 1 GiB` contiguous hugepages at boot (`23` for `--ple-format fp8`) before RAM fragments, backing PLE + `embed_tokens` + staging rings. |
| `transparent_hugepage=always` | Reduces TLB misses for remaining host allocations (`HostSlab` prefix cache, HTTP buffers). |
| `isolcpus=<node0-minus-cpu0> nohz_full=<...> rcu_nocbs=<...>` | Leaves CPU 0 for Linux housekeeping/IRQs and isolates the remaining NUMA node-0 cores with tickless execution and offloaded RCU callbacks for jitter-free host workers. |
| `processor.max_cstate=1` | Prevents isolated cores from entering deep C-states that flush L1/L2 caches and add microsecond wake spikes. |
| `iommu=pt amd_iommu=off pcie_aspm=off` | Eliminates IOMMU DMA page-table translation overhead and PCIe Active State Power Management wake latencies on the GPU links. |

Also grant unlimited locked memory (`mlockall` in `unsafe/hugepage/pages.linux.cc`) to the service user running `hadal-server`:

```sh
# For interactive/shell runs (/etc/security/limits.d/99-hadal.conf):
sudo tee /etc/security/limits.d/99-hadal.conf <<'EOF'
* soft memlock unlimited
* hard memlock unlimited
EOF
# Or in a systemd unit: LimitMEMLOCK=infinity
```

Reboot after updating GRUB/modprobe, then verify the entire bare-metal stack with one command:

```sh
sudo bash linux/tune/setup_host.sh --check --ple-format bf16
./build/release/apps/hadal-tune/hadal-tune check --format text
```

#### Step 5 — Optional ECC-Clean GDDR6X Overclock Validation
GDDR6X silently retries corrupt bursts via internal ECC before crashing, which shows up as step-time jitter rather than immediate Xid errors. Never run an unverified memory overclock — validate it with `verify_oc_jitter.sh`:

```sh
bash linux/tune/verify_oc_jitter.sh \
  --duration-sec 60 \
  --max-jitter-pct 1.0 \
  --max-gddr6x-temp-c 95 \
  --max-gpu-temp-c 65 \
  --step-log steps.log
```

This fails closed on `(p99 - p50) / p50 > 1.0%`, any BAR0 GDDR6X temperature above `95 °C`, any die temperature above target or `tlimit <= 0`, any hardware/software thermal or power-brake throttle event, or any new `NVRM: Xid` line in `dmesg`.

---

## 8. Building & Running the Test Suite (Parallel by Default)

### Supported Hosts & Presets
The configure gate in [`CMakeLists.txt`](CMakeLists.txt) enforces **LLVM Clang ≥ 23.1** (with libc++ `import std` and `lld`), **CMake ≥ 4.5**, and **Ninja ≥ 1.13** on exactly two platforms:
- **macOS arm64 (development):** builds every host target, runs all 676 CPU/unit/property/fuzz/compile-fail tests, and emits `sm_86` PTX 9.3 images (no GPU or CUDA toolkit required; `CMAKE_PROGRAM_PATH` automatically finds MacPorts LLVM 23 at `/opt/local/libexec/llvm-23/bin`).
- **Linux x86_64 (production):** same, plus `-march=znver3`, `ptxas -arch=sm_86 -v --warn-on-spills --Werror` zero-spill cubin gating, `io_uring`, 1 GiB `hugetlbfs`, and live dual-3090 execution.

| Preset | Compiler & Sanitizers | Device Checks / Profiler |
|---|---|---|
| `dev` | `-O1 -g`, `-Werror`, trap-mode UBSan | Device invariants **on** |
| `release` | `-O3`, thin LTO | Device invariants **off** |
| `asan-ubsan` | `-O1 -g`, host ASan + UBSan | Device invariants **on** |
| `profile` | `-O3`, thin LTO | Device per-phase profiler **on** |
| `lint` | `dev` graph + `clang-tidy` (dialect & quarantine profiles as errors) | Device invariants **on** |

### Parallel-by-Default Build & Test Commands
Every `ctest --preset <p>` inherits `"jobs": ""` in [`CMakePresets.json`](CMakePresets.json) (version 11), which automatically runs across all logical CPUs without passing `-j`. Heavy fuzzers (`tests/kv/fuzz.test.cc`), JSON prefix tests (`tests/json/read.test.cc`), and the exhaustive `2^32`-input IEEE-754 transcendental proofs (`tests/prims/transcendental.test.cc`, 16 striped shards per function covering all `6 × 2^32` fp32 bit patterns) are sharded for balanced multi-core execution, and `compile_fail.*` tests use `RESOURCE_LOCK` so they run concurrently with the rest of the suite.

```sh
# Configure, build, and run all 676 tests in parallel (default dev preset)
cmake --preset dev
cmake --build --preset dev
ctest --preset dev

# Release build + parallel test suite
cmake --preset release && cmake --build --preset release && ctest --preset release

# Host AddressSanitizer + UndefinedBehaviorSanitizer gate
cmake --preset asan-ubsan && cmake --build --preset asan-ubsan && ctest --preset asan-ubsan

# Whole-graph clang-tidy lint gate (host dialect + device/foreign/unsafe quarantine)
cmake --preset lint && cmake --build --preset lint

# Run a single component's tests in parallel
ctest --preset dev -R '^kv\.'
```

On a 12-core Apple Silicon development Mac, the full 676-test suite (including all `6 × 2^32 = 25.8 billion` exhaustive float32 transcendental checks, 1M-pool KV fuzzing, and 200,000-trial speculative sampling chi-square proofs) finishes in **`~30–39 s`** (`release` / `dev`) and **`~71 s`** (`asan-ubsan`) out of the box.

---

## 9. End-to-End Usage: Plan, Bake, Serve, Chat, Benchmark

`hadal` ships five dialect executables:

| Binary | Location | Purpose |
|---|---|---|
| `hadal-tune` | `apps/hadal-tune/` | Bare-metal readiness check (`check --format text\|json`) and compile-time VRAM/hugepage budget report (`budget`). |
| `hadal-bake` | `apps/hadal-bake/` | Offline TP2 shard planner (`plan`), parallel safetensors → `"QW4I"` MMA weight baker (`bake`), and SHA-256 / inventory verifier (`verify`). |
| `hadal-server` | `apps/hadal-server/` | Production HTTP/SSE inference server implementing OpenAI `/v1/responses`, `/v1/chat/completions`, `/v1/models`, `/health`, and `/status`. |
| `hadal` | `apps/hadal/` | Streaming CLI chat client (`chat` / `ask`) and local `"QW4I"` image verifier/inspector (`inspect`). |
| `hadal-bench` | `bench/hadal/` | Native C++26 HTTP/SSE prefill, prefix-cache, concurrency, and `T = 0` `repeat-check` benchmark harness writing JSON ledgers. |

### 1. Inspect Compile-Time Budgets & Shard Plans (Works on macOS Without GPU or Weights)
```sh
./build/release/apps/hadal-tune/hadal-tune budget
./build/release/apps/hadal-bake/hadal-bake plan --tier a --kv bf16
./build/release/apps/hadal-bake/hadal-bake plan --tier b --kv fp8 --mtp omitted
./build/release/apps/hadal-tune/hadal-tune check --format json
```

### 2. Bake Hugging Face Safetensors into TP2 `"QW4I"` Images
`hadal-bake` validates every tensor name, shape, and dtype against the compile-time Qwen4 inventory, slices weights across GPU 0 and GPU 1, pre-permutes tiles for `sm_86` `mma.sync.m16n8k16`, packs the 3-plane exact BF16 `lm_head`, aligns entries to 128-byte L2 lines, and seals each image with a SHA-256 digest:

```sh
# Tier A (Default): NVFP4 routed experts + INT8 dense + lossless BF16 KV + DFlash2 + MTP
./build/release/apps/hadal-bake/hadal-bake bake \
  --input /models/Qwen4-35B-A3B-NVFP4 \
  --dflash2-dir /models/Qwen4-35B-A3B-Dflash2 \
  --output /models/baked/qwen4_tier_a.qw4i \
  --tier a --dense int8 --kv bf16 --card both --threads 16

# Verify both per-card images (magic, alignment, inventory completeness, SHA-256)
./build/release/apps/hadal-bake/hadal-bake verify --image /models/baked/qwen4_tier_a.card0.qw4i
./build/release/apps/hadal-bake/hadal-bake verify --image /models/baked/qwen4_tier_a.card1.qw4i
```

### 3. Launch `hadal-server` Pinned to NUMA Node 0
```sh
numactl --cpunodebind=0 --membind=0 \
  ./build/release/apps/hadal-server/hadal-server \
    --image /models/baked/qwen4_tier_a.card0.qw4i \
    --host 127.0.0.1 --port 8080 \
    --ple-hugepage 1g --tier tier-a --kv bf16 --mode thinking
```

### 4. Query with `hadal` CLI (or Any OpenAI SDK Client)
```sh
# Streaming prompt via the native C++26 CLI
./build/release/apps/hadal/hadal chat \
  --url http://127.0.0.1:8080 \
  --prompt "Explain Gated DeltaNet's recurrence from first principles." \
  --mode thinking --effort high

# Structured output constrained by a JSON Schema (activates Grammar Jump-Forward)
./build/release/apps/hadal/hadal ask \
  --url http://127.0.0.1:8080 \
  --prompt "Return name and prime factors of 2048." \
  --mode non-thinking --json-schema schema.json

# Inspect a baked QW4I image locally
./build/release/apps/hadal/hadal inspect --image /models/baked/qwen4_tier_a.card0.qw4i
```

### 5. Run Verification & Throughput Benchmarks
```sh
# Deterministic T=0 repeatability check from 24 tokens up to 1,048,576 tokens
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-repeat-check

# Cold prefill ladder (1K -> 1M), warm prefix-cache TTFT, and decode concurrency ladder (c=1..64)
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-prefill
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-prefix-cache
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-decode

# Full bare-metal verification & ledger suite (repeat-check + HF BF16 teacher NLL/KL + 1M needle + OC jitter)
bash bench/hadal/scripts/run_world_record_ledger.sh \
  --server 127.0.0.1:8080 \
  --tier A \
  --teacher-prompts /datasets/eval_prompts.jsonl
```

---

## 10. Verification Status & License

- **Verified on macOS arm64 (development host, LLVM Clang 23.1.x + libc++):**
  - Full C++26 named-module builds across `dev`, `release`, `asan-ubsan`, and `lint` with **0 compiler warnings** and **0 `clang-tidy` findings** (zero `NOLINT` in dialect code).
  - **676 / 676 tests passing (100%)** in parallel across `dev`, `release`, and `asan-ubsan` (0 ASan/UBSan findings).
  - Pure Clang 23 device-only `sm_86` **PTX 9.3** emission across all 17 `.visible .entry` kernels with **0 `.local` spills** and **0 non-inlined `call` instructions**.
- **Pending bare-metal Linux x86_64 2× RTX 3090 bring-up:**
  - `ptxas -arch=sm_86 -v --warn-on-spills --Werror` cubin assembly gate.
  - Live dual-GPU NVLink4 execution with `Zagitta/gpu-unlock`, `hadal_bar0.ko`, and 1 GiB `hugetlbfs`.
  - Official Hugging Face `Qwen/Qwen4-35B-A3B` BF16 teacher NLL/KL parity gates (`verify_teacher.py`), 1M needle-in-a-haystack recall (`needle_1m.py`), and live throughput ledgers (`run_world_record_ledger.sh`).

### License
Licensed under **AGPL-3.0-only** (`SPDX-License-Identifier: AGPL-3.0-only`). The out-of-tree Linux kernel module [`linux/tune/hadal_bar0.c`](linux/tune/hadal_bar0.c) and its [`Makefile`](linux/tune/Makefile) are dual-licensed **`Dual MIT/GPL`** for Linux kernel compatibility.
