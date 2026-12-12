<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# hadal

**A bare-metal C++26 + PTX 9.3 inference engine engineered from first principles for one model on one machine:**

> **`Qwen/Qwen4-35B-A3B`** (56.82B total, ~3.32B active, **1,048,576-token** native context) on **2× NVIDIA RTX 3090 (`sm_86`, NVLink4, TP2, 48 GiB VRAM)** + **AMD EPYC 7v13 (Zen 3)** running bare-metal Linux x86_64.

- **Zero Python. Zero PyTorch. Zero CUDA SDK headers at build time. Zero NCCL.**
- **Pure C++26 named modules** (`import std`), **`-fno-exceptions -fno-rtti`**, **`stdexec`** sender/receiver orchestration, and **36 custom `sm_86` PTX 9.3 kernels** compiled directly by LLVM Clang 23 (`--cuda-device-only -nocudainc -nocudalib +ptx93`), `#embed`ded into the host binary, and JIT-loaded through `dlopen("libcuda.so.1")`.
- **Zero runtime shape dispatch:** every tensor shape, TP2 split, MMA fragment bijection, 32-bank XOR swizzle, kernel schedule, and 24 GiB per-card VMM budget is proved at compile time (`consteval` / `static_assert`) and enforced across **683 unit/property/fuzz/exhaustive/compile-fail tests** + a **hard physical LOC cap (`82,544 / 83,500 LOC`)** wired into `ctest`.

---

## Table of Contents

1. [The Thesis: Why 2× RTX 3090 + NVLink4 Beats Generic Stacks](#1-the-thesis-why-2-rtx-3090--nvlink4-beats-generic-stacks)
2. [Architecture: How One Token Flows Through 40 Hybrid Layers](#2-architecture-how-one-token-flows-through-40-hybrid-layers)
3. [Compile-Time Precision Tiers & Exact 24 GiB VRAM Budgets](#3-compile-time-precision-tiers--exact-24-gib-vram-budgets)
4. [Inside the 36 Custom `sm_86` PTX 9.3 Kernels](#4-inside-the-36-custom-sm_86-ptx-93-kernels)
5. [Zero-Cost Compile-Time Proofs & Linear Typestate (`device/prims/`)](#5-zero-cost-compile-time-proofs--linear-typestate-deviceprims)
6. [3-Tier Speculative Decode, 15 µs Constrained Grammar & 4-State Prefix Cache](#6-3-tier-speculative-decode-15-s-constrained-grammar--4-state-prefix-cache)
7. [Zen 3 Host Engineering & Measured Microbenchmarks](#7-zen-3-host-engineering--measured-microbenchmarks)
8. [Bugs Caught Before Touching Silicon](#8-bugs-caught-before-touching-silicon)
9. [Codebase Architecture, C++26 Dialect & Hard LOC Cap](#9-codebase-architecture-c26-dialect--hard-loc-cap)
10. [Bare-Metal Linux 2× 3090 Setup](#10-bare-metal-linux-2-3090-setup)
11. [Build, Test & End-to-End Usage](#11-build-test--end-to-end-usage)
12. [Honest Verification Boundary & License](#12-honest-verification-boundary--license)

---

## 1. The Thesis: Why 2× RTX 3090 + NVLink4 Beats Generic Stacks

LLM serving lives in two opposite physical regimes:
- **Decode (`M = 1`)** is **memory-bandwidth bound**. Generating one token of a sparse MoE model streams `~3.32B` active weights out of GDDR6X with very low arithmetic intensity. Every Python frame, kernel launch gap, NCCL barrier, or PCIe round-trip translates directly into lost tok/s.
- **Prefill & Speculative Verification (`M = 8..64`)** are **tensor-core compute bound**. Scoring a verify batch of up to 64 candidate tokens reuses the exact same weight stream across full `mma.sync.m16n8k16` tiles, turning idle ALUs into free accepted tokens.

Two water-cooled GA102 RTX 3090s bridged over NVLink4 hit a sweet spot that consumer single-GPU setups cannot match — **if** the software stack stops fighting the silicon:

| Hardware Resource | Per RTX 3090 (`sm_86`) | Dual-Card TP2 Aggregate | Why It Matters |
|---|---:|---:|---|
| **GDDR6X Capacity** | `24 GiB` | **`48 GiB`** | Holds active model + DFlash2 + MTP + **full 1,048,576-token lossless BF16 KV cache** (Tier A) with `1.37 GiB/card` free. |
| **Memory Bandwidth** | `936 GB/s` stock (`~1,050–1,080 GB/s` ECC-clean OC) | **`1,872 GB/s`** stock (**`~2,100–2,160 GB/s`** OC) | More raw VRAM bandwidth than a single RTX 5090 (`1,792 GB/s`). |
| **BF16 → FP32 Tensor Cores** | `71 TFLOPS` stock → **`~120–135 TFLOPS`** unlocked | **`142 TFLOPS`** stock → **`~240–270 TFLOPS`** unlocked | [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) removes GeForce GA102's artificial half-rate FP32-accumulate cap at driver init (zero VBIOS flash, bit-identical math). |
| **Peer Interconnect** | 4× NVLink Gen3 (`NV4`) | **`52.6 GB/s` bidirectional**, `~1–2 µs` latency | Enables **one-sided peer tile pushes** (`st.release.sys` / `ld.acquire.sys`) directly from matmul epilogues inside a persistent megakernel — zero NCCL launches, zero PCIe bounce. |
| **Host RAM (EPYC 7v13, NUMA 0)** | `≥ 128 GiB` DDR4 ECC | **`43 × 1 GiB`** hugepages (BF16 PLE) / **`23 × 1 GiB`** (FP8 PLE) | Pins the `20.48B`-param Layer-2 PLE N-gram table (`38.15 GiB` BF16 / `19.07 GiB` FP8) and `embed_tokens` (`0.95 GiB`) on NUMA node 0 without spending a byte of VRAM. |

Instead of bolting custom CUDA ops onto a general-purpose Python runtime, `hadal` hardcodes the entire engine to this single `(model, machine)` pair:
1. **Offline MMA baking (`hadal-bake`):** slices safetensors across TP2, pre-permutes weights directly into `sm_86` `mma.sync.m16n8k16` lane/fragment order, splits `lm_head` into 3 exact BF16 planes, aligns every tensor to 128-byte GA102 L2 lines, and seals a 3-file `"QW4I"` v2 bundle (`card0`, `card1`, `host`) with SHA-256.
2. **One persistent 82-CTA/card decode megakernel (`qwen4_mega.ptx`):** 1 CTA per SM across all 82 SMs per card executes all 40 layers, inline NVLink4 reductions, 3-plane exact `lm_head`, and lossless Philox sampling without returning to the host.
3. **Zero-copy host/reactor separation:** `hadal-server` streams card bundles via pinned VMM DMA and unmaps both card files immediately, runs dual-GPU cycles on a dedicated RAII worker thread (`unsafe/thread_pool/`), and serves OpenAI `/v1/responses` + `/v1/chat/completions` over a single-owner `io_uring` / `kqueue` reactor.

---

## 2. Architecture: How One Token Flows Through 40 Hybrid Layers

`Qwen4-35B-A3B` is a **56.82B-parameter** hybrid sparse architecture (`~3.32B` active arithmetic parameters/token):
- **`20.48B`** — Layer-2 **PLE (N-gram Engram)** lookup table on host NUMA-0 1 GiB hugepages (only 16 rows fetched per token).
- **`35.04B`** — 40-layer decoder trunk in a **3:1 hybrid cadence**: **30 Gated DeltaNet (GDN)** linear-attention recurrent layers + **10 Qwen Sparse Attention (QSA)** layers, every layer paired with a **256-expert top-8 MoE + 1 shared expert**, routed through **4-lane Hyper-Connections (`4 × 2048`)**.
- **`0.86B`** — Native **Multi-Token Prediction (`blk.40`)** QSA + MoE layer sharing `embed_tokens` and `lm_head`.
- **`RadixArk/Qwen4-35B-A3B-Dflash2`** — 5-layer unquantized BF16 block-diffusion drafter tapping internal trunk activations to draft 7 tokens in parallel.

```text
  AMD EPYC 7v13 — NUMA Node 0 (1 GiB Hugepages + Move-Only StagingRing<4>)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ • embed_tokens[tok] (4 KiB/tok) ──► broadcast across 4 HC lanes         │
  │ • SplitMix64 bigram+trigram hash (16 mulxq, 0 divq)                     │
  │   ──► AVX2 unrolled 16-head PLE gather (4 KiB BF16 / 2 KiB FP8)         │
  │   ──► async PCIe DMA overlapped behind Layer 0 (`ple_ready_flag`)       │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     ▼
  2× NVIDIA RTX 3090 (sm_86, 82 SMs/card, TP2 over NVLink4)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 40 Decoder Layers (h[0..3] = 4 × 2048 Hyper-Connection residual, repl.) │
  │                                                                         │
  │  Layer 1 (1-indexed Layer 2) ONLY:                                      │
  │    PLE unpack (* ple_weight_scale if FP8) -> signed-sqrt gate           │
  │    -> dilated causal conv1d (k=4, d=3, state_len=9) -> HC inject        │
  │                                                                         │
  │  For l = 0..39:                                                         │
  │    1. attn_hyper_connection mix: h[0..3] ──► sub_in [2048]              │
  │       └─ l ∈ {19,23,27,31,35}: save sub_in tap for DFlash2              │
  │                                                                         │
  │    2. Token Mixer (3:1 cadence):                                        │
  │       • l % 4 != 3 (30 layers): Gated DeltaNet (GDN)                    │
  │           TP2: 8 K / 16 V heads/card, conv1d(k=4)+SiLU, 30 MiB/slot     │
  │           FP32 recurrent state S (128-bit v4.u32 load/store; lazy       │
  │           replay commit on speculative verify — zero state cloning)     │
  │       • l % 4 == 3 (10 layers): Qwen Sparse Attention (QSA)             │
  │           TP2: 8 Q / 1 KV head/card, d=256, mRoPE 64 (FP64 trig at      │
  │           pos ≥ 262,144), 4-tok compressed Indexer -> 8-warp 4-pass     │
  │           MSB radix top-512 ascending (≤ 2,051 tokens even at 1M ctx)   │
  │       ──► direct epilogue 128-bit NVLink4 tile push ──► HC inject       │
  │                                                                         │
  │    3. mlp_hyper_connection mix: h[0..3] ──► sub_in [2048]               │
  │                                                                         │
  │    4. Mixture of Experts (every layer):                                 │
  │       • BF16 Router (replicated): top-8 of 256 (`redux.sync.min.u32`    │
  │         low-ID tie-break, renormalized weights)                         │
  │       • Routed + shared experts (TP2 width-split: 256/card)             │
  │       ──► inline NVLink4 peer tile push ──► HC inject                   │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ Final Hyper-Connection Mixer ──► h [2048]                               │
  │ Vocab-parallel 3-plane exact BF16 lm_head (124,160 rows/card):          │
  │   Pass 1: hi4 sound upper-bound screen (>99% rows pruned)               │
  │   Pass 2: exact lo12 + exception reconstruction (0-ULP BF16 logits)     │
  │   Pass 3: 512 B NVLink4 top-64 merge -> lossless Philox sample / verify │
  │           (+ zero-cost optional top-64 -> FP64 top-20 logprobs)         │
  └─────────────────────────────────────────────────────────────────────────┘
```

### Five Load-Bearing Design Decisions
1. **3-Plane Bit-Split Exact BF16 `lm_head` & Zero-Cost Bounded Logprobs:** `lm_head` (`248,320 × 2048`) is split evenly (`124,160` rows/card) and reorganized into high-4-bit (`hi4`), low-12-bit (`lo12`), and per-row metadata/exception planes — the exact same `2 B/elem` footprint as raw BF16, zero quality loss. Coarse `hi4` screening prunes >99% of rows; only survivors load `lo12` and reconstruct bit-exact BF16 logits, exchanging just `512 B` of top-64 candidates over NVLink4. When `/v1/chat/completions` requests `logprobs: true` (`top_logprobs` `0..20`), those already-merged top-64 `sampling::Candidate`s stream to a small host-mapped buffer (`32 KiB` mega / `4 KiB` prefill) for exact FP64 `log_softmax` (passing `nullptr` for 0 overhead when `logprobs` is off).
2. **Zero-Snapshot Lazy-Replay GDN:** Each slot's 30-layer FP32 recurrent state is a fixed `30 MiB/card` whether the prompt is 100 or 1,000,000 tokens. During speculative verification (`T ≤ 64`), the megakernel never clones 30 MiB of state; it records compact replay entries and runs `hadal_gdn_replay_commit` on the accepted prefix `0..accepted-1` after settlement.
3. **1M Context Bounded Attention + FP64 RoPE:** QSA's 4-token compressed Indexer (`640 B/tok/card`) scores all blocks and selects the top-512 via deterministic 8-warp MSB radix sort, capping attention work at `≤ 2,051` tokens at 1M context. At `pos ≥ 262,144` (`2^(24 - 6)` where FP32 phase error exceeds `2^-6 rad`), [`device/prims/rope.h`](device/prims/rope.h) switches trigonometry automatically to FP64.
4. **Host-Pinned Layer-2 PLE Overlapped with Layer 0:** `160,003,584` rows across 16 consecutive primes above `10,000,000` (`10,000,019 .. 10,000,339`) live in NUMA-0 1 GiB hugepages. Host AVX2 gather starts before Layer 0 and signals `ple_ready_flag` before Layer 1 consumes it.
5. **Strict Batch-1 Determinism (`DET=1` Always On):** Zero arrival-order atomics anywhere in `device/`. Fixed butterfly reductions, deterministic route-order MoE CSR grouping, and ascending lowest-ID tie-broken QSA top-512 selection guarantee bit-identical greedy (`T = 0`) output from 24 tokens to 1,048,576 tokens.

---

## 3. Compile-Time Precision Tiers & Exact 24 GiB VRAM Budgets

Every budget below is computed at compile time by `engine::model::vram_budget` in [`device/model.h`](device/model.h) (rounded to `2 MiB` CUDA VMM pages and proved with `static_assert`) and reproduced directly by `hadal-tune budget`:

### Per-Card VRAM Budgets (`24.00 GiB`/Card, 8 Concurrent Slots, `442 MiB` Workspace, `360 MiB` Driver Reserve)

| Profile | Routed Experts | Dense Body | QSA KV Cache | Fixed VRAM / Card | Free KV / Card | Max KV Tokens | Headroom @ 1M | Fits Full 1M? |
|---|---|---|---|---:|---:|---:|---:|:---:|
| **Tier A (Default, +MTP)** | `NVFP4` (`E2M1` g16) | Per-channel `INT8` | **Lossless `BF16`** (`10 KiB/tok`) | `12.00 GiB` | `12.00 GiB` | **`1,184,064`** | **`1.37 GiB`** | **PASS** |
| **Tier A (BF16 dense, +MTP)** | `NVFP4` (`E2M1` g16) | Lossless `BF16` | **Lossless `BF16`** (`10 KiB/tok`) | `13.00 GiB` | `11.00 GiB` | **`1,085,184`** | **`0.37 GiB`** | **PASS** |
| **Tier B (Official FP8, no MTP)** | Official `FP8` (`E4M3` 128×128) | Per-channel `INT8` | 5-op SW `E4M3 FP8` (`5 KiB/tok`) | `18.32 GiB` | `5.68 GiB` | **`1,059,456`** | **`0.06 GiB`** | **PASS** |
| **Tier B (Official FP8, +MTP)** | Official `FP8` (`E4M3` 128×128) | Per-channel `INT8` | 5-op SW `E4M3 FP8` (`5 KiB/tok`) | `18.73 GiB` | `5.27 GiB` | `982,272` | `0.00 GiB` | Partial (982K) |
| **Tier B (BF16 KV, +MTP)** | Official `FP8` (`E4M3` 128×128) | Per-channel `INT8` | **Lossless `BF16`** (`10 KiB/tok`) | `18.73 GiB` | `5.27 GiB` | `520,000` | `0.00 GiB` | Partial (520K) |

### Host NUMA Node-0 RAM & 1 GiB Hugepage Sizing

| Host Table | Precision | Exact Bytes | Exact 1 GiB Pages | Reserved Boot Floor (`setup_host.sh`) |
|---|---|---:|---:|---:|
| Layer-2 PLE Table | **BF16** (`--ple bf16 --ple-from`) | `38.15 GiB` (`40,960,917,504 B`) | `39` | **`43 × 1 GiB`** (`41` PLE + `2` embed/rings) |
| Layer-2 PLE Table | **FP8 E4M3** (native checkpoint default) | `19.07 GiB` (`20,480,458,752 B`) | `20` | **`23 × 1 GiB`** (`21` PLE + `2` embed/rings) |
| `embed_tokens` | **BF16** | `0.95 GiB` (`1,017,118,720 B`) | `1` | Included in the `43` / `23` floor above |

### What Never Gets Quantized
MoE routers, QSA indexers, PLE `W_key`/`W_val`, every RMSNorm, GDN `A_log`/`dt_bias`/`conv1d`, the entire 5-layer DFlash2 drafter, and **`mma.sync.m16n8k16` FP32 accumulation** stay unquantized across every tier. No `dp4a`, no INT8/FP8 activations, no FP16-accumulate matmuls, no compressed cross-card partial sums.

---

## 4. Inside the 36 Custom `sm_86` PTX 9.3 Kernels

Every `.cu` file under [`device/`](device/) compiles directly with Clang 23 in device-only mode with zero CUDA SDK headers:

```sh
clang++ -x cuda --cuda-gpu-arch=sm_86 --cuda-device-only -nocudainc -nocudalib \
  -std=c++26 -fno-exceptions -fno-rtti -O3 -ffp-contract=fast \
  -Xclang -target-feature -Xclang +ptx93 -S
```

Because there is no CUDA SDK dependency at compile time, **macOS arm64 emits byte-for-byte identical PTX 9.3 images to Linux x86_64**. On Linux, every image additionally passes `ptxas -arch=sm_86 -v --warn-on-spills --Werror`.

### Pure-ALU 19-Instruction NVFP4 → `mma.sync.m16n8k16` Register Decoder (`device/prims/nvfp4.h`)
Rather than burning shared memory on a LUT (which causes bank conflicts across 32 lanes), `hadal-bake` pre-permutes 8 E2M1 nibbles per lane into one 32-bit word so `decode_nvfp4_fragment` unpacks all 4 `AFragment` registers directly in ALU registers using `lop3.b32`, `prmt.b32`, and `fma.rn.bf16x2` (`× 2^126`, restoring all 16/16 codes including `±0.0` and `±0.5` with zero branches):

```cpp
// device/prims/nvfp4.h — 19 PTX instructions, 0 LUTs, 0 SMEM, 0 branches
asm("{\n\t.reg .b32 t1, t2, t3, eh, el, oh, ol;\n\t"
    "shl.b32 t1, %4, 4;\n\t"
    "shr.u32 t2, %4, 2;\n\t"
    "and.b32 t2, t2, 0x01010101;\n\t"
    "lop3.b32 eh, t1, t2, 0x80808080, 0xEC;\n\t"
    "shl.b32 el, %4, 6;\n\t"
    "and.b32 el, el, 0xC0C0C0C0;\n\t"
    "shr.u32 t3, %4, 6;\n\t"
    "and.b32 t3, t3, 0x01010101;\n\t"
    "lop3.b32 oh, %4, t3, 0x80808080, 0xEC;\n\t"
    "shl.b32 ol, %4, 2;\n\t"
    "and.b32 ol, ol, 0xC0C0C0C0;\n\t"
    "prmt.b32 %0, el, eh, 0x5140;\n\t"
    "prmt.b32 %1, ol, oh, 0x5140;\n\t"
    "prmt.b32 %2, el, eh, 0x7362;\n\t"
    "prmt.b32 %3, ol, oh, 0x7362;\n\t"
    "fma.rn.bf16x2 %0, %0, %5, %6;\n\t"
    "fma.rn.bf16x2 %1, %1, %5, %6;\n\t"
    "fma.rn.bf16x2 %2, %2, %5, %6;\n\t"
    "fma.rn.bf16x2 %3, %3, %5, %6;\n\t}"
    : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3)
    : "r"(word), "r"(nvfp4::two_to_126.bits), "r"(nvfp4::negative_zero.bits));
```

Group-16 E4M3 scales (`E2M1` 2-bit significand × `E4M3` 4-bit significand = 6 bits, **100% exact in BF16**) are staged through producer `cp.async.cg` into `MegaGemmStage` and unpacked in 6 PTX instructions directly into broadcasted `Bf16x2` registers.

### Measured PTX 9.3 Kernel Audit (Before vs. After Micro-Optimization Pass)

All 36 production entries (`7` mega + `21` prefill + `8` draft) build cleanly with **0 `.local` stack spills**:

| PTX Image | Entries | `.local` Spills | RoPE `brx.idx` | Unhinted `ld.global.*.8` | Key Measured PTX Deltas |
|---|---:|---:|---:|---:|---|
| **`qwen4_mega.ptx`** (`device/qwen4_mega/`) | **7** | **0** | 288 → **0** | 37 → **0** | `mbarrier.*` `4,128 → 684` (**-83.4%**); `nanosleep` `2,766 → 1,026` (**-62.9%**, 329 software spin-sleeps → `NamedBarrier<1,8>`); PTX lines `475,912 → 418,812` (**-12.0%**); 40 `sync_grid`s + 40 self-overwrite global passes deleted via direct epilogue NVLink4 tile push; QSA `o_acc` moved from SMEM to registers (freeing 8 KiB SMEM); 128-bit `v4.u32` GDN state & SwiGLU. |
| **`qwen4_prefill.ptx`** (`device/qwen4_prefill/`) | **21** | **0** | 52 → **0** | 112 → **0** | `scoped_ring` hoisted out of per-tile loops; `hc_pre_norm` `16 → 4` `bar.sync`, `ple_gate_norm` `8 → 3`; `radix_top512` `4 → 2` barriers/256 blocks (saving up to 2,048 barriers/token at 1M ctx); 128-bit `load_kv_tile_32<Fp8E4m3>`; 5-step warp `shfl.sync.up` `g_cum` scan in `gdn_wy.h` replacing 32-iter serial lane-0 SMEM loop. |
| **`qwen4_draft.ptx`** (`device/qwen4_draft/`) | **8** | **0** | 52 → **0** | 15 → **0** | `bar.sync` `892 → 711` (**-20.3%**), `mbarrier.*` `174 → 72` (**-58.6%**); fused SMEM SwiGLU MLP in `dflash2.h` (saves 2 global round-trips + ~30 barriers/call); `mtp_head_norm_rope_block` (4 barriers) replaced by warp-only `head_rmsnorm_rope_warp` (0 barriers); `2× ld.shared.u32` `load_vec_b_fragment` enabled 4× LLVM unroll on BF16-dense MTP (`mma` `410 → 910`, 0 spills). |

### Declarative C++26 `#embed` + `KernelSpec` Binding (`foreign/qwen4_mega/qwen4_mega.cc`)
All 36 kernel wrappers across `foreign/qwen4_{mega,prefill,draft}/` collapsed from **869 → 219 LOC (-74.8%)** using C++26 `#embed`, NTTP fixed strings, `driver::KernelSpec`, and `Program<Ks...>` pack indexing (`Ks...[0]`):

```cpp
// foreign/qwen4_mega/qwen4_mega.cc — 61 lines bind, validate, and expose all 7 megakernels
constexpr char qwen4_mega_text[] = {
#embed "qwen4_mega.ptx" suffix(, '\0')
};
export inline constexpr ptx::Image image = ptx::image(qwen4_mega_text);
static_assert(image.header == ptx::abi.header, "every image shares the engine's isa and target");

template<driver::Symbol Entry, driver::Residency Mode, driver::Wire Params>
using Spec = driver::KernelSpec<&image, Entry, driver::grid_1d(mega_grid_blocks), Mode, Params>;

export using MegaStepTierABf16KvKernel = Spec<"hadal_mega_step_tier_a_bf16kv", CoResident, MegaParams>;
export using GdnReplayCommitKernel     = Spec<"hadal_gdn_replay_commit", Ordinary, GdnCommitParams>;
static_assert(driver::all_same_budget<mega_budget, MegaStepTierABf16KvKernel, /* ... */>());
```

---

## 5. Zero-Cost Compile-Time Proofs & Linear Typestate (`device/prims/`)

Every safety primitive in [`device/prims/`](device/prims/) follows Brooks's Limit: **0 extra registers, 0 extra PTX instructions**, and every proof eliminates a real silent GPU failure mode before PTX is emitted:

1. **Exhaustive `consteval` MMA Bijection & Baker-to-Device Roundtrip (`fragment.h`, `tile_decode.h`):**
   `static_assert(verify_m16n8k16_bijection())` exhaustively verifies all 32 lanes × every register/half of `a(16×16)`, `b(16×8)`, `c(16×8)`, `weight(16×32)`, and `ldmatrix(8×8)`, A↔B K-index lockstep, and `Transposed` symmetry on every compile. `static_assert(verify_all_decoders_roundtrip())` proves `hadal-bake`'s encoder inverts all 4 `WeightTileDecoder`s (`NvFp4Tile`, `Fp8E4m3Tile`, `Int8PerChanTile`, `Bf16Tile`) bit-for-bit. Baker and kernels share the exact same `constexpr` functions — layout drift is uncompilable.
2. **32-Bank XOR Swizzle & `ldmatrix` Bounds Contract (`fragment.h`, `mma.h`):**
   Structural `concept SwizzleLayout<L>` proves at compile time that `offset(row, chunk)` is a bijection onto `[0, bytes/16)` with **0 bank conflicts across all 32 banks** for both `cp.async.cg` 16-byte writes and 32-lane `ldmatrix.x4` / `.trans` phases. `ldmatrix_b2` constrains `Swizzle::rows >= 16` while `ldmatrix_b1` (`.m8n8.x2`) allows `rows >= 8` — rejecting out-of-bounds SMEM matrix loads at compile time.
3. **Zero-Register Linear `cp.async` & NVLink4 Typestate (`stage_ring.h`, `sync.h`, `nvlink.h`, `order.h`):**
   - `ProducerCursor<S>` and `ConsumerCursor<S>` are move-only, `[[nodiscard]]`, have **no public `.next()`**, and hold only `(stage, parity)` (`sizeof == 8`, 0 extra PTX registers verified). The only legal way to advance a ring is `acquire_write → commit_filled` / `acquire_read → release_drained_warp(..., lane)` (which enforces `sync_warp()` before lane-0 `mbarrier.arrive`).
   - Non-forgeable empty witnesses `PeerArrived` and `PeerDrained` (`std::is_empty_v == true`, 0 bytes, 0 PTX ops) are constructed only by `await_peer_tiles_cta` / `publish` and required by-value to read peer NVLink tiles — making un-acquired peer reads unrepresentable.
4. **Concept-Gated Schedules + Offline Autotuner (`budget.h`, `bench/hadal/scripts/sweep_schedules.py`):**
   `ValidKernelSchedule<S>` and `WarpSpecializedSchedule<S>` check `fits(budget)`, `smem_bytes <= budget.shared_bytes`, `named_barriers_used < 16`, warp role partitioning, `stages >= 2`, and `SwizzleLayout<ActSwizzle>` on every kernel schedule. [`sweep_schedules.py`](bench/hadal/scripts/sweep_schedules.py) sweeps `(MTile, NTile, KTile, Stages, producer_warps, consumer_warps, blocks_per_sm, v_heads_per_cta)` through Clang + `ptxas --warn-on-spills --Werror` for Linux 2× 3090 tuning (`--ptx-only` verified on macOS across `gemm`, `qsa_fa2`, `gdn_wy`).

---

## 6. 3-Tier Speculative Decode, 15 µs Constrained Grammar & 4-State Prefix Cache

### 3-Tier Adaptive Speculation (`src/spec/`, `src/sampling/`)
1. **Tier 1 — Zero-GPU `SuffixDrafter v5` + Solo Wide-64 (`T ≤ 64`):** Raw Suffix Automaton (SAM) + JSON-escaped and unified-diff shadow SAMs + polynomial numeric progression matching propose up to 63 draft tokens with zero GPU drafter calls on code edits, refactors, and structured output.
2. **Tier 2 — `DFlash2`:** Unquantized BF16 5-layer block-diffusion drafter tapping `attn_hyper_connection` `mix` (`sub_in`) at layers `[19, 23, 27, 31, 35]` into a `W = 2,048` sliding-window KV ring to draft 7 tokens in parallel.
3. **Tier 3 — Native MTP (`blk.40`, `k = 1..6`):** Single-layer QSA + MoE drafter for prose and multi-stream serving (`c ≥ 2`).

Speculative verification and Philox sampling are mathematically lossless (zero distribution shift at both `T = 0` and `T > 0`).

### First-Class Constrained Generation (`src/grammar/`, `src/regex/`, `src/chat/`)
- **0-cost mask-free fast path:** Unconstrained requests skip mask construction and GPU mask upload completely (`StepConstraint::Unconstrained`).
- **Grammar Jump-Forward + GPU Draft Masking:** Forced single-choice token chains (JSON keys, punctuation, delimiters) inject straight into verify batches without drafter calls, and drafter proposals are masked on-GPU before verification.
- **Strict Token-ID Turn & Tool Parsing:** `<think>`, `</think>`, `<tool_call>`, and `</tool_call>` boundaries are parsed exclusively by special token IDs — never by substring scanning decoded UTF-8 prose.

### Atomic 4-State Hybrid Prefix Cache (`src/kv/`, `src/prefix/`, `src/sched/`, `src/engine/`)
Hybrid GDN + QSA + PLE + DFlash2 models cannot reuse prefixes from KV blocks alone. `hadal` maintains atomic 4-state snapshots across VRAM (`1/4` unified KV pool) and a pinned `HostSlab` via geometry-independent `kv::Command` executing real async VMM transfers (`copy_{dtod,htod,dtoh}_vmm`, `memset_vmm`) for all 7 command variants:
1. Paged **QSA KV + 4-token compressed Indexer K** (`64` tok/block, CoW refcounted, active `KvFormat`)
2. **30-layer GDN** FP32 recurrent state + `conv1d(k=4)` state
3. **Layer-2 PLE** dilated `conv1d(k=4, d=3)` state + per-slot EOS-reset `PleHistory`
4. **DFlash2** `W = 2,048` sliding-window KV + position ring

---

## 7. Zen 3 Host Engineering & Measured Microbenchmarks

Every microsecond spent on the host during speculative verify, PLE gather, or grammar masking steals tok/s directly from the GPUs. On Linux, [`CMakeLists.txt`](CMakeLists.txt) compiles host code with `-march=znver3 -O3 -flto=thin -fvisibility=hidden`; hot paths use pure portable C++26 (`[[assume(...)]]`, `std::countr_zero`, `w &= w - 1`, compile-time stride dispatch, 256-byte LUTs) with zero `<immintrin.h>` or raw pointers in dialect code.

### Measured Host Latency Wins (`release` `-O3 -flto=thin`, Apple Silicon arm64, median of 3–5 runs)

| Host Hot Path | Before | After | Speedup | Verified Clang 23 `-march=znver3 -O3` Codegen |
|---|---:|---:|---:|---|
| Grammar mask: `thinking, tools auto` (248K vocab, n=1950) | `38.8 µs` | **`15.1 µs`** | **2.57×** | 4× unrolled 256-bit `vmovups`/`vorps %ymm`, 0 `ud2` bounds checks |
| Grammar mask: `tool call required` (248K vocab, n=2590) | `38.5 µs` | **`14.8 µs`** | **2.60×** | O(1) 256-entry `first_byte_` cache + `RowMap::Identity` specialization |
| Grammar mask: `json schema content` (248K vocab, n=1141) | `70.3 µs` | **`32.2 µs`** | **2.18×** | Generation-stamped flat `SeenSet` (0 heap allocs), 40B `Frame` |
| Grammar mask: `all positions` (n=9,314) | `41.2 µs` | **`18.9 µs`** | **2.18×** | `blsrq`/`tzcntq`/`popcntq` `sole_token()`, stack `std::array` `explore()` |
| Jump-Forward `forced_chain` (6 tok, 248K vocab, n=500) | `1,180.3 µs` (max `3.50 ms`) | **`523.6 µs`** (max **`0.63 ms`**) | **2.25×** (`5.5×` max tail) | Reusable `saved_bits_` + O(1) `std::swap` (0 steady-state 93 KiB allocs) |
| Tokenizer encode / decode (`~3.7 KiB` mixed UTF-8) | `196.5 µs` / `34.3 µs` | **`87.3 µs` / `13.4 µs`** | **2.25× / 2.56×** | 256B UTF-8 `lead_table`, branchless `cmpl`+`sbbq`, AVX2 `vpor %ymm` ASCII scan |
| PLE `hash_batch` (10k tokens) | `28.77 ns/tok` | **`10.29 ns/tok`** | **2.80×** | **16 `mulxq` / 0 `divq`** via `std::index_sequence<0..15>` prime expansion |
| PLE `gather_rows` (65k rows, BF16 / FP8) | `458.5` / `127.2 ns/tok` | **`230.9` / `73.3 ns/tok`** | **1.99× / 1.74×** | Before: `16 callq _memmove` + 64 branches → After: **`128`/`256 vmovups %ymm`, 0 calls, 0 branches**, `vpmaxud` validation |
| PLE full-table fused `gather` (40 GB BF16 / 20 GB FP8) | `1,321` / `483 ns/tok` | **`967` / `311 ns/tok`** | **1.37× / 1.55×** | Fused in-register hash+gather (0 intermediate `RowIds` alloc) + move-only linear `StagingRing<4>` |

---

## 8. Bugs Caught Before Touching Silicon

Writing an engine on macOS without a GPU forces ruthless static proofs, PTX inspection, and a byte-accurate driver simulator (`foreign/driver_double` — sparse 4 KiB page-backed VMM memory). That discipline caught six severe bugs before the binary ever touched a 3090:

1. **Out-of-bounds SMEM read in `qwen4_mega`:** `layout.h` called `ldmatrix_b2` (`.m8n8.x4`, 16 rows) on 8-row `ActTile8x64`, making lanes `16..31` read past `stage.act_tile` into adjacent SMEM. Caught via PTX audit; fixed by adding `ldmatrix_b1` (`.m8n8.x2`) and constraining `ldmatrix_b2` to `Swizzle::rows >= 16` at compile time.
2. **Guaranteed dual-GPU NVLink4 deadlock:** `src/engine/backend.cc` originally waited on Card 0's completion event before launching Card 1 — Card 0 would stall forever on its first NVLink4 peer sentinel. Fixed by separating concurrent Card 0/1 enqueue from `wait_streams` and pinned with a `driver_double` test asserting zero waits occur before both cards enqueue.
3. **40 redundant 82-CTA `sync_grid`s + 40 self-overwrite global passes/step:** PTX audit revealed `nvlink_push_output_tiles` reloading `sublayer_local_partial` after a grid barrier and overwriting `local_tile` with the bytes it just read. Fused directly into a 16-lane 128-bit `scatter_gemm_tile` epilogue with tile-level NVLink4 sentinels.
4. **NVFP4 nibble-order contradiction between baker and PTX decoder:** `src/bake/mma_pack.cc` and `device/prims/nvfp4.h` originally disagreed on `(top, bot)` nibble interleaving. Unified onto one `constexpr` bijection in `fragment.h` + `consteval verify_all_decoders_roundtrip()` so they can never drift again.
5. **Four Linux-only OS landmines caught in audit:** `mmap()` on Linux sysfs `/sys/class/hadal_bar0` fails with `-ENODEV` (fixed with bounded `open`/`read`/`close` `file::read_small_file`); process-wide `mlockall(MCL_CURRENT | MCL_FUTURE)` would attempt to lock 20+ GiB `.qw4i` card files (replaced with targeted `::mlock` on hugepage/DMA slabs + immediate card unmapping); `io_uring` leaked cancelled tokens on `-ECANCELED` (fixed with `IOSQE_IO_HARDLINK` + erase); and `setup_host.sh` set contradictory `iommu=pt amd_iommu=off` (removed `amd_iommu=off`).
6. **Real checkpoint mismatches:** Auditing the actual `Qwen4-35B-A3B` / `NVFP4` / `FP8` / `Dflash2` Hugging Face checkpoints caught `normalizer: null` (no NFC), `I64` PLE metadata tensors, fused 3D BF16 MTP experts in the NVFP4 checkpoint, `[8192]` PLE norms, and `use_gemma_norm: false` in DFlash2 — all reconciled and verified against real 41.76 GiB baked bundles.

---

## 9. Codebase Architecture, C++26 Dialect & Hard LOC Cap

`hadal` draws a hard line between **dialect code** (pure C++26 named modules: zero `#include`, zero macros, zero raw pointers, zero exceptions/RTTI, zero inheritance, zero `NOLINT`, `Result<T, E>` with exhaustive `Retry`, `[[nodiscard]]` everywhere) and **quarantine zones** (confined strictly to hardware, OS, and vendor C ABI seams). See [`AGENTS.md`](AGENTS.md) (symlinked at [`CLAUDE.md`](CLAUDE.md)) for the full law and [`PINS.md`](PINS.md) for pinned toolchain/workaround records.

An aggressive Elon-Algorithm + template monomorphization pass cut the repository from **115,220 → 82,544 physical LOC (-28.4% net, ~39K LOC of duplication removed while adding all of Phase 5, proofs, bounded `logprobs`, and shared primitives)**, locked permanently by [`cmake/loc_gate.cmake`](cmake/loc_gate.cmake) inside `ctest`:

| Zone | Kind | Current LOC | Hard Cap (`loc_gate`) | Role |
|---|---|---:|---:|---|
| `src/` | dialect | `29,576` | `30,000` | Core modules: `bake`, `chat`, `cli`, `core`, `engine`, `grammar`, `handle`, `http` (server + `:client`), `json`, `kv`, `openai`, `ple`, `prefix`, `regex`, `safetensors`, `sampling`, `sched`, `sha256`, `spec`, `store`, `tokenizer` |
| `tests/` | dialect | `22,894` | `23,200` | 683 unit, property, fuzz, exhaustive, death, compile-fail, & Qwen4 checkpoint tests (`engine.testing`) |
| `device/` | quarantine | `15,063` | `15,500` | Single-source `model.h`, `prims/` PTX 9.3 primitives + `consteval` proofs, shared `qwen4/`, `qwen4_{mega,prefill,draft}/` |
| `foreign/` | quarantine | `5,106` | `5,250` | Typed module adapters: `driver` (`dlopen libcuda.so.1`), `driver_double` (sparse 4 KiB VMM simulator), `exec` (`stdexec`), `simdjson`, `gtest`, `ptx`, `qwen4_{mega,prefill,draft}` |
| `unsafe/` | quarantine | `3,169` | `3,250` | `posix`, `net` (`io_uring` Linux / `kqueue` macOS), `hugepage` (1 GiB `hugetlbfs` + `mbind` + targeted `mlock`), `file`, `file_write`, `process`, `thread_pool` (incl. `DedicatedWorker`), `fail`, `sha256_block` |
| `bench/` | dialect + py/sh | `2,687` | `2,750` | `hadal-bench` native HTTP/SSE benchmark harness + `dump_golden.py`, `verify_teacher.py`, `needle_1m.py`, `sweep_schedules.py`, `run_world_record_ledger.sh` |
| `apps/` | dialect | `2,509` | `2,600` | Operator binaries: `hadal-bake`, `hadal-tune`, `hadal-server`, `hadal` |
| `linux/` | kernel/sh | `826` | `860` | `setup_host.sh`, `hadal_bar0.c` (read-only BAR0 GDDR6X driver), `verify_oc_jitter.sh` |
| `cmake/` | build | `714` | `750` | `CMakeLists.txt`, `engine.cmake`, `ptx_gate.cmake`, `loc_gate.cmake`, `expect_abort.cmake` |
| **Total** | | **`82,544`** | **`83,500`** | Enforced automatically on every `ctest` run (`loc_gate`) |

---

## 10. Bare-Metal Linux 2× 3090 Setup

### Hardware & BIOS Prerequisites
- **Above 4G Decoding:** `Enabled` · **Resizable BAR:** `Enabled` (full `16G`/`32G` BAR1 aperture)
- **NVLink4 Bridge:** Seated across both RTX 3090s (`10de:2204`), showing `NV4` in `nvidia-smi topo -m`
- **NUMA Placement:** Both GPUs and `≥ 64 GiB` RAM (`≥ 128 GiB` recommended) on **NUMA node 0**

### Required Kernel & Toolchain Layers
- **Build toolchain:** LLVM Clang `≥ 23.1` (libc++ `import std`, `clang-tidy`, `lld`), CMake `≥ 4.5`, Ninja `≥ 1.13`, CUDA Toolkit (`ptxas`).
- **NVIDIA R610+ driver** (`libcuda.so.1` for PTX 9.3 JIT, `NVreg_EnableResizableBar=1`).
- **[`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock) (`gpu_unlock.ko`)** loaded strictly before `nvidia.ko` (`softdep nvidia pre: gpu_unlock`) to unlock full-rate GA102 BF16→FP32 tensor cores.
- **`hadal_bar0.ko` ([`linux/tune/hadal_bar0.c`](linux/tune/hadal_bar0.c), `Dual MIT/GPL`)**: minimal, strictly read-only PCI BAR0 telemetry exposing GDDR6X junction temp (`0xe2a8`, UQ7.5) and throttle bits under `/sys/class/hadal_bar0/gpu{0,1}/`.
- **Built-in Linux kernel:** `CONFIG_HUGETLBFS` (1 GiB pages on NUMA 0) + `io_uring` (≥ 5.19, raw syscalls, zero `liburing`). *(Disable Secure Boot or sign out-of-tree `.ko`s with an enrolled MOK.)*

```sh
# 1. Build, install, and auto-load read-only BAR0 GDDR6X telemetry module
make -C linux/tune && sudo make -C linux/tune install
sudo modprobe hadal_bar0
echo hadal_bar0 | sudo tee /etc/modules-load.d/hadal-bar0.conf

# 2. Audit and apply GRUB hugepages/NUMA isolation + /etc/modprobe.d/hadal-nvidia.conf
#    (reserves 23 x 1 GiB for FP8 PLE or 43 x 1 GiB for BF16 PLE; isolcpus/nohz_full/rcu_nocbs;
#     processor.max_cstate=1; iommu=pt; pcie_aspm=off; softdep nvidia pre: gpu_unlock)
sudo bash linux/tune/setup_host.sh --check --ple-format fp8
sudo bash linux/tune/setup_host.sh --apply --ple-format fp8   # or --ple-format bf16

# 3. Allow targeted mlock on hugepage/PLE/DMA slabs
sudo tee /etc/security/limits.d/99-hadal.conf <<'EOF'
* soft memlock unlimited
* hard memlock unlimited
EOF
# Reboot, then verify host + driver + BAR0 readiness:
sudo bash linux/tune/setup_host.sh --check --ple-format fp8
./build/release/apps/hadal-tune/hadal-tune check --format text

# 4. Validate any optional GDDR6X memory overclock (fails closed on ECC retry jitter > 1% or > 95 °C)
bash linux/tune/verify_oc_jitter.sh --strict \
  --duration-sec 60 --max-jitter-pct 1.0 \
  --max-gddr6x-temp-c 95 --max-gpu-temp-c 65 --step-log steps.log
```

---

## 11. Build, Test & End-to-End Usage

### Build Presets (macOS arm64 Development & Linux x86_64 Production)

| Preset | Compiler & Sanitizers | Device Checks / Visibility / Profiler |
|---|---|---|
| `dev` | `-O1 -g`, `-Werror`, trap-mode UBSan | Device invariants **on** |
| `release` | `-O3`, ThinLTO, `-fvisibility=hidden` | Device invariants **off** |
| `asan-ubsan` | `-O1 -g`, host ASan + UBSan | Device invariants **on** |
| `profile` | `-O3`, ThinLTO, `-fvisibility=hidden` | Device per-phase profiler **on** |
| `lint` | `dev` graph + whole-repo `clang-tidy` as errors | Device invariants **on** |

```sh
cmake --preset dev && cmake --build --preset dev && ctest --preset dev
cmake --preset release && cmake --build --preset release && ctest --preset release
cmake --preset asan-ubsan && cmake --build --preset asan-ubsan && ctest --preset asan-ubsan
cmake --preset lint && cmake --build --preset lint
ctest --test-dir build/dev --output-on-failure -L checkpoint   # real Qwen4-35B-A3B checkpoint parity
```

### Plan, Bake, Serve, Chat & Benchmark

```sh
# 1. Inspect compile-time VRAM/hugepage budgets & TP2 shard plans (no GPU or weights needed)
./build/release/apps/hadal-tune/hadal-tune budget
./build/release/apps/hadal-bake/hadal-bake plan --tier a --kv bf16 --ple fp8

# 2. Bake official HF safetensors into a 3-file "QW4I" v2 bundle (<stem>.{card0,card1,host}.qw4i)
./build/release/apps/hadal-bake/hadal-bake bake \
  --input /models/Qwen4-35B-A3B-NVFP4 \
  --dflash2-dir /models/Qwen4-35B-A3B-Dflash2 \
  --output /models/hadal-baked/qwen4-tier-a \
  --tier a --dense int8 --kv bf16 --ple fp8 --card both --threads 16
# (Pass `--ple bf16 --ple-from /models/Qwen4-35B-A3B` to splice lossless 38.15 GiB BF16 PLE.)

# Verify all 3 bundle files, SHA-256 digests, and TP2 VRAM footprint
./build/release/apps/hadal/hadal inspect /models/hadal-baked/qwen4-tier-a

# 3. Serve OpenAI /v1/responses + /v1/chat/completions pinned to NUMA node 0
numactl --cpunodebind=0 --membind=0 \
  ./build/release/apps/hadal-server/hadal-server \
    --image /models/hadal-baked/qwen4-tier-a \
    --host 127.0.0.1 --port 8080 \
    --ple-hugepage 1g --tier tier-a --kv bf16 --mode thinking

# 4. Interactive multi-turn REPL or single-turn JSON Schema constrained decode
./build/release/apps/hadal/hadal chat --server 127.0.0.1:8080 --mode thinking --effort high
./build/release/apps/hadal/hadal ask --server 127.0.0.1:8080 \
  --prompt "Return name and prime factors of 2048." \
  --mode non-thinking --json-schema schema.json

# 5. Benchmarks, offline sm_86 schedule sweep, golden layer dump, & verification ledger
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-repeat-check
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-decode
python3 bench/hadal/scripts/sweep_schedules.py --ptx-only
python3 bench/hadal/scripts/dump_golden.py --model /models/Qwen4-35B-A3B --out golden.pt
bash bench/hadal/scripts/run_world_record_ledger.sh --server 127.0.0.1:8080 --tier A
```

---

## 12. Honest Verification Boundary & License

**Verified today on macOS arm64 (LLVM Clang 23.1.6, libc++, CMake 4.5.1, Ninja 1.13.2):**
- **683 / 683 tests passing (100%)** across `dev`, `release` (`-O3` + ThinLTO + `-fvisibility=hidden`), and `asan-ubsan`, with **0 warnings (`-Werror`)** and **0 ASan/UBSan/leak findings**.
- **0 `clang-tidy` findings** across the entire `lint` build (zero `NOLINT` in dialect code) and **`loc_gate` passing (`82,544 / 83,500 LOC`)**.
- **2 / 2 real `Qwen4-35B-A3B` checkpoint parity tests** (`tokenizer.checkpoint`, `chat.checkpoint`) verified 100% against official Hugging Face files.
- **Real 41.76 GiB Tier A (`10.81 GiB` card0 + `10.81 GiB` card1 + `20.14 GiB` host) & Tier B 3-file `"QW4I"` v2 bundles** baked from official checkpoints and SHA-256 verified end-to-end via `hadal inspect`.
- **All 36 PTX 9.3 (`sm_86`) kernels emitted with 0 `.local` spills** and 0 unhinted 1-byte global loads; dual-GPU VMM weight streaming, concurrent non-deadlocking enqueue, all 7 `kv::Command`s, linear PLE staging ring, bounded `/v1/chat/completions` `logprobs` / `top_logprobs` (`0..20`) with exact FP64 `log_softmax` (`verify_teacher.py` wire contract), and `DedicatedWorker` HTTP verified end-to-end against `driver_double`.

**Pending bare-metal Linux x86_64 2× RTX 3090 silicon bring-up (no fake GPU numbers before silicon):**
- `ptxas -arch=sm_86 -v --warn-on-spills --Werror` SASS register allocation + `sweep_schedules.py` empirical tuning.
- Live dual-3090 NVLink4 execution with `Zagitta/gpu-unlock`, `hadal_bar0.ko`, `io_uring`, and 1 GiB `hugetlbfs`.
- Layer-by-layer numerical parity (`dump_golden.py`), HF BF16 teacher NLL/KL parity (`verify_teacher.py`), 1M needle recall (`needle_1m.py`), `plan-m5-repeat-check`, and live tok/s ledgers (`run_world_record_ledger.sh`).

### License
Licensed under **AGPL-3.0-only** (`SPDX-License-Identifier: AGPL-3.0-only`). The out-of-tree Linux kernel module [`linux/tune/hadal_bar0.c`](linux/tune/hadal_bar0.c) and its [`Makefile`](linux/tune/Makefile) are dual-licensed **`Dual MIT/GPL`**.
