<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# PLAN.md — Bare-Metal C++26 + Persistent CUDA Megakernel for `Qwen4-35B-A3B` on 2× RTX 3090 (NVLink4)

---

## 0. Mission, Target Hardware, & World-Record Bars

### 0.1 Mission
Build the **fastest, cleanest, bare-metal inference engine on Earth for `Qwen/Qwen4-35B-A3B` on `2× RTX 3090 (sm_86) + NVLink4`** — written in modern C++26 named modules with `stdexec` (`engine.exec`) for host async orchestration and a from-scratch, zero-spill, persistent PTX 9.3 CUDA megakernel on the GPUs.

### 0.2 Target Machine (Production: Bare-Metal Linux x86_64)
Development builds and CPU/PTX unit tests run on macOS arm64 (LLVM Clang 23 + libc++ + device-only `sm_86` PTX emission), but **every runtime, memory, kernel, and OS decision targets bare-metal Linux x86_64**:
- **Host:** Dual AMD EPYC 7v13 (Zen 3, `-march=znver3`), ≥ 128 GiB DDR4 ECC, NUMA node 0 pinned.
- **GPUs:** Exactly **2× water-cooled NVIDIA RTX 3090 FE 24 GiB** (`sm_86`, 82 SMs/card, 48 GiB total VRAM) connected via **NVLink4 bridge** (`52.6 GB/s` bidirectional, ~1–2 µs direct peer-store latency).
- **Aggregate Hardware Ceiling:**
  - **GDDR6X Bandwidth:** `1,872 GB/s` stock (`936 GB/s`/card) → **`~2,100–2,160 GB/s`** with verified ECC-clean OC (`+1800–2200` mem) — **higher raw memory bandwidth than a single RTX 5090 (`1,792 GB/s`)**.
  - **BF16→FP32 Tensor Cores:** `142 TFLOPS` stock → **`~240–270 TFLOPS`** sustained with **`Zagitta/gpu-unlock`** Linux boot-time GSP module (unlocking GeForce Ampere's artificial half-rate cap; bit-identical outputs, zero VBIOS flash).
- **Kernel-Space Freedom:** Full bare-metal Linux root access — custom kernel modules (`Zagitta/gpu-unlock`, optional BAR0 telemetry), 1 GiB `hugetlbfs`, `mlockall`, NUMA pinning, CPU isolation (`isolcpus`/`nohz_full`), `io_uring`, and `nvidia-open` / RM tuning are all first-class levers.

### 0.3 Verified Dec 9, 2026 Competitive Landscape & Our Target Bars

| Engine / Stack | Hardware | Plain `c1` | Prose `c1` | Code `c1` | Code Edit / Lookup | Multi-stream | Cold Prefill |
|---|---|---:|---:|---:|---:|---:|---:|
| [`bpx03/QEngine`](https://github.com/bpx03/QEngine/blob/main/docs/models/qwen4-35b-a3b.md) *(2× 3090 NVLink king)* | 2× 3090 NVLink | 246 *(274 w4)* | 405 *(442 w4)* | **608** *(659 w4)* | — | 875 `c4` / **1,681** `c16` | **19.4–19.5K** *(D3)* |
| [`TheInfamousJrod` Turbo v4](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning) | 2× 3090 NVLink + `gpu-unlock` + OC | 142 *(van.)* | 259 *(395 LMX R1)* | 571 *(418 LMX C1)* | — | **948** `c4` | 12.6K |
| [`lulakien/qwen4-35b-a3b-2x3090`](https://github.com/lulakien/qwen4-35b-a3b-2x3090) | 2× 3090 PCIe + `gpu-unlock` | 174 | 303 *(MTP2)* | 546 *(DF2)* | — | **1,026** `c4` | 11.0K |
| [`lxe/q4x`](https://github.com/lxe/q4x) *(Rust+CUDA)* | 2× 3090 PCIe x16+x4 | 137 | 243–299 | 323–352 | **855–1,142** | — | 3.6K |
| [`Niko1221/Strata` PR #8149](https://github.com/Niko1221/Strata/pull/8149) | **1× 3090** (280W) | — | — | 310–379 | **1,319** *(1,041 @64K)* | 1,151 `c2` | 5.7K |
| [`sfumato-ai/seppia` PR #22](https://github.com/sfumato-ai/seppia/pull/22) | **1× 3090** (300W) | 157 | 240–286 | 516 *(606 HE)* | — | — | — |
| [`syv-ai/HyperQwen`](https://github.com/syv-ai/HyperQwen/blob/main/qwen4/README.md) | **1× 3090** (270W) | 195 | 230–289 | 451 *(692 HE)* | 737 | **2,831** `c96` | 6.3K |
| *Reference: 1× RTX 5090 (water-cooled OC)* | *1× 5090 (`1,814 GB/s`)* | *170* | *374* | ***692*** | — | *1,420 `c4`* | *23.4K* |
| **HADAL-QWEN4 TARGET (Tier A: W4A16)** | **2× 3090 NVLink4 + `gpu-unlock`** | **420–530** | **520–680** | **950–1,350+** | **1,800–2,500+** | **1,600–2,200** `c4` / **4,000+** `c64` | **19–25K+** |
| **HADAL-QWEN4 TARGET (Tier B: Official FP8)** | **2× 3090 NVLink4 + `gpu-unlock`** | **330–400** | **400–520** | **700–920+** | **1,400–1,900+** | **1,200–1,600** `c4` | **18–23K+** |

**Why nobody has hit these numbers yet:** Every dual-3090 leader is either inside Python/vLLM (`TheInfamousJrod`, `lulakien` — hundreds of kernel launches/step), limited to non-NVLink PCIe (`q4x`), single-GPU only (`seppia`, `HyperQwen`, `Strata #8149`), or launching separate graphs without Solo Wide-64 + 4-bit screened exact `lm_head` + inline NVLink4 megakernel fusion (`QEngine`).

### 0.4 Locked Decisions

| Decision | Locked Choice |
|---|---|
| **Model** | `Qwen/Qwen4-35B-A3B` (`56.82B` total = `35.04B` LM + `20.48B` PLE + `0.86B` MTP + `0.45B` ViT; `~3.32B` active arithmetic/token, `1,048,576` native context). |
| **Weight Formats** | **Dual-tier behind one compile-time tile decoder:** **Tier A** (`RadixArk/Qwen4-35B-A3B-NVFP4` W4A16 g16 routed experts + per-channel INT8 W8A16 dense + BF16 `lm_head`) AND **Tier B** (Official `Qwen/Qwen4-35B-A3B-FP8` W8A16 e4m3 routed experts + INT8 or BF16 dense + BF16 `lm_head`). |
| **KV Cache Formats** | **Lossless BF16 KV** (default — fits full **1,048,576** tokens on Tier A!) + **Software 5-op E4M3 FP8 KV** option (enables full **1M** context on Tier B Official FP8 too). |
| **Speculative Suite** | **All 3 adaptive drafters:** (1) Zero-cost **`SuffixDrafter v5`** + **Solo Wide-64 (`T ≤ 64`)** verify, (2) **`RadixArk/Qwen4-35B-A3B-Dflash2`** (BF16 body, `mix` tap, screened/FP8 draft head), (3) **Native MTP (`blk.40` 2026-12-07 weights, adaptive `k=1..6`)**, plus **Grammar Jump-Forward & Draft Masking**. |
| **Vision (ViT)** | **Text-only for M0–M5** (maximum speed, zero bloat), with a clean multimodal `inputs_embeds` + lazy host-RAM ViT hook reserved for M6. |
| **API & Grammar** | Full **OpenAI Responses API (`/v1/responses`) + Chat Completions (`/v1/chat/completions`)** + streaming tool calls + structured-output grammar (`llguidance`-style slice/trie engine) with **0-cost mask-free fast path** for unconstrained requests and **token-ID turn parsing** (never substring scanning!). |
| **Host Language & Runtime** | **Lean C++26 named modules** (`Clang 23 + libc++ + import std`), **KEEP `stdexec` (`engine.exec`)** for host async orchestration (HTTP/SSE, PLE prefetch, prefix-cache DMA, dual-GPU launch/completion senders, cancellation). |
| **Device Compiler** | Clang 23 device-only CUDA → **PTX 9.3** (`sm_86`), `#embed` into host binary via `foreign/`, `dlopen("libcuda.so.1")`, `ptxas -arch=sm_86 -v --warn-on-spills --Werror` on Linux (`0` local/stack spills!). |
| **Numerics Contract** | **Standard ML-lossless FP32 accumulation** on `mma.sync.m16n8k16`, hardware SFU `ex2.approx`/`rsqrt.approx` + FMA contraction, single BF16 `P` in attention, FP64 RoPE > 262K, **strict batch-1 deterministic repeatability** (zero arrival-order atomics). No bit-exact CPU=prefill=decode dogma, no 3-way `P` split, no `mma_model` software emulator. |
| **Linux / Kernel Space** | Full Linux optimization: `Zagitta/gpu-unlock`, 1 GiB `hugetlbfs` + `mlockall`, NUMA node-0 binding, `io_uring` reactor backend, Resizable BAR + VMM 2 MiB contiguous VRAM, verified ECC-clean OC (no 480-min brick-wall soak lock). |

---

## 1. Exact `Qwen4-35B-A3B` Mathematical Specification

All shapes and equations below are verified directly against `Qwen/Qwen4-35B-A3B/config.json`, `RadixArk/Qwen4-35B-A3B-Dflash2/config.json`, and Hugging Face `transformers` `src/transformers/models/qwen4_exp/modular_qwen4_exp.py`. They live **once** in `device/model.h` (`constexpr` / `static_assert`) and are re-exported to host modules via `engine.model`.

### 1.1 Compile-Time Model Constants (`device/model.h`)
```cpp
inline constexpr int L                  = 40;        // layers 0..39
inline constexpr int H                  = 2048;      // hidden_size
inline constexpr int V                  = 248320;    // vocab_size (untied)
inline constexpr int MAX_CTX            = 1048576;   // native 1M context
inline constexpr int BOS_ID             = 248044;
inline constexpr int EOS_ID             = 248044;
inline constexpr float RMS_EPS          = 1e-6f;     // (1 + w)-centered RMSNorm

// Hyper-Connections (4 gated parallel residual streams)
inline constexpr int HC_COUNT           = 4;
inline constexpr int HC_HIDDEN          = HC_COUNT * H; // 8192
inline constexpr int HC_LOWRANK         = 256;

// Layer-2 PLE / N-gram Engram (layer_idx == 1, 1-indexed ple_layer_ids = [2])
inline constexpr int PLE_LAYER_IDX      = 1;
inline constexpr int PLE_NGRAM_SIZE     = 3;         // bigrams + trigrams
inline constexpr int PLE_HEADS_PER_NG   = 8;
inline constexpr int PLE_NUM_HEADS      = 16;        // (3 - 1) * 8
inline constexpr int PLE_HEAD_DIM       = 128;       // 2048 / 16
inline constexpr int PLE_CONV_K         = 4;
inline constexpr int PLE_CONV_DILATION  = 3;         // state len = (4-1)*3 = 9
inline constexpr int PLE_SEED           = 1234;
inline constexpr int64_t PLE_BASE_PRIME = 10000000;
inline constexpr int PLE_DIVISOR        = 512;       // padded rows = 160,003,584

// 30 Gated DeltaNet layers (layer_idx % 4 != 3)
inline constexpr int GDN_K_HEADS        = 16;        // TP2: 8 / card
inline constexpr int GDN_V_HEADS        = 32;        // TP2: 16 / card
inline constexpr int GDN_HEAD_DIM       = 128;
inline constexpr int GDN_CONV_K         = 4;
// output_gate_type = "sigmoid" (NOTE: sigmoid, not SiLU!)

// 10 Qwen Sparse Attention (QSA) layers (layer_idx % 4 == 3: 3,7,11,15,19,23,27,31,35,39)
inline constexpr int QSA_Q_HEADS        = 16;        // TP2: 8 / card
inline constexpr int QSA_KV_HEADS       = 2;         // TP2: 1 / card
inline constexpr int QSA_HEAD_DIM       = 256;
inline constexpr int QSA_ROPE_DIM       = 64;        // partial_rotary_factor = 0.25
inline constexpr double ROPE_THETA      = 10000000.0;
inline constexpr int MROPE_SECTION[3]   = {11, 11, 10}; // interleaved mRoPE
// QSA Indexer (replicated on both cards — tiny!)
inline constexpr int IDX_Q_HEADS        = 4;
inline constexpr int IDX_KV_HEADS       = 1;
inline constexpr int IDX_HEAD_DIM       = 128;
inline constexpr int IDX_COMPRESS_RATIO = 4;         // 4 consecutive K averaged per block
inline constexpr int IDX_BUDGET_TOKENS  = 2048;      // top 512 complete blocks + 0..3 tail
inline constexpr int IDX_BUDGET_BLOCKS  = IDX_BUDGET_TOKENS / IDX_COMPRESS_RATIO; // 512

// 40 MoE Blocks (every layer)
inline constexpr int NUM_EXPERTS        = 256;
inline constexpr int TOP_K_EXPERTS      = 8;         // norm_topk_prob = true
inline constexpr int MOE_INTER          = 512;       // TP2: 256 / card
inline constexpr int SHARED_INTER       = 512;       // TP2: 256 / card

// Native MTP (Layer 40: 1 QSA + 256 experts, shares target embed_tokens & lm_head)
inline constexpr int MTP_LAYERS         = 1;

// RadixArk/Qwen4-35B-A3B-Dflash2 Drafter
inline constexpr int DF2_LAYERS         = 5;
inline constexpr int DF2_BLOCK_SIZE     = 8;         // 1 anchor + 7 masks
inline constexpr int DF2_MASK_TOKEN_ID  = 248077;
inline constexpr int DF2_TAP_LAYERS[5]  = {19, 23, 27, 31, 35}; // TAP = mix (block_input)!
inline constexpr int DF2_Q_HEADS        = 16;
inline constexpr int DF2_KV_HEADS       = 2;
inline constexpr int DF2_HEAD_DIM       = 128;
inline constexpr int DF2_INTER          = 6144;
inline constexpr int DF2_WINDOW         = 2048;
inline constexpr int DF2_CONV_K         = 2;
inline constexpr int DF2_CONV_GROUP     = 16;
inline constexpr int DF2_SEL_RANK       = 256;
inline constexpr int DF2_SEL_TOPK       = 16;
```

### 1.2 Exact Layer-by-Layer Forward Equations

1. **Input Embedding & 4-Lane Initialization:**
   - Look up `e_0 = embed_tokens[tok]` (`[2048]`, BF16, pinned 1 GiB hugepage host RAM, `4 KB/tok`).
   - Broadcast across all 4 Hyper-Connection lanes: `h[0..3] = [e_0, e_0, e_0, e_0]` (`[4, 2048]`).
   - **Async PLE overlap:** Immediately on receiving `token_ids` (before Layer 0 begins), compute the 16 PLE row indices for Layer `idx = 1` and issue an async gather of `16 × 128` (`4 KB/tok` BF16 or `2 KB/tok` FP8) from pinned 1 GiB hugepage host RAM into GPU staging so it arrives before Layer 1 starts.

2. **Layer 2 (`layer_idx == 1`) PLE / Engram Injection** *(runs BEFORE Layer 1's `attn_hyper_connection`)*:
   - **Hash multipliers** (`constexpr`, SplitMix64 with `gamma = 0x9E3779B97F4A7C15`, `m1 = 0xBF58476D1CE4E5B9`, `m2 = 0x94D049BB133111EB`, `prime_1 = 10007`, `seed = 1234`, `ple_layer_index = 0`):
     `mult[i] = 2 * (splitmix64(seed + gamma * (i + 1)) % half_bound) + 1` for `i ∈ {0, 1, 2}` where `half_bound = (((1<<63)-1) / 248320) / 2`.
   - **EOS-reset shift:** Maintain 2-token history initialized to `EOS_ID (248044)`; any token prior to the most recent `EOS_ID` in the sequence is replaced by `EOS_ID`.
   - **Row IDs:**
     - Bigram (`heads 0..7`): `mix2 = (t[0] * mult[0]) ^ (t[-1] * mult[1])`; `row[h] = (mix2 % prime[h]) + offset[h]`.
     - Trigram (`heads 8..15`): `mix3 = mix2 ^ (t[-2] * mult[2])`; `row[h] = (mix3 % prime[h]) + offset[h]`.
     - `prime[0..15]` are the 16 consecutive primes strictly greater than `9,999,999` (`10,000,019 .. 10,000,339`).
   - **Projection, Signed-Sqrt Gate, & Dilated Conv:**
     - `e = concat(table[row[0..15]])` `[2048]`.
     - `K = group_rmsnorm(W_key @ e, 2048)` `[4, 2048]`; `V = W_val @ e` `[2048]`; `Q = group_rmsnorm(h, 2048)` `[4, 2048]`.
     - For each lane `c ∈ 0..3`: `g_c = dot(K[c], Q[c]) / sqrt(2048)`; `g_c = sign(g_c) * sqrt(max(|g_c|, 1e-6))`; `gv[c] = sigmoid(g_c) * V`.
     - `conv_in = group_rmsnorm(gv, 2048)` `[8192]`.
     - **Dilated causal depthwise `conv1d`** (`kernel=4, dilation=3`, history ring length `9` per sequence, SiLU activation after conv, zeroing any padded slots!).
     - `h ← h + gv + conv_out`.

3. **Hyper-Connection Pre-Block Mix & Post-Block Inject (All 80 Sublayers):**
   - `hn[c] = rmsnorm(h[c], w_hc_norm[c])` for `c ∈ 0..3` (note `(1 + w)` centering, `eps = 1e-6`).
   - `z = silu((W_down @ hn) / 4)` (`[256]`).
   - `m = sigmoid(W_up @ z)` (`[4, 2048]`).
   - **`sub_in = (1/4) * sum_{c=0..3} (m[c] * hn[c])`** (`[2048]`).
     - **CRITICAL DFLASH2 INVARIANT:** At `layer_idx ∈ {19, 23, 27, 31, 35}`, **`sub_in` (the `attn_hyper_connection` output, i.e. `mix` / `block_input`)** is captured as the DFlash2 target hidden tap — **NEVER `mean(h)`**!
   - `inj[c] = 2 * sigmoid((W_inj[c] · hn) / 4)` for `c ∈ 0..3`.
   - Run sublayer: `y = Sublayer(sub_in)` (`[2048]`, summed across TP2 via NVLink4).
   - Inject: `h[c] ← h[c] + inj[c] * y` for `c ∈ 0..3`.

4. **30 Gated DeltaNet Layers (`layer_idx % 4 != 3`, TP2 split: `8` K / `16` V heads/card):**
   - Projections: `qkv` (`[2048 + 2048 + 4096]` → `[1024 + 1024 + 2048]`/card), `z` (`[4096]` → `[2048]`/card), `a` & `b` (`[32]` → `[16]`/card).
   - Causal depthwise `conv1d(k=4)` + SiLU on `qkv`, then per-head L2-normalize `q` & `k` (scaled by `1/sqrt(128)` on `q`).
   - Decay `g = -exp(A_log) * softplus(a + dt_bias)`, update rate `beta = sigmoid(b)`.
   - Recurrence per V-head (2 V-heads share each K-head):
     - `S ← exp(g) * S`
     - `v_pred = S^T @ k`
     - `S ← S + k ⊗ (beta * (v - v_pred))`
     - `o = S^T @ q`
   - Gated RMSNorm with **`sigmoid` gate** (`y = rmsnorm(o) * sigmoid(z)`), followed by row-parallel `out_proj` + inline NVLink4 all-reduce.

5. **10 QSA Sparse Attention Layers (`layer_idx % 4 == 3`, TP2 split: `8` Q / `1` KV head/card; replicated Indexer):**
   - `q_proj` outputs `query` (`[16, 256]` → `[8, 256]`/card) AND `gate` (`[16, 256]` → `[8, 256]`/card).
   - `q_norm` & `k_norm` (per-head RMSNorm, dim `256`), interleaved partial mRoPE on first `64` dims (`theta = 1e7`; compute `cos`/`sin` in **FP64** when `pos >= 262,144`!).
   - **QSA Indexer (replicated on both GPUs, 0 comm):**
     - `index_qk_proj`: `2048 → 5 × 128` (`4` Q + `1` K).
     - `q_idx = rope64(q_ln(q_idx))`.
     - Accumulate raw `k_idx` + `(cos, sin)` in a 4-token tail; on every completed block of 4 tokens: `k_blk = rope64_group_start(k_ln(mean_4(k_raw)))`, append to compressed indexer K cache (`128` BF16/block = `640 MiB` @ 1M across 10 layers).
     - Score all completed blocks `g`: `score[g] = sum_{h=0..3} relu(dot(q_idx[h], k_blk[g])) / sqrt(128)`.
     - If total completed blocks `> 512`, select top-512 blocks, **tie-break toward lower block ID, and sort selected block IDs ascending** (deterministic summation order!). Always include the `0..3` tokens of the current incomplete tail block.
   - **Sparse Attention:** GQA-8 attention (`8` Q heads attend to `1` KV head per GPU) over the `≤ 2,051` selected tokens, scaled by `1/sqrt(256)`, fused with `attn_out *= sigmoid(gate)`, then row-parallel `o_proj` + inline NVLink4 all-reduce.

6. **40 MoE Blocks (TP2 width-split: `256` cols/card per routed expert + `256` cols/card shared expert):**
   - Router logits `r = W_router @ sub_in` (`[256]`, BF16), `p = softmax(r)`, select top-8 (tie-break: lower expert ID), renormalize `w_i = p_i / sum(p_top8)`.
   - Routed experts: for each active expert `e`, `h_e = silu(W_gate[e] @ sub_in) * (W_up[e] @ sub_in)` (`[256]`/card), accumulate `sum_e w_e * (W_down[e] @ h_e)`.
   - Shared expert (overlapped/fused): `g_s = sigmoid(w_shared_gate · sub_in)`, `y_s = g_s * (W_shared_down @ (silu(W_shared_gate_proj @ sub_in) * (W_shared_up @ sub_in)))`.
   - Combine `y_moe_partial = y_routed_partial + y_shared_partial` and push over NVLink4 (`st.release.sys`).

7. **Final Mixer & `lm_head`:**
   - Apply final `hyper_connection_mixer` (`use_combine = false`, NO extra final RMSNorm) → `h_final [2048]`.
   - Vocab-parallel `lm_head` (`124,160` rows/card) → exact top-k / greedy merge over NVLink4 (`512 B`!).

8. **RadixArk DFlash2 Drafter (exact equations from `config.json` & `NInferno`/`seppia`):**
   - Inputs: anchor token embedding + 7 `<|MASK|>` (`248077`) embeddings + concatenated/projected target `mix` taps from layers `[19, 23, 27, 31, 35]` into a `W = 2,048` sliding-window KV ring.
   - 5 causal GQA layers (`16` Q / `2` KV × `128`, `inter = 6,144`, RoPE `partial=1.0`, `theta=1e7`), each Attention and MLP sublayer wrapped in **2-tap dynamic grouped causal convolution** (`group = 16`, input + output sides reusing the same `delta = W_delta @ X_norm`, zero cross-block history).
   - Draft `lm_head` → top-16 unary scores `u_i` & IDs `C_i` per mask slot `i ∈ 0..6`.
   - **Rank-256 Conditional Markov Selector Walk** (left-to-right `i = 0..6`):
     `g_i = W_hidden @ h_i`; `E_i[c] = u_i[c] + sum_{r=0..255} W_pred[prev_tok, r] * g_i[r] * W_succ[C_i[c], r]`. Pick `argmax` (greedy) or sample `softmax(E_i / T)` (`T > 0`), keeping exact `q_i` for lossless target rejection sampling.

---

## 2. Bare-Metal Linux & Kernel-Space Optimization Stack

Because we own the Linux box completely, we eliminate every OS, TLB, PCIe, driver, and scheduler tax before a single FLOP executes:

### 2.1 Linux Boot & Kernel Parameters (`/etc/default/grub` + `linux/tune/setup_host.sh`)
```text
iommu=pt pcie_aspm=off amd_iommu=off
hugepagesz=1G hugepages=48 default_hugepagesz=1G
transparent_hugepage=always
isolcpus=<node0_engine_cores> nohz_full=<node0_engine_cores> rcu_nocbs=<node0_engine_cores>
processor.max_cstate=1
```
- **1 GiB Hugetlbfs for PLE + `embed_tokens` + DMA Mailboxes:**
  - 41 GiB BF16 PLE on 4 KB pages = **10.7 million TLB entries** (constant L2 TLB thrashing on random n-gram hashes).
  - 41 GiB BF16 PLE on **1 GiB hugepages** = **41 TLB entries total → 100% DTLB hit rate on every single token!**
  - Allocated via `mmap(MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB)` + `mbind(MPOL_BIND, node=0)` + `mlockall(MCL_CURRENT | MCL_FUTURE)` + `cuMemHostRegister(CU_MEMHOSTREGISTER_PORTABLE | DEVICEMAP)` + sequential page-fault pre-warm at boot (~1.5 s vs 21.4 s, zero swap/reclaim stalls ever!).

### 2.2 GPU Kernel Modules & Hardware Unlocks (`linux/tune/`)
1. **`Zagitta/gpu-unlock` Linux Kernel Module:**
   - Loaded before `nvidia.ko` at boot; patches GA102 GSP firmware so BF16/FP16→FP32 tensor core issue rate unlocks from **½-rate (71 TFLOPS) → full-rate (~125–142 TFLOPS/card = ~250–280 TFLOPS total)**.
   - Zero VBIOS flash, survives driver updates, **bit-identical outputs**, `+50–65%` prefill speedup for free.
2. **NVLink4 + Resizable BAR + VMM Physical Placement:**
   - `NVreg_EnableResizableBar=1`, `nvidia-smi -pm 1`, NVLink4 P2P enabled (`cuCtxEnablePeerAccess`) verified at startup.
   - All VRAM allocations (weights, KV pools, NVLink mailboxes) use CUDA Virtual Memory Management (`cuMemCreate` / `cuMemMap`) at 2 MiB physical granularity with `CU_MEM_ACCESS_FLAGS_PROT_READWRITE` mapped to **both** GPUs on the NVLink mailbox window → zero GPU TLB page-walk misses on cross-card stores!
   - `cudaDeviceSetLimit(cudaLimitStackSize, 0)` at startup (saves **`~123 MiB/card`** idle stack reservation).
3. **Water-Cooled Power & ECC-Clean Overclock Validation (`hadal-tune`):**
   - Water-cooled 3090 FEs sustain **390–450 W** and verified ECC-clean OC (`+120–150` core / `+1800–2200` GDDR6X → `~1,060 GB/s`/card = **`~2,120 GB/s` combined**).
   - **Hard-delete the old 480-minute fail-closed soak lock!** Replace with an opt-in 60-second **ECC-clean jitter & BAR0 GDDR6X junction-temp validator** (like `TheInfamousJrod`'s `check_sustained_jitter`: confirms `< 1%` step-time spread across 8×384 sustained decodes and reads BAR0 GDDR6X junction temps directly so silent GDDR6X ECC replays are caught immediately).
4. **Custom Linux Kernel-Space Escape Hatches (On the Table If Profiling Warrants):**
   - Direct `/dev/mem` or tiny out-of-tree `hadal_bar0.ko` read-only BAR0 sensor module for microsecond-accurate GDDR6X junction temp + hardware throttle register telemetry without `nvml` polling overhead.
   - `io_uring` (`IORING_SETUP_SQPOLL | IORING_SETUP_COOP_TASKRUN`) reactor backend in `unsafe/net/wait.linux.cc` (macOS keeps `kqueue` in `unsafe/net/wait.darwin.cc`) + `TCP_NODELAY` + `SO_BUSY_POLL` for sub-10 µs HTTP SSE token flushing.
   - Pin the host engine worker threads to isolated NUMA node-0 cores with `SCHED_FIFO` + `pthread_setaffinity_np` so OS scheduling jitter never steals a microsecond from the GPU step loop.

---

## 3. Dual-Tier Weight/KV Precision & Exact 48 GiB VRAM Plan

### 3.1 Compile-Time Tile Policy (Two Weight Tiers, One Tensor-Core Engine)
As proven by `minamism`'s `sm_86` vs `sm_120` SASS teardown, weight-only `W4A16` and `W8A16` execute the **exact same `HMMA.16816.F32.BF16`** instruction on an RTX 3090 as on an RTX 5090 — only the 5–7 instruction register unpack before `mma.sync` changes:

| Tensor Group | Tier A: `NVFP4/W4A16` *(Default — Max Speed + 1M BF16 KV)* | Tier B: `Official FP8` *(Zero 3rd-Party Quant)* |
|---|---|---|
| **PLE Table (20.48B)** | Lossless BF16 (`41 GiB`) or Official FP8 (`20.5 GiB`) in **1 GiB hugepage Host RAM** | Official FP8 (`20.5 GiB`) in **1 GiB hugepage Host RAM** |
| **`embed_tokens` (0.51B)** | Lossless BF16 (`1.02 GiB`) in **Host RAM** | Lossless BF16 (`1.02 GiB`) in **Host RAM** |
| **Routed Experts (40×256 + MTP)** | **NVFP4 `E2M1` group-16** (`E4M3` block scale + per-tensor `scale_2`) from `RadixArk/Qwen4-35B-A3B-NVFP4` | **Official `FP8 E4M3`** (`128×128` FP32 block scales) from `Qwen/Qwen4-35B-A3B-FP8` |
| **Dense Projections** (GDN, QSA, HC, shared, MTP fc) | **Per-channel INT8 W8A16** *(baked from BF16; optional BF16-dense build)* | **Per-channel INT8 W8A16** *(default)* or **100% BF16** |
| **Sensitive Weights** (routers, indexers, PLE key/val, norms, `A_log`/`dt_bias`, `conv1d`) | **Lossless BF16 / FP32** | **Lossless BF16 / FP32** |
| **Target `lm_head`** | **3-Plane Bit-Split Exact BF16** (`hi4` screen plane + exact residual, vocab-sharded 124K/card) | **3-Plane Bit-Split Exact BF16** (vocab-sharded 124K/card) |
| **DFlash2 Drafter** | **BF16 5-layer body** (NEVER quantized!) + FP8/screened draft `lm_head` | **BF16 5-layer body** + FP8/screened draft `lm_head` |
| **QSA KV Cache (10 layers)** | **Lossless BF16** (`20 KiB/tok` → **full 1M fits!**) | **Lossless BF16** (`~410K` ctx) OR **5-op Software `E4M3` FP8** (`10 KiB/tok` → **full 1M fits!**) |
| **GDN Recurrent State (30 layers)** | **FP32** (`60 MiB/seq` = `30 MiB/card`, lossless) or **FP16** (`15 MiB/card`, optional INT8 at `c ≥ 16`) | Same |

### 3.2 Exact Per-Card VRAM Budget (2× RTX 3090 = 48.0 GiB)

| Region | Tier A (`NVFP4 + INT8 dense`) | Tier B (`Official FP8 + INT8 dense`) |
|---|---:|---:|
| Routed Experts (40×256 + MTP, TP2 sharded) | `8.68 GiB / card` | `15.55 GiB / card` |
| Dense Body (GDN + QSA + replicated HC + shared + router) | `1.08 GiB / card` | `1.08 GiB / card` |
| Target `lm_head` (124,160 rows/card, 3-plane exact BF16) | `0.51 GiB / card` | `0.51 GiB / card` |
| DFlash2 Drafter (BF16 body + FP8 draft head + 2K ring) | `0.58 GiB / card` | `0.58 GiB / card` |
| Workspace + NVLink mailboxes + GDN/PLE state (`S = 8` slots) | `0.78 GiB / card` | `0.78 GiB / card` |
| CUDA Context / Driver overhead (`cudaLimitStackSize = 0`) | `0.35 GiB / card` | `0.35 GiB / card` |
| **Fixed VRAM / Card** | **`11.98 GiB / 24.0 GiB`** | **`18.85 GiB / 24.0 GiB`** |
| **Free VRAM for KV + Indexer K (Both Cards Combined)** | **`24.04 GiB` → FULL 1,048,576 (1M) LOSSLESS BF16 KV!** *(20.0 GiB KV + 0.64 GiB indexer K + 3.4 GiB headroom!)* | **`10.30 GiB` → ~490K Lossless BF16 KV** OR **~960K–1M Software FP8 KV** *(drop MTP = 1.05M FP8 KV w/ 1.2 GiB headroom!)* |

### 3.3 Numerics & Verification Contract (Replacing Old Bit-Exact Dogma)
- **Fast ML-Lossless Math:** FP32 tensor-core accumulation (`mma.sync.m16n8k16.f32.bf16.bf16.f32`), single BF16 `P` in attention, hardware SFU `ex2.approx`/`rsqrt.approx` + FMA contraction, FP64 RoPE trig for `pos ≥ 262,144`.
- **Strict Batch-1 Deterministic Repeatability (`DET=1` Always On, Cost `< 0.03 ms/step`):**
  - Zero atomic split-K reductions (fixed split-order reduction in registers/SMEM).
  - Zero atomic MoE route scattering (deterministic route-order CSR grouping).
  - Deterministic QSA top-512 block selection (ties to lowest block ID, sorted ascending before FlashAttention).
- **Quality Gates Against Official `Qwen/Qwen4-35B-A3B` BF16 Teacher:**
  - Teacher-forced NLL delta: `≤ +0.008` (Tier A) / `≤ +0.004` (Tier B).
  - 100% greedy repeatability (`repeat_check` from 24 tokens through 1M tokens, cold & cached).
  - `100%` needle-in-a-haystack recall at 16K / 128K / 512K / 1,048,576 tokens (10/50/90% depth).
  - Exact lossless speculative verification (0% distribution shift at both `T = 0` and `T > 0`).

---

## 4. The Pure-CUDA Persistent Dual-GPU Megakernel (`sm_86`, PTX 9.3)

### 4.1 Why Symmetric TP2 + Replicated HC Wins on 2× 3090 NVLink4
- **Proven faster than EP2:** `TheInfamousJrod` measured `TP2` beating `EP2` on `2× 3090 NVLink4` (`9.91` vs `10.07 ms/step`). With `256` cols/card per expert, both cards achieve **exact 50.00% / 50.00% work balance on every token regardless of routing skew** — zero straggler GPU, zero all-to-all dispatch metadata!
- **Replicated HC (`~170 MB/card` in INT8):** Eliminates **all 80 Hyper-Connection all-reduces**!
- **Replicated QSA Indexer (`~26 MB/card` in BF16):** Eliminates all 10 indexer broadcasts!
- **Total Cross-Card Traffic Per Decode Step:** ONLY **80 tiny all-reduces** (`o_proj` + `moe_down_proj`, `4 KB` at `M=1` / `32 KB` at `M=8`) + **1 tiny 512-byte top-64 `lm_head` merge**!

### 4.2 Single Persistent Megakernel Loop (`82 CTAs/card`, 0 Host Launches Per Step)
Both GPUs launch **one persistent grid of 82 CTAs (one per SM, `256` or `512` threads, `≤ 99 KB` SMEM, `0` spills)** per decode/verify/draft cycle:

```text
[Host/stdexec] submits batch descriptor + token IDs (pinned WC ring) & fires async PLE gather
  │
  ▼  (ONE persistent megakernel launch per GPU — zero host round trips inside the cycle!)
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ 1. Embed load (from pinned host RAM) → 4-lane HC broadcast                             │
│ 2. Layer 0..39 loop (unrolled/dispatched over 30 GDN + 10 QSA):                        │
│    ├─ (if layer == 1): Wait PLE gather → PLE key/val + signed-sqrt gate + dilated conv │
│    ├─ Fused HC Pre-Mix (group_RMSNorm → W_down/4 → SiLU → W_up → sig → lane_mean)     │
│    │   └─ if layer ∈ {19,23,27,31,35}: store sub_in (`mix`) to DFlash2 tap buffer      │
│    ├─ Sublayer A: GDN (conv1d + L2norm + Lazy-Replay FP32 recurrence + sig-norm)       │
│    │           OR QSA (QKV + RoPE + Indexer top-512 sort + TC Split-KV + sig-gate)     │
│    ├─ o_proj + INLINE NVLink4 One-Sided Tile-Push (`st.release.sys` + Sentinel word)   │
│    ├─ Wait peer tiles (local VRAM poll + 1.5µs-staggered spare-CTA HC L2 prefetch!)    │
│    ├─ Fused HC Inject + Next HC Pre-Mix (single pass over 4 lanes in SMEM/regs!)       │
│    ├─ Router GEMV + Deterministic Top-8 + Unique-Expert CSR Grouping (zero atomics!)   │
│    ├─ Warp-Persistent `cp.async` Unique-Expert MoE (W4A16 or FP8) + Fused Shared Exp   │
│    └─ moe_down_proj + INLINE NVLink4 One-Sided Tile-Push (`st.release.sys`)            │
│ 3. Final HC Inject + Final `hyper_connection_mixer` (no extra RMSNorm)                 │
│ 4. 3-Plane Bit-Split Screened Exact TP2 `lm_head` (~160–200 µs) + 512B NVLink merge    │
│ 5. Device-side Exact Verification & Sampling (greedy or exact rejection sampling)      │
│ 6. Zero-Snapshot Lazy-Replay GDN Commit (commit accepted tokens only, ~40 µs)          │
│ 7. Next Draft Proposal (Suffix Wide-64 skip OR DFlash2 block-8 OR Adaptive MTP k=1..6) │
└────────────────────────────────────────────────────────────────────────────────────────┘
  │
  ▼  Write accepted tokens + telemetry to pinned WC completion ring → wake host `stdexec`
```

### 4.3 Core `sm_86` Kernel Primitives (`device/prims/` & `device/qwen4_mega/`)

1. **Inline One-Sided NVLink4 Tile-Push (`NVLinkOneSided` Sentinel Protocol):**
   - Output dimension `H = 2,048` splits into **8 tiles of `256` cols** (`512 B/tile` at `M=1`, `4 KB/tile` at `M=8`).
   - Each tile's producer CTA writes its BF16 partial sum to **local buffer** AND via NVLink4 peer pointer to **peer's receive buffer** using 128-bit vectorized stores, followed by a single `st.release.sys.global.u32` monotonic generation sentinel into the peer's **local VRAM** flag array (zero separate barrier kernel, zero metadata exchange!).
   - Consumer CTAs poll **local VRAM** (`ld.acquire.sys` + `nanosleep.u32 64`) per tile — as soon as tile `t` arrives, consumer CTAs sum `local[t] + peer[t]` in FP32 and run the fused HC inject + norm immediately!
   - **L2 Warm-Up (`lulakien` round 5):** During the ~1.5 µs NVLink transit, 16 spare CTAs sleep `1,500 ns` (avoiding NVLink memory-controller contention!) and issue `prefetch.global.L2` on the next HC layer's weights.

2. **Unified Register-Dequant Tensor-Core Tile Pipeline (`device/prims/tile_decode.h`):**
   - All weights are **pre-permuted at bake time into exact `mma.sync.m16n8k16` A/B fragment order** (zero runtime bit-shuffling!).
   - **`cp.async.cg.shared.global.L2::cache_hint`** 16-byte transfers with `createpolicy.fractional`:
     - **`L2::evict_first`** on all single-use streaming weights (MoE experts, KV tiles, GDN recurrent state).
     - **`L2::evict_last`** on reused state (activations, 4-lane HC stream, router weights, NVLink mailboxes).
   - **Compile-time `WeightTile` decoders** producing packed `bf16x2` registers directly for `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`:
     - `NvFp4Tile` (Tier A experts): pure-ALU `lop3`/`prmt` E2M1 → BF16 + inline E4M3 group-16 scale multiply (`7` instructions/4 vals, zero LUT bank conflicts!).
     - `Fp8E4m3Tile` (Tier B experts & FP8 KV): 5-op PTX `prmt` + `and` + `shr` + `lop3` + scale (`254/254` bit-exact finite E4M3!).
     - `Int8PerChanTile` (dense projections & HC): 3-op `prmt`/mantissa-trick `int8 → bf16` + per-output-channel FP32 epilogue scale!
     - `Bf16Tile`: direct XOR-swizzled `ldmatrix.sync.aligned.m8n8.x4` (zero SMEM bank conflicts!).

3. **Warp-Persistent Unique-Expert MoE (`device/qwen4_mega/moe.h`):**
   - For `M = 1`: specialized low-latency warp-cooperative GEMV/MMA streaming the 8 active experts + 1 shared expert across all 82 SMs (`~92%` GDDR6X bandwidth!).
   - For `M = 2..64` (spec verify & Wide-64 & multi-stream): deterministic route-order CSR grouping (`moe_group_unique_det`) collects the `U` unique active experts (typically `U ≈ 40–50` for `M = 8` instead of `64`). Persistent warps claim `(expert, col_tile)` work units via a monotonic work counter, streaming each unique expert's weights **once** from GDDR6X with `cp.async` double-buffering (`seppia` PR #22 demonstrated **95–97% of peak HBM D2D bandwidth** with this exact pattern!).
   - Shared expert runs concurrently on dedicated warp/CTA slices and accumulates into the **exact same** output tiles before the inline NVLink4 push!
   - Optional **`moe-share` (`c ≥ 17, ρ = 0.90`)**: strictly disabled for `c ≤ 16` (100% untouched single/small-batch routing); at `c ≥ 17`, moves single-token orphan experts to already-active experts within `0.90×` router probability (`-12%` expert bandwidth, `+3–4%` throughput, `0.000` NLL delta).

4. **3-Plane Bit-Split Screened Exact TP2 `lm_head` (`device/qwen4_mega/lm_head.h`):**
   - Each card owns `124,160` rows of `lm_head` stored in 3 bit-planes (`hi4` upper nibble + `lo12` exact BF16 residual — **same 508 MB/card VRAM as plain BF16**, zero duplicate copy!).
   - **Fast Path (greedy or `top_k ≤ 64`, no grammar mask, no logprobs):**
     1. Screen all `124,160` rows using ONLY `hi4` (`124 MB/card` → **`~130–145 µs`** on 3090!), keeping every row whose upper bound `dot_hi4 + max_err >= local_64th_lower_bound` (typically `< 300` rows!).
     2. Exact BF16 rescore of `< 300` surviving rows (`< 10 µs`).
     3. Exchange ONLY `64` `(float logit, uint32_t token_id)` pairs (**`512 bytes`**!) over NVLink4 (`~1.5 µs`) and select the exact global top-k / argmax!
     - **Total exact 248K `lm_head` time: `~160–185 µs`** (vs `~600–750 µs` full BF16 + gather)!
   - **Constrained / Logprobs Path:** Full BF16 vocab-parallel `lm_head` (`~520 µs` across 2 cards) with **warp-broadcast 32-bit grammar bitmask** (1 scalar load per 32 tokens broadcast via `__shfl_sync`!).

5. **Zero-Snapshot Lazy-Replay GDN (`device/qwen4_mega/gdn.h`):**
   - Recurrent state (`16` V-heads/card × `128 × 128` × FP32 = `30 MiB/slot/card`) is NEVER snapshotted across `M` draft slots!
   - During verify (`M = 2..64`), state stays in registers/SMEM advancing across positions `0..M-1` while writing only tiny per-token `(k, v, decay, beta)` into a compact ring (`~280 KB/slot` across 30 layers!).
   - On verification completion with `a` accepted tokens (`1 ≤ a ≤ M`), commit only `0..a-1` from the replay ring in one batched pass (`~40–60 µs`), eliminating `~468 MiB` VRAM snapshots and `~0.45 ms/step` of HBM state writes!
   - Strict masking of padded/inactive rows so prefix-sharing & graph padding NEVER touch the shared null block (`vllm#70473` & `HyperQwen` PR #504 bugs structurally impossible!).

6. **SM86 Tensor-Core QSA + Persistent Deterministic Indexer (`device/qwen4_mega/qsa.h`):**
   - Persistent grid-stride indexer (`≤ 128` CTAs even at 1M context) scores 4-token compressed key blocks in FP32, keeps top-512 blocks, and runs an in-place warp-bitonic sort ascending by block ID (`~3 µs/layer`) so sparse attention summation order is **100% deterministic at every context length**.
   - Split-KV `mma.sync.m16n8k16` FlashDecoding over the `≤ 2,051` selected tokens (`~80–100 µs/layer` across 8 Q / 1 KV head/card), supporting both lossless BF16 KV and 5-op software E4M3 FP8 KV via a compile-time `KvCodec` concept, with fused Q sigmoid output gate.

7. **Blazing Prefill Engine (`device/qwen4_prefill/`):**
   - Separate throughput-oriented kernels tuned for `M = 64..8,192` tokens (saturating `~240–270 TFLOPS` with `Zagitta/gpu-unlock`):
     - **`128×128` single-accumulator `mma.sync.m16n8k16` GEMMs** (3-stage `cp.async`, `ldmatrix.x4`, BF16/W8A16/W4A16).
     - **2-Part Pipelined NVLink4 Overlap (`pov`):** chunks `≥ 1,024` split into 2 halves so half A's NVLink reduce-scatter hides 100% behind half B's compute.
     - **Optional D3 Alternating-Chunk Dual-GPU Prefill (`≥ 8K` cold prompts when VRAM permits):** inspired by `QEngine` — GPU0 and GPU1 alternate prompt chunks and hand over only the compact recurrent + KV state over NVLink4, eliminating TP2 all-reduces completely during cold prefill (**targeting `19K–25K+ tok/s`**!).
     - **Chunked Tensor-Core WY GDN Prefill** (chunk-32/64, **FP32 triangular solve**, `gdn_keyhead` 2 V-heads/CTA `cp.async` double-buffering) + **64-row FlashAttention-2 QSA prefill** (dense ≤ 2K, sparse GQA-8 > 2K) + **BF16 prefill residual** (`gufo` `+2.1%` win) + **last-2,048-token-only DFlash2 prompt injection**.

---

## 5. 3-Tier Adaptive Speculation, Grammar, & Prefix Cache

### 5.1 Adaptive Drafter Hierarchy (Zero Distribution Shift)
A lightweight per-request state machine selects the optimal drafter dynamically on every step:

1. **Tier 1 — `SuffixDrafter v5` + Solo Wide-64 (`T ∈ {8, 16, 32, 48, 64}`):**
   - Maintained in host/pinned memory at `~0.00 ms` GPU cost: **Raw token Suffix Automaton (SAM) + JSON-escaped shadow SAM + Unified-diff shadow SAM + Polynomial numeric progression detector** (`q4x v0.2.3` + `Strata #8149`).
   - When a high-confidence match of length `≥ 8` fires, **skip DFlash2/MTP completely** (lazily deferring DFlash2 ring updates!) and dispatch a Wide-16/32/48/64 verify pass directly → **`1,800–2,500+ tok/s` on code edits, refactoring, and tool JSON!**
2. **Tier 2 — `RadixArk/Qwen4-35B-A3B-Dflash2` (Solo `c = 1` Code / Math / Agent):**
   - Taps target **`mix` (`block_input`)** at layers `[19, 23, 27, 31, 35]`.
   - **BF16 5-layer body** (never quantized!) + **4-bit screened exact / FP8 draft `lm_head`** (full 248K vocab — no 64K truncation hurting non-English/reasoning!) + **SM86 TC Split-K block attention (`~39 µs`)** + fused 2-tap grouped conv + rank-256 conditional Markov walk.
   - Adaptive draft length `k ∈ [2, 7]` from EWMA acceptance (`HyperQwen spec-adapt-k`).
3. **Tier 3 — Native MTP (`blk.40`, 2026-12-07 Weights, Adaptive `k ∈ [1, 6]`):**
   - Automatically engaged for **prose / low-acceptance turns** AND **all multi-stream batches (`c ≥ 2`)** where every competitor proved MTP beats DFlash2!
   - **KV-only catch-up** for accepted tokens (`gufo`: skips unused attention/FFN work on catch-up positions).
4. **Grammar Jump-Forward + Draft Masking (Structured Output & Tool Calls):**
   - **0-cost mask-free fast path** when request has no JSON Schema / regex / Lark / forced tool grammar.
   - When grammar IS active:
     - **Jump-Forward:** if the grammar allows exactly 1 valid next token (e.g. JSON syntax boilerplate `{"name": "`, `", "arguments": {`), inject the forced token chain directly into the verify batch with **zero drafter calls**!
     - **Draft Masking:** apply the grammar bitset inside DFlash2/MTP candidate selection so drafters never propose grammar-illegal tokens.
   - **Token-ID Turn & Tool Parser (`src/chat/`):** parse `<think>` / `</think>` / `<tool_call>` / `</tool_call>` **strictly by special token IDs**, NEVER by scanning decoded UTF-8 strings — eliminating the old bug where mentioning `<think>` or `<tool_call>` in prose or code broke output!

### 5.2 Multi-Session Hybrid Prefix Cache (`src/prefix/` + `src/kv/`)
- **VRAM KV pool + Pinned Host-RAM 1 GiB/2 MiB LRU Slab (`stdexec` async DMA park/restore):**
  - Snapshots **all 4 Qwen4 session states atomically** at prompt & turn boundaries: (1) QSA KV blocks + compressed Indexer K blocks, (2) 30-layer GDN recurrent + conv1d states, (3) Layer-2 PLE conv1d + 2-token n-gram history ring, (4) compact FP16 DFlash2 `W=2048` KV ring (`~20 MiB`).
  - Delivers **`~0.05–0.15 s` warm TTFT** on 64K–1M coding-agent multi-turn chats!

---

## 6. Tight C++26 + `stdexec` Host Runtime & Exact Repo Surgery Map

### 6.1 Role of `stdexec` (`engine.exec`)
We **KEEP `stdexec`** (`foreign/exec/`) and lean into its strengths cleanly:
- **WHERE `stdexec` SHINES (Host Async Control Plane):**
  - HTTP/SSE request pipelines + cancellation tokens (`stopped` channel).
  - Parallel host-side work via `when_all`: tokenize + compute PLE hashes + fire async host-RAM PLE gather + update Suffix SAM simultaneously.
  - Async prefix-cache parking/restoration (`starts_on(io_pool)` DMA to/from pinned host slab without stalling active decode).
  - Dual-GPU host submission & completion synchronization (`when_all(gpu0_step_sender, gpu1_step_sender)`).
- **WHERE `stdexec` NEVER GOES:** Inside the GPU decode cycle. One persistent megakernel runs the entire step; `stdexec` submits the cycle and awaits the completion ring event.

### 6.2 Exact Disposition of All Existing Repo Components

| Disposition | Components | Action / Rationale |
|---|---|---|
| **KEEP AS-IS** *(clean, model-agnostic C++26 core)* | `src/core/`, `src/handle/`, `src/sha256/`, `src/json/`, `src/http/`, `src/store/`, `src/regex/`, `foreign/exec/` (`stdexec`!), `foreign/simdjson/`, `foreign/driver/`, `foreign/driver_double/`, `foreign/ptx/`, `unsafe/fail/`, `unsafe/file/`, `unsafe/file_write/`, `unsafe/process/`, `unsafe/sha256_block/`, `unsafe/thread_pool/`, `tests/testing/`, `tests/compile_fail/` | Battle-tested C++26 modules + tests already green on macOS & Linux. Zero Qwen3.8 coupling! |
| **UPGRADE FOR LINUX & QWEN4** | `unsafe/net/` *(add Linux `io_uring` backend alongside `epoll`/`kqueue`)*, `unsafe/hugepage/` *(add 1 GiB `MAP_HUGE_1GB` + `mbind(node=0)` + `mlockall`)*, `src/openai/` *(add `/v1/chat/completions` alongside `/v1/responses`, live streaming tool deltas)*, `src/tokenizer/` + `src/chat/` *(Qwen4 special tokens, `reasoning_effort: off\|low\|high\|xhigh`, **token-ID-only** turn/tool parser)*, `src/grammar/` *(add 0-cost mask-free fast path + Jump-Forward + Draft Masking)*, `src/kv/` + `src/prefix/` + `src/sched/` *(10 QSA + 30 GDN + 4-tok Indexer + PLE conv + DFlash2 ring + 1M context)*, `src/sampling/` *(exact device top-k/top-p + rejection sampling)*, `device/prims/` *(keep clean `numeric.h`, `mma.h`, `memory.h`, `sync.h`, `stage_ring.h`, `fragment.h`, `budget.h`; add `NvFp4Tile`, 5-op `E4M3`, `Int8PerChanTile`, `Sentinel` NVLink4 push)* | Clean, focused upgrades directly serving Qwen4-35B-A3B. |
| **HARD DELETE (~85K LOC of Qwen3.8 dead weight!)** | `device/decode/`, `device/prefill/`, `device/attn/`, `device/gemv/`, `device/deltanet/`, `device/ring/`, `device/soak/`, `device/ubench/`, `device/abi/` *(replace)*; `foreign/decode/`, `foreign/prefill/`, `foreign/attn/`, `foreign/gemv/`, `foreign/deltanet/`, `foreign/soak/`, `foreign/ubench/`, `foreign/schedule/`, `foreign/card_scheduler/`, `foreign/bake_data/`, `foreign/draft_vocabulary/`; `src/ref/`, `src/mma_model/`, `src/platform/` *(480-min clock lock!)*, `src/cards/`, `src/decode/`, `src/prefill/`, `src/bake/`, `src/device/`, `src/image/`, `src/pipeline/`, `src/vocabulary/`; `bench/ubench/`; legacy `ref`, `soak`, and `ubench` apps; and their corresponding `tests/` | Eliminates 100% of Qwen3.8-27B shapes, Step-1 608-barrier walk, 3-way `P` split, scalar DeltaNet prefill, 5-row FlashAttn, `mma_model` CPU emulator, 480-min clock brick wall, and 22-binary ubench bloat! |
| **BUILD NEW (Clean Qwen4-35B-A3B Core)** | `device/model.h` *(Qwen4-35B-A3B compile-time geometry)*, `device/qwen4_mega/` *(persistent TP2 NVLink4 megakernel)*, `device/qwen4_prefill/` *(128×128 MMA, WY GDN, FA2 QSA, `pov`/D3)*, `device/qwen4_draft/` *(DFlash2 + MTP)*, `foreign/qwen4_images/` *(`#embed` PTX images)*, `src/ple/` *(SplitMix64 hasher + 1 GiB hugepage async prefetcher)*, `src/bake/` *(Qwen4 NVFP4 + Official FP8 + INT8-dense MMA-repacker)*, `src/spec/` *(SuffixDrafter v5 + Adaptive DFlash2/MTP/Wide-64 controller)*, `src/engine/` *(dual-GPU `stdexec` coordinator)*, `linux/tune/` *(`gpu-unlock` setup, hugepages, ECC-clean OC + BAR0 telemetry validator)*, `bench/qwen4/` *(LMX / HumanEval+ / GSM8K / MMLU / 1M needle / `repeat_check` harness)* | Lean, purpose-built, GPU-validated at every milestone. |

### 6.3 Surgical `AGENTS.md` Updates
Keep all the great engineering discipline of `AGENTS.md` (C++26 named modules, `stdexec`, structural concepts, `std::variant`/`Result`/`Classified`, RAII, zero warnings, clang→PTX 9.3, zero-spill `ptxas`, no runtime shape args), and update ONLY the rules that belonged to Qwen3.8:
1. Retarget model law from Qwen3.8-27B FP8 to **`Qwen4-35B-A3B` (Tier A NVFP4/W4A16 + Tier B Official FP8)** with BF16 + 5-op E4M3 FP8 KV.
2. Replace "bit-exact CPU=prefill=decode" and "3-way `P` split" with **ML-lossless FP32 accumulation + hardware SFU `ex2.approx`/`rsqrt.approx` + FMA contraction + strict batch-1 deterministic repeatability**.
3. Remove the "unconstrained path forbidden" rule in favor of **0-cost mask-free fast path + grammar jump-forward when grammar is requested**.
4. Explicitly bless Linux kernel-space performance tooling (`Zagitta/gpu-unlock`, 1 GiB `hugetlbfs`, `io_uring`, NUMA pinning, BAR0 telemetry) inside `unsafe/` and `linux/tune/`.

---

## 7. Physics-Backed Step-Time Budget & 6-Milestone Bring-Up Plan

### 7.1 Per-Card Decode Step Latency Budget (2× RTX 3090 NVLink4 @ ~840 GB/s eff. stock / ~960 GB/s eff. OC)

| Phase (per card, TP2) | Bytes / Card (`M=1` W4) | Tier A `M=1` (Plain) | Tier A `M=8` (DFlash2 `k=7`) | Tier B FP8 `M=8` (DFlash2 `k=7`) |
|---|---:|---:|---:|---:|
| PLE 16-row async gather (1 GiB hugepage host RAM, overlapped w/ L0) | `4 KB` | `0.005 ms` | `0.01 ms` | `0.01 ms` |
| 40× Routed MoE (`8` experts @ `M=1` = `283 MB`; `~42` unique @ `M=8` = `1.49 GB`) | `283 MB` | `0.34 ms` | `1.65 ms` | `2.95 ms` |
| 40× Dense Body (`503M` GDN + `149M` QSA + `63M` Shared + `342M` HC + Router/PLE) | `1,120 MB` | `1.28 ms` | `1.32 ms` | `1.32 ms` |
| 30× GDN Lazy-Replay State + 10× QSA Split-KV (`2,051` toks) | `81 MB` | `0.12 ms` | `0.24 ms` | `0.24 ms` |
| 80× Inline NVLink4 One-Sided Tile-Push (overlapped w/ epilogue + staggered L2) | `320 KB` | `0.15 ms` | `0.20 ms` | `0.20 ms` |
| 3-Plane Screened Exact TP2 `lm_head` (`hi4` 124K rows) + `512 B` NVLink merge | `124 MB` | `0.16 ms` | `0.22 ms` | `0.22 ms` |
| DFlash2 5-layer BF16 pass + screened head + rank-256 selector (`M=8` only) | — | — | `0.48 ms` | `0.48 ms` |
| Lazy-Replay GDN commit + host completion ring | — | `0.03 ms` | `0.06 ms` | `0.06 ms` |
| **Total Step Time (Stock ~840 / OC ~960 GB/s eff.)** | **`~1.61 GB`** | **`~2.08 / 1.85 ms`** (`480–540 tok/s`) | **`~4.18 / 3.65 ms`** | **`~5.48 / 4.80 ms`** |
| **Effective Code Decode (@ `4.8` AL DFlash2)** | — | — | **`~1,150–1,315 tok/s`** | **`~875–1,000 tok/s`** |

*(Even with a conservative 15% real-world overhead margin on the live box, Tier A hits **~1,000–1,150+ tok/s on code**, beating both `QEngine`'s 608–659 on 2× 3090 AND `TheInfamousJrod`'s 692 on a water-cooled RTX 5090!)*

### 7.2 "Do Not Retry" Graveyard (Baked Permanently Into Our Spec)
Never waste a single hour re-testing what 6 teams already disproved on RTX 3090:
1. `DFlash2 tap = streams_mean` → **-28% to -50% regression**; ALWAYS tap `mix` (`block_input`)!
2. Quantizing DFlash2 5-layer body to INT8/NVFP4 → **-20% to -22% code acceptance drop**; keep body BF16!
3. `EP=2` on 2× 3090 NVLink4 → slower than `TP=2`!
4. HC sequence parallelism (`--enable-hc-sp`) → **-15% decode, -8% prefill**!
5. 4-bit dense projections (QSA/HC/shared) or RTN 4-bit GDN → destroys NLL (`+0.02` to `+0.50`)!
6. Expert pruning (`224/256`) → QA collapses `65/65 → 37/65`!
7. FP16 Chunked WY GDN triangular solve → `2%` RMS drift; solve in FP32!
8. Atomic split-K / atomic MoE align / unsorted QSA top-512 → breaks greedy repeatability > 2K!
9. Un-staggered L2 prefetch during NVLink all-reduce → starves the collective; stagger `~1.5 µs`!
10. Unmasked padded rows in GDN/PLE conv or DFlash2 null-block scatter > 2K → corrupts outputs!
11. Multi-row QSA prefill union → adjacent queries overlap too little on real prompts!
12. 64K truncated draft vocab → regresses reasoning & non-English; 4-bit exact screen over full 248K wins on both speed AND acceptance!

### 7.3 Phased 6-Milestone Bring-Up Roadmap

| Milestone | Scope | Concrete Exit Gate (No Moving On Until Green!) |
|---|---|---|
| **M0 — Clean Slate & Host Core** *(macOS arm64 first)* | Replace `PLAN.md` + update `AGENTS.md`/`PINS.md`; hard-delete ~85K LOC of Qwen3.8 dead weight; verify lean C++26 + `stdexec` core (`http`, `json`, `openai`, `grammar`, `tokenizer`, `driver`, `unsafe`) builds cleanly with `-Werror` + `asan-ubsan` + `lint`. Add Linux `io_uring` + 1 GiB `hugetlbfs` + `linux/tune/` scripts. | `0` warnings, `100%` host tests pass in `dev`/`asan-ubsan`/`lint` on macOS, repo shrinks from ~117K LOC to ~25K lean LOC. |
| **M1 — Qwen4 Geometry, PLE, & Dual-Tier Baker** *(macOS + Linux)* | Implement `device/model.h`, `src/ple/` (SplitMix64 hasher + 1 GiB hugepage async prefetcher), `src/bake/` (NVFP4-g16 + Official FP8 + per-channel INT8 dense + 3-plane `lm_head` into pre-permuted MMA-fragment binary image), and `device/prims/` (`NvFp4Tile`, 5-op `E4M3`, `Int8PerChanTile`, `Sentinel` NVLink4 push). | `0/256` PLE hash mismatches vs HF `modular_qwen4_exp.py`; `254/254` bit-exact E4M3 & `16/16` exact E2M1 unit tests; clean PTX 9.3 emission for every primitive; Qwen4 token-ID turn/tool parser tests pass. |
| **M2 — Core Persistent Dual-GPU Megakernel (`M = 1..8`)** *(Linux 2× 3090 bring-up!)* | All 40 layers + PLE + fused HC + lazy-replay GDN + QSA deterministic top-512 + warp-persistent `cp.async` unique-expert MoE + inline NVLink4 tile-push + 3-plane screened exact TP2 `lm_head` in ONE persistent kernel per GPU. | `ptxas --warn-on-spills --Werror` **`0` spills** on every kernel; **ΔNLL ≤ 0.008 (Tier A) / ≤ 0.004 (Tier B)** vs HF BF16 teacher; **`repeat_check` 100%** deterministic; **`≤ 2.2 ms` (`M=1` W4) / `≤ 4.4 ms` (`M=8` W4)** verified live on 2× 3090 NVLink4! |
| **M3 — High-Speed Prefill Engine (`10K–1M`)** | `128×128` single-acc MMA GEMMs (`gpu-unlock`), 2-part NVLink pipelined overlap (`pov`), Chunked WY GDN (FP32 solve), 64-row FlashAttn-2 dense & sparse QSA, BF16 prefill residual, optional D3 alternating-chunk long prefill, 5-op E4M3 FP8 KV option. | **`≥ 16–22K tok/s`** cold prefill (10K–64K w/ `gpu-unlock`); **100% (`3/3`) needle recall at 16K, 128K, 512K, and 1,048,576 tokens**! |
| **M4 — 3-Tier Speculation & Solo Wide-64 + Grammar Jump-Forward** | `SuffixDrafter v5` + Solo Wide-64 (`T ∈ {16,32,48,64}`) with lazy DFlash2 defer; `RadixArk` DFlash2 (`mix` tap, BF16 body, screened head, TC block attn, rank-256 Markov walk); Native MTP (`blk.40` adaptive `k=1..6`, KV-only catch-up); Grammar Jump-Forward + Draft Masking. | **`≥ 950–1,350+ tok/s` code (DFlash2)**, **`≥ 500–650 tok/s` prose (MTP)**, **`≥ 1,800–2,500+ tok/s` code edits (Wide-64)**; `0%` rejection-sampling distribution shift (`T=0` & `T>0`); grammar jump-forward verified on strict tool/JSON suites! |
| **M5 — Production Server, Hybrid Prefix Cache, Multi-Stream (`c = 1..64`), & World-Record Benchmark Ledger** | Continuous batching (`S = 8..64`), `stdexec`-orchestrated 1 GiB/2 MiB pinned host-RAM prefix cache (QSA + Indexer + GDN + PLE + DFlash2 rings), optional `moe-share` (`c ≥ 17, ρ = 0.90`), `/v1/responses` + `/v1/chat/completions` streaming tool deltas. | **Full benchmark crown:** `HumanEval+`, `GSM8K`, `MMLU-1140`, `SPEED-Bench`, `LMX R1/C1/C4`, 1M needle recall, 20-min multi-agent soak (`0` errors, `0` Xids), and reproducible benchmark report! |
