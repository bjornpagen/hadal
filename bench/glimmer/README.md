<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Muse Glimmer 1.5 30B — Independent Text-Only Port Evaluation (`2× RTX 3090`, TP2)

> **Scope & Status.** Production Hadal remains **Qwen4-35B-A3B only**. Nothing in `bench/glimmer/` or `tests/glimmer/` alters the production engine, claims production support for Glimmer, downloads weights, installs external inference stacks, or fabricates model evaluations. This directory provides:
> 1. A compile-time-verified TP2 memory and bandwidth accounting worksheet (`glimmer-bench worksheet`).
> 2. A matched, text-only evaluation runner (`glimmer-bench eval`) targeting two already-running local OpenAI-compatible servers (Hadal Qwen4 and `muse-inference` Glimmer 1.5) or offline recorded SSE transcripts.
> 3. Isolated offline unit tests with honest loopback test doubles (`tests/glimmer/`).

---

## 1. Primary Sources Verified

All architecture dimensions, tensor byte counts, quantization metadata formats, and runtime capability differences were verified directly against the official public metadata and source repositories (no weights downloaded):

| Artifact | Source | Verified facts |
|---|---|---|
| Base model card & config | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`README.md`, `GETTING_STARTED.md`, `config.json`) | 52 dense layers (`39` local SWA-2048 RoPE $\theta=500{,}000$ + `13` global NoPE at layers `3,7,...,51`), `hidden=6656`, `inter=19968` SwiGLU, `Q=32`, `KV=2` (GQA 16:1), `head_dim=128`, gated attention `self_attn.gate_proj [4096, 6656]`, `vocab=202,048` (`tie_word_embeddings=false`), `max_position_embeddings=1,048,576`, `final_logit_softcapping=20.0`, `output_multiplier=0.19611613513818404`, `qk_scale_factor=3.87`, optional 50L ViT-G/14 vision tower. |
| Official INT4 checkpoint metadata | [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (`packed_quant_config.json`, `qat_quantization_spec.json`, `model.safetensors.index.json`) | Asymmetric INT4 `fractional_q4` group-256 along `K` (`uint8` packed `[N, K/2]` + `float16` scale `[N, K/256]` + `float16` fractional offset `[N, K/256]`, **+3.125%** metadata). Exact tensor totals: LM `14,364,686,336 B` (shards 1–3) + Vision `1,655,198,720 B` (shard 4) = `16,019,885,056 B`. Global KV Q4 asymmetric group-32 along `head_dim`; local SWA-2048 KV BF16. |
| Official DFlash2 drafter metadata | [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) (`config.json`, `packed_quant_config.json`, `model.safetensors.index.json`) | 5 SWA-2048 layers, `Q=32`, `KV=8`, `head_dim=128`, `inter=19968`, `hidden=6656`, `block_size=16`, `dflash_n_draft=15`. Exact checkpoint total: `1,750,399,488 B` (`1,317,888,000 B` W4A16 g256 + `206,897,152 B` for two `[202048, 256]` BF16 codebooks + `225,614,336 B` convs/norms/selector). |
| Reference serving runtime | [`meta-models/muse-inference`](https://github.com/meta-models/muse-inference) (`models.yaml`, `default_config.toml`, `tokenizers/glimmer_1_5/chat_template.jinja`, `python/src/muse_inference/{glimmer.py,_glimmer_chat.py}`, `tests/test_glimmer_serving_profiles.py`) | `cuda-int4-text` targets `min_sm: 80` (RTX 3090 `sm_86` compatible; single-GPU, no TP2), `context: 1048560` (draft block needs 16 tokens beyond session context); `cuda-nvfp4-text` requires `SM120` Blackwell. `response_format` / `structured_outputs` refused with HTTP 400 `unsupported_parameter`. `reasoning_effort` supports `{low, medium, high, xhigh}` (default `xhigh`; rejects `off`/`none`). Tools use regex `atem` parser (`<atem:function_calls>`), not logit-masked grammar constraints. |

---

## 2. Reproducible Build & Invocation

Every lane uses its own CMake binary directory (never mutating shared `build/<preset>`):

```sh
# Configure & build (dev, asan-ubsan, lint, release)
cmake --preset dev -B build/lanes/neon/dev
cmake --build build/lanes/neon/dev --target glimmer-bench engine_test_glimmer

# Run deterministic offline test suite
ctest --test-dir build/lanes/neon/dev -R '^glimmer' --output-on-failure -V
```

### Memory Worksheet CLI

```sh
# Default text-only TP2 layout (embed=device-tp2, drafter=tp2, vision=excluded)
build/lanes/neon/dev/bench/glimmer/glimmer-bench worksheet \
  --out /tmp/glimmer_worksheet_tp2.json

# Placement & sensitivity variants
build/lanes/neon/dev/bench/glimmer/glimmer-bench worksheet --embed host-pinned
build/lanes/neon/dev/bench/glimmer/glimmer-bench worksheet --drafter replicated
build/lanes/neon/dev/bench/glimmer/glimmer-bench worksheet --drafter excluded
build/lanes/neon/dev/bench/glimmer/glimmer-bench worksheet --vision included
build/lanes/neon/dev/bench/glimmer/glimmer-bench worksheet \
  --driver-reserve-mib 512 --extra-scratch-mib 512
```

### Matched Text-Only Evaluation Runner CLI

Use against two **already-running local** servers (never external endpoints):

```sh
# 1. Hadal (Qwen4-35B-A3B, native ChatML template, strict JSON schema + strict tools)
build/lanes/neon/dev/bench/glimmer/glimmer-bench eval \
  --corpus bench/glimmer/corpus.json \
  --live --server 127.0.0.1:8080 \
  --backend hadal-qwen4 --model Qwen4-35B-A3B \
  --runtime hadal-dev-rtx3090x2 --effort low --trials 3 \
  --memory-file /path/to/measured_hadal_mem.json \
  --out /path/to/hadal_eval.json

# 2. muse-inference (Muse Glimmer 1.5 30B INT4, native ATEM Jinja template)
#    Start muse-inference with --prefix-cache-entries 0 for deterministic greedy ties.
build/lanes/neon/dev/bench/glimmer/glimmer-bench eval \
  --corpus bench/glimmer/corpus.json \
  --live --server 127.0.0.1:8081 \
  --backend muse-glimmer --model glimmer_1_5 \
  --runtime muse-inference-cuda-int4-text --effort low --trials 3 \
  --memory-file /path/to/measured_glimmer_mem.json \
  --out /path/to/glimmer_eval.json

# 3. Offline replay of recorded real runs (refuses test_fixture by default)
build/lanes/neon/dev/bench/glimmer/glimmer-bench eval \
  --corpus bench/glimmer/corpus.json \
  --replay /path/to/recorded_real_run.json \
  --out /path/to/replay_report.json

# 4. Isolated offline fixture verification (requires explicit --allow-fixtures)
build/lanes/neon/dev/bench/glimmer/glimmer-bench eval \
  --corpus bench/glimmer/corpus.json \
  --replay tests/glimmer/fixtures/glimmer_replay_fixture.json \
  --allow-fixtures
```

Optional `--memory-file` JSON schema (from external NVML / `nvidia-smi` / BAR0 sampling during a real GPU run):
```json
{
  "peak_vram_mib_rank0": 14820.0,
  "peak_vram_mib_rank1": 14812.0,
  "host_rss_mib": 6144.0,
  "source": "nvidia-smi-pmon-50ms"
}
```

---

## 3. Memory Accounting Worksheet (Exact Proofs & Tables)

Every constant and checkpoint reconciliation below is checked at compile time by `static_assert` in `bench/glimmer/memory.cc` and verified by `glimmer.memory_arithmetic`.

### 3.1 Packed-Only & Ring Reference Proofs (Per Rank, TP2)

1. **Global 1M KV (packed 4-bit codes only):**
   - `13` global NoPE layers × `2` (K, V) × `1` KV head/rank (`2 / TP2`) × `128` `head_dim` × `1,048,576` tokens × `0.5` bytes/elem
   - `= 1,744,830,464 B = 1,664 MiB = 1.625 GiB / rank` (exact; `8 × 1.625 GiB = 13.000 GiB`).
2. **Global 1M KV group-32 quantization metadata (`FP16` scale + `FP16` offset per 32 elements along `head_dim`, i.e., +25%):**
   - `13 × 2 × 1 × (128 / 32) × 4 B × 1,048,576`
   - `= 436,207,616 B = 416 MiB = 0.40625 GiB / rank` (exact).
   - Combined global Q4+g32 KV for 1 full-length sequence = `2,181,038,080 B = 2.03125 GiB / rank`.
3. **Local SWA-2048 BF16 rings:**
   - `39` local layers × `2` (K, V) × `1` KV head/rank (`2 / TP2`) × `128` `head_dim` × `2,048` ring slots × `2` bytes/elem
   - `= 40,894,464 B = 39.000 MiB / rank / sequence` (exact; `8 seqs = 312.0 MiB/rank`).
4. **DFlash2 drafter SWA-2048 BF16 rings:**
   - `5` layers × `2` (K, V) × `4` KV heads/rank (`8 / TP2`) × `128` × `2,048` × `2 B = 20.0 MiB / rank / sequence` (`40.0 MiB/seq` if replicated).

### 3.2 Fixed Per-Rank Footprint & Provenance Separation

TP2 divides every LM matrix evenly with zero group-256 padding (`6656 = 26×256`, `2048 = 8×256`, `9984 = 39×256`).

| Component | Default TP2 (bytes/rank) | Default TP2 (GiB/rank) | Host bytes | Provenance | Notes |
|---|---:|---:|---:|---|---|
| `lm_decoder_int4_packed_tp2` | 6,290,931,712 | 5.859 | 0 | `known` | 52 dense layers × 8 linears (incl. `gate_proj`), TP2 |
| `lm_decoder_g256_meta_tp2` | 196,591,616 | 0.183 | 0 | `known` | FP16 scale + FP16 offset per 256 weights (+3.125%) |
| `lm_head_int4_g256_tp2` | 346,714,368 | 0.323 | 0 | `known` | Vocab-parallel `[101024, 6656]` packed + g256 meta |
| `lm_embeddings_int4_g256` | 346,714,368 | 0.323 | 0 | `known` | `0` VRAM / `693,428,736 B` host under `--embed host-pinned` |
| `lm_norms_bf16_replicated` | 2,782,208 | 0.003 | 0 | `known` | 209 BF16 RMSNorm vectors replicated per rank |
| `dflash2_drafter_weights` | 988,006,912 | 0.920 | 0 | `known` | 5L W4A16 g256 + 2× `[202048,256]` codebooks (TP2) + replicated convs/norms (`225.6 MB`) |
| `vision_encoder_vit_g14` | 0 | 0.000 | 0 | `known` | Excluded text-only; `+1,655,198,720 B` (`1.542 GiB`) under `--vision included` |
| `scratch_activation_lower_bound` | 195,559,424 | 0.182 | 0 | `theoretical_lower_bound` | 2048-tok chunk activations + SwiGLU + page tables floor |
| `driver_context_reserve` | 377,487,360 | 0.352 | 0 | `requires_measurement` | Hadal `360 MiB` baseline placeholder; **must be measured on target 3090 driver** |
| `extra_runtime_scratch` | 0 | 0.000 | 0 | `requires_measurement` | Measured allocator/kernel workspace above lower bound (`--extra-scratch-mib`) |
| **Fixed subtotal (default TP2)** | **8,744,787,968** | **8.144** | **0** | **mixed** | Known `7.611 GiB` + LB `0.182 GiB` + Meas-input `0.352 GiB` |

Variant fixed per-rank totals (same `0.182 GiB` lower bound and `0.352 GiB` reserve placeholder):
- `--embed host-pinned`: `7.821 GiB/rank` VRAM (`+0.646 GiB` host-pinned RAM).
- `--drafter replicated`: `8.854 GiB/rank` VRAM (`+40 MiB/seq` drafter SWA KV).
- `--drafter excluded`: `7.224 GiB/rank` VRAM (`0` drafter SWA KV).
- `--vision included`: `9.686 GiB/rank` VRAM (`+1.542 GiB/rank` replicated ViT-G/14).

### 3.3 Context & Concurrency Fit Grid (Default Text-Only TP2, 2 MiB VMM-Aligned)

Measured directly from `glimmer-bench worksheet` (24.000 GiB = `25,769,803,776 B` per RTX 3090):

| Seqs | Context | Global KV Packed | Global KV g32 Meta | Local SWA-2048 | Drafter SWA-2048 | Aligned Rank Total | Headroom | Fits 24 GiB? |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 2,048 | 0.003 GiB | 0.001 GiB | 39.0 MiB | 20.0 MiB | 8.209 GiB | 15.791 GiB | yes |
| 1 | 8,192 | 0.013 GiB | 0.003 GiB | 39.0 MiB | 20.0 MiB | 8.221 GiB | 15.779 GiB | yes |
| 1 | 32,768 | 0.051 GiB | 0.013 GiB | 39.0 MiB | 20.0 MiB | 8.268 GiB | 15.732 GiB | yes |
| 1 | 131,072 | 0.203 GiB | 0.051 GiB | 39.0 MiB | 20.0 MiB | 8.457 GiB | 15.543 GiB | yes |
| 1 | 262,144 | 0.406 GiB | 0.102 GiB | 39.0 MiB | 20.0 MiB | 8.711 GiB | 15.289 GiB | yes |
| 1 | 524,288 | 0.812 GiB | 0.203 GiB | 39.0 MiB | 20.0 MiB | 9.219 GiB | 14.781 GiB | yes |
| 1 | 1,048,576 | **1.625 GiB** | **0.406 GiB** | **39.0 MiB** | 20.0 MiB | **10.234 GiB** | **13.766 GiB** | **yes** |
| 2 | 131,072 | 0.406 GiB | 0.102 GiB | 78.0 MiB | 40.0 MiB | 8.768 GiB | 15.232 GiB | yes |
| 2 | 524,288 | 1.625 GiB | 0.406 GiB | 78.0 MiB | 40.0 MiB | 10.291 GiB | 13.709 GiB | yes |
| 2 | 1,048,576 | 3.250 GiB | 0.812 GiB | 78.0 MiB | 40.0 MiB | 12.322 GiB | 11.678 GiB | yes |
| 4 | 131,072 | 0.812 GiB | 0.203 GiB | 156.0 MiB | 80.0 MiB | 9.391 GiB | 14.609 GiB | yes |
| 4 | 524,288 | 3.250 GiB | 0.812 GiB | 156.0 MiB | 80.0 MiB | 12.438 GiB | 11.562 GiB | yes |
| 4 | 1,048,576 | 6.500 GiB | 1.625 GiB | 156.0 MiB | 80.0 MiB | 16.500 GiB | 7.500 GiB | yes |
| 8 | 131,072 | 1.625 GiB | 0.406 GiB | 312.0 MiB | 160.0 MiB | 10.637 GiB | 13.363 GiB | yes |
| 8 | 524,288 | 6.500 GiB | 1.625 GiB | 312.0 MiB | 160.0 MiB | 16.730 GiB | 7.270 GiB | yes |
| 8 | 1,048,576 | 13.000 GiB | 3.250 GiB | 312.0 MiB | 160.0 MiB | **24.855 GiB** | **0.000 GiB** | **NO** |

### 3.4 Architectural Trade-Off vs Production Qwen4-35B-A3B (Tier A Reference)

| Metric (per RTX 3090 rank, TP2) | Hadal Qwen4-35B-A3B Tier A (`engine.model`) | Muse Glimmer 1.5 30B INT4 (text-only worksheet) |
|---|---|---|
| Active parameters per decode step | ~3B (sparse MoE) | **~30B (dense 52L)** |
| Decode weight read / step / rank | Sparse MoE (small active set) | **6.367 GiB** (`6,837,019,904 B`) |
| Theoretical decode BW ceiling @ 936.2 GB/s | High (MoE active-weight bound) | **7.30 ms/step (`136.9 steps/s` hard ceiling before attention/NVLink/drafter)** |
| Fixed VRAM / rank | `11.424 GiB` (`12,266,242,048 B`) | `8.144 GiB` (at lower-bound scratch + 360 MiB reserve) |
| Full 1M-context KV / rank / seq | `10.625 GiB` (`11,408,506,880 B`, lossless BF16) | **`2.089 GiB`** (`2.031 GiB` global Q4+g32 + `59 MiB` local+drafter SWA) |
| Max concurrent 1M seqs in 2× 24 GiB | **1** (`12.576 GiB` free for KV) | **~6–7** (`15.856 GiB` free before extra measured scratch) |

**Economic implication:** A dense 30B port cannot beat sparse 3B-active Qwen4 on raw single-stream token/s at short context unless DFlash2 acceptance rate × token brevity (Meta's model card reports ~3× shorter reasoning traces on AA benchmarks) compensates for the `7.30 ms/step` dense weight floor. Where Glimmer 1.5 structurally wins on 2× 3090s is **multi-sequence 128K–1M KV capacity (~5× smaller KV per sequence)** — making empirical GPU task-throughput and quality measurements mandatory before funding a custom CUDA/PTX port.

---

## 4. Matched Text-Only Evaluation Corpus & Capability Matrix

Frozen corpus: `bench/glimmer/corpus.json` (`corpus_id: "glimmer-eval-v1"`, SHA-256 `b88b18f032f43fb54d5138fbfded8d4823103a65eb90d2d7b7869fc624b23179`).

| Task ID | Kind | Deterministic Verifier | Hadal Qwen4 Mode | `muse-inference` Glimmer Mode |
|---|---|---|---|---|
| `plain_arith` | `plain_text` | Exact match `ANSWER: 1270` | `prompt_only` | `prompt_only` |
| `code_ring_refactor` | `code_static` | Single ```` ```cpp ```` fence, balanced delimiters/strings/comments, required & forbidden tokens (**no code execution**) | `prompt_only` | `prompt_only` |
| `structured_native` | `structured_native` | Order-independent strict JSON DOM equality (`response_format: json_schema, strict: true`) | `native_constraint` | `unsupported` (HTTP 400 `unsupported_parameter`) |
| `structured_prompt_only` | `structured_prompt_only` | Order-independent strict JSON DOM equality (schema in prompt only) | `prompt_only` | `prompt_only` |
| `multiturn_state` | `multi_turn` | 5-message state update; exact `STATE: alpha=17 beta=43 gamma=60 mode=strict` | `prompt_only` | `prompt_only` |
| `repeated_tools` | `repeated_tool_calls` | `finish_reason=tool_calls`, 2 calls to `lookup_metric`, distinct non-empty `call_id`s, valid strict JSON args | `native_constraint` | `prompt_only` (ATEM regex parser) |
| `long_context_needle` | `long_context_retrieval` | Deterministic SplitMix64 haystack (64 blocks default; override with `--long-context-blocks` up to 1M tokens) -> exact needle `GLIMMER-NEEDLE-7C4E91A2` | `prompt_only` | `prompt_only` |

### Scoring & Anti-Inflation Rules
- **Failures remain in the denominator:** `success_rate = trials_passed / trials_total`, where `trials_total` includes `failed_verification`, `incomplete`, `unsupported`, `timeout`, `missing_telemetry`, and `error`.
- **Never infer tokens from chunks:** SSE `chunk_count` is logged separately from server-reported `usage`. Missing or inconsistent (`prompt + completion != total`) `usage` fails closed as `missing_telemetry`.
- **Native templates & honest reasoning-effort validation:** Hadal uses `qwen4-chatml` (`off|low|high|xhigh`, `max_completion_tokens`, `seed`, `strict: true` tools); Glimmer uses `glimmer-1.5-atem-jinja` (`low|medium|high|xhigh`, `max_tokens`). Unsupported `reasoning_effort` fails closed before sending network traffic.
- **Fixture isolation:** `tests/glimmer/fixtures/glimmer_replay_fixture.json` carries `"measurement_class": "test_fixture"` and is refused by `glimmer-bench eval --replay` unless `--allow-fixtures` is explicitly supplied.

---

## 5. Actual Verification Results (macOS arm64 — CPU Only)

Executed on **macOS arm64** (LLVM Clang 23.1.6, libc++, CMake 4.5.1, Ninja 1.13.2; **no NVIDIA GPU or CUDA toolkit on this host**):

- **Presets built & checked:** `build/lanes/neon/dev`, `build/lanes/neon/asan-ubsan`, `build/lanes/neon/lint`, `build/lanes/neon/release` — zero warnings, zero clang-tidy findings, all 4 `glimmer.*` test suites passing:
  - `glimmer.memory_arithmetic`: exact `1.625 GiB` / `416 MiB` / `39 MiB` / `20 MiB` proofs, drafter TP2 weight conservation, vision/host-embed deltas, 24 GiB fit boundaries (`1×1M` fits, `8×1M` overflows), monotonicity across 32 randomized reserves, JSON serialization check.
  - `glimmer.live_exact_success_and_chunks`: loopback `http::Server` honest double executing all 7 corpus tasks (`7/7` pass), proving `chunk_count=7` vs `completion_tokens=2` (no chunk-to-token inference), order-independent JSON validation, and static rejection of unbalanced C++ without code execution.
  - `glimmer.live_failures_incomplete_unsupported_timeout_telemetry`: loopback double verifying `UnsupportedConfig` (`reasoning_effort=off` on Glimmer), HTTP 400 `unsupported_parameter` vs prompt-only pass (`50%` success rate), truncated tool JSON, duplicate `call_id`, `finish_reason=length`, missing `[DONE]`, missing/inconsistent `usage`, stalled-stream timeout (`150 ms`), and `/v1/models` `MixedMetadata` mismatch.
  - `glimmer.offline_replay_and_metadata_guards`: verifies `RequireRealRun` refuses `test_fixture`, `AllowFixtures` replays `3/6` (`50.0%`) with optional `measured_memory` preserved, and rejects malformed JSON, wrong `corpus_sha256`, mixed per-trial `model_id`, and mismatched `request_digest`.
- **CLI checks executed:** `glimmer-bench worksheet` (default, `--embed host-pinned`, `--drafter replicated`, `--drafter excluded`, `--vision included`) and `glimmer-bench eval --replay tests/glimmer/fixtures/glimmer_replay_fixture.json` (confirmed exit `1` without `--allow-fixtures`, exit `0` with `--allow-fixtures`).

---

## 6. Unverified GPU Work & Inputs Required Before Funding a Port

**No real model inference has been run on GPUs in this evaluation.** Before deciding whether to fund a native Hadal TP2 CUDA/PTX port of Muse Glimmer 1.5 30B, the following real measurements must be collected on the target **dual NVLinked RTX 3090 (`sm_86`) Linux host**:

1. **Measured CUDA context reserve & allocator overhead (`--driver-reserve-mib`, `--extra-scratch-mib`):** Measure true post-init `cuMemGetInfo` / NVML VRAM on the target Linux driver with `muse-inference` (`cuda-int4-text`, 1× 3090) and Hadal (`2× 3090`), replacing the `360 MiB` reserve baseline and `0 B` extra scratch assumption.
2. **Real live `glimmer-bench eval --live` runs (minimum 3–5 trials per task, matched `reasoning_effort=low` and `high`, `temperature=0.0`):**
   - Hadal Qwen4-35B-A3B (`2× 3090` TP2) vs `muse-inference` Glimmer 1.5 30B (`1× 3090`, `--prefix-cache-entries 0`), plus scaled long-context sweeps via `--long-context-blocks` at `8K`, `32K`, `128K`, `256K`, `512K`, and `1M` tokens.
   - Record real `success_rate`, `successful_tasks_per_second`, TTFT p50/p95, wall latency p50/p95, actual server-reported `completion_tokens` / `reasoning_tokens` (testing whether Glimmer's token-brevity advantage offsets dense 30B weight reads), and peak VRAM via `--memory-file`.
3. **Empirical DFlash2 acceptance rate & draft-block overhead on `sm_86`:** Measure accepted tokens per verify step (`alpha`) on coding, multi-turn, and 128K+ retrieval tasks — a dense 30B TP2 port with `7.30 ms/step` floor needs sustained `alpha` well above 2–3× (or multi-stream 1M concurrency demand) to justify engineering cost over Qwen4-35B-A3B.
4. **Structured-output & tool-call failure rate under prompt-only vs native constraints:** Measure whether Glimmer's lack of native `response_format` and ATEM regex tool parsing causes unacceptable JSON/tool failures in real workloads, or whether a Hadal port's native grammar matcher (`engine.grammar`) would materially raise task completion rates.
5. **Global Q4 KV accuracy at 128K–1M tokens:** Verify needle retrieval and multi-turn degradation under group-32 asymmetric INT4 KV vs Qwen4's lossless BF16 KV at real 128K–1M contexts.
6. **Gated-attention & `fractional_q4` g256 kernel feasibility on `sm_86`:** Confirm W4A16 g256 dequant + `self_attn.gate_proj` + `qk_scale_factor` + `final_logit_softcapping` kernel throughput and NVLink4 all-reduce overhead across 52 dense layers (104 all-reduces per step vs Qwen4's layer count).
