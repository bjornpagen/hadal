<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Compare Qwen4 and Muse Glimmer on one host

Run **Hadal Qwen4-35B-A3B on both 3090s**, stop it, then run **Muse Glimmer 1.5 30B INT4 on one 3090**. The two runs measure the deployed software stacks on the same machine. The TP2 Glimmer worksheet below estimates a potential port. No Glimmer kernel runs inside Hadal, and no live GPU results are included here.

The seven synthetic tasks test plumbing and a small set of verifiable behaviors. They cannot establish model quality on a real workload. Use held-out, representative tasks and enough independent samples to estimate tail latency before making a port decision.

## 1. Model and runtime assumptions

Check these against the exact checkpoint and runtime revisions selected for the experiment.

| Artifact | Source | Inputs to this evaluation |
|---|---|---|
| Base model card & config | [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (`README.md`, `GETTING_STARTED.md`, `config.json`) | 52 dense layers (`39` local SWA-2048 RoPE $\theta=500{,}000$ + `13` global NoPE at layers `3,7,...,51`), `hidden=6656`, `inter=19968` SwiGLU, `Q=32`, `KV=2` (GQA 16:1), `head_dim=128`, gated attention `self_attn.gate_proj [4096, 6656]`, `vocab=202,048` (`tie_word_embeddings=false`), `max_position_embeddings=1,048,576`, `final_logit_softcapping=20.0`, `output_multiplier=0.19611613513818404`, `qk_scale_factor=3.87`, optional 50L ViT-G/14 vision tower. |
| Official INT4 checkpoint metadata | [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) (`packed_quant_config.json`, `qat_quantization_spec.json`, `model.safetensors.index.json`) | Asymmetric INT4 `fractional_q4` group-256 along `K` (`uint8` packed `[N, K/2]` + `float16` scale `[N, K/256]` + `float16` fractional offset `[N, K/256]`, **+3.125%** metadata). Exact tensor totals: LM `14,364,686,336 B` (shards 1–3) + Vision `1,655,198,720 B` (shard 4) = `16,019,885,056 B`. Global KV Q4 asymmetric group-32 along `head_dim`; local SWA-2048 KV BF16. |
| Official DFlash2 drafter metadata | [`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) (`config.json`, `packed_quant_config.json`, `model.safetensors.index.json`) | 5 SWA-2048 layers, `Q=32`, `KV=8`, `head_dim=128`, `inter=19968`, `hidden=6656`, `block_size=16`, `dflash_n_draft=15`. Exact checkpoint total: `1,750,399,488 B` (`1,317,888,000 B` W4A16 g256 + `206,897,152 B` for two `[202048, 256]` BF16 codebooks + `225,614,336 B` convs/norms/selector). |
| Reference serving runtime | [`meta-models/muse-inference`](https://github.com/meta-models/muse-inference) (`models.yaml`, `default_config.toml`, `tokenizers/glimmer_1_5/chat_template.jinja`, `python/src/muse_inference/{glimmer.py,_glimmer_chat.py}`, `tests/test_glimmer_serving_profiles.py`) | `cuda-int4-text` targets `min_sm: 80` (RTX 3090 `sm_86` compatible; single-GPU, no TP2), `context: 1048560` (draft block needs 16 tokens beyond session context); `cuda-nvfp4-text` requires `SM120` Blackwell. `response_format` / `structured_outputs` refused with HTTP 400 `unsupported_parameter`. `reasoning_effort` supports `{low, medium, high, xhigh}` (default `xhigh`; rejects `off`/`none`). Tools use regex `atem` parser (`<atem:function_calls>`), not logit-masked grammar constraints. |

---

## 2. Reproducible runs

From the repository root, build the benchmark and run the offline checks.

```sh
cmake --preset dev -B build/lanes/glimmerprep/dev
cmake --build build/lanes/glimmerprep/dev --target glimmer-bench engine_test_glimmer
ctest --test-dir build/lanes/glimmerprep/dev -R '^glimmer' --output-on-failure
bench=build/lanes/glimmerprep/dev/bench/glimmer/glimmer-bench
"$bench" worksheet
"$bench" worksheet --embed host-pinned --drafter replicated --vision included
"$bench" worksheet --driver-reserve-mib 512 --extra-scratch-mib 512
"$bench" eval --corpus bench/glimmer/corpus.json \
  --replay tests/glimmer/fixtures/glimmer_replay_fixture.json --allow-fixtures
```

### Sequential live measurement

Prepare a release build and the [QW4I bundle](../../README.md#bake-the-weights). Prepare the separate Muse runtime with its INT4 text checkpoint. Record the exact model digests, runtime revisions, driver, clocks, GPU UUIDs, template revisions, context sizes, prefix caching and drafter settings. Keep those machine conditions stable. Use one isolated client and no competing GPU jobs. Restart each backend for the first pass of a new comparison. The first pass includes initial prompt processing. Later passes can benefit from warm caches. Keep the two groups separate.

Set `HADAL_RUNTIME` and `MUSE_RUNTIME` to identify the versions and checkpoint digests used. Set `MUSE_MODEL` to the ID advertised for the loaded Glimmer checkpoint by Muse. The runner probes `/v1/models` on loopback and checks streamed model IDs. It cannot independently attest the loaded weights or host hardware.

```sh
cmake --preset release
cmake --build --preset release --target glimmer-bench hadal-server
bench=build/release/bench/glimmer/glimmer-bench
corpus=bench/glimmer/corpus.json
run=$(mktemp -d)
machine="$(hostname)-$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)"
printf 'Recordings in %s\n' "$run"
```

Use this Bash wrapper for each live command. It records the raw per-process rows, Unix millisecond poll times, and the SHA-256 of the completed live recording. Each invocation requires a fresh destination. Keep the server running until sampling ends.

```bash
record_run() (
  set -euo pipefail
  set -C
  label=$1
  shift
  recording="$run/$label.json"
  test ! -e "$recording"
  exec 3>"$run/$label.csv"
  sample_gpu() {
    printf 'poll,%s\n' "$(date +%s%3N)" >&3
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_gpu_memory \
      --format=csv,noheader,nounits >&3
  }
  sample_gpu
  (while [[ ! -e "$recording" ]]; do sleep 0.1; sample_gpu; done) &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  "$@" --out "$recording"
  wait "$sampler"
  trap - EXIT
  sample_gpu
  sha256sum "$recording" | awk '{print "recording_sha256," $1}' >&3
)
```

1. [Start Hadal](../../README.md#serve-on-linux) on both cards. Leave Muse stopped. Use the host PID of the serving process and full GPU UUIDs in Hadal rank order. Check the rank mapping against the server device assignment. `nvidia-smi` display order can differ.

```bash
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
read -r -p 'Hadal PID, rank 0 UUID, rank 1 UUID (space separated)> ' hadal_pid rank0 rank1
record_run hadal "$bench" eval --corpus "$corpus" --live --server 127.0.0.1:8080 \
  --backend hadal-qwen4 --model Qwen4-35B-A3B --machine "$machine" \
  --runtime "${HADAL_RUNTIME:?provide the Hadal revision and bundle identity}" \
  --effort low --max-tokens 1024 --trials 3 --timeout-ms 120000
python3 bench/glimmer/memory.py "$run" hadal --pid "$hadal_pid" --gpu "$rank0" "$rank1"
```

2. Stop Hadal and verify both GPUs have released its allocations. Start the independent Muse `cuda-int4-text` server on the card identified by `$rank0` and loopback port 8081. Keep the second card idle. Record the actual prefix-cache policy. Use the same client shell and the PID that owns the GPU allocation.

```bash
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
read -r -p 'Muse GPU worker PID> ' muse_pid
record_run muse "$bench" eval --corpus "$corpus" --live --server 127.0.0.1:8081 \
  --backend muse-glimmer --model "${MUSE_MODEL:?provide the serving model ID}" --machine "$machine" \
  --runtime "${MUSE_RUNTIME:?provide the Muse revision and checkpoint identity}" \
  --effort low --max-tokens 1024 --trials 3 --timeout-ms 120000
python3 bench/glimmer/memory.py "$run" muse --pid "$muse_pid" --gpu "$rank0"
```

3. Both recordings now stand alone. Each contains raw event payloads, including reasoning and generated text, so handle them like model outputs. To verify an individual run, use `eval --replay`. To recompute both scores and inspect the matched subset, use the following commands.

```sh
"$bench" eval --corpus "$corpus" --replay "$run/hadal.json"
"$bench" eval --corpus "$corpus" --replay "$run/muse.json"
"$bench" compare --corpus "$corpus" --hadal "$run/hadal.json" --muse "$run/muse.json" \
  --out "$run/comparison.json"
```

The comparison checks corpus bytes, every request digest, task order, trial count, machine label, reasoning setting, output cap, block count and timeout. It replays the streams and HTTP outcomes instead of trusting stored scores. Fixture reports and re-exported replay summaries cannot enter a comparison. Separate recordings must each fit the 64 MiB replay document limit. Output installation refuses existing paths.

### Peak memory

The [offline converter](memory.py) uses only the Python 3 standard library. It requires one isolated compute PID, exactly one positive integer MiB reading per participating GPU in every poll and a matching live recording. Other compute processes, missing ranks, ambiguous values and reused outputs are refused. Preserve the raw files. The report binds the recording and identifies the CSV by SHA-256.

Each poll sleeps 100 ms between queries plus process and driver overhead. The report includes the largest observed interval. Sampling can perturb timing and miss short peaks. Peaks cover only the selected process. Host RSS is unmeasured. For multiple workers use a separately validated sampler.

```sh
"$bench" compare --corpus "$corpus" --hadal "$run/hadal.json" --muse "$run/muse.json" \
  --hadal-memory "$run/hadal-memory.json" --muse-memory "$run/muse-memory.json" \
  --out "$run/comparison-with-memory.json"
```

Without the two peak files, memory is reported as `null` and hardware qualification remains incomplete. The worksheet never supplies measured peaks.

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

Calculated by `glimmer-bench worksheet` (24.000 GiB = `25,769,803,776 B` per RTX 3090):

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

The dense weight bandwidth bound is per verification step. Accepted draft lengths, attention, interconnect traffic and answer lengths all affect delivered throughput. The smaller modeled KV cache suggests a possible benefit at long context. Both hypotheses require measurements.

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
| `long_context_needle` | `long_context_retrieval` | Deterministic SplitMix64 haystack (64 blocks default; use identical `--long-context-blocks` values on both servers and inspect their reported prompt lengths) -> exact needle `GLIMMER-NEEDLE-7C4E91A2` | `prompt_only` | `prompt_only` |

### Scoring

- `all` counts every trial, including native schema refusals, malformed tools, missing telemetry, truncations, timeouts and transport errors. `shared_prompt` counts the five tasks using prompt-only behavior on both backends. It excludes native schema and repeated tool calls. `by_task` exposes each capability separately.
- `passed_per_second` divides verified successes by the sum of client trial wall times including failures. Timing starts before HTTP request construction and ends after output verification. It excludes the model probe, corpus expansion and reporting. No retries occur. The HTTP client enforces an idle timeout. The benchmark also checks the total deadline on events and completion, charging actual elapsed time even if an idle wait overshoots.
- The comparison reports p95 wall time and time to first visible payload for **successful** trials only. The first payload can be reasoning, content, a tool name or arguments. Empty role deltas do not count. No success yields null p95. Individual reports retain the server's prompt, completion, cache and reasoning usage when available. Chunks are never treated as tokens.
- Both runtimes use their native templates with temperature zero. Hadal sends `seed: 0` and `max_completion_tokens`. Muse sends `max_tokens`, with no seed. Default effort is `low` on both. Repeat at `high` as a separate pair. Equal output caps apply to each backend's own tokenization and can constrain reasoning differently. Compare useful work per second alongside quality and p95 latency.
- The frozen corpus uses short smoke-test limits. Use an explicit common `--max-tokens` for reasoning runs. To scale retrieval, apply the same block override on both runs and report the actual prompt lengths. A block is a deterministic line of text. Token counts vary with model and template.

## 5. Offline coverage

The local suite checks worksheet arithmetic, generated Hadal request decoding, simulated streaming and transport errors, replay integrity, deterministic prompt construction, matched scoring and memory binding. The loopback servers are test doubles. Their timings and scores carry no information about either GPU runtime.

## 6. Before proposing a port

Measure both runtimes on the target Linux machine. Attach the exact hardware and software metadata, raw recordings and measured memory. Repeat at increasing retrieval depths within the smaller effective context limit, reserving output and any draft slots. Report the actual token counts for each model. Include a held-out workload with real coding tasks, multi-turn state, repeated tools and schema constraints.

Compare task success, completed work per second and p95 latency against the target workload's budgets. Investigate draft acceptance and verification overhead, weight bandwidth, KV quantization accuracy, driver and allocator reserve, and how capacity changes with concurrency. A single-GPU Muse result cannot establish TP2 kernel feasibility, collective overhead or accuracy under a custom implementation. A native port needs a separate decision.
