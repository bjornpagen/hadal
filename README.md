<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Hadal

Hadal runs **Qwen4-35B-A3B** on two AMD EPYC 7V13 processors, 512 GiB of DDR4 and two 24 GiB RTX 3090s. One C++26 process serves up to eight sequences, splitting each layer across both GPUs and exchanging partial results over NVLink.

[Build and plan](#build-and-plan) · [Bake the weights](#bake-the-weights) · [Serve on Linux](#serve-on-linux) · [Follow a request](#follow-a-request) · [Measure performance](#measure-performance)

## Build and plan

Install [upstream LLVM Clang 23.1+](PINS.md) with matching libc++ modules, clang-scan-deps and lld, plus CMake 4.5+ and Ninja 1.13+. Linux builds also require `ptxas` on `PATH`. Run from the repository root. CMake fetches pinned dependencies.

```sh
cmake --preset release
cmake --build --preset release --target hadal hadal-server hadal-bake hadal-tune hadal-bench hadal-score glimmer-bench
./build/release/apps/hadal-tune/hadal-tune budget
./build/release/apps/hadal-bake/hadal-bake plan --tier a --dense int8 --kv bf16 --ple fp8
```

Planning needs neither weights nor a GPU. Clang emits PTX 9.3 for Ampere `sm_86` without CUDA headers. On **macOS arm64** you can also bake and inspect images. Server startup stops at `DriverUnavailable` after bundle validation. On **Linux x86-64** the build targets Zen 3 and runs the [`ptxas` register, shared memory and spill checks](cmake/ptx_gate.cmake).

For development, use the `dev` [preset](CMakePresets.json) for device checks and trap-mode host UBSan, `asan-ubsan` for host sanitizers, `lint` for clang-tidy or `profile` for phase timing. [AGENTS.md](AGENTS.md) defines the C++26 dialect.

### Check every PTX image before reserving GPUs

On Linux x86-64, use an NVIDIA assembler that accepts the emitted ISA. Assembly needs no CUDA device or weights. In a clean build directory for each preset, run the following from the repository root.

```sh
set -e
ptxas --version
for preset in dev release profile; do
  cmake --preset "$preset"
  cmake --build --preset "$preset" --target engine_ptx_all
done
```

Keep the revision, tool versions and each `build/<preset>/ptx/` directory together. The [gate](cmake/ptx_gate.cmake) checks launch bounds against the embedded budget, then requires an ELF image and a register, shared-memory and zero-spill report for each kernel. Layout-only images have no kernel entries. A Linux success publishes `.ptxas.cubin`, `.ptxas.cubin.log` and `.gate.stamp` together. Inspect failed diagnostics before rerunning. A macOS stamp covers static checks only. The CUDA driver still JIT-compiles the embedded PTX at runtime.

## Bake the weights

The [server](src/engine/image.cc) requires **Tier A** with NVFP4 routed experts (W4A16, groups of 16), per-channel INT8 dense projections, BF16 keys and values, an FP8 E4M3 host embedding table (PLE) and DFlash2. MTP weights stay on disk. The baker and inspector also support offline profiles with Tier B FP8 experts, BF16 dense projections or BF16 PLE.

If you already have the four v3 files, verify their transfer checksums, then run just the inspection command below. Allow at least 42 GiB for a full copy, plus space for the build and logs. To rebake, point `--input` and `--dflash2-dir` at the original safetensors checkpoints and use an unused output stem. Changing an old image header alone cannot produce a verified bundle.

```sh
mkdir -p "$HOME/Models/hadal-baked"
./build/release/apps/hadal-bake/hadal-bake bake \
  --input "$HOME/Models/Qwen4-35B-A3B-NVFP4" \
  --dflash2-dir "$HOME/Models/Qwen4-35B-A3B-Dflash2" \
  --tier a --dense int8 --kv bf16 --ple fp8 \
  --card both --output "$HOME/Models/hadal-baked/qwen4-tier-a-v3"
./build/release/apps/hadal/hadal inspect "$HOME/Models/hadal-baked/qwen4-tier-a-v3"
```

**QW4I v3 is a four-file unit.** A complete bake installs `.card0.qw4i`, `.card1.qw4i` and `.host.qw4i`, then publishes `.bundle.qw4i` last. The [manifest](src/bake/image_format.cc) binds the ordered domain digests, source checkpoint digest, tokenizer and chat protocol revision. Each domain digest covers its precision, tensor layout and payloads. The baker refuses to replace existing files. If interrupted, choose a new destination and retain the previous complete bundle for rollback.

Run `hadal inspect` on the **common stem** to verify the whole set and print the source digest. Standalone inspection of an individual shard checks that file only. The server [rejects](src/engine/image.cc) incomplete, mixed, wrong-profile and out-of-inventory bundles before GPU allocation.

## Serve on Linux

[Startup](src/engine/runtime.cc) requires a driver supporting CUDA 13.3 or later, NVML, exactly two `sm_86` GPUs with 82 SMs each, sufficient VRAM for the planned allocation, bidirectional peer access and four active NVLink connections per card. The command below starts the server only if the [host check](linux/tune/setup_host.sh) passes.

**Both GPUs must report NUMA node 0 as their closest host node.** Use one NUMA node per socket with 256 GiB on each. The [memory plan](src/kv/geometry.cc) requires **192 free 1 GiB pages** on node 0 for snapshots and **551 free 2 MiB pages** on the same node for token embeddings, the DFlash2 codebook, FP8 PLE staging and control buffers. The 19.07 GiB [PLE table](src/ple/ple.cc) stays mapped from the host image.

Run `hadal-tune budget --pages` to see the two counts in boot order. The setup script reads them from the release build and pairs each size with its node-specific reservation. Boot with `hugepagesz=1G hugepages=0:192 hugepagesz=2M hugepages=0:551` and allow the serving process to lock at least 193 GiB plus 78 MiB. Run `hadal-tune host` before starting the server to check GPU topology and available pages. Startup refuses failed placement, locking or CUDA registration.

```sh
bash linux/tune/setup_host.sh --check &&
  timeout --kill-after=5s 45s ./build/release/apps/hadal-tune/hadal-tune peer &&
  numactl --cpunodebind=0 --membind=0 ./build/release/apps/hadal-server/hadal-server \
    --image "$HOME/Models/hadal-baked/qwen4-tier-a-v3"
```

Run the host and peer checks with both GPUs idle, before the offline student scorer as well as before serving. The [peer probe](apps/hadal-tune/check.cc) checks every active link against the opposite PCI address, then copies and verifies a distinct 2 MiB pattern in each direction. It needs two simultaneous free 2 MiB pages on node 0. The [ordering test](apps/hadal-tune/ordering.cc) launches the production prefill injection kernel on both ranks with known BF16 inputs. It checks all four output lanes and the publication flags for two successive generations. Run under the watchdog because either rank can wait indefinitely if its peer stalls. Keep `nvidia-smi topo -m`, `nvidia-smi nvlink --status` and the probe output. To attribute traffic to NVLink, record supported per-link byte counters before and after an isolated run. A successful peer copy alone establishes data integrity. The injection test covers that kernel’s ordering protocol. Sustained bandwidth and progress under load still need measurements.

From another terminal, check readiness and ask for a structured answer. By default the CLI streams replies from `POST /v1/chat/completions` on `127.0.0.1:8080`. Other [routes](src/http/parse.cc) include `POST /v1/responses`, `GET /v1/models` and `GET /status`.

```sh
curl -fsS http://127.0.0.1:8080/health
printf '%s\n' '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' > build/release/answer.schema.json
./build/release/apps/hadal/hadal ask --mode non-thinking \
  --prompt "What is 2 to the power of 11?" --json-schema build/release/answer.schema.json
./build/release/apps/hadal/hadal chat --mode thinking --effort high
```

## Register a Typecomb tool

Compile an entry with Typecomb 3, keep its actions locally and send the TCB1 bytes once. The server accepts `POST /v1/grammars` with `Content-Type: application/octet-stream` and a content length. The response contains `{"id":"<lowercase SHA-256>"}`. Subsequent requests reference that digest in the custom tool's grammar definition.

```ts
import { prepareTool, registerTool, decodeCalls } from "typecomb/hadal"

const prepared = prepareTool(compiledEntry, "calc", "Calculate an expression")
const tool = await registerTool(origin, prepared)
const response = await fetch(new URL("/v1/responses", origin), {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    input: "Compute 12+34",
    tools: [tool],
    tool_choice: { type: "custom", name: tool.name }
  })
})
if (!response.ok) throw new Error(await response.text())
const calls = decodeCalls(await response.json(), prepared)
```

A [worker](src/openai/compilation.cc) checks each artifact and binds tool grammars outside the HTTP loop. A bounded catalog reuses recent artifacts. Each admitted request owns its compiled language, so eviction cannot invalidate an active call. After eviction or restart, an unknown ID returns `404 grammar_not_found` before inference. Register the same bytes again explicitly. Start new conversations when migrating from the previous protocol.

[Hadal](src/grammar/guarded.cc) intersects the exported language with the bytes the Qwen tool frame can round-trip, including UTF-8, reserved delimiters and final carriage returns. It returns original text in `custom_tool_call.input`. Typecomb checks the echoed tool identity and parses completed calls locally in order, or selects an explicit `call_id`. For SSE, pass all parsed data events to `decodeCallStream` to verify stream order, item identities and deltas against the terminal response. Incomplete output remains diagnostic text. Lark, regex and JSON Schema requests remain independent of registration.

## Follow a request

The [40 layers](device/model.h) repeat a pattern of three Gated DeltaNet (GDN) layers and one sparse attention layer. Tensor parallelism splits the 16 query heads and two KV heads evenly, giving each GPU eight query heads and one KV head. Each token uses eight of 256 routed experts and one shared expert per layer. Both GPUs compute half of each selected expert.

1. **Prepare.** The [renderer](src/chat/render.cc) and [tokenizer](src/tokenizer/codec.cc) turn a conversation into token IDs. The [grammar matcher](src/grammar/matcher.cc) supplies a mask of legal continuations for constrained requests.
2. **Schedule.** The [scheduler](src/sched/scheduler.cc) looks for an exact [cached prefix](src/prefix/cache.cc). A [snapshot](src/kv/snapshot.cc) restores attention pages, FP32 recurrent state, convolution histories, the unfinished indexer group and the DFlash2 ring.
3. **Prefill.** The [backend](src/engine/backend.cc) feeds both ranks chunks of up to 2,048 tokens. The [prefill kernels](device/qwen4_prefill/) process the prompt using the same [Ampere PTX primitives](device/prims/) as decode.
4. **Propose and verify.** The [controller](src/spec/controller.cc) shares a tentative grammar cursor across forced tokens, draft proposals and verification. Committing a prefix discards rejected positions. With one active stream it can also reuse a matching suffix or ask [DFlash2](device/qwen4_draft/) for up to seven proposals. The persistent [decode kernel](device/qwen4_mega/qwen4_mega.cu) handles up to 64 verification rows across the batch.
5. **Select and commit.** The [LM head](device/qwen4/lm_head.h) screens candidates with FP64 bounds and reconstructs BF16 weights to score possible winners exactly. Each row carries its own legal set, so mixed batches retain the open-row path. Rank 0 merges both top-64 lists and samples once per decision. The [runtime](src/engine/runtime.cc) finishes GDN replay for committed tokens before prefill can reuse the workspace.

**Capacity is shared.** Tier A budgets 19,392 pages of 64 tokens per card. One 1,048,576-token sequence takes 16,384 pages on each card. The limit includes prompt and generated tokens. Other sequences and cached prefixes compete for the remaining pool.

When a step cannot fit, the [scheduler](src/sched/scheduler.cc) reclaims cached pages, retries without speculative lookahead and then pauses the newest admission if necessary. A live slot can [park directly in pinned RAM](src/prefix/cache.cc) even at zero free GPU pages. The [host cache](src/kv/host_slab.cc) has 256 entries and 148,034 paired blocks, enough for nine full-depth snapshots. A snapshot can use any free blocks. Transfers combine runs that are contiguous in both host and GPU page lists. Multiple checkpoints of the same chat consume separate entries. To resume, Hadal restores the longest exact prefix to both GPUs and recomputes any missing tokens.

Watch `engine.host_cache` in `GET /status` for block and entry use, evictions, and completed transfers in both directions. Byte totals count the payload across both cards and exclude page padding. Compare `engine.queued`, `engine.kv_pool`, `engine.counters.preemptions` and `engine.counters.replayed_tokens` to distinguish waiting for space from reprocessing a paused request.

## Measure performance

```sh
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-repeat-check
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-decode
bash bench/hadal/scripts/run_world_record_ledger.sh --server 127.0.0.1:8080 --tier A --skip-teacher --skip-oc-jitter
```

Run these on the target machine. The [ledger](bench/hadal/scripts/run_world_record_ledger.sh) includes million-token retrieval and marks this run as partial because it skips two stages. The [report](bench/hadal/stats.cc) measures gaps between streamed chunks (`inter_chunk_ms`). A chunk can contain multiple tokens.

### Teacher-forced scoring

[Golden activations](bench/hadal/scripts/dump_golden.py) require PyTorch and Transformers. Use `.safetensors` with the `safetensors` package or `.npz` with NumPy. [Teacher scoring](bench/hadal/scripts/verify_teacher.py) compares the same next token after the same prefix. The offline [student scorer](bench/score/main.cc) uses both ranks to normalize over the full vocabulary and reports the actual target plus the teacher support. Run it with the server stopped so the two processes never compete for GPU memory. The HTTP sampling scores have different normalization.

Follow the [scoring and measurement procedure](bench/score/README.md) for a smoke corpus, the BF16 teacher cache, student scores, acceptance thresholds and the full ledger. Run the release and profile builds separately. Record warm-up policy, prompt and generated token counts, repetitions, errors and throughput spread. Check cache pressure with the [host cache counters](#follow-a-request) and verify that restored continuations match the greedy baseline. A run with no transfers leaves restore behavior unverified.

Each corpus line needs a unique string `id` and a `token_ids` array of 2–2,048 IDs by default. Both score files carry `schema_version` 2, `corpus_sha256` (hash of the exact file bytes), `model`, `tier` (`BF16` for the teacher, `A` or `B` for the student) and `sequences`. The teacher must declare `top_k` and the student must identify `sources_sha256`. For N tokens, each ID maps to N−1 lists of `[token_id, natural_log_probability]` pairs normalized over the full vocabulary. Include the actual next token at each position. Top-k KL requires the student to cover every teacher candidate at every position.

Comparison requires full coverage for renormalized teacher top-k KL and limits mean ΔNLL to 0.008 nats/token for Tier A or 0.004 for Tier B. The native server and scorer run the Tier A profile. The ledger marks skipped checks as partial. The profile preset adds per-rank stream times and host work counters to `/status`. Stream intervals can overlap each other and host work, so summing them overstates wall time.

### Evaluate another model

The [Glimmer benchmark](bench/glimmer/) compares external endpoints on a common task corpus. Its memory estimates and replay tests can run without loading weights. Follow the [sequential measurement procedure](bench/glimmer/README.md#sequential-live-measurement) to record both runtimes on the same machine and compare matched requests. Fixture replays cannot enter the live comparison. A live result requires the exact runtime, model identity, hardware and measured allocations. Glimmer has no production inference path in Hadal.

## License

[AGPL-3.0-only](LICENSE). The [BAR0 module](linux/tune/hadal_bar0.c) and its [Makefile](linux/tune/Makefile) carry the dual MIT/GPL license.
