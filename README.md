<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# hadal

Hadal runs Qwen4-35B-A3B on two 24 GiB RTX 3090s connected by NVLink4, with an EPYC 7V13 host. One process owns both ranks. The target is Ampere `sm_86` with tensor parallelism 2 and eight live sequence slots.

Start with [the model geometry](device/model.h), [the runtime](src/engine/runtime.cc) and [the launch schedule](src/engine/backend.cc). [AGENTS.md](AGENTS.md) defines the C++26 dialect and [PINS.md](PINS.md) records compiler and library requirements.

## Build

Use the pinned LLVM Clang, libc++, lld, Ninja and CMake tuple. The presets select the toolchain, host target and device checks. Clang emits PTX 9.3 without CUDA headers. The foreign modules embed the images and load the CUDA driver when the engine opens.

```sh
cmake --preset release
cmake --build --preset release --target hadal hadal-server hadal-bake hadal-tune hadal-bench
./build/release/apps/hadal-tune/hadal-tune budget
```

The `dev` preset enables device invariants and trap-mode host UBSan. Use `asan-ubsan` for host sanitizers, `lint` for the warning and clang-tidy gates, and `profile` for device phase timing.

Darwin arm64 builds the host programs, emits PTX, and supports offline planning, baking and inspection. A server launch there stops at `DriverUnavailable`. Linux x86-64 targets Zen 3 and invokes `ptxas -arch=sm_86 -v --warn-on-spills --Werror`. PTX text alone cannot establish register allocation, zero spills, NVLink progress, throughput or model quality.

## Weight images and capacity

**Live serving requires Tier A** with NVFP4 E2M1 routed experts (W4A16, group size 16), per-channel INT8 dense projections, BF16 KV, FP8 E4M3 PLE and DFlash2. The compiled KV pool can hold one full 1,048,576-token sequence. All live sequences and cached prefixes share that pool.

The baker produces `<stem>.card0.qw4i`, `<stem>.card1.qw4i` and `<stem>.host.qw4i`. Before upload the engine checks all three QW4I v2 digests, matching profiles and exact tensor inventories. It validates MTP tensors on disk and excludes them from GPU memory. Each card uses one aligned layout for DMA and kernel addresses. The layout and card mappings are released together after upload.

The routing, indexer and HC injection weights retain their baked BF16 or FP32 formats. The LM head stores a four-bit screening plane, two residual planes, row metadata and variable escape records. The baker and device use the same row layout. The residuals reconstruct the original BF16 weights for exact scoring.

Use `hadal-bake plan` to compare compiled allocations and `hadal inspect` to validate files. Both tools also support **offline reference profiles** with BF16 dense projections, BF16 PLE or Tier B FP8 experts. The Tier B budget with INT8 dense projections fits the full context with FP8 KV. BF16 KV reduces that capacity.

On Linux place the FP8 PLE table and DMA storage on NUMA node 0. Consult `hadal-tune budget` for FP8 PLE huge page counts. The host also needs the BF16 token embeddings and DFlash2 predecessor codebook. See [Linux setup](linux/tune/) for the machine-specific tooling.

## Execution

The trunk has 30 gated delta network layers and 10 sparse attention layers. A sparse attention layer follows each group of three delta layers. Each layer routes a token to eight of 256 experts and a shared expert.

- **Prefill** schedules up to 2,048 tokens per chunk. Attention and MoE write to separate regions of the peer buffer. Each rank must see the intervening peer publication before it can reuse a region. The host enqueues both ranks before moving to the next phase.
- **Decode** runs a persistent grid. The router builds an ordered expert list and row map, then the expert kernels stream weight tiles with Ampere asynchronous copies. Committed GDN replay completes before a mixed cycle gives the workspace to prefill.
- **Selection** screens eligible rows with FP64 error bounds and upward rounding. Rank 1 sends its top 64 candidates to rank 0, where the two lists merge and sampling runs once. Deterministic routing, reduction order and tie breaks apply in every build.
- **Speculation** can use a forced grammar chain, a matching suffix or DFlash2. Each slot owns its proposals and verification scores. The scheduler commits only the accepted prefix and the selected target output.
- **Prefix reuse** preserves exact token IDs. Paged keys and values accompany the FP32 delta state, convolution histories, unfinished indexer group and DFlash2 ring. Live tables own their page references independently of cache eviction.

The device programs are [prefill](device/qwen4_prefill/), [decode and replay](device/qwen4_mega/) and [DFlash2](device/qwen4_draft/). [Shared primitives](device/prims/) define the inline PTX, tile layouts and synchronization operations. The kernel lists in the foreign launch modules determine the entry counts.

## Plan, bake and serve

```sh
# 1. Inspect compile-time VRAM/hugepage budgets & TP2 shard plans (no GPU or weights needed)
./build/release/apps/hadal-tune/hadal-tune budget
./build/release/apps/hadal-bake/hadal-bake plan --tier a --dense int8 --kv bf16 --ple fp8

# 2. Bake official HF safetensors into a 3-file "QW4I" v2 bundle (<stem>.{card0,card1,host}.qw4i)
./build/release/apps/hadal-bake/hadal-bake bake \
  --input /models/Qwen4-35B-A3B-NVFP4 \
  --dflash2-dir /models/Qwen4-35B-A3B-Dflash2 \
  --output /models/hadal-baked/qwen4-tier-a \
  --tier a --dense int8 --kv bf16 --ple fp8 --card both --threads 16

# Verify all 3 bundle files, SHA-256 digests, and TP2 VRAM footprint
./build/release/apps/hadal/hadal inspect /models/hadal-baked/qwen4-tier-a

# 3. Serve OpenAI /v1/responses + /v1/chat/completions pinned to NUMA node 0
numactl --cpunodebind=0 --membind=0 \
  ./build/release/apps/hadal-server/hadal-server \
    --image /models/hadal-baked/qwen4-tier-a \
    --host 127.0.0.1 --port 8080 \
    --ple-hugepage 1g

# 4. Interactive multi-turn REPL or single-turn JSON Schema constrained decode
./build/release/apps/hadal/hadal chat --server 127.0.0.1:8080 --mode thinking --effort high
./build/release/apps/hadal/hadal ask --server 127.0.0.1:8080 \
  --prompt "Return name and prime factors of 2048." \
  --mode non-thinking --json-schema schema.json

# 5. Benchmarks, golden layer dump and verification ledger
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-repeat-check
./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --preset plan-m5-decode
python3 bench/hadal/scripts/dump_golden.py --model /models/Qwen4-35B-A3B --out golden.pt
bash bench/hadal/scripts/run_world_record_ledger.sh --server 127.0.0.1:8080 --tier A --skip-teacher --skip-oc-jitter
```

The ledger marks skipped stages as partial. A successful measurement requires a complete stream, consistent finish events and positive usage. The v2 report measures gaps between output chunks (`inter_chunk_ms`). A chunk can contain several tokens. Prompt sizes in the throughput workloads are targets. The needle workflow checks actual prompt usage and reserves 64 tokens for the answer.

### Teacher-forced scoring

Chat log probabilities cover generated tokens and use a merged candidate list. Teacher comparison requires the probability of the **same next token given the same prefix** on both sides. Hadal currently has no full-vocabulary student export. Supply independently computed student scores to run this step.

Each JSONL record in `corpus.jsonl` has a unique string `id` and a `token_ids` array. The two score files contain `schema_version` 2, the SHA-256 of the corpus bytes as `corpus_sha256`, `model`, `tier` and `sequences`. For an input of N tokens, each sequence ID maps to N−1 lists of `[token_id, natural_log_probability]` pairs. Position i scores token i+1. Each list must include that target, with probabilities normalized over the full vocabulary. Use tier `BF16` for the teacher and `A` or `B` for the student. Top-k KL is reported only with full coverage of the teacher's support at every position.

```sh
python3 bench/hadal/scripts/verify_teacher.py --prompts-file corpus.jsonl --dump-teacher-only --out teacher.json
python3 bench/hadal/scripts/verify_teacher.py --prompts-file corpus.jsonl --teacher-cache teacher.json \
    --student-logprobs student.json --tier A --out scores.json
```

## Verification and license

On macOS arm64 the production programs can inspect both Tier A and Tier B bundles and emit PTX. Linux runs the `ptxas` register, shared-memory and spill gates. Live throughput, NVLink ordering, deterministic repeatability and model quality require the target machine.

### License
Licensed under **AGPL-3.0-only** (`SPDX-License-Identifier: AGPL-3.0-only`). The out-of-tree Linux kernel module [`linux/tune/hadal_bar0.c`](linux/tune/hadal_bar0.c) and its [`Makefile`](linux/tune/Makefile) are dual-licensed **`Dual MIT/GPL`**.
