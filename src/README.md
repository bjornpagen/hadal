<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# src/

Dialect zone: the engine's components. Each is one named module `engine.<name>` in `src/<name>/`, built as target
`engine_<name>` by the `CMakeLists.txt` in that directory, which lists every module file and links its module
dependencies. Directories are discovered; adding a component touches no shared file. AGENTS.md §4.2 and §6.

foundations
- `core/` — `engine.core`: `Result` (an `expected` whose error classifies retryability), `invariant`, `narrow`,
  `try_narrow`, `alternative`.
- `handle/` — `engine.handle`: generational handle tables (slots, kv blocks, connections, requests).
- `sha256/` — `engine.sha256`: streaming and compile-time SHA-256 over `engine.sha256_block`.
- `safetensors/` — `engine.safetensors`: typed decode of a safetensors file, byte ranges tiling its data.

weights, ple and speculation
- `bake/` — `engine.bake`: Qwen4 TP2 shard planning, MMA weight packing (Tier A NVFP4/INT8 + Tier B FP8), and `"QW4I"`
  image formatting/verification.
- `ple/` — `engine.ple`: Layer-2 PLE / N-gram Engram table on NUMA node-0 pinned 1 GiB `hugetlbfs` pages with
  SplitMix64 row hashing.
- `spec/` — `engine.spec`: 3-tier adaptive speculation (`SuffixDrafter v5` + Solo Wide-64, DFlash2 rank-256 Markov
  selector, native MTP) and Grammar Jump-Forward / Draft Masking.

text and the api
- `tokenizer/` — `engine.tokenizer`: qwen byte-level bpe, exact against hugging face's tokenizer.
- `chat/` — `engine.chat`: the qwen4 chat format rendered to ids, token-ID streaming reply parser, cast rules.
- `regex/` — `engine.regex`: the regex subset grammars use, compiled to automata.
- `grammar/` — `engine.grammar`: constrained decoding: lark, regex and json-schema frontends, composed reply grammar,
  per-slot matcher, and 0-cost mask-free fast path.
- `json/` — `engine.json`: bounded json over simdjson on-demand; Responses API and Chat Completions request/response
  and event shapes.
- `http/` — `engine.http`: bounded http/1.1 with bodies, server-sent events and backpressure, over `engine.net`.
- `openai/` — `engine.openai`: OpenAI `/v1/responses` and `/v1/chat/completions` validation, service, and front.
- `store/` — `engine.store`: stored responses, bounded and evicted least recently used.

scheduling and the engine
- `sampling/` — `engine.sampling`: exact sampling, presence penalties, and exact speculative verification.
- `kv/` — `engine.kv`: paged QSA KV + compressed Indexer K pool, 4-state hybrid snapshots, and pinned `HostSlab`.
- `prefix/` — `engine.prefix`: radix prefix cache with 4-state snapshot points.
- `sched/` — `engine.sched`: slots, admission, preemption, chunked prefill, turn replay, cycle planning.
- `engine/` — `engine.engine`: end-to-end dual-GPU Qwen4 runtime wiring driver, PTX images, PLE, KV/prefix cache,
  speculation, sampling, and OpenAI front.
