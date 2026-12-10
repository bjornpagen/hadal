<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# bench/

Dialect zone: native Qwen4-35B-A3B verification and load/latency benchmark harness (`bench/hadal/`).

- `hadal-bench` (`bench/hadal/`): C++26 named-module HTTP/SSE load and latency client (`engine.hadal`) measuring cold
  prefill throughput (`1K..1M`), warm multi-turn prefix-cache TTFT, multi-stream decode throughput and ITL
  (`p50/p95/p99`, `c = 1, 2, 4, 16, 64` across plain, prose, code, Wide-64 code edits, and Grammar Jump-Forward strict
  JSON/tool calls), and deterministic `temperature = 0` `repeat-check`, writing structured JSON ledgers.
- `bench/hadal/scripts/`: bare-metal Linux 2× RTX 3090 verification and world-record orchestration scripts
  (`verify_teacher.py`, `needle_1m.py`, `run_world_record_ledger.sh`).

Report what was measured, on what hardware, and how many runs.
