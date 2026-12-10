<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# apps/

Dialect zone: the operator executables for **`hadal`**, each in `apps/<name>/` with its own `CMakeLists.txt` declaring
its CLI executable (and testable module library where appropriate).

- `hadal-server` — OpenAI Responses API (`/v1/responses`) and Chat Completions (`/v1/chat/completions`) HTTP/SSE server
  over the dual-GPU `Qwen4-35B-A3B` inference engine.
- `hadal` — single-shot and interactive CLI over the same `Qwen4-35B-A3B` pipeline.
- `hadal-bake` — offline TP2 safetensors-to-`"QW4I"` weight baker, shard/VRAM planner, and SHA-256 image verifier:
  `hadal-bake plan|bake|verify`.
- `hadal-tune` — bare-metal 2× RTX 3090 (`sm_86`, NVLink4) host readiness preflight, `consteval` hardware/VRAM budget
  inspector, and read-only BAR0 GDDR6X junction telemetry probe: `hadal-tune check|budget`.
