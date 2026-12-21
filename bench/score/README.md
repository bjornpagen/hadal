<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Check next-token probabilities and measure a release

Run the commands from the Hadal repository root. Use a fresh output directory for each build and keep the original logs.

## Offline checks

```sh
python3 -B tests/score/verification.py -v
python3 -B tests/hadal/recovery.py -v
cmake --preset dev
cmake --build --preset dev --target hadal-bench hadal-score engine_test_score engine_test_score.prompt engine_test_score.stage
ctest --preset dev -R '^score[._]' --output-on-failure
bash bench/hadal/scripts/run_world_record_ledger.sh --server 127.0.0.1:8080 \
  --tier A --skip-teacher --skip-oc-jitter --dry-run
```

The Python tests use a scorer double. They check packed token order, source identity, the teacher's top-k width, incomplete coverage and the dry-run plan. The C++ tests exercise the packed corpus reader, full-vocabulary normalization, mixed masks and exact prompt sizing through the wire decoders and chat renderer. These tests require neither weights nor GPU access.

[smoke.jsonl](smoke.jsonl) contains seven token sequences copied from [the tokenizer fixture](../../data/tokenizer/fixtures/encode.fix). Each `encode-N` refers to zero-based record N. There are 476 next-token predictions. The longest sequence has 140 IDs. Use this corpus to catch integration errors. For release decisions freeze a separate representative corpus, including sequences that cross the prefill chunk boundary. A JSONL row contains a unique string `id` and an unpadded `token_ids` array. No prompt template or extra tokens are added.

[crossing.jsonl](crossing.jsonl) concatenates the seven smoke sequences in file order five times, without separators. Its single 2,415-ID sequence scores 2,414 positions. The first prefill chunk scores 2,048 positions and predicts the next chunk's first token. The second scores 366 positions using the retained history. This checks continuity across a chunk boundary. Repeated fixture text is unsuitable for estimating production quality.

## Compare the reference and candidate

Use the release binaries and Tier A bundle from the [build and bake instructions](../../README.md). Set `TEACHER` to a local, unquantized BF16 reference for the same model and vocabulary. The reference machine needs PyTorch, Transformers, Accelerate and safetensors. The indexed BF16 weights alone occupy about 105.8 GiB. Allow additional memory for activations and full-vocabulary logits. Keep the exact checkpoint, package versions, file bytes and `--teacher-model` label fixed. Never use the candidate's scores to set the acceptance threshold. Record the baseline KL and chosen numerical tolerance for each corpus before running the candidate.

**Check model support on the reference host.** The local checkpoint declares `qwen4_moe`, `Qwen4MoeForConditionalGeneration`, `language_model_only=false` and `transformers_version=5.26.0.dev0`. The scorer calls `AutoModelForCausalLM` with remote code disabled. Whether that loader accepts this multimodal configuration and loads its text weights correctly remains unverified. The version in the checkpoint records how it was saved. It does not guarantee loader support. Confirm the resolved class and weight-loading diagnostics on the reference host. Stop on a dispatch failure, missing text weights or an unverified output head.

The commands below run the crossing probe. For a short first check, use `corpus=bench/score/smoke.jsonl` and `limit=2048` in a fresh run with its own frozen threshold.

```bash
set -euo pipefail
: "${TEACHER:?set TEACHER to the local BF16 reference}"
: "${MAX_KL:?set MAX_KL to the frozen nonnegative threshold}"
mkdir -p out/bench
run=$(mktemp -d out/bench/score.XXXXXXXX)
echo "$run"
scripts=bench/hadal/scripts
corpus=bench/score/crossing.jsonl
limit=2415
image="$HOME/Models/hadal-baked/qwen4-tier-a-v3"
git rev-parse HEAD > "$run/revision"
sha256sum "$TEACHER"/{config.json,model.safetensors.index.json,*.safetensors} > "$run/reference.sha256"
python3 -B -c 'import torch, transformers, accelerate, safetensors
for package in (torch, transformers, accelerate, safetensors):
    print(package.__name__, package.__version__)' | tee "$run/reference-packages.txt"
python3 -B "$scripts/verify_teacher.py" --teacher-model "$TEACHER" \
  --prompts-file "$corpus" --max-eval-tokens "$limit" --dump-teacher-only --out "$run/teacher.json"
```

On the two-card Linux target, stop the server and any reference model first. When transferring files between hosts, copy the corpus and teacher cache unchanged. Keep the same string for `TEACHER` even if the checkpoint itself stays on the reference host.

```bash
bash linux/tune/setup_host.sh --check
timeout --kill-after=5s 45s ./build/release/apps/hadal-tune/hadal-tune peer | tee "$run/peer.txt"
sha256sum "$image".{card0,card1,host,bundle}.qw4i > "$run/image.sha256"
sha256sum ./build/release/{apps/hadal-server/hadal-server,bench/score/hadal-score,bench/hadal/hadal-bench} > "$run/executables.sha256"
./build/release/apps/hadal/hadal inspect --image "$image" | tee "$run/bundle.txt"
sources=$(awk '/Checkpoint set SHA-256:/ {print $NF}' "$run/bundle.txt")
[[ $sources =~ ^[0-9a-f]{64}$ ]]
numactl --cpunodebind=0 --membind=0 python3 -B "$scripts/score_student.py" \
  --scorer ./build/release/bench/score/hadal-score --image "$image" \
  --teacher-model "$TEACHER" --prompts-file "$corpus" --teacher-cache "$run/teacher.json" \
  --out "$run/student.json"
python3 -B "$scripts/verify_teacher.py" --teacher-model "$TEACHER" --prompts-file "$corpus" \
  --teacher-cache "$run/teacher.json" --student-logprobs "$run/student.json" \
  --max-eval-tokens "$limit" --tier A --sources-sha256 "$sources" --max-kl "$MAX_KL" --out "$run/comparison.json"
```

The teacher stores `top_k` (default 20) and includes the actual target even when it falls outside that set. Both caches use schema 2 and bind the exact corpus bytes by SHA-256. The student also records the checkpoint digest from the verified bundle. For N tokens each cache has N−1 rows of natural log probabilities normalized over the full vocabulary. ΔNLL averages the student loss minus the teacher loss on actual targets. Tier A allows at most 0.008 nats per prediction. KL is teacher-to-student after renormalizing each distribution on the teacher's top 20. Every position must be covered. For the crossing probe require `kl_positions` and `total_scored_tokens` to both equal 2,414. Keep the hashes of the teacher weights, bundle and binaries with the scores. The cache stores the teacher model label and the source-shard digest alone cannot distinguish two builds from the same sources.

## Check recovery on an isolated server

Start a fresh server as in [Serve on Linux](../../README.md#serve-on-linux). Use the same shell variables as for scoring. Run this check before other clients warm the cache. It intentionally closes one active streaming request and then submits three long retrieval prompts. Keep it separate from timed runs.

```bash
python3 -B "$scripts/verify_recovery.py" --server-url http://127.0.0.1:8080 \
  --sources-sha256 "$sources" --out "$run/recovery"
```

The [probe](../hadal/scripts/verify_recovery.py) observes one decoding slot at disconnect and waits for an empty queue and idle slots. Two distinct 786,432-digit inputs put their combined history beyond device capacity. A repeat of the first must match its answer and token counts, report prompt reuse, and show completed host transfers in both directions across the three runs. A cold recomputation fails this check. Preserve the snapshots even on failure. Inspect the server trace separately if you need the exact cancellation point. Other clients would invalidate attribution of the global counters.

## Measure the same release

Start the [server](../../README.md#serve-on-linux) with that image in a separate terminal. Keep other clients idle. For the strict jitter stage, `STEP_LOG` must point to genuine sustained-load step latencies in milliseconds, one per line, with live telemetry and the prerequisites of [verify_oc_jitter.sh](../../linux/tune/verify_oc_jitter.sh). A concurrent workload can provide those measurements via `--bench-cmd`. Use `--skip-oc-jitter` when unavailable and label the run partial.

```bash
bash "$scripts/run_world_record_ledger.sh" --server 127.0.0.1:8080 --tier A \
  --teacher-model "$TEACHER" --teacher-prompts "$corpus" --teacher-cache "$run/teacher.json" \
  --student-logprobs "$run/student.json" --teacher-max-tokens "$limit" --max-kl "$MAX_KL" \
  --step-log "${STEP_LOG:?provide measured step latencies}" --out-dir "$run/ledger"
```

Keep the reference, bundle and executable checksum files with the ledger. The server exposes the source checkpoint digest. That digest alone cannot tell apart two builds or two bakes of the same sources. Before accepting a run, verify `sha256sum -c "$run/image.sha256"` and `sha256sum -c "$run/executables.sha256"` on the target and confirm the running binary and image stem.

For a separate stochastic workload, use the same temperatures, seed set and request set on both candidate and baseline. Retain responses for quality review. Throughput and repeatability do not establish distributional equivalence.

```bash
for seed in 17 29 43; do
  ./build/release/bench/hadal/hadal-bench --server 127.0.0.1:8080 --mode decode --workload prose \
    --temperature 0.7 --seed "$seed" --concurrency 1,8 --runs 3 --max-tokens 256 --timeout-ms 120000 \
    --out "$run/sample-$seed.json"
done
```

Inspect `ledger.json` and each stage's report. The ledger verifies the cached comparison first and checks that the source digest still matches at the end. Compare repeat groups, retrieval accuracy, warm TTFT, uncached prefill and aggregate decode at each concurrency, including eight live slots. Cold prefill permits cache hits only in the shared system framing. Warm follow-ups must reuse part of the preceding conversation. The longest prefill and repeat prompts reserve space for the requested reply. The streaming client measures gaps between chunks, which can contain several tokens. For phase analysis use a separate profile run and inspect `00_status.json` and `99_status.json`. Per-rank stream intervals can overlap. Report hardware, build, model, run counts and variability with any throughput claim.
