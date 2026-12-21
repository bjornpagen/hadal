#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Compare full-vocabulary next-token log probabilities on the same token prefixes."""

from __future__ import annotations

import argparse
import hashlib
import math
import pathlib
from typing import Any

from _common import DEFAULT_MODEL_ID, DEFAULT_TEACHER_MODEL, MODEL_MAX_POSITIONS, fail_closed, fresh, read_json, read_jsonl, utc_stamp, write_json

NLL_LIMIT = {"A": 0.008, "B": 0.004}


def load_prompts(path: pathlib.Path, limit: int) -> dict[str, list[int]]:
    prompts = {}
    for line, obj in read_jsonl(path):
        sid, ids = obj.get("id"), obj.get("token_ids")
        if not isinstance(sid, str) or not sid or sid in prompts:
            fail_closed(f"{path}:{line} needs a unique nonempty string id")
        if not isinstance(ids, list) or not 2 <= len(ids) <= limit or any(type(i) is not int or i < 0 for i in ids):
            fail_closed(f"{path}:{line} needs 2..{limit} nonnegative token_ids")
        prompts[sid] = ids
    if not prompts:
        fail_closed("empty prompt corpus")
    return prompts


def teacher_scores(model_id: str, prompts: dict[str, list[int]], k: int) -> dict:
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        fail_closed(f"BF16 scoring needs torch and transformers ({exc})")

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    if model.dtype != torch.bfloat16 or getattr(model, "is_quantized", False):
        fail_closed("reference scoring requires an unquantized BF16 teacher")
    model.eval()
    sequences = {}
    with torch.inference_mode():
        for sid, ids in prompts.items():
            if max(ids) >= model.get_input_embeddings().num_embeddings or k > model.get_output_embeddings().weight.size(0):
                fail_closed(f"token or top-k exceeds the teacher vocabulary for {sid}")
            tokens = torch.tensor([ids], dtype=torch.long, device=model.device)
            # Position i predicts token i+1. The last token has no target.
            logits = model(input_ids=tokens[:, :-1], use_cache=False).logits[0]
            values = torch.log_softmax(logits.float(), dim=-1)
            targets = values.gather(1, tokens[0, 1:, None]).flatten().tolist()
            scores, indices = torch.topk(values, k=k, dim=-1)
            rows = []
            for tid, lp, ranked, probs in zip(ids[1:], targets, indices.tolist(), scores.tolist()):
                row = [[i, v] for i, v in zip(ranked, probs)]
                if tid not in ranked:
                    row.append([tid, lp])
                read_row(row, tid, f"teacher {sid}[{len(rows)}]")
                rows.append(row)
            sequences[sid] = rows
    return sequences


def read_row(entries: Any, target: int, site: str) -> dict[int, float]:
    scores = {}
    if not isinstance(entries, list):
        fail_closed(f"{site} needs [token_id, logprob] pairs")
    for item in entries:
        if not isinstance(item, list) or len(item) != 2:
            fail_closed(f"invalid score at {site}")
        tid, lp = item
        if type(tid) is not int or tid < 0 or tid in scores:
            fail_closed(f"invalid or duplicate token ID at {site}")
        if type(lp) not in (int, float) or not -float.fromhex("0x1.fffffep127") <= lp <= 0:
            fail_closed(f"invalid log probability at {site}")
        scores[tid] = lp
    # Each entry is a distinct event. Allow float32 rounding in the supplied log probabilities.
    if target not in scores or math.fsum(math.exp(lp) for lp in scores.values()) > 1.00001:
        fail_closed(f"{site} missing target {target} or probability mass exceeds one")
    return scores


def read_scores(path: pathlib.Path, model: str, tier: str, digest: str, prompts: dict[str, list[int]],
                sources: str | None = None, k: int | None = None) -> dict:
    doc = read_json(path)
    if not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc["schema_version"] != 2 or doc.get("corpus_sha256") != digest:
        fail_closed(f"{path} score format or corpus digest mismatch")
    if doc.get("model") != model or doc.get("tier") != tier:
        fail_closed(f"{path} expected {model} tier {tier}")
    if sources is not None and doc.get("sources_sha256") != sources:
        fail_closed(f"{path} student provenance differs from the served source checkpoint")
    width = doc.get("top_k")
    if tier == "BF16" and (type(width) is not int or width < 2 or (k is not None and k != width)):
        fail_closed(f"{path} missing or mismatched teacher top_k")
    seqs = doc.get("sequences")
    if not isinstance(seqs, dict) or seqs.keys() != prompts.keys():
        fail_closed(f"{path} sequence IDs differ from the corpus")
    for sid, ids in prompts.items():
        if not isinstance(seqs[sid], list) or len(seqs[sid]) != len(ids) - 1:
            fail_closed(f"{path} needs {len(ids)-1} scored positions for {sid}")
        for pos, target in enumerate(ids[1:]):
            row = read_row(seqs[sid][pos], target, f"{tier} {sid}[{pos}]")
            # Only an out-of-top-k target can extend the teacher support by one.
            if tier == "BF16" and len(row) != width and not (len(row) == width + 1 and row[target] == min(row.values())):
                fail_closed(f"{path} invalid top-{width} support at {sid}[{pos}]")
            seqs[sid][pos] = row
    return seqs


def normalized(scores: dict[int, float], ids: list[int]) -> list[float]:
    peak = max(scores[i] for i in ids)
    gaps = [scores[i] - peak for i in ids]
    log_mass = math.log(math.fsum(math.exp(g) for g in gaps))
    return [g - log_mass for g in gaps]


def evaluate(prompts: dict, teacher: dict, student: dict, k: int) -> dict:
    count = covered = 0
    nll_t = nll_s = kl = delta = 0.0
    for sid, ids in prompts.items():
        for pos, target in enumerate(ids[1:]):
            t, s = teacher[sid][pos], student[sid][pos]
            delta += t[target] - s[target]
            count += 1
            nll_t -= t[target]
            nll_s -= s[target]
            support = sorted(t, key=lambda i: (-t[i], i))[:k]
            # A missing student score has no inferable value. Never extrapolate the tail.
            if len(support) == k and all(i in s for i in support):
                p, q = normalized(t, support), normalized(s, support)
                kl += max(0.0, math.fsum(math.exp(x) * (x - y) for x, y in zip(p, q)))
                covered += 1
    return {"total_scored_tokens": count, "teacher_nll": nll_t / count, "student_nll": nll_s / count,
            "delta_nll": delta / count, "kl_positions": covered, "kl_topk_mean": kl / count if covered == count else None}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompts-file", type=pathlib.Path, required=True, help="JSONL with id and token_ids")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--max-eval-tokens", type=int, default=2048)
    p.add_argument("--top-k", type=int, default=20)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--dump-teacher-only", action="store_true")
    action.add_argument("--teacher-cache", type=pathlib.Path)
    p.add_argument("--student-logprobs", type=pathlib.Path)
    p.add_argument("--tier", choices=NLL_LIMIT)
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--sources-sha256", help="source checkpoint digest from the served bundle")
    p.add_argument("--max-kl", type=float)
    args = p.parse_args()
    fresh(args.out)
    if not 2 <= args.max_eval_tokens <= MODEL_MAX_POSITIONS or args.top_k < 2:
        fail_closed("invalid token limit or top-k")
    prompts = load_prompts(args.prompts_file, args.max_eval_tokens)
    digest = hashlib.sha256(args.prompts_file.read_bytes()).hexdigest()
    if args.dump_teacher_only:
        if args.student_logprobs or args.tier or args.sources_sha256 is not None or args.max_kl is not None:
            fail_closed("student and threshold options require --teacher-cache")
        write_json(args.out, {"schema_version": 2, "corpus_sha256": digest, "model": args.teacher_model, "tier": "BF16", "top_k": args.top_k,
                              "sequences": teacher_scores(args.teacher_model, prompts, args.top_k)})
        return 0
    if args.tier is None or args.student_logprobs is None:
        fail_closed("comparison needs --tier and --student-logprobs")
    if args.max_kl is None or not 0 <= args.max_kl < math.inf:
        fail_closed("comparison requires a finite nonnegative --max-kl fixed before the run")
    if not args.sources_sha256 or len(args.sources_sha256) != 64 or any(c not in "0123456789abcdef" for c in args.sources_sha256):
        fail_closed("comparison requires --sources-sha256 in lowercase hexadecimal")
    t = read_scores(args.teacher_cache, args.teacher_model, "BF16", digest, prompts, k=args.top_k)
    s = read_scores(args.student_logprobs, args.model, args.tier, digest, prompts, args.sources_sha256)
    metrics = evaluate(prompts, t, s, args.top_k)
    kl = metrics["kl_topk_mean"]
    passed = metrics["delta_nll"] <= NLL_LIMIT[args.tier] and kl is not None and kl <= args.max_kl
    status = "passed" if passed else "failed"
    write_json(args.out, {"schema_version": 2, "timestamp_utc": utc_stamp(), "status": status, "tier": args.tier,
                          "teacher_model": args.teacher_model, "student_model": args.model, "corpus_sha256": digest,
                          "sources_sha256": args.sources_sha256, "max_delta_nll": NLL_LIMIT[args.tier], "top_k": args.top_k, "max_kl": args.max_kl, **metrics})
    print(f"{status} | {metrics['total_scored_tokens']} tokens | delta NLL {metrics['delta_nll']:+.6f} | renormalized top-{args.top_k} KL {kl} over {metrics['kl_positions']} positions")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
