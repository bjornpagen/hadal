#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Teacher-forced NLL & KL parity gate against official HF Qwen/Qwen4-35B-A3B BF16 teacher."""

from __future__ import annotations

import argparse
import hashlib
import math
import pathlib
from typing import Any

from _common import DEFAULT_MODEL_ID, DEFAULT_TEACHER_MODEL, MODEL_MAX_POSITIONS, chunk_content, fail_closed, post_json, read_json, read_jsonl, utc_stamp, write_json

PUBLISHED_TIER_NLL_GATES: dict[str, float] = {"A": 0.008, "B": 0.004}
DEFAULT_TOP_K = 20
DEFAULT_TIMEOUT_SEC = 300.0


def _finite_lp(val: Any, site: str) -> float:
    if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        fail_closed(f"non-finite or missing logprob at {site}", code=1)
    return float(val)


def load_prompts(path: pathlib.Path) -> tuple[list[dict[str, str]], str]:
    if not path.is_file() or not (raw := path.read_bytes()):
        fail_closed(f"prompts file missing or empty: {path}")
    if path.suffix.lower() == ".jsonl":
        prompts = []
        for ln, obj in read_jsonl(path):
            if not isinstance(obj.get("text"), str) or not obj["text"]:
                fail_closed(f"{path}:{ln} requires non-empty string field 'text'")
            prompts.append({"id": str(obj.get("id", f"seq_{len(prompts):04d}")), "text": obj["text"]})
    else:
        prompts = [{"id": f"seq_{i:04d}", "text": c} for i, c in enumerate(x.strip() for x in raw.decode("utf-8").split("\n\n---\n\n") if x.strip())]
    if not prompts:
        fail_closed(f"no prompts parsed from {path}")
    return prompts, hashlib.sha256(raw).hexdigest()


def compute_bf16_teacher_oracle(teacher_model: str, prompts: list[dict[str, str]], max_eval_tokens: int, top_k: int) -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        fail_closed(f"live BF16 teacher requires `torch` and `transformers` ({exc}); supply --teacher-cache instead")

    tokenizer = AutoTokenizer.from_pretrained(teacher_model, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(teacher_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=False)
    model.eval()
    sequences = []
    for item in prompts:
        tids: list[int] = list(tokenizer(item["text"], add_special_tokens=True, truncation=True, max_length=max_eval_tokens)["input_ids"])
        if len(tids) < 2:
            fail_closed(f"prompt '{item['id']}' tokenized to < 2 tokens")
        inp = torch.tensor([tids], dtype=torch.long, device=model.device)
        with torch.no_grad():
            lps = torch.log_softmax(model(input_ids=inp).logits[0, :-1, :].float(), dim=-1)
            tgt_lps = lps.gather(-1, inp[0, 1:].unsqueeze(-1)).squeeze(-1)
            tk_vals, tk_ids = torch.topk(lps, k=min(top_k, lps.shape[-1]), dim=-1)
        pieces = [tokenizer.decode([tid], skip_special_tokens=False) for tid in tids]
        positions = [
            {
                "target_id": int(tids[p + 1]), "target_token": pieces[p + 1], "target_logprob": float(tgt_lps[p].item()),
                # Store [id, logprob, token_str] so both ID-keyed and OpenAI chat token-string logprobs match.
                "topk": [[int(tk_ids[p, k].item()), float(tk_vals[p, k].item()), tokenizer.decode([int(tk_ids[p, k].item())], skip_special_tokens=False)] for k in range(tk_vals.shape[-1])],
            }
            for p in range(len(tids) - 1)
        ]
        sequences.append({"id": item["id"], "text": tokenizer.decode(tids, skip_special_tokens=False), "token_ids": tids, "positions": positions})
    return {"schema_version": 1, "teacher_model": teacher_model, "dtype": "bfloat16", "max_eval_tokens": max_eval_tokens, "top_k": top_k, "sequences": sequences}


def _extract_top_map(raw: Any) -> tuple[dict[str, float], dict[int, float]]:
    by_tok: dict[str, float] = {}
    by_id: dict[int, float] = {}
    if isinstance(raw, list):
        for e in raw:
            if isinstance(e, dict) and isinstance(e.get("logprob"), (int, float)):
                if isinstance(e.get("token"), str):
                    by_tok[e["token"]] = float(e["logprob"])
                if isinstance(e.get("token_id"), int):
                    by_id[int(e["token_id"])] = float(e["logprob"])
    elif isinstance(raw, dict):
        by_tok = {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    return by_tok, by_id


def query_student_logprobs(server_url: str, endpoint: str, model_id: str, text: str, top_k: int, timeout_sec: float) -> list[dict[str, Any]]:
    if endpoint == "completions":
        path, payload = "/v1/completions", {"model": model_id, "prompt": text, "max_tokens": 0, "temperature": 0.0, "echo": True, "logprobs": top_k}
    else:
        path = "/v1/chat/completions"
        payload = {"model": model_id, "messages": [{"role": "user", "content": chunk_content(text)}], "max_completion_tokens": 1, "temperature": 0.0, "logprobs": True, "top_logprobs": top_k}
    try:
        doc = post_json(server_url, path, payload, timeout_sec)
    except RuntimeError as exc:
        fail_closed(f"student server rejected logprob request: {exc}", code=1)

    choices = doc.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        fail_closed("student response missing 'choices'", code=1)
    choice0 = choices[0]
    logprobs = choice0.get("logprobs")

    if isinstance(logprobs, dict) and isinstance(logprobs.get("content"), list) and logprobs["content"]:
        items = logprobs["content"]
        start = 1 if isinstance(items[0], dict) and items[0].get("logprob") is None else 0
        out = []
        for idx, item in enumerate(items[start:], start=start):
            by_tok, by_id = _extract_top_map(item.get("top_logprobs") if isinstance(item, dict) else None)
            out.append({"token": str(item.get("token", "")), "logprob": _finite_lp(item.get("logprob") if isinstance(item, dict) else None, f"content[{idx}]"), "top_logprobs": by_tok, **({"by_id": by_id} if by_id else {})})
        return out

    if isinstance(logprobs, dict) and isinstance(logprobs.get("token_logprobs"), list):
        tok_lps, top_lps, tokens = logprobs["token_logprobs"], logprobs.get("top_logprobs") or [], logprobs.get("tokens") or []
        if len(tok_lps) < 2:
            fail_closed("student returned fewer than 2 token_logprobs entries", code=1)
        out = []
        for idx in range(1, len(tok_lps)):
            by_tok, by_id = _extract_top_map(top_lps[idx] if idx < len(top_lps) else None)
            out.append({"token": tokens[idx] if idx < len(tokens) else "", "logprob": _finite_lp(tok_lps[idx], f"token_logprobs[{idx}]"), "top_logprobs": by_tok, **({"by_id": by_id} if by_id else {})})
        return out

    prompt_lps = doc.get("prompt_logprobs") or choice0.get("prompt_logprobs")
    if isinstance(prompt_lps, list) and len(prompt_lps) >= 2:
        out = []
        for idx in range(1, len(prompt_lps)):
            entry = prompt_lps[idx]
            if not isinstance(entry, dict) or not entry:
                fail_closed(f"student returned empty prompt_logprobs[{idx}]", code=1)
            out.append({"by_id": {int(k): float(v["logprob"] if isinstance(v, dict) else v) for k, v in entry.items() if isinstance(v, (int, float)) or (isinstance(v, dict) and "logprob" in v)}})
        return out

    fail_closed("student response missing logprobs (`choices[0].logprobs.content`, `token_logprobs`, or `prompt_logprobs`)", code=1)


def load_student_logprobs_file(path: pathlib.Path) -> dict[str, list[dict[str, Any]]]:
    mapping: dict[str, list[dict[str, Any]]] = {}
    for ln, obj in read_jsonl(path):
        if "id" not in obj or "positions" not in obj:
            fail_closed(f"{path}:{ln} must contain 'id' and 'positions'")
        mapping[str(obj["id"])] = list(obj["positions"])
    return mapping


def _normalized_kl_and_top1(t_topk: list[list[Any]], s_pos: dict[str, Any]) -> tuple[float, bool] | None:
    if not t_topk:
        return None
    s_by_id = {int(k): float(v) for k, v in s_pos["by_id"].items()} if isinstance(s_pos.get("by_id"), dict) and s_pos["by_id"] else (
        {int(e[0]): float(e[1]) for e in s_pos["topk"]} if isinstance(s_pos.get("topk"), list) and s_pos["topk"] else None
    )
    s_by_tok, extra_id = _extract_top_map(s_pos.get("top_logprobs"))
    s_by_id = s_by_id if s_by_id is not None else (extra_id or None)
    if s_by_id is not None:
        t_keys, s_map = [int(e[0]) for e in t_topk], dict(s_by_id)
    elif s_by_tok and all(len(e) >= 3 for e in t_topk):
        t_keys, s_map = [str(e[2]) for e in t_topk], dict(s_by_tok)
    else:
        return None

    t_lps = [float(e[1]) for e in t_topk]
    fallback = min(s_map.values()) - 1.0
    s_lps = [s_map.get(k, fallback) for k in t_keys]
    # Renormalize BOTH p (teacher) and q (student) over shared top-k support: sum(p_i * log(p_i / q_i)).
    m_t, m_s = max(t_lps), max(s_lps)
    p_raw = [math.exp(x - m_t) for x in t_lps]
    q_raw = [math.exp(x - m_s) for x in s_lps]
    z_p, z_q = sum(p_raw), sum(q_raw)
    if z_p <= 0.0 or z_q <= 0.0:
        return None
    log_zp, log_zq = m_t + math.log(z_p), m_s + math.log(z_q)
    kl = sum((pr / z_p) * ((tl - log_zp) - (sl - log_zq)) for pr, tl, sl in zip(p_raw, t_lps, s_lps) if pr > 0.0)
    return max(0.0, kl), max(s_map.items(), key=lambda kv: kv[1])[0] == t_keys[0]


def evaluate_sequence(teacher_seq: dict[str, Any], student_positions: list[dict[str, Any]]) -> dict[str, Any]:
    t_positions: list[dict[str, Any]] = teacher_seq["positions"]
    if len(student_positions) != len(t_positions):
        fail_closed(f"token count mismatch on '{teacher_seq['id']}': teacher={len(t_positions)}, student={len(student_positions)}", code=1)

    t_nll_sum = s_nll_sum = kl_sum = max_diff = 0.0
    kl_positions = top1_matches = 0
    for idx, (t_pos, s_pos) in enumerate(zip(t_positions, student_positions)):
        t_tid, t_lp = int(t_pos["target_id"]), _finite_lp(t_pos["target_logprob"], f"{teacher_seq['id']}[{idx}].teacher")
        s_lp = _finite_lp(s_pos.get("target_logprob", s_pos.get("logprob", (s_pos.get("by_id") or {}).get(t_tid))), f"{teacher_seq['id']}[{idx}].student(tid={t_tid})")
        t_nll_sum += -t_lp
        s_nll_sum += -s_lp
        max_diff = max(max_diff, abs(s_lp - t_lp))
        if (kl_res := _normalized_kl_and_top1(t_pos["topk"], s_pos)) is not None:
            kl_sum += kl_res[0]
            top1_matches += int(kl_res[1])
            kl_positions += 1

    n = len(t_positions)
    t_nll, s_nll = t_nll_sum / n, s_nll_sum / n
    return {
        "id": teacher_seq["id"], "scored_tokens": n, "teacher_nll": t_nll, "student_nll": s_nll, "delta_nll": s_nll - t_nll,
        "kl_topk_mean": (kl_sum / kl_positions) if kl_positions > 0 else None, "kl_positions": kl_positions,
        "top1_agreement": (top1_matches / kl_positions) if kl_positions > 0 else None, "max_abs_logprob_diff": max_diff,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Teacher-forced NLL & KL parity gate vs official HF Qwen4 BF16 teacher.")
    p.add_argument("--tier", choices=("A", "B"), required=True)
    p.add_argument("--prompts-file", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--server-url", default=None)
    p.add_argument("--student-logprobs", type=pathlib.Path, default=None)
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--logprob-endpoint", choices=("chat", "completions"), default="chat")
    p.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--teacher-cache", type=pathlib.Path, default=None)
    p.add_argument("--save-teacher-cache", type=pathlib.Path, default=None)
    p.add_argument("--dump-teacher-only", action="store_true")
    p.add_argument("--max-eval-tokens", type=int, required=True)
    p.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p.add_argument("--max-kl", type=float, default=None)
    p.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not (2 <= args.max_eval_tokens <= MODEL_MAX_POSITIONS) or args.top_k < 1 or args.timeout_sec <= 0.0:
        fail_closed("invalid --max-eval-tokens, --top-k, or --timeout-sec")
    if args.dump_teacher_only and args.save_teacher_cache is None:
        fail_closed("--dump-teacher-only requires --save-teacher-cache")
    if not args.dump_teacher_only and args.server_url is None and args.student_logprobs is None:
        fail_closed("specify --server-url or --student-logprobs (or --dump-teacher-only)")

    prompts, corpus_sha = load_prompts(args.prompts_file)
    if args.teacher_cache is not None:
        oracle = read_json(args.teacher_cache, "teacher cache")
        if oracle.get("corpus_sha256") != corpus_sha:
            fail_closed(f"teacher cache corpus_sha256 mismatch ({oracle.get('corpus_sha256')} != {corpus_sha})")
    else:
        oracle = compute_bf16_teacher_oracle(args.teacher_model, prompts, args.max_eval_tokens, args.top_k)
        oracle["corpus_sha256"] = corpus_sha
        if args.save_teacher_cache is not None:
            write_json(args.save_teacher_cache, oracle)
    if args.dump_teacher_only:
        return 0

    offline = load_student_logprobs_file(args.student_logprobs) if args.student_logprobs else None
    seq_results = []
    for t_seq in oracle["sequences"]:
        sid = str(t_seq["id"])
        if offline is not None:
            if sid not in offline:
                fail_closed(f"student logprobs missing sequence '{sid}'", code=1)
            s_pos = offline[sid]
        else:
            assert args.server_url is not None
            s_pos = query_student_logprobs(args.server_url, args.logprob_endpoint, args.model, t_seq["text"], args.top_k, args.timeout_sec)
        seq_results.append(evaluate_sequence(t_seq, s_pos))

    total_toks = sum(r["scored_tokens"] for r in seq_results)
    if total_toks == 0:
        fail_closed("zero scored tokens evaluated", code=1)
    t_nll = sum(r["teacher_nll"] * r["scored_tokens"] for r in seq_results) / total_toks
    s_nll = sum(r["student_nll"] * r["scored_tokens"] for r in seq_results) / total_toks
    delta_nll = s_nll - t_nll
    kl_pos = sum(r["kl_positions"] for r in seq_results)
    kl_mean = (sum((r["kl_topk_mean"] or 0.0) * r["kl_positions"] for r in seq_results) / kl_pos) if kl_pos > 0 else None
    top1 = (sum((r["top1_agreement"] or 0.0) * r["kl_positions"] for r in seq_results) / kl_pos) if kl_pos > 0 else None
    nll_gate = PUBLISHED_TIER_NLL_GATES[args.tier]
    nll_ok = delta_nll <= nll_gate
    kl_ok = True if args.max_kl is None else (kl_mean is not None and kl_mean <= args.max_kl)
    overall = nll_ok and kl_ok

    report = {
        "schema_version": 1, "timestamp_utc": utc_stamp(), "status": "passed" if overall else "failed",
        "tier": args.tier, "published_delta_nll_gate": nll_gate, "max_kl_gate": args.max_kl,
        "teacher_model": oracle.get("teacher_model", args.teacher_model), "student_model": args.model,
        "server_url": args.server_url, "corpus_sha256": corpus_sha, "total_scored_tokens": total_toks,
        "teacher_nll": t_nll, "student_nll": s_nll, "delta_nll": delta_nll,
        "kl_topk_mean": kl_mean, "top1_agreement": top1,
        "max_abs_logprob_diff": max(r["max_abs_logprob_diff"] for r in seq_results),
        "nll_gate_passed": nll_ok, "kl_gate_passed": kl_ok, "sequences": seq_results,
    }
    write_json(args.out, report)
    kl_s, t1_s = (f"{kl_mean:.6f}" if kl_mean is not None else "n/a"), (f"{top1:.4f}" if top1 is not None else "n/a")
    print(f"verify_teacher | tier={args.tier} | tokens={total_toks} | dNLL={delta_nll:+.6f} (<= +{nll_gate:.4f}) | kl={kl_s} | top1={t1_s} | {report['status']}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
