#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Layer-by-layer golden-tensor dumper for Qwen4-35B-A3B Linux GPU bring-up (Phase 7.1)."""

from __future__ import annotations

import argparse
import hashlib
import pathlib
from typing import Any

from _common import DEFAULT_TEACHER_MODEL, MODEL_MAX_POSITIONS, fail_closed, fresh, utc_stamp, write_json

DEFAULT_PROMPT = "Explain Gated DeltaNet's recurrence in one concise sentence."
# Matches device/model.h df2_tap_layers.
DF2_TAP_LAYERS = (19, 23, 27, 31, 35)
CORE_HOOKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("embed", ("embed_tokens",)),
    ("layer0_gdn", ("layers.0.linear_attn",)),
    ("layer0_moe", ("layers.0.mlp",)),
    ("layer0_out", ("layers.0",)),
    ("layer1_ple", ("layers.1.ple",)),
    ("layer1_gdn", ("layers.1.linear_attn",)),
    ("layer1_moe", ("layers.1.mlp",)),
    ("layer1_out", ("layers.1",)),
    ("layer3_indexer", ("layers.3.self_attn.indexer",)),
    ("layer3_qsa", ("layers.3.self_attn",)),
    ("layer3_moe", ("layers.3.mlp",)),
    ("layer3_out", ("layers.3",)),
)


def _attr_path(obj: Any, dotted: str) -> Any | None:
    cur = obj
    for part in dotted.split("."):
        cur = cur[int(part)] if part.isdigit() and hasattr(cur, "__getitem__") else getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def _resolve_root(model: Any) -> Any:
    for cand in ("model.language_model", "language_model", "model"):
        if (root := _attr_path(model, cand)) is not None and hasattr(root, "layers"):
            return root
    fail_closed("cannot locate language_model root with `.layers` on loaded Hugging Face model")


def _first_tensor(obj: Any, torch: Any) -> Any | None:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if (t := _first_tensor(item, torch)) is not None:
                return t
    return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dump per-organ Qwen4-35B-A3B golden tensors (.safetensors or .npz).")
    p.add_argument("--model", default=DEFAULT_TEACHER_MODEL)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--include-mtp", action="store_true")
    p.add_argument("--include-dflash2", action="store_true")
    p.add_argument("--dflash2-model", default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    meta = args.out.with_suffix(args.out.suffix + ".meta.json")
    fresh(args.out)
    fresh(meta)
    if args.out.suffix not in (".safetensors", ".npz"):
        fail_closed(f"--out must end with .safetensors or .npz (got {args.out})")
    if not (2 <= args.max_tokens <= MODEL_MAX_POSITIONS):
        fail_closed(f"--max-tokens must be in [2, {MODEL_MAX_POSITIONS}]")
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        fail_closed(f"dump_golden.py requires `torch` and `transformers` ({exc})")

    load_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=load_dtype, device_map="auto", trust_remote_code=args.trust_remote_code)
    model.eval()
    root = _resolve_root(model)

    specs: list[tuple[str, Any, tuple[str, ...]]] = [(k, root, c) for k, c in CORE_HOOKS]
    if args.include_dflash2:
        specs.extend((f"df2_tap_l{l}", root, (f"layers.{l}.attn_hyper_connection", f"layers.{l}")) for l in DF2_TAP_LAYERS)
    if args.include_mtp:
        specs.append(("mtp_out", model, ("mtp.layers.0", "mtp")))

    captured: dict[str, Any] = {}
    handles = []
    for key, base, cands in specs:
        mod = next((m for c in cands if (m := _attr_path(base, c)) is not None), None)
        if mod is None:
            fail_closed(f"required golden-tensor submodule '{key}' not found (tried {', '.join(cands)})", code=1)
        handles.append(mod.register_forward_hook(lambda _m, _i, out, k=key: captured.__setitem__(k, t.detach().to(device="cpu", dtype=torch.float32).contiguous()) if (t := _first_tensor(out, torch)) is not None else None))

    token_ids: list[int] = list(tokenizer(args.prompt, add_special_tokens=True, truncation=True, max_length=args.max_tokens)["input_ids"])
    if len(token_ids) < 2:
        fail_closed("prompt tokenized to fewer than 2 tokens", code=1)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=model.device)
    try:
        with torch.no_grad():
            outputs = model(input_ids=input_ids)
    finally:
        for h in handles:
            h.remove()

    if missing := [key for key, _, _ in specs if key not in captured]:
        fail_closed(f"forward hooks did not fire for: {', '.join(missing)}", code=1)

    logits = outputs.logits[0].detach().to(device="cpu", dtype=torch.float32).contiguous()
    captured["input_ids"] = input_ids[0].detach().cpu().to(torch.int64).contiguous()
    captured["lm_head_logits"] = logits
    captured["top1_ids"] = logits.argmax(dim=-1).to(torch.int64).contiguous()

    if args.dflash2_model:
        df2 = AutoModelForCausalLM.from_pretrained(args.dflash2_model, torch_dtype=load_dtype, device_map="auto", trust_remote_code=args.trust_remote_code)
        df2.eval()
        with torch.no_grad():
            df2_out = df2(input_ids=input_ids.to(df2.device))
        if (df2_t := _first_tensor(getattr(df2_out, "logits", df2_out), torch)) is None:
            fail_closed("--dflash2-model forward produced no tensor output", code=1)
        captured["dflash2_out"] = df2_t.detach().to(device="cpu", dtype=torch.float32).contiguous()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix == ".safetensors":
        try:
            from safetensors.torch import save_file  # type: ignore[import-not-found]
        except ImportError as exc:
            fail_closed(f".safetensors output requires `safetensors` ({exc})")
        save_file(captured, str(args.out), metadata={"model": args.model, "dtype": args.dtype, "timestamp_utc": utc_stamp()})
    else:
        import numpy as np  # type: ignore[import-not-found]
        np.savez(args.out, **{k: v.numpy() for k, v in captured.items()})

    stats = {k: {"shape": list(t.shape), "dtype": str(t.dtype), "l2_norm": float(t.float().norm().item()), "abs_max": float(t.float().abs().max().item()), "sha256": hashlib.sha256(t.numpy().tobytes()).hexdigest()} for k, t in sorted(captured.items())}
    write_json(meta, {"schema_version": 1, "timestamp_utc": utc_stamp(), "model": args.model, "dtype": args.dtype, "prompt": args.prompt, "token_ids": token_ids, "tensors": stats})
    print(f"Dumped {len(captured)} golden tensors -> {args.out} (meta: {meta})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
