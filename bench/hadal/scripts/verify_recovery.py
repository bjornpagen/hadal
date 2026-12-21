# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise an isolated Hadal server across disconnect, cache eviction and restore."""

import argparse
import json
import pathlib
import random
import re
import time
import urllib.request

from _common import DEFAULT_MODEL_ID, write_json
from needle_1m import ask

DIGITS = 786432


def restored(a, b, again, initial, pressure, final):
    # The template can be shared even when every digit is cold. An identical answer could be recomputed.
    return (all(x["prompt_tokens"] - x["cached_tokens"] >= DIGITS for x in (a, b))
            and again["cached_tokens"] >= DIGITS
            and a["observed_answer"] == again["observed_answer"]
            and a["prompt_tokens"] == again["prompt_tokens"] and a["output_tokens"] == again["output_tokens"]
            and pressure["parks"] > initial["parks"] and pressure["parked_bytes"] > initial["parked_bytes"]
            and final["restores"] > pressure["restores"] and final["restored_bytes"] > pressure["restored_bytes"])


def run(args):
    def status(name):
        with urllib.request.urlopen(args.server_url + "/status", timeout=10) as response:
            engine = json.load(response)["engine"]
        if name:
            write_json(args.out / (name + ".json"), engine)
        if engine["sources_sha256"] != args.sources_sha256:
            raise ValueError("wrong server checkpoint")
        return engine

    def idle(name):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            state = status(None)
            if state["queued"] == 0 and state["slots"] and all(s["phase"] == "vacant" for s in state["slots"]):
                write_json(args.out / (name + ".json"), state)
                return state["host_cache"]
            time.sleep(0.1)
        raise TimeoutError("server did not drain")

    idle("before")
    body = {"model": args.model, "messages": [{"role": "user", "content": "Count from 1 to 5000 in words."}],
            "temperature": 0, "reasoning_effort": "off", "max_completion_tokens": 4096, "stream": True}
    request = urllib.request.Request(args.server_url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    # Close the socket only after a text delta and a live decoding slot have both been observed.
    with urllib.request.urlopen(request, timeout=60) as response:
        if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected a live chat stream")
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                raise ValueError("generation already complete")
            chunk = json.loads(line[6:])
            choice, = chunk["choices"]
            if chunk["model"] != args.model or choice["finish_reason"] is not None:
                raise ValueError("unexpected chat response")
            if choice["delta"].get("content"):
                break
        else:
            raise ValueError("never saw a text delta")
        if sum(slot["phase"] == "decode" for slot in status("disconnect")["slots"]) != 1:
            raise ValueError("expected exactly one active decode slot")
    idle("drained")

    def query(label, seed):
        rng = random.Random(seed)
        key = f"HADAL-{rng.randrange(1, 10**12):012d}"
        # Two disjoint working sets must exceed device capacity without exceeding one request's context.
        digits = "".join(rng.choices("0123456789", k=DIGITS))
        result = ask(args, digits[:DIGITS // 2], key, digits[DIGITS // 2:])
        write_json(args.out / (label + ".json"), {"expected": key, **result})
        if result["observed_answer"] != key:
            raise ValueError(f"{label} failed exact retrieval")
        return result

    first = query("a", 11)
    initial = idle("after-a")
    second = query("b", 23)
    pressure = idle("after-b")
    replay = query("repeat-a", 11)
    final = idle("after-repeat")
    if not restored(first, second, replay, initial, pressure, final):
        raise ValueError("missing fresh prompts, matching continuation or measured park and restore")
    print("Observed disconnect recovery and matching greedy answer after host restore")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-url", required=True)
    parser.add_argument("--sources-sha256", required=True)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{64}", args.sources_sha256):
        parser.error("expected checkpoint SHA-256")
    args.model = DEFAULT_MODEL_ID
    args.server_url = args.server_url.rstrip("/")
    args.timeout_sec = 1800
    args.out.mkdir(parents=True, exist_ok=False)
    run(args)
