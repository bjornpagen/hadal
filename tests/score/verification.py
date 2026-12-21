# SPDX-License-Identifier: AGPL-3.0-only
"""Host-only checks of corpus identity, scorer framing, score gates and ledger planning."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "bench/hadal/scripts"
sys.path.insert(0, str(SCRIPTS))
import score_student as student
import verify_teacher as verify


class Verification(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        corpus = self.root / "prompt.jsonl"
        corpus.write_text('{"id":"a","token_ids":[1,3,7]}\n')
        self.teacher = self.root / "teacher.json"
        self.scores = self.root / "student.json"
        self.args = ["--prompts-file", str(corpus), "--teacher-cache", str(self.teacher)]
        self.teacher.write_text(json.dumps({
            "schema_version": 2, "model": verify.DEFAULT_TEACHER_MODEL, "tier": "BF16", "top_k": 2,
            "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
            "sequences": {"a": [[[2, -1], [3, -4]], [[5, -1.5], [9, -2], [7, -2.5]]]},
        }))

    def score(self):
        def native_double(command, stdout, check):
            self.assertEqual(struct.unpack("<11I", command[-1].read_bytes()), (3, 1, 3, 7, 2, 2, 3, 3, 5, 7, 9))
            stdout.write(b"ab" * 32 + b"\n2 -1\n3 -4\n5 -1.5\n7 -2.5\n9 -2\n")
            return subprocess.CompletedProcess(command, 0)

        argv = ["score_student.py", *self.args, "--scorer", "double", "--image", "unused", "--out", str(self.scores)]
        with patch.object(sys, "argv", argv), patch.object(subprocess, "run", native_double):
            self.assertEqual(student.main(), 0)

    def compare(self, name, k=2, sources="ab" * 32):
        report = self.root / name
        argv = ["verify_teacher.py", *self.args, "--student-logprobs", str(self.scores), "--tier", "A",
                "--sources-sha256", sources, "--max-kl", "0", "--top-k", str(k), "--out", str(report)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = verify.main()
        return result, json.loads(report.read_text())

    def test_full_support(self):
        self.score()
        code, report = self.compare("baseline")
        self.assertEqual((code, report["kl_positions"], report["kl_topk_mean"], report["delta_nll"]), (0, 2, 0, 0))
        for kwargs in ({"name": "baseline"}, {"name": "width", "k": 3}, {"name": "image", "sources": "cd" * 32}):
            with self.assertRaises(SystemExit):
                self.compare(**kwargs)
        # Keep both target probabilities identical. Only a non-target top-k score disappears.
        reduced = json.loads(self.scores.read_text())
        reduced["sequences"]["a"][1].pop()
        self.scores.write_text(json.dumps(reduced))
        code, report = self.compare("missing")
        self.assertEqual((code, report["kl_positions"], report["kl_topk_mean"], report["delta_nll"]), (1, 1, None, 0))

    def test_refusals(self):
        for row in ([[2, 0], [2, -2]], [[2, 0], [3, 0]], [[3, 0]], [[2, float("nan")]]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                verify.read_row(row, 2, "invalid")

    def test_smoke(self):
        prompts = verify.load_prompts(ROOT / "bench/score/smoke.jsonl", 2048)
        raw = (ROOT / "data/tokenizer/fixtures/encode.fix").read_bytes()
        magic, version, count = struct.unpack_from("<8sII", raw)
        self.assertEqual((magic, version), (b"gzqwnenc", 1))
        offset = 16
        for index in range(count):
            _, size, tokens = struct.unpack_from("<III", raw, offset)
            offset += 12 + (size + 3) // 4 * 4
            key = f"encode-{index}"
            if key in prompts:
                self.assertEqual(tuple(prompts.pop(key)), struct.unpack_from(f"<{tokens}I", raw, offset))
            offset += 4 * tokens
        self.assertFalse(prompts)

    def test_crossing(self):
        smoke = verify.load_prompts(ROOT / "bench/score/smoke.jsonl", 2048)
        path = ROOT / "bench/score/crossing.jsonl"
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            verify.load_prompts(path, 2048)
        crossing = verify.load_prompts(path, 2415)
        self.assertEqual(crossing, {"smoke-x5": [i for ids in smoke.values() for i in ids] * 5})
        self.assertEqual(len(crossing["smoke-x5"]) - 1 - 2048, 366)

    def test_dry_run(self):
        out = self.root / "ledger"
        command = ["bash", SCRIPTS / "run_world_record_ledger.sh", "--server", "127.0.0.1:8080", "--dry-run",
                   "--skip-oc-jitter", "--teacher-max-tokens", "2048", "--teacher-prompts", "corpus", "--teacher-cache",
                   "teacher", "--student-logprobs", "scores", "--max-kl", "0", "--out-dir", out, "--tier"]
        plan = subprocess.run([*command, "A"], capture_output=True, text=True, check=True)
        self.assertIn("--max-eval-tokens 2048", plan.stdout)
        self.assertNotEqual(subprocess.run([*command, "B"], capture_output=True).returncode, 0)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
