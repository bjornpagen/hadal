# SPDX-License-Identifier: AGPL-3.0-only
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "bench/hadal/scripts"))
from verify_recovery import DIGITS, restored


class Recovery(unittest.TestCase):
    def test_needs_transfers_and_reused_unchanged_answer(self):
        cold = dict(observed_answer="key", prompt_tokens=DIGITS + 80, cached_tokens=5, output_tokens=10)
        hot = dict(cold, cached_tokens=DIGITS + 79)
        before = dict(parks=1, parked_bytes=20, restores=0, restored_bytes=0)
        evicted = dict(before, parks=2, parked_bytes=40)
        after = dict(evicted, restores=1, restored_bytes=20)
        self.assertTrue(restored(cold, cold, hot, before, evicted, after))
        for bad in [cold, dict(hot, observed_answer="wrong"), dict(hot, output_tokens=11)]:
            self.assertFalse(restored(cold, cold, bad, before, evicted, after))
        self.assertFalse(restored(hot, cold, hot, before, evicted, after))
        self.assertFalse(restored(cold, cold, hot, before, before, after))
        self.assertFalse(restored(cold, cold, hot, before, evicted, evicted))


if __name__ == "__main__":
    unittest.main()
