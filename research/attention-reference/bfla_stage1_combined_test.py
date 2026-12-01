"""Add as bfla_stage1_combined_test.py; all traces are synthetic."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest

import bfla_stage1_combined as combined
import bfla_stage1_pair_test as source


class CombinedTest(unittest.TestCase):
    def setUp(self):
        self.fixture = source.Fixture("test_positive_and_cli")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.logs(legacy=True)
        self.root = self.fixture.base / "combined"
        self.root.mkdir()
        for arm, tag in ((self.fixture.n, "native"), (self.fixture.s, "observer")):
            out = (arm/"stdout").read_bytes().splitlines(keepends=True)
            err = (arm/"stderr").read_bytes().splitlines(keepends=True)
            body = [out[0], *err, *out[1:]]
            (self.root/(tag+".log")).write_bytes(b"".join(body))
            os.link(arm/"logits.bin", self.root/(tag+".f32"))
        (self.root/"exit.txt").write_bytes(b"0\n")

    def check(self, **kwargs):
        f = self.fixture
        return combined.verify(self.root, f.p, f.f, f.hp, f.hf,
                               **({"experts":source.N, "expected_fnv":source.FNV,
                                   "confirm_set_e_chain":True} | kwargs))

    def test_legacy_scope_exact_bytes(self):
        report = self.check()
        self.assertEqual(report["status"], "legacy-combined-diagnostic")
        self.assertFalse(report["formal_pass"])
        self.assertIsNone(report["child_exit_codes"])
        self.assertIsNone(report["combined_log_stream_provenance"])
        data = (self.root/"observer.log").read_bytes()
        self.assertEqual(report["combined_logs"]["stage1"]["sha256"], hashlib.sha256(data).hexdigest())

    def test_wrong_exit_or_missing_provenance(self):
        with self.assertRaisesRegex(ValueError, "caller must attest"):
            self.check(confirm_set_e_chain=False)
        (self.root/"exit.txt").write_bytes(b"1\n")
        with self.assertRaisesRegex(ValueError, "wrapper"):
            self.check()

    def test_out_of_order_marker_rejected(self):
        p = self.root/"observer.log"
        lines = p.read_bytes().splitlines(keepends=True)
        lines.insert(1, lines.pop())
        p.write_bytes(b"".join(lines))
        with self.assertRaises(ValueError):
            self.check()


if __name__ == "__main__":
    unittest.main()
