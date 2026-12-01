import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import p1_long_input as preflight


CLI = Path(preflight.__file__).resolve()


class LongInputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.prompt = self.folder / "prompt"
        self.forced = self.folder / "forced"
        self.forced_data = b"7," * 31 + b"7\n"
        self.forced.write_bytes(self.forced_data)

    @staticmethod
    def sha(data):
        return hashlib.sha256(data).hexdigest()

    def cli(self, p, count, raw, cap=524288):
        return subprocess.run(
            [sys.executable, str(CLI), "--prompt", str(p), "--forced", str(self.forced),
             "--prompt-count", str(count), "--forced-count", "32", "--prompt-sha256", raw,
             "--forced-sha256", self.sha(self.forced_data), "--context-cap", str(cap)],
            capture_output=True, text=True, timeout=15, check=False)

    def assert_invalid(self, result, message):
        self.assertEqual(result.returncode, 2, result)
        self.assertEqual(result.stdout, "", result)
        self.assertIn(message, result.stderr)

    def test_true_maximum_with_independent_parsed_digest(self):
        count = 524256
        raw = b"248319," * (count - 1) + b"0\n"
        self.prompt.write_bytes(raw)
        p_sha = self.sha(raw)
        result = self.cli(self.prompt, count, p_sha)
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads(result.stdout)
        self.assertEqual(receipt["total"], 524288)
        self.assertEqual(receipt["prompt"],
                         {"bytes": len(raw), "count": count, "raw_sha256": p_sha,
                          "ids_le32_sha256": self.sha(struct.pack("<I", 248319)*(count-1) + b"\x00"*4)})
        self.assertEqual(receipt["forced"]["ids_le32_sha256"], self.sha(struct.pack("<I", 7)*32))

    def test_one_over_refuses_before_open_or_output(self):
        # A nonexistent path distinguishes admission from a later read error.
        self.assert_invalid(self.cli(self.prompt, 524257, "0"*64), "524289 > 524288")
        self.assert_invalid(self.cli(self.prompt, 2, "0"*64, 524289), "context cap must")

    def test_canonical_grammar_and_range(self):
        for invalid, error in ((b"1,248320\n", "outside vocabulary"), (b"1,01\n", "noncanonical"),
                               (b"1,+1\n", "noncanonical"), (b"1,-1\n", "noncanonical"),
                               (b"1, 1\n", "noncanonical"), (b"1,1\r\n", "noncanonical"),
                               (b"10,1", "final LF"), (b"1,1\n\n", "noncanonical"),
                               (b"10,,\n", "expected 2 tokens"), (b"10,\xff\n", "noncanonical")):
            with self.subTest(invalid=invalid):
                self.prompt.write_bytes(invalid)
                self.assert_invalid(self.cli(self.prompt, 2, self.sha(invalid)), error)

    def test_exact_declared_count_and_raw_digest(self):
        raw = b"12345,67890\n"
        self.prompt.write_bytes(raw)
        self.assert_invalid(self.cli(self.prompt, 3, self.sha(raw)), "expected 3 tokens, found 2")
        self.assert_invalid(self.cli(self.prompt, 2, "0"*64), "differs from the declared digest")
        self.assert_invalid(self.cli(self.prompt, 2, "A"*64), "lowercase hex digits")

    def test_refuses_symlink_fifo_and_oversize_without_blocking(self):
        link, fifo = self.folder / "link", self.folder / "fifo"
        raw = b"1,2\n"
        self.prompt.write_bytes(raw)
        link.symlink_to(self.prompt)
        os.mkfifo(fifo)
        self.assert_invalid(self.cli(link, 2, self.sha(raw)), "prompt:")
        self.assert_invalid(self.cli(fifo, 2, self.sha(raw)), "expected a regular file")
        self.prompt.write_bytes(b"9"*100)
        self.assert_invalid(self.cli(self.prompt, 2, "0"*64), "file size incompatible")


if __name__ == "__main__":
    unittest.main()
