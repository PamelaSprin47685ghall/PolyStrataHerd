#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X65 D1: True-IMMA teacher-forced KL linkage & HERD_ALLOW_IMMA_WITH_DUMP gate tests."""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CMAKE = ROOT / "CMakeLists.txt"
SEAMS = ROOT / "features/grouped-moe" / "src" / "seams.cpp"

CMAKE_RAW = CMAKE.read_text(encoding="utf-8", errors="strict")
SEAMS_RAW = SEAMS.read_text(encoding="utf-8", errors="strict")


def extract_allow_fn(src: str) -> str:
    start = src.find("bool allow_imma_with_dump() noexcept {")
    assert start >= 0, "allow_imma_with_dump() not found"
    end = src.find("inline bool dump_blocks_imma(", start)
    assert end > start, "dump_blocks_imma() not found after allow_imma_with_dump()"
    end2 = src.find("\n}\n", end)
    assert end2 > end, "closing brace of dump_blocks_imma() not found"
    return src[start:end2 + 3]


class WaveX65TrueImmaKlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="x65_true_imma_kl_")
        cls.tmpdir = Path(cls.tmp.name)
        extracted = extract_allow_fn(SEAMS_RAW)
        cpp = (
            "#include <cstdio>\n#include <cstdlib>\n\n"
            "struct FakeOpt { bool dump; };\n"
            "struct Engine { FakeOpt opt_; };\n\n"
            + extracted
            + "\nint main(int argc, char** argv) {\n"
            "  const bool dump = (argc > 1 && argv[1][0] == '1');\n"
            "  Engine e{{dump}};\n"
            "  const bool allow = allow_imma_with_dump();\n"
            "  const bool blocks = dump_blocks_imma(&e);\n"
            '  std::printf("%d,%d\\n", allow ? 1 : 0, blocks ? 1 : 0);\n'
            "  return 0;\n}\n"
        )
        src_p = cls.tmpdir / "harness.cpp"
        cls.exe = cls.tmpdir / "harness"
        src_p.write_text(cpp, encoding="utf-8")
        r = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(cls.exe)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"compile failed: {r.stderr}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _eval(self, val, dump: bool = True):
        env = os.environ.copy()
        env.pop("HERD_ALLOW_IMMA_WITH_DUMP", None)
        if val is not None:
            env["HERD_ALLOW_IMMA_WITH_DUMP"] = val
        return subprocess.run(
            [str(self.exe), "1" if dump else "0"],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_01_cmake_links_grouped_moe_for_poly_logits_dump(self) -> None:
        m = re.search(
            r"herd_attach_features\(\s*poly_logits_dump\s+MODULES\s+([^\n)]+)",
            CMAKE_RAW,
        )
        self.assertIsNotNone(m, "herd_attach_features(poly_logits_dump ...) missing")
        tokens = m.group(1).split()
        self.assertIn("grouped-moe", tokens)
        self.assertIn("turboquant-kv", tokens)
        self.assertIn("yarn-rope", tokens)
        self.assertIn("leapquant-v3", tokens)
        self.assertIn("OPTIONAL", tokens)

    def test_02_default_off_and_explicit_on(self) -> None:
        for off_val in (None, "", "0"):
            r_true = self._eval(off_val, dump=True)
            self.assertEqual(r_true.returncode, 0, r_true.stderr)
            self.assertEqual(r_true.stdout.strip(), "0,1")
            r_false = self._eval(off_val, dump=False)
            self.assertEqual(r_false.returncode, 0, r_false.stderr)
            self.assertEqual(r_false.stdout.strip(), "0,0")
        r_on_dump = self._eval("1", dump=True)
        self.assertEqual(r_on_dump.returncode, 0, r_on_dump.stderr)
        self.assertEqual(r_on_dump.stdout.strip(), "1,0")
        r_on_nodump = self._eval("1", dump=False)
        self.assertEqual(r_on_nodump.returncode, 0, r_on_nodump.stderr)
        self.assertEqual(r_on_nodump.stdout.strip(), "1,0")

    def test_03_invalid_values_fail_closed(self) -> None:
        for bad in ("2", "true", "yes", "10", "01", " "):
            r = self._eval(bad, dump=True)
            self.assertNotEqual(r.returncode, 0, f"expected abort for {bad!r}")
            self.assertIn("invalid HERD_ALLOW_IMMA_WITH_DUMP", r.stderr)

    def test_04_seams_gate_sites_and_u3_lock(self) -> None:
        self.assertEqual(SEAMS_RAW.count('std::getenv("HERD_ALLOW_IMMA_WITH_DUMP")'), 1)
        self.assertEqual(SEAMS_RAW.count("!dump_blocks_imma(e)"), 8)
        self.assertEqual(SEAMS_RAW.count("|| dump_blocks_imma(e) ||"), 1)
        self.assertEqual(SEAMS_RAW.count('std::getenv("HERD_MUSA_U3_EXPERTS")'), 4)
        self.assertNotIn("google.com", CMAKE_RAW)
        self.assertNotIn("google.com", SEAMS_RAW)


if __name__ == "__main__":
    unittest.main()
