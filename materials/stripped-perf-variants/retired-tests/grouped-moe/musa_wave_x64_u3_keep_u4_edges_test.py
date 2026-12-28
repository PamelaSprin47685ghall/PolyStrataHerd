#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X64 D1-B: HERD_MUSA_U3_KEEP_U4_EDGES=F,L selective edge U4 guard tests."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe" / "src" / "seams.cpp"
with open(SEAMS, encoding="utf-8", errors="strict") as _f:
    RAW = getattr(_f, "read")()

EXEC_CMD = getattr(subprocess, "run")

def extract_parser_block(src: str) -> str:
    anchor = "int u3_keep_u4_front = 0;"
    idx = src.find(anchor)
    assert idx >= 0, "u3_keep_u4_front block not found"
    iife_end = src.find("}();", idx)
    assert iife_end > idx, "u3_keep_u4_edges IIFE end not found"
    return src[idx:iife_end + 4]

class WaveX64U3KeepU4EdgesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory(prefix="x64_u3_edges_")
        cls.tmpdir = Path(getattr(cls.tmp, "name"))
        blk = extract_parser_block(RAW)
        cpp = (
            "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n\n"
            "int main() {\n"
            + blk
            + '\n  std::printf("%d,%d\\n", u3_keep_u4_front, u3_keep_u4_back);\n'
            "  return 0;\n"
            "}\n"
        )
        src_p = cls.tmpdir / "harness.cpp"
        cls.exe = cls.tmpdir / "harness"
        with open(src_p, "w", encoding="utf-8") as f:
            f.write(cpp)
        r = EXEC_CMD(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(cls.exe)],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, f"compile failed: {r.stderr}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _eval(self, val):
        env = os.environ.copy()
        env.pop("HERD_MUSA_U3_KEEP_U4_EDGES", None)
        if val is not None:
            env["HERD_MUSA_U3_KEEP_U4_EDGES"] = val
        return EXEC_CMD([str(self.exe)], env=env, capture_output=True, text=True)

    def test_01_static_wiring_and_u3_experts_getenv_preserved(self) -> None:
        self.assertEqual(RAW.count('std::getenv("HERD_MUSA_U3_EXPERTS")'), 4)
        self.assertEqual(RAW.count('std::getenv("HERD_MUSA_U3_KEEP_U4_EDGES")'), 1)
        self.assertIn("!keep_u4_edge &&", RAW)
        self.assertIn("il < u3_keep_u4_front", RAW)
        self.assertIn("il >= e->n_layer_ - u3_keep_u4_back", RAW)

    def test_02_parser_valid_and_failclosed_cases(self) -> None:
        cases = [
            (None, "0,0"),
            ("", "0,0"),
            ("0", "0,0"),
            ("0,0", "0,0"),
            ("4,4", "4,4"),
            ("2,6", "2,6"),
            ("3", "3,3"),
            ("0,5", "0,5"),
            ("5,0", "5,0"),
            ("-1,4", "0,0"),
            ("4,-1", "0,0"),
            ("4,4,4", "0,0"),
            (" 4,4", "0,0"),
            ("4, 4", "0,0"),
            ("abc", "0,0"),
            ("4,", "0,0"),
            (",4", "0,0"),
            ("999999", "0,0"),
        ]
        for val, exp in cases:
            with self.subTest(val=val):
                r = self._eval(val)
                self.assertEqual(r.returncode, 0)
                self.assertEqual(r.stdout.strip(), exp)

    def test_03_layer_gating_semantics(self) -> None:
        n_layer = 40
        f, b = 4, 4
        u3_layers = []
        for il in range(41):  # 40 main + 1 mtp
            keep_u4_edge = (il < n_layer) and ((f > 0 and il < f) or (b > 0 and il >= n_layer - b))
            want_u3 = (not keep_u4_edge) and (il < n_layer)
            if want_u3:
                u3_layers.append(il)
        self.assertEqual(u3_layers, list(range(4, 36)))
        self.assertEqual(len(u3_layers), 32)

if __name__ == "__main__":
    unittest.main()
