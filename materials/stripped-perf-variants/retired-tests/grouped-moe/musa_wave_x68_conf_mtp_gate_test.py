#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for Wave X68 HERD_MUSA_MTP_CONF_MIN_PROB fail-closed confidence gate."""

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"


class MusaWaveX68ConfMtpGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS_CPP.read_text(encoding="utf-8")

    def _extract_parser_lambda(self) -> str:
        m = re.search(
            r"static const float b2_mtp_conf_min_prob = (\[\]\(\) noexcept -> float \{.*?\n    \}\(\);)",
            self.src,
            re.S,
        )
        self.assertIsNotNone(m, "b2_mtp_conf_min_prob parser lambda must exist in seams.cpp")
        return m.group(1)

    def test_env_parser_static_contract(self) -> None:
        body = self._extract_parser_lambda()
        self.assertIn('std::getenv("HERD_MUSA_MTP_CONF_MIN_PROB")', body)
        self.assertIn("return 0.0f;", body)
        self.assertIn("std::strtof(v, &end)", body)
        self.assertIn("!std::isfinite(parsed)", body)
        self.assertIn("!(parsed > 0.0f && parsed <= 1.0f)", body)
        self.assertIn("FATAL: invalid HERD_MUSA_MTP_CONF_MIN_PROB", body)
        self.assertIn("std::abort();", body)

    def test_env_parser_runtime_behavior(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not cxx:
            self.skipTest("No host C++ compiler available")
        lambda_src = self._extract_parser_lambda()
        driver = f"""#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>

int main() {{
    static const float b2_mtp_conf_min_prob = {lambda_src}
    std::printf("%.6f\\n", b2_mtp_conf_min_prob);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "test_parse.cpp"
            exe = Path(td) / "test_parse"
            cpp.write_text(driver, encoding="utf-8")
            comp = subprocess.run([cxx, "-std=c++17", "-O2", str(cpp), "-o", str(exe)], capture_output=True, text=True)
            self.assertEqual(comp.returncode, 0, f"compile failed: {comp.stderr}")

            def run_case(val):
                env = os.environ.copy()
                if val is None:
                    env.pop("HERD_MUSA_MTP_CONF_MIN_PROB", None)
                else:
                    env["HERD_MUSA_MTP_CONF_MIN_PROB"] = val
                return subprocess.run([str(exe)], env=env, capture_output=True, text=True)

            # Default OFF cases
            for v in (None, "", "0"):
                r = run_case(v)
                self.assertEqual(r.returncode, 0, f"unexpected fail for {v!r}: {r.stderr}")
                self.assertEqual(r.stdout.strip(), "0.000000", f"expected 0.0f for {v!r}")

            # Valid active thresholds in (0.0, 1.0]
            for v, expected in (("0.35", 0.35), ("1", 1.0), ("1.0", 1.0), ("0.001", 0.001)):
                r = run_case(v)
                self.assertEqual(r.returncode, 0, f"unexpected fail for {v!r}: {r.stderr}")
                self.assertAlmostEqual(float(r.stdout.strip()), expected, places=5)

            # Fail-closed invalid cases must abort with FATAL
            for v in ("-0.1", "1.01", "2", "0.0", "nan", "inf", "-inf", "abc", "0.5x", " 0.5", "0.5 "):
                r = run_case(v)
                self.assertNotEqual(r.returncode, 0, f"expected abort for {v!r}")
                self.assertIn("FATAL", r.stderr, f"expected FATAL stderr for {v!r}, got {r.stderr!r}")

    def test_b2_g1_pick_gate_and_downstream_consistency(self) -> None:
        fused_idx = self.src.index("g_next = e1->h_picks_[dr0_dst].token;")
        # Search in the DRW2S2/DRFT2/fallback block
        blk_start = self.src.index("if (fused_2step_ok) {", fused_idx)
        blk_end = self.src.index("++rounds_done;", blk_start)
        blk = self.src[blk_start:blk_end]

        # Fused path drops g_next2 when step-0 or step-1 prob < threshold
        self.assertIn("const float p0 = e1->h_picks_[dr0_dst].prob;", blk)
        self.assertIn("const float p1 = e1->h_picks_[kDr1Dst].prob;", blk)
        self.assertIn("if (p0 < b2_mtp_conf_min_prob || p1 < b2_mtp_conf_min_prob)", blk)
        self.assertIn("g_next2 = -1;", blk)

        # Fallback path checks dr0_prob before launching step-1 and dr1 prob after wait
        self.assertIn("dr0_prob = e1->h_picks_[dr0_dst].prob;", blk)
        self.assertIn("conf_ok_dr0 = (b2_mtp_conf_min_prob <= 0.0f) || (dr0_prob >= b2_mtp_conf_min_prob);", blk)
        self.assertIn("e1->h_picks_[kDr1Dst].prob < b2_mtp_conf_min_prob", blk)

        # Downstream wlen & suffix extension consistency
        after_start = self.src.index("if (!want_next_cur) break;", blk_end)
        after = self.src[after_start:after_start + 1200]
        self.assertIn("S[size_t(cur)].toks[2] = (g_next >= 0 && g_next2 >= 0) ? g_next2 : 0;", after)
        self.assertIn("if (g_next2 >= 0)", after)
        self.assertIn("S[size_t(cur)].mtp_wlen = next_wlen;", after)
        self.assertIn("else if (b2_suffix_mtp_ready && g_next >= 0 && g_next2 < 0)", after)
        self.assertIn("S[size_t(cur)].wlen = next_wlen;", after)

    def test_u3_experts_getenv_sites_preserved(self) -> None:
        matches = re.findall(r'std::getenv\("HERD_MUSA_U3_EXPERTS"\)', self.src)
        self.assertEqual(len(matches), 4, f"Expected 4 HERD_MUSA_U3_EXPERTS getenv sites, found {len(matches)}")


if __name__ == "__main__":
    unittest.main()
