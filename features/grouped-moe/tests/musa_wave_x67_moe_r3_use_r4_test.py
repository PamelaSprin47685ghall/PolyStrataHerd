#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for Wave X67 HERD_MUSA_MOE_R3_USE_R4 fail-closed routing (n==3 -> R=4)."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IMMA_EXPERTS_HIP = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"

class MusaWaveX67MoeR3UseR4Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = IMMA_EXPERTS_HIP.read_text(encoding="utf-8")

    def test_env_switch_default_off_and_fail_closed(self) -> None:
        m = re.search(
            r"static\s+inline\s+bool\s+imma_musa_moe_r3_use_r4_enabled\(\)\s+noexcept\s*\{(.*?)\n\}",
            self.src,
            re.S,
        )
        self.assertIsNotNone(m, "imma_musa_moe_r3_use_r4_enabled() helper must exist")
        body = m.group(1)
        self.assertIn('std::getenv("HERD_MUSA_MOE_R3_USE_R4")', body)
        self.assertIn("if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;", body)
        self.assertIn("if (v[0] == '1' && v[1] == '\\0') return true;", body)
        self.assertIn("std::fprintf(stderr,", body)
        self.assertIn("std::abort();", body)

    def test_n3_routes_to_r4_only_when_opt_in_enabled(self) -> None:
        m = re.search(
            r"\}\s*else\s+if\s*\(n\s*==\s*3\s*&&\s*!imma_musa_moe_r3_use_r4_enabled\(\)\)\s*\{(.*?)\}\s*else\s+if\s*\(n\s*<=\s*4\)\s*\{(.*?)\}\s*else\s+if\s*\(n\s*<=\s*8\)\s*\{",
            self.src,
            re.S,
        )
        self.assertIsNotNone(m, "n==3 branch must gate on !imma_musa_moe_r3_use_r4_enabled() before n<=4")
        r3_blk, r4_blk = m.group(1), m.group(2)
        self.assertIn("imma_launch_moe_dedup_rN<3>(", r3_blk)
        self.assertIn("imma_try_launch_moe_compact_dedup<4>(", r4_blk)
        self.assertIn("imma_launch_moe_dedup_rN<4>(", r4_blk)

    def test_r4_compact_dedup_and_per32_accept_n3(self) -> None:
        compact_start = self.src.index("static inline bool imma_try_launch_moe_compact_dedup(")
        compact_body = self.src[compact_start:compact_start + 1500]
        self.assertIn("if (n < 3 || n > R || rr != n * 8) return false;", compact_body)

        per32_start = self.src.index("static inline bool imma_try_launch_moe_dedup_per32(")
        per32_body = self.src[per32_start:per32_start + 1500]
        self.assertIn("if (n <= 0 || n > R || rr <= 0 || rr > R * 8) return false;", per32_body)

if __name__ == "__main__":
    unittest.main()
