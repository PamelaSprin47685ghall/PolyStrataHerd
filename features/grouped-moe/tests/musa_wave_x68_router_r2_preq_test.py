#!/usr/bin/env python3
"""Wave X68-B unit test: HERD_MUSA_ROUTER_R2_PREQ fail-closed toggle & rows==2 bounds safety."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPACK = ROOT / "features/grouped-moe/src/imma_repack.hip"

class TestWaveX68RouterR2Preq(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(REPACK, "r", encoding="utf-8") as fh:
            cls.src = fh.read()

    def test_toggle_default_off_and_fail_closed(self):
        pat = re.compile(
            r"static inline bool musa_router_r2_preq_enabled\(\) noexcept \{.*?\n\}",
            re.DOTALL,
        )
        m = pat.search(self.src)
        self.assertIsNotNone(m, "musa_router_r2_preq_enabled() missing")
        body = m[0]
        self.assertIn('std::getenv("HERD_MUSA_ROUTER_R2_PREQ")', body)
        self.assertIn("if (!v || v[0] == '\\0') return false;", body)
        self.assertIn("if (v[0] == '0' && v[1] == '\\0') return false;", body)
        self.assertIn("if (v[0] == '1' && v[1] == '\\0') return true;", body)
        self.assertIn("FATAL: invalid HERD_MUSA_ROUTER_R2_PREQ=", body)
        self.assertIn("std::abort();", body)

    def test_dispatch_gate_includes_rows_eq_2(self):
        self.assertIn(
            "} else if ((rows >= 3 || (rows == 2 && musa_router_r2_preq_enabled())) && musa_router_preq_4c_enabled()) {",
            self.src,
        )

    def test_preq_r4_kernel_bounds_safe_for_rows_eq_2(self):
        idx = self.src.index("imma_u8_router_shgate_preq_r4_kernel(")
        kern = self.src[idx : idx + 10000]
        self.assertIn("static_assert(sizeof(sm) <= 2048", kern)
        self.assertIn("const int rem = min(4, rows - row_base);", kern)
        self.assertIn("if (blk < rows)", kern)
        self.assertIn("if (q_row < rows)", kern)
        self.assertIn("if (1 < rows)", kern)
        self.assertIn("if (2 < rows)", kern)
        self.assertIn("if (3 < rows)", kern)

if __name__ == "__main__":
    unittest.main()
