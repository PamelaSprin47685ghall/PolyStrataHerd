#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for Wave X67 DRW2S2 Step0 defer_moe_combine and DRW5 drw2_fused_prep wiring."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"


class MusaWaveX67Drw2Step0DeferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS_CPP.read_text(encoding="utf-8")

    def test_env_switch_default_off_and_fail_closed(self) -> None:
        m = re.search(
            r"bool\s+musa_drw2_defer_step0_enabled\(\)\s+noexcept\s*\{(.*?)\n\}",
            self.src,
            re.S,
        )
        self.assertIsNotNone(m, "musa_drw2_defer_step0_enabled() helper must exist")
        body = m.group(1)
        self.assertIn('std::getenv("HERD_MUSA_DRW2_DEFER_STEP0")', body)
        self.assertIn("if (!v || !v[0]) return false;", body)
        self.assertIn("if (v[0] == '0' && v[1] == '\\0') return false;", body)
        self.assertIn("if (v[0] == '1' && v[1] == '\\0') return true;", body)
        self.assertIn("std::fprintf(stderr,", body)
        self.assertIn("std::abort();", body)

    def test_drw2s2_step0_defer_and_0ulp_own_order(self) -> None:
        # Locate DRW2S2 function region up to DRW6 declaration.
        start = self.src.index("bool sym_pp_draft_rows1_step0_step1_fused_argmax") if "bool sym_pp_draft_rows1_step0_step1_fused_argmax" in self.src else self.src.index("// Wave X41-D (DRW2_M2_S1)") - 3000
        end = self.src.index("// Wave X41-D (DRW2_M2_S1)")
        drw2s2 = self.src[start:end]
        self.assertIn("const bool defer_step0 = musa_drw2_defer_step0_enabled() && !e->df2_ && !e->opt_.dump;", drw2s2)
        self.assertIn("g_allow_defer_moe_combine = defer_step0;", drw2s2)
        # When defer_step0 is ON, gr_read must run before copying own from e->r_.
        on_block = re.search(r"if \(defer_step0\) \{(.*?)\} else \{", drw2s2, re.S)
        self.assertIsNotNone(on_block, "defer_step0 branch must guard gr_read before own copy")
        blk = on_block.group(1)
        gr_pos = blk.index("e->gr_read(e->d_hc_head_, e->r_")
        flush_pos = blk.index("flush_pending_moe_combine();")
        copy_pos = blk.index("cudaMemcpyAsync(own, e->r_")
        self.assertLess(gr_pos, flush_pos)
        self.assertLess(flush_pos, copy_pos)

    def test_drw5_fused_prep_and_defer_step0_wiring(self) -> None:
        start = self.src.index("wkey.push_back(0x44525735);")
        drw5 = self.src[start:start + 5000]
        self.assertIn("const bool drw5_opt_on = musa_drw2_defer_step0_enabled();", drw5)
        self.assertIn("herd_q4_drw2_prep_pair(e, il, pos_keep2)", drw5)
        self.assertIn("herd_q4_drw2_attend_row1(e, il, pos_next)", drw5)
        self.assertIn("const bool defer_step0 = drw5_opt_on && !e->df2_ && !e->opt_.dump;", drw5)
        self.assertIn("g_allow_defer_moe_combine = defer_step0;", drw5)
        on_block = re.search(r"if \(defer_step0\) \{(.*?)\} else \{", drw5, re.S)
        self.assertIsNotNone(on_block, "DRW5 defer_step0 branch must guard gr_read before own copy")
        blk = on_block.group(1)
        self.assertLess(
            blk.index("e->gr_read(e->d_hc_head_, e->r_"),
            blk.index("cudaMemcpyAsync(own, e->r_"),
        )

    def test_u3_experts_getenv_sites_preserved(self) -> None:
        matches = re.findall(r'std::getenv\("HERD_MUSA_U3_EXPERTS"\)', self.src)
        self.assertEqual(len(matches), 4, f"Expected 4 HERD_MUSA_U3_EXPERTS getenv sites, found {len(matches)}")


if __name__ == "__main__":
    unittest.main()
