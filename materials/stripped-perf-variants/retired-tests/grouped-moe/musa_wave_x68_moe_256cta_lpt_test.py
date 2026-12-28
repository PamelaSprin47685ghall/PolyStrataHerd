#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for Wave X68 HERD_MUSA_MOE_256CTA_LPT (272 -> 256 CTA compaction)."""

from pathlib import Path
import random
import re
import unittest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"


def _parse_env(val):
    """Python mirror of imma_musa_moe_256cta_lpt_enabled() fail-closed logic."""
    if val is None or val == "" or val == "0":
        return False
    if val == "1":
        return True
    raise SystemExit("abort")


def _schedule_tiles(grid_x, grid_y, y_total):
    """Mirror kernel loop: for (by_tile = blockIdx.y; by_tile < y_total; by_tile += gridDim.y)."""
    out = []
    for bx in range(grid_x):
        for by in range(grid_y):
            by_tile = by
            while by_tile < y_total:
                out.append((bx, by_tile))
                by_tile += grid_y
    return out


def _dedup_plan(d_ids, n, rr, has_shared, grid_y, y_total):
    """Simulate active (a, eid, cnt, dst_tuple) work items for a given (grid_y, y_total)."""
    results = []
    for by in range(grid_y):
        by_tile = by
        while by_tile < y_total:
            a = (rr if by_tile == 0 else by_tile - 1) if has_shared else by_tile
            is_sh = has_shared and (by_tile == 0)
            if is_sh:
                results.append((a, -1, n, tuple(range(n))))
            else:
                tok = a >> 3
                slot = a & 7
                eid = d_ids[a]
                if eid >= 0:
                    first_in_tok = all(d_ids[tok * 8 + s] != eid for s in range(slot))
                    dup_prev = False
                    if first_in_tok:
                        dup_prev = any(d_ids[idx] == eid for idx in range(tok * 8))
                    if not dup_prev:
                        if first_in_tok:
                            dsts = [a]
                            for tn in range(tok + 1, n):
                                for s in range(8):
                                    if d_ids[tn * 8 + s] == eid:
                                        dsts.append(tn * 8 + s)
                                        break
                            results.append((a, eid, len(dsts), tuple(dsts)))
                        else:
                            results.append((a, eid, 1, (a,)))
            by_tile += grid_y
    return sorted(results)


class TestMoe256CtaLpt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text(encoding="utf-8")

    def test_env_toggle_contract_and_fail_closed(self):
        m = re.search(
            r"static inline bool imma_musa_moe_256cta_lpt_enabled\(\) noexcept \{(.*?)\n\}",
            self.src,
            re.S,
        )
        self.assertIsNotNone(m, "imma_musa_moe_256cta_lpt_enabled() not found")
        body = m.group(1)
        self.assertIn('std::getenv("HERD_MUSA_MOE_256CTA_LPT")', body)
        self.assertIn("if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;", body)
        self.assertIn("if (v[0] == '1' && v[1] == '\\0') return true;", body)
        self.assertIn("std::abort();", body)

        self.assertFalse(_parse_env(None))
        self.assertFalse(_parse_env(""))
        self.assertFalse(_parse_env("0"))
        self.assertTrue(_parse_env("1"))
        for bad in ("2", "true", "false", "yes", "01", "-1"):
            with self.assertRaises(SystemExit):
                _parse_env(bad)

    def test_kernel_loop_and_convergent_exits(self):
        gu_idx = self.src.index("imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(")
        gu_end = self.src.index("// Wave CDM-8A + Wave X8-B1:", gu_idx)
        gu = self.src[gu_idx:gu_end]

        self.assertIn("int sh_n_ff = 512, int y_total = 0)", gu)
        self.assertIn("for (int by_tile = int(blockIdx.y); by_tile < y_eff; by_tile += by_step)", gu)
        self.assertIn("if constexpr (!LPT_2TILE) return;", gu)
        self.assertIn("const bool ep_is_sh = HAS_SHARED && (by_tile == 0);", gu)
        self.assertNotIn("const bool ep_is_sh = HAS_SHARED && (int(blockIdx.y) == 0);", gu)
        self.assertNotIn("if (eid < 0) return;", gu)
        self.assertNotIn("if (!exp_base) return;", gu)
        self.assertIn("if (has_next_tile) __syncthreads();", gu)

        dn_idx = self.src.index("imma_u4_moe_decode_down_fw256_dedup_rN_inline_q512_kernel(")
        dn_end = self.src.index("// Wave M10-O2: Standalone SubR=2 U4 MoE Dedup Kernels", dn_idx)
        dn = self.src[dn_idx:dn_end]

        self.assertIn("int sh_n_ff = 512, int y_total = 0)", dn)
        self.assertIn("for (int by_tile = int(blockIdx.y); by_tile < y_eff; by_tile += by_step)", dn)
        self.assertIn("if constexpr (!LPT_2TILE) return;", dn)
        self.assertNotIn("if (eid < 0) return;", dn)
        self.assertNotIn("if (!exp_base) return;", dn)
        self.assertIn("if (has_next_tile) __syncthreads();", dn)

    def test_launch_sites_compact_only_when_enabled(self):
        self.assertIn("const int gy_gu = (use_256cta_lpt && run_sh_gu && y_gu == 17) ? 16 : y_gu;", self.src)
        self.assertIn("const int gy_dn = (use_256cta_lpt_dn && append_sh && y_dn == 17) ? 16 : y_dn;", self.src)
        self.assertIn("<<<dim3(16, gy_gu), 256, 0, st>>>", self.src)
        self.assertIn("<<<dim3(info.n_embd / 128, gy_dn), 256, 0, st>>>", self.src)
        self.assertEqual(self.src.count("imma_musa_moe_256cta_lpt_enabled()"), 4)

    def test_256_cta_grid_geometry_and_full_272_tile_bijection(self):
        tiles_base = _schedule_tiles(16, 17, 17)
        tiles_lpt = _schedule_tiles(16, 16, 17)

        self.assertEqual(len(tiles_base), 272)
        self.assertEqual(len(tiles_lpt), 272)
        self.assertEqual(len(set(tiles_lpt)), 272)
        self.assertEqual(set(tiles_lpt), set(tiles_base))
        # 256 CTAs is an exact multiple of 32 MPs (8 full waves, 0 tail)
        self.assertEqual((16 * 16) % 32, 0)
        self.assertEqual((16 * 16) // 32, 8)
        # blockIdx.y == 0 handles Shared (0) first then slot 15 (16)
        by0_tiles = [t[1] for t in tiles_lpt if t[0] == 0 and t[1] in (0, 16)]
        self.assertEqual(by0_tiles, [0, 16])

    def test_0ulp_equivalence_dedup_work_items(self):
        rng = random.Random(68)
        for _ in range(100):
            # Sample 16 expert IDs in small pool to trigger frequent cross-token duplicates
            d_ids = [rng.randint(0, 19) for _ in range(16)]
            # Occasionally include negative (invalid) slots
            if rng.random() < 0.2:
                d_ids[rng.randint(0, 15)] = -1
            base = _dedup_plan(d_ids, n=2, rr=16, has_shared=True, grid_y=17, y_total=17)
            lpt = _dedup_plan(d_ids, n=2, rr=16, has_shared=True, grid_y=16, y_total=17)
            self.assertEqual(lpt, base)


if __name__ == "__main__":
    unittest.main()
