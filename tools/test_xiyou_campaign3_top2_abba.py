#!/usr/bin/env python3
"""Unit tests for tools/xiyou_campaign3_top2_abba.py (CPU-only)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import xiyou_campaign3_top2_abba as c3  # noqa: E402

class TestCampaign3Top2Abba(unittest.TestCase):
    def test_parse_lmhead_us_from_herd_graph_ct(self) -> None:
        log = (
            "[herd-graph-ct] dev=0 total_ms=5.120 empty_node_us=2.10 "
            "per_gdn_us(gr0=1.0 gdn=35.0 gr1=1.0 rt=2.0 moe=10.0 sum=49.0) "
            "per_qsa_us(gr0=1.0 attn=20.0 gr1=1.0 rt=2.0 moe=10.0 sum=34.0)\n"
            "[herd-graph-ct] dev=1 total_ms=5.880 empty_node_us=2.20 "
            "per_gdn_us(gr0=1.0 gdn=35.0 gr1=1.0 rt=2.0 moe=10.0 sum=49.0) "
            "per_qsa_us(gr0=1.0 attn=20.0 gr1=1.0 rt=2.0 moe=10.0 sum=34.0) lmhead_us=687.5\n"
            "[herd-graph-ct] dev=1 total_ms=5.900 empty_node_us=2.20 "
            "per_gdn_us(gr0=1.0 gdn=35.0 gr1=1.0 rt=2.0 moe=10.0 sum=49.0) "
            "per_qsa_us(gr0=1.0 attn=20.0 gr1=1.0 rt=2.0 moe=10.0 sum=34.0) lmhead_us=691.5\n"
        )
        self.assertEqual(c3.parse_lmhead_us_samples(log), [687.5, 691.5])
        m = c3.parse_run_metrics(log, tokens=512)
        self.assertAlmostEqual(m["lmhead_us"], 689.5)

    def test_evaluate_pass(self) -> None:
        off = [
            {"beat_us": 10120.0, "tps": 134.5, "slot0_tps": 63.1, "lmhead_us": 685.0, "acc_pct": 48.0, "pfx": [512, 512], "rep3": [7.5, 8.2]},
            {"beat_us": 10140.0, "tps": 134.2, "slot0_tps": 63.0, "lmhead_us": 688.0, "acc_pct": 48.2, "pfx": [512, 512], "rep3": [7.6, 8.3]},
        ]
        on = [
            {"beat_us": 9800.0, "tps": 141.0, "slot0_tps": 66.2, "lmhead_us": 710.0, "acc_pct": 52.4, "pfx": [512, 512], "rep3": [7.1, 8.0]},
            {"beat_us": 9840.0, "tps": 140.5, "slot0_tps": 66.0, "lmhead_us": 720.0, "acc_pct": 52.8, "pfx": [512, 512], "rep3": [7.2, 8.1]},
        ]
        v = c3.evaluate_campaign3_abba(off, on, tokens=512)
        self.assertTrue(v["passed"])
        self.assertAlmostEqual(v["beat_saved_us"], 310.0)
        self.assertTrue(all(v["checks"].values()))

    def test_evaluate_fail_each_gate(self) -> None:
        off = [{"beat_us": 10000.0, "tps": 135.0}]
        base_on = {"beat_us": 9800.0, "tps": 140.0, "slot0_tps": 66.0, "lmhead_us": 700.0, "acc_pct": 51.0, "pfx": [512, 512], "rep3": [7.0, 7.5]}

        for bad_patch, gate in [
            ({"pfx": [512, 400]}, "pfx_exact_512"),
            ({"acc_pct": 49.9}, "acc_pct_ge_50"),
            ({"lmhead_us": 750.1}, "lmhead_us_le_750"),
            ({"beat_us": 10000.0}, "beat_saved_us_gt_0"),
            ({"rep3": [7.0, 9.1]}, "rep3_pct_le_9"),
        ]:
            on = [dict(base_on, **bad_patch)]
            v = c3.evaluate_campaign3_abba(off, on, tokens=512)
            self.assertFalse(v["passed"], f"expected fail for {gate}")
            self.assertFalse(v["checks"][gate])

    def test_build_arm_env_isolation(self) -> None:
        base = {"FOO": "bar"}
        env_on = c3.build_arm_env(base, top2_tree="1", qsa_sibling_tree="1", trunk_r34_fast="1")
        env_off = c3.build_arm_env(base, top2_tree="0", qsa_sibling_tree="0", trunk_r34_fast="0")
        self.assertEqual(env_on["HERD_MUSA_MTP_TOP2_TREE"], "1")
        self.assertEqual(env_off["HERD_MUSA_MTP_TOP2_TREE"], "0")
        self.assertNotIn("HERD_MUSA_MTP_TOP2_TREE", base)

if __name__ == "__main__":
    unittest.main()
