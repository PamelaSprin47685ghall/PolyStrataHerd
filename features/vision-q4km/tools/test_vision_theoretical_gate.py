#!/usr/bin/env python3
"""Adversarial TDD contract tests for physical Vision 64x64 theoretical gates."""
import argparse
import inspect
import math
import sys
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import test_projector_quality as tpq


class VisionTheoreticalGateContract(unittest.TestCase):
    def test_contract_exports_and_rejects_stale_150(self):
        self.assertTrue(
            hasattr(tpq, "THEORETICAL_MIN_SPEEDUP"),
            "missing THEORETICAL_MIN_SPEEDUP export in test_projector_quality.py",
        )
        self.assertEqual(
            tpq.THEORETICAL_MIN_SPEEDUP,
            {"inkling": 1.20, "qwen4": 1.12},
            f"unexpected THEORETICAL_MIN_SPEEDUP: {getattr(tpq, 'THEORETICAL_MIN_SPEEDUP', None)}",
        )
        stale_ratio = getattr(tpq, "MAX_CUDA_LATENCY_RATIO", None)
        if isinstance(stale_ratio, (int, float)):
            self.assertFalse(
                math.isclose(stale_ratio, 1.0 / 1.50, rel_tol=1e-6),
                "stale scalar MAX_CUDA_LATENCY_RATIO = 1.0/1.50 still active",
            )
        self.assertTrue(
            callable(getattr(tpq, "amdahl_theoretical_ceiling", None)),
            "missing amdahl_theoretical_ceiling(...) export",
        )
        self.assertTrue(
            callable(getattr(tpq, "check_theoretical_gate", None)),
            "missing check_theoretical_gate(...) export",
        )

    def test_benchmark_pair_warms_clock_before_timing(self):
        sig = inspect.signature(tpq.benchmark_pair)
        if "warmup" in sig.parameters:
            default = sig.parameters["warmup"].default
            self.assertNotEqual(default, inspect.Parameter.empty)
            self.assertGreaterEqual(default, 4, "warmup must stabilize GPU boost clock (>=4)")
        src = inspect.getsource(tpq.benchmark_pair)
        self.assertNotIn(
            "for i, p in enumerate(processes):\n            measure_one(p, str(i))\n",
            src,
            "single-iteration warmup causes RTX 3070 Ti P-state clock bounce",
        )

    def test_amdahl_theoretical_ceiling_physics_and_invalid_inputs(self):
        fn = getattr(tpq, "amdahl_theoretical_ceiling", None)
        self.assertIsNotNone(fn, "missing amdahl_theoretical_ceiling")

        # Real RTX 3070 Ti (608.3 GB/s) measurements: both < 1.38x, proving 1.50x unreachable.
        ink = fn(2.852, 631.24e6, 162.74e6, bw_gbps=608.3)
        qw = fn(3.923, 883.48e6, 229.31e6, bw_gbps=608.3)
        self.assertTrue(1.30 < ink <= 1.38, f"Inkling DRAM ceiling out of physical range: {ink}")
        self.assertTrue(1.30 < qw <= 1.38, f"Qwen4 DRAM ceiling out of physical range: {qw}")
        self.assertLess(ink, 1.50)
        self.assertLess(qw, 1.50)

        # Zero savings case -> exact 1.0x
        self.assertAlmostEqual(fn(3.0, 100e6, 100e6, bw_gbps=608.3), 1.0, places=6)

        # Invalid/adversarial inputs must fail closed rather than returning inf/nan/negative
        bad_inputs = [
            (0.0, 631.24e6, 162.74e6, 608.3),
            (-1.0, 631.24e6, 162.74e6, 608.3),
            (float("nan"), 631.24e6, 162.74e6, 608.3),
            (float("inf"), 631.24e6, 162.74e6, 608.3),
            (2.852, float("nan"), 162.74e6, 608.3),
            (2.852, 631.24e6, 162.74e6, float("inf")),
            (2.852, 631.24e6, 162.74e6, 0.0),
            (2.852, 631.24e6, 162.74e6, -10.0),
            (2.852, 100e6, 200e6, 608.3),   # int4 > bf16
            (2.852, 100e6, -1.0, 608.3),    # negative bytes
            (0.5, 631.24e6, 162.74e6, 608.3),  # bw delta >= baseline_ms (non-positive floor)
        ]
        for b_ms, bf16_b, int4_b, bw in bad_inputs:
            with self.subTest(b_ms=b_ms, bf16_b=bf16_b, int4_b=int4_b, bw=bw):
                with self.assertRaises((ValueError, AssertionError)):
                    val = fn(b_ms, bf16_b, int4_b, bw_gbps=bw)
                    self.fail(f"expected failure for invalid input, got {val!r}")

    def test_theoretical_gate_combinatorial_matrix(self):
        gate = getattr(tpq, "check_theoretical_gate", None)
        self.assertIsNotNone(gate, "missing check_theoretical_gate")

        # Each row: (name, family, base_ms, cand_ms, rel_l2, cosine, oracle_l2, expect_ok, expected_substrings)
        cases = [
            # 1-2. Real measured Marlin values pass updated theoretical bounds
            ("inkling_real_pass", "inkling", 2.874, 2.874 / 1.214, 0.21, 0.978, 0.0010, True, ()),
            ("qwen4_real_pass", "qwen4", 3.923, 3.923 / 1.132, 0.225, 0.975, 0.0017, True, ()),
            # 3-4. Exact boundary passes (candidate_ms == base_ms / floor)
            ("inkling_exact_floor", "inkling", 3.000, 3.000 / 1.20, 0.24, 0.97, 0.012, True, ()),
            ("qwen4_exact_floor", "qwen4", 4.000, 4.000 / 1.12, 0.24, 0.97, 0.012, True, ()),
            # 5-6. Latency 0.001x below theoretical floor must fail
            ("inkling_just_below", "inkling", 3.000, 3.000 / 1.199, 0.20, 0.98, 0.001, False, ("speedup",)),
            ("qwen4_just_below", "qwen4", 4.000, 4.000 / 1.119, 0.20, 0.98, 0.001, False, ("speedup",)),
            # 7-9. Single-axis quality gate violations (no threshold relaxation)
            ("rel_l2_over", "inkling", 3.0, 2.0, 0.2401, 0.99, 0.001, False, ("rel_l2",)),
            ("cosine_under", "inkling", 3.0, 2.0, 0.15, 0.9699, 0.001, False, ("cosine",)),
            ("oracle_l2_over", "qwen4", 4.0, 3.0, 0.15, 0.99, 0.0121, False, ("oracle_l2",)),
            # 10. Multi-axis simultaneous violation must report ALL failures (never short-circuit!)
            ("all_axes_fail", "qwen4", 4.0, 3.9, 0.30, 0.95, 0.020, False, ("speedup", "rel_l2", "cosine", "oracle_l2")),
            # 11-17. Non-finite / non-positive / out-of-domain adversarial counterexamples
            ("nan_candidate_ms", "inkling", 3.0, float("nan"), 0.10, 0.99, 0.001, False, ("finite",)),
            ("inf_baseline_ms", "inkling", float("inf"), 2.0, 0.10, 0.99, 0.001, False, ("finite",)),
            ("zero_candidate_ms", "qwen4", 4.0, 0.0, 0.10, 0.99, 0.001, False, ("positive",)),
            ("negative_rel_l2", "inkling", 3.0, 2.0, -0.01, 0.99, 0.001, False, ("rel_l2",)),
            ("negative_oracle_l2", "qwen4", 4.0, 3.0, 0.10, 0.99, -0.001, False, ("oracle",)),
            ("cosine_above_one", "inkling", 3.0, 2.0, 0.10, 1.05, 0.001, False, ("cosine",)),
            ("nan_cosine", "qwen4", 4.0, 3.0, 0.10, float("nan"), 0.001, False, ("finite",)),
        ]

        for name, family, b_ms, c_ms, rl2, cos, ol2, expect_ok, expect_subs in cases:
            with self.subTest(case=name):
                res = gate(family, b_ms, c_ms, rl2, cos, ol2)
                self.assertIsInstance(res, tuple)
                self.assertGreaterEqual(len(res), 2)
                ok, failures = bool(res[0]), list(res[1])
                self.assertEqual(ok, expect_ok, f"{name}: got ok={ok}, failures={failures}")
                if expect_ok:
                    self.assertEqual(failures, [], f"{name}: passing case had failures={failures}")
                else:
                    self.assertTrue(failures, f"{name}: failing case returned empty failures")
                    joined = " ".join(str(x).lower() for x in failures)
                    for sub in expect_subs:
                        self.assertIn(sub, joined, f"{name}: missing {sub!r} in {failures}")

        # 18. Unknown / unsupported family must fail closed (either ValueError or (False, [...]))
        with self.subTest(case="unknown_family"):
            try:
                res = gate("sage", 3.0, 2.0, 0.10, 0.99, 0.001)
            except ValueError as exc:
                self.assertIn("family", str(exc).lower())
            else:
                self.assertFalse(res[0], f"unknown family silently passed: {res}")
                self.assertTrue(res[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run adversarial theoretical gate tests")
    args, remaining = ap.parse_known_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(VisionTheoreticalGateContract)
    runner = unittest.TextTestRunner(verbosity=2 if args.self_test else 1)
    result = runner.run(suite)
    if result.wasSuccessful():
        print(f"VISION_THEORETICAL_GATE_PASS tests={result.testsRun}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
