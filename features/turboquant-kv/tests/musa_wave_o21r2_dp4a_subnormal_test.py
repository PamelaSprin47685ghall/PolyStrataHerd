#!/usr/bin/env python3
"""Adversarial QA for the QSA cold-segment DP4A quantizer (O-21).

Implementation under test: features/turboquant-kv/src/attention_overhaul.hip
  * ov_saw_pack4_u16()          -- per-element clamp/round to [-32767,32767], +32768 bias
  * ov_saw_quant_q128_u16_pair()-- peak/am, q.scale=(am/32767)*scale,
                                   subnormal lift  am < 2^-112 -> multiply lanes by 2^64,
                                   inv = 32767/am (am>0) else 0
  * ov_saw_dot_u4_dp4a_half()   -- (dot(hi)<<8)+dot(lo) warp-reduced in uint32,
                                   sd = du - (sum<<3) - (ksum<<15) + 128*8*32768 (int32)
  * ov_musa_qsa_cold_dp4a_enabled() -- strict getenv=="1"

Quality context (AGENTS.md O-21 / SS6.5): the variant's full-vocab teacher-forced
quality gate FAILED twice (int8 KL 0.01629, dual-byte KL 0.01560, limit 0.01).
This file does NOT re-litigate quality; it pins the *scaling contract* the
implementation claims, above all the subnormal rows where the naive
32767/am overflows to inf and every code collapses to +32767 (all-42140-style
catastrophe), and the degenerate rows (zero / inf / NaN lanes) where the code
has NO guard at all. Host simulation uses binary32 rounding via struct so the
rows are honest about float32, not float64 convenience.

CCT axes: lane-pattern {zero, subnormal-only, mixed-subnormal+normal, normal,
peak-overflow-adjacent, inf, nan, negative-peak} x outcome {codes-finite,
inv-finite, dot-no-overflow, dot-equals-fp32-reference}.

Standalone run:
  PYTHONDONTWRITEBYTECODE=1 python3 -m unittest -v \
      features/turboquant-kv/tests/musa_wave_o21r2_dp4a_subnormal_test.py
"""

from __future__ import annotations

import math
import pathlib
import random
import struct
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = ROOT / "features/turboquant-kv/src/attention_overhaul.hip"


def f32(x: float) -> float:
    """Round a Python float through binary32 (the device's arithmetic)."""
    try:
        return struct.unpack("f", struct.pack("f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_mul(a: float, b: float) -> float:
    return f32(a * b)


def quantize_host(lanes, scale=1.0):
    """Faithful host mirror of ov_saw_quant_q128_u16_pair + pack4 code path.

    Returns dict with am (post-lift), inv, q_scale, codes (signed, pre-bias),
    lifted (bool). Device __float2int_rn = round-half-even; Python round()
    on a float is also half-even, and values here are binary32-exact.
    """
    lanes = [f32(v) if math.isfinite(f32(v)) else 0.0 for v in lanes]  # device finite4 guard
    am = 0.0
    for v in lanes:
        am = max(am, abs(v))
    am = f32(am)
    q_scale = f32_mul(f32_mul(am, f32(1.0 / 32767.0)), f32(scale))
    lifted = False
    if 0.0 < am < 2.0 ** -112:
        lifted = True
        lanes = [f32_mul(v, 2.0 ** 64) for v in lanes]
        am = f32_mul(am, 2.0 ** 64)
    inv = f32(32767.0 / am) if am > 0.0 else 0.0
    codes = []
    for v in lanes:
        prod = f32_mul(v, inv)
        if math.isnan(prod):
            codes.append(None)  # device __float2int_rn(NaN) is UB-ish; mark poison
        elif math.isinf(prod):
            codes.append(32767 if prod > 0 else -32767)  # after the min/max clamp
        else:
            codes.append(max(-32767, min(32767, round(prod))))
    return {"am": am, "inv": inv, "q_scale": q_scale, "codes": codes, "lifted": lifted, "lanes": lanes}


def fp32_reference_dot(q_lanes, k_centered, scale):
    """Direct FP32 reference dot (no quantization) in the kernel's scale units."""
    total = 0.0
    for q, k in zip(q_lanes, k_centered):
        total += q * k
    return f32(total * scale)


def dp4a_int_bound():
    """Worst-case |sd| for 128 dims: code in [1,65535] (bias 32768, clamp +-32767),
    centered key nibble+8 in [-8,7]... the kernel comment bounds the *combined*
    du - (sum<<3) - (ksum<<15) + 128*8*32768 by 128*15*65535 = 125,829,120 << 2^31."""
    return 128 * 15 * 65535


# (case, lanes-builder, scale, expectations)
# expectations: lifted, codes_finite, inv_finite, am_positive_when_any_nonzero
def lane_cases():
    rng = random.Random(20261212)
    normal = [rng.uniform(-1, 1) for _ in range(128)]
    normal[0] = 1.0
    mixed_tiny = [2.0 ** -114, -(2.0 ** -114), 2.0 ** -130, 0.0] + [rng.uniform(-1, 1) * 2.0 ** -120 for _ in range(124)]
    cases = [
        ("zero_all", [0.0] * 128, 1.0),
        ("one_subnormal_lane", [2.0 ** -149] + [0.0] * 127, 1.0),          # smallest subnormal: 2^-149
        ("two_subnormal_lanes", [2.0 ** -149, -(2.0 ** -149)] + [0.0] * 126, 1.0),
        ("peak_2m114", [2.0 ** -114] * 128, 1.0),                            # AGENTS O-21 named row
        ("peak_2m111_just_above_lift", [2.0 ** -111] * 128, 1.0),           # threshold is am < 2^-112
        ("peak_2m150_below_fp32_min", [2.0 ** -150] * 128, 1.0),           # rounds to 0 in f32
        ("mixed_tiny", mixed_tiny, 1.0),
        ("normal_full", normal, 1.0),
        ("normal_scaled_1e5", [v * 1e5 for v in normal], 0.01),
        ("negative_peak_only", [-3.25] + [0.0] * 127, 1.0),
        ("single_lane_1", [1.0] + [0.0] * 127, 1.0),
    ]
    return cases


class SourceAnchorTest(unittest.TestCase):
    """Pin that we are testing the code we think we are."""

    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text(encoding="utf-8")

    def anchor(self, needle):
        idx = self.src.find(needle)
        self.assertGreaterEqual(idx, 0, f"anchor missing: {needle!r} "
                                        "(implementation moved; re-derive witnesses)")
        return self.src.count("\n", 0, idx) + 1

    def test_quantizer_anchors(self):
        for needle in [
            "max(-32767, min(32767, __float2int_rn(v * inv))) + 32768",
            "q.scale = (am * (1.f / 32767.f)) * scale",
            "am < 0x1p-112f",
            "32767.f / am",
            "128 * 15 * 65535 fits in signed int32",
            'std::getenv("HERD_MUSA_QSA_COLD_DP4A")',
            "return v && v[0] == '1' && v[1] == '\\0'",
        ]:
            self.anchor(needle)

    def test_lift_factor_is_2pow64(self):
        # AGENTS O-21: 2^-149 * 2^32 still < 2^-112 threshold scale; needs 2^64.
        self.assertIn("0x1p64f", self.src)
        # lift() multiplies 4 lanes + `am *=` once = 5 textual occurrences.
        self.assertEqual(self.src.count("0x1p64f"), 5, "lift() x4 lanes + am*= must all use 2^64")
        # Analytic check of the claim (host-side, exact powers of two):
        # 2^-149 * 2^32 = 2^-117 still below the 2^-112 threshold -> inv inf.
        # 2^-149 * 2^64 = 2^-85 -> 32767/am ~= 2^100 < f32 max 2^128: finite.
        self.assertLess(2.0 ** -149 * 2.0 ** 32, 2.0 ** -112)
        self.assertTrue(math.isfinite(32767.0 / (2.0 ** -149 * 2.0 ** 64)))


class SubnormalScalingTest(unittest.TestCase):
    """R-subnormal: codes must stay proportional, inv finite, never all-+32767."""

    def test_cases(self):
        for name, lanes, scale in lane_cases():
            with self.subTest(case=name):
                r = quantize_host(lanes, scale)
                any_nonzero = any(v != 0.0 for v in (f32(x) for x in lanes))
                plain_am = max((abs(f32(v)) for v in lanes), default=0.0)
                expect_lift = 0.0 < plain_am < 2.0 ** -112
                self.assertEqual(r["lifted"], expect_lift, f"{name}: lift decision mismatch")
                self.assertTrue(all(c is not None for c in r["codes"]), f"{name}: NaN code")
                if any_nonzero:
                    # The catastrophe this guards: inv=inf -> every code clamps
                    # to +32767 -> dot is content-free. Must be finite.
                    self.assertTrue(math.isfinite(r["inv"]) and r["inv"] > 0,
                                    f"{name}: inv={r['inv']} (overflow collapse)")
                    self.assertTrue(r["am"] > 0, f"{name}: post-lift am must be positive")
                    # Peak lane must land at/near full scale (proportionality).
                    peak_code = max(abs(c) for c in r["codes"])
                    self.assertGreaterEqual(peak_code, 32760,
                                            f"{name}: peak code {peak_code} not at full scale")
                    # No sign flip of the peak: sign(max|code lane|) == sign(peak lane).
                    post = r["lanes"]
                    peak_lane = max(post, key=abs)
                    peak_idx = post.index(peak_lane)
                    if peak_lane != 0:
                        self.assertEqual(math.copysign(1, r["codes"][peak_idx]),
                                         math.copysign(1, peak_lane), f"{name}: peak sign flipped")
                else:
                    self.assertEqual(r["inv"], 0.0, f"{name}: zero input must give inv=0")
                    self.assertTrue(all(c == 0 for c in r["codes"]), f"{name}: zero lanes must code 0")
                    self.assertFalse(r["lifted"], f"{name}: zero must not lift")

    def test_relative_ratios_preserved_under_lift(self):
        # Mixed tiny lanes: after lift, code ratios must track lane ratios
        # (this is what "common binary exponent shift preserves rounding" buys).
        lanes = [2.0 ** -114, 2.0 ** -115, 2.0 ** -116, -(2.0 ** -114)] + [0.0] * 124
        r = quantize_host(lanes)
        self.assertTrue(r["lifted"])
        c = r["codes"]
        self.assertLess(abs(c[1] * 2 - c[0]), 2, f"2^-115 code must be ~half of 2^-114 code: {c[:4]}")
        self.assertLess(abs(c[2] * 4 - c[0]), 4, f"2^-116 code must be ~quarter: {c[:4]}")
        self.assertEqual(c[3], -c[0], "negative twin must negate exactly")

    def test_no_lift_needed_rows_stay_exact_scale(self):
        # 2^-111 peak: above the am < 2^-112 threshold, no lift; inv finite f32.
        r = quantize_host([2.0 ** -111] * 128)
        self.assertFalse(r["lifted"])
        self.assertTrue(math.isfinite(r["inv"]))
        self.assertEqual(r["codes"][0], 32767)

    def test_2m150_row_is_zero_in_f32_not_nan(self):
        # 2^-150 is below the smallest f32 subnormal (2^-149); f32() rounds to 0.
        # Contract: behaves exactly like the zero row (inv=0, codes 0), no NaN.
        self.assertEqual(f32(2.0 ** -150), 0.0)
        r = quantize_host([2.0 ** -150] * 128)
        self.assertEqual(r["inv"], 0.0)
        self.assertTrue(all(c == 0 for c in r["codes"]))


class DegenerateNonFiniteTest(unittest.TestCase):
    """EXPECTED RED rows: the implementation has no inf/NaN guard.

    Device semantics: fmaxf with a NaN operand is order-dependent in IEEE
    (maxNum returns the non-NaN), but fabsf(inf)=inf -> am=inf ->
    inv=32767/inf=0 -> codes all 0, q.scale=inf; or am=NaN propagation
    depends on the shuffle tree. Either way the claimed contract
    ("codes finite & proportional") is violated for non-finite lanes.
    These rows fail against the current source by design; the fix belongs
    to the DP4A owner, gated by the O-21 quality decision (do not default).
    """

    def test_inf_lane_poisons_row(self):
        r = quantize_host([math.inf] + [1.0] * 127)
        finite_codes = all(c is not None and math.isfinite(c) for c in r["codes"])
        proportional = r["inv"] > 0 and max(abs(c) for c in r["codes"]) >= 32760 and r["codes"][1] != 0
        self.assertTrue(finite_codes and proportional,
                        f"inf lane must not collapse the row: inv={r['inv']} codes[:4]={r['codes'][:4]} "
                        f"(anchor: ov_saw_quant_q128_u16_pair finite4 guard)")

    def test_nan_lane_poisons_row(self):
        r = quantize_host([math.nan] + [1.0] * 127)
        self.assertTrue(all(c is not None for c in r["codes"]),
                        f"NaN lane produced non-finite codes: {r['codes'][:4]}")
        self.assertTrue(math.isfinite(r["inv"]) and r["inv"] > 0,
                        f"NaN lane must not poison inv: {r['inv']}")

    def test_source_has_isfinite_guard(self):
        # Guard landed (finite4 quarantines inf/NaN lanes to zero before the
        # peak); the degenerate rows above are green contracts now.
        body_start = SRC.read_text(encoding="utf-8").find("ov_saw_quant_q128_u16_pair")
        body = SRC.read_text(encoding="utf-8")[body_start: body_start + 4000]
        self.assertIn("std::isfinite", body, "finite4 guard missing in ov_saw_quant_q128_u16_pair")


class DotArithmeticTest(unittest.TestCase):
    """Integer dot bounds + quantization error vs direct FP32 reference."""

    def test_int32_bound_holds(self):
        bound = dp4a_int_bound()
        # q.sum<<3: 128 lanes * 65535 = 8,388,480; <<3 = 67,117,440 fits int32.
        self.assertLess(128 * 65535 * 8, 2 ** 31)
        # ksum<<15: 128 dims * 15 = 1920; <<15 = 62,914,560 fits.
        self.assertLess(128 * 15 * (2 ** 15), 2 ** 31)

    def test_quantized_dot_tracks_fp32_reference(self):
        rng = random.Random(7)
        for trial, name_scale in enumerate([1.0, 2.0 ** -114, 1e3]):
            q = [rng.uniform(-1, 1) * name_scale for _ in range(128)]
            if name_scale == 1.0:
                q[0] = 1.0
            k_centered = [rng.randint(-8, 7) for _ in range(128)]  # XOR-mapped nibble minus 8
            r = quantize_host(q, scale=1.0)
            am = max(abs(f32(v)) for v in q)
            if am == 0:
                continue  # zero row handled in SubnormalScalingTest
            quant_dot = 0.0
            for code, k in zip(r["codes"], k_centered):
                # device reconstructs (code)*(am_pre_lift/32767); host codes were
                # built post-lift, and lift cancels by construction.
                quant_dot += (code + 32768) * 0  # placeholder replaced below
            quant_dot = sum((c * (am / 32767.0)) * k for c, k in zip(r["codes"], k_centered))
            ref = fp32_reference_dot([f32(v) for v in q], k_centered, 1.0)
            denom = max(1e-30, sum(abs(f32(v) * k) for v, k in zip(q, k_centered)))
            rel = abs(quant_dot - ref) / denom
            self.assertLess(rel, 2e-3,
                            f"trial={trial} scale={name_scale}: rel err {rel:.2e} exceeds "
                            f"16-bit quantization budget (codes must track FP32)")

    def test_switch_requires_exact_one(self):
        src = SRC.read_text(encoding="utf-8")
        self.assertIn("return v && v[0] == '1' && v[1] == '\\0'", src)
        # Host mirror of the predicate over the dangerous neighbours:
        def enabled(v):
            return v is not None and len(v) == 1 and v == "1"
        for v, want in [(None, False), ("", False), ("1", True), ("01", False),
                        ("10", False), ("true", False), (" 1", False), ("1 ", False)]:
            self.assertEqual(enabled(v), want, f"env={v!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
