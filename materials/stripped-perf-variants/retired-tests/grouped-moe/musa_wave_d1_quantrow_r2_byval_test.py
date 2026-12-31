#!/usr/bin/env python3
"""Wave D1 batch-1a static contract: q81_r2 quant_row by-value return.

Scope under lock (live source re-checked 2026-12-17):
  features/grouped-moe/src/imma_u4_experts.hip
  - struct HerdQRow2v + static_assert(sizeof == 8) just before the
    imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel definition (~:1970-1971)
  - that kernel's quant_row lambda (~:2000) returns HerdQRow2v BY VALUE,
    with no float& / uint32_t& out-parameters
  - exactly two calls quant_row(0) / quant_row(1), results read into
    xsc0/xsu0 and xsc1/xsu1 (~:2031-2032)

Isolation baseline (counted on the live file, do NOT loosen):
  - `float& out_sc` occurrences: 9  (8 long-form + 1 quant_row_q81)
  - `uint32_t& out_su` occurrences: 9 (same split)
  - long signature
    `auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, uint32_t& oq0, uint32_t& oq1)`
    occurrences: 8
  - `auto quant_row_q81 = [&](int r_slot, float& out_sc, uint32_t& out_su)`
    occurrences: 1
  - `HerdQRow2v` occurrences: 4 (struct name, sizeof, assert-message literal, by-value signature)
  - `__noinline__` occurrences: 0

This test is read-only against the implementation source. Mutants are
applied to in-memory strings only and each must be killed (evaluator red).
"""

import re
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "imma_u4_experts.hip"

KERNEL_ANCHOR = (
    "imma_u4_c64_fw512_sk2_inline_q81_4096_r2_kernel"
    "(const uint4* __restrict__ w_u4,"
)
STRUCT_LINE = "struct HerdQRow2v { float sc; uint32_t su; };"
SIZE_PIN = "static_assert(sizeof(HerdQRow2v) == 8,"
LONG_SIG = (
    "auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, "
    "uint32_t& oq0, uint32_t& oq1)"
)
Q81_SIG = "auto quant_row_q81 = [&](int r_slot, float& out_sc, uint32_t& out_su)"
BYVAL_SIG_OLD = "auto quant_row = [&](int r_slot) -> HerdQRow2v {"

# Baseline counts on the live file (see module docstring). Pinned exactly.
BASELINE_FLOAT_REF_OUT_SC = 9
BASELINE_UINT32_REF_OUT_SU = 9
BASELINE_UINT32_REF_OQ0 = 8
BASELINE_LONG_SIG = 8
BASELINE_Q81_SIG = 1
BASELINE_HERDQROW2V = 4
BASELINE_NOINLINE = 0

CALL0_LINE = "const auto qr0 = quant_row(0); xsc0 = qr0.sc; xsu0 = qr0.su;"
CALL1_LINE = "const auto qr1 = quant_row(1); xsc1 = qr1.sc; xsu1 = qr1.su;"

# 0-ULP anchors inside the target kernel, in required source order.
ANCHORS = [
    "auto word_max_abs = [](uint32_t w) -> int {",
    "return max(max(a0, a1), max(a2, a3));",
    "const uint32_t q0 = *reinterpret_cast<const uint32_t*>(qp + 0);",
    "const uint32_t q1 = *reinterpret_cast<const uint32_t*>(qp + 4);",
    "u4_block_max_512_shfl(float(max(word_max_abs(q0), word_max_abs(q1))) * fabsf(d), s_wmax)",
    "auto requant4 = [&](uint32_t w) -> uint32_t {",
    "const uint32_t u0 =",
    "const uint32_t u1 =",
    "const uint32_t u2 =",
    "const uint32_t u3 =",
    "lsum += u0 + u1 + u2 + u3;",
    "return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);",
    "dst[tid * 2 + 0] = requant4(q0);",
    "dst[tid * 2 + 1] = requant4(q1);",
    "const uint32_t os_u = u4_block_sum_512_shfl(lsum, s_wsum);",
    "return {os_c, os_u};",
    CALL0_LINE,
    CALL1_LINE,
]

BYVAL_SIG_RE = re.compile(
    r"auto\s+quant_row\s*=\s*\[\&\]\(([^)]*)\)\s*->\s*HerdQRow2v\s*\{"
)


def segment_bounds(text):
    """Return (start, end) of the target kernel definition, or None."""
    start = text.find(KERNEL_ANCHOR)
    if start < 0:
        return None
    end = text.find("\n__global__", start)
    if end < 0:
        return None
    return start, end


def evaluate(text):
    """Return list of failure codes; empty means the contract holds.

    Failure codes are prefixed groups: STRUCT / SIZEPIN / ISOLATION /
    NOINLINE / KERNEL / SIG / CALL / ASSIGN / ANCHOR.
    """
    failures = []

    def need(cond, msg):
        if not cond:
            failures.append(msg)

    # --- R2: return struct + 8B size pin -------------------------------
    need(
        text.count(STRUCT_LINE) == 1,
        "STRUCT: HerdQRow2v struct ring line must occur exactly once",
    )
    need(
        text.count(SIZE_PIN) == 1,
        "SIZEPIN: static_assert(sizeof(HerdQRow2v) == 8 pin must occur exactly once",
    )
    need(
        text.count("HerdQRow2v") == BASELINE_HERDQROW2V,
        "STRUCT: HerdQRow2v occurrence count must be "
        f"{BASELINE_HERDQROW2V}, got {text.count('HerdQRow2v')}",
    )
    i_struct = text.find(STRUCT_LINE)
    i_pin = text.find(SIZE_PIN)
    i_kernel = text.find(KERNEL_ANCHOR)
    if i_struct >= 0 and i_pin >= 0 and i_kernel >= 0:
        need(
            i_struct < i_pin < i_kernel,
            "STRUCT: struct < static_assert < target kernel order violated",
        )

    # --- R5: isolation (other quant_row kernels untouched) -------------
    need(
        text.count("float& out_sc") == BASELINE_FLOAT_REF_OUT_SC,
        "ISOLATION: float& out_sc baseline "
        f"{BASELINE_FLOAT_REF_OUT_SC}, got {text.count('float& out_sc')}",
    )
    need(
        text.count("uint32_t& out_su") == BASELINE_UINT32_REF_OUT_SU,
        "ISOLATION: uint32_t& out_su baseline "
        f"{BASELINE_UINT32_REF_OUT_SU}, got {text.count('uint32_t& out_su')}",
    )
    need(
        text.count("uint32_t& oq0") == BASELINE_UINT32_REF_OQ0,
        "ISOLATION: uint32_t& oq0 baseline "
        f"{BASELINE_UINT32_REF_OQ0}, got {text.count('uint32_t& oq0')}",
    )
    need(
        text.count(LONG_SIG) == BASELINE_LONG_SIG,
        "ISOLATION: long-form quant_row signature baseline "
        f"{BASELINE_LONG_SIG}, got {text.count(LONG_SIG)}",
    )
    need(
        text.count(Q81_SIG) == BASELINE_Q81_SIG,
        "ISOLATION: quant_row_q81 signature baseline "
        f"{BASELINE_Q81_SIG}, got {text.count(Q81_SIG)}",
    )
    need(
        text.count("__noinline__") == BASELINE_NOINLINE,
        "NOINLINE: __noinline__ must occur 0 times in the whole file, "
        f"got {text.count('__noinline__')}",
    )

    # --- target kernel segment -----------------------------------------
    bounds = segment_bounds(text)
    need(bounds is not None, "KERNEL: target q81_r2 kernel definition missing")
    if bounds is None:
        return failures
    start, end = bounds
    segment = text[start:end]

    # --- R1: by-value signature, no reference out-params ---------------
    need(
        segment.count("auto quant_row =") == 1,
        "SIG: exactly one quant_row lambda definition inside target kernel, "
        f"got {segment.count('auto quant_row =')}",
    )
    match = BYVAL_SIG_RE.search(segment)
    need(
        match is not None,
        "SIG: quant_row must be `[&](int r_slot) -> HerdQRow2v` by value",
    )
    if match is not None:
        params = match.group(1)
        need("&" not in params, f"SIG: reference in quant_row params: {params!r}")
        need("float&" not in params, "SIG: float& out-param present in quant_row")
        need(
            "uint32_t&" not in params,
            "SIG: uint32_t& out-param present in quant_row",
        )
    need(
        "float& out_sc" not in segment,
        "SIG: float& out_sc leaked into target kernel segment",
    )
    need(
        "uint32_t& out_su" not in segment,
        "SIG: uint32_t& out_su leaked into target kernel segment",
    )

    # --- R3: exactly two calls, results explicitly read -----------------
    need(
        segment.count("quant_row(") == 2,
        "CALL: quant_row( call count inside target kernel must be 2, "
        f"got {segment.count('quant_row(')}",
    )
    need(
        segment.count("quant_row(0)") == 1,
        "CALL: quant_row(0) must occur exactly once inside target kernel",
    )
    need(
        segment.count("quant_row(1)") == 1,
        "CALL: quant_row(1) must occur exactly once inside target kernel",
    )
    need(CALL0_LINE in segment, f"ASSIGN: missing `{CALL0_LINE}`")
    need(CALL1_LINE in segment, f"ASSIGN: missing `{CALL1_LINE}`")

    # --- R4: 0-ULP anchors present and in strict order ------------------
    positions = []
    all_present = True
    for anchor in ANCHORS:
        pos = segment.find(anchor)
        if pos < 0:
            all_present = False
            failures.append(f"ANCHOR: missing `{anchor}`")
        positions.append(pos)
    if all_present:
        need(
            positions == sorted(positions) and len(set(positions)) == len(positions),
            "ANCHOR: 0-ULP anchor order violated inside target kernel",
        )

    return failures


class QuantRowR2ByvalContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live = SOURCE.read_text(encoding="utf-8")
        cls.live_failures = evaluate(cls.live)

    # -- helpers ---------------------------------------------------------
    def assert_no_failure_prefix(self, prefix):
        bad = [f for f in self.live_failures if f.startswith(prefix)]
        self.assertEqual(
            bad, [], f"live source violates {prefix}: {bad}; all={self.live_failures}"
        )

    def segment_mutant(self, old, new):
        """Replace exactly one occurrence inside the target kernel segment."""
        bounds = segment_bounds(self.live)
        self.assertIsNotNone(bounds, "target kernel segment missing in live source")
        start, end = bounds
        segment = self.live[start:end]
        self.assertEqual(
            segment.count(old), 1, f"segment mutant anchor count != 1 for {old!r}"
        )
        mutated_segment = segment.replace(old, new, 1)
        mutated = self.live[:start] + mutated_segment + self.live[end:]
        self.assertNotEqual(mutated, self.live)
        return mutated

    def full_mutant(self, old, new):
        self.assertEqual(
            self.live.count(old), 1, f"full-text mutant anchor count != 1 for {old!r}"
        )
        mutated = self.live.replace(old, new, 1)
        self.assertNotEqual(mutated, self.live)
        return mutated

    def assert_killed(self, name, mutated):
        failures = evaluate(mutated)
        self.assertTrue(failures, f"mutant survived (evaluator green): {name}")
        return failures

    # -- R1: by-value signature ------------------------------------------
    def test_r1_byval_signature_no_ref_out_params(self):
        self.assert_no_failure_prefix("SIG:")
        bounds = segment_bounds(self.live)
        self.assertIsNotNone(bounds)
        segment = self.live[bounds[0] : bounds[1]]
        match = BYVAL_SIG_RE.search(segment)
        self.assertIsNotNone(match, "by-value -> HerdQRow2v signature not found")
        self.assertNotIn("&", match.group(1))

    # -- R2: struct + size pin -------------------------------------------
    def test_r2_struct_and_8b_size_pin(self):
        self.assert_no_failure_prefix("STRUCT:")
        self.assert_no_failure_prefix("SIZEPIN:")
        self.assertEqual(self.live.count(STRUCT_LINE), 1)
        self.assertEqual(self.live.count(SIZE_PIN), 1)

    # -- R3: two calls read into xsc/xsu ---------------------------------
    def test_r3_two_calls_assigned_to_xsc_xsu(self):
        self.assert_no_failure_prefix("CALL:")
        self.assert_no_failure_prefix("ASSIGN:")

    # -- R4: 0-ULP anchor order ------------------------------------------
    def test_r4_zero_ulp_anchor_order_unchanged(self):
        self.assert_no_failure_prefix("ANCHOR:")

    # -- R5: isolation + no __noinline__ ---------------------------------
    def test_r5_isolation_counts_and_no_noinline(self):
        self.assert_no_failure_prefix("ISOLATION:")
        self.assert_no_failure_prefix("NOINLINE:")

    def test_full_evaluate_clean_on_live_source(self):
        self.assertEqual(self.live_failures, [])

    # -- R6: mutants must be killed --------------------------------------
    def test_r6_mutant_add_ref_out_params_killed(self):
        mutated = self.segment_mutant(
            BYVAL_SIG_OLD,
            "auto quant_row = [&](int r_slot, float& out_sc, uint32_t& out_su, "
            "uint32_t& oq0, uint32_t& oq1) {",
        )
        failures = self.assert_killed("MUT_ADD_REF_OUT_PARAMS", mutated)
        self.assertTrue(any(f.startswith(("SIG:", "ISOLATION:")) for f in failures))

    def test_r6_mutant_delete_size_pin_killed(self):
        pin_line = (
            'static_assert(sizeof(HerdQRow2v) == 8, '
            '"HerdQRow2v must be 8B by-value return (no hidden ptr)");'
        )
        mutated = self.full_mutant(pin_line, "")
        failures = self.assert_killed("MUT_DELETE_SIZE_PIN", mutated)
        self.assertTrue(any(f.startswith(("SIZEPIN:", "STRUCT:")) for f in failures))

    def test_r6_mutant_swap_q0_q1_requant_order_killed(self):
        old = (
            "dst[tid * 2 + 0] = requant4(q0);\n"
            "            dst[tid * 2 + 1] = requant4(q1);"
        )
        new = (
            "dst[tid * 2 + 1] = requant4(q1);\n"
            "            dst[tid * 2 + 0] = requant4(q0);"
        )
        mutated = self.segment_mutant(old, new)
        self.assert_killed("MUT_SWAP_Q0_Q1_REQUANT_ORDER", mutated)

    def test_r6_mutant_delete_one_quant_row_call_killed(self):
        mutated = self.segment_mutant(CALL1_LINE, "")
        failures = self.assert_killed("MUT_DELETE_ONE_QUANT_ROW_CALL", mutated)
        self.assertTrue(any(f.startswith(("CALL:", "ASSIGN:", "ANCHOR:")) for f in failures))

    def test_r6_extra_mutants_killed(self):
        cases = [
            (
                "MUT_LSUM_ORDER_REVERSED",
                self.segment_mutant(
                    "lsum += u0 + u1 + u2 + u3;", "lsum += u3 + u2 + u1 + u0;"
                ),
            ),
            (
                "MUT_SIZE_PIN_8_TO_16",
                self.full_mutant("sizeof(HerdQRow2v) == 8", "sizeof(HerdQRow2v) == 16"),
            ),
            (
                "MUT_ADD_NOINLINE",
                self.segment_mutant(BYVAL_SIG_OLD, "__noinline__ " + BYVAL_SIG_OLD),
            ),
            (
                "MUT_DELETE_BLOCK_SUM",
                self.segment_mutant(
                    "const uint32_t os_u = u4_block_sum_512_shfl(lsum, s_wsum);", ""
                ),
            ),
        ]
        for name, mutated in cases:
            with self.subTest(mutant=name):
                self.assert_killed(name, mutated)

    # -- R6: stripping negative case (evaluator must not pass vacuously) -
    def test_r6_stripped_target_kernel_evaluator_red(self):
        bounds = segment_bounds(self.live)
        self.assertIsNotNone(bounds)
        start, end = bounds
        stripped = self.live[:start] + self.live[end + 1 :]
        failures = evaluate(stripped)
        self.assertTrue(failures, "stripped-kernel text must be red, not vacuous green")
        self.assertTrue(any(f.startswith("KERNEL:") for f in failures))

        empty_failures = evaluate("")
        self.assertTrue(empty_failures, "empty text must be red")
        self.assertTrue(any(f.startswith("KERNEL:") for f in empty_failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
