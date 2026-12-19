#!/usr/bin/env python3
"""Adversarial text contract for sym_cleanup_all idempotence (pid 3160 teardown SEGV).

Crash evidence (2026-12-17, remote S80):
  short GEN reached DONE, then QUIT teardown crashed:
    exit -> atexit -> sym_cleanup_all (strata-poly+0x2e9d35)
      -> musaGetDevice -> muCtxGetDevice (libmusa.so.1+0x11c175) SEGV_MAPERR
  Call chain: Engine::~Engine hook -> herd_musa_pre_engine_destroy
    (seams.cpp Step1 cleanup #1) -> exit -> atexit registration
    (sym_ensure_cleanup_registered) -> sym_cleanup_all (#2).
  Second cleanup must be a no-op and must not query the device before any
  ready/done guard: with the MUSA context already torn down, cudaGetDevice
  itself faults inside libmusa (null ctx deref at +0x40).

Contract (all text-level, same style as other musa_wave_* suites):
  R1  First cudaGetDevice/musaGetDevice in sym_cleanup_all is dominated by an
      atomic ready/done claim with early return.
  R2  The claim is an atomic exchange (single-winner), not a plain load, and
      is paired with an early `return`.
  R3  Principal device buffers are nulled after free (repeat cleanup cannot
      double-free a stale pointer), and the Wave X42-A staging reclaim is
      preserved (fix must not simply delete it).
  R4  Public wrapper herd_musa_sym_cleanup_all still delegates to the same
      single idempotent entry and contains no direct device query/free.
  Mutants: guard bypass, dropped early return, exchange->load downgrade and
  a dropped nullptr must each be killed by the helpers above.
"""
import re
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "musa_sym_pp.hip"

DEVICE_QUERY = re.compile(r"\b(?:cudaGetDevice|musaGetDevice|hipGetDevice)\s*\(")
READY_CLAIM = re.compile(r"if\s*\(\s*!?\s*rt\.ready\.exchange\(\s*false")
CLEANED_CLAIM = re.compile(
    r"\b\w*(?:cleaned|cleanup_done|onexit_done)\w*\s*\.\s*"
    r"(?:exchange\(\s*true|compare_exchange\w*\s*\()",
    re.IGNORECASE,
)

# Principal fields freed in sym_cleanup_all; each must be nulled in the body.
NULLED_FIELDS = [
    "rt.pp_seq_tx0",
    "rt.pp_seq_rx1",
    "rt.pp_flag1",
    "rt.lm_w0_buf",
    "rt.dr_picks_d",
    "rt.dev_tok_embd",
    "rt.ep_tab",
    "rt.d_gdn_parity",
]


def extract_function(src: str, signature: str) -> str:
    """Return the brace-balanced body starting at signature (inclusive)."""
    start = src.index(signature)
    brace = src.index("{", start)
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    raise AssertionError(f"unbalanced braces after {signature!r}")


def find_guard(body: str):
    """Locate the idempotence claim guard: (pos, kind) or None.

    Accepted shapes (both are atomic single-winner claims):
      A) if (!rt.ready.exchange(false, ...)) return;
      B) if (cleaned.exchange(true, ...)) return;   (done-flag variant)
    The early return must follow within a short window.
    """
    best = None
    for regex, kind in ((READY_CLAIM, "ready-claim"), (CLEANED_CLAIM, "cleaned-claim")):
        m = regex.search(body)
        if not m:
            continue
        window = body[m.start() : m.start() + 240]
        if "return" not in window:
            continue
        if kind == "ready-claim" and "rt.ready" not in window:
            continue
        if best is None or m.start() < best[0]:
            best = (m.start(), kind)
    return best


def assert_order_ok(body: str) -> None:
    guard = find_guard(body)
    assert guard is not None, (
        "sym_cleanup_all has no atomic ready/done claim with early return"
    )
    q = DEVICE_QUERY.search(body)
    assert q is not None, "sym_cleanup_all unexpectedly has no device query"
    assert guard[0] < q.start(), (
        f"first device query at body offset {q.start()} precedes the "
        f"{guard[1]} guard at offset {guard[0]}: a repeat cleanup after "
        "context teardown will fault inside musaGetDevice/muCtxGetDevice"
    )


def assert_claim_ok(body: str) -> None:
    guard = find_guard(body)
    assert guard is not None, "no atomic claim guard found"
    # Downgrade guard: a plain load is not a claim (two callers could both pass).
    assert not re.search(r"rt\.ready\.load\s*\(", body[: guard[0] + 80]) or (
        "exchange" in body[guard[0] : guard[0] + 80]
    ), "ready guard uses load instead of exchange claim"


def assert_nulls_ok(body: str) -> None:
    for field in NULLED_FIELDS:
        assert re.search(re.escape(field) + r"[^\n;]*=\s*nullptr", body), (
            f"{field} is never nulled after free in sym_cleanup_all"
        )


def assert_staging_preserved(body: str) -> None:
    # Wave X42-A: device-indexed staging must still be reclaimed on first call.
    assert "dev_staging_active" in body, "staging reclaim block deleted"
    assert "dr_picks_d_dev" in body, "staging picks buffers no longer reclaimed"
    assert "d_drw2b_hptrs_dev" in body, "staging hptrs no longer reclaimed"


class SymCleanupIdempotentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text()
        cls.body = extract_function(cls.src, "void sym_cleanup_all() noexcept {")

    def test_r1_device_query_after_guard(self):
        assert_order_ok(self.body)

    def test_r2_atomic_claim_with_early_return(self):
        assert_claim_ok(self.body)
        # The guard itself must be an exchange, never a bare load.
        m = READY_CLAIM.search(self.body)
        if m:
            self.assertIn("exchange", self.body[m.start() : m.start() + 60])

    def test_r3_buffers_nulled_after_free(self):
        assert_nulls_ok(self.body)

    def test_r3b_staging_reclaim_preserved(self):
        assert_staging_preserved(self.body)

    def test_r4_wrapper_delegates_to_single_entry(self):
        wrapper = extract_function(
            self.src,
            "void herd_musa_sym_cleanup_all() noexcept {",
        )
        self.assertIn("sym_cleanup_all()", wrapper)
        self.assertIsNone(
            DEVICE_QUERY.search(wrapper),
            "public wrapper queries the device directly (bypasses the guard)",
        )
        self.assertNotIn("cudaFree", wrapper)

    def test_r5_atexit_still_registered(self):
        self.assertIn("sym_ensure_cleanup_registered", self.src)
        self.assertRegex(
            self.src,
            r"std::atexit\(\[\]\(\)\s*noexcept\s*\{\s*sym_cleanup_all\(\)",
        )


class MutantKillTest(unittest.TestCase):
    """Each textual mutant of the (fixed) body must be killed by the helpers."""

    @classmethod
    def setUpClass(cls):
        cls.src = SRC.read_text()
        cls.body = extract_function(cls.src, "void sym_cleanup_all() noexcept {")

    def test_m1_device_query_moved_above_guard_killed(self):
        anchor = "auto& rt = sym_rt();"
        self.assertIn(anchor, self.body)
        mutant = self.body.replace(
            anchor,
            anchor + "\n    int mutant_dev = 0; (void)cudaGetDevice(&mutant_dev);",
            1,
        )
        with self.assertRaises(AssertionError):
            assert_order_ok(mutant)

    def test_m2_early_return_dropped_killed(self):
        pat = re.compile(r"(if\s*\(\s*!?\s*rt\.ready\.exchange\(\s*false.*?\)\s*\)\s*)return\s*;")
        if pat.search(self.body):
            mutant = pat.sub(r"\1", self.body, count=1)
        elif CLEANED_CLAIM.search(self.body):
            mutant = re.sub(r"\)\s*return\s*;", ");", self.body, count=1)
            self.assertNotEqual(mutant, self.body)
        else:
            self.skipTest("no ready-claim shape to mutate")
        with self.assertRaises(AssertionError):
            assert_claim_ok(mutant)

    def test_m3_exchange_downgraded_to_load_killed(self):
        if "rt.ready.exchange(false" not in self.body:
            self.skipTest("no ready.exchange shape to mutate")
        mutant = self.body.replace(
            "rt.ready.exchange(false", "rt.ready.load", 1
        )
        with self.assertRaises(AssertionError):
            assert_claim_ok(mutant)

    def test_m4_dropped_nullptr_killed(self):
        pat = re.compile(r"(rt\.pp_seq_tx0[^\n;]*=\s*)nullptr")
        self.assertTrue(pat.search(self.body), "pp_seq_tx0 nullptr site gone")
        mutant = pat.sub(r"\1mutant_stale_ptr", self.body, count=1)
        with self.assertRaises(AssertionError):
            assert_nulls_ok(mutant)

    def test_m5_staging_block_deleted_killed(self):
        mutant = re.sub(
            r"rt\.dev_staging_active[^\n]*\n(?:[^\n]*\n){0,3}?\s*int dev_prev = 0;",
            "int dev_prev = 0;",
            self.body,
            count=1,
        )
        # Also scrub the staging field mentions so only the preservation
        # assertion can catch the deletion.
        mutant = mutant.replace("dr_picks_d_dev", "gone_d").replace(
            "d_drw2b_hptrs_dev", "gone_h"
        )
        with self.assertRaises(AssertionError):
            assert_staging_preserved(mutant)


if __name__ == "__main__":
    unittest.main()
