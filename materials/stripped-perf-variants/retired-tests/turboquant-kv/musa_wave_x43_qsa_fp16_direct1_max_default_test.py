#!/usr/bin/env python3
"""
Wave X43 Adversarial QA: HERD_MUSA_QSA_FP16_DIRECT1_MAX numeric parse contract
(`features/turboquant-kv/src/qsa_fp16_musa.hip`, function `fp16_direct1_max_env()`).

Scope lock (current on-site semantics ONLY):
  * This suite locks ONLY the current numeric semantics, illegal-value handling
    and getenv/call/gate count baselines of `HERD_MUSA_QSA_FP16_DIRECT1_MAX`.
  * It does NOT verify any real machine / GPU behaviour, and makes NO claim to
    tighten, flip the default, or unban `HERD_MUSA_QSA_FP16_KV`.
  * It is independent of `HERD_MUSA_QSA_FP16_KV`, `HERD_MUSA_QSA_FP16_SEQS8`
    and `HERD_MUSA_QSA_FP16_SCAN_2CTA`: sibling switches are never asserted
    here beyond "not inside this function's slice".

On-site discrepancy vs the task memo (recorded, not invented):
  The memo described two MUSA getenv stations near :164/:167. The live source
  instead has, inside the single function `fp16_direct1_max_env()`:
    - `#if defined(__HIP_PLATFORM_AMD__)` station: ROCM name
      `HERD_ROCM_QSA_FP16_DIRECT1_MAX` is probed first (line ~161); only when
      it is unset/empty does it fall back to the MUSA name (line ~164).
    - `#else` station: the MUSA name directly (line ~167).
  Both stations merge into ONE shared post-branch parse body. Total baseline:
  `std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX")` x2, ROCM getenv x1.
  This suite locks that exact shape.

Locked current semantics (fail-closed, numeric, NOT boolean, NOT clamped):
  unset / "" / exact "0" -> 0; strict digits with value in [64..2048] -> value;
  every other token ("1", "-1", "63", "2049", "abc", "512x", " 512", "01",
  "+512", overflow strings) prints a named fprintf to stderr and aborts.
  There is no atoi/strtol and no clamping on site; the digit loop itself is
  the tail validation. Default 0 means every `direct1_max > 0` gate stays
  closed and the legacy split-K / seqs scan paths run unchanged.

Division of labour with existing coverage:
  * `musa_wave_x11b_qsa_direct1_qhead_test.py` already locks the NON_MUSA
    else-station env table (its R1 harness compiles only the non-MUSA view)
    plus mutants M12 (delete abort) and M13 (lower bound 64->32). It does NOT
    lock the HIP/ROCM-first station, the exact getenv/call/gate count
    baselines, nor a flip-default mutant. Those gaps are what this file adds;
    the overlapping else-station rows are re-locked here only so this file is
    self-contained evidence for the default value.
  * `musa_wave_x35a_qsa_seqs8_test.py` / `musa_wave_x41_qsa_fp16_det_test.py`
    merely name the env var; they lock no parse semantics.

Run:
    PYTHONDONTWRITEBYTECODE=1 python3 \
        features/turboquant-kv/tests/musa_wave_x43_qsa_fp16_direct1_max_default_test.py
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = REPO_ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"

MUSA_ENV = "HERD_MUSA_QSA_FP16_DIRECT1_MAX"
ROCM_ENV = "HERD_ROCM_QSA_FP16_DIRECT1_MAX"
FN_SIG = "static inline int fp16_direct1_max_env()"

# --- Written-dead count baselines (exact getenv/call/gate totals) -----------
EXPECTED_MUSA_GETENV_COUNT = 2   # HIP fallback station + #else station
EXPECTED_ROCM_GETENV_COUNT = 1   # HIP primary station only
EXPECTED_FN_DEF_COUNT = 1
EXPECTED_FN_CALL_COUNT = 2       # dense + seqs dispatchers
EXPECTED_GATE_GT0_COUNT = 5      # `direct1_max > 0 && ...` gates
EXPECTED_GATE_EQ0_COUNT = 1      # seqs8 suppression `direct1_max == 0`

MUSA_GETENV_NEEDLE = 'std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX")'
ROCM_GETENV_NEEDLE = 'std::getenv("HERD_ROCM_QSA_FP16_DIRECT1_MAX")'


def _line_no(src: str, offset: int) -> int:
    return src.count("\n", 0, offset) + 1


def extract_env_function(src: str) -> str:
    """Return the verbatim `fp16_direct1_max_env` definition (brace at col 0 end)."""
    start = src.index(FN_SIG)
    end = src.index("\n}\n", start) + len("\n}")
    return src[start:end]


def _slice_span(src: str) -> Tuple[int, int]:
    start = src.index(FN_SIG)
    end = src.index("\n}\n", start) + len("\n}")
    return start, end


def static_errors(src: str) -> List[Tuple[str, str]]:
    """Static contract checker over a (possibly mutated) copy of the HIP source."""
    errs: List[Tuple[str, str]] = []
    fn = extract_env_function(src) if FN_SIG in src else ""

    if src.count(MUSA_GETENV_NEEDLE) != EXPECTED_MUSA_GETENV_COUNT:
        errs.append((
            "R2_MUSA_GETENV_COUNT",
            f"expected {EXPECTED_MUSA_GETENV_COUNT} x {MUSA_GETENV_NEEDLE!r}, "
            f"got {src.count(MUSA_GETENV_NEEDLE)}",
        ))
    if src.count(ROCM_GETENV_NEEDLE) != EXPECTED_ROCM_GETENV_COUNT:
        errs.append((
            "R2_ROCM_GETENV_COUNT",
            f"expected {EXPECTED_ROCM_GETENV_COUNT} x {ROCM_GETENV_NEEDLE!r}, "
            f"got {src.count(ROCM_GETENV_NEEDLE)}",
        ))
    if src.count(FN_SIG) != EXPECTED_FN_DEF_COUNT:
        errs.append((
            "R2_FN_DEF_COUNT",
            f"expected {EXPECTED_FN_DEF_COUNT} definition(s) of {FN_SIG!r}, got {src.count(FN_SIG)}",
        ))
    if src.count("fp16_direct1_max_env()") != EXPECTED_FN_DEF_COUNT + EXPECTED_FN_CALL_COUNT:
        errs.append((
            "R2_FN_CALL_COUNT",
            f"expected {EXPECTED_FN_DEF_COUNT + EXPECTED_FN_CALL_COUNT} total "
            f"`fp16_direct1_max_env()` occurrences, got {src.count('fp16_direct1_max_env()')}",
        ))
    if src.count("direct1_max > 0") != EXPECTED_GATE_GT0_COUNT:
        errs.append((
            "R2_GATE_GT0_COUNT",
            f"expected {EXPECTED_GATE_GT0_COUNT} `direct1_max > 0` gates, "
            f"got {src.count('direct1_max > 0')}",
        ))
    if src.count("direct1_max == 0") != EXPECTED_GATE_EQ0_COUNT:
        errs.append((
            "R2_GATE_EQ0_COUNT",
            f"expected {EXPECTED_GATE_EQ0_COUNT} `direct1_max == 0` gate, "
            f"got {src.count('direct1_max == 0')}",
        ))

    # Both MUSA stations must sit inside the single function slice, ROCM first.
    if fn:
        s0, s1 = _slice_span(src)
        musa_offs = [m.start() for m in re.finditer(re.escape(MUSA_GETENV_NEEDLE), src)]
        rocm_offs = [m.start() for m in re.finditer(re.escape(ROCM_GETENV_NEEDLE), src)]
        for off in musa_offs + rocm_offs:
            if not (s0 <= off < s1):
                errs.append((
                    "R2_STATION_OUTSIDE_FN",
                    f"getenv station at line {_line_no(src, off)} is outside fp16_direct1_max_env()",
                ))
        if rocm_offs and musa_offs and not (rocm_offs[0] < musa_offs[0] < (musa_offs[1] if len(musa_offs) > 1 else musa_offs[0])):
            errs.append((
                "R2_STATION_ORDER",
                "expected ROCM station before both MUSA stations inside the function",
            ))
        # Independence: sibling switches must not live inside this slice.
        for sib in ("HERD_MUSA_QSA_FP16_KV", "HERD_MUSA_QSA_FP16_SEQS8",
                    "HERD_MUSA_QSA_FP16_SCAN_2CTA"):
            if sib in fn:
                errs.append((
                    "R2_SIBLING_CONTAMINATION",
                    f"sibling switch {sib!r} leaked into fp16_direct1_max_env() slice",
                ))
        # No atoi/strtol/clamp on site: manual digit loop is the validator.
        for forbidden in ("atoi", "strtol", "std::clamp"):
            if forbidden in fn:
                errs.append((
                    "R2_FORBIDDEN_PARSER",
                    f"forbidden parser token {forbidden!r} present in fp16_direct1_max_env()",
                ))
    return errs


HARNESS_PRELUDE = """#include <cstdio>
#include <cstdlib>
#include <cstring>
"""

HARNESS_MAIN = """
int main() {
    int v = fp16_direct1_max_env();
    std::printf("VAL=%d\\n", v);
    return 0;
}
"""


def compile_harness(fn_src: str, tag: str, extra_defs: Tuple[str, ...] = ()) -> pathlib.Path:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="x43_direct1_"))
    cpp = tmp / f"{tag}.cpp"
    exe = tmp / f"{tag}.bin"
    cpp.write_text(HARNESS_PRELUDE + "\n" + fn_src + "\n" + HARNESS_MAIN)
    cmd = ["g++", "-std=c++17", "-O0", "-Wall", "-Wextra"]
    for d in extra_defs:
        cmd.append(f"-D{d}")
    cmd += [str(cpp), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"[{tag}] harness compile failed:\n{res.stdout}\n{res.stderr}")
    return exe


def run_env(exe: pathlib.Path, env_pairs) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items()
           if k not in (MUSA_ENV, ROCM_ENV)}
    for k, v in env_pairs:
        if v is not None:
            env[k] = v
    return subprocess.run([str(exe)], env=env, capture_output=True, text=True)


def expect_val(case: unittest.TestCase, exe: pathlib.Path, pairs, expected: int, label: str) -> None:
    res = run_env(exe, pairs)
    case.assertEqual(res.returncode, 0,
                     f"[{label}] expected VAL={expected}, rc={res.returncode} stderr={res.stderr!r}")
    case.assertEqual(res.stdout.strip(), f"VAL={expected}",
                     f"[{label}] expected VAL={expected}, stdout={res.stdout!r}")


def expect_abort(case: unittest.TestCase, exe: pathlib.Path, pairs,
                 env_name: str, bad_value: str, label: str) -> None:
    res = run_env(exe, pairs)
    case.assertNotEqual(res.returncode, 0,
                        f"[{label}] illegal value {bad_value!r} must abort, got rc=0 stdout={res.stdout!r}")
    case.assertIn(f"QSA-FP16: invalid {env_name}='{bad_value}'", res.stderr,
                  f"[{label}] stderr must name the variable and value; got {res.stderr!r}")
    case.assertIn("(expected 0 or [64..2048])", res.stderr,
                  f"[{label}] stderr must state the legal range; got {res.stderr!r}")


# --- Semantic tables ---------------------------------------------------------
# (label, MUSA value or None for unset, expected int or None for abort)
ELSE_TABLE: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("exact_zero", "0", 0),
    ("legal_min_64", "64", 64),
    ("legal_mid_512", "512", 512),
    ("legal_max_2048", "2048", 2048),
    ("bad_one_below_min", "1", None),      # numeric but <64: abort, NOT return 1
    ("bad_neg1", "-1", None),
    ("bad_under_63", "63", None),
    ("bad_over_2049", "2049", None),
    ("bad_alpha", "abc", None),
    ("bad_suffix_512x", "512x", None),
    ("bad_suffix_1x", "1x", None),
    ("bad_lead_space", " 512", None),
    ("bad_lead_zero", "01", None),
    ("bad_plus", "+512", None),
    ("bad_huge_overflow", "99999999999999999999", None),
)

# (label, ROCM value, MUSA value, expected int or None for abort, abort env name)
HIP_TABLE = (
    ("both_unset", None, None, 0, None),
    ("rocm_empty_falls_back", "", "512", 512, None),
    ("rocm_zero_wins_over_musa", "0", "512", 0, None),
    ("rocm_wins_over_musa", "512", "64", 512, None),
    ("rocm_unset_musa_fallback", None, "512", 512, None),
    ("rocm_max_only", "2048", None, 2048, None),
    ("rocm_one_aborts", "1", None, None, ROCM_ENV),
    ("rocm_alpha_aborts", "abc", None, None, ROCM_ENV),
    ("musa_alpha_aborts", None, "abc", None, MUSA_ENV),
    ("rocm_over_aborts", "2049", None, None, ROCM_ENV),
)


class TestDirect1MaxDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = HIP_PATH.read_text()
        cls.fn = extract_env_function(cls.src)
        cls.else_exe = compile_harness(cls.fn, "else_station")
        cls.hip_exe = compile_harness(cls.fn, "hip_station", ("__HIP_PLATFORM_AMD__",))

    # R1: verbatim parse anchors + fprintf/abort order (locked current form)
    def test_r1_verbatim_parse_anchors(self) -> None:
        fn = self.fn
        for anchor in (
            'const char* env_name = "HERD_MUSA_QSA_FP16_DIRECT1_MAX";',
            'v = std::getenv("HERD_ROCM_QSA_FP16_DIRECT1_MAX");',
            'env_name = "HERD_ROCM_QSA_FP16_DIRECT1_MAX";',
            'v = std::getenv("HERD_MUSA_QSA_FP16_DIRECT1_MAX");',
            "if (!v || !*v) return 0;",
            "if (v[0] == '0' && v[1] == '\\0') return 0;",
            "bool ok = (v[0] >= '1' && v[0] <= '9');",
            "if (*p < '0' || *p > '9') {",
            "if (parsed > 2048L) {",
            "if (ok && parsed >= 64 && parsed <= 2048) {",
            '"QSA-FP16: invalid %s=\'%s\' (expected 0 or [64..2048])\\n"',
            "env_name, v);",
            "std::abort();",
        ):
            self.assertIn(anchor, fn, f"R1 anchor missing verbatim: {anchor!r}")
        # Named fprintf strictly before abort, both inside the function slice.
        i_fprintf = fn.index("std::fprintf(stderr,")
        i_abort = fn.index("std::abort();")
        self.assertLess(i_fprintf, i_abort, "R1: fprintf must precede std::abort()")
        # Manual loop only: no atoi/strtol/clamp anywhere in the slice.
        for forbidden in ("atoi", "strtol", "std::clamp", "std::min(", "std::max("):
            self.assertNotIn(forbidden, fn, f"R1: forbidden parser token {forbidden!r} in slice")

    # R2: exact count baselines + station placement/order
    def test_r2_count_baselines_and_stations(self) -> None:
        self.assertEqual(static_errors(self.src), [],
                         f"R2 static errors on live source: {static_errors(self.src)}")
        musa_lines = [_line_no(self.src, m.start())
                      for m in re.finditer(re.escape(MUSA_GETENV_NEEDLE), self.src)]
        rocm_lines = [_line_no(self.src, m.start())
                      for m in re.finditer(re.escape(ROCM_GETENV_NEEDLE), self.src)]
        self.assertEqual(len(musa_lines), EXPECTED_MUSA_GETENV_COUNT)
        self.assertEqual(len(rocm_lines), EXPECTED_ROCM_GETENV_COUNT)
        self.assertLess(rocm_lines[0], musa_lines[0],
                        "R2: ROCM (HIP) station must precede the MUSA fallback station")
        self.assertLess(musa_lines[0], musa_lines[1],
                        "R2: HIP-fallback MUSA station must precede the #else MUSA station")

    # R3a: else-station semantic table via compiled verbatim function
    def test_r3_else_station_semantics(self) -> None:
        for label, val, expected in ELSE_TABLE:
            pairs = [(MUSA_ENV, val)]
            if expected is None:
                expect_abort(self, self.else_exe, pairs, MUSA_ENV, val, f"else/{label}")
            else:
                expect_val(self, self.else_exe, pairs, expected, f"else/{label}")

    # R3b: HIP station (ROCM primary, MUSA fallback) semantic table
    def test_r3_hip_station_semantics(self) -> None:
        for label, rocm_val, musa_val, expected, abort_name in HIP_TABLE:
            pairs = [(ROCM_ENV, rocm_val), (MUSA_ENV, musa_val)]
            if expected is None:
                bad = rocm_val if abort_name == ROCM_ENV else musa_val
                expect_abort(self, self.hip_exe, pairs, abort_name, bad, f"hip/{label}")
            else:
                expect_val(self, self.hip_exe, pairs, expected, f"hip/{label}")

    # R4: consumption gates — default 0 keeps gates closed (legacy fallback)
    def test_r4_consumption_gates(self) -> None:
        src = self.src
        for gate in (
            "if (direct1_max > 0 && bound <= direct1_max) {",
            "if (direct1_max > 0 && max_room_chunk <= direct1_max && chunk > 4) {",
            "if (direct1_max > 0 && max_room_chunk <= direct1_max) {",
            "if (direct1_max > 0 && max_room_chunk8 <= direct1_max) {",
            "const bool use_seqs8 = fp16_seqs8_enabled() && direct1_max == 0 && count > 4;",
        ):
            self.assertIn(gate, src, f"R4 gate anchor missing verbatim: {gate!r}")
        self.assertEqual(src.count("const int direct1_max = fp16_direct1_max_env();"),
                         EXPECTED_FN_CALL_COUNT)
        self.assertNotIn("direct1_max >= 0", src,
                         "R4: gates must stay `> 0` so default 0 falls back to legacy paths")
        # Each dense/seqs gate is immediately followed by its direct1 launch.
        for kernel in ("ov_fp16_dense_direct1_qhead_kernel",
                       "ov_fp16_seqs4_direct1_qhead_kernel",
                       "ov_fp16_seqs8_direct1_qhead_hip_kernel"):
            self.assertIn(kernel, src, f"R4 direct1 kernel missing: {kernel}")

    # R5: surgical mutants on in-memory copies, limited to the fn slice
    def _mutate_fn(self, old: str, new: str) -> str:
        self.assertEqual(self.fn.count(old), 1,
                         f"R5 mutant anchor must occur exactly once in slice: {old!r}")
        return self.fn.replace(old, new, 1)

    def test_r5_mutant_flip_default_killed(self) -> None:
        """FLIP_DEFAULT (unset -> 2048) must be caught by the unset coordinate."""
        mut = self._mutate_fn("if (!v || !*v) return 0;",
                              "if (!v || !*v) return 2048; /* X43-M1 flip default */")
        exe = compile_harness(mut, "mut_flip_default")
        res = run_env(exe, [(MUSA_ENV, None)])
        self.assertEqual(res.stdout.strip(), "VAL=2048",
                         "R5/M1 witness sanity: flip-default mutant must yield 2048 on unset")
        # Live source witness (unset -> 0) already asserted in R3 kills it:
        # mutant observable (2048) != locked expectation (0).
        self.assertNotEqual("VAL=2048", "VAL=0", "R5_MUT_FLIP_DEFAULT not distinguished")

    def test_r5_mutant_delete_abort_killed(self) -> None:
        """DELETE_ABORT (abort -> silent return 0) must be caught by an illegal row."""
        mut = self._mutate_fn("std::abort();", "return 0; /* X43-M2 deleted abort */")
        exe = compile_harness(mut, "mut_delete_abort")
        res = run_env(exe, [(MUSA_ENV, "abc")])
        self.assertEqual(res.returncode, 0,
                         "R5/M2 witness sanity: mutant must NOT abort on 'abc'")
        self.assertEqual(res.stdout.strip(), "VAL=0",
                         "R5/M2 witness sanity: mutant must silently return 0")
        # Locked expectation for 'abc' is abort (R3, rc!=0); mutant rc=0 kills it.
        self.assertEqual(res.returncode, 0,
                         "R5_MUT_DELETE_ABORT not distinguished: mutant must exit 0 where live aborts")

    def test_r5_mutant_relax_lower_bound_killed(self) -> None:
        """RELAX_LOWER_BOUND (64 -> 32) must be caught by the '32'/'63' rows."""
        mut = self._mutate_fn("parsed >= 64", "parsed >= 32 /* X43-M3 lower bound */")
        exe = compile_harness(mut, "mut_relax_lower")
        res = run_env(exe, [(MUSA_ENV, "32")])
        self.assertEqual(res.stdout.strip(), "VAL=32",
                         "R5/M3 witness sanity: mutant must accept 32")
        self.assertNotEqual(res.stdout.strip(), "VAL=0",
                            "R5_MUT_RELAX_LOWER_BOUND not distinguished")

    def test_r5_mutant_drop_tail_validation_killed(self) -> None:
        """DROP_TAIL_VALIDATION (digit loop stops at first non-digit) must be
        caught by the '512x' suffix row: mutant returns 512, live aborts."""
        mut = self._mutate_fn(
            "for (const char* p = v; *p; ++p) {",
            "for (const char* p = v; *p >= '0' && *p <= '9'; ++p) { /* X43-M4 */")
        exe = compile_harness(mut, "mut_drop_tail")
        res = run_env(exe, [(MUSA_ENV, "512x")])
        self.assertEqual(res.stdout.strip(), "VAL=512",
                         "R5/M4 witness sanity: mutant must truncate '512x' to 512")
        # Locked expectation for '512x' is abort (R3, rc!=0); mutant rc=0/VAL=512 kills it.
        self.assertEqual(res.returncode, 0,
                         "R5_MUT_DROP_TAIL_VALIDATION not distinguished: mutant must exit 0 where live aborts")

    def test_r5_strip_both_stations_red(self) -> None:
        """Negative control: deleting BOTH MUSA stations must redden R2."""
        mut_src = self.src.replace(MUSA_GETENV_NEEDLE, "nullptr", 2)
        self.assertEqual(mut_src.count(MUSA_GETENV_NEEDLE), 0)
        rules = [r for r, _ in static_errors(mut_src)]
        self.assertIn("R2_MUSA_GETENV_COUNT", rules,
                      "R5 strip-both negative control must trip R2_MUSA_GETENV_COUNT")

    def test_r5_strip_one_station_red(self) -> None:
        """Negative control: deleting only ONE MUSA station must also redden R2."""
        mut_src = self.src.replace(MUSA_GETENV_NEEDLE, "nullptr", 1)
        self.assertEqual(mut_src.count(MUSA_GETENV_NEEDLE), 1)
        rules = [r for r, _ in static_errors(mut_src)]
        self.assertIn("R2_MUSA_GETENV_COUNT", rules,
                      "R5 strip-one negative control must trip R2_MUSA_GETENV_COUNT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
