#!/usr/bin/env python3
"""Wave X43 Adversarial Static Contract: HERD_MUSA_DRFT2_DEV_EMBED parse semantics.

Scope (only this env, only current semantics):
  - Site: features/grouped-moe/src/seams.cpp, function
    musa_drft2_dev_embed_enabled() noexcept, at ~:11767 at authoring time
    (file md5 5f68e62e0666f8bc2728e70020dbada2 at start; anchors are by
    verbatim text / function name, never by frozen line number).
    Verbatim parse slice (single site):
        static const bool enabled = []() -> bool {
            const char* v = std::getenv("HERD_MUSA_DRFT2_DEV_EMBED");
            if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;
            if (v[0] == '0' && v[1] == '\\0') return false;
            std::fprintf(stderr, "FATAL: invalid HERD_MUSA_DRFT2_DEV_EMBED='%s' (expected '0' or '1')\\n", v);
            std::abort();
        }();
    i.e. EXACT single-character parsing WITH trailing-NUL checks on both
    branches, default ON: unset / "" / "1" -> true; exactly "0" -> false;
    every other value ("00", "0x", "10", "1abc", "abc", " 1", "true", "2",
    ...) is fail-closed: named FATAL fprintf to stderr, then std::abort().
  - Illegal-value handling locked: the FATAL fprintf line precedes the
    abort line in the slice (relative order asserted below).
  - Count baseline (grouped seams.cpp only, quoted full name):
    "HERD_MUSA_DRFT2_DEV_EMBED" == 1 (the single getenv site; the FATAL
    format string contains the bare name without surrounding quotes and
    does not add to the quoted count).
  - Consumption (one sentence): musa_drft2_dev_embed_enabled() is the
    leading gate conjunct (`if (!musa_drft2_dev_embed_enabled() || ...)`)
    in all five device-embed draft entry points -- sym_pp_draft_2step_
    dev_embed_argmax, sym_pp_draft_rows1_2step_dev_embed_argmax,
    sym_pp_draft_rows2_2step_dev_embed_argmax, sym_pp_draft_3step_
    dev_embed_argmax, sym_pp_draft_rows1_3step_dev_embed_argmax -- so
    ON admits the device-resident tok_embd single-Graph 2/3-step draft
    path (subject to the other conjuncts) and OFF falls back to the
    legacy host-staged draft path; execution is NOT verified here.

Non-goals: no real-hardware run; no claim to tighten parsing, loosen
parsing, flip the default, or change any fallback behaviour. This file
only locks the current parse semantics, illegal handling, and count
baseline.

Division of labour (independent neighbours, never conflated):
  - HERD_MUSA_DRAFT_GRAPH (grouped seams.cpp, own QA domain
    musa_wave_l3_draft_graph_test.py): loose default-ON
    `return !(v && v[0] == '0');` -- NO trailing-NUL check, NO abort,
    so "00"/"0x" are OFF there but abort here; "10" is ON there but
    aborts here. The "10"/"00" cases below are distinguishing witnesses.
  - HERD_MUSA_DRAFT_ROWS_GRAPH (grouped seams.cpp, own QA domain
    musa_wave_l5_draft_rows_graph_test.py): loose first-char
    `return v && v[0] == '1';` -- default OFF, no NUL check, no abort.
  - HERD_MUSA_DRW2B_R16_GRAPH (grouped seams.cpp, own QA domain
    musa_wave_x43_drw2b_r16_graph_default_test.py): exact "1" with NUL
    check but default OFF and silent fallback (no fprintf/abort).
  Inventory source: quoted-exact-name and plain-name grep for
  HERD_MUSA_DRFT2_DEV_EMBED over features/grouped-moe/tests/ and
  features/batch-copy-draft/tests/ at authoring time (0 hits in both);
  neighbour mentions live in musa_wave_l3_draft_graph_test.py,
  musa_wave_l5_draft_rows_graph_test.py,
  musa_wave_x43_drw2b_r16_graph_default_test.py,
  musa_wave_x43_cdm_copy_overlap_default_test.py and
  features/batch-copy-draft/tests/musa_wave_x43_b2_mtp_steps_default_test.py
  / musa_wave_x43_batch_mtp_default_test.py -- none of them lock this
  env's parse table or a flipped-default mutant, so this file is new.

Method: extract the live lambda slice verbatim, compile it in a CCT
subprocess harness (g++), and run the required value table plus
extra NUL witnesses, asserting SIGABRT + named stderr for illegal
values. Mutants are applied ONLY inside the extracted slice (never a
whole-file replace, so sibling switches in the same file cannot be
hit). Algorithm G axes: env-value axis (unset/empty/0/1/multi-char/
leading-space/word/other-digit) x outcome axis (ON/OFF/abort); the
collision pair "1" vs "10" isolates the trailing-NUL axis.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
ENV_NAME = "HERD_MUSA_DRFT2_DEV_EMBED"
QUOTED = '"HERD_MUSA_DRFT2_DEV_EMBED"'
FUNC = "musa_drft2_dev_embed_enabled"

GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_DRFT2_DEV_EMBED");'
DEFAULT_ON_LINE = "if (!v || !*v || (v[0] == '1' && v[1] == '\\0')) return true;"
ZERO_OFF_LINE = "if (v[0] == '0' && v[1] == '\\0') return false;"
FATAL_LINE = (
    'std::fprintf(stderr, "FATAL: invalid HERD_MUSA_DRFT2_DEV_EMBED='
    "'%s' (expected '0' or '1')\\n\", v);"
)
ABORT_LINE = "std::abort();"

# (label, env value or None=unset, expected: True/False/"ABORT", rule id)
SEMANTIC_TABLE: List[Tuple[str, Optional[str], object, str]] = [
    ("unset", None, True, "R2_SEM_UNSET_TRUE"),
    ("empty", "", True, "R2_SEM_EMPTY_TRUE"),
    ("zero", "0", False, "R2_SEM_EXACT_0_FALSE"),
    ("00", "00", "ABORT", "R2_SEM_00_ABORT"),
    ("0x", "0x", "ABORT", "R2_SEM_0X_ABORT"),
    ("1", "1", True, "R2_SEM_EXACT_1_TRUE"),
    ("10", "10", "ABORT", "R2_SEM_10_ABORT"),
    ("1abc", "1abc", "ABORT", "R2_SEM_1ABC_ABORT"),
    ("abc", "abc", "ABORT", "R2_SEM_ABC_ABORT"),
    ("space1", " 1", "ABORT", "R2_SEM_SPACE1_ABORT"),
    ("true", "true", "ABORT", "R2_SEM_TRUE_ABORT"),
    ("2", "2", "ABORT", "R2_SEM_2_ABORT"),
    ("11", "11", "ABORT", "R2_SEM_11_ABORT"),
    ("01", "01", "ABORT", "R2_SEM_01_ABORT"),
]

# Sibling quoted-name count baseline in grouped seams.cpp (independent locks).
SIBLING_COUNTS = {
    '"HERD_MUSA_DRAFT_GRAPH"': 1,
    '"HERD_MUSA_DRAFT_ROWS_GRAPH"': 1,
    '"HERD_MUSA_DRW2B_R16_GRAPH"': 1,
}

GATE_FUNCTIONS = [
    "sym_pp_draft_2step_dev_embed_argmax",
    "sym_pp_draft_rows1_2step_dev_embed_argmax",
    "sym_pp_draft_rows2_2step_dev_embed_argmax",
    "sym_pp_draft_rows3_2step_dev_embed_argmax",
    "sym_pp_draft_3step_dev_embed_argmax",
    "sym_pp_draft_rows1_3step_dev_embed_argmax",
]
GATE_ANCHOR = "!musa_drft2_dev_embed_enabled()"


def read_src() -> str:
    return SEAMS.read_text(errors="replace")


def find_slice(text: str) -> Optional[Tuple[int, int, str]]:
    """Return (start, end_exclusive, slice) of the enabled lambda inside the function."""
    fstart = text.find(f"bool {FUNC}() noexcept {{")
    if fstart < 0:
        return None
    start = text.find("static const bool enabled", fstart)
    if start < 0:
        return None
    end_marker = "}();"
    end = text.find(end_marker, start)
    if end < 0:
        return None
    end += len(end_marker)
    if end - start > 900:
        return None
    return start, end, text[start:end]


def static_errors(text: str) -> List[str]:
    """Static shape checks; non-empty return means the shape contract is broken."""
    errs: List[str] = []
    found = find_slice(text)
    if found is None:
        return ["R1 FAIL: cannot extract musa_drft2_dev_embed_enabled parse slice"]
    _s, _e, sl = found
    if sl.count(QUOTED) != 1:
        errs.append(f"R1 FAIL: quoted env name count in slice != 1 (got {sl.count(QUOTED)})")
    for label, line in (
        ("getenv", GETENV_LINE),
        ("default-on", DEFAULT_ON_LINE),
        ("exact-zero-off", ZERO_OFF_LINE),
        ("fatal", FATAL_LINE),
        ("abort", ABORT_LINE),
    ):
        if sl.count(line) != 1:
            errs.append(f"R1 FAIL: {label} line count != 1 in slice: {line!r}")
    if FATAL_LINE in sl and ABORT_LINE in sl:
        if not sl.index(FATAL_LINE) < sl.index(ABORT_LINE):
            errs.append("R3 FAIL: FATAL fprintf must precede std::abort() in slice")
    if text.count(QUOTED) != 1:
        errs.append(f"R4 FAIL: quoted env-name baseline != 1 in seams.cpp (got {text.count(QUOTED)})")
    for name, want in SIBLING_COUNTS.items():
        if text.count(name) != want:
            errs.append(f"R4 FAIL: sibling baseline {name} != {want} (got {text.count(name)})")
    return errs


def compile_harness(slice_text: str, workdir: pathlib.Path) -> Optional[pathlib.Path]:
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        return None
    src = workdir / "harness.cpp"
    src.write_text(
        "#include <cstdlib>\n#include <cstdio>\n"
        "int main() {\n"
        + slice_text
        + '\n    std::printf("%d\\n", enabled ? 1 : 0);\n    return 0;\n}\n'
    )
    exe = workdir / "harness"
    r = subprocess.run(
        [compiler, "-std=c++17", "-O0", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise AssertionError(f"harness compile failed:\n{r.stdout}\n{r.stderr}")
    return exe


def run_harness(exe: pathlib.Path, value: Optional[str]) -> Tuple[int, str, str]:
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    r = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=30)
    return r.returncode, r.stdout.strip(), r.stderr


class Drft2DevEmbedDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = read_src()
        found = find_slice(cls.src)
        if found is None:
            raise AssertionError("R1 FAIL: parse slice not found in seams.cpp")
        cls.slice_text = found[2]

    def test_r1_parse_site_and_shape(self) -> None:
        errs = static_errors(self.src)
        self.assertEqual(errs, [], "; ".join(errs))
        # Single getenv site file-wide, verbatim anchor.
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_DRFT2_DEV_EMBED")'), 1,
                         "R1 FAIL: std::getenv site count != 1")
        # FATAL format line names the variable (具名 stderr anchor).
        self.assertIn("FATAL: invalid HERD_MUSA_DRFT2_DEV_EMBED=", self.slice_text,
                      "R1 FAIL: FATAL line must name the env var")

    def test_r2_semantic_table_cct(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = compile_harness(self.slice_text, pathlib.Path(td))
            self.assertIsNotNone(exe, "R2 FAIL: no C++ compiler available")
            for label, value, expected, rule in SEMANTIC_TABLE:
                with self.subTest(rule=rule, case=label):
                    rc, out, err = run_harness(exe, value)  # type: ignore[arg-type]
                    if expected == "ABORT":
                        self.assertEqual(rc, -signal.SIGABRT,
                                         f"{rule} FAIL: value={value!r} must abort with SIGABRT (rc={rc}, out={out!r})")
                        self.assertIn("FATAL: invalid HERD_MUSA_DRFT2_DEV_EMBED=", err,
                                      f"{rule} FAIL: stderr must contain named FATAL for {value!r}")
                        self.assertIn(f"'{value}'", err,
                                      f"{rule} FAIL: stderr must echo the offending value {value!r}")
                    else:
                        self.assertEqual(rc, 0, f"{rule} FAIL: value={value!r} must exit 0 (rc={rc}, err={err!r})")
                        self.assertEqual(out, "1" if expected else "0",
                                         f"{rule} FAIL: value={value!r} expected {expected}, stdout={out!r}")
                        self.assertNotIn("FATAL", err, f"{rule} FAIL: no FATAL expected for {value!r}")

    def test_r3_illegal_shape_order(self) -> None:
        sl = self.slice_text
        self.assertIn(FATAL_LINE, sl, "R3 FAIL: named FATAL fprintf anchor missing")
        self.assertIn(ABORT_LINE, sl, "R3 FAIL: std::abort() anchor missing")
        self.assertLess(sl.index(FATAL_LINE), sl.index(ABORT_LINE),
                        "R3 FAIL: FATAL fprintf must precede abort")
        # No silent-fallback return after the abort inside the slice.
        tail = sl[sl.index(ABORT_LINE):]
        self.assertNotIn("return", tail, "R3 FAIL: no return may follow abort in slice tail")

    def test_r4_consumption_gates_and_counts(self) -> None:
        # Quoted-name count baseline for THIS env (grouped seams.cpp only).
        self.assertEqual(self.src.count(QUOTED), 1, "R4 FAIL: quoted baseline != 1")
        for name, want in SIBLING_COUNTS.items():
            self.assertEqual(self.src.count(name), want,
                             f"R4 FAIL: sibling {name} baseline != {want}")
            self.assertNotIn(name, self.slice_text,
                             f"R4 FAIL: slice must not mention sibling {name}")
        # Leading gate conjunct in exactly the six dev-embed entry points.
        self.assertEqual(self.src.count(GATE_ANCHOR), 6,
                         f"R4 FAIL: gate anchor count != 6 (got {self.src.count(GATE_ANCHOR)})")
        for fn in GATE_FUNCTIONS:
            fpos = self.src.find(f"bool {fn}(")
            self.assertGreaterEqual(fpos, 0, f"R4 FAIL: gate function {fn} not found")
            gpos = self.src.find(GATE_ANCHOR, fpos)
            self.assertGreaterEqual(gpos, 0, f"R4 FAIL: {fn} must gate on !musa_drft2_dev_embed_enabled()")
            # Gate must appear shortly after the signature (same header block).
            self.assertLess(gpos - fpos, 1200, f"R4 FAIL: gate in {fn} too far from signature")

    def _mutant_outcome(self, mutant_slice: str, value: str) -> Tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as td:
            exe = compile_harness(mutant_slice, pathlib.Path(td))
            self.assertIsNotNone(exe, "R5 FAIL: mutant compile needs a compiler")
            return run_harness(exe, value)  # type: ignore[arg-type]

    def test_r5_mutants_killed(self) -> None:
        sl = self.slice_text
        # M1: flip the default (unset/empty/1 branch returns false).
        m1 = sl.replace("return true;", "return false;", 1)
        self.assertNotEqual(m1, sl, "R5 M1 setup: flip-default replacement did not apply")
        rc, out, _err = self._mutant_outcome(m1, "1")
        self.assertEqual(rc, 0, "R5_M1_FLIP_DEFAULT FAIL: mutant('1') must run")
        self.assertEqual(out, "0", "R5_M1_FLIP_DEFAULT FAIL: mutant('1') observed != baseline ON; mutant survived")
        rc, out, _err = self._mutant_outcome(m1, "")
        self.assertEqual(out, "0", "R5_M1_FLIP_DEFAULT FAIL: mutant('') observed != baseline ON")

        # M2: delete trailing-NUL checks on both branches (loose first-char).
        m2 = sl.replace(" && v[1] == '\\0'", "")
        self.assertNotEqual(m2, sl, "R5 M2 setup: NUL-drop replacement did not apply")
        rc, out, _err = self._mutant_outcome(m2, "10")
        self.assertEqual((rc, out), (0, "1"),
                         "R5_M2_DROP_NUL FAIL: mutant('10') must be loose-ON (baseline aborts); mutant survived")
        rc, out, _err = self._mutant_outcome(m2, "00")
        self.assertEqual((rc, out), (0, "0"),
                         "R5_M2_DROP_NUL FAIL: mutant('00') must be loose-OFF (baseline aborts)")

        # M3: delete abort, fall back to false (also drops the named FATAL).
        m3 = sl.replace(ABORT_LINE, "return false;")
        self.assertNotEqual(m3, sl, "R5 M3 setup: abort-drop replacement did not apply")
        rc, out, _err = self._mutant_outcome(m3, "abc")
        self.assertEqual((rc, out), (0, "0"),
                         "R5_M3_DROP_ABORT FAIL: mutant('abc') must silently return OFF (baseline aborts)")

        # M4: change the ON judgement character '1' -> '2'.
        m4 = sl.replace("v[0] == '1'", "v[0] == '2'", 1)
        self.assertNotEqual(m4, sl, "R5 M4 setup: char-change replacement did not apply")
        rc, out, err = self._mutant_outcome(m4, "1")
        self.assertEqual(rc, -signal.SIGABRT,
                         "R5_M4_CHAR_1TO2 FAIL: mutant('1') must abort (baseline ON); mutant survived")
        rc, out, _err = self._mutant_outcome(m4, "2")
        self.assertEqual((rc, out), (0, "1"),
                         "R5_M4_CHAR_1TO2 FAIL: mutant('2') must be ON (baseline aborts)")

    def test_r6_strip_negative(self) -> None:
        # Baseline static contract holds on the live source.
        self.assertEqual(static_errors(self.src), [], "R6 FAIL: baseline must satisfy static shape")
        # Stripping the parse slice must turn the contract red (non-vacuous).
        start, end, _sl = find_slice(self.src)  # type: ignore[misc]
        stripped = self.src[:start] + self.src[end:]
        errs = static_errors(stripped)
        self.assertTrue(errs, "R6_STRIP_NEGATIVE FAIL: removing the parse slice must fail the static contract")
        self.assertTrue(any(e.startswith("R1") for e in errs),
                        f"R6_STRIP_NEGATIVE FAIL: stripped errors must name R1, got {errs}")
        # Empty source likewise extraction-fails rather than vacuously passing.
        self.assertIsNone(find_slice(""), "R6 FAIL: empty source must not yield a slice")


if __name__ == "__main__":
    unittest.main(verbosity=2)
