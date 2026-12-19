#!/usr/bin/env python3
"""Wave X43 Adversarial Static Contract: HERD_MUSA_DRAFT_GRAPH parse semantics.

Scope (only this env, only current semantics):
  - Site: features/grouped-moe/src/seams.cpp, function
    musa_draft_graph_enabled() noexcept, at ~:5918 at authoring time
    (file md5 a1d6c0ffa5207f5686e02339c92e822b at start; anchors are by
    verbatim text / function name, never by frozen line number).
    Verbatim parse slice (single site):
        static const bool on = [] {
            const char* v = std::getenv("HERD_MUSA_DRAFT_GRAPH");
            return !(v && v[0] == '0');
        }();
    i.e. LOOSE first-character parsing with NO trailing-NUL check on any
    branch and NO fail-closed branch: the graph is ON unless the value is
    non-null and its FIRST character is '0'. Hence unset / "" -> ON;
    "0" / "00" / "0x" / "0abc" -> OFF (first char '0'); every other value
    ("1", "10", "1abc", "abc", " 1", "true", "2", ...) -> ON. There is no
    v[1] == '\\0' anywhere in this slice at authoring time.
  - Illegal-value handling locked: silent fallback to ON via the verbatim
    negated first-char return (no named stderr, no abort) -- asserted as
    baseline; this file does not advocate adding an abort.
  - Count baseline (grouped seams.cpp only, quoted full name):
    "HERD_MUSA_DRAFT_GRAPH" == 1 (the single getenv site).
  - Consumption (one sentence): musa_draft_graph_enabled() is invoked by
    the Whole-Draft Graph helper to gate MUSA Graph capture/replay
    (l3-asserted helper invocation), so ON admits the draft graph path
    (subject to the caller's cross-room/special-mode guards) and the
    result 'false' (only first-char-'0' values) suppresses it; execution
    is NOT verified here.

Non-goals: no real-hardware run; no claim to tighten parsing, loosen
parsing, flip the default, or add/remove any fallback behaviour. This
file only locks the current parse semantics, illegal handling, and count
baseline.

Division of labour (independent neighbours, never conflated):
  - musa_wave_l3_draft_graph_test.py (prior owner of this env): locks
    EXISTS + default-ON shape (`!(v && v[0] == '0')` or `v[0] != '0'`)
    and calls the helper gating; it has NO compiled value semantics
    table and NO flipped-default parse mutant against the live parse
    slice (its R9 `env_defaults_off` mutant runs against an in-file
    synthetic copy, not the live `musa_draft_graph_enabled()` lambda).
    This file adds the live-slice CCT table + in-slice mutants.
  - HERD_MUSA_DRFT2_DEV_EMBED (grouped seams.cpp): exact single-char
    parse with trailing-NUL checks and fail-closed FATAL+abort; "00"/
    "0x" abort there but are OFF here, "10" aborts there but is ON here.
  - HERD_MUSA_DRAFT_ROWS_GRAPH (grouped seams.cpp): loose first-char
    `return v && v[0] == '1';` -- default OFF, opposite polarity.
  - HERD_MUSA_DRW2B_R16_GRAPH (grouped seams.cpp): exact "1" with NUL
    check but default OFF and silent fallback -- "10" is ON here, OFF
    there; unset is ON here, OFF there.
  Inventory source: quoted-exact-name grep for "HERD_MUSA_DRAFT_GRAPH"
  over features/grouped-moe/tests/ and features/batch-copy-draft/tests/
  plus plain-name grep at authoring time. Prior mentions:
  musa_wave_l3_draft_graph_test.py (existence/default-ON only, see
  above), musa_wave_x43_drft2_dev_embed_default_test.py:43,122 and
  musa_wave_x43_drw2b_r16_graph_default_test.py:36,93 (neighbour
  division lines; they lock the sibling quoted counts, not this env's
  value table), features/batch-copy-draft/tests/
  musa_wave_x43_b2_mtp_steps_default_test.py:18 and
  musa_wave_x43_batch_mtp_default_test.py:16 (one-line division notes
  only). None of them lock this env's compiled value semantics or carry
  a live-slice flipped-default mutant, so this file is new.

Method: extract the live lambda slice verbatim, compile it in a CCT
subprocess harness (g++), and run the required value table plus the
"0abc" first-char witness, asserting exact ON/OFF for every value
(no abort anywhere). Mutants are applied ONLY inside the extracted
slice (never a whole-file replace: musa_sym_pp_draft_enabled and
musa_batch_mtp_enabled share the identical loose shape adjacent in the
same file, so a global replace would hit sibling switches).
Algorithm G axes: env-value axis (unset/empty/first-char-0/multi-char/
leading-space/word/other-digit) x outcome axis (ON/OFF); the collision
pair "1" vs "10" and the witness pair "0" vs "00" isolate the
first-char-only axis (absence of any trailing check).
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
ENV_NAME = "HERD_MUSA_DRAFT_GRAPH"
QUOTED = '"HERD_MUSA_DRAFT_GRAPH"'
FUNC = "musa_draft_graph_enabled"

GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_DRAFT_GRAPH");'
RETURN_LINE = "return !(v && v[0] == '0');"

# (label, env value or None=unset, expected bool, rule id)
SEMANTIC_TABLE: List[Tuple[str, Optional[str], bool, str]] = [
    ("unset", None, True, "R2_SEM_UNSET_ON"),
    ("empty", "", True, "R2_SEM_EMPTY_ON"),
    ("0", "0", False, "R2_SEM_FIRSTCHAR_0_OFF"),
    ("00", "00", False, "R2_SEM_00_OFF"),
    ("0x", "0x", False, "R2_SEM_0X_OFF"),
    ("0abc", "0abc", False, "R2_SEM_0ABC_OFF"),
    ("1", "1", True, "R2_SEM_1_ON"),
    ("10", "10", True, "R2_SEM_10_ON"),
    ("1abc", "1abc", True, "R2_SEM_1ABC_ON"),
    ("abc", "abc", True, "R2_SEM_ABC_ON"),
    ("space1", " 1", True, "R2_SEM_SPACE1_ON"),
    ("true", "true", True, "R2_SEM_TRUE_ON"),
    ("2", "2", True, "R2_SEM_2_ON"),
]

# Sibling quoted-name count baseline in grouped seams.cpp (neighbour locks,
# quoted full names only; these pin independence, not this env's semantics).
SIBLING_COUNTS = {
    '"HERD_MUSA_DRFT2_DEV_EMBED"': 1,
    '"HERD_MUSA_DRAFT_ROWS_GRAPH"': 1,
    '"HERD_MUSA_DRW2B_R16_GRAPH"': 1,
}

# Consumption: helper invocation of the enabled accessor (l3-asserted).
GATE_ANCHOR = "musa_draft_graph_enabled()"


def read_src() -> str:
    return SEAMS.read_text(errors="replace")


def find_slice(text: str) -> Optional[Tuple[int, int, str]]:
    """Return (start, end_exclusive, slice) of the `on` lambda in musa_draft_graph_enabled."""
    fstart = text.find(f"bool {FUNC}() noexcept {{")
    if fstart < 0:
        return None
    start = text.find("static const bool on", fstart)
    if start < 0:
        return None
    end_marker = "}();"
    end = text.find(end_marker, start)
    if end < 0:
        return None
    end += len(end_marker)
    if end - start > 600:
        return None
    return start, end, text[start:end]


def static_errors(text: str) -> List[str]:
    """Static shape checks; non-empty return means the shape contract is broken."""
    errs: List[str] = []
    found = find_slice(text)
    if found is None:
        return ["R1 FAIL: cannot extract musa_draft_graph_enabled parse slice"]
    _s, _e, sl = found
    if sl.count(QUOTED) != 1:
        errs.append(f"R1 FAIL: quoted env name count in slice != 1 (got {sl.count(QUOTED)})")
    for label, line in (("getenv", GETENV_LINE), ("negated-first-char-return", RETURN_LINE)):
        if sl.count(line) != 1:
            errs.append(f"R1 FAIL: {label} line count != 1 in slice: {line!r}")
    # Current locked shape: NO trailing-NUL check, NO fail-closed branch.
    if "v[1]" in sl:
        errs.append("R1 FAIL: slice must contain no v[1] trailing check (loose first-char shape)")
    if "abort" in sl or "fprintf" in sl:
        errs.append("R3 FAIL: slice must contain no abort/fprintf (silent fallback shape)")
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
        + '\n    std::printf("%d\\n", on ? 1 : 0);\n    return 0;\n}\n'
    )
    exe = workdir / "harness"
    r = subprocess.run(
        [compiler, "-std=c++17", "-O0", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise AssertionError(f"R2 FAIL: harness compile failed:\n{r.stdout}\n{r.stderr}")
    return exe


def run_harness(exe: pathlib.Path, value: Optional[str]) -> Tuple[int, str, str]:
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    r = subprocess.run([str(exe)], capture_output=True, text=True, env=env, timeout=30)
    return r.returncode, r.stdout.strip(), r.stderr


class DraftGraphDefaultTest(unittest.TestCase):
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
        self.assertEqual(self.src.count('std::getenv("HERD_MUSA_DRAFT_GRAPH")'), 1,
                         "R1 FAIL: std::getenv site count != 1")
        # Loose first-char shape: no trailing check, no fail-closed branch.
        self.assertNotIn("v[1]", self.slice_text,
                         "R1 FAIL: slice must have no v[1] trailing check")
        self.assertNotIn("abort", self.slice_text, "R3 FAIL: slice must have no abort")
        self.assertNotIn("fprintf", self.slice_text, "R3 FAIL: slice must have no fprintf")

    def test_r2_semantic_table_cct(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = compile_harness(self.slice_text, pathlib.Path(td))
            self.assertIsNotNone(exe, "R2 FAIL: no C++ compiler available")
            for label, value, expected, rule in SEMANTIC_TABLE:
                with self.subTest(rule=rule, case=label):
                    rc, out, err = run_harness(exe, value)  # type: ignore[arg-type]
                    self.assertEqual(rc, 0,
                                     f"{rule} FAIL: value={value!r} must exit 0 (no abort; rc={rc}, err={err!r})")
                    self.assertEqual(out, "1" if expected else "0",
                                     f"{rule} FAIL: value={value!r} expected {'ON' if expected else 'OFF'}, stdout={out!r}")
                    self.assertNotIn("FATAL", err, f"{rule} FAIL: no FATAL expected for {value!r}")

    def test_r3_illegal_shape_silent_fallback(self) -> None:
        sl = self.slice_text
        # Locked silent fallback: other-garbage values ("abc"/"true"/"2"/
        # " 1") resolve to ON through the negated first-char return; no
        # named stderr, no abort anywhere in the slice.
        self.assertIn(RETURN_LINE, sl, "R3 FAIL: negated first-char return anchor missing")
        self.assertNotIn("abort", sl, "R3 FAIL: no abort may appear in this slice")
        self.assertNotIn("fprintf", sl, "R3 FAIL: no fprintf may appear in this slice")
        self.assertNotIn("stderr", sl, "R3 FAIL: no stderr output may appear in this slice")

    def test_r4_consumption_gates_and_counts(self) -> None:
        # Quoted-name count baseline for THIS env (grouped seams.cpp only).
        self.assertEqual(self.src.count(QUOTED), 1, "R4 FAIL: quoted baseline != 1")
        for name, want in SIBLING_COUNTS.items():
            self.assertEqual(self.src.count(name), want,
                             f"R4 FAIL: sibling {name} baseline != {want}")
            self.assertNotIn(name, self.slice_text,
                             f"R4 FAIL: slice must not mention sibling {name}")
        # The accessor is invoked by the Whole-Draft Graph helper (l3 contract):
        # at least the definition plus at least one call site.
        self.assertGreaterEqual(self.src.count(GATE_ANCHOR), 2,
                                f"R4 FAIL: expected definition + call site of {GATE_ANCHOR} "
                                f"(got {self.src.count(GATE_ANCHOR)})")

    def _mutant_outcome(self, mutant_slice: str, value: Optional[str]) -> Tuple[int, str, str]:
        with tempfile.TemporaryDirectory() as td:
            exe = compile_harness(mutant_slice, pathlib.Path(td))
            self.assertIsNotNone(exe, "R5 FAIL: mutant compile needs a compiler")
            return run_harness(exe, value)  # type: ignore[arg-type]

    def test_r5_mutants_killed(self) -> None:
        sl = self.slice_text
        # M1: flip the default polarity by dropping the negation.
        # `return (v && v[0] == '0');` -- only first-char-'0' is ON.
        m1 = sl.replace(RETURN_LINE, "return (v && v[0] == '0');")
        self.assertNotEqual(m1, sl, "R5 M1 setup: drop-negation replacement did not apply")
        rc, out, _err = self._mutant_outcome(m1, None)
        self.assertEqual((rc, out), (0, "0"),
                         "R5_M1_DROP_NEGATION FAIL: mutant(unset) must be OFF (baseline ON); mutant survived")
        rc, out, _err = self._mutant_outcome(m1, "0")
        self.assertEqual((rc, out), (0, "1"),
                         "R5_M1_DROP_NEGATION FAIL: mutant('0') must be ON (baseline OFF)")

        # M2: add a trailing-NUL check (exact-"0" only). Baseline is loose:
        # first-char '0' values "00"/"0abc" are OFF; the mutant must flip
        # them ON. Distinguishing witness: "00".
        m2 = sl.replace("v[0] == '0'", "v[0] == '0' && v[1] == '\\0'", 1)
        self.assertNotEqual(m2, sl, "R5 M2 setup: add-NUL replacement did not apply")
        rc, out, _err = self._mutant_outcome(m2, "00")
        self.assertEqual((rc, out), (0, "1"),
                         "R5_M2_ADD_NUL FAIL: mutant('00') must be ON (baseline loose-OFF); mutant survived")
        rc, out, _err = self._mutant_outcome(m2, "0abc")
        self.assertEqual((rc, out), (0, "1"),
                         "R5_M2_ADD_NUL FAIL: mutant('0abc') must be ON (baseline loose-OFF)")
        rc, out, _err = self._mutant_outcome(m2, "0")
        self.assertEqual((rc, out), (0, "0"),
                         "R5_M2_ADD_NUL FAIL: mutant('0') must stay OFF (exact)")

        # M3: change the OFF judgement character '0' -> '1'.
        # Only first-char-'1' values become OFF; "0" flips ON.
        m3 = sl.replace("v[0] == '0'", "v[0] == '1'", 1)
        self.assertNotEqual(m3, sl, "R5 M3 setup: char-change replacement did not apply")
        rc, out, _err = self._mutant_outcome(m3, "0")
        self.assertEqual((rc, out), (0, "1"),
                         "R5_M3_CHAR_0TO1 FAIL: mutant('0') must be ON (baseline OFF); mutant survived")
        rc, out, _err = self._mutant_outcome(m3, "1")
        self.assertEqual((rc, out), (0, "0"),
                         "R5_M3_CHAR_0TO1 FAIL: mutant('1') must be OFF (baseline ON)")

        # M4: constant-ON (drop the env read entirely). Only value '0'
        # distinguishes it from the baseline.
        m4 = sl.replace(RETURN_LINE, "return true;")
        self.assertNotEqual(m4, sl, "R5 M4 setup: constant-ON replacement did not apply")
        rc, out, _err = self._mutant_outcome(m4, "0")
        self.assertEqual((rc, out), (0, "1"),
                         "R5_M4_CONST_ON FAIL: mutant('0') must be ON (baseline OFF); mutant survived")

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
