#!/usr/bin/env python3
"""Wave X43 Adversarial Static Contract: HERD_MUSA_DRAFT_ROWS_GRAPH parse semantics.

Scope (only this env, only current semantics):
  - Site: features/grouped-moe/src/seams.cpp, function
    musa_draft_rows_graph_enabled() noexcept, at ~:5902 at authoring time
    (file md5 a1d6c0ffa5207f5686e02339c92e822b at start; anchors are by
    verbatim text / function name, never by frozen line number).
    Verbatim parse slice (single site):
        static const bool on = [] {
            const char* v = std::getenv("HERD_MUSA_DRAFT_ROWS_GRAPH");
            return v && v[0] == '1';
        }();
    i.e. LOOSE first-character parsing with NO trailing-NUL check on any
    branch and NO fail-closed branch: the graph is ON only when the value
    is non-null and its FIRST character is '1'. Hence unset / "" -> OFF;
    "0" / "00" / "0x" / "0abc" / "01" / "abc" / " 1" / "true" / "2" -> OFF;
    "1" / "10" / "1abc" -> ON. There is no v[1] == '\\0' anywhere in this
    slice at authoring time. Default is OFF (opt-in '=1').
  - Illegal-value handling locked: silent fallback to OFF via the verbatim
    first-char return (no named stderr, no abort) -- asserted as baseline;
    this file does not advocate adding an abort.
  - Count baseline (grouped seams.cpp only, quoted full name):
    "HERD_MUSA_DRAFT_ROWS_GRAPH" == 1 (the single getenv site). The helper
    musa_draft_rows_graph_enabled() occurs exactly 3 times: 1 definition
    + 2 call sites (draft_rows morph guard `if (!... || ...)` at ~:10432
    and DRWB `allow_graph` at ~:10774). Quoted-full-name counting is
    mandatory because HERD_MUSA_DRAFT_GRAPH is a prefix substring.
  - Consumption (one sentence): musa_draft_rows_graph_enabled() gates the
    Qwen4::draft_rows MUSA Graph capture path and the DRWB allow_graph, so
    ON admits those graph paths (subject to their other guards) and OFF
    falls back to the original draft_rows / ungraphed path; execution is
    NOT verified here.

Non-goals: no real-hardware run; no claim to tighten parsing, loosen
parsing, flip the default, or add/remove any fallback behaviour. This
file only locks the current parse semantics, illegal handling, and count
baseline.

Division of labour (independent neighbours, never conflated):
  - musa_wave_l5_draft_rows_graph_test.py (prior owner of this env):
    locks seam registration, draft_rows guards/wkey/2-slot ring, eval
    trailing-sync removal and g_attn_xn_cache; for THIS env it only runs
    _check_env_opt_in shape regex (line 1147: `[0] == '1'` or strcmp) and
    carries a flipped-default mutant (lines 1668-1669) against its
    in-file SYNTHETIC copy MINIMAL_COMPLIANT_SYNTHETIC, not against the
    live slice. It has NO compiled value semantics table and NO
    live-slice mutant. (Its docstring line 11 "defaults ON (=0 falls
    back)" is stale relative to the live default-OFF opt-in slice; that
    drift is exactly what this file pins by compiled execution.)
  - HERD_MUSA_DRAFT_GRAPH (grouped seams.cpp): loose first-char negated
    `!(v && v[0] == '0')` -- default ON, opposite polarity; locked by
    musa_wave_x43_draft_graph_default_test.py (division note :48, quoted
    count of this env at :120).
  - HERD_MUSA_DRFT2_DEV_EMBED (grouped seams.cpp): exact single-char
    parse with trailing-NUL checks and fail-closed FATAL+abort; locked
    by musa_wave_x43_drft2_dev_embed_default_test.py (division note :48,
    count at :123).
  - HERD_MUSA_DRW2B_R16_GRAPH (grouped seams.cpp): exact "1" with NUL
    check but default OFF and silent fallback; locked by
    musa_wave_x43_drw2b_r16_graph_default_test.py (division note :38,
    count at :94).
  Inventory source: quoted-exact-name grep for
  "HERD_MUSA_DRAFT_ROWS_GRAPH" over features/grouped-moe/tests/*.py and
  features/batch-copy-draft/tests/*.py at authoring time. Prior mentions:
  musa_wave_l5_draft_rows_graph_test.py:11,1147,1447,1668-1669 (above),
  musa_wave_n15a_drwb_store_position_test.py:818-822 (sets the env in an
  integration harness; no parse contract), and the three sibling X43
  division/count notes above. None lock this env's compiled value
  semantics or carry a live-slice mutant, so this file is new.

Method: extract the live helper verbatim, compile it in a CCT subprocess
harness (g++), and run the required value table plus first-char
witnesses, asserting exact ON/OFF for every value (no abort anywhere).
Mutants are applied ONLY inside the extracted live slice (never a
whole-file replace: musa_sym_pp_draft_enabled and
musa_draft_graph_enabled sit adjacent with related loose shapes, so a
global replace would hit sibling switches).
Algorithm G axes: env-value axis (unset/empty/first-char-1/multi-char-
1x/leading-space/word/other-digit/first-char-0) x outcome axis (ON/OFF);
the collision pair "1" vs "10" and the witness pair "1" vs "01" isolate
the first-char-only axis (absence of any trailing check).
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from typing import Optional

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS_CPP = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"
ENV_NAME = "HERD_MUSA_DRAFT_ROWS_GRAPH"
HELPER = "musa_draft_rows_graph_enabled"


def _extract_helper(src: str) -> str:
    """Verbatim text of helper definition (brace-balanced, comment-aware)."""
    m = re.search(rf"\bbool\s+{re.escape(HELPER)}\s*\([^)]*\)[^{{;]*\{{", src)
    assert m is not None, f"R1 FAIL: helper {HELPER}() definition not found"
    start = m.start()
    i = src.find("{", m.start())
    depth = 0
    in_line = in_block = in_str = in_chr = False
    while i < len(src):
        c = src[i]
        nxt = src[i + 1] if i + 1 < len(src) else ""
        if in_line:
            if c == "\n":
                in_line = False
        elif in_block:
            if c == "*" and nxt == "/":
                in_block = False
                i += 1
        elif in_str:
            if c == "\\":
                i += 1
            elif c == '"':
                in_str = False
        elif in_chr:
            if c == "\\":
                i += 1
            elif c == "'":
                in_chr = False
        else:
            if c == "/" and nxt == "/":
                in_line = True
                i += 1
            elif c == "/" and nxt == "*":
                in_block = True
                i += 1
            elif c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return src[start : i + 1]
        i += 1
    raise AssertionError(f"R1 FAIL: unbalanced braces in {HELPER}()")


def _compile_harness(slice_text: str, workdir: pathlib.Path) -> Optional[pathlib.Path]:
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        return None
    src = workdir / "harness.cpp"
    exe = workdir / "harness"
    src.write_text(
        '#include <cstdlib>\n#include <cstdio>\n\n'
        + slice_text
        + f'\nint main() {{ std::printf("%d\\n", {HELPER}() ? 1 : 0); return 0; }}\n',
        encoding="utf-8",
    )
    r = subprocess.run(
        [compiler, "-std=c++17", "-O0", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    if r.returncode != 0:
        raise AssertionError(f"R2 FAIL: harness compile failed:\n{r.stdout}\n{r.stderr}")
    return exe


def _run_case(exe: pathlib.Path, value: Optional[str]) -> tuple[int, str, str]:
    env = {k: v for k, v in os.environ.items() if k != ENV_NAME}
    if value is not None:
        env[ENV_NAME] = value
    r = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    return r.returncode, r.stdout.strip(), r.stderr


# value -> locked ON(1)/OFF(0) under live loose first-char '1' semantics.
SEMANTIC_TABLE: list[tuple[Optional[str], int]] = [
    (None, 0),      # unset -> OFF (default OFF; contrast DRAFT_GRAPH default ON)
    ("", 0),        # empty -> OFF (first char is NUL, not '1')
    ("0", 0),
    ("00", 0),
    ("0x", 0),
    ("1", 1),
    ("10", 1),      # loose: no trailing-NUL check
    ("1abc", 1),    # loose: first char only
    ("abc", 0),
    (" 1", 0),      # leading space: first char is ' ', not '1'
    ("true", 0),
    ("2", 0),
    ("01", 0),      # witness: first char '0' -> OFF even though contains '1'
    ("0abc", 0),
]


class TestDraftRowsGraphDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.slice_text = _extract_helper(cls.src)

    # R1: parse point exists; verbatim anchors; no trailing/abort machinery.
    def test_r1_live_slice_anchors(self) -> None:
        s = self.slice_text
        self.assertIn(f'std::getenv("{ENV_NAME}")', s, "R1 FAIL: getenv anchor missing")
        self.assertIn("return v && v[0] == '1';", s, "R1 FAIL: loose first-char return drifted")
        self.assertNotIn("v[1]", s, "R1 FAIL: trailing-NUL check appeared in slice")
        self.assertNotIn("abort", s, "R3 FAIL: slice gained abort (illegal handling changed)")
        self.assertNotIn("fprintf", s, "R3 FAIL: slice gained named stderr (illegal handling changed)")

    # R4 (count): quoted full-name baselines in grouped seams.cpp only.
    def test_r4_quoted_count_baseline(self) -> None:
        quoted = f'"{ENV_NAME}"'
        self.assertEqual(self.src.count(f'getenv("{ENV_NAME}")'), 1,
                         "R4 FAIL: getenv quoted-full-name count baseline drifted")
        self.assertEqual(self.src.count(quoted), 1,
                         "R4 FAIL: quoted-full-name count baseline drifted")
        # Helper: exactly 1 definition + 2 call sites.
        occ = [m.start() for m in re.finditer(rf"\b{HELPER}\s*\(", self.src)]
        self.assertEqual(len(occ), 3, f"R4 FAIL: helper occurrences={len(occ)}, expected 3 (1 def + 2 calls)")
        defs = [m.start() for m in re.finditer(rf"\bbool\s+{HELPER}\s*\(", self.src)]
        self.assertEqual(len(defs), 1, "R4 FAIL: helper definition count drifted")

    # R2: compiled semantic table over the live slice (CCT subprocess).
    def test_r2_compiled_semantic_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            exe = _compile_harness(self.slice_text, pathlib.Path(td))
            self.assertIsNotNone(exe, "R2 FAIL: no C++ compiler available")
            assert exe is not None
            for value, want in SEMANTIC_TABLE:
                rc, out, err = _run_case(exe, value)
                self.assertEqual(rc, 0, f"R2 FAIL: value={value!r} rc={rc} (abort/crash?) stderr={err!r}")
                self.assertEqual(out, str(want), f"R2 FAIL: value={value!r} got={out!r} want={want}")
                self.assertEqual(err, "", f"R3 FAIL: value={value!r} unexpected stderr={err!r}")

    # R5: mutants confined to the extracted live slice; each must be killed
    # by its distinguishing case, and must AGREE on its negative control
    # (stripped negative example: mutant indistinguishable there).
    def _check_mutant(self, mut_name: str, rule: str, old: str, new: str,
                      distinguishing: list[tuple[Optional[str], int]], controls: list[tuple[Optional[str], int]]) -> None:
        self.assertEqual(self.slice_text.count(old), 1, f"{rule} FAIL: mutant anchor {mut_name} not unique in slice")
        mutant = self.slice_text.replace(old, new, 1)
        with tempfile.TemporaryDirectory() as td:
            exe = _compile_harness(mutant, pathlib.Path(td))
            self.assertIsNotNone(exe, f"{rule} FAIL: mutant {mut_name} compile needs a compiler")
            assert exe is not None
            for value, live_want in distinguishing:
                rc, out, _err = _run_case(exe, value)
                got = int(out) if rc == 0 and out in ("0", "1") else -1
                self.assertNotEqual(got, live_want,
                                    f"{rule} FAIL: mutant {mut_name} ESCAPED on distinguishing value={value!r} (got={got}, live={live_want})")
            for value, live_want in controls:
                rc, out, _err = _run_case(exe, value)
                self.assertEqual(rc, 0, f"{rule} FAIL: mutant {mut_name} control value={value!r} rc={rc}")
                self.assertEqual(out, str(live_want),
                                 f"{rule} FAIL: mutant {mut_name} must agree on control value={value!r}")

    def test_r5_mutants_killed(self) -> None:
        # M1 flip default: opt-in -> default-ON negated form.
        self._check_mutant(
            "M1_flip_default", "R5/M1",
            "return v && v[0] == '1';", "return !(v && v[0] == '0');",
            distinguishing=[(None, 0), ("", 0), ("abc", 0), ("2", 0)],
            controls=[("1", 1), ("0", 0), ("01", 0)],  # stripped negatives: mutant agrees here
        )
        # M2 criterion char '1' -> '0'.
        self._check_mutant(
            "M2_criterion_char", "R5/M2",
            "v[0] == '1'", "v[0] == '0'",
            distinguishing=[("0", 0), ("00", 0), ("1", 1), ("10", 1)],
            controls=[("abc", 0), (None, 0)],
        )
        # M3 add strict trailing-NUL check (exact-"1" only).
        self._check_mutant(
            "M3_trailing_nul", "R5/M3",
            "return v && v[0] == '1';", "return v && v[0] == '1' && v[1] == '\\0';",
            distinguishing=[("10", 1), ("1abc", 1)],
            controls=[("1", 1), (None, 0), ("0", 0)],
        )

    def test_r5_mutant_m4_drop_null_guard_crashes_unset(self) -> None:
        # M4: drop the null guard -> dereferences null on unset; "1" still ON.
        mutant = self.slice_text.replace("return v && v[0] == '1';", "return v[0] == '1';", 1)
        self.assertNotEqual(mutant, self.slice_text, "R5/M4 FAIL: anchor not replaced")
        with tempfile.TemporaryDirectory() as td:
            exe = _compile_harness(mutant, pathlib.Path(td))
            self.assertIsNotNone(exe, "R5/M4 FAIL: no compiler")
            assert exe is not None
            rc, _out, _err = _run_case(exe, None)
            self.assertNotEqual(rc, 0, "R5/M4 FAIL: mutant escaped (unset must crash without null guard)")
            rc1, out1, _e1 = _run_case(exe, "1")
            self.assertEqual((rc1, out1), (0, "1"), "R5/M4 FAIL: control '1' must stay ON")


if __name__ == "__main__":
    unittest.main(verbosity=2)
