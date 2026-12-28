#!/usr/bin/env python3
"""Wave X43 Adversarial Static Contract: HERD_MUSA_DRW2B_R16_GRAPH parse semantics.

Scope (only this env, only current semantics):
  - Site: features/grouped-moe/src/seams.cpp, std::getenv("HERD_MUSA_DRW2B_R16_GRAPH")
    at ~:17150 at authoring time (file md5 5f68e62e0666f8bc2728e70020dbada2 at start;
    a concurrent dev edits a far region ~:5766, so anchors are by verbatim text,
    never by frozen line number).
  - Locked semantics (verbatim): static const bool drw2b_r16_graph = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_DRW2B_R16_GRAPH");
        return v && v[0] == '1' && v[1] == '\\0';
    }();
    i.e. ON iff the value is exactly the single character "1" (trailing-NUL check
    present). Every other value (unset, "", "0", "00", "0x", "10", "1abc", "abc",
    " 1", "true", "2", ...) silently falls back to false/OFF: there is NO
    fprintf/abort fail-closed branch in this slice at authoring time, and this
    test locks that silent-fallback behaviour as-is.
  - Illegal-value handling locked: silent fallback to false via the verbatim
    `return v && v[0] == '1' && v[1] == '\\0';` (no named stderr, no abort).
  - Count baseline (grouped seams.cpp only, quoted full name):
    "HERD_MUSA_DRW2B_R16_GRAPH" == 1.
  - Consumption (one sentence): drw2b_r16_graph is passed as the trailing
    allow_graph argument to sym_pp_draft_rows_and_batch_fused_argmax(...) in the
    sub_m in [5..8] single-pass branch (true => graph capture may be attempted
    for DRW2B_R16, false => eager execution); execution/graph-key counts are
    NOT verified here.

Non-goals: no real-hardware run; no claim to tighten parsing, flip the default,
or implement the fixed-shape graph (the default-OFF rationale is the graph-key
explosion: random hit-subsets + d_dst/h_dst pointers create 128+ cold MUSA
Graph captures, ~3.64 ms/beat, per the seams.cpp X20-A comment and AGENTS.md
SS7.11/SS7.15.4). This file only locks the current parse semantics, illegal
handling, and count baseline.

Division of labour (independent neighbours, never conflated):
  - HERD_MUSA_DRAFT_GRAPH (grouped seams.cpp ~:5914): loose default-ON,
    `return !(v && v[0] == '0');` -- different env, opposite default.
  - HERD_MUSA_DRAFT_ROWS_GRAPH (grouped seams.cpp ~:5898): loose first-char,
    `return v && v[0] == '1';` -- NO trailing-NUL check, so "10" is ON there
    but OFF here; the "10"/"1abc" cases below are the distinguishing witnesses.
  - HERD_MUSA_BATCHED_DRAFT (grouped seams.cpp ~:10063, ~:10982, count 2):
    loose default-ON `!(v && v[0] == '0')` -- another QA domain reads the same file.
  Inventory source: quoted-exact-name grep over features/grouped-moe/tests/ and
  features/batch-copy-draft/tests/ (0 hits) plus drw2b-mention grep. Pre-existing
  mentions: musa_wave_x21c_drw2b_singlepass_r16_test.py locks only that the
  variable drw2b_r16_graph is forwarded as allow_graph (and the separate
  fail-closed HERD_MUSA_DRW2B_SINGLEPASS_R16 toggle); it does NOT lock this
  env's parse-semantics table or a flipped-default mutant, so it is not a
  duplicate. musa_wave_x34a_* contains no DRW2B mention; x20a/x24a/x33a/x35b/x9b
  drw2b files contain no quoted HERD_MUSA_DRW2B_R16_GRAPH. Hence this file is new.

Method: extract the live lambda slice verbatim, compile it in a CCT subprocess
harness, and run the required value table; mutants are applied ONLY inside the
extracted slice (never a whole-file replace, so sibling switches cannot be hit).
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
ENV_NAME = "HERD_MUSA_DRW2B_R16_GRAPH"
QUOTED = '"HERD_MUSA_DRW2B_R16_GRAPH"'
VAR = "drw2b_r16_graph"

# (label, env value or None=unset, expected bool, rule id)
SEMANTIC_TABLE: List[Tuple[str, Optional[str], bool, str]] = [
    ("unset", None, False, "R2_SEM_UNSET_FALSE"),
    ("empty", "", False, "R2_SEM_EMPTY_FALSE"),
    ("zero", "0", False, "R2_SEM_ZERO_FALSE"),
    ("00", "00", False, "R2_SEM_00_FALSE"),
    ("0x", "0x", False, "R2_SEM_0X_FALSE"),
    ("1", "1", True, "R2_SEM_EXACT_1_TRUE"),
    ("10", "10", False, "R2_SEM_10_FALSE"),
    ("1abc", "1abc", False, "R2_SEM_1ABC_FALSE"),
    ("abc", "abc", False, "R2_SEM_ABC_FALSE"),
    ("space1", " 1", False, "R2_SEM_SPACE1_FALSE"),
    ("true", "true", False, "R2_SEM_TRUE_FALSE"),
    ("2", "2", False, "R2_SEM_2_FALSE"),
    ("11", "11", False, "R2_SEM_11_FALSE"),
]

# Sibling quoted-name count baseline in grouped seams.cpp (independent locks).
SIBLING_COUNTS = {
    '"HERD_MUSA_DRAFT_GRAPH"': 1,
    '"HERD_MUSA_DRAFT_ROWS_GRAPH"': 1,
    '"HERD_MUSA_BATCHED_DRAFT"': 2,
}

CONSUME_ANCHOR = "ded_d_picks, ded_h_picks, drbt_slot, drw2b_r16_graph"


def find_slice(text: str) -> Optional[Tuple[int, int, str]]:
    """Return (start, end_exclusive, slice) of the drw2b_r16_graph lambda."""
    start = text.find(f"static const bool {VAR}")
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


def compile_harness(slice_text: str, workdir: pathlib.Path) -> Optional[pathlib.Path]:
    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        return None
    src = workdir / "harness.cpp"
    binary = workdir / "harness"
    src.write_text(
        "#include <cstdlib>\n#include <iostream>\n"
        + slice_text
        + "\nint main() { std::cout << (drw2b_r16_graph ? 1 : 0); return 0; }\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [compiler, "-std=c++20", "-O0", "-o", str(binary), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        return None
    return binary


def run_case(binary: pathlib.Path, value: Optional[str]) -> Optional[str]:
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    proc = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=30, env=env,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def check_source(text: str, run_semantics: bool = True) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    # R1: parse site + quoted-name count baseline (this file only).
    count = text.count(QUOTED)
    if count != 1:
        errs.append(("R1_PARSE_SITE_COUNT",
                     f"expected exactly 1 quoted {QUOTED} in grouped seams.cpp, got {count}"))
    site_lines = [ln for ln in text.splitlines() if QUOTED in ln]
    if len(site_lines) != 1 or "std::getenv" not in site_lines[0]:
        errs.append(("R1_PARSE_GETENV_ANCHOR",
                     f"single site line must contain std::getenv({QUOTED}); got {site_lines!r}"))

    # R1: sibling counts (independence guard; quoted full names only).
    for quoted, expected in SIBLING_COUNTS.items():
        got = text.count(quoted)
        if got != expected:
            errs.append(("R1_SIBLING_COUNTS",
                         f"expected count {expected} for {quoted} in grouped seams.cpp, got {got}"))

    found = find_slice(text)
    if found is None:
        errs.append(("R1_PARSE_EXTRACT_FAILED",
                     "could not extract `static const bool drw2b_r16_graph = []...}();` slice"))
        return errs
    start, end, sl = found

    if QUOTED not in sl or "HERD_MUSA_DRAFT_GRAPH" in sl or "HERD_MUSA_BATCHED_DRAFT" in sl:
        errs.append(("R1_SLICE_ISOLATION",
                     "extracted slice must contain only HERD_MUSA_DRW2B_R16_GRAPH"))
    if "v[0] == '1'" not in sl:
        errs.append(("R1_EXACT_CHAR_1", "slice must contain verbatim v[0] == '1'"))
    if "v[1] == '\\0'" not in sl:
        errs.append(("R1_TAIL_NUL_CHECK", "slice must contain verbatim v[1] == '\\0'"))
    if "return v &&" not in sl:
        errs.append(("R1_RETURN_PREFIX", "slice must contain verbatim `return v &&` (silent OFF fallback)"))
    if "abort" in sl or "fprintf" in sl:
        errs.append(("R1_NO_FAILCLOSED_IN_SLICE",
                     "current locked semantics: no abort/fprintf in this slice (silent OFF)"))

    # R1: consumption -- variable forwarded as allow_graph after the parse slice.
    consume_at = text.find(CONSUME_ANCHOR)
    if consume_at < 0 or consume_at < end or consume_at - end > 2000:
        errs.append(("R1_CONSUME_ALLOW_GRAPH",
                     "must pass drw2b_r16_graph right after parse slice as allow_graph "
                     f"(`{CONSUME_ANCHOR}`); consume_at={consume_at} slice_end={end}"))

    if not run_semantics:
        return errs

    # R2: compiled-slice CCT semantics (each case is its own process/env).
    with tempfile.TemporaryDirectory(prefix="x43_drw2b_r16_") as td:
        binary = compile_harness(sl, pathlib.Path(td))
        if binary is None:
            errs.append(("R2_HARNESS_COMPILE_FAILED", "could not compile extracted parse slice"))
            return errs
        for label, value, expected, rule in SEMANTIC_TABLE:
            got = run_case(binary, value)
            want = "1" if expected else "0"
            if got != want:
                errs.append((rule,
                             f"env {ENV_NAME}={value!r}: expected {want}, got {got!r}"))
    return errs


def mutate_slice(text: str, old: str, new: str) -> str:
    """Replace exactly one occurrence inside the extracted slice only."""
    found = find_slice(text)
    assert found is not None, "live slice must exist"
    start, end, sl = found
    assert sl.count(old) == 1, f"mutant anchor {old!r} must occur once in slice, got {sl.count(old)}"
    return text[:start] + sl.replace(old, new, 1) + text[end:]


class Drw2bR16GraphDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.live = SEAMS.read_text(encoding="utf-8", errors="ignore")

    def test_live_contract_green(self) -> None:
        errs = check_source(self.live)
        self.assertEqual([], errs)

    def test_mutant_flip_char_killed(self) -> None:
        # '1' -> '0': only exact "0" would turn ON; "1" must stay the sole ON case.
        mutant = mutate_slice(self.live, "v[0] == '1'", "v[0] == '0'")
        rules = [r for r, _ in check_source(mutant)]
        self.assertIn("R2_SEM_EXACT_1_TRUE", rules)

    def test_mutant_drop_tail_check_killed(self) -> None:
        # Deleting && v[1] == '\0' degenerates to loose first-char (DRAFT_ROWS_GRAPH
        # shape): "10"/"1abc" would flip ON. Distinguishing witness: "10".
        mutant = mutate_slice(self.live, " && v[1] == '\\0'", "")
        rules = [r for r, _ in check_source(mutant)]
        self.assertIn("R2_SEM_10_FALSE", rules)
        self.assertIn("R2_SEM_1ABC_FALSE", rules)

    def test_mutant_flip_default_killed(self) -> None:
        # !v || ... flips the unset default ON (the fallback change). Witness: unset.
        mutant = mutate_slice(self.live, "return v &&", "return !v ||")
        rules = [r for r, _ in check_source(mutant)]
        self.assertIn("R2_SEM_UNSET_FALSE", rules)

    def test_strip_parse_point_red_not_vacuous(self) -> None:
        # Stripping the parse point (keep only the variable) must go red via the
        # extraction rule, proving the suite is not vacuous.
        found = find_slice(self.live)
        assert found is not None
        start, end, _sl = found
        mutant = self.live[:start] + "static const bool drw2b_r16_graph = false;" + self.live[end:]
        errs = check_source(mutant, run_semantics=False)
        self.assertNotEqual([], errs)
        self.assertIn("R1_PARSE_EXTRACT_FAILED", [r for r, _ in errs])
        self.assertIn("R1_PARSE_SITE_COUNT", [r for r, _ in errs])


if __name__ == "__main__":
    unittest.main(verbosity=2)
