#!/usr/bin/env python3
"""Wave X43 adversarial static-contract test for
HERD_MUSA_IMMA_U4_DENSE parsing in features/grouped-moe/src/seams.cpp.

Scope (locks ONLY current semantics / illegal-value handling / quoted
count baseline; asserts nothing about tightening or flipping any
default, and runs no real-hardware path):
  * Locates the `static const bool u4_dense_on` lambda inside
    `musa_upload_as` by verbatim text (line numbers are reference only;
    seams.cpp md5 a1d6c0ffa5207f5686e02339c92e822b at lock time;
    text anchors, never line numbers, are asserted).
  * Compiles the extracted lambda body into a tiny host harness and
    drives it (CCT-style) over the full input domain below, locking
    the exact return value per input.
  * Locks illegal handling as observed on site: no clamping --
    no abort / fprintf / tail check in the parse slice; every
    value whose first char is not '0' (including garbage) means ON.
  * Locks the consumption gates by verbatim anchor text only.

On-site parse shape at lock time (seams.cpp, verified by grep/read):
    static const bool u4_dense_on = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_U4_DENSE");
        return !(v && v[0] == '0');
    }();
Judgement form: loose first-character test. Result is false (OFF)
iff the variable is set AND its first character is '0'; unset,
empty string, and every other first character mean true (ON).
There is NO full-string compare, NO numeric parse, NO v[1] tail
check, and NO fail-closed abort: illegal values silently mean ON.

Consumption (one line each, not executed here):
  * sym_tp2 path: `if (u4_dense_on && gm::imma_u4_eligible_shape(...))`
    gates use_u4_s selection; OFF keeps use_u4_s false (U8 path).
  * main path: `if (u4_dense_on && gm::imma_u4_eligible_shape(...))`
    gates use_u4 selection; OFF keeps use_u4 false (U8 path).
  * The parsed bool is also forwarded positionally to
    musa_upload_as_sym_tp2 (u4_dense_on parameter).

Division of labour (independent neighbours, never mixed):
  HERD_MUSA_IMMA_OUTPUT is locked by
  musa_wave_x43_imma_output_default_test.py (exact strcmp, silent
  fall-back to 0); HERD_MUSA_IMMA_ROUTER is another pending lock
  item; HERD_MUSA_IMMA_ALL_U4 is an unlocked candidate. This file
  pins only HERD_MUSA_IMMA_U4_DENSE (quoted full name).
Inventory source (2026-12-17): `grep -rn HERD_MUSA_IMMA_U4_DENSE
features/grouped-moe/tests/` -> only mentions in
musa_wave_x43_imma_output_default_test.py (division-of-labour prose
plus a sibling-not-in-slice pop assertion); that file asserts no
default, no branch semantics and carries no flip-default mutant
for this variable, so no de-dup stop applies.

Run: PYTHONDONTWRITEBYTECODE=1 python3 \
  features/grouped-moe/tests/musa_wave_x43_imma_u4_dense_default_test.py
"""

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SEAMS = REPO / "features" / "grouped-moe" / "src" / "seams.cpp"
ENV_NAME = "HERD_MUSA_IMMA_U4_DENSE"
QUOTED = '"' + ENV_NAME + '"'

# (env value | None=unset, expected on/off, case tag)
# Required domain + witnesses pinning the loose first-char shape:
# "0abc"/"01" prove no full-string/tail check; " 0" proves the
# test is on v[0] itself (a leading space means ON).
CASES = [
    (None, True, "unset"),
    ("", True, "empty"),
    ("0", False, "literal-0"),
    ("00", False, "double-zero"),
    ("0x", False, "zero-x"),
    ("0abc", False, "zero-abc-nontail"),
    ("01", False, "zero-one"),
    ("1", True, "literal-1"),
    ("10", True, "one-zero"),
    ("1abc", True, "one-abc"),
    ("abc", True, "abc"),
    (" 1", True, "space-one"),
    (" 0", True, "space-zero"),
    ("true", True, "true"),
    ("2", True, "two"),
]

HARNESS_TMPL = r"""
#include <cstdlib>
#include <cstring>
#include <cstdio>
static int parse_u4_dense_on() {
@@BODY@@
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "__UNSET__") == 0) {
        ::unsetenv("HERD_MUSA_IMMA_U4_DENSE");
    } else {
        ::setenv("HERD_MUSA_IMMA_U4_DENSE", argv[1], 1);
    }
    std::printf("%d\n", parse_u4_dense_on() ? 1 : 0);
    return 0;
}
"""


def read_seams() -> str:
    return SEAMS.read_text(encoding="utf-8", errors="replace")


def extract_body(text: str) -> str:
    """Return verbatim lambda body of `static const bool u4_dense_on`."""
    anchor = "static const bool u4_dense_on"
    i = text.find(anchor)
    assert i >= 0, "R1_PARSE_ANCHOR_MISSING: no `static const bool u4_dense_on`"
    brace = text.find("{", i)
    end = text.find("}();", brace)
    assert brace >= 0 and end > brace, "R1_PARSE_BODY_UNBOUNDED"
    return text[brace + 1 : end]


def compile_harness(body: str, workdir: Path, tag: str):
    src = workdir / f"harness_{tag}.cpp"
    exe = workdir / f"harness_{tag}"
    src.write_text(HARNESS_TMPL.replace("@@BODY@@", body), encoding="utf-8")
    cp = subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-o", str(exe), str(src)],
        capture_output=True, text=True, timeout=120,
    )
    return exe, cp


def run_case(exe: Path, value) -> bool:
    arg = "__UNSET__" if value is None else value
    cp = subprocess.run([str(exe), arg], capture_output=True, text=True, timeout=30)
    assert cp.returncode == 0, f"harness rc={cp.returncode} stderr={cp.stderr!r}"
    out = cp.stdout.strip()
    assert out in ("0", "1"), f"harness bad output {out!r}"
    return out == "1"


class TestImmaU4DenseDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read_seams()
        cls.body = extract_body(cls.text)
        cls._tmp = tempfile.TemporaryDirectory(prefix="x43_imma_u4_dense_")
        cls.workdir = Path(cls._tmp.name)
        exe, cp = compile_harness(cls.body, cls.workdir, "base")
        assert cp.returncode == 0, (
            f"R3_HARNESS_COMPILE_FAILED rc={cp.returncode}\n{cp.stderr}"
        )
        cls.base_exe = exe

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    # R1: parse point + verbatim anchors + quoted count baseline.
    def test_r1_anchor_and_count(self):
        self.assertIn(
            f'std::getenv({QUOTED})', self.text,
            "R1_GETENV_ANCHOR_MISSING",
        )
        # Exactly one quoted-getenv site in this file at lock time.
        self.assertEqual(
            self.text.count(QUOTED), 1,
            f"R1_QUOTED_COUNT_DRIFT count={self.text.count(QUOTED)} expected=1",
        )
        for lit in ("return !(v && v[0] == '0');",):
            self.assertIn(lit, self.body, f"R1_SLICE_ANCHOR_MISSING lit={lit!r}")

    # R2: on-site illegal handling is loose ON, NOT fail-closed,
    # and there is no tail check.
    def test_r2_loose_on_not_abort(self):
        self.assertNotIn("abort", self.body, "R2_UNEXPECTED_ABORT_IN_SLICE")
        self.assertNotIn("fprintf", self.body, "R2_UNEXPECTED_FPRINTF_IN_SLICE")
        self.assertNotIn("v[1]", self.body, "R2_UNEXPECTED_TAIL_CHECK_IN_SLICE")
        self.assertNotIn("strcmp", self.body, "R2_UNEXPECTED_FULLSTRCMP_IN_SLICE")
        # Independence: slice must not reference sibling switches.
        for sib in ("HERD_MUSA_IMMA_ALL_U4", "HERD_MUSA_IMMA_ROUTER",
                    "HERD_MUSA_IMMA_OUTPUT"):
            self.assertNotIn(sib, self.body, f"R2_SIBLING_MIXED sib={sib}")

    # R3: CCT semantic table over the compiled real parse body.
    def test_r3_cct_semantics(self):
        for value, expected, tag in CASES:
            got = run_case(self.base_exe, value)
            self.assertEqual(
                got, expected,
                f"R3_SEMANTICS_MISMATCH case={tag} input={value!r} "
                f"expected={expected} got={got}",
            )

    # R4: mutant flip default (drop the negation) must die.
    def test_r4_mutant_flip_default(self):
        old = "return !(v && v[0] == '0');"
        mutant = self.body.replace(old, "return (v && v[0] == '0');", 1)
        self.assertNotEqual(mutant, self.body, "R4_MUTANT_NOOP")
        exe, cp = compile_harness(mutant, self.workdir, "m1")
        self.assertEqual(cp.returncode, 0, f"R4_MUTANT_COMPILE_FAIL\n{cp.stderr}")
        self.assertFalse(run_case(exe, None),
                         "R4_MUTANT_SURVIVED witness=unset expected mutant False")
        self.assertTrue(run_case(exe, "0"),
                        "R4_MUTANT_SURVIVED witness=0 expected mutant True")

    # R5: mutant judgement char ('0' -> '1') must die on witnesses.
    def test_r5_mutant_judgement_char(self):
        mutant = self.body.replace("v[0] == '0'", "v[0] == '1'", 1)
        self.assertNotEqual(mutant, self.body, "R5_MUTANT_NOOP")
        exe, cp = compile_harness(mutant, self.workdir, "m2")
        self.assertEqual(cp.returncode, 0, f"R5_MUTANT_COMPILE_FAIL\n{cp.stderr}")
        self.assertTrue(run_case(exe, "0"),
                        "R5_MUTANT_SURVIVED witness=0 expected mutant True")
        self.assertFalse(run_case(exe, "1"),
                         "R5_MUTANT_SURVIVED witness=1 expected mutant False")

    # R6: mutant existence-only (drop the first-char test) must die
    # on witness "0" (base False, mutant True).
    def test_r6_mutant_existence_only(self):
        old = "return !(v && v[0] == '0');"
        mutant = self.body.replace(old, "return (v != nullptr);", 1)
        self.assertNotEqual(mutant, self.body, "R6_MUTANT_NOOP")
        exe, cp = compile_harness(mutant, self.workdir, "m3")
        self.assertEqual(cp.returncode, 0, f"R6_MUTANT_COMPILE_FAIL\n{cp.stderr}")
        self.assertTrue(run_case(exe, "0"),
                         "R6_MUTANT_SURVIVED witness=0 expected mutant True")

    # R7: stripped negative -- removing the getenv line must go red
    # (compile failure), proving the harness is not vacuous.
    def test_r7_stripped_negative(self):
        line = f'const char* v = std::getenv({QUOTED});'
        mutant = self.body.replace(line, "", 1)
        self.assertNotEqual(mutant, self.body, "R7_MUTANT_NOOP")
        _exe, cp = compile_harness(mutant, self.workdir, "m4")
        self.assertNotEqual(cp.returncode, 0,
                            "R7_STRIPPED_SURVIVED: harness vacuous")

    # R8: consumption gates locked by verbatim anchor (not executed).
    def test_r8_consumption_gates(self):
        gate = "u4_dense_on && gm::imma_u4_eligible_shape(int(n_in), n_out_pad)"
        self.assertEqual(
            self.text.count(gate), 2,
            f"R8_GATE_COUNT_DRIFT count={self.text.count(gate)} expected=2",
        )
        self.assertIn("is_nextn, is_draft_block, u4_dense_on, all_u4_on,",
                      self.text, "R8_FORWARD_ARG_MISSING")


if __name__ == "__main__":
    unittest.main(verbosity=2)
