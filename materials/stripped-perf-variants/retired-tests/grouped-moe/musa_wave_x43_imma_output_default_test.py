#!/usr/bin/env python3
"""Wave X43 (re-dispatch) adversarial static-contract test for
HERD_MUSA_IMMA_OUTPUT parsing in features/grouped-moe/src/seams.cpp.

Scope (locks ONLY current semantics; asserts nothing about tightened or
flipped defaults, and runs no real-hardware path):
  * Locates the `static const int output_mode` lambda inside
    `musa_upload_as` by verbatim text (line numbers are reference only;
    concurrent edits elsewhere in seams.cpp may drift them -- the test
    anchors on text, not numbers).
  * Compiles the extracted lambda body into a tiny host harness and
    drives it (CCT-style) over the full input domain below, locking the
    exact return value per input.
  * Locks the illegal-value handling as observed on site (fall-back to
    0, NO abort / fprintf in the parse slice) and the quoted-getenv
    count baseline for this file (exactly 1).
  * Locks the two consumption gates by verbatim anchor text only.

On-site parse shape at lock time (seams.cpp, verified by grep/read;
md5 5f68e62e0666f8bc2728e70020dbada2 at lock time):
    // HERD_MUSA_IMMA_OUTPUT: "u4" (default, ...), "u8", or "0" (off)
    static const int output_mode = [] {
        const char* v = std::getenv("HERD_MUSA_IMMA_OUTPUT");
        if (!v || !*v || std::strcmp(v, "u4") == 0 || std::strcmp(v, "1") == 0) return 4;
        if (std::strcmp(v, "u8") == 0) return 8;
        return 0;
    }();
Judgement form: exact full-string strcmp against literals {"u4","1"}
then {"u8"}; unset OR empty string OR either literal -> 4; "u8" -> 8;
every other value (including "0", "00", "10", "1abc", "abc", " 1",
"true", "2") falls through to 0. There is NO `v[1]=='\\0'` tail check
and NO fail-closed abort: illegal values silently map to 0 (off).

Consumption (one line each, not executed here):
  * `(is_output && output_mode == 0)` in skip_sensitive: mode 0 keeps
    output.weight on the original upload path.
  * `if (is_output) use_u4 = (output_mode == 4);`: mode 4 -> U4,
    mode 8 -> U8 (use_u4 stays false), mode 0 never reaches here.

Division of labour (independent neighbours, never mixed):
  HERD_MUSA_IMMA_ALL_U4 / HERD_MUSA_IMMA_U4_DENSE / HERD_MUSA_IMMA_SHEXP
  are parsed in adjacent lambdas in the same function but are separate
  contracts owned by their own tests; this file pins only
  HERD_MUSA_IMMA_OUTPUT (quoted full name).
Inventory source (2026-12-17): `grep -rn HERD_MUSA_IMMA_OUTPUT
features/grouped-moe/tests/` -> 0 hits. Mentions of the identifier
`output_mode` exist only as simulator parameters / golden-string copies
in musa_wave_m4d_packed_defer_and_blk40_u4_test.py and
musa_wave_x9b_drw2b_and_blk40_default_test.py; neither asserts the
getenv parse semantics, so no de-dup stop applies.

Run: PYTHONDONTWRITEBYTECODE=1 python3 \
  features/grouped-moe/tests/musa_wave_x43_imma_output_default_test.py
"""

import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SEAMS = REPO / "features" / "grouped-moe" / "src" / "seams.cpp"
ENV_NAME = "HERD_MUSA_IMMA_OUTPUT"
QUOTED = '"' + ENV_NAME + '"'

# (env value | None=unset, expected mode, case tag)
# Required domain + literal enumeration {"u4","u8"} + extras that pin
# the exact-strcmp (no prefix / no numeric / no case folding) shape.
CASES = [
    (None, 4, "unset"),
    ("", 4, "empty"),
    ("u4", 4, "literal-u4"),
    ("1", 4, "literal-1"),
    ("u8", 8, "literal-u8"),
    ("0", 0, "literal-0"),
    ("00", 0, "double-zero"),
    ("0x", 0, "zero-x"),
    ("10", 0, "one-zero"),
    ("1abc", 0, "one-abc"),
    ("abc", 0, "abc"),
    (" 1", 0, "space-one"),
    ("true", 0, "true"),
    ("2", 0, "two"),
    ("U4", 0, "upper-U4"),
    ("u4 ", 0, "u4-trailing-space"),
    ("u88", 0, "u88"),
    ("u", 0, "bare-u"),
]

HARNESS_TMPL = r"""
#include <cstdlib>
#include <cstring>
#include <cstdio>
static int parse_output_mode() {
@@BODY@@
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    if (std::strcmp(argv[1], "__UNSET__") == 0) {
        ::unsetenv("HERD_MUSA_IMMA_OUTPUT");
    } else {
        ::setenv("HERD_MUSA_IMMA_OUTPUT", argv[1], 1);
    }
    std::printf("%d\n", parse_output_mode());
    return 0;
}
"""


def read_seams() -> str:
    return SEAMS.read_text(encoding="utf-8", errors="replace")


def extract_body(text: str) -> str:
    """Return verbatim lambda body of `static const int output_mode`."""
    anchor = "static const int output_mode"
    i = text.find(anchor)
    assert i >= 0, "R1_PARSE_ANCHOR_MISSING: no `static const int output_mode`"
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


def run_case(exe: Path, value) -> int:
    arg = "__UNSET__" if value is None else value
    cp = subprocess.run([str(exe), arg], capture_output=True, text=True, timeout=30)
    assert cp.returncode == 0, f"harness rc={cp.returncode} stderr={cp.stderr!r}"
    return int(cp.stdout.strip())


class TestImmaOutputDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = read_seams()
        cls.body = extract_body(cls.text)
        cls._tmp = tempfile.TemporaryDirectory(prefix="x43_imma_output_")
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
        for lit in ('std::strcmp(v, "u4") == 0', 'std::strcmp(v, "1") == 0',
                    'std::strcmp(v, "u8") == 0', "if (!v || !*v ||"):
            self.assertIn(lit, self.body, f"R1_SLICE_ANCHOR_MISSING lit={lit!r}")

    # R2: on-site illegal handling is fall-back to 0, NOT fail-closed.
    def test_r2_fallback_not_abort(self):
        self.assertNotIn("abort", self.body, "R2_UNEXPECTED_ABORT_IN_SLICE")
        self.assertNotIn("fprintf", self.body, "R2_UNEXPECTED_FPRINTF_IN_SLICE")
        self.assertIn("return 0;", self.body, "R2_FALLBACK_RETURN0_MISSING")
        # Independence: slice must not reference sibling switches.
        for sib in ("HERD_MUSA_IMMA_ALL_U4", "HERD_MUSA_IMMA_U4_DENSE",
                    "HERD_MUSA_IMMA_SHEXP"):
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

    # R4: mutant flip default (4 -> 8 on the default branch) must die.
    def test_r4_mutant_flip_default(self):
        mutant = self.body.replace("return 4;", "return 8;", 1)
        self.assertNotEqual(mutant, self.body, "R4_MUTANT_NOOP")
        exe, cp = compile_harness(mutant, self.workdir, "m1")
        self.assertEqual(cp.returncode, 0, f"R4_MUTANT_COMPILE_FAIL\n{cp.stderr}")
        self.assertEqual(run_case(exe, None), 8,
                         "R4_MUTANT_SURVIVED witness=unset expected mutant 8")
        self.assertEqual(run_case(exe, "u4"), 8,
                         "R4_MUTANT_SURVIVED witness=u4 expected mutant 8")

    # R5: mutant enum literal ("u8" -> "u9") must die on witness "u8".
    def test_r5_mutant_enum_literal(self):
        mutant = self.body.replace('"u8"', '"u9"', 1)
        self.assertNotEqual(mutant, self.body, "R5_MUTANT_NOOP")
        exe, cp = compile_harness(mutant, self.workdir, "m2")
        self.assertEqual(cp.returncode, 0, f"R5_MUTANT_COMPILE_FAIL\n{cp.stderr}")
        self.assertEqual(run_case(exe, "u8"), 0,
                         "R5_MUTANT_SURVIVED witness=u8 expected mutant 0")

    # R6: mutant fallback (return 0 -> return 4) must die on illegal input.
    def test_r6_mutant_fallback(self):
        idx = self.body.rfind("return 0;")
        self.assertGreater(idx, 0, "R6_FALLBACK_ANCHOR_MISSING")
        mutant = self.body[:idx] + "return 4;" + self.body[idx + len("return 0;"):]
        exe, cp = compile_harness(mutant, self.workdir, "m3")
        self.assertEqual(cp.returncode, 0, f"R6_MUTANT_COMPILE_FAIL\n{cp.stderr}")
        self.assertEqual(run_case(exe, "abc"), 4,
                         "R6_MUTANT_SURVIVED witness=abc expected mutant 4")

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
        self.assertIn("(is_output && output_mode == 0)", self.text,
                      "R8_SKIP_SENSITIVE_GATE_MISSING")
        self.assertIn("if (is_output) use_u4 = (output_mode == 4);", self.text,
                      "R8_USE_U4_GATE_MISSING")


if __name__ == "__main__":
    unittest.main(verbosity=2)
