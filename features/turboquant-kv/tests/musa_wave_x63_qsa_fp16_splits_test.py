"""Wave X63 D2-2 unit test: QSA FP16 32-MP wave-capped split partitioner.

Verifies:
1. Existing `calc_fp16_split_count` and `calc_fp16_splits` stay untouched.
2. `fp16_wave_cap_enabled()` is a fail-closed opt-in toggle (default OFF, '0'/'1', invalid aborts).
3. `calc_fp16_wave_capped_splits` trims small tail-wave spills (<= 1.5 waves = 192 CTAs) down to
   1 full mp_21 wave (128 CTAs) for rows=2/3/4 and per-split keys <= 64, without touching rows=1,
   long contexts (>1024), or >=2-wave full launches.
4. `attend_fp16_dense_musa` delegates to `calc_fp16_wave_capped_splits(bound, ..., kv_heads, tokens)`.
5. Live C++20 probe compiled from functions extracted verbatim from `qsa_fp16_musa.hip`.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
QSA_SRC = REPO / "features/turboquant-kv/src/qsa_fp16_musa.hip"


def _strip_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)


def _extract_fn(src: str, name: str) -> str:
    m = re.search(rf"(?:static\s+|inline\s+)*[\w:]+\s+{re.escape(name)}\s*\([^)]*\)\s*(?:noexcept\s*)?\{{", src)
    if not m:
        raise AssertionError(f"Function {name} not found")
    start = m.start()
    depth = 0
    i = m.end() - 1
    while i < len(src):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces in {name}")


class MusaWaveX63QsaFp16SplitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = QSA_SRC.read_text(encoding="utf-8")
        cls.clean = _strip_comments(cls.raw)

    def test_legacy_split_functions_untouched(self) -> None:
        base = _extract_fn(self.clean, "calc_fp16_split_count")
        splits = _extract_fn(self.clean, "calc_fp16_splits")
        for tok in ("kv_heads", "total_rows", "tokens", "WAVE_CAP", "fp16_wave_cap_enabled"):
            self.assertNotIn(tok, base)
        self.assertRegex(
            splits,
            r"return\s+calc_fp16_split_count\s*\(\s*bound\s*,\s*max_splits\s*\)\s*;",
        )

    def test_wave_cap_env_contract(self) -> None:
        fn = _extract_fn(self.clean, "fp16_wave_cap_enabled")
        self.assertIn('std::getenv("HERD_MUSA_QSA_FP16_WAVE_CAP")', fn)
        self.assertIn("std::abort()", fn)
        self.assertIn("HERD_MUSA_QSA_FP16_WAVE_CAP", fn)
        self.assertRegex(fn, r"if\s*\(\s*!v\s*\|\|\s*!\*v\s*\)\s*return\s+false\s*;")

    def test_dense_dispatch_wired_and_no_new_kernels(self) -> None:
        dense = _extract_fn(self.clean, "attend_fp16_dense_musa")
        self.assertIn("calc_fp16_wave_capped_splits(", dense)
        self.assertIn("kv_heads, tokens", dense)
        self.assertNotIn("calc_fp16_wave_capped_splits(", _extract_fn(self.clean, "attend_fp16_selected_musa"))
        # No std::uint16_t angle-bracket casts introduced in modified region.
        self.assertNotIn("static_cast<std::uint16_t>", self.raw)

    def test_live_cpp_probe(self) -> None:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("No host C++ compiler available")
        fn_step = _extract_fn(self.clean, "fp16_split_step_env")
        fn_env = _extract_fn(self.clean, "fp16_wave_cap_enabled")
        fn_base = _extract_fn(self.clean, "calc_fp16_split_count")
        fn_cap = _extract_fn(self.clean, "calc_fp16_wave_capped_splits")

        harness = f"""
#include <algorithm>
#include <cstdio>
#include <cstdlib>
static constexpr int kFp16MaxSplits = 64;
{fn_step}
{fn_env}
{fn_base}
{fn_cap}
int main(int argc, char** argv) {{
    if (argc == 5) {{
        int b = std::atoi(argv[1]);
        int m = std::atoi(argv[2]);
        int kv = std::atoi(argv[3]);
        int r = std::atoi(argv[4]);
        std::printf("%d\\n", calc_fp16_wave_capped_splits(b, m, kv, r));
        return 0;
    }}
    return 2;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            cpp = Path(td) / "probe.cpp"
            exe = Path(td) / "probe"
            cpp.write_text(harness, encoding="utf-8")
            subprocess.run([cxx, "-std=c++20", "-O2", str(cpp), "-o", str(exe)], check=True)

            def run_case(env_val: str | None, b: int, m: int, kv: int, r: int) -> subprocess.CompletedProcess[str]:
                env = os.environ.copy()
                env.pop("HERD_MUSA_QSA_FP16_WAVE_CAP", None)
                env.pop("HERD_MUSA_QSA_SPLIT_STEP", None)
                if env_val is not None:
                    env["HERD_MUSA_QSA_FP16_WAVE_CAP"] = env_val
                return subprocess.run([str(exe), str(b), str(m), str(kv), str(r)], env=env, text=True, capture_output=True, timeout=10)

            # Default OFF parity
            for val in (None, "", "0"):
                for b, r, want in ((64, 4, 1), (512, 4, 16), (576, 4, 18), (704, 3, 22), (768, 4, 24), (1024, 3, 32)):
                    p = run_case(val, b, 64, 2, r)
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertEqual(int(p.stdout.strip()), want)

            # Fail-closed invalid values
            for bad in ("2", "true"):
                p = run_case(bad, 768, 64, 2, 4)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("HERD_MUSA_QSA_FP16_WAVE_CAP", p.stderr)

            # Opt-in ON wave capping
            cases_on = [
                # (bound, max_splits, kv_heads, rows, expected)
                (64, 64, 2, 4, 1),
                (256, 64, 2, 4, 8),
                (512, 64, 2, 4, 16),   # 128 CTAs exact
                (576, 64, 2, 4, 16),   # 144 -> 128 CTAs (trim 16-CTA tail)
                (640, 64, 2, 4, 16),   # 160 -> 128 CTAs (trim 32-CTA tail)
                (768, 64, 2, 4, 16),   # 192 -> 128 CTAs (trim 64-CTA tail)
                (896, 64, 2, 4, 28),   # 224 CTAs (>1.5 waves, keep 2 waves)
                (1024, 64, 2, 4, 32),  # 256 CTAs (exact 2 waves, keep)
                (512, 64, 2, 3, 16),   # 96 CTAs
                (640, 64, 2, 3, 20),   # 120 CTAs
                (704, 64, 2, 3, 21),   # 132 -> 126 CTAs (trim 4-CTA tail)
                (768, 64, 2, 3, 21),   # 144 -> 126 CTAs
                (896, 64, 2, 3, 21),   # 168 -> 126 CTAs
                (1024, 64, 2, 3, 21),  # 192 -> 126 CTAs
                (768, 64, 2, 2, 24),   # 96 CTAs <= 128
                (1024, 64, 2, 2, 32),  # 128 CTAs exact
                (768, 64, 2, 1, 24),   # rows=1 untouched
                (1280, 64, 2, 4, 40),  # >1024 untouched
                (768, 8, 2, 4, 8),     # max_splits cap respected
            ]
            for b, m, kv, r, want in cases_on:
                p = run_case("1", b, m, kv, r)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(int(p.stdout.strip()), want, f"bound={b} max={m} kv={kv} rows={r}")


if __name__ == "__main__":
    unittest.main()
