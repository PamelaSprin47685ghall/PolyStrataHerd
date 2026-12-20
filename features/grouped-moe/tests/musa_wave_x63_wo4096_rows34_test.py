#!/usr/bin/env python3
"""Wave X63 D2-3 focused unit tests: wo 4096 rows=3/4 opt-in inline Q8_1 fast path.

Covers:
  1. Static contract & MUSA mp_21 invariants on imma_u4_c64_fw256_inline_q81_4096_rN_kernel<4>
     (SMEM = 18,432 B <= 28,672 B, 0-__shfl, 0-atomic, OOB read/write guards).
  2. Preservation of X40-2c r8_souter mode=1 guard (n_pad <= 4096 skipped by default).
  3. Dispatch ordering & grid/block contract for HERD_MUSA_WO4096_R34_FAST.
  4. Live-extracted C++ subprocess verification of fail-closed env parsing
     (unset/""/"0" -> false, "1" -> true, malformed -> SIGABRT).
  5. Scalar reference parity for the U4xU8 signed dot-product formula used by R=4.
"""

import os
import pathlib
import re
import signal
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_SRC = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
ENV_NAME = "HERD_MUSA_WO4096_R34_FAST"


def extract_kernel_body(src: str, name: str) -> str:
    idx = src.find(f"{name}(")
    assert idx != -1, f"kernel {name} not found"
    brace = src.find("{", idx)
    assert brace != -1, f"opening brace for {name} not found"
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    raise AssertionError(f"unterminated kernel {name}")


class MusaWaveX63Wo4096Rows34Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = U4_SRC.read_text(encoding="utf-8")

    def test_r8_souter_mode1_guard_preserved(self) -> None:
        # X40-2c falsified r8_souter mode=2 on n_pad <= 4096; ensure guard stays intact.
        self.assertIn("if (mode == 1 && n_pad <= 4096) return false;", self.src)
        self.assertIn("if (!v || v[0] == '\\0') return 1;", self.src)

    def test_inline_q81_4096_r4_kernel_invariants(self) -> None:
        body = extract_kernel_body(self.src, "imma_u4_c64_fw256_inline_q81_4096_rN_kernel")
        # Bounds & template checks
        self.assertIn("static_assert(R == 2 || R == 4);", body)
        header_start = self.src.rfind("__launch_bounds__", 0, self.src.find("imma_u4_c64_fw256_inline_q81_4096_rN_kernel("))
        self.assertGreater(header_start, 0)
        header = self.src[header_start : header_start + 80]
        self.assertIn("__launch_bounds__(256, R == 2 ? 3 : 2)", header)

        # 0-__shfl and 0-atomic invariants
        self.assertNotIn("__shfl", body)
        self.assertNotIn("atomic", body)

        # Static SMEM budget for R=4 <= 28,672 B on MTT S80 mp_21
        self.assertIn("__shared__ uint32_t sx[R * 1024];", body)
        self.assertIn("__shared__ float s_max[256];", body)
        self.assertIn("__shared__ uint32_t s_sum[256];", body)
        smem_r4 = 4 * 1024 * 4 + 256 * 4 + 256 * 4
        self.assertEqual(smem_r4, 18432)
        self.assertLessEqual(smem_r4, 28672)

        # OOB read/write guards for rows == 3 inside R=4 tile
        self.assertIn("const int r_src = (r_slot < rows) ? r_slot : 0;", body)
        self.assertIn("if (2 < rows)", body)
        self.assertIn("if (3 < rows)", body)
        self.assertIn("if (row < logical_n_out)", body)

    def test_dispatch_contract_and_ordering(self) -> None:
        m = re.search(
            r"static const bool wo4096_r34_fast = \[\]\(\) noexcept -> bool \{.*?\}\(\);",
            self.src,
            re.S,
        )
        self.assertIsNotNone(m, "wo4096_r34_fast lambda missing")
        block_start = m.start()
        window = self.src[block_start : block_start + 2200]
        self.assertIn(ENV_NAME, window)
        self.assertIn("rows <= (wo4096_r34_fast ? 4 : 2)", window)
        self.assertIn("w.n_in == 4096 && n_pad >= 64", window)

        pos_r3 = window.find("if (rows >= 3)")
        pos_sk2 = window.find("else if (n_pad >= 1024)")
        pos_launch = window.find("imma_u4_c64_fw256_inline_q81_4096_rN_kernel<4><<<n_pad / 64, 256, 0, st>>>")
        self.assertGreater(pos_r3, 0)
        self.assertGreater(pos_sk2, pos_r3)
        self.assertGreater(pos_launch, pos_r3)
        self.assertLess(pos_launch, pos_sk2)

        # No std::uint16_t angle-bracket casts introduced in added toggle
        self.assertNotIn("std::uint16_t", window)

    def test_env_toggle_live_cpp_fail_closed(self) -> None:
        m = re.search(
            r"(static const bool wo4096_r34_fast = \[\]\(\) noexcept -> bool \{.*?\}\(\);)",
            self.src,
            re.S,
        )
        self.assertIsNotNone(m)
        cpp = (
            "#include <cstdio>\n"
            "#include <cstdlib>\n"
            "int main() {\n"
            f"    {m.group(1)}\n"
            "    return wo4096_r34_fast ? 1 : 0;\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            src_path = os.path.join(td, "probe.cpp")
            bin_path = os.path.join(td, "probe")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(cpp)
            subprocess.run(["g++", "-std=c++20", "-O2", src_path, "-o", bin_path], check=True)

            def run_env(val):
                env = os.environ.copy()
                if val is None:
                    env.pop(ENV_NAME, None)
                else:
                    env[ENV_NAME] = val
                return subprocess.run([bin_path], env=env, capture_output=True, text=True)

            for val in (None, "", "0"):
                r = run_env(val)
                self.assertEqual(r.returncode, 0, f"val={val!r} stderr={r.stderr}")
            r1 = run_env("1")
            self.assertEqual(r1.returncode, 1, f"val='1' stderr={r1.stderr}")

            for bad in ("2", "true", "false", "yes", "on", " 1", "1 ", "01"):
                rb = run_env(bad)
                self.assertEqual(rb.returncode, -signal.SIGABRT, f"bad={bad!r} rc={rb.returncode}")
                self.assertIn(ENV_NAME, rb.stderr)

    def test_u4_u8_formula_parity_and_s80_cta_fit(self) -> None:
        # wo 4096 -> n_pad=4096 -> 64 CTAs = 2 CTAs/MP on 32-MP MTT S80
        self.assertEqual(4096 // 64, 64)
        self.assertEqual(64 // 32, 2)

        # Signed dot-product identity used inside imma_u4_c64_fw256_inline_q81_4096_rN_kernel
        k = 4096
        w_q = [(i * 7 + 3) & 15 for i in range(k)]           # [0..15], centered at 8
        x_u = [((i * 13 + 5) % 255) + 1 for i in range(k)]   # [1..255], centered at 128
        dot_u = sum(wq * xu for wq, xu in zip(w_q, x_u))
        w_sum = sum(w_q)
        x_sum = sum(x_u)
        ref_s = sum((wq - 8) * (xu - 128) for wq, xu in zip(w_q, x_u))
        kern_s = dot_u - (w_sum << 7) - (x_sum << 3) + (k << 10)
        self.assertEqual(kern_s, ref_s)


if __name__ == "__main__":
    unittest.main()
