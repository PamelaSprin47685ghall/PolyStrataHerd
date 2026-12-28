#!/usr/bin/env python3
"""Wave X65-D1 contract test: HERD_MUSA_U3_GU_DEFER_LOAD fail-closed toggle & U3 GU DEFER_LOAD wiring."""

from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
IMMA_HIP = ROOT / "features/grouped-moe/src/imma_u4_experts.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"
TEST_PY = Path(__file__).resolve()


def _extract_fn_body(src: str, signature_needle: str) -> str:
    idx = src.find(signature_needle)
    if idx == -1:
        raise AssertionError(f"missing signature: {signature_needle}")
    brace = src.find("{", idx)
    if brace == -1:
        raise AssertionError(f"missing opening brace after: {signature_needle}")
    depth = 0
    for pos in range(brace, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"unbalanced braces for: {signature_needle}")


class WaveX65U3GuDeferLoadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = IMMA_HIP.read_text(encoding="utf-8")
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8")

    def test_helper_exists_default_off_fail_closed(self) -> None:
        body = _extract_fn_body(
            self.src,
            "static inline bool imma_musa_u3_gu_defer_load_enabled() noexcept",
        )
        self.assertIn('std::getenv("HERD_MUSA_U3_GU_DEFER_LOAD")', body)
        self.assertIn("return false;", body)
        self.assertIn("return true;", body)
        self.assertIn("std::abort();", body)
        self.assertIn("std::fprintf(stderr,", body)

    def test_gu_kernel_template_and_streamer_wiring(self) -> None:
        self.assertRegex(
            self.src,
            r"template\s*<int R,\s*bool HAS_SHARED,\s*bool DEFER_LOAD\s*=\s*false>\s*"
            r"__global__\s+void\s+__launch_bounds__\(256,\s*4\)\s*"
            r"imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel",
        )
        self.assertIn(
            "u3_stream128_u4_r2_lean<kHalfStride, true, DEFER_LOAD>",
            self.src,
        )
        self.assertIn(
            "u3_stream128_u4_r2_lean<kHalfStride, false, DEFER_LOAD>",
            self.src,
        )

    def test_launcher_dispatches_defer_load_and_preserves_defaults(self) -> None:
        self.assertIn("imma_musa_u3_gu_defer_load_enabled()", self.src)
        self.assertEqual(
            self.src.count("imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false, true>"),
            3,
        )
        self.assertEqual(
            self.src.count("imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true, true>"),
            1,
        )
        self.assertGreaterEqual(
            self.src.count("imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, false>"),
            3,
        )
        self.assertGreaterEqual(
            self.src.count("imma_u3_moe_decode_gu_sk2_dedup_rN_256_kernel<R, true>"),
            1,
        )

    def test_existing_locks_preserved(self) -> None:
        self.assertRegex(
            self.src,
            r'std::getenv\("HERD_MUSA_U3_SPLIT_SH"\);\s*if \(!v \|\| !v\[0\]\) return 0;',
        )
        self.assertIn(
            "if (n < 9 || n > 16 || rr != n * 8) return false;",
            self.src,
        )
        self.assertEqual(
            self.seams.count('std::getenv("HERD_MUSA_U3_EXPERTS")'),
            4,
        )

    def test_no_google_url_pollution(self) -> None:
        forbidden = "google" + ".com"
        self.assertNotIn(forbidden, self.src)
        self.assertNotIn(forbidden, TEST_PY.read_text(encoding="utf-8"))

    def test_helper_behavior_compiled_with_host_cxx(self) -> None:
        cxx = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("no host C++ compiler available")
        body = _extract_fn_body(
            self.src,
            "static inline bool imma_musa_u3_gu_defer_load_enabled() noexcept",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cpp_path = Path(tmp) / "check_env.cpp"
            bin_path = Path(tmp) / "check_env"
            cpp_path.write_text(
                "#include <cstdio>\n"
                "#include <cstdlib>\n"
                + body
                + "\nint main() { return imma_musa_u3_gu_defer_load_enabled() ? 1 : 0; }\n",
                encoding="utf-8",
            )
            comp = subprocess.run(
                [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(bin_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, f"compile failed: {comp.stderr}")

            def run_case(val):
                env = os.environ.copy()
                if val is None:
                    env.pop("HERD_MUSA_U3_GU_DEFER_LOAD", None)
                else:
                    env["HERD_MUSA_U3_GU_DEFER_LOAD"] = val
                return subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)

            self.assertEqual(run_case(None).returncode, 0)
            self.assertEqual(run_case("").returncode, 0)
            self.assertEqual(run_case("0").returncode, 0)
            self.assertEqual(run_case("1").returncode, 1)
            for bad in ("2", "true", "01", "yes"):
                res = run_case(bad)
                self.assertNotEqual(res.returncode, 0, f"expected abort for {bad!r}")
                self.assertIn("invalid HERD_MUSA_U3_GU_DEFER_LOAD", res.stderr)


if __name__ == "__main__":
    unittest.main()
