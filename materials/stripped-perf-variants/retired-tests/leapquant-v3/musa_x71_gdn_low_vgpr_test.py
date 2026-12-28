#!/usr/bin/env python3
"""Wave X71 unit tests for GDN head32 low-VGPR opt-in toggles (GDN-CAND-1 & GDN-CAND-2).

Verifies:
1. Runtime behavior of HERD_MUSA_GDN_HEAD32_PARK_ARGS and HERD_MUSA_GDN_HEAD32_TID_FENCE
   helpers extracted from features/leapquant-v3/src/gdn_leap.hip (default OFF + fail-closed).
2. Template default parameters (PARK_ARGS = false, TID_ITER_FENCE = false) and forwarding
   from leap_q4_gdn_raw_fp16_head32_512_musa_kernel to head32 body.
3. GDN-CAND-2 tid_iter +R fence is strictly gated by `if constexpr (TID_ITER_FENCE)`.
4. Static locks: __launch_bounds__(512, 2), single std::getenv("HERD_MUSA_GDN_VSPLIT_WO"),
   Wave X33-C2 `if (v_heads > 0)` guard, 16x s0..s3 +R pins, and 0 atomic* in head32 path.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GDN_HIP = REPO_ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
SRC_DIR = REPO_ROOT / "features" / "leapquant-v3" / "src"

def extract_function_block(src: str, signature: str) -> str:
    idx = src.find(signature)
    if idx < 0:
        raise AssertionError(f"Missing signature: {signature}")
    brace_open = src.find("{", idx)
    if brace_open < 0:
        raise AssertionError(f"Missing opening brace for: {signature}")
    depth = 0
    for pos in range(brace_open, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unclosed block for: {signature}")

class TestX71GdnLowVgpr(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = GDN_HIP.read_text(encoding="utf-8")

    def _compile_env_probe(self, fn_name: str, out_bin: Path) -> None:
        fn_src = extract_function_block(self.src, f"inline bool {fn_name}() noexcept")
        harness = f"""
#include <cstdio>
#include <cstdlib>

{fn_src}

int main() {{
    return {fn_name}() ? 1 : 0;
}}
"""
        cpp_path = out_bin.with_suffix(".cpp")
        cpp_path.write_text(harness, encoding="utf-8")
        proc = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp_path), "-o", str(out_bin)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Compile failed for {fn_name}:\n{proc.stderr}")

    def _assert_failclosed_env(self, env_name: str, fn_name: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / fn_name
            self._compile_env_probe(fn_name, bin_path)

            # unset, "", "0" -> false (exit 0)
            for val in (None, "", "0"):
                env = os.environ.copy()
                if val is None:
                    env.pop(env_name, None)
                else:
                    env[env_name] = val
                res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)
                self.assertEqual(
                    res.returncode,
                    0,
                    msg=f"{env_name}={val!r} expected exit 0, got {res.returncode} stderr={res.stderr!r}",
                )

            # "1" -> true (exit 1)
            env = os.environ.copy()
            env[env_name] = "1"
            res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)
            self.assertEqual(
                res.returncode,
                1,
                msg=f"{env_name}='1' expected exit 1, got {res.returncode} stderr={res.stderr!r}",
            )

            # invalid values -> abort (non-zero, not 0/1) with env name on stderr
            for bad in ("2", "true", "on", "01", "-1", "false"):
                env = os.environ.copy()
                env[env_name] = bad
                res = subprocess.run([str(bin_path)], env=env, capture_output=True, text=True)
                self.assertNotIn(
                    res.returncode,
                    (0, 1),
                    msg=f"{env_name}={bad!r} should abort, got exit {res.returncode}",
                )
                self.assertIn(
                    env_name,
                    res.stderr,
                    msg=f"{env_name}={bad!r} stderr missing env name: {res.stderr!r}",
                )

    def test_park_args_env_default_off_and_fail_closed(self) -> None:
        self._assert_failclosed_env(
            "HERD_MUSA_GDN_HEAD32_PARK_ARGS",
            "musa_gdn_head32_park_args_enabled",
        )

    def test_tid_fence_env_default_off_and_fail_closed(self) -> None:
        self._assert_failclosed_env(
            "HERD_MUSA_GDN_HEAD32_TID_FENCE",
            "musa_gdn_head32_tid_fence_enabled",
        )

    def test_template_defaults_and_forwarding(self) -> None:
        body_tpl = re.search(
            r"template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT = false, int FIXED_ROWS = 0,\s*"
            r"bool WRITE_PH128 = false, bool ZERO_SHFL = false, bool PARK_ARGS = false,\s*"
            r"bool INT8_STATE = false, bool TID_ITER_FENCE = false(?:, bool PRED_O_0SHFL = false)?>\s*"
            r"__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body\(",
            self.src,
        )
        self.assertIsNotNone(body_tpl, "head32 body template signature missing TID_ITER_FENCE = false")

        kern_tpl = re.search(
            r"template <bool USE_SEQS = false, bool INLINE_L2_QK = false, bool WRITE_Q8 = true,\s*"
            r"int FIXED_ROWS = 0, bool WRITE_PH128 = false, bool INT8_STATE = false,\s*"
            r"bool PARK_ARGS = false, bool TID_ITER_FENCE = false>\s*"
            r"__global__ void __launch_bounds__\(512, 2\) leap_q4_gdn_raw_fp16_head32_512_musa_kernel\(",
            self.src,
        )
        self.assertIsNotNone(kern_tpl, "head32 kernel missing PARK_ARGS/TID_ITER_FENCE defaults or launch_bounds")

        kern_block = extract_function_block(self.src, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel(")
        self.assertIn(
            "leap_q4_gdn_raw_fp16_head32_512_musa_body<INLINE_L2_QK, WRITE_Q8, false, FIXED_ROWS, WRITE_PH128, false, PARK_ARGS, INT8_STATE, TID_ITER_FENCE>(",
            kern_block,
            "head32 kernel must forward PARK_ARGS and TID_ITER_FENCE to body",
        )

    def test_tid_iter_fence_is_constexpr_gated(self) -> None:
        body_block = extract_function_block(self.src, "leap_q4_gdn_raw_fp16_head32_512_musa_body(")
        self.assertRegex(
            body_block,
            r"if constexpr \(TID_ITER_FENCE\) \{\s*#if defined\(__MUSA_ARCH__\)\s*"
            r"int tid_iter = int\(threadIdx\.x\);\s*"
            r'asm volatile\("" : "\+R"\(tid_iter\)\);\s*#endif\s*\}',
            "tid_iter +R fence must be gated by if constexpr (TID_ITER_FENCE) inside __MUSA_ARCH__",
        )

    def test_static_locks_and_zero_atomics_preserved(self) -> None:
        # Exactly one literal "HERD_MUSA_GDN_VSPLIT_WO" across features/leapquant-v3/src/
        hits = []
        for path in sorted(SRC_DIR.rglob("*")):
            if path.is_file():
                txt = path.read_text(encoding="utf-8", errors="ignore")
                cnt = txt.count('"HERD_MUSA_GDN_VSPLIT_WO"')
                if cnt:
                    hits.append((path.name, cnt))
        self.assertEqual(hits, [("seams_qwen4.cpp", 1)], f"Unexpected VSPLIT_WO literal counts: {hits}")

        body_block = extract_function_block(self.src, "leap_q4_gdn_raw_fp16_head32_512_musa_body(")
        kern_block = extract_function_block(self.src, "leap_q4_gdn_raw_fp16_head32_512_musa_kernel(")
        rn_block = extract_function_block(self.src, "void leap_q4_gdn_raw_fp16_state_only_rN(")

        # Wave X33-C2 guard and 16x s0..s3 +R pins
        self.assertIn("if (v_heads > 0)", body_block)
        for reg in ("s0", "s1", "s2", "s3"):
            for comp in ("x", "y", "z", "w"):
                self.assertIn(f'asm volatile("" : "+R"({reg}.{comp}));', body_block)

        # Zero atomic* calls in head32 path
        for name, blk in (("body", body_block), ("kernel", kern_block), ("state_only_rN", rn_block)):
            self.assertIsNone(
                re.search(r"\b(?:__hip_)?atomic\w*\s*\(", blk),
                f"Forbidden atomic call found in {name}",
            )

        # Dispatch wiring checks
        self.assertIn("musa_gdn_head32_park_args_enabled()", rn_block)
        self.assertIn("musa_gdn_head32_tid_fence_enabled()", rn_block)
        for combo in ("false, false>", "true, false>", "false, true>", "true, true>"):
            self.assertIn(combo, rn_block, f"Missing dispatch template combo {combo}")

if __name__ == "__main__":
    unittest.main()
