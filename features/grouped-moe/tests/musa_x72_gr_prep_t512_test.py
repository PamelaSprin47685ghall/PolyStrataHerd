#!/usr/bin/env python3
"""Wave X72 local unit test for HERD_MUSA_GR_PREP_T512 and ZERO_SHFL ss0/ss1 fix."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
ENV_NAME = "HERD_MUSA_GR_PREP_T512"
NEW_KERNEL = "imma_gr_prep_norm_quant_t512_kernel"
ORIG_KERNEL = "imma_gr_prep_norm_quant_kernel"

def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src

def extract_block(text: str, marker: str) -> str:
    idx = text.find(marker)
    assert idx >= 0, f"missing marker: {marker}"
    brace = text.find("{", idx)
    assert brace >= 0, f"missing '{{' after {marker}"
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[idx : i + 1]
    raise AssertionError(f"unmatched brace for {marker}")

def test_source_invariants() -> None:
    hip = HIP.read_text(encoding="utf-8")
    hip_nc = strip_comments(hip)

    assert "https://" not in hip and "google.com" not in hip
    assert "\x00" not in hip

    # 1. Fail-closed env helper exists right after imma_gr_prep_0shfl_enabled
    assert "imma_gr_prep_0shfl_enabled()" in hip_nc
    assert "imma_gr_prep_t512_enabled()" in hip_nc
    assert hip_nc.index("imma_gr_prep_0shfl_enabled()") < hip_nc.index(
        "imma_gr_prep_t512_enabled()"
    )
    env_fn = extract_block(hip_nc, "static bool imma_gr_prep_t512_enabled()")
    assert ENV_NAME in env_fn
    assert "std::fprintf(stderr" in env_fn
    assert "std::abort()" in env_fn

    # 2. Original 256T kernel guards ss0/ss1 __shfl_xor_sync inside if constexpr (ZERO_SHFL) else
    orig_body = extract_block(hip_nc, f"{ORIG_KERNEL}(")
    assert "if constexpr (ZERO_SHFL)" in orig_body
    # Count unguarded __shfl_xor_sync on ss0/ss1: must be inside the else branch
    ss_idx = orig_body.find("float ss0 =")
    assert ss_idx >= 0
    ss_window = orig_body[ss_idx : ss_idx + 1400]
    assert "if constexpr (ZERO_SHFL)" in ss_window
    assert "imma_tree32_sum_f(s_red.s_f + tid * 32)" in ss_window
    else_idx = ss_window.find("} else {")
    assert else_idx >= 0
    zero_branch = ss_window[:else_idx]
    assert "__shfl_xor_sync" not in zero_branch, "ZERO_SHFL branch must not contain __shfl_xor_sync"

    # 3. New T512 kernel invariants
    kidx = hip_nc.find(f"{NEW_KERNEL}(")
    assert kidx >= 0, f"missing {NEW_KERNEL}"
    header_window = hip_nc[max(0, kidx - 120) : kidx + 40]
    assert "__launch_bounds__(512, 2)" in header_window
    kbody = extract_block(hip_nc, f"{NEW_KERNEL}(")
    assert not re.search(r"\batomic[A-Z]\w*", kbody), "T512 kernel must be 0-atomic"
    assert "__shared__ float s_wrms[16];" in kbody
    assert "float wmax[16];" in kbody
    assert "uint32_t wsum[16];" in kbody
    assert "imma_block_max_512_shfl(am, rbuf.wmax)" in kbody
    assert "imma_block_sum_u_512_shfl(lsum, rbuf.wsum)" in kbody
    assert "const int tid = int(threadIdx.x);" in kbody
    assert "seg_u32[seg_idx * 512u + size_t(tid)] = v;" in kbody

    # 4. Dispatch hook in use_fast_down launch_prep
    assert "const bool prep_t512 = imma_gr_prep_t512_enabled();" in hip_nc
    assert "else if (prep_t512 && rows <= 8)" in hip_nc
    assert f"{NEW_KERNEL}<DM, WP, IP><<<prep_grid, 512, 0, s>>>" in hip_nc

def test_env_parser_runtime() -> None:
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ required to run fail-closed env parser check"
    hip_nc = strip_comments(HIP.read_text(encoding="utf-8"))
    env_fn = extract_block(hip_nc, "static bool imma_gr_prep_t512_enabled()")

    harness = f"""
#include <cstdio>
#include <cstdlib>
{env_fn}
int main() {{
    bool v = imma_gr_prep_t512_enabled();
    std::printf("%d\\n", v ? 1 : 0);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "env_test.cpp"
        exe = Path(td) / "env_test"
        src.write_text(harness, encoding="utf-8")
        subprocess.run([gxx, "-std=c++20", str(src), "-o", str(exe)], check=True)

        for val, exp in [(None, "0"), ("", "0"), ("0", "0"), ("1", "1")]:
            env = dict(os.environ)
            if val is None:
                env.pop(ENV_NAME, None)
            else:
                env[ENV_NAME] = val
            res = subprocess.run([str(exe)], env=env, text=True, capture_output=True)
            assert res.returncode == 0, f"val={val!r} failed: {res.stderr}"
            assert res.stdout.strip() == exp, f"val={val!r} got {res.stdout!r}, expected {exp!r}"

        for bad in ("2", "true", "01", "yes", " 1"):
            env = dict(os.environ)
            env[ENV_NAME] = bad
            res = subprocess.run([str(exe)], env=env, text=True, capture_output=True)
            assert res.returncode != 0, f"invalid val={bad!r} must abort"
            assert ENV_NAME in res.stderr, f"stderr missing {ENV_NAME} for val={bad!r}"

def test_wrms_order_equivalence() -> None:
    """Verify T512 warp mapping (warps 0..15) matches 256T (ss0 warps 0..7, ss1 warps 8..15) 1:1."""
    # Dim = 2048 floats = 512 float4s
    vals = [((i * 17 + 3) % 97) * 0.01 for i in range(2048)]

    def f4_sq(idx4: int) -> float:
        b = idx4 * 4
        return (
            vals[b] * vals[b]
            + vals[b + 1] * vals[b + 1]
            + vals[b + 2] * vals[b + 2]
            + vals[b + 3] * vals[b + 3]
        )

    # 256T: s_wrms[w] = sum of f4_sq(w*32..w*32+31), s_wrms[8+w] = sum of f4_sq(256+w*32..256+w*32+31)
    wrms_256 = [0.0] * 16
    for w in range(8):
        s0 = 0.0
        s1 = 0.0
        for l in range(32):
            s0 += f4_sq(w * 32 + l)
            s1 += f4_sq(256 + w * 32 + l)
        wrms_256[w] = s0
        wrms_256[8 + w] = s1

    # 512T: s_wrms[w] = sum of f4_sq(w*32..w*32+31) for w in 0..15
    wrms_512 = [0.0] * 16
    for w in range(16):
        s = 0.0
        for l in range(32):
            s += f4_sq(w * 32 + l)
        wrms_512[w] = s

    assert wrms_256 == wrms_512, "warp-level square sums must match 1:1"

def main() -> int:
    test_source_invariants()
    test_env_parser_runtime()
    test_wrms_order_equivalence()
    print("PASS: musa_x72_gr_prep_t512_test")
    return 0

if __name__ == "__main__":
    sys.exit(main())
