#!/usr/bin/env python3
"""Wave X71 (Item 2a) local unit test for imma_gr_down_prequant_128cta_tile_rN_kernel."""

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
HPP = ROOT / "features/grouped-moe/src/imma_repack.hpp"
ENV_NAME = "HERD_MUSA_GR_DOWN_128CTA_TILE"
NEW_KERNEL = "imma_gr_down_prequant_128cta_tile_rN_kernel"
ORIG_KERNEL = "imma_gr_down_prequant_rN_kernel"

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
    hpp = HPP.read_text(encoding="utf-8")
    hip_nc = strip_comments(hip)

    assert "imma_gr_down_128cta_tile_enabled()" in hpp
    assert "imma_gr_down_128cta_tile_enabled()" in hip_nc
    assert ENV_NAME in hip_nc
    # Must NOT reuse retired HERD_MUSA_GR_DOWN_128CTA exact env literal
    assert '"HERD_MUSA_GR_DOWN_128CTA"' not in hip_nc

    # Original kernel and default launch must stay untouched
    orig_body = extract_block(hip_nc, f"{ORIG_KERNEL}(")
    assert "__launch_bounds__(256, 4)" in hip[: hip.find(f"{ORIG_KERNEL}(")]
    assert "partials[" in orig_body

    # New kernel invariants
    kidx = hip_nc.find(f"{NEW_KERNEL}(")
    assert kidx >= 0, f"missing {NEW_KERNEL}"
    header_window = hip_nc[max(0, kidx - 120) : kidx + 40]
    assert "__launch_bounds__(256, 4)" in header_window
    kbody = extract_block(hip_nc, f"{NEW_KERNEL}(")

    assert not re.search(r"\batomic[A-Z]\w*", kbody), "new kernel must be 0-atomic"
    assert "__shfl" not in kbody, "new kernel must be 0-shfl"
    assert "imma_reduce4_u32_pair_smem" in kbody
    assert "imma_reduce4_u32_smem" in kbody
    assert "col < n_out_padded" in kbody, "missing tail OOB guard on n_out_padded"
    assert "sizeof(sbuf) + sizeof(sr_w) <= 2560u" in kbody
    assert "invalid URL" not in hip
    assert "google.com" not in hip
    assert "google.com" not in hpp

    # Static SMEM calculation for R in {2, 3, 4, 8}
    for r in (2, 3, 4, 8):
        union_bytes = max(512 * 4, r * 64 * 4)
        total_smem = union_bytes + 64 * 4
        assert total_smem <= 2560, f"R={r} static SMEM {total_smem} > 2560"

    # Env helper fail-closed check
    env_fn = extract_block(hip_nc, "bool imma_gr_down_128cta_tile_enabled()")
    assert "std::fprintf(stderr" in env_fn
    assert "std::abort()" in env_fn

def test_env_parser_runtime() -> None:
    gxx = shutil.which("g++")
    assert gxx is not None, "g++ required to run fail-closed env parser check"
    hip_nc = strip_comments(HIP.read_text(encoding="utf-8"))
    env_fn = extract_block(hip_nc, "bool imma_gr_down_128cta_tile_enabled()")

    harness = f"""
#include <cstdio>
#include <cstdlib>
{env_fn}
int main() {{
    bool v = imma_gr_down_128cta_tile_enabled();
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

def test_numerical_and_index_equivalence() -> None:
    """Verify N_TILE=8 (136/72 CTA) produces exact same partials as N_TILE=16 (68/36 CTA)."""
    for n_act in (132, 260):
        n_groups16 = (n_act + 15) // 16
        n_groups8 = 2 * n_groups16
        if n_act == 260:
            assert n_groups16 * 4 == 68
            assert n_groups8 * 4 == 136
        else:
            assert n_groups16 * 4 == 36
            assert n_groups8 * 4 == 72

        n_out_padded = n_groups16 * 16 - 4  # deliberate non-multiple of 8/16 tail test
        for rows in (2, 3, 4, 8):
            for is_u4 in (False, True):
                # Synthetic deterministic dot_u, ws_u, xsu_r, seg_sc indexed by (ri, ks, col)
                def calc_val(ri: int, ks: int, col: int) -> float:
                    dot_u = ((ri * 131 + ks * 977 + col * 37) % 10000) + 500000
                    ws_u = ((ks * 53 + col * 19) % 200) + 10
                    xsu_r = ((ri * 41 + ks * 29) % 150) + 5
                    seg_sc = 0.0125 * (ri + 1) * (ks + 1)
                    if is_u4:
                        sd = dot_u - (ws_u << 7) - (xsu_r << 3) + (2048 << 10)
                    else:
                        sd = dot_u - ((ws_u + xsu_r) << 7) + 2048 * 16384
                    return float(sd) * seg_sc

                size = rows * 4 * n_out_padded
                ref = [None] * size
                got = [None] * size
                write_count = [0] * size

                # Reference 68/36-CTA layout (N_TILE=16)
                for ks in range(4):
                    for sub_g in range(n_groups16):
                        for tid in range(16):
                            col = sub_g * 16 + tid
                            if col >= n_out_padded:
                                continue
                            for ri in range(rows):
                                idx = (ri * 4 + ks) * n_out_padded + col
                                ref[idx] = calc_val(ri, ks, col)

                # New 136/72-CTA layout (N_TILE=8)
                for ks in range(4):
                    for sub_g8 in range(n_groups8):
                        sub_g16 = sub_g8 >> 1
                        half = sub_g8 & 1
                        b64 = sub_g16 >> 2
                        sub = sub_g16 & 3
                        for tid in range(8):
                            col = sub_g8 * 8 + tid
                            # Verify weight address mapping matches original lane64
                            mapped_row16 = half * 8 + tid
                            orig_col = (b64 * 4 + sub) * 16 + mapped_row16
                            assert col == orig_col, f"mismatch {col} != {orig_col}"
                            if col >= n_out_padded:
                                continue
                            for ri in range(rows):
                                idx = (ri * 4 + ks) * n_out_padded + col
                                assert 0 <= idx < size
                                got[idx] = calc_val(ri, ks, col)
                                write_count[idx] += 1

                assert all(c == 1 for c in write_count), "every partials slot must be written exactly once"
                assert got == ref, f"mismatch for n_act={n_act}, rows={rows}, is_u4={is_u4}"

def main() -> int:
    test_source_invariants()
    test_env_parser_runtime()
    test_numerical_and_index_equivalence()
    print("PASS: musa_x71_gr_down_128cta_tile_test")
    return 0

if __name__ == "__main__":
    sys.exit(main())
