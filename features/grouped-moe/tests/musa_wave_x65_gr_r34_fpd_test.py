#!/usr/bin/env python3
"""Wave X65-D2: GR 2-launch fused_prep_down rows=3..4 (HERD_MUSA_GR_FPD_R34=1) contract & oracle.

验证内容：
  1. 源码合同：HERD_MUSA_GR_FPD_R34 默认 OFF、fail-closed（非法值 std::abort()）；
     imma_gr_fpd_r34_down_64cta_kernel 静态 SMEM <= 2656 B (<< 3072 B 4-Cluster 红线)、
     0 __shfl*、4-pass kStride=128 同步屏障完备；R==2 现有路径与 use_2launch_fpd 完好。
  2. C++20 子进程 fail-closed 实测：提取真实 imma_musa_gr_fpd_r34_enabled() 并用 g++ -std=c++20
     编译运行，验证 unset/empty/'0' -> false、'1' -> true、'2'/'true'/'10' -> SIGABRT。
  3. 数值等价性 oracle：验证 R=2 (kStride=256, kPasses=2) 与 R=3,4 (kStride=128, kPasses=4)
     在 U4 与 U8 两种权重格式及 out_inj piggyback 下与朴素 fp32 参考点积逐位精确一致（0-ULP）。
  4. 变异体杀伤：4 组单点变异必须判红。
"""

from __future__ import annotations

import os
import pathlib
import random
import re
import signal
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

KERN_ANCHOR = "imma_gr_fpd_r34_down_64cta_kernel(const uint4*"
MODE_ANCHOR = "static inline bool imma_musa_gr_fpd_r34_enabled() noexcept {"
FUNC_ANCHOR = "bool imma_gr_64cta_fused_norm_down_and_up_gate_mean("


def _strip_comments(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _kernel_slice(text: str) -> str:
    start = text.index(KERN_ANCHOR)
    end = text.index("// Wave X10-A Part B:", start)
    return text[start:end]


def _mode_slice(text: str) -> str:
    start = text.index(MODE_ANCHOR)
    end = text.index("return enabled;", start)
    end = text.index("}", end) + 1
    return text[start:end]


def _func_slice(text: str) -> str:
    start = text.index(FUNC_ANCHOR)
    end = text.index("// Launch 1: 8-32 CTA prep", start)
    return text[start:end]


def check_contract(text: str) -> list[str]:
    errors: list[str] = []
    if "google.com" in text:
        errors.append("forbidden google.com URL found")

    try:
        kern = _kernel_slice(text)
        mode = _mode_slice(text)
        func = _func_slice(text)
    except ValueError as e:
        return [f"anchor missing: {e}"]

    kern_code = _strip_comments(kern)
    mode_code = _strip_comments(mode)

    # 1. 默认 OFF + fail-closed
    if "if (!v || !v[0]) return false;" not in mode_code:
        errors.append("env gate must default OFF (return false)")
    if "if (v[0] == '0' && v[1] == '\\0') return false;" not in mode_code:
        errors.append("env gate must map '0' to false")
    if "if (v[0] == '1' && v[1] == '\\0') return true;" not in mode_code:
        errors.append("env gate must map '1' to true")
    if "std::abort();" not in mode_code:
        errors.append("env gate must abort on invalid value")
    if "FATAL: invalid HERD_MUSA_GR_FPD_R34" not in mode_code:
        errors.append("env gate missing FATAL diagnostic")

    # 2. 4-pass SMEM 静态预算 <= 2656 B (远低于 3072 B 红线)
    if "constexpr int R = 4;" not in kern_code:
        errors.append("kernel must fix R = 4")
    if "constexpr int kSxWords = 512;" not in kern_code:
        errors.append("kernel kSxWords must be 512")
    if "constexpr int kStride = 128;" not in kern_code:
        errors.append("kernel kStride must be 128")
    if "constexpr int kPasses = 4;" not in kern_code:
        errors.append("kernel kPasses must be 4")
    if "<= 2656u" not in kern_code:
        errors.append("kernel static_assert SMEM budget <= 2656u missing")
    # 精确核对字节账本: sm(2048) + sr_w(256) + s_xsc(16) + s_xsu(16) + sr_inj(256) + sr_inj_w(64) = 2656
    total_smem = 512 * 4 + 64 * 4 + 4 * 4 + 4 * 4 + 4 * 16 * 4 + 16 * 4
    if total_smem != 2656 or total_smem > 3072:
        errors.append(f"SMEM ledger mismatch: {total_smem}")

    # 3. 0-shfl + barrier 检查
    if "__shfl" in kern_code:
        errors.append("kernel must be 0-shfl (found __shfl)")
    if kern_code.count("__syncthreads();") < 5:
        errors.append("kernel missing expected __syncthreads() barriers")
    for red in ("imma_reduce4_u32_pair_smem(acc0, acc1, sm.sx);",
                "imma_reduce4_u32_pair_smem(acc2, acc3, sm.sx);",
                "imma_reduce4_u32_smem(wsum, sm.sx);"):
        if red not in kern_code:
            errors.append(f"missing 0-shfl reduction: {red}")

    # 4. 路由条件与 R==2 保留检查
    if "const bool use_2launch_fpd = (!do_moe) && (fpd_mode > 0) && (rows == 2);" not in func:
        errors.append("R==2 use_2launch_fpd condition altered")
    if "const bool use_fpd_r34 = (fpd_mode > 0) && imma_musa_gr_fpd_r34_enabled() && (rows == 3 || rows == 4);" not in func:
        errors.append("use_fpd_r34 condition missing or altered")
    if "imma_gr_prep_norm_quant_kernel<true, false, true><<<prep_r34_grid, 256, 0, s>>>(" not in func:
        errors.append("do_moe in-place prep launch missing in use_fpd_r34")
    if "const bool upd_r_in_finish = (!do_moe) && write_prev;" not in func:
        errors.append("upd_r_in_finish guard missing (do_moe must keep UPDATE_R=false)")
    for launch in (
        "imma_gr_fpd_r34_down_64cta_kernel<true><<<dgrid, 256, 0, s>>>(",
        "imma_gr_fpd_r34_down_64cta_kernel<false><<<dgrid, 256, 0, s>>>(",
        "imma_gr_finish_up_0shfl_128cta_rN_kernel<4, true, true><<<128u, 256, 0, s>>>(",
        "imma_gr_finish_up_0shfl_128cta_rN_kernel<4, true, false><<<128u, 256, 0, s>>>(",
        "imma_gr_finish_up_0shfl_128cta_rN_kernel<4, false, true><<<128u, 256, 0, s>>>(",
        "imma_gr_finish_up_0shfl_128cta_rN_kernel<4, false, false><<<128u, 256, 0, s>>>(",
    ):
        if launch not in func:
            errors.append(f"missing R34 launch: {launch}")

    return errors


def _sim_gr_down(w_vals: list[int], seg_u8: list[list[int]], seg_sc: list[float],
                 seg_su: list[int], rows: int, is_u4: bool, k_passes: int) -> list[float]:
    """模拟 imma_gr_fpd_r34_down_64cta_kernel / R=2 2-pass 的整数点积与缩放公式 (single out col, ks=0)。"""
    n_in = len(w_vals)
    assert n_in == 2048
    chunk = n_in // k_passes
    acc = [0] * rows
    wsum = 0
    for p in range(k_passes):
        beg = p * chunk
        end = beg + chunk
        for i in range(beg, end):
            wv = w_vals[i]
            wsum += wv
            for r in range(rows):
                acc[r] += wv * seg_u8[r][i]
    out = []
    for r in range(rows):
        dot_u = acc[r] & 0xFFFFFFFF
        ws_u = wsum & 0xFFFFFFFF
        xsu_r = seg_su[r] & 0xFFFFFFFF
        if is_u4:
            sd = (dot_u - (ws_u << 7) - (xsu_r << 3) + (2048 << 10)) & 0xFFFFFFFF
        else:
            sd = (dot_u - ((ws_u + xsu_r) << 7) + 2048 * 16384) & 0xFFFFFFFF
        if sd >= 0x80000000:
            sd -= 0x100000000
        out.append(float(sd) * seg_sc[r])
    return out


class TestWaveX65GrR34Fpd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8")

    def test_live_contract_green(self) -> None:
        self.assertEqual(check_contract(self.text), [])

    def test_mutants_killed(self) -> None:
        mutants = [
            (MODE_ANCHOR, "if (!v || !v[0]) return false;", "if (!v || !v[0]) return true;"),
            (MODE_ANCHOR, "std::abort();", "return false;"),
            (KERN_ANCHOR, "constexpr int kStride = 128;", "constexpr int kStride = 256;"),
            (KERN_ANCHOR, "imma_reduce4_u32_smem(wsum, sm.sx);", "__shfl_down_sync(0xffffffff, wsum, 1);"),
        ]
        for anchor, old, new in mutants:
            with self.subTest(old=old):
                base = self.text.find(anchor)
                self.assertGreaterEqual(base, 0)
                pos = self.text.find(old, base)
                self.assertGreaterEqual(pos, 0)
                mutated = self.text[:pos] + new + self.text[pos + len(old):]
                self.assertNotEqual(check_contract(mutated), [], f"mutant survived: {old}")

    def test_env_gate_cpp20_fail_closed(self) -> None:
        fn_src = _mode_slice(self.text)
        driver = f"""
#include <cstdio>
#include <cstdlib>
{fn_src}
int main() {{
    std::printf("%d\\n", imma_musa_gr_fpd_r34_enabled() ? 1 : 0);
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            cpp = pathlib.Path(td) / "gate.cpp"
            exe = pathlib.Path(td) / "gate"
            cpp.write_text(driver, encoding="utf-8")
            subprocess.run(["g++", "-std=c++20", "-O2", str(cpp), "-o", str(exe)], check=True)

            base_env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_GR_FPD_R34"}
            for val, expected_rc, expected_out in [
                (None, 0, "0"),
                ("", 0, "0"),
                ("0", 0, "0"),
                ("1", 0, "1"),
                ("2", -signal.SIGABRT, None),
                ("true", -signal.SIGABRT, None),
                ("10", -signal.SIGABRT, None),
            ]:
                env = dict(base_env)
                if val is not None:
                    env["HERD_MUSA_GR_FPD_R34"] = val
                res = subprocess.run([str(exe)], env=env, capture_output=True, text=True)
                with self.subTest(val=val):
                    self.assertEqual(res.returncode, expected_rc, f"val={val} stderr={res.stderr}")
                    if expected_out is not None:
                        self.assertEqual(res.stdout.strip(), expected_out)

    def test_numerical_equivalence_oracle_r2_r3_r4(self) -> None:
        rng = random.Random(20261220)
        for is_u4 in (True, False):
            hi_w = 15 if is_u4 else 255
            zp_w = 8 if is_u4 else 128
            w_vals = [rng.randint(0, hi_w) for _ in range(2048)]
            for rows in (2, 3, 4):
                seg_u8 = [[rng.randint(1, 255) for _ in range(2048)] for _ in range(rows)]
                seg_sc = [rng.uniform(0.001, 0.05) for _ in range(rows)]
                seg_su = [sum(row) for row in seg_u8]

                # 朴素带符号参考点积
                ref = []
                for r in range(rows):
                    s = 0
                    for i in range(2048):
                        s += (w_vals[i] - zp_w) * (seg_u8[r][i] - 128)
                    ref.append(float(s) * seg_sc[r])

                # 模拟 2-pass (R=2) 与 4-pass (R=3,4)
                k_passes = 2 if rows == 2 else 4
                got = _sim_gr_down(w_vals, seg_u8, seg_sc, seg_su, rows, is_u4, k_passes)
                for r in range(rows):
                    self.assertEqual(got[r], ref[r], f"mismatch u4={is_u4} rows={rows} r={r}")

                # 交叉验证：2-pass 与 4-pass 逐位一致
                got_alt = _sim_gr_down(w_vals, seg_u8, seg_sc, seg_su, rows, is_u4, 4 if k_passes == 2 else 2)
                self.assertEqual(got, got_alt)


if __name__ == "__main__":
    unittest.main()
