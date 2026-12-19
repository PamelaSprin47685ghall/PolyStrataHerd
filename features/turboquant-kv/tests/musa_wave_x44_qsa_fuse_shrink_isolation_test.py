#!/usr/bin/env python3
"""Wave X44: ``ov_saw_skinny_fuse_merge_kh`` 的 done_shrink 必须移出 smem_v union（RED 合同）。

真 Bug（§7.21.3 ``HERD_MUSA_QSA_FUSE_MERGE=1`` 第 2 token 分叉根因）:
``attention_overhaul.hip`` 的 ``ov_saw_skinny_fuse_merge_kh`` 把 ``done_shrink``
放在与 ``smem_v[2][256]`` 共地址的 ``union smem_u`` 里（struct fuse 在偏移 64B 起）；
随后 ``smem_v[0][tid] = ov_signed(...)`` 在 ``tid==16`` 时直接覆写偏移 64..68B，
即 ``done_shrink`` 本体。再把已被踩坏的 ``smem_u.fuse.done_shrink`` 传给
``ov_saw_wht128_store_smem_128t``，WHT128 归一化缩放被输出值污染。

本测试锁修复形态（先红后绿）:
  1. kh 本体内不得再有同时含 ``smem_v`` 与 ``done_shrink`` 的 union 定义，
     不得再读写 ``.done_shrink`` / ``fuse.done_shrink``；
  2. 必须存在独立 ``__shared__ float <...shrink...>`` 声明（脱离 union）；
  3. 独立声明必须出现在向 ``ov_saw_wht128_store_smem_128t`` 传 shrink 的调用之前，
     且该调用实参须含该 shrink 变量名（不传 union 成员）；
  4. SMEM 悬崖门仍在：接受 ``static_assert(sizeof(smem_u) <= 3072u``，
     亦接受从 ``sizeof(smem_u)`` 起的同限组合门
     ``static_assert(sizeof(smem_u) + sizeof(<独立shrink>) <= 3072u``（含更多项的等价组合），上限不得放宽。

本测试不声称真机数值；分叉是否消除以远端 FUSE_MERGE=1 短门对照为准。
既有 ``musa_wave_qsa_fuse_merge_twostage_test.py`` 锁了 union 别名断言原文，
GREEN 时须由实现方同步改旧测试，本 QA 不编辑它。

运行: PYTHONDONTWRITEBYTECODE=1 python3 <本文件>
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
KH_MARKER = "void ov_saw_skinny_fuse_merge_kh("
STORE_CALL = "ov_saw_wht128_store_smem_128t("


def strip_comments(src: str) -> str:
    """剥离 // 与 /* */ 注释（替换为空格，保持长度/行号不变），字符串原样保留。"""
    out = list(src)
    i, n = 0, len(src)
    state = "code"
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            elif c == "/" and nxt == "/":
                state = "line"
                out[i] = out[i + 1] = " "
                i += 2
                continue
            elif c == "/" and nxt == "*":
                state = "block"
                out[i] = out[i + 1] = " "
                i += 2
                continue
        elif state in ("str", "chr"):
            quote = '"' if state == "str" else "'"
            if c == "\\":
                i += 2
                continue
            if c == quote:
                state = "code"
        elif state == "line":
            if c == "\n":
                state = "code"
            else:
                out[i] = " "
        elif state == "block":
            if c == "*" and nxt == "/":
                out[i] = out[i + 1] = " "
                i += 2
                state = "code"
                continue
            if c != "\n":
                out[i] = " "
        i += 1
    return "".join(out)


def extract_body(src: str, marker: str) -> str:
    """从 marker 处第一个 '{' 起括号平衡取函数体。"""
    idx = src.find(marker)
    if idx < 0:
        return ""
    brace = src.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : i + 1]
    return ""


def evaluate(src: str) -> list[str]:
    """对给定源码跑全部合同，返回失败码列表（空 = 全过）。"""
    code = strip_comments(src)
    body = extract_body(code, KH_MARKER)
    if not body:
        return ["BODY_NOT_FOUND"]
    fails: list[str] = []

    # 1. union 踩踏形态必须消失。
    union_m = re.search(r"union\s*\{(.*?)\}\s*smem_u\s*;", body, re.S)
    if not union_m:
        fails.append("SMEM_UNION_NOT_FOUND")
    elif "smem_v" in union_m.group(1) and "done_shrink" in union_m.group(1):
        fails.append("UNION_TRAMPLE_PRESENT")
    if re.search(r"\.\s*done_shrink\b", body):
        fails.append("DONE_SHRINK_UNION_USED")

    # 2+3. 独立 __shared__ float shrink 声明且先于 store 调用，实参含该变量。
    decl = re.search(r"__shared__\s+float\s+(\w*shrink\w*)\s*(?:\[[^\]]*\])?\s*;", body)
    if not decl:
        fails.append("SHRINK_DECL_MISSING")
    else:
        call_m = re.search(re.escape(STORE_CALL) + r"([^;]+);", body)
        if not call_m:
            fails.append("STORE_CALL_MISSING")
        else:
            if decl.start() > call_m.start():
                fails.append("SHRINK_DECL_AFTER_CALL")
            if not re.search(rf"\b{re.escape(decl.group(1))}\b", call_m.group(1)):
                fails.append("STORE_CALL_NOT_USING_SHRINK")

    # 4. SMEM 悬崖静态门仍在（接受从 sizeof(smem_u) 起的同限组合门）。
    if not re.search(r"static_assert\(\s*sizeof\(smem_u\)(?:\s*\+\s*sizeof\([^)]*\))*\s*<=\s*3072u\b", body):
        fails.append("SMEM_ASSERT_NOT_3072")

    return fails


BAD_SNIPPET = r"""
__device__ __forceinline__ void ov_saw_skinny_fuse_merge_kh(const float* rec) {
    alignas(16) __shared__ union {
        float smem_v[2][256];
        struct { float fac[16]; float done_shrink; } fuse;
    } smem_u;
    static_assert(sizeof(smem_u) <= 3072u, "cliff");
    if (tid == 0) { smem_u.fuse.done_shrink = 1.0f; }
    __syncthreads();
    smem_u.smem_v[0][tid] = 0.f;
    __syncthreads();
    ov_saw_wht128_store_smem_128t(smem_u.smem_v, smem_u.fuse.done_shrink, out, head, tid);
}
"""

GOOD_SNIPPET = r"""
__device__ __forceinline__ void ov_saw_skinny_fuse_merge_kh(const float* rec) {
    alignas(16) __shared__ union { float smem_v[2][256]; } smem_u;
    __shared__ float s_shrink;
    static_assert(sizeof(smem_u) <= 3072u, "cliff");
    if (tid == 0) { s_shrink = 1.0f; }
    __syncthreads();
    smem_u.smem_v[0][tid] = 0.f;
    __syncthreads();
    ov_saw_wht128_store_smem_128t(smem_u.smem_v, s_shrink, out, head, tid);
}
"""


class QsaFuseShrinkIsolationContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.src = SRC.read_text(encoding="utf-8")

    def test_live_contract_all_green(self) -> None:
        # RED 阶段（源码未修）此断言必须失败，失败码见输出。
        self.assertEqual([], evaluate(self.src))

    def test_mutant_bad_union_shape_killed(self) -> None:
        fails = evaluate(BAD_SNIPPET)
        self.assertIn("UNION_TRAMPLE_PRESENT", fails)
        self.assertIn("DONE_SHRINK_UNION_USED", fails)
        self.assertIn("SHRINK_DECL_MISSING", fails)

    def test_good_isolated_shape_passes(self) -> None:
        self.assertEqual([], evaluate(GOOD_SNIPPET))


if __name__ == "__main__":
    unittest.main(verbosity=2)
