#!/usr/bin/env python3
"""Wave X44: ``ov_saw_regq_hottail_scan`` 必须取消 s_args query/scale 停放（RED 合同）。

背景（与既有 ``musa_wave_qsa_sargs_park_query_test.py`` 相反）:
该既有合同锁的是停放形态本身。但远端第二轮 ELF（/tmp/elf2_lists_step0.json）
显示停放后 14 个 ``ov_saw_regq_hottail_scan`` 实例 ``PRIV=20..152``、
``VGPR=124``，其中默认主核 ``ov_saw_skinny_hot`` / ``ov_saw_skinny_window_hot``
由 CDM-9F-v2 的 ``64 VGPR, priv=0`` 退化为 ``124 VGPR, priv=20``。
源码根因：``s_args`` 把 ``query`` 指针转 ``uint64_t`` 经
``reinterpret_cast<const float4*>(static_cast<size_t>(sa.query))`` 还原，
丢失 ``addrspace(1)`` 且破坏 kernel 参数的 uniform shared-reg 属性，
触发 LICM 膨胀并溢栈（AGENTS.md §7.13.3 铁律 3 同型禁区）。

本测试锁修复形态（先红后绿）:
  1. hottail_scan 本体内不得再出现 ``uint64_t query`` 字段、
     ``s_args.query`` / ``s_args.scale`` 停放赋值、``sa.query`` / ``sa.scale`` 读取、
     以及 ``inttoptr`` / 仅 query 的指针还原模式
     ``reinterpret_cast<...>(static_cast<size_t>(sa.query))``
     （``uintptr_t(sa.query)`` 形态由 ``sa.query`` 检测覆盖）。
     kc/ks/vc/vs/hot_k/hot_v/rec/out/sel_ids 等其余 s_args 指针停放与还原
     是目标核既有设计，不在本合同范围（本合同仅要求 query/scale 解停放）；
  2. ``qh`` 必须由裸 kernel 参数 ``query`` 直接构造（``const float4* qh = query ...``），
     且体内全部 ``ov_saw_q4_scaled(qh, <arg>, ...)`` 的 <arg> 必须恰为裸参数 ``scale``；
  3. ``!QrSmem`` 下静态 SMEM ``static_assert(... <= 3072u ...)`` 仍在（防修复时顺手放宽悬崖）。

本测试不声称真机 ELF 数值；``priv=0`` / VGPR 恢复必须在远端 ``mcc`` 产物上独立审计。
既有 park 测试与本测试互斥：GREEN 时须由实现方同步退役/改写 park 测试，本 QA 不编辑它。

运行: PYTHONDONTWRITEBYTECODE=1 python3 <本文件>
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
TARGET = "ov_saw_regq_hottail_scan("
Q4_CALL_RE = r"ov_saw_q4_scaled\s*\(\s*qh\s*,\s*([^,]+),"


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
    """从 marker 处第一个 '{' 起括号平衡取函数体（签名参数内假定无花括号）。"""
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
    body = extract_body(code, TARGET)
    if not body:
        return ["BODY_NOT_FOUND"]
    fails: list[str] = []

    # 1. 停放形态必须消失（任一命中即红）。
    if re.search(r"\buint64_t\s+query\s*;", body):
        fails.append("QUERY_PARK_FIELD_PRESENT")
    if re.search(r"\bs_args\.query\b", body):
        fails.append("QUERY_PARK_ASSIGN_PRESENT")
    if re.search(r"\bs_args\.scale\b", body):
        fails.append("SCALE_PARK_ASSIGN_PRESENT")
    if re.search(r"\bsa\.query\b", body):
        fails.append("SA_QUERY_PRESENT")
    if re.search(r"\bsa\.scale\b", body):
        fails.append("SA_SCALE_PRESENT")
    if re.search(r"\binttoptr\b", body):
        fails.append("INTTOPTR_PRESENT")
    if re.search(r"reinterpret_cast<[^;@]*?>\s*\(\s*static_cast<size_t>\s*\(\s*sa\.query\b", body):
        fails.append("SA_POINTER_RESTORE_PRESENT")

    # 2. 必须直接用裸 kernel 参数 query/scale。
    qh = re.search(r"const\s+float4\*\s+qh\s*=\s*([^;]+);", body)
    if not qh:
        fails.append("QH_NOT_FOUND")
    elif not re.search(r"(?<![\w.])query\b", qh.group(1)):
        fails.append("QH_NOT_BARE_PARAM")
    elif re.search(r"\bsa\.", qh.group(1)):
        fails.append("QH_STILL_PARKED")

    hot_args = [a.strip() for a in re.findall(Q4_CALL_RE, body)]
    if not hot_args:
        fails.append("Q4_CALLS_MISSING")
    elif any(a != "scale" for a in hot_args):
        fails.append("Q4_NOT_BARE_SCALE")

    # 3. SMEM 静态悬崖门仍在且上限未放宽。
    if not re.search(r"static_assert\([^;]*?<=\s*3072u\b", body, re.S):
        fails.append("SMEM_ASSERT_NOT_3072")

    return fails


BAD_SNIPPET = r"""
__device__ __forceinline__ void ov_saw_regq_hottail_scan(const float4* query, float scale) {
    __shared__ struct { uint64_t query; float scale; } s_args;
    if (tid == 0) {
        s_args.query = reinterpret_cast<uint64_t>(query);
        s_args.scale = scale;
    }
    __syncthreads();
    const __volatile__ auto& sa = s_args;
    const float4* qh = reinterpret_cast<const float4*>(static_cast<size_t>(sa.query)) + 0;
    float4 v = ov_saw_q4_scaled(qh, sa.scale, 0);
    static_assert(sizeof(s_args) <= 3072u, "cliff");
}
"""

GOOD_SNIPPET = r"""
__device__ __forceinline__ void ov_saw_regq_hottail_scan(const float4* query, float scale) {
    __shared__ struct { int end; } s_args;
    const float4* qh = query + (kh * 8 + (tid >> 4)) * 64;
    float4 v = ov_saw_q4_scaled(qh, scale, 0);
    static_assert(sizeof(s_args) <= 3072u, "cliff");
}
"""


class QsaSargsUnparkContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.src = SRC.read_text(encoding="utf-8")

    def test_live_contract_all_green(self) -> None:
        # RED 阶段（源码未修）此断言必须失败，失败码见输出。
        self.assertEqual([], evaluate(self.src))

    def test_mutant_bad_parked_shape_killed(self) -> None:
        fails = evaluate(BAD_SNIPPET)
        self.assertIn("QUERY_PARK_FIELD_PRESENT", fails)
        self.assertIn("SA_QUERY_PRESENT", fails)
        self.assertIn("SA_SCALE_PRESENT", fails)

    def test_good_bare_param_shape_passes(self) -> None:
        self.assertEqual([], evaluate(GOOD_SNIPPET))


if __name__ == "__main__":
    unittest.main(verbosity=2)
