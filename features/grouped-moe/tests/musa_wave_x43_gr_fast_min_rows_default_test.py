#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗合同：`HERD_MUSA_GR_FAST_MIN_ROWS` 缺省回落 1 语义静态锁定。

被测对象（只读）：``features/grouped-moe/src/imma_repack.hip`` 中唯一解析点
``std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS")``（现场基线：全文件精确 getenv
次数恰 1，见 ``test_01``），位于 ``imma_gr_fused_norm_down_and_up_gate_mean``
内 ``static const int gr_fast_min_rows`` lambda（现场约 :17012-17015；
消费点约 :17027/:17029 两处 ``rows >= gr_fast_min_rows``）。

当前锁定语义（与任务描述逐字一致，无末尾校验、无整串比较、无 abort）：
首字符松散判定——只看 ``v[0]``，``'1' <= v[0] <= '8'`` 时返回
``v[0] - '0'``（故 ``"10"->1``、``"3abc"->3``）；其余一切值（含未设、
空串、``"0"``、``"9"``、``" 2"``、``"true"``、``"-1"``）静默回落 1
（Wave X44 修3：rows==1 与 n==1 精确路径统一走同一
GR 快路径，消除 MIN_ROWS=2 时 n=1 与 rows>=2 的路径不对称），
无 ``std::abort()``、无具名非法拒绝。首字符松散判定与静默回落 1 为当前
锁定语义，是否应收紧为整串严格比较 / fail-closed 待产品裁决，本测试
只锁当前数值语义，不主张改 fail-closed，不在本域改源码。

边界：静态合同只锁当前数值语义与计数基线；不声称已验真机。与相邻
独立开关 ``HERD_MUSA_GR_FAST``（模式开关，已有 x43 合同
``musa_wave_x43_gr_fast_default_test.py``）、``HERD_MUSA_GR_FUSE_FINISH``、
``HERD_MUSA_GR_INPLACE_R`` 无关，不得混写；本文件不读 ``seams.cpp``
（他域编辑中），消费点核查仅限只读 ``imma_repack.hip`` 本文件。

覆盖分工（前置去重，2026-12-17 现场检索 ``features/grouped-moe/tests/``
精确 env 名，子串命中逐行核对）：既有引用均不算已锁——

- ``musa_wave_x3_inplace_r_and_route_test.py:1173,1225,1262`` 以 ``"1"``
  置位测下游派发形态（rows<min_rows 不走 fast 等），不锁定解析缺省回落 1；
- ``musa_wave_cdm9g_gr_fuse_finish_test.py:1606,1679`` 同上仅 harness 置位；
- ``musa_wave_x10a_gr_64cta_finishup_test.py`` C++ harness
  ``setenv(..., "2", 1)`` 仅置位（显式置 2，不构成缺省锁定）；
- ``musa_wave_x8c_gr_singlepass_seqs4_192_test.py:1492`` 仅 harness 置位；
- ``musa_wave_x43_gr_fast_default_test.py:28`` 仅声明本 env 为独立开关。

既有测试未见针对缺省回落 1 与首字符 1..8 边界的直接语义表及翻转缺省
变异体，故本域新建：本文件补解析语义表与翻转变异体，不冒充首锁派发
形态（派发形态仍归 x3/cdm9g harness）。
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe" / "src" / "imma_repack.hip"
ENV_EXACT = 'std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS")'
VAR = "gr_fast_min_rows"
FUNC = "bool imma_gr_fused_norm_down_and_up_gate_mean("

TEXT = HIP.read_text(encoding="utf-8", errors="strict")
OFFS = [m.start() for m in re.finditer(re.escape(ENV_EXACT), TEXT)]

# (env 值, 规则名后缀, 期望数值)；None 表示未设。
CASES = [
    (None, "UNSET", 1),
    ("", "EMPTY", 1),
    ("1", "ONE", 1),
    ("8", "EIGHT", 8),
    ("0", "ZERO", 1),
    ("9", "NINE", 1),
    ("10", "TEN", 1),
    ("3abc", "3ABC", 3),
    (" 2", "SPACE2", 1),
    ("true", "TRUE", 1),
    ("-1", "MINUS1", 1),
]


def slice_text():
    """解析 lambda 切片（现场原文）：自变量声明至 ``}();`` 收尾。"""
    assert len(OFFS) == 1, f"getenv 基线应为 1，现场 {len(OFFS)}"
    start = TEXT.rfind(f"static const int {VAR}", 0, OFFS[0])
    end = TEXT.find("}();", OFFS[0]) + len("}();")
    return TEXT[start:end]


def evaluate(s):
    """按切片字面分支求值（首字符松散/全串严格变体分别建模）。

    采用等价可执行字面求值（纯 Python 复刻切片内
    ``v[0] >= 'lo' && v[0] <= 'hi'`` 与末尾 ``return <fallback>``），不编译。
    返回 (值表, 错误规则列表)。
    """
    errs = []
    if s.count(ENV_EXACT) != 1:
        errs.append("MIN_GETENV_COUNT")
    branch = re.search(
        r"if\s*\(\s*v\s*&&\s*v\[0\]\s*>=\s*'(.)'\s*&&\s*v\[0\]\s*<=\s*'(.)'"
        r"(\s*&&\s*v\[1\]\s*==\s*'\\0')?\s*\)\s*return\s+v\[0\]\s*-\s*'0'\s*;",
        s)
    lo = hi = None
    mode = None
    if not branch:
        errs.append("MIN_BRANCH_MISSING")
    else:
        lo, hi, full = branch.group(1), branch.group(2), branch.group(3)
        mode = "full" if full else "loose"
        if lo != "1":
            errs.append("MIN_LO_NOT_1")
        if hi != "8":
            errs.append("MIN_HI_NOT_8")
        if mode != "loose":
            errs.append("MIN_LOOSE_MISSING")
    rets = re.findall(r"return\s+(\d+)\s*;", s)
    fallback = int(rets[-1]) if rets else None
    if fallback is None:
        errs.append("MIN_FALLBACK_MISSING")
        fallback = 1
    elif fallback != 1:
        errs.append("MIN_FALLBACK_NOT_1")

    def value(env):
        if env is None or env == "" or lo is None:
            return fallback
        if mode == "full":
            if len(env) == 1 and lo <= env[0] <= hi:
                return ord(env[0]) - ord("0")
            return fallback
        if lo <= env[0] <= hi:
            return ord(env[0]) - ord("0")
        return fallback

    values = {}
    for env, name, want in CASES:
        got = value(env)
        values[env] = got
        if got != want:
            errs.append(f"MIN_SEM_{name}")
    return values, errs


class GrFastMinRowsDefaultTest(unittest.TestCase):
    def test_01_total_getenv_count_baseline1(self):
        # 基线 1 写死于注释：现场 grep 精确 env 字符串的 getenv 总次数
        # （限 imma_repack.hip）；无后缀的 HERD_MUSA_GR_FAST 不计入。
        self.assertEqual(TEXT.count(ENV_EXACT), 1)
        self.assertEqual(len(OFFS), 1)

    def test_02_anchor_verbatim_and_ordered(self):
        s = slice_text()
        self.assertEqual(s.count(ENV_EXACT), 1)
        for line in (
            "static const int gr_fast_min_rows = []() noexcept -> int {",
            'const char* v = std::getenv("HERD_MUSA_GR_FAST_MIN_ROWS");',
            "if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';",
            "return 1;",
        ):
            self.assertEqual(s.count(line), 1, line)
        func_pos = TEXT.find(FUNC)
        def_pos = TEXT.find("static const int gr_fast_min_rows")
        cons = [m.start() for m in
                re.finditer(re.escape("rows >= gr_fast_min_rows"), TEXT)]
        self.assertTrue(0 <= func_pos < def_pos < OFFS[0])
        self.assertEqual(len(cons), 2)
        self.assertTrue(OFFS[0] < cons[0] < cons[1])

    def test_03_no_abort_in_slice(self):
        # 与相邻 fail-closed 开关（FUSE_FINISH/INPLACE_R 同文件均有 abort）
        # 对照：本解析当前静默回落，计数基线各 0。
        s = slice_text()
        self.assertEqual(s.count("std::abort()"), 0)
        self.assertEqual(s.count("FATAL"), 0)
        self.assertEqual(s.count("HERD_MUSA_GR_FAST"), 1)

    def test_04_semantics_table(self):
        # 首字符松散判定与静默回落 1 为当前锁定语义，待产品裁决是否收紧。
        values, errs = evaluate(slice_text())
        self.assertEqual(errs, [], f"评估错误: {errs}")
        for env, name, want in CASES:
            with self.subTest(case=name):
                self.assertEqual(values[env], want, f"env={env!r}")

    def test_05_consumers_gate_fast_paths(self):
        # 同函数内两处消费以该数值门控 GR fast 路径；值经解析变量传入，
        # 除解析点外无裸 getenv 直读（总数基线 1 + 逐点落位）。
        region = TEXT[TEXT.find(FUNC):]
        self.assertIn("(gr_fast_mode == 1 || gr_fast_mode == 3) && share_weights "
                      "&& rows >= gr_fast_min_rows && rows <= 8", region)
        self.assertIn("(gr_fast_mode == 1 || gr_fast_mode == 2) && share_weights "
                      "&& rows >= gr_fast_min_rows && rows <= 8", region)
        self.assertEqual(region.count("rows >= gr_fast_min_rows"), 2)
        self.assertEqual(region.count(VAR), 3)  # 定义 1 + 消费 2

    def test_06_mutants_killed(self):
        s = slice_text()
        mutants = [
            ("FB1_TO_2", "        return 1;\n", "        return 2;\n",
             ["MIN_FALLBACK_NOT_1", "MIN_SEM_UNSET", "MIN_SEM_ZERO",
              "MIN_SEM_EMPTY", "MIN_SEM_NINE", "MIN_SEM_SPACE2",
              "MIN_SEM_TRUE", "MIN_SEM_MINUS1"]),
            ("HI8_TO_4", "v[0] <= '8'", "v[0] <= '4'",
             ["MIN_HI_NOT_8", "MIN_SEM_EIGHT"]),
            ("LOOSE_TO_FULL",
             "if (v && v[0] >= '1' && v[0] <= '8') return v[0] - '0';",
             "if (v && v[0] >= '1' && v[0] <= '8' && v[1] == '\\0') "
             "return v[0] - '0';",
             ["MIN_LOOSE_MISSING"]),
            ("LO1_TO_2", "v[0] >= '1'", "v[0] >= '2'",
             ["MIN_LO_NOT_1"]),
        ]
        for name, old, new, rules in mutants:
            with self.subTest(mutant=name):
                self.assertEqual(s.count(old), 1,
                                 f"{name}: 变异锚在解析切片应恰 1 处")
                _, errs = evaluate(s.replace(old, new, 1))
                self.assertTrue(errs, f"{name}: 变异体逃逸（空转）")
                joined = " ".join(errs)
                for rule in rules:
                    self.assertIn(rule, joined,
                                  f"{name}: 期望规则 {rule}，实得 {errs}")

    def test_07_strip_is_red_not_vacuous(self):
        # 剥离负例：删解析 lambda 后评估器必须判红（非空转/非恒真）。
        _, clean_errs = evaluate(slice_text())
        self.assertEqual(clean_errs, [])
        _, errs = evaluate("")
        self.assertTrue(errs)
        self.assertIn("MIN_BRANCH_MISSING", " ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
