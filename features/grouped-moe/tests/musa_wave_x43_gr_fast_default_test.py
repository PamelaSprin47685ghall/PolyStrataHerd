#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗合同：`HERD_MUSA_GR_FAST` 三站点缺省回落 1 语义静态锁定。

被测对象（只读）：``features/grouped-moe/src/imma_repack.hip`` 中
``std::getenv("HERD_MUSA_GR_FAST")`` 的恰 3 处解析点（现场基线 3，见
``test_01``；``_MIN_ROWS`` 是独立 env，不计入）：

- 站点 S1（约 :16973）：``imma_gr_fused_norm_down_and_up_gate_mean`` 内
  ``static const int gr_fast_mode`` lambda；
- 站点 S2（约 :18658）：``imma_gr_r16_single_launch_norm_down_and_up_gate_mean``
  内同名 ``gr_fast_mode`` lambda；
- 站点 S3（约 :19509）：``imma_gr_r8_imma_norm_down_and_up_gate_mean`` 入口的
  门控否定式 ``if (fast_v && (fast_v[0]=='0' || fast_v[0]=='2' ||
  fast_v[0]=='3')) return false;``——该入口无 ``gr_fast_mode`` 变量，
  语义为「首字符命中 0/2/3 时拒绝走本 fast 入口，其余一切值放行」，
  与前两站点的 ``gr_fast_mode==1`` 放行等价。本测试按 S3 入口的真实判定
  逐值求值，不套用前两站点的 return 表达式。

当前锁定语义（三站点逐值一致，见 ``EXPECT`` 语义表）：首字符松散判定
（只看 ``v[0]``，``"3abc"->3``、``"10"->回落1``、``" 2"->回落1``）且其余
一切值（含未设、空串、``"1"``、``"4"``、``"true"``）静默回落 1，无
``std::abort()``、无具名非法拒绝。首字符松散判定与静默回落 1 是否应收紧
为整串严格比较 / fail-closed，待产品裁决，本测试只锁当前数值语义，
不主张改 fail-closed，不在本域改源码。

边界：静态合同只锁当前数值语义、三站点一致性与计数基线；不声称已验
真机。与相邻独立开关 ``HERD_MUSA_GR_FAST_MIN_ROWS``（数值解析，另有
合同域）、``HERD_MUSA_GR_FUSE_FINISH``、``HERD_MUSA_GR_INPLACE_R``
无关，不得混写；本文件不读 ``seams.cpp``（他域编辑中），消费点核查
仅限只读 ``imma_repack.hip`` 本文件。

前置去重结论（2026-12-17 现场检索 ``features/grouped-moe/tests/`` 精确
env 名 ``HERD_MUSA_GR_FAST``，子串命中逐行核对）：既有引用均为下游
harness 间接置位或派发形态断言，未同时锁定三站点缺省回落 1 语义表
与首字符边界，更无「翻转任一站点缺省」的变异体，故不算已锁，本域
新建：

- ``musa_wave_cdm9g_gr_fuse_finish_test.py:1686,1691,1696,1734,1740``
  以 ``"2"/"3"`` 置位测 DO_MOE/UPDATE_R 派发形态，不锁定缺省；
- ``musa_wave_x3_inplace_r_and_route_test.py:1252,1257,1262,1279,1295,1300``
  同上测派发形态；全 tests 目录无 ``3abc`` 用例（现场 grep 为空）；
- ``musa_wave_x39_gr_r8_imma_test.py:79,2866-2868`` 仅以 ``"0"/"2"/"3"``
  置位测 S3 入口放行/拒绝，不锁定未设回落；
- ``musa_wave_x22c_gr_r16_single_launch_test.py:509,512,1486`` 仅断言
  ``gr_fast_mode == 1`` 门控形态，lambda 被stub 为常量 1，不测解析；
- ``musa_wave_x10a_gr_64cta_finishup_test.py:1830``、
  ``musa_wave_x8c_gr_singlepass_seqs4_192_test.py:1493``、
  ``musa_wave_n10_o20_gr_r2_exact_test.py:622`` 仅 harness 置位。
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe" / "src" / "imma_repack.hip"
ENV_EXACT = 'std::getenv("HERD_MUSA_GR_FAST")'

TEXT = HIP.read_text(encoding="utf-8", errors="strict")
OFFS = [m.start() for m in re.finditer(re.escape(ENV_EXACT), TEXT)]

F1 = "bool imma_gr_fused_norm_down_and_up_gate_mean("
F2 = "bool imma_gr_r16_single_launch_norm_down_and_up_gate_mean("
F3 = "bool imma_gr_r8_imma_norm_down_and_up_gate_mean("
P_F1 = TEXT.find(F1)
P_F2 = TEXT.find(F2)
P_F3 = TEXT.find(F3)
P_DECL2 = TEXT.find(F2, P_F3)  # F2 的第二处为前向声明，须在 F3 之后

# (env 值, 规则名后缀, 期望语义值)；None 表示未设。语义值即放行当量：
# 前两站点为 gr_fast_mode；S3 为「拒绝(fast_v 首字符)时该字符值、放行时 1」。
CASES = [
    (None, "UNSET", 1),
    ("", "EMPTY", 1),
    ("0", "0", 0),
    ("1", "ONE", 1),
    ("2", "2", 2),
    ("3", "3", 3),
    ("4", "FOUR", 1),
    ("10", "TEN", 1),
    ("3abc", "3ABC", 3),
    ("true", "TRUE", 1),
    (" 2", "SPACE2", 1),
]


def _lambda_slice(off):
    start = TEXT.rfind("static const int gr_fast_mode", 0, off)
    end = TEXT.find("}();", off) + len("}();")
    return TEXT[start:end]


def _gate_slice(off):
    start = TEXT.rfind("const char* fast_v", 0, off)
    end = TEXT.find("return false;", off) + len("return false;")
    return TEXT[start:end]


def slices():
    """三站点解析切片（现场原文）。S3 为门控否定式，无 gr_fast_mode。"""
    assert len(OFFS) == 3, f"getenv 基线应为 3，现场 {len(OFFS)}"
    return [_lambda_slice(OFFS[0]), _lambda_slice(OFFS[1]), _gate_slice(OFFS[2])]


def _eval_lambda(s, tag):
    """按切片字面分支求值（首字符/整串/全串变体分别建模），返回 (值表, 错误规则)。"""
    errs = []
    if s.count(ENV_EXACT) != 1:
        errs.append(f"{tag}_GETENV_COUNT")
    branchmap, modes = {}, {}
    for ch, ret in (("0", 0), ("2", 2), ("3", 3)):
        loose = re.search(
            r"if\s*\(\s*v\s*&&\s*v\[0\]\s*==\s*'" + ch + r"'\s*\)\s*return\s+"
            + str(ret) + r"\s*;", s)
        strict = re.search(
            r'if\s*\(\s*v\s*&&\s*std::strcmp\(\s*v\s*,\s*"' + ch
            + r'"\s*\)\s*==\s*0\s*\)\s*return\s+' + str(ret) + r"\s*;", s)
        full = re.search(
            r"if\s*\(\s*v\s*&&\s*v\[0\]\s*==\s*'" + ch
            + r"'\s*&&\s*v\[1\]\s*==\s*'\\0'\s*\)\s*return\s+" + str(ret)
            + r"\s*;", s)
        if loose:
            branchmap[ch], modes[ch] = ret, "loose"
        elif strict:
            branchmap[ch], modes[ch] = ret, "strict"
        elif full:
            branchmap[ch], modes[ch] = ret, "full"
        if modes.get(ch) != "loose":
            errs.append(f"{tag}_BRANCH_{ch}_LOOSE_MISSING")
    if not branchmap:
        errs.append(f"{tag}_PARSE_EMPTY")
    rets = re.findall(r"return\s+(\d+)\s*;", s)
    fallback = int(rets[-1]) if rets else None
    if fallback is None:
        errs.append(f"{tag}_FALLBACK_MISSING")
    elif fallback != 1:
        errs.append(f"{tag}_FALLBACK_NOT_1")
    fb = fallback if fallback is not None else 1
    mode = modes.get("3", "loose")

    def value(env):
        if env is None or env == "":
            return fb
        if mode in ("strict", "full"):
            return branchmap[env] if env in branchmap else fb
        return branchmap.get(env[0], fb)

    values = {}
    for env, name, want in CASES:
        got = value(env)
        values[env] = got
        if got != want:
            errs.append(f"{tag}_SEM_{name}")
    return values, errs


def _eval_gate(s):
    """按 S3 入口真实判定求值：门控命中首字符时拒绝走本入口(值=该字符)，
    其余放行(值=1)；整串/全串变体与 return true 反转分别判红。"""
    tag, errs = "S3", []
    if s.count(ENV_EXACT) != 1:
        errs.append(f"{tag}_GETENV_COUNT")
    m = re.search(
        r"if\s*\(\s*fast_v\s*&&\s*\((.*?)\)\s*\)\s*return\s+(false|true)\s*;",
        s, re.S)
    if not m:
        errs.append(f"{tag}_GATE_MISSING")
        return {env: 1 for env, _, _ in CASES}, errs
    inner, ret = m.group(1), m.group(2)
    loose = re.findall(r"fast_v\[0\]\s*==\s*'(.?)'", inner)
    strict = re.findall(r'std::strcmp\(\s*fast_v\s*,\s*"(.?)"\s*\)', inner)
    full = bool(re.findall(r"fast_v\[1\]\s*==\s*'\\0'", inner))
    if strict:
        gate_set, mode = set(strict), "strict"
        errs.append(f"{tag}_GATE_LOOSE_MISSING")
    elif loose:
        gate_set = set(loose)
        mode = "full" if full else "loose"
        if gate_set != {"0", "2", "3"}:
            errs.append(f"{tag}_GATE_SET")
    else:
        gate_set, mode = set(), "loose"
        errs.append(f"{tag}_GATE_LOOSE_MISSING")
    if ret != "false":
        errs.append(f"{tag}_GATE_RET_FALSE_MISSING")

    def gated(env):
        if env is None or env == "":
            return False
        if mode in ("strict", "full"):
            return env in gate_set
        return env[0] in gate_set

    def value(env):
        if gated(env):
            return int(env[0]) if mode == "loose" else int(env)
        return 1

    values = {}
    for env, name, want in CASES:
        if ret == "true" and gated(env):
            got = 9  # 门控反转：命中时提前退出入口，放行当量不成立
        else:
            got = value(env)
        values[env] = got
        if got != want:
            errs.append(f"{tag}_SEM_{name}")
    return values, errs


def evaluate(s, idx):
    if idx in (0, 1):
        return _eval_lambda(s, f"S{idx + 1}")
    return _eval_gate(s)


class GrFastDefaultTest(unittest.TestCase):
    def test_01_total_getenv_count_baseline3(self):
        # 基线 3 写死于注释：现场 grep 精确 env 字符串的 getenv 总次数。
        # _MIN_ROWS 串含 HERD_MUSA_GR_FAST 前缀但闭引号不同，不计入。
        self.assertEqual(TEXT.count(ENV_EXACT), 3)
        self.assertEqual(len(OFFS), 3)

    def test_02_sites_ordered_inside_three_entries(self):
        self.assertTrue(0 <= P_F1 < OFFS[0] < P_F2 < OFFS[1] < P_F3 < OFFS[2] < P_DECL2,
                        f"三入口/三站点次序错乱: {P_F1},{OFFS},{P_F2},{P_F3},{P_DECL2}")
        # 除三解析点外无裸 getenv 直读：总数基线 3 + 逐点落位即证明。
        region1 = TEXT[OFFS[0]:P_F2]
        region2 = TEXT[OFFS[1]:P_F3]
        region3 = TEXT[OFFS[2]:P_DECL2]
        for region in (region1, region2, region3):
            self.assertEqual(region.count(ENV_EXACT), 1)

    def test_03_site1_lambda_anchor_verbatim(self):
        s = slices()[0]
        self.assertEqual(s.count(ENV_EXACT), 1)
        for line in ("if (v && v[0] == '0') return 0;",
                     "if (v && v[0] == '2') return 2;",
                     "if (v && v[0] == '3') return 3;"):
            self.assertEqual(s.count(line), 1, line)
        self.assertIn(
            "return 1; // Wave CDM-6A/6B: DEFAULT-ON "
            "(+21.53 tok/s, 12/12 0-ULP exact)", s)

    def test_04_site2_lambda_anchor_verbatim(self):
        s = slices()[1]
        self.assertEqual(s.count(ENV_EXACT), 1)
        for line in ("if (v && v[0] == '0') return 0;",
                     "if (v && v[0] == '2') return 2;",
                     "if (v && v[0] == '3') return 3;"):
            self.assertEqual(s.count(line), 1, line)
        self.assertIn("return 1;", s)
        # 现场形态：S2 回落行无 CDM-6A 注释（与 S1 的注释差异如实锁定）。
        self.assertNotIn("DEFAULT-ON", s)

    def test_05_site3_gate_anchor_verbatim(self):
        s = slices()[2]
        self.assertEqual(s.count(ENV_EXACT), 1)
        self.assertEqual(s.count(
            "if (fast_v && (fast_v[0] == '0' || fast_v[0] == '2' "
            "|| fast_v[0] == '3')) return false;"), 1)
        self.assertIn('const char* fast_v = std::getenv("HERD_MUSA_GR_FAST");', s)
        self.assertNotIn("gr_fast_mode", s)

    def test_06_no_abort_in_any_slice(self):
        # 与相邻 fail-closed 开关（FUSE_FINISH/INPLACE_R 同文件均有 abort）
        # 形成对照：GR_FAST 三站点当前一律静默，计数基线各 0。
        for idx, s in enumerate(slices()):
            with self.subTest(site=idx + 1):
                self.assertEqual(s.count("std::abort()"), 0)
                self.assertEqual(s.count("FATAL"), 0)
                self.assertEqual(s.count("HERD_MUSA_GR_FAST"), 1)

    def test_07_semantics_table_all_sites_agree(self):
        # 逐站点按各自真实形态求值，逐项断言语义表且三站点结果相同。
        # 首字符松散判定与静默回落 1 为当前锁定语义，待产品裁决是否收紧。
        all_values = []
        for idx, s in enumerate(slices()):
            with self.subTest(site=idx + 1):
                values, errs = evaluate(s, idx)
                self.assertEqual(errs, [],
                                 f"S{idx + 1} 评估错误: {errs}")
                for env, name, want in CASES:
                    self.assertEqual(values[env], want,
                                     f"S{idx + 1} env={env!r} 期望 {want}")
                all_values.append(values)
        self.assertEqual(all_values[0], all_values[1])
        self.assertEqual(all_values[1], all_values[2])

    def test_08_consumers_select_fast_paths(self):
        # S1 消费：use_fast_down/up 以 gr_fast_mode 选变体（现场原文）。
        region1 = TEXT[OFFS[0]:P_F2]
        self.assertIn("(gr_fast_mode == 1 || gr_fast_mode == 3)", region1)
        self.assertIn("(gr_fast_mode == 1 || gr_fast_mode == 2)", region1)
        # S2 消费：仅 gr_fast_mode==1 且 !gr_fuse_finish 时走单发射路径。
        region2 = TEXT[OFFS[1]:P_F3]
        self.assertIn("gr_fast_mode != 1", region2)
        # S3 消费：门控在 part_b 计算之前拒绝，函数区域内无 gr_fast_mode。
        region3 = TEXT[OFFS[2]:P_DECL2]
        self.assertNotIn("gr_fast_mode", region3)
        gate_pos = TEXT.find("return false;", OFFS[2])
        partb_pos = TEXT.find("const size_t part_b", OFFS[2])
        self.assertTrue(0 < gate_pos < partb_pos)

    def test_09_mutants_killed(self):
        sl = slices()
        gate_line = ("if (fast_v && (fast_v[0] == '0' || fast_v[0] == '2' "
                     "|| fast_v[0] == '3')) return false;")
        strict_block = ('if (v && std::strcmp(v, "0") == 0) return 0;\n'
                        '        if (v && std::strcmp(v, "2") == 0) return 2;\n'
                        '        if (v && std::strcmp(v, "3") == 0) return 3;')
        loose_block = ("if (v && v[0] == '0') return 0;\n"
                       "        if (v && v[0] == '2') return 2;\n"
                       "        if (v && v[0] == '3') return 3;")
        mutants = [
            # 翻转任一站点缺省回落 1 -> 0（S1/S2 各一核心）
            ("FB_S1", 0,
             "return 1; // Wave CDM-6A/6B: DEFAULT-ON "
             "(+21.53 tok/s, 12/12 0-ULP exact)",
             "return 0; // Wave CDM-6A/6B: DEFAULT-ON "
             "(+21.53 tok/s, 12/12 0-ULP exact)",
             ["S1_FALLBACK_NOT_1", "S1_SEM_UNSET", "S1_SEM_FOUR"]),
            ("FB_S2", 1, "        return 1;\n    }();",
             "        return 0;\n    }();",
             ["S2_FALLBACK_NOT_1", "S2_SEM_UNSET"]),
            # S3 缺省等价翻转：门控 return false -> true（放行/拒绝反转）
            ("FB_S3", 2, gate_line, gate_line.replace("return false;",
                                                      "return true;"),
             ["S3_GATE_RET_FALSE_MISSING", "S3_SEM_0"]),
            # 改分支映射 '2'：删 S1 的 '2' 支
            ("BR2_S1", 0, "        if (v && v[0] == '2') return 2;\n", "",
             ["S1_BRANCH_2_LOOSE_MISSING", "S1_SEM_2"]),
            # 首字符改整串严格比较：S2 三支与 S3 门控（"3abc" 语义须判红）
            ("STRICT_S2", 1, loose_block, strict_block,
             ["S2_BRANCH_3_LOOSE_MISSING", "S2_SEM_3ABC"]),
            ("STRICT_S3", 2, gate_line,
             'if (fast_v && (std::strcmp(fast_v, "0") == 0 '
             '|| std::strcmp(fast_v, "2") == 0 '
             '|| std::strcmp(fast_v, "3") == 0)) return false;',
             ["S3_GATE_LOOSE_MISSING", "S3_SEM_3ABC"]),
        ]
        for name, idx, old, new, rules in mutants:
            with self.subTest(mutant=name):
                s = sl[idx]
                self.assertEqual(s.count(old), 1,
                                 f"{name}: 变异锚在 S{idx + 1} 切片应恰 1 处")
                mutated = s.replace(old, new, 1)
                _, errs = evaluate(mutated, idx)
                self.assertTrue(errs, f"{name}: 变异体逃逸（空转）")
                joined = " ".join(errs)
                for rule in rules:
                    self.assertIn(rule, joined,
                                  f"{name}: 期望规则 {rule}，实得 {errs}")

    def test_10_strip_each_site_is_red_not_vacuous(self):
        # 剥离负例：删任一站点解析后评估器必须判红（非空转/非恒真）。
        expect_parse = ["S1_PARSE_EMPTY", "S2_PARSE_EMPTY", "S3_GATE_MISSING"]
        for idx, s in enumerate(slices()):
            with self.subTest(strip_site=idx + 1):
                # 对照：未剥离切片评估无错（排除恒红假阳）
                _, clean_errs = evaluate(s, idx)
                self.assertEqual(clean_errs, [])
                _, errs = evaluate("", idx)
                self.assertTrue(errs)
                self.assertIn(expect_parse[idx], " ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
