#!/usr/bin/env python3
"""HERD_MUSA_TP2 缺省语义对抗合同（Wave X43，只锁当前现场语义）。

现场锚（2026-12-17 grep 复核，行号以 grep 为准）：
  解析点 features/grouped-moe/src/musa_tp2.hip:705-708，函数 tp2_enabled_by_env()：
      const char* v = std::getenv("HERD_MUSA_TP2");
      return v && v[0] == '1';
  判定形态：松散首字符 + 静默回落。仅看 v[0] 是否为 '1'，无 v[1]=='\\0' 尾校验，
  无 abort/具名 stderr，unset/"" 与一切首字符非 '1' 的值一律回落 false（退出码 0）。

本文件只锁：
  R1_PARSE_ANCHORS      解析切片原文锚（getenv 带引号精确全名、return 形态、无尾校验、
                        无 abort）、头声明/非 MUSA 桩、精确 getenv 计数基线（限被测文件）。
  R2_SEMANTIC_TABLE     编译截取真解析体子进程逐项实测 12 值语义表（env 值轴）：
                        unset->F, ""->F, "0"->F, "00"->F, "0x"->F, "1"->T, "10"->T,
                        "1abc"->T, "abc"->F, " 1"->F, "true"->F, "2"->F，逐项 rc=0 且 stderr 空。
  R3_ILLEGAL_BASELINE   非法值具名拒绝计数基线为零：解析切片 abort/FATAL 计数写死 0，
                        非法值由 R2 表逐项锁定回落 false（与 SYM_TP2 的 fail-closed 形成对照）。
  R4_CONSUMER_GATE      被测文件内唯一调用点 musa_tp2.hip:728
                        `if (!tp2_enabled_by_env()) return false;`（tp2_init_runtime 内）：
                        ON 才继续初始化 peer/mailbox，OFF 直接返回 false 不初始化（一句话锁定，不验执行）。
  R5_MUTANTS            >=3 变异体（内存副本、限解析切片）：翻缺省、改判定字符、加严尾校验（现场无尾校验，
                        变异引入 SYM_TP2 式严格形态）、改回落判定，并含剥离负例（删解析体只剩 return false）。
                        逐个断言规则 ID 与区分用例预测值；干净副本须全表零假阳。

不验真机、不主张收紧或翻默认：不把 SYM_TP2 的 strict fail-closed 移植到本开关。

合同分工（env 名精确不同，禁止混写；计数须用带引号全名防 TP2 子串误计 SYM_TP2）：
  - HERD_MUSA_SYM_TP2（对称 TP2 主开关，strict fail-closed）由
    features/grouped-moe/tests/musa_wave_cdm10b_sym_tp2_test.py 锁定（解析体在 musa_sym_tp2.hpp）。
  - HERD_MUSA_TP2_DENSE（解析点 seams.cpp，禁区文件，本合同不读透不断言）与
    HERD_MUSA_TP2_WIRE（解析点 musa_tp2.hip:730，在 tp2_enabled_by_env 门控之后）相邻但独立，
    本合同只在被测文件内计数精确名 HERD_MUSA_TP2，不锁二者语义。
  - 跨文件消费快照（禁区 seams.cpp 仅 grep 行号，不读上下文）：dense 门控 seams.cpp:1405 与
    moe 门控 seams.cpp:2159 均含 tp2_enabled_by_env() 条件项，属他人域在写范围，不在本计数基线内。
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
HIP = REPO / "features/grouped-moe/src/musa_tp2.hip"
HPP = REPO / "features/grouped-moe/src/musa_tp2.hpp"

QUOTED = '"HERD_MUSA_TP2"'
GETENV_EXACT = 'std::getenv("HERD_MUSA_TP2")'
RETURN_LINE = "return v && v[0] == '1';"
GATE_LINE = "if (!tp2_enabled_by_env()) return false;"
SIG = "bool tp2_enabled_by_env() noexcept {"

# (env 值, 期望)；None 表示 unset。判定形态注释：松散首字符（仅 v[0]=='1'），无尾校验，静默回落。
SEMANTICS = [
    (None, False),
    ("", False),
    ("0", False),
    ("00", False),
    ("0x", False),
    ("1", True),
    ("10", True),
    ("1abc", True),
    ("abc", False),
    (" 1", False),
    ("true", False),
    ("2", False),
]

HARNESS = r"""
#include <cstdlib>
#include <cstdio>
#include <cstring>
{parsed}
int main(int argc, char** argv) {{
    if (argc != 2) return 2;
    if (std::strcmp(argv[1], "__UNSET__") == 0) ::unsetenv("HERD_MUSA_TP2");
    else ::setenv("HERD_MUSA_TP2", argv[1], 1);
    std::printf("%d\n", tp2_enabled_by_env() ? 1 : 0);
    return 0;
}}
"""


def extract_parse_slice(hip_text: str) -> str:
    start = hip_text.index(SIG)
    depth = 0
    for i in range(start + len(SIG) - 1, len(hip_text)):
        ch = hip_text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return hip_text[start : i + 1]
    raise AssertionError("tp2_enabled_by_env 解析切片括号不平衡")


def compile_and_run(parsed: str, values) -> dict:
    """编译截取解析体 harness，逐值运行，返回 {value: (bool, rc, stderr)}。"""
    results = {}
    with tempfile.TemporaryDirectory() as td:
        src = pathlib.Path(td) / "harness.cpp"
        exe = pathlib.Path(td) / "harness"
        src.write_text(HARNESS.format(parsed=parsed))
        cp = subprocess.run(
            ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
             str(src), "-o", str(exe)],
            capture_output=True, text=True, timeout=60,
        )
        assert cp.returncode == 0, f"harness 编译失败:\n{cp.stdout}\n{cp.stderr}"
        env = {k: v for k, v in os.environ.items() if k != "HERD_MUSA_TP2"}
        for value in values:
            arg = "__UNSET__" if value is None else value
            r = subprocess.run([str(exe), arg], capture_output=True, text=True,
                               env=env, timeout=10)
            out = r.stdout.strip()
            results[value] = (out == "1", r.returncode, r.stderr)
    return results


class Tp2DefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hip = HIP.read_text(errors="ignore")
        cls.hpp = HPP.read_text(errors="ignore")
        cls.slice = extract_parse_slice(cls.hip)

    def test_r1_parse_anchors_and_counts(self):
        self.assertIn(GETENV_EXACT, self.slice, "R1_PARSE_ANCHORS: getenv 精确全名锚缺失")
        self.assertIn(RETURN_LINE, self.slice, "R1_PARSE_ANCHORS: 松散首字符 return 形态漂移")
        # 现场无 v[1] 尾校验、无 abort/具名拒绝（松散回落形态写死）
        self.assertNotIn("v[1]", self.slice)
        self.assertNotIn("abort", self.slice)
        self.assertNotIn("FATAL", self.slice)
        self.assertNotIn("strcmp", self.slice)
        # 精确计数基线（限被测文件，带引号全名防 SYM_TP2 子串误计）
        self.assertEqual(self.hip.count(QUOTED), 1, "R1: hip 精确 getenv 计数漂移")
        self.assertEqual(self.hip.count(GETENV_EXACT), 1)
        self.assertEqual(self.hpp.count(QUOTED), 0, "R1: hpp 不应含精确 getenv")
        self.assertEqual(self.hpp.count("bool tp2_enabled_by_env() noexcept;"), 1,
                         "R1: 头声明基线漂移")
        self.assertEqual(
            self.hpp.count("inline bool tp2_enabled_by_env() noexcept { return false; }"), 1,
            "R1: 非 MUSA 构建桩基线漂移")

    def test_r3_illegal_named_rejection_baseline_zero(self):
        # R3：非法值不具名拒绝、不 abort；回落语义由 R2 表锁定（计数基线 0 写死）。
        self.assertEqual(self.slice.count("abort"), 0, "R3_ILLEGAL_BASELINE: abort 基线非零")
        self.assertEqual(self.slice.count("FATAL"), 0, "R3_ILLEGAL_BASELINE: FATAL 基线非零")

    def test_r2_semantic_table_compiled_from_live_slice(self):
        got = compile_and_run(self.slice, [v for v, _ in SEMANTICS])
        for value, expected in SEMANTICS:
            with self.subTest(value=value):
                actual, rc, stderr = got[value]
                self.assertEqual(rc, 0, f"R2_SEMANTIC_TABLE value={value!r} rc={rc}")
                self.assertEqual(stderr, "", f"R2_SEMANTIC_TABLE value={value!r} stderr={stderr!r}")
                self.assertEqual(actual, expected,
                                 f"R2_SEMANTIC_TABLE value={value!r} 期望 {expected} 实测 {actual}")

    def test_r4_consumer_gate_in_file(self):
        # ON/OFF 路径一句话：musa_tp2.hip:728 tp2_init_runtime 内 OFF 直接 return false
        # 跳过初始化，ON 才往下初始化 peer/mailbox（不验执行）。
        self.assertEqual(self.hip.count(GATE_LINE), 1, "R4_CONSUMER_GATE: 门控形态/计数漂移")
        # 定义 1 + 调用 1 = 2（含签名行），写死防新增隐式消费点静默混入
        self.assertEqual(self.hip.count("tp2_enabled_by_env()"), 2,
                         "R4_CONSUMER_GATE: tp2_enabled_by_env() 出现计数漂移")


class Tp2DefaultMutantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        hip = HIP.read_text(errors="ignore")
        cls.slice = extract_parse_slice(hip)

    def _mutant(self, rule_id, old, new, probes):
        """变异限解析切片；断言每 probe 命中变异预测值（与基线期望不同即被杀）。"""
        self.assertIn(old, self.slice, f"{rule_id}: 原文锚缺失，变异空转")
        mutated = self.slice.replace(old, new, 1)
        self.assertNotEqual(mutated, self.slice, f"{rule_id}: 变异未发生")
        values = [v for v, _ in probes]
        got = compile_and_run(mutated, values)
        base = dict(SEMANTICS)
        for value, mutant_expected in probes:
            with self.subTest(rule=rule_id, value=value):
                actual, rc, _stderr = got[value]
                self.assertEqual(rc, 0, f"{rule_id} value={value!r} rc={rc}")
                self.assertEqual(actual, mutant_expected,
                                 f"{rule_id} value={value!r} 变异预测 {mutant_expected} 实测 {actual}")
                self.assertNotEqual(actual, base[value],
                                    f"{rule_id} value={value!r} 未区分基线，变异逃逸")

    def test_m1_flip_default_unset(self):
        self._mutant("R_TP2_DEFAULT_FLIP", RETURN_LINE,
                     "return !v || v[0] == '1';", [(None, True)])

    def test_m2_change_decision_char(self):
        self._mutant("R_TP2_CHAR_FLIP", "v[0] == '1'", "v[0] == '0'",
                     [("1", False), ("0", True)])

    def test_m3_add_strict_tail(self):
        self._mutant("R_TP2_STRICT_TAIL", RETURN_LINE,
                     "return v && v[0] == '1' && v[1] == '\\0';",
                     [("10", False), ("1abc", False)])

    def test_m4_change_fallback_predicate(self):
        self._mutant("R_TP2_FALLBACK", "v[0] == '1'", "v[0] != '0'",
                     [("abc", True), ("2", True), ("true", True), ("", True)])

    def test_stripped_parse_point_nonvacuous(self):
        mutated = "bool tp2_enabled_by_env() noexcept { return false; }"
        self.assertNotEqual(mutated, self.slice)
        got = compile_and_run(mutated, ["1", "10"])
        self.assertEqual(got["1"][:2], (False, 0), "R_TP2_STRIPPED_NONVACUOUS: '1' 应红（基线 True）")
        self.assertEqual(got["10"][:2], (False, 0), "R_TP2_STRIPPED_NONVACUOUS: '10' 应红（基线 True）")


if __name__ == "__main__":
    unittest.main()
