#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_MOE_DOWN_COMBINE 解析缺省/枚举映射静态合同（编译截取真解析体）。

被测对象（features/grouped-moe/src/seams.cpp，带引号精确全名 grep 现场复核，行号漂移不写死）：
  唯一解析站点在 ``musa_down_combine_enabled(bool allow_defer)`` 内的
  ``static const int mode`` 懒初始化 lambda：
    - ``std::getenv("HERD_MUSA_MOE_DOWN_COMBINE")``（全文件恰 1 处）；
    - unset / 空串 / "auto" -> mode=-1（auto/boundary：``!allow_defer``）；
    - "1" -> mode=1（强制融合）；"0" -> mode=0（强制关）；
    - 其余一切值 -> 具名 fprintf(stderr) 后 ``std::abort()``（fail-closed，无回落）。
  解析结果唯一消费识别：moe_card 内 ``can_down_combine`` 门控调用
  ``musa_down_combine_enabled(g_allow_defer_moe_combine)``，且 zerosync 硬限
  ``rows==1||rows==2`` 同段锁定（门控不得放宽，与 AGENTS.md O-05 一致）。

CCT 策略（等价边界如实声明）：解析体内嵌无外部状态（仅 getenv/strcmp/fprintf/abort 与
返回值表达式），故整函数按签名平衡大括号逐字截取、原样编译进宿主 harness，
以 (env 值 × allow_defer) 二维坐标逐项实测 ``enabled`` 布尔输出与 abort 信号/stderr。
截取体与原体逐字相同（无谓词重写、无模型复刻）；静态结构断言另锁原文锚、计数基线与消费行，
确保截取不失真。``static const int mode`` 每子进程只解析一次（符合生产语义），
故每行语义一律独立子进程。

与既有合同的分工（盘点来源：features/grouped-moe/tests/ 带引号全名 + 函数名检索）：
  - ``musa_wave_m2_o05_down_combine_test.py``：owner/handoff 行为合同（combine 归属、
    pending/already-done 生命周期）；其 WINDOW harness 含真解析体但无缺省翻转变异体。
    注：本轮复跑该测试 RED，系 harness stub 漂移（缺 ``musa_df2_g0_is_tap_layer`` /
    ``split_parity_active`` 声明），非解析逻辑红，本测试不依赖它。
  - ``musa_wave_o20r2_adversarial_test.py`` ``TestDownCombineStrictness``：Python 逻辑
    复刻 oracle + ``has_named_refusal`` 结构检查；不编译真解析体、无内存变异体。
  - ``musa_wave_o5_zerosync_down_combine_test.py``：zerosync 核算术（packed U4 投影对照）。
  - 邻居独立合同：``HERD_MUSA_MOE_DOWN_PREQUANT`` / ``HERD_MUSA_MOE_DOWN_MODE`` 已另锁，
    本测试仅以带引号精确全名单行计数证明本 env 独立（恰 1 处 getenv），不碰其语义。

范围声明：只锁当前解析语义、非法值处理与计数/消费基线；不验真机执行、不验精度、
不主张收紧或翻转缺省（auto 的 boundary 归属仅作现状注记，是否改默认归属属产品决策，
不在本测试权限内）。变异体仅在截取切片内首处替换，禁止全文 replace。
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
SEAMS = REPO / "features/grouped-moe/src/seams.cpp"
ENV = "HERD_MUSA_MOE_DOWN_COMBINE"
FN_SIG = "static bool musa_down_combine_enabled(bool allow_defer) noexcept"

HARNESS_TAIL = r'''
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
@FN@
int main(int argc, char** argv) {
    if (argc != 2 || (argv[1][0] != '0' && argv[1][0] != '1') || argv[1][1] != '\0') return 2;
    std::cout << (musa_down_combine_enabled(argv[1][0] == '1') ? 1 : 0) << "\n";
    return 0;
}
'''


def extract_function(src: str, sig: str) -> str:
    """按签名定位、平衡大括号截取完整函数定义（跳过字符串/字符字面量内的括号）。"""
    start = src.index(sig)
    brace = src.index("{", start)
    depth, i, n = 0, brace, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
        i += 1
    raise AssertionError(f"unbalanced braces in {sig!r}")


def build_exe(work: pathlib.Path, fn_text: str, name: str) -> subprocess.CompletedProcess:
    exe = work / name
    src_path = work / f"{name}.cpp"
    src_path.write_text(HARNESS_TAIL.replace("@FN@", fn_text))
    return subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-Wall", "-Wextra",
         str(src_path), "-o", str(exe)],
        capture_output=True, text=True, timeout=60)


def run_exe(exe: pathlib.Path, env_value, allow_defer: bool) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop(ENV, None)
    if env_value is not None:
        env[ENV] = env_value
    return subprocess.run([str(exe), "1" if allow_defer else "0"],
                          env=env, capture_output=True, text=True, timeout=10)


class TestDownCombineParseContract(unittest.TestCase):
    """CCT 语义表：env 值 × allow_defer -> enabled（真解析体子进程实测）。

    枚举映射逐值锁定：unset/"" -> -1(auto)，"auto" -> -1，"1" -> 1，"0" -> 0，
    其余一律具名 abort。auto 语义：enabled = !allow_defer；
    强制 1：恒 True；强制 0：恒 False。
    """

    # (env 值, allow_defer, 期望 enabled) —— 合法枚举全组合
    LEGAL = [
        (None, False, True), (None, True, False),      # unset -> auto
        ("", False, True), ("", True, False),          # 空串 -> auto
        ("auto", False, True), ("auto", True, False),  # "auto" -> auto
        ("1", False, True), ("1", True, True),         # 强制开
        ("0", False, False), ("0", True, False),       # 强制关
    ]
    # 非法值：具名 abort（信号 SIGABRT=-6，stderr 含变量名+原值+期望枚举）
    ILLEGAL = ["00", "0x", "10", "1abc", "abc", " 1", "true", "2", "AUTO", "1 ", "auto1", "-1"]

    @classmethod
    def setUpClass(cls):
        cls.src = SEAMS.read_text()
        cls.fn = extract_function(cls.src, FN_SIG)
        cls._tmp = tempfile.TemporaryDirectory()
        cls.work = pathlib.Path(cls._tmp.name)
        build = build_exe(cls.work, cls.fn, "combine_x43")
        assert build.returncode == 0, f"baseline slice must compile:\n{build.stderr}"
        cls.exe = cls.work / "combine_x43"

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_legal_enum_table_both_flags(self):
        for value, allow, expected in self.LEGAL:
            with self.subTest(value=value, allow_defer=allow):
                run = run_exe(self.exe, value, allow)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stdout.strip(), "1" if expected else "0")

    def test_illegal_values_named_abort_both_flags(self):
        """X43_R3：非法值以具名 fprintf+abort 收口，禁静默回落（现行基线）。"""
        for value in self.ILLEGAL:
            for allow in (False, True):
                with self.subTest(value=value, allow_defer=allow):
                    run = run_exe(self.exe, value, allow)
                    self.assertEqual(run.returncode, -6, (run.returncode, run.stdout, run.stderr))
                    self.assertIn(f"[herd-musa] invalid {ENV}='{value}'", run.stderr)
                    self.assertIn("(expected auto|1|0); refusing to guess", run.stderr)
                    self.assertEqual(run.stdout.strip(), "")

    def test_static_anchors_and_counts(self):
        """逐站点原文锚 + 精确计数基线（带引号全名，防子串误计与隐式新增消费点）。"""
        src, fn = self.src, self.fn
        # 解析点唯一：带引号全名全文恰 1 行 getenv；fprintf 文本另含 1 次（非 getenv）。
        self.assertEqual(src.count(f'"{ENV}"'), 1)
        self.assertEqual(src.count(f'std::getenv("{ENV}")'), 1)
        # 函数定义 1 + moe_card 调用 1 = 全文恰 2 次函数名（注释内签名引用计入基线，如漂移须复核）。
        self.assertEqual(src.count("musa_down_combine_enabled"), 2)
        # 枚举映射逐字锚（切片内）
        for anchor in (
            'if (!v || !*v || std::strcmp(v, "auto") == 0) return -1;',
            'if (std::strcmp(v, "1") == 0) return 1;',
            'if (std::strcmp(v, "0") == 0) return 0;',
            f"[herd-musa] invalid {ENV}='%s' ",
            '"(expected auto|1|0); refusing to guess\\n"',
            "std::abort();",
            "return mode < 0 ? !allow_defer : mode != 0;",
        ):
            self.assertIn(anchor, fn)
        # fprintf/abort 顺序：打印在 abort 之前，且 abort 在切片内恰 1 次
        self.assertLess(fn.index("std::fprintf(stderr,"), fn.index("std::abort();"))
        self.assertEqual(fn.count("std::abort();"), 1)
        # 消费门控逐字锁定：can_down_combine 调用点 + zerosync rows 硬限同段
        gate = re.search(r"const bool can_down_combine =\s*\n?\s*([^\n;]+)", src)
        self.assertIsNotNone(gate, "can_down_combine gate not found")
        self.assertIn("musa_down_combine_enabled(g_allow_defer_moe_combine)", gate.group(1))
        self.assertIn("(rows == 1 || rows == 2)", src, "zerosync rows hard limit lost")
        # can_down_combine 全文计数基线（定义1 + dc_desc 条件2 + decode 实参2 = 5，漂移即复核）
        self.assertEqual(src.count("can_down_combine"), 5)

    def _mutant(self, name, needle, replacement):
        """切片内首处替换造变异体；替换必须真发生，编译后交由调用方断言行为翻转。"""
        self.assertEqual(self.fn.count(needle), 1, f"mutant anchor {needle!r} must be unique in slice")
        return self.fn.replace(needle, replacement, 1)

    def test_mutants_killed(self):
        """变异体（仅切片内首处替换）：翻转缺省 / 翻转 "1" 映射 / 删 abort / 剥离 getenv。"""
        cases = [
            # X43_R1：缺省映射翻转（auto -1 -> 强制开 1），以 unset+allow_defer=True 区分
            ("X43_R1_DEFAULT_FLIP", 'std::strcmp(v, "auto") == 0) return -1;',
             'std::strcmp(v, "auto") == 0) return 1;', (None, True, False)),
            # X43_R2："1" 映射翻转（1 -> 0），以 "1"+allow_defer=True 区分（基线 True，变异必 False）
            ("X43_R2_FORCE1_FLIP", 'if (std::strcmp(v, "1") == 0) return 1;',
             'if (std::strcmp(v, "1") == 0) return 0;', ("1", True, True)),
            # X43_R3：删 abort 改回落 0，非法值 "2" 应由 abort 变正常返回
            ("X43_R3_ABORT_DELETED", "std::abort();", "return 0;", ("2", False, None)),
        ]
        for rule, needle, repl, probe in cases:
            with self.subTest(rule=rule):
                fn = self._mutant(rule, needle, repl)
                build = build_exe(self.work, fn, rule.lower())
                self.assertEqual(build.returncode, 0, f"{rule} mutant must compile:\n{build.stderr}")
                exe = self.work / rule.lower()
                value, allow, baseline = probe
                run = run_exe(exe, value, allow)
                if baseline is None:  # R3：基线为 abort(-6)，变异后必须不再 abort
                    self.assertNotEqual(run.returncode, -6, f"{rule} survived: illegal value still aborts")
                    self.assertEqual(run.returncode, 0, run.stderr)
                else:
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertNotEqual(run.stdout.strip(), "1" if baseline else "0",
                                        f"{rule} survived: probe {probe!r} unchanged")

        # X43_R4 剥离负例：删 getenv 行后编译必红（v 未声明），非空转
        with self.subTest(rule="X43_R4_GETENV_STRIPPED"):
            fn = self._mutant("X43_R4", 'const char* v = std::getenv("HERD_MUSA_MOE_DOWN_COMBINE");', "")
            build = build_exe(self.work, fn, "x43_r4")
            self.assertNotEqual(build.returncode, 0, "stripped-getenv slice unexpectedly compiles")


if __name__ == "__main__":
    unittest.main()
