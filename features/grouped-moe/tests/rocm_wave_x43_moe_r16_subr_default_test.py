#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗性静态合同测试: `HERD_ROCM_MOE_R16_SUBR` 双分支解析语义锁定。

被测对象 (只读, 本测试绝不修改):
  `features/grouped-moe/src/imma_u4_experts.hip` 的解析函数
  `imma_rocm_moe_r16_subr()` (现场第 14454 行签名), 单函数内 `#if` 分段:
  - HIP 分支 (14456 `#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)`):
    unset/"" -> 4; "4" -> 4; "2" -> 2 (均整串严格比较, 含 `v[1] == '\\0'`);
    其余值具名 fprintf 到 stderr 后 `std::abort()` (fail-closed)。
  - 非 HIP 分支 (14463 `#else` / 14464 `return 2;`): 完全不读 env, 恒返 2。

现场复核与任务盘点的差异 (以现场为准, 禁止臆造):
  - HIP 判别宏不是盘点猜测的 `__HIP__`, 而是
    `STRATA_USE_HIP || __HIP_PLATFORM_AMD__` (14456)。HIP 编译子进程以
    `-DSTRATA_USE_HIP=1` 定义现场 HIP 宏复现该分支; 非 HIP 子进程不定义任何 HIP 宏。
  - getenv 精确表达式全文件仅 1 处 (14457, 在 HIP 分支内), 非多站点同值问题;
    env 名总出现 2 次 (+14461 fprintf 格式串)。
  - 源码注释 14453 已自述 "(2 or 4; default 4 on HIP, 2 on non-HIP)"。

本测试只锁当前双分支语义 (HIP 默认 4 + 非 HIP 恒 2)、非法值处理与计数基线:
  - 非 HIP 恒 2 是当前锁定语义: 该分支不读 env、忽略一切取值, 与 HIP 分支的
    "可被 env 选 2|4" 形成文案/行为差异。此差异如实锁定, 不主张统一两分支,
    也不主张翻转任一缺省; 是否统一待产品裁决。
  - HIP 非法值 ("3"/"0"/"abc"/"01"/" 2") 一律具名拒绝 + abort, 不得静默回落缺省。

明确不声称:
  - 不验真机性能/精度, 不连远端。
  - 与相邻独立开关 `HERD_MUSA_MOE_R16_SUBR4` (MUSA 侧布尔, 14235 行起)、
    `HERD_MUSA_MOE_R16_SUBR4_DN1P` (14250 行起)、
    `HERD_ROCM_MOE_R16_PER32_H` (HIP R16 PerGroup32 H, 14479 行起) 无关,
    不得混写; 所有同形锚一律限定在 `imma_rocm_moe_r16_subr` 解析函数切片内,
    禁止全文 replace (会误杀相邻兄弟开关的 getenv/abort 形态)。

CCT 方法 (结论先行, 坐标即用例):
  轴 A 分支: {HIP (STRATA_USE_HIP), 非 HIP}。
  轴 B 输入: {unset, "", "2", "4", 非法子类: "3"(合法数字外)、"0"、"abc"(字母)、
              "01"(多字符前缀匹配陷阱)、" 2"(前导空格)}。
  轴 C 期望: {ok+数值, abort 信号 + 具名 stderr}。
  需求子集映射: R1 解析存在/原文锚; R2 计数基线与兄弟隔离;
    R3 HIP 合法语义 {unset," ","2","4"}; R4 HIP 非法 fail-closed;
    R5 非 HIP 恒 2 {任意输入}; R6 消费点 subR 门控; R7 变异体。
  关键交互: HIP×非法 (错误输入不得回落缺省)、非 HIP×任意输入 (env 被忽略)、
    "01"×整串比较 (不得按首字符松散匹配 "0"/"1")。同一需求子集在不同坐标下
    期望不同, 禁止只按需求名去重。

语义评估方式 (写明):
  编译截取真解析体: 把现场解析函数切片原文 (签名行至匹配闭合行) 拼进最小 harness,
  用宿主机 C++ 编译器分别以定义/不定义 `STRATA_USE_HIP` 编成两个子进程二进制,
  逐用例以进程环境 unset/set 该 env 运行 (函数内 static const 缓存须每用例一进程),
  读取真实返回/abort 信号/stderr。变异体均在内存副本切片上替换后重评, 限本切片。

去重结论 (先做, 已复核, 不算已锁):
  在 `features/grouped-moe/tests/` 全目录检索精确 env 名 `HERD_ROCM_MOE_R16_SUBR`
  与函数名 `imma_rocm_moe_r16_subr`, `.py` 文件零命中 (仅 `__pycache__` 二进制含
  无关的 MUSA SUBR4 测试名)。既有近邻 `musa_wave_x37b_moe_r16_subr4_test.py`
  锁 MUSA 侧 `HERD_MUSA_MOE_R16_SUBR4` 布尔, `rocm_wave_r16b_moe_r16_per32h_test.py`
  锁 `HERD_ROCM_MOE_R16_PER32_H`, 均不锁本 env 的 HIP 缺省 4 / 非 HIP 恒 2 双语义,
  无翻转变异体。故本文件为增量新建; 本域补解析语义表双分支、翻转变异体与计数基线。

计数基线 (现场写死, 范围限 imma_u4_experts.hip):
  - `std::getenv("HERD_ROCM_MOE_R16_SUBR")` 全文件恰 1 处 (14457)。
  - env 名裸文本恰 2 处 (14457 getenv 引号串 + 14461 fprintf 长格式串内;
    独立引号串形态 `"HERD_ROCM_MOE_R16_SUBR"` 仅 1 次)。
  - 函数名 `imma_rocm_moe_r16_subr` 全文件恰 2 处 (14454 定义 + 14534 消费)。
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
HIP_PATH = REPO / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
ENV_NAME = "HERD_ROCM_MOE_R16_SUBR"
GETENV_EXPR = 'std::getenv("HERD_ROCM_MOE_R16_SUBR")'
FN_NAME = "imma_rocm_moe_r16_subr"

# 现场锚 (2026-12-26 复核 imma_u4_experts.hip, 1-indexed 行号写死):
SIG_LINE = 19098
IF_LINE = 19100
GETENV_LINE = 19101
DEFAULT_LINE = 19102
FOUR_LINE = 19103
TWO_LINE = 19104
FPRINTF_LINE = 19105
ABORT_LINE = 19106
ELSE_LINE = 19107
NONHIP_LINE = 19108
ENDIF_LINE = 19109
FN_END_LINE = 19112

DEFAULT_EXPR = "if (!v || !*v) return 4;"
FOUR_EXPR = r"if (v[0] == '4' && v[1] == '\0') return 4;"
TWO_EXPR = r"if (v[0] == '2' && v[1] == '\0') return 2;"
FPRINTF_EXPR = (
    r'''std::fprintf(stderr, "grouped-moe: invalid HERD_ROCM_MOE_R16_SUBR='%s' (expected 2|4)\n", v);'''
)
ABORT_EXPR = "std::abort();"

# 消费点现场锚 (R16 分发处逐行核对原文): 调用行 + subR 比较行 + 其 else 2 行。
CALL_LINE = 19178
COMPARE_LINES = (19234, 19260, 19299, 19362)

# 计数基线 (现场复核写死):
BASELINE_GETENV_TOTAL = 1
BASELINE_ENVNAME_TOTAL = 2
BASELINE_FN_NAME_TOTAL = 2

# 相邻独立兄弟开关 (仅用于隔离断言: 解析切片内不得出现):
SIBLING_ENV_NAMES = (
    "HERD_MUSA_MOE_R16_SUBR4",
    "HERD_MUSA_MOE_R16_SUBR4_DN1P",
    "HERD_ROCM_MOE_R16_PER32_H",
)

# 语义表: key=None 表示 unset。
HIP_VALID = [(None, 4), ("", 4), ("2", 2), ("4", 4)]
HIP_INVALID = ["3", "0", "abc", "01", " 2"]
# 非 HIP 分支不读 env, 任意取值恒 2 (当前锁定语义, 见 docstring 文案差异说明)。
NONHIP_CASES = [(None, 2), ("2", 2), ("4", 2), ("abc", 2)]

_CX = shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")


def _lines() -> list[str]:
    return HIP_PATH.read_text(encoding="utf-8", errors="replace").splitlines()


def _extract_fn(lines: list[str]) -> tuple[int, int, str]:
    """按签名定位并做括号计数截取解析函数切片, 返回 (start0, end0, 文本)。"""
    start = next(
        i for i, ln in enumerate(lines) if f"static inline int {FN_NAME}()" in ln
    )
    depth = 0
    end = None
    for i in range(start, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if i > start and depth == 0:
            end = i
            break
    assert end is not None, "解析函数括号未闭合"
    return start, end, "\n".join(lines[start : end + 1]) + "\n"


def _compile(slice_text: str, hip_branch: bool, td: Path, tag: str) -> Path:
    assert _CX is not None, "需要宿主机 C++ 编译器编译真解析体切片"
    src = td / f"{tag}.cpp"
    exe = td / tag
    harness = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + slice_text
        + f'int main() {{ std::printf("%d\\n", {FN_NAME}()); return 0; }}\n'
    )
    src.write_text(harness, encoding="utf-8")
    cmd = [_CX, "-std=c++17", "-O0"]
    if hip_branch:
        cmd.append("-DSTRATA_USE_HIP=1")
    cmd += [str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"切片编译失败 ({tag}): {res.stderr}"
    return exe


def _run_one(exe: Path, value):
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    return subprocess.run(
        [str(exe)], env=env, capture_output=True, text=True, timeout=10
    )


def _rule_id(hip_branch: bool, value) -> str:
    """按分支/输入类别给语义违例规则 ID (供变异体判红断言)。"""
    if not hip_branch:
        return f"R_NONHIP_CONST[{value!r}]"
    if value in HIP_INVALID:
        return f"R_HIP_INVALID_ABORT[{value!r}]"
    return f"R_HIP_SEMANTICS[{value!r}]"


def _violations(slice_text: str, hip_branch: bool, spec: dict) -> list[str]:
    """在给定切片上编译并逐用例核对 spec, 返回违例规则 ID 列表 (空=全过)。

    spec: {env 值或 None: ("ok", 期望值) | ("abort", 期望 stderr 子串)}。
    """
    if FN_NAME not in slice_text:
        return ["R_MISSING_PARSER"]
    with tempfile.TemporaryDirectory(prefix="x43subr_") as td:
        exe = _compile(slice_text, hip_branch, Path(td), "mut")
        bad: list[str] = []
        for value, (kind, expect) in spec.items():
            p = _run_one(exe, value)
            rule = _rule_id(hip_branch, value)
            if kind == "ok":
                if p.returncode != 0 or p.stdout.strip() != str(expect):
                    bad.append(rule)
            else:  # abort: 必须以 SIGABRT 退出且 stderr 具名
                if p.returncode != -signal.SIGABRT or expect not in p.stderr:
                    bad.append(rule)
        return bad


class TestRocmR16SubrDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lines = _lines()
        cls.start0, cls.end0, cls.fn_slice = _extract_fn(cls.lines)
        cls.td = Path(tempfile.mkdtemp(prefix="x43live_"))
        cls.exe_hip = _compile(cls.fn_slice, True, cls.td, "live_hip")
        cls.exe_nonhip = _compile(cls.fn_slice, False, cls.td, "live_nonhip")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.td, ignore_errors=True)

    # --- R1: 解析函数存在 + HIP/非 HIP 双分支原文锚 ---
    def test_r1_parser_anchors(self) -> None:
        ln = self.lines
        self.assertIn(f"static inline int {FN_NAME}() noexcept {{", ln[SIG_LINE - 1])
        self.assertIn(
            "#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)",
            ln[IF_LINE - 1],
        )
        self.assertIn(GETENV_EXPR, ln[GETENV_LINE - 1])
        self.assertIn(DEFAULT_EXPR, ln[DEFAULT_LINE - 1])
        self.assertIn(FOUR_EXPR, ln[FOUR_LINE - 1])
        self.assertIn(TWO_EXPR, ln[TWO_LINE - 1])
        self.assertIn(FPRINTF_EXPR, ln[FPRINTF_LINE - 1])
        self.assertIn(ABORT_EXPR, ln[ABORT_LINE - 1])
        self.assertEqual(ln[ELSE_LINE - 1].strip(), "#else")
        self.assertIn("return 2;", ln[NONHIP_LINE - 1])
        self.assertIn("#endif", ln[ENDIF_LINE - 1])
        # 截取切片与写死锚一致 (签名 14454 至闭合 14468)。
        self.assertEqual(self.start0 + 1, SIG_LINE)
        self.assertEqual(self.end0 + 1, FN_END_LINE)

    def test_r1b_fprintf_before_abort_order(self) -> None:
        """非法值处理形态 (仅 HIP 分支): 具名 fprintf 必须先于 std::abort()。"""
        sl = self.fn_slice
        hip_part = sl.split("#else")[0]
        self.assertLess(hip_part.index("std::fprintf(stderr,"), hip_part.index(ABORT_EXPR))
        # fprintf 格式串须含变量名占位与实参 v, 非 HIP 分支不得出现拒绝形态。
        self.assertIn("HERD_ROCM_MOE_R16_SUBR='%s'", hip_part)
        self.assertIn('", v);', hip_part)
        nonhip_part = sl.split("#else", 1)[1]
        self.assertNotIn("fprintf", nonhip_part)
        self.assertNotIn("abort", nonhip_part)
        self.assertNotIn("getenv", nonhip_part)

    # --- R2: 计数基线 + 与兄弟开关隔离 ---
    def test_r2_counts_and_sibling_isolation(self) -> None:
        text = "\n".join(self.lines)
        self.assertEqual(text.count(GETENV_EXPR), BASELINE_GETENV_TOTAL)
        # 裸名计数: fprintf 长格式串内的 env 名非独立引号串, 独立引号串仅 1 次。
        self.assertEqual(text.count(ENV_NAME), BASELINE_ENVNAME_TOTAL)
        self.assertEqual(text.count(FN_NAME), BASELINE_FN_NAME_TOTAL)
        # 锚限定解析函数切片: 切片内 getenv 恰 1 处。
        self.assertEqual(self.fn_slice.count(GETENV_EXPR), 1)
        for sib in SIBLING_ENV_NAMES:
            self.assertNotIn(sib, self.fn_slice, f"切片混入相邻开关 {sib}")

    # --- R3: HIP 合法语义表 (子进程实测真解析体) ---
    def test_r3_hip_valid_semantics(self) -> None:
        for value, expect in HIP_VALID:
            with self.subTest(value=value):
                p = _run_one(self.exe_hip, value)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(p.stdout.strip(), str(expect))

    # --- R4: HIP 非法值 fail-closed (abort 信号 + 具名 stderr) ---
    def test_r4_hip_invalid_fail_closed(self) -> None:
        for value in HIP_INVALID:
            with self.subTest(value=value):
                p = _run_one(self.exe_hip, value)
                self.assertEqual(p.returncode, -signal.SIGABRT, p.stdout)
                self.assertIn(
                    f"invalid {ENV_NAME}='{value}' (expected 2|4)", p.stderr
                )

    # --- R5: 非 HIP 分支恒 2, env 取值被忽略 (当前锁定语义) ---
    def test_r5_nonhip_constant_two(self) -> None:
        for value, expect in NONHIP_CASES:
            with self.subTest(value=value):
                p = _run_one(self.exe_nonhip, value)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(p.stdout.strip(), str(expect))

    # --- R6: 消费点门控 (MoE R16 分发处 subR 值选择切分) ---
    def test_r6_consumer_gate(self) -> None:
        ln = self.lines
        self.assertIn(f"const int sub_r = {FN_NAME}();", ln[CALL_LINE - 1])
        self.assertIn("2 * sub_r", ln[CALL_LINE])  # sh_rows_gu 派生行 (14535)
        for line_no in COMPARE_LINES:
            with self.subTest(line=line_no):
                # 同行形态: if 行尾带 <4> 分发, 紧邻下一行为 else 的 <2> 分发。
                self.assertIn("if (sub_r == 4)", ln[line_no - 1])
                self.assertIn("integral_constant<int, 4>", ln[line_no - 1])
                self.assertIn("integral_constant<int, 2>", ln[line_no])

    # --- R7: 变异体 (内存副本, 限切片) 必须被评估器杀死 ---
    def test_m01_flip_hip_default_killed(self) -> None:
        """翻转 HIP 缺省 4->2: unset 语义变化, 期望规则 R_HIP_SEMANTICS[None] 判红。"""
        mut = self.fn_slice.replace(DEFAULT_EXPR, "if (!v || !*v) return 2;")
        self.assertNotEqual(mut, self.fn_slice)
        bad = _violations(mut, True, {None: ("ok", 4), "": ("ok", 4)})
        self.assertIn("R_HIP_SEMANTICS[None]", bad)

    def test_m02_delete_abort_branch_killed(self) -> None:
        """删 abort 分支 (abort->return 4): 非法值不再 fail-closed, 判红。"""
        mut = self.fn_slice.replace(ABORT_EXPR, "return 4;")
        self.assertNotEqual(mut, self.fn_slice)
        bad = _violations(
            mut, True, {"3": ("abort", f"invalid {ENV_NAME}='3'")}
        )
        self.assertIn("R_HIP_INVALID_ABORT['3']", bad)

    def test_m03_flip_nonhip_constant_killed(self) -> None:
        """改非 HIP 恒值 2->4: 非 HIP 语义表判红, 期望 R_NONHIP_CONST[None]。"""
        mut = self.fn_slice.replace("#else\n        return 2;", "#else\n        return 4;")
        self.assertNotEqual(mut, self.fn_slice)
        bad = _violations(
            mut, False, {None: ("ok", 2), "abc": ("ok", 2)}
        )
        self.assertIn("R_NONHIP_CONST[None]", bad)

    def test_m04_flip_four_branch_killed(self) -> None:
        """'4' 分支改返 2: "4" 语义变化, 期望 R_HIP_SEMANTICS['4'] 判红。"""
        mut = self.fn_slice.replace(
            FOUR_EXPR, r"if (v[0] == '4' && v[1] == '\0') return 2;"
        )
        self.assertNotEqual(mut, self.fn_slice)
        bad = _violations(mut, True, {"4": ("ok", 4)})
        self.assertIn("R_HIP_SEMANTICS['4']", bad)

    def test_m05_strip_parser_negative_killed(self) -> None:
        """剥离负例: 删解析函数后评估器必须判红 (R_MISSING_PARSER), 非空转。"""
        bad = _violations("", True, {None: ("ok", 4)})
        self.assertIn("R_MISSING_PARSER", bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
