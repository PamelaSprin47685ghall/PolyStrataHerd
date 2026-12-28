#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗性静态合同测试: `HERD_MUSA_MOE_DOWN_MODE` 解析缺省与首字符语义锁定。

被测对象 (只读, 本测试绝不修改):
  `features/grouped-moe/src/imma_u4_experts.hip`
  解析函数 `imma_musa_moe_down_mode()` (现场第 4767 行, getenv 第 4769 行)。

本静态合同只锁两件事:
  1. 当前数值语义表 (缺省/空/一切未知值静默回落 1; 首字符 '0' -> 0、'2' -> 2)。
  2. 计数基线 (解析切片内 abort/具名拒绝 = 0; 全文件该 env 的 getenv 恰 1 处,
     无绕过解析的裸直读; 消费点调用/比较逐字行号)。

明确不声称:
  - 不声称已验真机性能/精度, 不主张把语义改成 fail-closed。
  - 静默回落 1 与首字符松散判定 ("0abc"->0、"2x"->2) 是否收紧为严格校验,
    待产品裁决; 此为已知缺口, 非本域修复项。本测试只防回归漂移, 不在源码动手。
  - 与相邻开关 `HERD_MUSA_MOE_DOWN_PREQUANT`、`HERD_MUSA_MOE_DEDUP_DOWN_R64`
    独立无关, 不得混写; 同形锚一律限定在本解析函数切片内。

语义评估方式 (写明):
  编译截取真解析体: 把现场解析函数切片 (第 4767-4776 行) 原文拼进最小
  harness, 用宿主机 C++ 编译器编译成子进程, 再逐用例以进程环境
  unset/set 该 env 变量运行, 读取真实返回码数值。静态 const 缓存使
  每用例必须一进程一次运行 (与生产首次调用语义一致)。

去重结论 (先做, 写明):
  - `musa_wave_l4bd_moe_down_dedup_test.py` R3 (:916-940) 只用正则断言
    缺省回落 1, 且其 M06 变异体 (:2619-2630) 作用于该文件内嵌旧
    Golden 快照的内联 lambda, 非现场 helper 切片; 无首字符语义表评估,
    无删 '2' 分支 / '0' 改严格比较变异体 -> 不算已锁。
  - `musa_wave_m10b2b_u3_dedup_test.py` (:1165-1170, :1386, :1457-1458)
    只锁消费点守卫 `imma_musa_moe_down_mode() != 0`, 不锁解析语义表。
  故本文件为增量新建, 不重复落盘旧覆盖。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
HIP_PATH = REPO / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
ENV_NAME = "HERD_MUSA_MOE_DOWN_MODE"

# 现场锚 (2026-12-17 复核 imma_u4_experts.hip, 1-indexed 行号写死):
#   4767 解析函数签名; 4769 getenv; 4770 未设/空回落; 4771 '0' 分支;
#   4772 '2' 分支; 4773 末尾回落; 4776 函数结束。
PARSER_START_LINE = 4767
PARSER_GETENV_LINE = 4769
PARSER_UNSET_RETURN_LINE = 4770
PARSER_ZERO_LINE = 4771
PARSER_TWO_LINE = 4772
PARSER_TAIL_RETURN_LINE = 4773
PARSER_END_LINE = 4776

# 消费点锚 (现场逐字, 1-indexed):
#   25847 U3 守卫 (imma_musa_moe_down_mode() != 0);
#   26128 const int dn_mode = imma_musa_moe_down_mode();
#   26133 dn_mode == 1 (append_sh); 26140 dn_mode == 2 (append_sh);
#   26164 dn_mode == 1 (非 append_sh); 26171 dn_mode == 2 (非 append_sh)。
CONSUME_U3_GUARD_LINE = 25847
CONSUME_DN_MODE_LINE = 26128
CONSUME_DN1_APPEND_LINE = 26133
CONSUME_DN2_APPEND_LINE = 26140
CONSUME_DN1_PLAIN_LINE = 26164
CONSUME_DN2_PLAIN_LINE = 26171

# getenv 基线 (现场点数, 范围限 imma_u4_experts.hip 全文件):
#   std::getenv("HERD_MUSA_MOE_DOWN_MODE") 恰 1 处 (解析函数第 4769 行),
#   无绕过解析的裸 getenv 直读。
GETENV_BASELINE = 1
# 解析切片内 abort / 具名拒绝基线 (现场): std::abort() = 0, fprintf 拒绝 = 0。
ABORT_BASELINE = 0
REJECT_PRINT_BASELINE = 0

# 数值语义表 (当前锁定语义; 首字符松散判定 + 静默回落 1 待产品裁决是否收紧)。
# (label, env 值或 None=unset, 期望返回)
SEMANTIC_TABLE: list[tuple[str, str | None, int]] = [
    ("unset", None, 1),
    ("empty", "", 1),
    ("zero", "0", 0),
    ("one", "1", 1),
    ("two", "2", 2),
    ("zero_abc", "0abc", 0),
    ("two_x", "2x", 2),
    ("three", "3", 1),
    ("one_zero", "10", 1),
    ("space_two", " 2", 1),
    ("true_word", "true", 1),
    ("minus_one", "-1", 1),
]

HARNESS_TEMPLATE = """\
#include <cstdlib>
#include <cstdio>

{PARSER_SLICE}

int main() {{
    std::printf("%d\\n", imma_musa_moe_down_mode());
    return 0;
}}
"""


def load_lines() -> list[str]:
    return HIP_PATH.read_text(encoding="utf-8", errors="replace").splitlines()


def extract_parser_slice(lines: list[str]) -> tuple[int, int, list[str]]:
    """按函数签名定位切片 (不沿用行号想当然); 返回 (start_idx0, end_idx0, slice_lines)。"""
    start = None
    for i, line in enumerate(lines):
        if line.startswith("inline int imma_musa_moe_down_mode() noexcept {"):
            start = i
            break
    if start is None:
        return -1, -1, []
    end = None
    for j in range(start + 1, len(lines)):
        if lines[j] == "}":
            end = j
            break
    if end is None:
        return start, -1, []
    return start, end, lines[start : end + 1]


def compile_slice(tmpdir: Path, tag: str, slice_text: str) -> Path:
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    assert cxx, "no host C++ compiler (c++/g++/clang++) found for extracted-parser CCT"
    src = tmpdir / f"harness_{tag}.cpp"
    exe = tmpdir / f"probe_{tag}"
    src.write_text(HARNESS_TEMPLATE.replace("{PARSER_SLICE}", slice_text), encoding="utf-8")
    proc = subprocess.run(
        [cxx, "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(src)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"extracted parser harness compile failed ({tag}): {proc.stderr}"
    return exe


def run_mode(exe: Path, value: str | None) -> int:
    env = {k: v for k, v in os.environ.items() if k != ENV_NAME}
    if value is not None:
        env[ENV_NAME] = value
    proc = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"probe rc={proc.returncode} stderr={proc.stderr!r}"
    return int(proc.stdout.strip())


class MoeDownModeDefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lines = load_lines()
        cls.start_idx, cls.end_idx, cls.slice_lines = extract_parser_slice(cls.lines)
        cls.slice_text = "\n".join(cls.slice_lines)

    # R1: 解析函数存在且原文锚命中 (锚限定解析函数切片, 行号现场写死)。
    def test_r1_parser_anchors_and_lines(self) -> None:
        self.assertEqual(
            self.start_idx + 1,
            PARSER_START_LINE,
            f"parser start line drift: found {self.start_idx + 1}, expected {PARSER_START_LINE}",
        )
        self.assertEqual(
            self.end_idx + 1,
            PARSER_END_LINE,
            f"parser end line drift: found {self.end_idx + 1}, expected {PARSER_END_LINE}",
        )
        lines = self.lines
        self.assertTrue(
            lines[PARSER_START_LINE - 1].startswith("inline int imma_musa_moe_down_mode() noexcept {"),
            f"4767 signature mismatch: {lines[PARSER_START_LINE - 1]!r}",
        )
        self.assertIn(
            'std::getenv("HERD_MUSA_MOE_DOWN_MODE")',
            lines[PARSER_GETENV_LINE - 1],
            f"4769 getenv anchor mismatch: {lines[PARSER_GETENV_LINE - 1]!r}",
        )
        self.assertIn(
            "if (!v || !v[0]) return 1;",
            lines[PARSER_UNSET_RETURN_LINE - 1],
            f"4770 unset-fallback mismatch: {lines[PARSER_UNSET_RETURN_LINE - 1]!r}",
        )
        self.assertIn(
            "if (v[0] == '0') return 0;",
            lines[PARSER_ZERO_LINE - 1],
            f"4771 zero-branch mismatch: {lines[PARSER_ZERO_LINE - 1]!r}",
        )
        self.assertIn(
            "if (v[0] == '2') return 2;",
            lines[PARSER_TWO_LINE - 1],
            f"4772 two-branch mismatch: {lines[PARSER_TWO_LINE - 1]!r}",
        )
        self.assertEqual(
            lines[PARSER_TAIL_RETURN_LINE - 1].strip(),
            "return 1;",
            f"4773 tail-fallback mismatch: {lines[PARSER_TAIL_RETURN_LINE - 1]!r}",
        )
        # 切片内同形锚计数 (限定切片, 防全文 replace 误杀相邻开关):
        self.assertEqual(self.slice_text.count('std::getenv("HERD_MUSA_MOE_DOWN_MODE")'), 1)
        self.assertEqual(self.slice_text.count("if (!v || !v[0]) return 1;"), 1)
        self.assertEqual(self.slice_text.count("if (v[0] == '0') return 0;"), 1)
        self.assertEqual(self.slice_text.count("if (v[0] == '2') return 2;"), 1)

    # R2: 数值语义表 (编译截取真解析体的 CCT 子进程求值, 每用例一进程)。
    def test_r2_semantic_table_compiled(self) -> None:
        with tempfile.TemporaryDirectory(prefix="x43_down_mode_") as td:
            exe = compile_slice(Path(td), "live", self.slice_text)
            for label, value, expected in SEMANTIC_TABLE:
                with self.subTest(case=label, value=value):
                    got = run_mode(exe, value)
                    self.assertEqual(
                        got,
                        expected,
                        f"semantic mismatch case={label} value={value!r}: got {got}, expected {expected}",
                    )

    # R3: 无 abort 形态 (切片内 std::abort()/具名拒绝计数 = 现场基线 0)。
    def test_r3_no_abort_no_named_reject_in_parser_slice(self) -> None:
        self.assertEqual(
            self.slice_text.count("std::abort()"),
            ABORT_BASELINE,
            "parser slice must contain 0x std::abort() (current locked semantics: silent fallback)",
        )
        self.assertEqual(
            self.slice_text.count("fprintf"),
            REJECT_PRINT_BASELINE,
            "parser slice must contain 0x fprintf named-reject prints",
        )
        self.assertNotIn("refusing to guess", self.slice_text)

    # R4: 消费点原文行号 + getenv 基线 (无绕过解析的裸直读)。
    def test_r4_consumption_points_and_getenv_baseline(self) -> None:
        lines = self.lines
        self.assertIn(
            "(imma_musa_moe_down_mode() != 0)",
            lines[CONSUME_U3_GUARD_LINE - 1],
            f"25847 U3 guard mismatch: {lines[CONSUME_U3_GUARD_LINE - 1]!r}",
        )
        self.assertIn(
            "const int dn_mode = imma_musa_moe_down_mode();",
            lines[CONSUME_DN_MODE_LINE - 1],
            f"26128 dn_mode binding mismatch: {lines[CONSUME_DN_MODE_LINE - 1]!r}",
        )
        self.assertIn("dn_mode == 1", lines[CONSUME_DN1_APPEND_LINE - 1])
        self.assertIn("dn_mode == 2", lines[CONSUME_DN2_APPEND_LINE - 1])
        self.assertIn("dn_mode == 1", lines[CONSUME_DN1_PLAIN_LINE - 1])
        self.assertIn("dn_mode == 2", lines[CONSUME_DN2_PLAIN_LINE - 1])
        # 路径选择: ==1 窗口内必有 fw256_r128 启动, ==2 窗口内必有 fw256_r64 启动,
        # 0 (及 U3 守卫假) 落 legacy fw512 路径。
        def window_has(line_no: int, needle: str, span: int = 3) -> bool:
            lo = line_no - 1
            hi = min(len(lines), line_no + span)
            return any(needle in ln for ln in lines[lo:hi])

        self.assertTrue(window_has(CONSUME_DN1_APPEND_LINE, "imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel"))
        self.assertTrue(window_has(CONSUME_DN2_APPEND_LINE, "imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel"))
        self.assertTrue(window_has(CONSUME_DN1_PLAIN_LINE, "imma_u4_moe_decode_down_fw256_r128_inline_q512_kernel"))
        self.assertTrue(window_has(CONSUME_DN2_PLAIN_LINE, "imma_u4_moe_decode_down_fw256_r64_inline_q512_kernel"))
        self.assertTrue(
            window_has(CONSUME_DN2_APPEND_LINE + 4, "imma_u4_moe_decode_down_fw512_r256_inline_q512_kernel", span=4),
            "legacy fw512 fallback launch missing after dn_mode==2 branch",
        )
        self.assertTrue(
            window_has(CONSUME_U3_GUARD_LINE + 20, "imma_u3_moe_decode_down_fw512_inline_q512_kernel", span=8),
            "U3 fw512 fallback launch missing in guard else-branch",
        )
        # getenv 基线: 全文件该精确 env 字符串恰 1 处 (解析函数内), 禁裸直读。
        whole = "\n".join(lines)
        self.assertEqual(
            whole.count('std::getenv("HERD_MUSA_MOE_DOWN_MODE")'),
            GETENV_BASELINE,
            "getenv baseline drift: HERD_MUSA_MOE_DOWN_MODE getenv count != 1 (bypass?)",
        )
        self.assertEqual(whole.count("imma_musa_moe_down_mode()"), 3)

    # R5: 变异体 (内存副本, 替换作用域限解析切片) 逐个须被语义表判红。
    def test_r5_mutants_killed_by_semantic_table(self) -> None:
        mutants: list[tuple[str, str, str, str, str | None, int]] = [
            # (mutant_id, 期望规则ID, 旧锚, 新锚, 触发用例值, 期望原值)
            (
                "M_X43_01_flip_unset_fallback_1_to_0",
                "X43_R2_SEM_UNSET",
                "if (!v || !v[0]) return 1;",
                "if (!v || !v[0]) return 0;",
                None,
                1,
            ),
            (
                "M_X43_02_delete_two_branch",
                "X43_R2_SEM_TWO",
                "        if (v[0] == '2') return 2; // 288-CTA fw256_r64 A/B\n",
                "",
                "2",
                2,
            ),
            (
                "M_X43_03_zero_first_char_to_strict",
                "X43_R2_SEM_ZERO_ABC",
                "if (v[0] == '0') return 0;",
                "if (v[0] == '0' && v[1] == '\\0') return 0;",
                "0abc",
                0,
            ),
        ]
        with tempfile.TemporaryDirectory(prefix="x43_down_mode_mut_") as td:
            tmp = Path(td)
            for mut_id, rule_id, old, new, value, expected in mutants:
                with self.subTest(mutant=mut_id, rule=rule_id):
                    self.assertEqual(
                        self.slice_text.count(old),
                        1,
                        f"{mut_id}: mutation anchor must occur exactly once in parser slice",
                    )
                    mutated = self.slice_text.replace(old, new, 1)
                    exe = compile_slice(tmp, mut_id, mutated)
                    got = run_mode(exe, value)
                    self.assertNotEqual(
                        got,
                        expected,
                        f"{mut_id} SURVIVED rule {rule_id}: value={value!r} got {got}, expected-red vs {expected}",
                    )

    # R6: 剥离负例 (删解析函数后评估器判红, 非空转)。
    def test_r6_strip_parser_negative(self) -> None:
        stripped_lines = self.lines[: self.start_idx] + self.lines[self.end_idx + 1 :]
        s_idx, e_idx, s_lines = extract_parser_slice(stripped_lines)
        self.assertEqual(s_idx, -1, "strip negative: parser must be missing after slice removal")
        self.assertEqual(s_lines, [])
        # 评估器对缺失解析体必须产出非空红 (编译必失败亦算红, 此处以提取失败为准)。
        red_reasons: list[str] = []
        if s_idx == -1:
            red_reasons.append("X43_R1_PARSER_MISSING: imma_musa_moe_down_mode slice not found")
        self.assertTrue(red_reasons, "strip negative must yield non-empty RED (evaluator vacuous?)")
        self.assertIn("X43_R1_PARSER_MISSING", red_reasons[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
