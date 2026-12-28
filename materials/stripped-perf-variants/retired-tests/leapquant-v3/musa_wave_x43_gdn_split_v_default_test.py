#!/usr/bin/env python3
"""Wave X43：`HERD_MUSA_GDN_SPLIT_V` 解析缺省与静默回落语义静态合同测试。

被测对象：`features/leapquant-v3/src/gdn_leap.hip` 中的
`musa_gdn_split_v_mode()`（现场基线：定义行 5036，`std::getenv` 行 5042）。

本测试只锁定**当前数值语义**，即：
  * 未设 / 空串 -> 0；
  * 精确单字符 `"0"`..`"4"`（含 `v[1] == '\\0'` 末尾校验）-> 对应整数；
  * 其余一切值（`"5"`、`"10"`、`"01"`、`" 1"`、`"true"`、`"-1"` 等）
    **静默回落 0**，无 `std::abort()`、无具名非法拒绝分支。

静默回落是当前锁定语义，是否收紧为 fail-closed 待产品裁决——列为已知缺口，
本域不改源码、不主张已改 fail-closed。

语义表采用「编译截取真解析函数切片 + 子进程逐值求值」的 CCT 方式验证：
把现场切片原文原样拼进最小 harness 编译后，以不同 env 值逐个子进程运行，
与期望表逐项比对。保留计数基线：
  * `gdn_leap.hip` 内 `std::getenv("HERD_MUSA_GDN_SPLIT_V")` 共 1 处（仅本解析函数）；
  * 解析函数切片内 `return 0;` 共 2 处、`std::abort()` 0 处、`std::fprintf` 0 处；
  * 解析函数名在 `gdn_leap.hip` 共 5 处（1 定义 + 3 处 `split_mode` 赋值消费 + 1 处
    `musa_gdn_split_v_mode() == 0` 内联守卫）；
  * `seams_qwen4.cpp:1544` 另有独立等价复刻 `gdn_split_v_off`
    （自行 getenv + `'1'..'4'` 判定，不调用解析函数；该 env 在该文件共 1 处 getenv），
    本测试只对其做存在性与形态锚定，不把它当作同一解析路径。

本开关与 `HERD_MUSA_GDN_VSPLIT_WO`、`HERD_MUSA_GDN_SPLIT_MEGA` 相邻但独立，
禁止混写；本文件不引用、不锚定这两个开关的语义。

本测试不声称已验真机加速度或正确性，只锁源码数值语义与计数基线。
基线行号（5036/5042）若因头部注释增删而平移，应同步更新本文件常量，
相对布局（getenv 行 = 定义行 + 6）与逐字锚才是核心合同。
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "leapquant-v3" / "src" / "gdn_leap.hip"
SEAMS_QWEN4 = ROOT / "features" / "leapquant-v3" / "src" / "seams_qwen4.cpp"
ENV_NAME = "HERD_MUSA_GDN_SPLIT_V"
FUNC_NAME = "musa_gdn_split_v_mode"

# 现场基线行号（1-based，2026-12-16 复核）。
DEF_LINE = 5036
GETENV_LINE = 5042

DEF_ANCHOR = "inline int musa_gdn_split_v_mode() noexcept {"
GETENV_ANCHOR = 'const char* v = std::getenv("HERD_MUSA_GDN_SPLIT_V");'
UNSET_ANCHOR = r"if (!v || v[0] == '\0') return 0;"
RANGE_ANCHOR = r"if (v[0] >= '0' && v[0] <= '4' && v[1] == '\0') return v[0] - '0';"

# CCT 语义表：(用例标签, env 值；None 表示未设, 期望模式值)
SEMANTIC_TABLE = [
    ("unset", None, 0),
    ("empty", "", 0),
    ("zero", "0", 0),
    ("one", "1", 1),
    ("two", "2", 2),
    ("three", "3", 3),
    ("four", "4", 4),
    ("five_fallthrough", "5", 0),
    ("nine_fallthrough", "9", 0),
    ("ten_two_chars", "10", 0),
    ("leading_zero", "01", 0),
    ("leading_space", " 1", 0),
    ("trailing_space", "1 ", 0),
    ("word_true", "true", 0),
    ("negative", "-1", 0),
    ("letter", "x", 0),
]


def _read_lines(path: Path):
    return path.read_text(errors="replace").splitlines()


def _extract_slice(hip_text: str) -> str:
    """截取真解析函数原文切片（定义行至首个 `return mode;` 收尾）。"""
    start = hip_text.index(DEF_ANCHOR)
    end_marker = "\n    return mode;\n}"
    end = hip_text.index(end_marker, start) + len(end_marker)
    return hip_text[start:end]


def _line_no(lines, needle: str) -> int:
    for idx, line in enumerate(lines, 1):
        if needle in line:
            return idx
    return -1


def _evaluate_slice(slice_src: str):
    """编译切片 harness 并逐 env 值子进程求值，返回 {标签: (rc, 输出)}。

    编译失败时返回 {标签: ("COMPILE_FAIL", stderr 尾部)}，使语义比对判红而非空转。
    """
    harness = (
        "#include <cstdlib>\n"
        "#include <cstdio>\n"
        "namespace herd::leapquant {\n"
        + slice_src
        + "\n}  // namespace herd::leapquant\n"
        "int main() {\n"
        "    std::printf(\"%d\\n\", herd::leapquant::musa_gdn_split_v_mode());\n"
        "    return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "harness.cpp"
        exe = Path(tmp) / "harness"
        src.write_text(harness)
        comp = subprocess.run(
            ["g++", "-std=c++17", "-O0", "-w", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if comp.returncode != 0:
            tail = (comp.stderr or "")[-400:]
            return {label: ("COMPILE_FAIL", tail) for label, _, _ in SEMANTIC_TABLE}
        out = {}
        for label, value, _ in SEMANTIC_TABLE:
            env = dict(os.environ)
            env.pop(ENV_NAME, None)
            if value is not None:
                env[ENV_NAME] = value
            run = subprocess.run(
                [str(exe)], capture_output=True, text=True, env=env, timeout=30
            )
            out[label] = (run.returncode, run.stdout.strip())
        return out


def _semantic_mismatches(results) -> list:
    mismatches = []
    for label, _value, expected in SEMANTIC_TABLE:
        got = results.get(label)
        if got != (0, str(expected)):
            mismatches.append(f"{label}: expected (0, {expected!r}), got {got!r}")
    return mismatches


class TestGdnSplitVDefaultContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hip_lines = _read_lines(HIP)
        cls.hip_text = "\n".join(cls.hip_lines)
        cls.slice_src = _extract_slice(cls.hip_text)
        cls.seams_lines = _read_lines(SEAMS_QWEN4)
        cls.seams_text = "\n".join(cls.seams_lines)

    # ---- 1. 解析函数存在性与逐字锚 ----
    def test_r1_parse_function_anchors(self):
        self.assertEqual(_line_no(self.hip_lines, DEF_ANCHOR), DEF_LINE)
        self.assertEqual(_line_no(self.hip_lines, GETENV_ANCHOR), GETENV_LINE)
        self.assertEqual(GETENV_LINE - DEF_LINE, 6)
        for anchor in (DEF_ANCHOR, GETENV_ANCHOR, UNSET_ANCHOR, RANGE_ANCHOR):
            self.assertIn(anchor, self.slice_src)
        # 切片内 return 0 共 2 处：未设/空一条、尾部回落一条。
        self.assertEqual(self.slice_src.count("return 0;"), 2)

    # ---- 2. 当前语义表（编译截取真切片逐值求值）----
    def test_r2_semantic_table_via_compiled_slice(self):
        results = _evaluate_slice(self.slice_src)
        mismatches = _semantic_mismatches(results)
        self.assertEqual(
            mismatches,
            [],
            "HERD_MUSA_GDN_SPLIT_V 当前语义与锁定表不符（静默回落为现场基线，"
            "差异须先裁决再改源码）：\n" + "\n".join(mismatches),
        )

    # ---- 3. 无 abort / 无具名拒绝形态 ----
    def test_r3_no_abort_no_named_reject_in_slice(self):
        self.assertEqual(self.slice_src.count("std::abort"), 0)
        self.assertEqual(self.slice_src.count("std::fprintf"), 0)
        self.assertNotIn("refusing to guess", self.slice_src)
        self.assertNotIn("invalid", self.slice_src)

    # ---- 4. 消费点与计数基线 ----
    def test_r4_consumers_and_getenv_baseline(self):
        # gdn_leap.hip 内该精确 env 的 getenv 仅解析函数 1 处，无裸直读绕过。
        self.assertEqual(self.hip_text.count(f'std::getenv("{ENV_NAME}")'), 1)
        # 解析函数名共 5 处：1 定义 + 3 赋值消费 + 1 内联 ==0 守卫。
        self.assertEqual(self.hip_text.count(FUNC_NAME), 5)
        self.assertEqual(
            self.hip_text.count("const int split_mode = musa_gdn_split_v_mode();"), 3
        )
        self.assertIn(
            "return !musa_gdn_mega_fused_enabled() && musa_gdn_split_v_mode() == 0;",
            self.hip_text,
        )
        # 非零模式选择 Split-V 路径的消费形态在两处入口存在。
        self.assertGreaterEqual(self.hip_text.count("if (split_mode > 0 &&"), 2)
        self.assertIn("launch_musa_gdn_splitv(", self.hip_text)

    def test_r4_seams_qwen4_duplicate_mirror(self):
        # seams_qwen4.cpp 复刻判定：自行 getenv，不调用解析函数（计数基线各 1 处）。
        self.assertEqual(self.seams_text.count(f'std::getenv("{ENV_NAME}")'), 1)
        self.assertEqual(self.seams_text.count(FUNC_NAME), 0)
        self.assertEqual(self.seams_text.count("gdn_split_v_off"), 3)
        self.assertIn("static const bool gdn_split_v_off", self.seams_text)
        self.assertIn("v[0] >= '1' && v[0] <= '4' && v[1] == '\\0'", self.seams_text)

    def test_r4_slice_isolated_from_neighbor_switches(self):
        # 与 VSPLIT_WO / SPLIT_MEGA 独立：解析切片内不得出现这两个 env 名。
        self.assertNotIn("HERD_MUSA_GDN_VSPLIT_WO", self.slice_src)
        self.assertNotIn("HERD_MUSA_GDN_SPLIT_MEGA", self.slice_src)

    # ---- 5. 变异体（全部限定本解析函数切片内替换，逐个须被语义评估器判红）----
    def _assert_mutant_killed(self, mutant_name: str, mutated_slice: str, witness_label: str):
        self.assertNotEqual(mutated_slice, self.slice_src, f"{mutant_name}: 切片未被改动，变异为空转")
        results = _evaluate_slice(mutated_slice)
        mismatches = _semantic_mismatches(results)
        self.assertTrue(
            mismatches,
            f"{mutant_name}: 变异体未被语义表杀死（评估器空转）",
        )
        self.assertTrue(
            any(m.startswith(witness_label + ":") for m in mismatches),
            f"{mutant_name}: 期望见证用例 {witness_label} 判红，实际: {mismatches}",
        )

    def test_r5_mutant_flip_default_killed(self):
        mutated = self.slice_src.replace(
            r"if (!v || v[0] == '\0') return 0;",
            r"if (!v || v[0] == '\0') return 1;",
            1,
        )
        self._assert_mutant_killed("MUT_FLIP_DEFAULT", mutated, "unset")

    def test_r5_mutant_widen_clamp_killed(self):
        mutated = self.slice_src.replace("v[0] <= '4'", "v[0] <= '8'", 1)
        self._assert_mutant_killed("MUT_WIDEN_CLAMP_4_TO_8", mutated, "five_fallthrough")

    def test_r5_mutant_drop_tail_check_killed(self):
        mutated = self.slice_src.replace(r" && v[1] == '\0'", "", 1)
        self._assert_mutant_killed("MUT_DROP_TAIL_CHECK", mutated, "ten_two_chars")

    def test_r5_mutant_delete_parse_logic_killed(self):
        # 删解析逻辑等价剥离：函数体替换为哨兵返回，评估器须判红（非空转）。
        mutated = DEF_ANCHOR + "\n    return -1;\n}"
        self._assert_mutant_killed("MUT_DELETE_PARSE_BODY", mutated, "zero")


if __name__ == "__main__":
    unittest.main(verbosity=2)
