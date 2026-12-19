#!/usr/bin/env python3
"""Wave X43 静态合同: HERD_MUSA_DENSE_M2_MIN_N 双站点解析语义锁定 (QA)。

被测对象 (现场复核, 非盘点想当然):
  - 站点 A (U8): features/grouped-moe/src/imma_repack.hip
      lambda 变量 `u8_m2_min`, getenv 行 16335, 消费行 16345
      `const bool use_m2 = !use_m4 && (n_pad >= u8_m2_min) && ((n_pad & 31) == 0);`
  - 站点 B (U4): features/grouped-moe/src/imma_u4_experts.hip
      函数 `imma_musa_u4_direct_m2_min()`, getenv 行 22767, 消费行 24455
      `const bool use_m2 = !use_m4 && (n_pad >= imma_musa_u4_direct_m2_min()) && ((n_pad & 31) == 0);`

本测试只锁当前数值语义、双站点一致性与计数基线:
  - 严格 strtol(base 10); 未设/空/非正/尾随垃圾 -> 静默回落 2048 (无 abort);
  - 合法正整数钳制到 [32, 131072]。
执行方式: 从两源文件编译截取真解析 lambda 体 (host g++ 编译求值), 逐项断言
语义表; 不用 Python 臆测 strtol 语义 (前导空白/十六进制以编译求值为准)。

明确不声称: 不验真机性能/精度, 不主张改 fail-closed。非正/非法静默回落
2048 是当前锁定语义, 是否收紧为具名拒绝待产品裁决, 列为已知缺口而非
本域修复项 (本域不改实现源码)。

与相邻独立开关无关、不得混写: HERD_MUSA_U4_DIRECT_M4_MIN (另有
m10t3/m10v 覆盖)、HERD_MUSA_DENSE_128CTA、HERD_MUSA_DENSE_256CTA。
同形锚 (回落值/钳界字面) 一律限定在本 env 的解析切片内替换/断言,
禁止全文 replace 误杀 M4 解析 (M4 缺省 4096、下钳 64, 字面与本 env 不同,
但切片限定仍是硬纪律)。

去重结论 (落盘前复核): 既有 musa_wave_m10v_final_defaults_and_zero_lmem_test.py
V2 审计仅对双站点做 unset 缺省 2048 模拟校验 (约 :1291-1295) 并有
(use_m4, use_m2) 路由组合表, 未给本 env 完整语义表 (钳制双界/非法回落/
前导空白/十六进制), 无翻转缺省变异体; musa_wave_m10t3_* 主攻 M4_MIN。
故不算已锁, 本域新建。消费点核查仅只读上述两份 grouped-moe 源,
未读 seams.cpp (他域编辑中)。
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TEST_FILE = Path(__file__).resolve()
REPO_ROOT = TEST_FILE.parents[3]
REPACK_PATH = REPO_ROOT / "features/grouped-moe/src/imma_repack.hip"
EXPERTS_PATH = REPO_ROOT / "features/grouped-moe/src/imma_u4_experts.hip"

ENV_NAME = "HERD_MUSA_DENSE_M2_MIN_N"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_DENSE_M2_MIN_N")'

# 现场基线 (两源文件内该精确 getenv 字符串总次数 = 2, 每站点恰 1 处)。
EXPECTED_GETENV_TOTAL = 2
EXPECTED_ABORT_PER_SLICE = 0

# 现场行号 (1-based, getenv 行 / 消费行), 以落盘时两源文件为准。
REPACK_GETENV_LINE = 16335
REPACK_USE_M2_LINE = 16345
EXPERTS_GETENV_LINE = 22767
EXPERTS_USE_M2_LINE = 24455

REPACK_START_MARKER = "static const int u8_m2_min = []() -> int {"
EXPERTS_START_MARKER = "static inline int imma_musa_u4_direct_m2_min() noexcept {"

REPACK_USE_M2_LINE_TEXT = (
    "const bool use_m2 = !use_m4 && (n_pad >= u8_m2_min) && ((n_pad & 31) == 0);"
)
EXPERTS_USE_M2_LINE_TEXT = (
    "const bool use_m2 = !use_m4 && "
    "(n_pad >= imma_musa_u4_direct_m2_min()) && ((n_pad & 31) == 0);"
)

# 逐站点逐字形态锚 (限定解析切片内)。
LITERAL_ANCHORS = [
    'const char* v = std::getenv("HERD_MUSA_DENSE_M2_MIN_N");',
    "if (!v || !*v) return 2048;",
    "char* end = nullptr;",
    "const long parsed = std::strtol(v, &end, 10);",
    r"if (end == v || *end != '\0' || parsed <= 0) return 2048;",
    "if (parsed < 32) return 32;",
    "if (parsed > 131072) return 131072;",
    "return int(parsed);",
]

# (用例名, env 值或 None=unset, 期望值)。前导空白/十六进制/尾随垃圾
# 以编译截取真 lambda 的求值结果锁定 (见 test_compiled_semantics_both_sites):
#   " 2048" -> strtol 跳空白解析 2048 -> 2048
#   "0x800" -> base10 只吃 "0", *end=='x' 且 parsed<=0 -> 回落 2048
#   "4096x"/"64x" -> 尾随垃圾守卫回落 2048 (删守卫变异体的区分用例)
SEMANTIC_CASES = [
    ("unset", None, 2048),
    ("empty", "", 2048),
    ("val2048", "2048", 2048),
    ("val32", "32", 32),
    ("val31_clamp_low", "31", 32),
    ("val131072", "131072", 131072),
    ("val131073_clamp_high", "131073", 131072),
    ("val999999_clamp_high", "999999", 131072),
    ("zero", "0", 2048),
    ("negative", "-1", 2048),
    ("alpha", "abc", 2048),
    ("trailing_x_2048", "2048x", 2048),
    ("trailing_space", "2048 ", 2048),
    ("leading_space", " 2048", 2048),
    ("hex_0x800", "0x800", 2048),
    ("trailing_x_4096_guard_witness", "4096x", 2048),
    ("trailing_x_64_guard_witness", "64x", 2048),
]


def brace_match_slice(text: str, start: int) -> str:
    """从 start (须含首个 '{') 起返回配平的花括号切片, 跳过字符串/字符字面量与注释。"""
    brace = text.index("{", start)
    depth = 0
    i = brace
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"' or ch == "'":
            quote = ch
            i += 1
            while i < n and text[i] != quote:
                if text[i] == "\\":
                    i += 1
                i += 1
        elif ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i)
            i = n if nl == -1 else nl
            continue
        elif ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    raise ValueError("brace_match_slice: 未配平")


def extract_slice(source: str, start_marker: str, label: str) -> str:
    start = source.find(start_marker)
    assert start != -1, f"{label}: 起始标记未找到: {start_marker!r}"
    return brace_match_slice(source, start)


def extract_lambda_text(slice_text: str, label: str) -> str:
    """切片内截取 lambda 表达式原文 (不含尾随 `()` 调用), 供编译求值。

    以 []() 后的首个 '{' 起配平扫描定位 lambda 体闭合括号 (跳过字符串/
    字符字面量与注释), 返回 `[]() ... }`。REPACK 切片在 lambda 闭合处
    即被 brace_match 切断 (尾随 `();` 不在切片内), 故不能按 `}()` 定位。
    """
    lstart = slice_text.find("[]()")
    assert lstart != -1, f"{label}: 切片内未找到 lambda 头 []()"
    brace = slice_text.find("{", lstart)
    assert brace != -1, f"{label}: lambda 体缺少 '{{'"
    depth = 0
    i = brace
    n = len(slice_text)
    while i < n:
        ch = slice_text[i]
        if ch == '"' or ch == "'":
            quote = ch
            i += 1
            while i < n and slice_text[i] != quote:
                if slice_text[i] == "\\":
                    i += 1
                i += 1
        elif ch == "/" and i + 1 < n and slice_text[i + 1] == "/":
            nl = slice_text.find("\n", i)
            i = n if nl == -1 else nl
            continue
        elif ch == "/" and i + 1 < n and slice_text[i + 1] == "*":
            end = slice_text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return slice_text[lstart : i + 1]
        i += 1
    raise AssertionError(f"{label}: lambda 体未配平")


def line_of(source: str, needle: str, label: str) -> int:
    idx = source.find(needle)
    assert idx != -1, f"{label}: 未找到 {needle!r}"
    return source.count("\n", 0, idx) + 1


def compile_evaluator(slice_text: str, label: str) -> list:
    """编译截取真解析 lambda 并对 SEMANTIC_CASES 逐项求值, 返回结果列表。

    env 值经字符串字面量嵌入 harness (repr 转义), None 表示 unsetenv。
    """
    gxx = shutil.which("g++")
    assert gxx, "compile_evaluator: 本机无 g++，无法编译截取真解析体"
    lambda_text = extract_lambda_text(slice_text, label)
    case_lines = []
    for _name, env_val, _expected in SEMANTIC_CASES:
        if env_val is None:
            case_lines.append('    ::unsetenv("HERD_MUSA_DENSE_M2_MIN_N");')
        else:
            escaped = env_val.replace("\\", "\\\\").replace('"', '\\"')
            case_lines.append(
                '    ::setenv("HERD_MUSA_DENSE_M2_MIN_N", "' + escaped + '", 1);'
            )
        case_lines.append('    std::printf("%d\\n", parser());')
    harness = (
        "#include <cstdio>\n#include <cstdlib>\n"
        "int main() {\n"
        f"    auto parser = {lambda_text};\n"
        + "\n".join(case_lines)
        + "\n    return 0;\n}\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "eval.cpp"
        exe = Path(tmp) / "eval"
        src.write_text(harness, encoding="utf-8")
        built = subprocess.run(
            [gxx, "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror",
             str(src), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert built.returncode == 0, (
            f"{label}: 编译截取解析体失败\n{built.stderr}"
        )
        ran = subprocess.run(
            [str(exe)], capture_output=True, text=True, timeout=60
        )
        assert ran.returncode == 0, f"{label}: 求值运行失败 rc={ran.returncode}"
    values = [int(tok) for tok in ran.stdout.split()]
    assert len(values) == len(SEMANTIC_CASES), (
        f"{label}: 求值输出 {len(values)} 项, 期望 {len(SEMANTIC_CASES)} 项"
    )
    return values


class DenseM2MinDefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repack_src = REPACK_PATH.read_text(encoding="utf-8")
        cls.experts_src = EXPERTS_PATH.read_text(encoding="utf-8")
        cls.repack_slice = extract_slice(
            cls.repack_src, REPACK_START_MARKER, "REPACK_U8_M2"
        )
        cls.experts_slice = extract_slice(
            cls.experts_src, EXPERTS_START_MARKER, "EXPERTS_U4_M2"
        )

    # ---- 核查项 1: 逐站点 getenv 计数与逐字形态 ----
    def test_getenv_anchor_count_and_site_lines(self):
        total = (
            self.repack_src.count(GETENV_ANCHOR)
            + self.experts_src.count(GETENV_ANCHOR)
        )
        self.assertEqual(
            total, EXPECTED_GETENV_TOTAL,
            f"两源文件 getenv({ENV_NAME!r}) 总次数应为 {EXPECTED_GETENV_TOTAL}, 实为 {total}",
        )
        self.assertEqual(self.repack_src.count(GETENV_ANCHOR), 1, "REPACK 站点 getenv 应恰 1 处")
        self.assertEqual(self.experts_src.count(GETENV_ANCHOR), 1, "EXPERTS 站点 getenv 应恰 1 处")
        self.assertEqual(
            line_of(self.repack_src, GETENV_ANCHOR, "REPACK_GETENV"),
            REPACK_GETENV_LINE, "REPACK getenv 行号漂移",
        )
        self.assertEqual(
            line_of(self.experts_src, GETENV_ANCHOR, "EXPERTS_GETENV"),
            EXPERTS_GETENV_LINE, "EXPERTS getenv 行号漂移",
        )

    def test_literal_anchors_per_slice(self):
        for label, sl in (("REPACK_U8_M2", self.repack_slice),
                          ("EXPERTS_U4_M2", self.experts_slice)):
            for anchor in LITERAL_ANCHORS:
                with self.subTest(site=label, anchor=anchor):
                    self.assertEqual(
                        sl.count(anchor), 1,
                        f"{label}: 字面锚应恰 1 次: {anchor!r}",
                    )
            # 切片纪律: 本 env 切片不得混入相邻独立 env 的解析。
            self.assertNotIn("HERD_MUSA_U4_DIRECT_M4_MIN", sl,
                             f"{label}: 切片混入 M4_MIN, 边界被穿透")
            self.assertNotIn("DENSE_128CTA", sl)
            self.assertNotIn("DENSE_256CTA", sl)

    # ---- 核查项 2: 双站点语义一致表 (编译截取真解析体求值) ----
    def test_compiled_semantics_both_sites(self):
        repack_values = compile_evaluator(self.repack_slice, "REPACK_U8_M2")
        experts_values = compile_evaluator(self.experts_slice, "EXPERTS_U4_M2")
        for (name, env_val, expected), got_r, got_e in zip(
            SEMANTIC_CASES, repack_values, experts_values
        ):
            with self.subTest(case=name, env=env_val):
                self.assertEqual(got_r, expected, f"REPACK env={env_val!r}")
                self.assertEqual(got_e, expected, f"EXPERTS env={env_val!r}")
                self.assertEqual(got_r, got_e, f"双站点不一致 env={env_val!r}")
        # 非正/非法静默回落 2048 为当前锁定语义 (注释显式标明, 见 docstring):
        # zero/negative/alpha/trailing_* 诸例期望同为缺省 2048 且无 abort,
        # 是否收紧 fail-closed 待产品裁决, 本测试不改源码、不主张收紧。

    # ---- 核查项 3: 双站点解析切片内无 abort ----
    def test_no_abort_in_slices(self):
        for label, sl in (("REPACK_U8_M2", self.repack_slice),
                          ("EXPERTS_U4_M2", self.experts_slice)):
            with self.subTest(site=label):
                self.assertEqual(
                    sl.count("std::abort()"), EXPECTED_ABORT_PER_SLICE,
                    f"{label}: 解析切片内 std::abort() 现场基线应为 0",
                )
                self.assertEqual(
                    sl.count("abort"), 0,
                    f"{label}: 解析切片内 abort 字面出现次数应为 0",
                )

    # ---- 核查项 4: 消费点 (use_m2 路由) 与无裸 getenv 直读 ----
    def test_consumption_points(self):
        self.assertEqual(
            self.repack_src.count(REPACK_USE_M2_LINE_TEXT), 1,
            "REPACK use_m2 消费行应恰 1 处 (值经 u8_m2_min 参与路由)",
        )
        self.assertEqual(
            self.experts_src.count(EXPERTS_USE_M2_LINE_TEXT), 1,
            "EXPERTS use_m2 消费行应恰 1 处 (值经 imma_musa_u4_direct_m2_min() 参与路由)",
        )
        self.assertEqual(
            line_of(self.repack_src, REPACK_USE_M2_LINE_TEXT, "REPACK_USE_M2"),
            REPACK_USE_M2_LINE, "REPACK use_m2 行号漂移",
        )
        self.assertEqual(
            line_of(self.experts_src, EXPERTS_USE_M2_LINE_TEXT, "EXPERTS_USE_M2"),
            EXPERTS_USE_M2_LINE, "EXPERTS use_m2 行号漂移",
        )
        # 无绕过两解析的裸 getenv 直读已由总计数基线证明 (test_..._count):
        # 两源文件内该 env 的 std::getenv 恰 2 处, 与两解析切片内各 1 处对应。

    # ---- 核查项 5: 变异体须被杀 (内存切片替换, 编译求值判红) ----
    def _assert_mutant_killed(self, rule_id, base_slice, mutated_slice, label):
        self.assertNotEqual(
            base_slice, mutated_slice, f"{rule_id}: 变异未改变切片 (空转变异)"
        )
        values = compile_evaluator(mutated_slice, f"{label}:{rule_id}")
        mismatches = [
            (name, env_val, expected, got)
            for (name, env_val, expected), got in zip(SEMANTIC_CASES, values)
            if got != expected
        ]
        self.assertTrue(
            mismatches,
            f"{rule_id} ({label}) 未被杀: 变异后语义表与期望全同 (空转)",
        )
        return mismatches

    def test_mutants_killed(self):
        guard_line = r"if (end == v || *end != '\0' || parsed <= 0) return 2048;"
        mutants = [
            # (规则 ID, 基准切片, 变异切片函数, 站点标签)
            (
                "M2_DEFAULT_FLIP_REPACK_2048_TO_4096",
                self.repack_slice,
                lambda s: s.replace("return 2048;", "return 4096;"),
                "REPACK_U8_M2",
            ),
            (
                "M2_DEFAULT_FLIP_EXPERTS_2048_TO_4096",
                self.experts_slice,
                lambda s: s.replace("return 2048;", "return 4096;"),
                "EXPERTS_U4_M2",
            ),
            (
                "M2_LOW_CLAMP_32_TO_64_REPACK",
                self.repack_slice,
                lambda s: s.replace(
                    "if (parsed < 32) return 32;", "if (parsed < 64) return 64;"
                ),
                "REPACK_U8_M2",
            ),
            (
                "M2_HIGH_CLAMP_131072_TO_32768_EXPERTS",
                self.experts_slice,
                lambda s: s.replace(
                    "if (parsed > 131072) return 131072;",
                    "if (parsed > 32768) return 32768;",
                ),
                "EXPERTS_U4_M2",
            ),
            (
                "M2_TRAILING_GUARD_DELETE_REPACK",
                self.repack_slice,
                lambda s: s.replace(
                    guard_line,
                    r"if (end == v || parsed <= 0) return 2048;",
                ),
                "REPACK_U8_M2",
            ),
        ]
        for rule_id, base_slice, mutate, label in mutants:
            with self.subTest(rule=rule_id):
                mutated = mutate(base_slice)
                mismatches = self._assert_mutant_killed(
                    rule_id, base_slice, mutated, label
                )
                # 尾随垃圾守卫删除须由 4096x/64x 区分用例判红
                if rule_id == "M2_TRAILING_GUARD_DELETE_REPACK":
                    hit = {m[0] for m in mismatches}
                    self.assertTrue(
                        hit & {"trailing_x_4096_guard_witness",
                               "trailing_x_64_guard_witness"},
                        f"{rule_id}: 应由尾随垃圾区分用例判红, 实命中 {sorted(hit)}",
                    )

    def test_stripped_slice_evaluator_red(self):
        # 剥离负例: 删任一站点解析 (空切片) 后评估器必须判红, 不得空转放行。
        for label, sl in (("REPACK_U8_M2", self.repack_slice),
                          ("EXPERTS_U4_M2", self.experts_slice)):
            with self.subTest(site=label):
                with self.assertRaises(AssertionError):
                    compile_evaluator("", f"{label}:STRIPPED")
                # 非空但无本 env getenv 的切片同样不得被当作已锁解析放行:
                foreign = sl.replace("HERD_MUSA_DENSE_M2_MIN_N",
                                       "HERD_MUSA_U4_DIRECT_M4_MIN")
                with self.assertRaises(AssertionError):
                    values = compile_evaluator(foreign, f"{label}:FOREIGN_ENV")
                    for (name, _e, expected), got in zip(SEMANTIC_CASES, values):
                        self.assertEqual(
                            got, expected,
                            f"{name}: 异 env 切片不应逐项命中本语义表",
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
