#!/usr/bin/env python3
"""Wave X43 静态合同: HERD_MUSA_TP2_DENSE 缺省语义锁定 (QA, 只锁当前语义)。

现场锚 (2026-12-17 grep/read 复核, 解析点唯一站点; 行号以开工时现场为准,
并发写远区段致 md5 漂移时只更新行号期望, 不得据此停建):
  features/grouped-moe/src/seams.cpp:1393-1396 (开工 md5
  a1d6c0ffa5207f5686e02339c92e822b; 该文件开工时已有既有改动 `M`, 本域只读):
      static const bool tp2_dense_on = [] {
          const char* v = std::getenv("HERD_MUSA_TP2_DENSE");
          return v && v[0] == '1';
      }();
  判定形态 (当前锁定语义, 以编译截取真解析体实测为准): 松散首字符 + 静默回落。
    - 仅看 v[0] 是否为 '1', 无 v[1]=='\\0' 尾校验 ("10"/"1abc" 同判 ON);
    - 无 abort、无具名 stderr 拒绝: unset/""/一切首字符非 '1' 的值一律回落
      false (退出码恒 0, stderr 恒空), 不存在非法值拒绝路径;
    - 解析体位于 `#if defined(__MUSA_BUILD__)` 分支内 (非 MUSA 构建该 dense
      切分整路关闭, 本合同只锁 MUSA 分支的解析语义)。
  消费点: seams.cpp:1405 `const bool use_tp2 = tp2_dense_on && ...` 首项合取
  (全文带引号精确 getenv 恰 1 处): 仅当 tp2_dense_on 为真且 tp2_enabled、
  非 split 的 GPU0、形状门槛、min_bytes 与 runtime 初始化齐备才走 TP2 dense
  列切分; 缺省 OFF 保持本地 dense 路径 (一句话锁定, 不验真机执行)。

本文件只锁: 解析点存在与计数基线 (seams.cpp 内带引号全名 getenv 恰 1 处)、
逐字字面锚、编译截取真解析体的语义表、非法值静默回落基线 (abort 计数 0)、
消费门控比较式。明确不验真机性能/精度, 不主张收紧校验或翻转缺省
(是否收紧 fail-closed 待产品裁决, 非正值静默回落 false 是当前锁定语义)。

合同分工 (env 名精确不同, 禁止混写; 计数一律用带引号全名, 防
HERD_MUSA_TP2 子串误计更长 env):
  - HERD_MUSA_TP2_DENSE_MIN_MIB (seams.cpp:1398 邻居数值解析, 静默回落 4 MiB):
    由 musa_wave_x43_tp2_dense_min_mib_default_test.py 锁定; 本文件只在切片
    隔离负锚中断言不混入其解析, 不锁其数值语义。
  - HERD_MUSA_TP2 (使能开关, 解析在 musa_tp2.hip tp2_enabled_by_env):
    由 musa_wave_x43_tp2_default_test.py 锁定; HERD_MUSA_TP2_WIRE (线格式,
    musa_tp2.hip) 由 musa_wave_x43_tp2_wire_default_test.py 锁定; 二者相邻
    但独立, 本文件不混写、不锁其语义。
去重盘点来源 (落盘前复核 tests/): 带引号精确名 "HERD_MUSA_TP2_DENSE" 仅见
musa_wave_x43_tp2_dense_min_mib_default_test.py:273 的 assertNotIn 与 :384
的 env 名单; musa_wave_x43_tp2_default_test.py:31 与
musa_wave_x43_tp2_wire_default_test.py:16 仅 docstring 裸名提及。无既有测试
同时断言缺省/合法分支语义且含翻转缺省变异体, 故不算已锁, 本域新建。
被测源码只读; 变异只限内存解析切片副本。
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TEST_FILE = Path(__file__).resolve()
REPO_ROOT = TEST_FILE.parents[3]
SEAMS_PATH = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

ENV_NAME = "HERD_MUSA_TP2_DENSE"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_TP2_DENSE")'

# 现场基线: seams.cpp 内该精确 getenv 字符串恰 1 处; tp2_dense_on 恰 2 处
# (声明 1 + 消费比较 1); 解析切片内 abort 恰 0。
EXPECTED_GETENV_TOTAL = 1
EXPECTED_TP2_DENSE_ON_TOTAL = 2
EXPECTED_ABORT_PER_SLICE = 0

# 现场行号 (1-based): 声明行 / getenv 行 / 消费比较行。
DECL_LINE = 1393
GETENV_LINE = 1394
CONSUME_LINE = 1405
CONSUME_LINE_TEXT_PREFIX = "const bool use_tp2 = tp2_dense_on &&"

START_MARKER = "static const bool tp2_dense_on = [] {"

# 逐字形态锚 (限定解析切片内)。现场为松散首字符形态: 无尾校验、无 strcmp、
# 无 abort/具名拒绝; 负锚同样写死 (出现即形态漂移, 测试判红)。
LITERAL_ANCHORS = [
    'const char* v = std::getenv("HERD_MUSA_TP2_DENSE");',
    "return v && v[0] == '1';",
]
NEGATIVE_ANCHORS = [
    "v[1]",
    "std::abort()",
    "FATAL",
    "strcmp",
]

# (用例名, env 值或 None=unset, 期望 bool)。
# 形态注记 (当前锁定语义): 仅首字符 '1' 判 ON ("10"/"1abc" 同 ON, 无尾校验);
# unset/""/"0"/"00"/"0x"/"abc"/" 1"/"true"/"2" 一律静默回落 false。
SEMANTIC_CASES = [
    ("unset", None, False),
    ("empty", "", False),
    ("zero", "0", False),
    ("double_zero", "00", False),
    ("zero_x", "0x", False),
    ("one", "1", True),
    ("one_zero_10_no_tail_check", "10", True),
    ("one_abc_1abc_no_tail_check", "1abc", True),
    ("alpha_abc", "abc", False),
    ("leading_space_1", " 1", False),
    ("true_word", "true", False),
    ("two", "2", False),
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
    """切片内截取 lambda 表达式原文 (`[] {...}`, 无参数括号), 供编译求值。"""
    lstart = slice_text.find("[]")
    assert lstart != -1, f"{label}: 切片内未找到 lambda 头 []"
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
        elif ch == "/" and i + 1 < n and text_i_is_comment_start_helper(i, slice_text):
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


def text_i_is_comment_start_helper(i: int, s: str) -> bool:
    return i + 1 < len(s) and s[i + 1] == "/"


def line_of(source: str, needle: str, label: str) -> int:
    idx = source.find(needle)
    assert idx != -1, f"{label}: 未找到 {needle!r}"
    return source.count("\n", 0, idx) + 1


def compile_evaluator(slice_text: str, label: str) -> list:
    """编译截取真解析 lambda 并对 SEMANTIC_CASES 逐项求值, 返回 bool 列表。

    env 值经字符串字面量嵌入 harness, None 表示 unsetenv; 输出为 %d (1/0)。
    子进程 rc 非 0 或 stderr 非空即断言失败 (非法值静默回落须 rc=0 且无输出)。
    """
    gxx = shutil.which("g++")
    assert gxx, "compile_evaluator: 本机无 g++, 无法编译截取真解析体"
    lambda_text = extract_lambda_text(slice_text, label)
    case_lines = []
    for _name, env_val, _expected in SEMANTIC_CASES:
        if env_val is None:
            case_lines.append('    ::unsetenv("HERD_MUSA_TP2_DENSE");')
        else:
            escaped = env_val.replace("\\", "\\\\").replace('"', '\\"')
            case_lines.append(
                '    ::setenv("HERD_MUSA_TP2_DENSE", "' + escaped + '", 1);'
            )
        case_lines.append('    std::printf("%d\\n", parser() ? 1 : 0);')
    harness = (
        "#include <cstddef>\n#include <cstdio>\n#include <cstdlib>\n"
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
        assert built.stderr == "", f"{label}: 编译告警非空:\n{built.stderr}"
        ran = subprocess.run(
            [str(exe)], capture_output=True, text=True, timeout=60
        )
        assert ran.returncode == 0, (
            f"{label}: 求值运行失败 rc={ran.returncode} stderr={ran.stderr!r}"
        )
        assert ran.stderr == "", f"{label}: 求值 stderr 应空, 实为 {ran.stderr!r}"
    values = [tok == "1" for tok in ran.stdout.split()]
    assert len(values) == len(SEMANTIC_CASES), (
        f"{label}: 求值输出 {len(values)} 项, 期望 {len(SEMANTIC_CASES)} 项"
    )
    return values


class Tp2DenseDefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seams_src = SEAMS_PATH.read_text(encoding="utf-8")
        cls.slice = extract_slice(cls.seams_src, START_MARKER, "TP2_DENSE")

    # ---- 核查项 1: 解析点存在、计数与逐字形态 ----
    def test_getenv_anchor_count_and_site_lines(self):
        self.assertEqual(
            self.seams_src.count(GETENV_ANCHOR), EXPECTED_GETENV_TOTAL,
            f"seams.cpp 内 getenv({ENV_NAME!r}) 应恰 {EXPECTED_GETENV_TOTAL} 处",
        )
        self.assertEqual(
            self.seams_src.count(f'"{ENV_NAME}"'), EXPECTED_GETENV_TOTAL,
            "带引号全名计数应与 getenv 计数一致 (此处恰 1)",
        )
        self.assertEqual(
            line_of(self.seams_src, GETENV_ANCHOR, "GETENV"),
            GETENV_LINE, "getenv 行号漂移 (并发写远区段时先更新期望)",
        )
        self.assertEqual(
            line_of(self.seams_src, START_MARKER, "DECL"),
            DECL_LINE, "声明行号漂移 (并发写远区段时先更新期望)",
        )
        # 带引号全名计数域纪律: 裸 HERD_MUSA_TP2 在 seams.cpp 内不应冒充本 env
        # (其解析在 musa_tp2.hip); 本 env 仅靠全名锁定, 不用子串计数。
        self.assertEqual(
            self.seams_src.count('"HERD_MUSA_TP2"'), 0,
            "seams.cpp 内带引号裸 HERD_MUSA_TP2 基线应为 0 (防子串误计)",
        )

    def test_literal_anchors_per_slice(self):
        for anchor in LITERAL_ANCHORS:
            with self.subTest(anchor=anchor):
                self.assertEqual(
                    self.slice.count(anchor), 1,
                    f"字面锚应恰 1 次: {anchor!r}",
                )
        for anchor in NEGATIVE_ANCHORS:
            with self.subTest(neg_anchor=anchor):
                self.assertEqual(
                    self.slice.count(anchor), 0,
                    f"负锚不应出现 (现场松散形态无此件): {anchor!r}",
                )
        # 切片纪律: 本 env 切片不得混入相邻独立 env 的解析。
        self.assertNotIn('"HERD_MUSA_TP2_DENSE_MIN_MIB"', self.slice,
                         "切片混入 TP2_DENSE_MIN_MIB 数值解析, 边界被穿透")
        self.assertNotIn("HERD_MUSA_TP2_WIRE", self.slice)
        self.assertNotIn("HERD_MUSA_SYM_TP2", self.slice)

    # ---- 核查项 2/3: 语义表 (编译截取真解析体求值) 与非法回落基线 ----
    def test_compiled_semantics(self):
        values = compile_evaluator(self.slice, "TP2_DENSE")
        for (name, env_val, expected), got in zip(SEMANTIC_CASES, values):
            with self.subTest(case=name, env=env_val):
                self.assertEqual(
                    got, expected,
                    f"env={env_val!r} 期望 {expected} (松散首字符形态)",
                )
        # 非法值静默回落 false 为当前锁定语义 (注释显式标明, 见 docstring):
        # unset/empty/zero/alpha/leading-space 诸例期望同为缺省 false 且编译
        # 求值子进程 rc=0、stderr 空 (compile_evaluator 内断言), 从不 abort;
        # 是否收紧 fail-closed 待产品裁决, 本测试不改源码、不主张收紧。

    def test_no_abort_in_slice(self):
        self.assertEqual(
            self.slice.count("std::abort()"), EXPECTED_ABORT_PER_SLICE,
            "解析切片内 std::abort() 现场基线应为 0 (静默回落形态)",
        )
        self.assertEqual(
            self.slice.count("abort"), 0,
            "解析切片内 abort 字面出现次数应为 0",
        )

    # ---- 核查项 4: 消费点门控比较式 (一句话锁定, 不验执行) ----
    def test_consumption_point(self):
        self.assertEqual(
            self.seams_src.count("tp2_dense_on"), EXPECTED_TP2_DENSE_ON_TOTAL,
            "tp2_dense_on 应恰 2 处 (声明 1 + 消费比较 1), 写死防新增隐式消费点",
        )
        self.assertEqual(
            self.seams_src.count(CONSUME_LINE_TEXT_PREFIX), 1,
            "消费比较式应恰 1 处 (值经 tp2_dense_on 首项合取参与 use_tp2 门控)",
        )
        self.assertEqual(
            line_of(self.seams_src, CONSUME_LINE_TEXT_PREFIX, "CONSUME"),
            CONSUME_LINE, "消费比较行号漂移",
        )
        # 路径归属一句话: tp2_dense_on 为真 (且 tp2_enabled_by_env、
        # !split_、device==0、形状门槛、>= tp2_dense_min_bytes、
        # tp2_init_runtime() 齐备) 才走 TP2 dense 列切分; 缺省 OFF 保持本地
        # dense 路径 (seams.cpp:1405-1411 同块), 不验真机执行。

    # ---- 核查项 5: 变异体须被杀 (内存切片替换, 编译求值判红) ----
    def _assert_mutant_killed(self, rule_id, mutated_slice):
        self.assertNotEqual(
            self.slice, mutated_slice, f"{rule_id}: 变异未改变切片 (空转变异)"
        )
        values = compile_evaluator(mutated_slice, rule_id)
        mismatches = [
            (name, env_val, expected, got)
            for (name, env_val, expected), got in zip(SEMANTIC_CASES, values)
            if got != expected
        ]
        self.assertTrue(
            mismatches,
            f"{rule_id} 未被杀: 变异后语义表与期望全同 (空转)",
        )
        return mismatches

    def test_clean_slice_no_false_positive(self):
        # 干净副本 (原样切片) 须全表零假阳, 否则下述变异判红无意义。
        values = compile_evaluator(self.slice, "TP2_DENSE:CLEAN")
        self.assertEqual(
            values, [expected for _name, _env, expected in SEMANTIC_CASES],
            "干净副本语义表应与期望全同 (零假阳)",
        )

    def test_mutants_killed(self):
        return_line = "return v && v[0] == '1';"
        mutants = [
            # (规则 ID, 变异函数, 预期区分用例集)
            (
                "TP2DENSE_DEFAULT_FLIP_UNSET_TRUE",
                lambda s: s.replace(
                    return_line, "return !v || v[0] == '1';"
                ),
                {"unset"},
            ),
            (
                "TP2DENSE_CHAR_FLIP_1_TO_0",
                lambda s: s.replace("v[0] == '1'", "v[0] == '0'"),
                {"one", "zero", "one_zero_10_no_tail_check",
                 "one_abc_1abc_no_tail_check"},
            ),
            (
                "TP2DENSE_STRICT_TAIL_INTRODUCED",
                lambda s: s.replace(
                    return_line,
                    "return v && v[0] == '1' && v[1] == '\\0';",
                ),
                {"one_zero_10_no_tail_check", "one_abc_1abc_no_tail_check"},
            ),
            (
                "TP2DENSE_FALLBACK_PREDICATE_NOT_ZERO",
                lambda s: s.replace("v[0] == '1'", "v[0] != '0'"),
                {"empty", "alpha_abc", "leading_space_1", "true_word", "two"},
            ),
        ]
        for rule_id, mutate, witness in mutants:
            with self.subTest(rule=rule_id):
                mismatches = self._assert_mutant_killed(rule_id, mutate(self.slice))
                hit = {m[0] for m in mismatches}
                self.assertTrue(
                    hit & witness,
                    f"{rule_id}: 应由区分用例 {sorted(witness)} 判红, 实命中 {sorted(hit)}",
                )

    def test_stripped_slice_evaluator_red(self):
        # 剥离负例: 删解析体 (空切片) 后评估器必须判红, 不得空转放行。
        with self.assertRaises(AssertionError):
            compile_evaluator("", "TP2_DENSE:STRIPPED")
        # 非空但异 env 的切片同样不得逐项命中本语义表:
        foreign = self.slice.replace(
            "HERD_MUSA_TP2_DENSE", "HERD_MUSA_TP2_DENSE_MIN_MIB"
        )
        self.assertNotEqual(foreign, self.slice)
        with self.assertRaises(AssertionError):
            values = compile_evaluator(foreign, "TP2_DENSE:FOREIGN_ENV")
            for (name, _e, expected), got in zip(SEMANTIC_CASES, values):
                self.assertEqual(
                    got, expected,
                    f"{name}: 异 env 切片不应逐项命中本语义表",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
