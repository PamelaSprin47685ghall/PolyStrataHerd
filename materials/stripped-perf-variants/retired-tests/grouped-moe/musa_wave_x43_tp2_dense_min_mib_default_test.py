#!/usr/bin/env python3
"""Wave X43 静态合同: HERD_MUSA_TP2_DENSE_MIN_MIB 缺省/下限语义锁定 (QA)。

现场锚 (2026-12-17 grep/read 复核, 解析点唯一站点):
  features/grouped-moe/src/seams.cpp:1397-1401 (开工 md5 5f68e62e0666f8bc2728e70020dbada2;
  并发 dev 在写 ~:5766 远区段, 行号若漂移须先更新本文件期望行号再判红):
      static const size_t tp2_dense_min_bytes = [] {
          const char* v = std::getenv("HERD_MUSA_TP2_DENSE_MIN_MIB");
          const int mib = (v && std::atoi(v) >= 1) ? std::atoi(v) : 4;
          return size_t(mib) << 20;
      }();
  判定形态 (当前锁定语义, 以编译截取真解析体实测为准):
    - 解析方式: std::atoi 前导整数解析, 无尾随字符校验 ("12abc" -> 12),
      前导空白被 atoi 跳过 (" 64" -> 64);
    - 静默回落: unset/""/"0"/负数/"abc" (atoi<1) 一律回落缺省 4 MiB, 无 abort、
      无具名 stderr 拒绝 (退出码恒 0);
    - 无上限钳制: "999999" 原样通过为 999999 MiB (>>20 移位后 size_t 字节界), 本 env
      不存在钳界字面; 唯一界是下限门槛 `std::atoi(v) >= 1`;
    - 返回值是字节界 size_t(mib) << 20, 语义表逐项锁定字节值 (= MiB*1048576)。
  消费点: seams.cpp:1410 `(full_repack_bytes >= tp2_dense_min_bytes) &&` 参与
  use_tp2 门控 (tp2_dense_on && tp2_enabled_by_env() && ... 全块见 :1405-1411):
  仅当整包重排字节 >= 该界且其余 TP2 前提齐备才走 TP2 dense 切分; 各档只锁
  门控比较式存在性与一句话路径归属, 不验真机执行。

本文件只锁: 解析点存在与计数基线 (seams.cpp 内带引号全名 getenv 恰 1 处)、
逐字字面锚、编译截取真解析体的数值语义表、非法值静默回落基线 (abort 计数 0)、
消费比较式。明确不验真机性能/精度, 不主张改缺省 4、改下限门槛或收紧为
fail-closed (是否收紧待产品裁决, 非正/非法静默回落 4 是当前锁定语义)。

合同分工 (env 名精确不同, 禁止混写; 计数一律用带引号全名, 防
HERD_MUSA_TP2 子串误计更长 env — 本 env 全名以 _MIN_MIB 结尾, seams.cpp 内
带引号全名计数 1; 裸 TP2 在本文件计数 0):
  - HERD_MUSA_TP2_DENSE (seams.cpp:1394 邻居 bool 开关, v[0]=='1' 形态):
    与本 env 同文件相邻但独立; 落盘前盘点 tests/ 内无带引号精确名锁定,
    仅 musa_wave_x43_tp2_default_test.py 与 musa_wave_x43_tp2_wire_default_test.py
    有裸名提及, 本文件不锁其语义。
  - HERD_MUSA_TP2 (使能开关, 解析在 musa_tp2.hip, 由
    musa_wave_x43_tp2_default_test.py 锁定) 与 HERD_MUSA_TP2_WIRE (线格式,
    由 musa_wave_x43_tp2_wire_default_test.py 锁定) 相邻但独立, 本文件不混写。
去重结论 (落盘前复核): tests/ 域带引号精确名与裸名
HERD_MUSA_TP2_DENSE_MIN_MIB 提及均为 0, tp2_dense_min_bytes 亦无提及;
src/ 域仅 seams.cpp:1398 一站点. 无既有测试同时断言缺省/合法语义且含翻转
变异体, 故不算已锁, 本域新建. 被测源码只读 (开工时 seams.cpp 已有既有改动,
_md5 如上, 本域不修改它); 变异只限内存解析切片副本.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TEST_FILE = Path(__file__).resolve()
REPO_ROOT = TEST_FILE.parents[3]
SEAMS_PATH = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

ENV_NAME = "HERD_MUSA_TP2_DENSE_MIN_MIB"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_TP2_DENSE_MIN_MIB")'

# 现场基线: seams.cpp 内该精确 getenv 字符串恰 1 处; 解析切片内 abort 恰 0。
EXPECTED_GETENV_TOTAL = 1
EXPECTED_ABORT_PER_SLICE = 0

# 现场行号 (1-based): getenv 行 / 消费比较行。
GETENV_LINE = 1398
CONSUME_LINE = 1410
CONSUME_LINE_TEXT = "(full_repack_bytes >= tp2_dense_min_bytes) &&"

START_MARKER = "static const size_t tp2_dense_min_bytes = [] {"

# 逐字形态锚 (限定解析切片内)。注意: 现场无 strtol、无尾随校验、无钳界字面,
# 下列负锚同样写死 (出现即形态漂移, 测试判红)。
LITERAL_ANCHORS = [
    'const char* v = std::getenv("HERD_MUSA_TP2_DENSE_MIN_MIB");',
    "const int mib = (v && std::atoi(v) >= 1) ? std::atoi(v) : 4;",
    "return size_t(mib) << 20;",
]
NEGATIVE_ANCHORS = [
    "std::strtol",
    "std::abort()",
    "FATAL",
]

MIB = 1 << 20

# (用例名, env 值或 None=unset, 期望 MiB)。期望字节 = MiB << 20, 在断言处换算。
# 形态注记 (以编译求值为准的当前锁定语义):
#   unset/""/"0"/"-5"/"abc" -> atoi 缺失或 <1 -> 静默回落 4;
#   "12abc" -> atoi 吃前导 12, 无尾随校验 -> 12 (与严格 strtol 形态的区分锚);
#   "999999" -> 无上限钳制 -> 999999 (与加钳变异体的区分锚)。
SEMANTIC_CASES = [
    ("unset", None, 4),
    ("empty", "", 4),
    ("zero", "0", 4),
    ("val1", "1", 1),
    ("val4_explicit_default", "4", 4),
    ("val64", "64", 64),
    ("val512", "512", 512),
    ("huge_999999_no_upper_clamp", "999999", 999999),
    ("negative_minus5", "-5", 4),
    ("trailing_12abc_no_tail_check", "12abc", 12),
    ("alpha_abc", "abc", 4),
    ("leading_space_64", " 64", 64),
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
    """编译截取真解析 lambda 并对 SEMANTIC_CASES 逐项求值, 返回字节值列表。

    env 值经字符串字面量嵌入 harness, None 表示 unsetenv; 输出为 %zu 字节界。
    """
    gxx = shutil.which("g++")
    assert gxx, "compile_evaluator: 本机无 g++, 无法编译截取真解析体"
    lambda_text = extract_lambda_text(slice_text, label)
    case_lines = []
    for _name, env_val, _expected in SEMANTIC_CASES:
        if env_val is None:
            case_lines.append('    ::unsetenv("HERD_MUSA_TP2_DENSE_MIN_MIB");')
        else:
            escaped = env_val.replace("\\", "\\\\").replace('"', '\\"')
            case_lines.append(
                '    ::setenv("HERD_MUSA_TP2_DENSE_MIN_MIB", "' + escaped + '", 1);'
            )
        case_lines.append('    std::printf("%zu\\n", parser());')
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
        ran = subprocess.run(
            [str(exe)], capture_output=True, text=True, timeout=60
        )
        assert ran.returncode == 0, f"{label}: 求值运行失败 rc={ran.returncode}"
    values = [int(tok) for tok in ran.stdout.split()]
    assert len(values) == len(SEMANTIC_CASES), (
        f"{label}: 求值输出 {len(values)} 项, 期望 {len(SEMANTIC_CASES)} 项"
    )
    return values


class Tp2DenseMinMibDefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seams_src = SEAMS_PATH.read_text(encoding="utf-8")
        cls.slice = extract_slice(cls.seams_src, START_MARKER, "TP2_DENSE_MIN_MIB")

    # ---- 核查项 1: 解析点存在、计数与逐字形态 ----
    def test_getenv_anchor_count_and_site_line(self):
        self.assertEqual(
            self.seams_src.count(GETENV_ANCHOR), EXPECTED_GETENV_TOTAL,
            f"seams.cpp 内 getenv({ENV_NAME!r}) 应恰 {EXPECTED_GETENV_TOTAL} 处",
        )
        self.assertEqual(
            line_of(self.seams_src, GETENV_ANCHOR, "GETENV"),
            GETENV_LINE, "getenv 行号漂移 (并发写远区段时先更新期望)",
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
                    f"负锚不应出现 (现场形态无此件): {anchor!r}",
                )
        # 切片纪律: 本 env 切片不得混入相邻独立 env 的解析。
        self.assertNotIn('"HERD_MUSA_TP2_DENSE"', self.slice,
                         "切片混入 TP2_DENSE 开关解析, 边界被穿透")
        self.assertNotIn("HERD_MUSA_TP2_WIRE", self.slice)
        self.assertNotIn("HERD_MUSA_SYM_TP2", self.slice)

    # ---- 核查项 2/3: 语义表 (编译截取真解析体求值) 与非法回落基线 ----
    def test_compiled_semantics(self):
        values = compile_evaluator(self.slice, "TP2_DENSE_MIN_MIB")
        for (name, env_val, expected_mib), got in zip(SEMANTIC_CASES, values):
            with self.subTest(case=name, env=env_val):
                self.assertEqual(
                    got, expected_mib * MIB,
                    f"env={env_val!r} 期望字节界 {expected_mib}<<20",
                )
        # 非正/非法静默回落 4 MiB 为当前锁定语义 (注释显式标明, 见 docstring):
        # unset/empty/zero/negative/alpha 诸例期望同为缺省 4<<20 且编译求值
        # 子进程 rc=0 (compile_evaluator 内断言), 无 abort/具名 stderr;
        # 是否收紧 fail-closed 待产品裁决, 本测试不改源码、不主张收紧。

    def test_no_abort_in_slice(self):
        self.assertEqual(
            self.slice.count("std::abort()"), EXPECTED_ABORT_PER_SLICE,
            "解析切片内 std::abort() 现场基线应为 0",
        )
        self.assertEqual(
            self.slice.count("abort"), 0,
            "解析切片内 abort 字面出现次数应为 0",
        )

    # ---- 核查项 4: 消费点门控比较式 (一句话锁定, 不验执行) ----
    def test_consumption_point(self):
        self.assertEqual(
            self.seams_src.count(CONSUME_LINE_TEXT), 1,
            "消费比较式应恰 1 处 (值经 tp2_dense_min_bytes 参与 use_tp2 门控)",
        )
        self.assertEqual(
            line_of(self.seams_src, CONSUME_LINE_TEXT, "CONSUME"),
            CONSUME_LINE, "消费比较行号漂移",
        )
        # 路径归属一句话: full_repack_bytes >= tp2_dense_min_bytes 与
        # tp2_dense_on/tp2_enabled_by_env 等前提合取决定 use_tp2 (seams.cpp:1405-1411),
        # 满足才走 TP2 dense 列切分, 否则保持本地 dense 路径。

    # ---- 核查项 5: 变异体须被杀 (内存切片替换, 编译求值判红) ----
    def _assert_mutant_killed(self, rule_id, mutated_slice):
        self.assertNotEqual(
            self.slice, mutated_slice, f"{rule_id}: 变异未改变切片 (空转变异)"
        )
        values = compile_evaluator(mutated_slice, rule_id)
        mismatches = [
            (name, env_val, expected_mib * MIB, got)
            for (name, env_val, expected_mib), got in zip(SEMANTIC_CASES, values)
            if got != expected_mib * MIB
        ]
        self.assertTrue(
            mismatches,
            f"{rule_id} 未被杀: 变异后语义表与期望全同 (空转)",
        )
        return mismatches

    def test_mutants_killed(self):
        parse_line = "const int mib = (v && std::atoi(v) >= 1) ? std::atoi(v) : 4;"
        mutants = [
            # (规则 ID, 变异函数, 预期区分用例集)
            (
                "TP2MIN_DEFAULT_FLIP_4_TO_8",
                lambda s: s.replace(" : 4;", " : 8;"),
                {"unset", "empty", "zero", "negative_minus5", "alpha_abc"},
            ),
            (
                "TP2MIN_LOWER_GATE_GE1_TO_GE0",
                lambda s: s.replace(
                    "std::atoi(v) >= 1", "std::atoi(v) >= 0"
                ),
                {"zero", "empty", "alpha_abc"},
            ),
            (
                "TP2MIN_UPPER_CLAMP_INTRODUCED_512",
                lambda s: s.replace(
                    "return size_t(mib) << 20;",
                    "return size_t(mib > 512 ? 512 : mib) << 20;",
                ),
                {"huge_999999_no_upper_clamp"},
            ),
            (
                "TP2MIN_STRICT_TAIL_STRTOL",
                lambda s: s.replace(
                    parse_line,
                    "char* endp = nullptr; "
                    "const long pv = v ? std::strtol(v, &endp, 10) : 0; "
                    "const int mib = (v && endp != v && *endp == '\\0' && pv >= 1) "
                    "? int(pv) : 4;",
                ),
                {"trailing_12abc_no_tail_check"},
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
            compile_evaluator("", "TP2_DENSE_MIN_MIB:STRIPPED")
        # 非空但异 env 的切片同样不得逐项命中本语义表:
        foreign = self.slice.replace(
            "HERD_MUSA_TP2_DENSE_MIN_MIB", "HERD_MUSA_TP2_DENSE"
        )
        with self.assertRaises(AssertionError):
            values = compile_evaluator(foreign, "TP2_DENSE_MIN_MIB:FOREIGN_ENV")
            for (name, _e, expected_mib), got in zip(SEMANTIC_CASES, values):
                self.assertEqual(
                    got, expected_mib * MIB,
                    f"{name}: 异 env 切片不应逐项命中本语义表",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
