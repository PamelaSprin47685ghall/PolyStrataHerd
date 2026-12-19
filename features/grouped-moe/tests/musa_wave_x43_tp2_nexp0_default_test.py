#!/usr/bin/env python3
"""Wave X43 静态合同: HERD_MUSA_TP2_NEXP0 缺省/门槛语义锁定 (QA, 只锁当前语义)。

现场锚 (2026-12-17 grep/read 复核; 行号禁止写死, 本文件以逐字文本定位并断言
相对行序, 绝对行号仅在此记录为开工快照):
  features/grouped-moe/src/seams.cpp:2180-2184 (开工 md5
  a1d6c0ffa5207f5686e02339c92e822b; 本域只读该文件, 开工/收尾 md5 对账见
  收尾报告, 漂移只更新此处快照与相对行序期望):
      int n_exp0 = std::min(n_exp / 2, (max_e0 / 4) * 4);
      if (const char* ov = std::getenv("HERD_MUSA_TP2_NEXP0"); ov && std::atoi(ov) >= 16) {
          n_exp0 = std::min(n_exp - 16, std::atoi(ov));
      }
      const int n_exp1 = n_exp - n_exp0;
  判定形态 (数值 atoi 门槛 + 静默回落, 以编译截取真解析切片实测为准):
    - 缺省 (unset): n_exp0 = min(n_exp/2, (max_e0/4)*4)
      (n_exp 向下取半再与 max_e0 的 4 的倍数下限取小; max_e0<16 时缺省
      n_exp0 可 <16, 由下游门控拒绝, 见消费点);
    - getenv 非空且 std::atoi(ov) >= 16 时覆盖:
      n_exp0 = min(n_exp - 16, atoi(ov)) (clamp 保证 GPU1 至少分走 16 expert;
      不受 max_e0 约束, 可越过 max_e0);
    - 其余一切回落缺省公式且无任何拒绝: unset/""/"0"/"15"/负数/"abc"/"0x10"
      (atoi==0 或 <16)、非数字等一律静默回落, 子进程 rc 恒 0、stderr 恒空,
      不存在 abort/具名 fprintf 拒绝路径;
    - atoi 松散形态无尾随校验: "16abc"/"16 "/"16.9" 均按 16 覆盖,
      " 16"/"+16"/"016" 同按十进制 16 覆盖; "999999"/INT_MAX 按
      n_exp-16 clamp。本文件不锁 atoi 溢出 (>=2^31 字面) 的未定义行为,
      用例只到 INT_MAX。
  本文件只锁: 解析切片存在与逐字锚、带引号精确 getenv 计数基线 (限
  grouped seams.cpp)、编译截取真解析切片的语义表 (env 值轴 x n_exp/max_e0
  几何轴)、非法值静默回落基线 (abort/FATAL 计数 0)、消费门控比较式、
  限切片变异体。明确不验真机性能/精度, 不主张收紧 fail-closed 或翻默认:
  松散尾随、<16 静默回落、override 越过 max_e0 均为当前锁定语义, 是否收紧
  待产品裁决, 非本测试立场。

合同分工 (env 名精确不同, 禁止混写; 计数一律用带引号全名
"HERD_MUSA_TP2_NEXP0", 防裸 HERD_MUSA_TP2 子串误计本名及更长名):
  - HERD_MUSA_TP2 (松散首字符使能开关, 解析在 musa_tp2.hip
    tp2_enabled_by_env): 由 musa_wave_x43_tp2_default_test.py 锁定, 本文件
    只锁与其相邻的 TP2 EP 平衡臂内 NEXP0 数值覆盖, 不锁其语义。
  - HERD_MUSA_TP2_DENSE (seams.cpp 松散首字符列切分开关): 由
    musa_wave_x43_tp2_dense_default_test.py 锁定; HERD_MUSA_TP2_WIRE
    (musa_tp2.hip 线格式) 由 musa_wave_x43_tp2_wire_default_test.py 锁定。
    三者相邻但独立, 本文件切片隔离负锚断言不混入其解析。
去重盘点来源 (新建前复核 tests/): 在 features/grouped-moe/tests/ 以带引号
精确名 "HERD_MUSA_TP2_NEXP0" 及裸 TP2_NEXP0 全量检索均 0 命中; 精读
musa_wave_x43_tp2_default_test.py / _dense_default_test.py /
_wire_default_test.py / _dense_min_mib_default_test.py 四文件对 NEXP0
均无断言 (grep 计数 0)。无既有测试同时断言现场缺省、合法分支语义且含
翻转缺省/改门槛变异体, 故不算已锁, 本域新建。被测源码只读; 变异只限
内存解析切片副本。
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TEST_FILE = Path(__file__).resolve()
REPO_ROOT = TEST_FILE.parents[3]
SEAMS_PATH = REPO_ROOT / "features/grouped-moe/src/seams.cpp"

ENV_NAME = "HERD_MUSA_TP2_NEXP0"
QUOTED = '"HERD_MUSA_TP2_NEXP0"'
GETENV_EXACT = 'std::getenv("HERD_MUSA_TP2_NEXP0")'

# 逐字形态锚。缺省行 / getenv 条件行 / 覆盖行 / 下游差值行 / 门控行。
DEFAULT_LINE = "int n_exp0 = std::min(n_exp / 2, (max_e0 / 4) * 4);"
COND_LINE = (
    'if (const char* ov = std::getenv("HERD_MUSA_TP2_NEXP0"); '
    "ov && std::atoi(ov) >= 16) {"
)
OVERRIDE_LINE = "n_exp0 = std::min(n_exp - 16, std::atoi(ov));"
NEXP1_LINE = "const int n_exp1 = n_exp - n_exp0;"
GATE_LINE = "if (ok0 && ok1 && n_exp0 >= 16 && n_exp1 >= 16 && n_exp1 <= max_e1) {"

LITERAL_ANCHORS = [DEFAULT_LINE, COND_LINE, OVERRIDE_LINE]
# 现场无任何拒绝件: 无 abort/FATAL/具名拒绝、无尾随校验 (strcmp/strtol)、无 throw。
NEGATIVE_ANCHORS = ["abort", "FATAL", "strcmp", "strtol", "throw"]

START_MARKER = DEFAULT_LINE
END_MARKER = "\n        const int n_exp1"

# (用例名, env 值或 None=unset, n_exp, max_e0, 期望 n_exp0)。
# 缺省公式: min(n_exp/2, (max_e0/4)*4); 覆盖公式: min(n_exp-16, atoi(ov)) (atoi>=16)。
SEMANTIC_CASES = [
    ("unset_at_default", None, 128, 10000, 64),
    ("empty", "", 128, 10000, 64),
    ("zero", "0", 128, 10000, 64),
    ("fifteen_below_threshold", "15", 128, 10000, 64),
    ("sixteen_at_threshold", "16", 128, 10000, 16),
    ("seventeen", "17", 128, 10000, 17),
    ("minus_one", "-1", 128, 10000, 64),
    ("alpha_abc", "abc", 128, 10000, 64),
    ("sixteen_abc_no_tail_check", "16abc", 128, 10000, 16),
    ("leading_space_16", " 16", 128, 10000, 16),
    ("huge_clamp_to_n_exp_minus_16", "999999", 128, 10000, 112),
    ("int_max_clamp", "2147483647", 128, 10000, 112),
    ("sixteen_at_n32", "16", 32, 10000, 16),
    ("seventeen_clamp_at_n32", "17", 32, 10000, 16),
    ("fifteen_at_n32_fallback", "15", 32, 10000, 16),
    ("unset_at_n32", None, 32, 10000, 16),
    ("unset_max_e0_18_rounds_down_to_16", None, 128, 18, 16),
    ("unset_max_e0_8_below_16", None, 128, 8, 8),
    ("override_bypasses_max_e0", "24", 128, 8, 24),
    ("plus_16", "+16", 128, 10000, 16),
    ("hexlike_0x10_atoi_zero", "0x10", 128, 10000, 64),
    ("sixteen_trailing_space", "16 ", 128, 10000, 16),
    ("sixteen_dot_9_truncates", "16.9", 128, 10000, 16),
    ("leading_zero_016_decimal", "016", 128, 10000, 16),
]

HARNESS = r"""
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
static int probe(int n_exp, int max_e0) {
    (void)max_e0;
__SLICE__
    return n_exp0;
}
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    if (std::strcmp(argv[1], "__UNSET__") == 0) ::unsetenv("HERD_MUSA_TP2_NEXP0");
    else ::setenv("HERD_MUSA_TP2_NEXP0", argv[1], 1);
    std::printf("%d\n", probe(std::atoi(argv[2]), std::atoi(argv[3])));
    return 0;
}
"""


def extract_slice(source: str) -> str:
    """截取缺省赋值行至 n_exp1 行之前 (含 if 覆盖块), 供编译求值。"""
    start = source.find(START_MARKER)
    assert start != -1, f"解析切片起始锚未找到: {START_MARKER!r}"
    end = source.find(END_MARKER, start)
    assert end != -1, "解析切片终止锚 (n_exp1 行) 未找到"
    return source[start : end + 1]


def line_of(source: str, needle: str, label: str) -> int:
    idx = source.find(needle)
    assert idx != -1, f"{label}: 未找到 {needle!r}"
    return source.count("\n", 0, idx) + 1


def compile_and_run(slice_text: str, cases, label: str) -> list:
    """编译截取真解析切片 harness, 对 (值, n_exp, max_e0) 三轴逐项求值。

    返回与 cases 等长的 int 列表。子进程 rc 非 0 或 stderr 非空即断言失败
    (当前语义对一切 env 值静默回落/覆盖, 从不 abort、不写 stderr)。
    """
    gxx = shutil.which("g++")
    assert gxx, "compile_and_run: 本机无 g++, 无法编译截取真解析切片"
    harness = HARNESS.replace("__SLICE__", slice_text)
    results = []
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "harness.cpp"
        exe = Path(td) / "harness"
        src.write_text(harness, encoding="utf-8")
        built = subprocess.run(
            [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
             str(src), "-o", str(exe)],
            capture_output=True, text=True, timeout=120,
        )
        assert built.returncode == 0, (
            f"{label}: 编译截取解析切片失败\n{built.stdout}\n{built.stderr}"
        )
        assert built.stderr == "", f"{label}: 编译告警非空:\n{built.stderr}"
        for case in cases:
            name, env_val, n_exp, max_e0, _expected = case
            arg = "__UNSET__" if env_val is None else env_val
            env = {k: v for k, v in __import__("os").environ.items()
                   if k != "HERD_MUSA_TP2_NEXP0"}
            ran = subprocess.run(
                [str(exe), arg, str(n_exp), str(max_e0)],
                capture_output=True, text=True, env=env, timeout=10,
            )
            assert ran.returncode == 0, (
                f"{label} case={name}: 子进程 rc={ran.returncode} "
                f"stderr={ran.stderr!r}"
            )
            assert ran.stderr == "", (
                f"{label} case={name}: stderr 应空, 实为 {ran.stderr!r}"
            )
            results.append(int(ran.stdout.strip()))
    assert len(results) == len(cases), f"{label}: 输出项数不符"
    return results


class Tp2Nexp0DefaultContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seams_src = SEAMS_PATH.read_text(encoding="utf-8")
        cls.slice = extract_slice(cls.seams_src)

    # ---- 核查项 1: 解析点存在、逐字锚与计数基线 ----
    def test_r1_parse_anchors_counts_and_relative_lines(self):
        for anchor in LITERAL_ANCHORS:
            with self.subTest(anchor=anchor):
                self.assertEqual(
                    self.slice.count(anchor), 1,
                    f"R1_PARSE_ANCHORS: 字面锚应恰 1 次: {anchor!r}",
                )
        # if 块恰一对花括号; std::atoi(ov) 在条件+覆盖各 1 次, 共 2 次写死。
        self.assertEqual(self.slice.count("{"), 1, "R1: 切片 '{' 计数漂移")
        self.assertEqual(self.slice.count("}"), 1, "R1: 切片 '}' 计数漂移")
        self.assertEqual(
            self.slice.count("std::atoi(ov)"), 2,
            "R1: std::atoi(ov) 应恰 2 处 (条件 1 + 覆盖赋值 1)",
        )
        # 带引号精确计数基线 (限 grouped seams.cpp): 本 env 恰 1 处 getenv;
        # 写死以防新增第二解析站点静默混入。裸 TP2 在本文件计 0 (其解析在
        # musa_tp2.hip), 证明带引号全名计数未被子串误计。
        self.assertEqual(self.seams_src.count(QUOTED), 1,
                         "R1: seams.cpp 带引号全名计数应恰 1")
        self.assertEqual(self.seams_src.count(GETENV_EXACT), 1,
                         "R1: seams.cpp 精确 getenv 计数应恰 1")
        self.assertEqual(self.seams_src.count(ENV_NAME), 1,
                         "R1: seams.cpp 裸 env 名计数应恰 1")
        self.assertEqual(self.seams_src.count('"HERD_MUSA_TP2"'), 0,
                         "R1: seams.cpp 带引号裸 HERD_MUSA_TP2 基线应为 0")
        # 相对行序 (禁止写死绝对行号): 缺省行 < getenv 条件行 <= 覆盖行 <
        # n_exp1 行 < 门控行, 且 getenv 行与缺省行相邻 (同块无插入行)。
        ln_default = line_of(self.seams_src, DEFAULT_LINE, "DEFAULT")
        ln_cond = line_of(self.seams_src, COND_LINE, "COND")
        ln_override = line_of(self.seams_src, OVERRIDE_LINE, "OVERRIDE")
        ln_n1 = line_of(self.seams_src, NEXP1_LINE, "NEXP1")
        ln_gate = line_of(self.seams_src, GATE_LINE, "GATE")
        self.assertEqual(ln_cond, ln_default + 1,
                         "R1: getenv 条件行应紧随缺省行 (同块相邻)")
        self.assertEqual(ln_override, ln_cond + 1,
                         "R1: 覆盖行应紧随 getenv 条件行")
        self.assertLess(ln_override, ln_n1, "R1: n_exp1 差值行应在覆盖块之后")
        self.assertLess(ln_n1, ln_gate, "R1: 门控行应在 n_exp1 差值行之后")
        # 切片纪律: 本 env 切片不得混入相邻独立 env 的解析。
        self.assertNotIn("HERD_MUSA_TP2_DENSE", self.slice,
                         "R1: 切片混入 TP2_DENSE 解析, 边界被穿透")
        self.assertNotIn("HERD_MUSA_TP2_WIRE", self.slice,
                         "R1: 切片混入 TP2_WIRE 解析, 边界被穿透")
        self.assertNotIn("HERD_MUSA_SYM_TP2", self.slice,
                         "R1: 切片混入 SYM_TP2 解析, 边界被穿透")

    # ---- 核查项 2/3: 语义表 (编译求值) 与非法静默回落基线 ----
    def test_r2_semantic_table_compiled_from_live_slice(self):
        values = compile_and_run(self.slice, SEMANTIC_CASES, "TP2_NEXP0:CLEAN")
        for (name, env_val, n_exp, max_e0, expected), got in zip(
            SEMANTIC_CASES, values
        ):
            with self.subTest(case=name, env=env_val, n_exp=n_exp, max_e0=max_e0):
                self.assertEqual(
                    got, expected,
                    f"R2_SEMANTIC_TABLE env={env_val!r} n_exp={n_exp} "
                    f"max_e0={max_e0}: 期望 {expected} 实测 {got}",
                )

    def test_r3_illegal_silent_fallback_baseline_zero(self):
        # R3_ILLEGAL_BASELINE: 当前形态无 abort/具名拒绝路径 (计数写死 0);
        # 非法/低值语义由 R2 表逐项锁定为缺省回落 (rc=0/stderr 空在求值器
        # 内断言)。负锚出现任一件即形态漂移, 测试判红。
        for anchor in NEGATIVE_ANCHORS:
            with self.subTest(neg_anchor=anchor):
                self.assertEqual(
                    self.slice.count(anchor), 0,
                    f"R3_ILLEGAL_BASELINE: 切片不应含 {anchor!r}",
                )

    # ---- 核查项 4: 消费点门控 (一句话锁定, 不验执行) ----
    def test_r4_consumer_gate(self):
        # 覆盖路径一句话: atoi>=16 覆盖的 n_exp0 与缺省 n_exp0 共用同一
        # n_exp1 = n_exp - n_exp0 差值, 并经 `ok0 && ok1 && n_exp0 >= 16 &&
        # n_exp1 >= 16 && n_exp1 <= max_e1` 门控才进 TP2 EP 平衡分配;
        # 任一腿不满足 (如缺省 max_e0<16 使 n_exp0<16) 整臂放弃不回退写入。
        self.assertEqual(self.seams_src.count(NEXP1_LINE), 1,
                         "R4_CONSUMER_GATE: n_exp1 差值行应恰 1 处")
        self.assertEqual(self.seams_src.count(GATE_LINE), 1,
                         "R4_CONSUMER_GATE: 门控比较式应恰 1 处")
        self.assertEqual(self.seams_src.count(OVERRIDE_LINE), 1,
                         "R4_CONSUMER_GATE: 覆盖赋值应恰 1 处")


class Tp2Nexp0DefaultMutantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slice = extract_slice(SEAMS_PATH.read_text(encoding="utf-8"))
        cls.baseline = {c[0]: c[4] for c in SEMANTIC_CASES}

    def _assert_mutant_killed(self, rule_id, mutated_slice, witness_names):
        self.assertNotEqual(
            self.slice, mutated_slice, f"{rule_id}: 变异未改变切片 (空转变异)"
        )
        values = compile_and_run(mutated_slice, SEMANTIC_CASES, rule_id)
        mismatches = {
            case[0]: (case[4], got)
            for case, got in zip(SEMANTIC_CASES, values)
            if got != case[4]
        }
        self.assertTrue(
            mismatches,
            f"{rule_id} 未被杀: 变异后语义表与期望全同 (空转)",
        )
        self.assertTrue(
            set(witness_names) & set(mismatches),
            f"{rule_id}: 应由区分用例 {sorted(witness_names)} 判红, "
            f"实命中 {sorted(mismatches)}",
        )
        return mismatches

    def test_clean_slice_no_false_positive(self):
        values = compile_and_run(self.slice, SEMANTIC_CASES, "TP2_NEXP0:CLEAN2")
        self.assertEqual(
            values, [c[4] for c in SEMANTIC_CASES],
            "干净副本语义表应与期望全同 (零假阳)",
        )

    def test_mutants_killed(self):
        mutants = [
            # M1 改缺省: 缺省公式翻为 n_exp-16, unset 用例区分
            # ("unset_at_default" 64->112; "unset_max_e0_8_below_16" 8->112)。
            (
                "R_NEXP0_MUT_DEFAULT_FLIP_UNSET",
                lambda s: s.replace(
                    "std::min(n_exp / 2, (max_e0 / 4) * 4)", "n_exp - 16"
                ),
                {"unset_at_default", "unset_max_e0_8_below_16"},
            ),
            # M2 改门槛 16->17: "16" 由覆盖 16 翻为回落 64 ("16"/"16abc" 区分)。
            (
                "R_NEXP0_MUT_THRESHOLD_16_TO_17",
                lambda s: s.replace(
                    "std::atoi(ov) >= 16", "std::atoi(ov) >= 17"
                ),
                {"sixteen_at_threshold", "sixteen_abc_no_tail_check"},
            ),
            # M3 改门槛 16->15: "15" 由回落 64 翻为覆盖 15 ("15" 区分,
            # 含 n_exp=32 几何轴 "fifteen_at_n32_fallback" 16->15)。
            (
                "R_NEXP0_MUT_THRESHOLD_16_TO_15",
                lambda s: s.replace(
                    "std::atoi(ov) >= 16", "std::atoi(ov) >= 15"
                ),
                {"fifteen_below_threshold", "fifteen_at_n32_fallback"},
            ),
            # M4 删门槛守卫: 任意非空环境值都覆盖 ("0"->0/"-1"->-1/"abc"->0)。
            (
                "R_NEXP0_MUT_DROP_THRESHOLD_GUARD",
                lambda s: s.replace(
                    "ov && std::atoi(ov) >= 16", "ov"
                ),
                {"zero", "minus_one", "alpha_abc", "fifteen_below_threshold"},
            ),
            # M5 删 clamp: 超大值不再钳到 n_exp-16 ("999999" 112->999999)。
            (
                "R_NEXP0_MUT_DROP_CLAMP",
                lambda s: s.replace(
                    "std::min(n_exp - 16, std::atoi(ov))", "std::atoi(ov)"
                ),
                {"huge_clamp_to_n_exp_minus_16", "seventeen_clamp_at_n32"},
            ),
            # M6 改解析方式: atoi 门槛换 strcmp 精确串 "16" (引入尾随校验),
            # "17"/"16abc" 由覆盖翻为回落。
            (
                "R_NEXP0_MUT_PARSE_EXACT_STRCMP",
                lambda s: s.replace(
                    "std::atoi(ov) >= 16", 'std::strcmp(ov, "16") == 0'
                ),
                {"seventeen", "sixteen_abc_no_tail_check"},
            ),
        ]
        for rule_id, mutate, witness in mutants:
            with self.subTest(rule=rule_id):
                mutated = mutate(self.slice)
                # 变异锚纪律: 每变异必须真实命中切片原文 (非空转替换)。
                self.assertNotEqual(mutated, self.slice, f"{rule_id}: 空转变异")
                self._assert_mutant_killed(rule_id, mutated, witness)

    def test_stripped_override_slice_red(self):
        # 剥离负例: 删覆盖块只剩缺省赋值, 评估器必须判红于覆盖用例。
        stripped = DEFAULT_LINE
        self.assertNotEqual(stripped, self.slice)
        values = compile_and_run(stripped, SEMANTIC_CASES, "TP2_NEXP0:STRIPPED")
        mismatches = {
            case[0] for case, got in zip(SEMANTIC_CASES, values)
            if got != case[4]
        }
        self.assertIn("sixteen_at_threshold", mismatches,
                      "STRIPPED: '16' 应红 (基线 16, 剥离后缺省 64)")
        self.assertIn("huge_clamp_to_n_exp_minus_16", mismatches,
                      "STRIPPED: '999999' 应红 (基线 clamp 112, 剥离后 64)")
        # 空切片必须连编译都过不了 (评估器判红, 不空转放行)。
        with self.assertRaises(AssertionError):
            compile_and_run("", [SEMANTIC_CASES[4]], "TP2_NEXP0:EMPTY")


if __name__ == "__main__":
    unittest.main(verbosity=2)
