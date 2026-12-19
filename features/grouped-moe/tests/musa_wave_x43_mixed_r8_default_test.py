#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_MIXED_R8 松散首字符合同（默认 ON，仅首字符 '0' 关）。

只锁当前语义/非法处理/计数基线，不验真机性能，不主张收紧 fail-closed、
不主张翻转默认。解析点在 features/grouped-moe/src/seams.cpp 的
`mixed_r8_on` lambda（本文编写时快照 :5040-5043，行号已漂移，代码一律以
逐字文本定位，禁止写死行号）：

    static const bool mixed_r8_on = [] {
        const char* v = std::getenv("HERD_MUSA_MIXED_R8");
        return !(v && v[0] == '0');
    }();

当前锁定语义（松散/存在性判据，逐项由编译截取真解析体实测）：
仅当值非空指针且首字符 == '0' 时为 OFF；unset、""、任意首字符非 '0'
的值（"1"/"10"/"1abc"/"abc"/" 1"/"true"/"2"）均为 ON；"00"/"0x"
首字符为 '0' 故 OFF（无尾随校验、不读 v[1]）。切片内无 v[1]/abort/
fprintf/strcmp（计数基线 0，负锚锁定）：任何值都合法回落，不 abort、
不具名拒绝，子进程恒 rc=0、stderr 空。return 行在全文件同形态共存
多站（现场基线 37），仅在 R8 切片内唯一锁定，严防与同形态兄弟
`mixed_r4_on`（紧邻其前、return 行逐字相同）混淆：R8/R4 的 getenv
精确带引号全名计数与变量计数分开写死（R8 getenv 1、变量 3；
R4 getenv 1、变量 2）。

消费点（只锁门控文本与 ON/OFF 路径一句话，不验执行）：
`max_inline_rows = mixed_r8_on ? 8 : (mixed_r4_on ? 4 : 2)` 与 HIP 下
`max_mixed_rows = mixed_r8_on ? 16 : max_inline_rows`（非 HIP 回落
`max_mixed_rows = max_inline_rows`）。即 ON 时 inline 上限 8、HIP
prequant 上限 16；OFF 时回落 R4 三元（4 或 2）。两行须在解析切片
之后、按此顺序出现。

与相邻合同分工（盘点来源：本文件编写时在 features/grouped-moe/tests
现场 grep 带引号精确名 + 变量名；上次同名域停建记录来自任务派发：
seams.cpp 脏态停建、仅命中 :5041 一站、未建测，本域改只读切片重派）：
- HERD_MUSA_MIXED_R4：musa_wave_j_lookup_test.py:211-216 仅存在性断言
  （getenv 串 in seams + 门控文案），musa_wave_m9ab_moe_gr_3kb_cliff_
  test.py:1073 起同为存在性/门控检查；均不锁 R8 的 env 语义表，
  本文件计数分开锁定、不碰 R4 解析切片。
- HERD_MUSA_MIXED_PREQ_MIN_ROWS：grouped tests 内仅
  musa_wave_x43_wo_preq_min_rows_default_test.py:19 docstring 提及
  （无关分工声明），seams.cpp 同函数数值解析（atoi 缺省 2）为独立
  合同，本文件只锚 R8 精确名，禁止子串误计（R8 是同族前缀）。
- HERD_MUSA_MIXED_U8_FIRST：musa_wave_l5_u8_first_mixed_test.py:9,
  891-917 锁 imma_repack.hip 侧 env toggle，与本 seams.cpp 解析点
  无关，仅在分工中注明。
- 既有 mixed_r8_on 提及仅 rocm_wave_r10c_mixed_repack_test.py:
  1376-1380 GOLDEN_SEAMS_FIXTURE 虚构 fixture（写死 `= true`，
  无 HERD_MUSA_MIXED_R8 env 值语义表、无翻转缺省变异体），不构成
  重复；带引号精确名 HERD_MUSA_MIXED_R8 在 tests 内 0 命中（复核）。
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
SRC = REPO / "features/grouped-moe/src/seams.cpp"

ENV_NAME = "HERD_MUSA_MIXED_R8"
GETENV_EXPR = 'std::getenv("HERD_MUSA_MIXED_R8")'
SIBLING_ENV_NAME = "HERD_MUSA_MIXED_R4"
SIBLING_GETENV_EXPR = 'std::getenv("HERD_MUSA_MIXED_R4")'

PARSE_FIRST_LINE = "                static const bool mixed_r8_on = [] {"
PARSE_END_MARKER = "                }();"
SIBLING_FIRST_LINE = "                static const bool mixed_r4_on = [] {"
ANCHOR_LINES = [
    "                static const bool mixed_r8_on = [] {",
    '                    const char* v = std::getenv("HERD_MUSA_MIXED_R8");',
    "                    return !(v && v[0] == '0');",
    "                }();",
]
RETURN_LINE = "return !(v && v[0] == '0');"
MAX_INLINE_LINE = (
    "                const int max_inline_rows = "
    "mixed_r8_on ? 8 : (mixed_r4_on ? 4 : 2);"
)
HIP_MAX16_LINE = "                const int max_mixed_rows = mixed_r8_on ? 16 : max_inline_rows;"
ELSE_MAX_LINE = "                const int max_mixed_rows = max_inline_rows;"

# 全文计数基线（限 grouped seams.cpp 本文件，现场实测写死；带引号精确全名）
FULL_GETENV_R8_COUNT = 1       # std::getenv("HERD_MUSA_MIXED_R8")
FULL_ENVNAME_R8_COUNT = 1      # HERD_MUSA_MIXED_R8 裸字面量（同族前缀防子串误计）
FULL_VAR_R8_COUNT = 3          # mixed_r8_on：定义 1 + 消费三元 2
FULL_GETENV_R4_COUNT = 1       # 兄弟分开计数
FULL_VAR_R4_COUNT = 2          # mixed_r4_on：定义 1 + 消费三元 1
FULL_MAX_INLINE_LINE_COUNT = 1
FULL_HIP_MAX16_LINE_COUNT = 1
FULL_ELSE_MAX_LINE_COUNT = 1
SLICE_GETENV_COUNT = 1
SLICE_V1_BASELINE = 0          # 切片内 v[1]（无尾随校验）

# 切片负锚基线：无 abort/拒绝/尾随校验（松散回落形态）
SLICE_NEGATIVE_MARKERS = [
    "v[1]",
    "abort",
    "fprintf",
    "strcmp",
    "strncmp",
    "std::exit",
    "exit(",
    "throw ",
    "assert(",
]

# 语义表：env 值 -> 期望 mixed_r8_on (1=ON / 0=OFF)
# 当前锁定语义：松散首字符判据，仅首字符 '0' 关；其余/缺省全开；恒 rc=0。
SEMANTIC_TABLE = [
    (None, 1),
    ("", 1),
    ("0", 0),
    ("00", 0),
    ("0x", 0),
    ("1", 1),
    ("10", 1),
    ("1abc", 1),
    ("abc", 1),
    (" 1", 1),
    ("true", 1),
    ("2", 1),
]

RULE_ANCHOR = "R1_PARSE_ANCHOR"
RULE_SEMANTIC = "R2_SEMANTIC_TABLE"
RULE_ILLEGAL = "R3_ILLEGAL_FALLBACK"
RULE_STRIP_COMPILE = "R6_STRIP_COMPILE"


def load_lines() -> list[str]:
    return SRC.read_text(encoding="utf-8").splitlines()


def extract_slice(lines: list[str], first_line: str) -> tuple[int, list[str]]:
    """逐字取解析切片 [start, end]（含收尾行），返回 (0-based start, lines)。"""
    start = None
    for i, ln in enumerate(lines):
        if ln == first_line:
            start = i
            break
    if start is None:
        return -1, []
    end = None
    for i in range(start + 1, min(start + 32, len(lines))):
        if lines[i] == PARSE_END_MARKER:
            end = i
            break
    if end is None:
        return -1, []
    return start, lines[start : end + 1]


def compile_and_run_slice(
    slice_lines: list[str], tag: str
) -> dict[str, tuple[int, int | None, str]]:
    """把真解析体逐字拼进 int main，编译后按 env 矩阵逐项实测。

    每行返回 (rc, mixed_r8_on 值或 None, stderr)。
    """
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n"
        "int main() {\n"
        + "\n".join(slice_lines)
        + '\n  std::printf("%d\\n", mixed_r8_on ? 1 : 0);\n  return 0;\n}\n'
    )
    cache = pathlib.Path(tempfile.gettempdir()) / f"cwd_x43_r8_{tag}"
    cache.mkdir(parents=True, exist_ok=True)
    src_p = cache / f"probe_{tag}.cpp"
    exe_p = cache / f"probe_{tag}"
    src_p.write_text(cpp, encoding="utf-8")
    c = subprocess.run(
        ["g++", "-O2", "-std=c++20", str(src_p), "-o", str(exe_p)],
        text=True, capture_output=True, timeout=60,
    )
    if c.returncode != 0:
        raise AssertionError(f"compile failed ({tag}):\n{c.stderr}")
    out: dict[str, tuple[int, int | None, str]] = {}
    for val, _exp in SEMANTIC_TABLE:
        env = os.environ.copy()
        if val is None:
            env.pop(ENV_NAME, None)
        else:
            env[ENV_NAME] = val
        p = subprocess.run([str(exe_p)], env=env, text=True, capture_output=True, timeout=15)
        got: int | None = None
        if p.returncode == 0:
            try:
                got = int(p.stdout.strip())
            except ValueError:
                got = None
        out[repr(val)] = (p.returncode, got, p.stderr)
    return out


def evaluate_slice(slice_lines: list[str], tag: str) -> tuple[bool, str]:
    """评估器：结构存活 -> 编译截取真解析体语义 -> 逐字锚/负基线，全过才 True。

    顺序说明：空切片/缺解析点/缺 getenv 先判 R1（剥离负例）；
    其余先跑语义表（编译失败判 R6、首个不符 env 判 R2/R3 并带见证值），
    语义全对才回头核逐字锚与负标记（判 R1）。这样只改判据字符的
    变异体以语义见证 env 被杀，而非被锚面变更提前吞没。
    """
    text = "\n".join(slice_lines)
    if not slice_lines or PARSE_FIRST_LINE not in text or GETENV_EXPR not in text:
        return False, f"{RULE_ANCHOR}: slice missing parse point or getenv"
    try:
        observed = compile_and_run_slice(slice_lines, tag)
    except AssertionError as e:
        return False, f"{RULE_STRIP_COMPILE}: {e}"
    for val, exp in SEMANTIC_TABLE:
        rc, got, err = observed.get(repr(val), (-1, None, "missing"))
        if rc != 0 or err:
            return False, f"{RULE_ILLEGAL}: env={val!r} rc={rc} stderr={err!r} (expected silent loose fallback)"
        if got != exp:
            return False, f"{RULE_SEMANTIC}: env={val!r} expected={exp} got={got}"
    for anchor in ANCHOR_LINES:
        if text.count(anchor) != 1:
            return False, f"{RULE_ANCHOR}: anchor-not-exactly-once {anchor!r} count={text.count(anchor)}"
    if text.count(GETENV_EXPR) != SLICE_GETENV_COUNT:
        return False, f"{RULE_ANCHOR}: slice getenv count drift {text.count(GETENV_EXPR)}"
    for marker in SLICE_NEGATIVE_MARKERS:
        if text.count(marker) != 0:
            return False, f"{RULE_ANCHOR}: negative marker present {marker!r} count={text.count(marker)}"
    return True, "ok"


class TestMixedR8Default(unittest.TestCase):
    def test_r1_parse_anchors_and_counts(self) -> None:
        lines = load_lines()
        full = "\n".join(lines)
        start, sl = extract_slice(lines, PARSE_FIRST_LINE)
        self.assertGreaterEqual(start, 0, "parse slice not found (PARSE_FIRST_LINE)")
        self.assertEqual(sl, ANCHOR_LINES, "R8 slice verbatim drift")
        # getenv 原文锚逐站点：切片内恰 1 次，全文件带引号精确全名恰 1 次
        self.assertEqual("\n".join(sl).count(GETENV_EXPR), SLICE_GETENV_COUNT)
        self.assertEqual(full.count(GETENV_EXPR), FULL_GETENV_R8_COUNT)
        self.assertEqual(full.count(ENV_NAME), FULL_ENVNAME_R8_COUNT)
        self.assertEqual(full.count(SIBLING_GETENV_EXPR), FULL_GETENV_R4_COUNT)
        self.assertEqual(full.count("mixed_r8_on"), FULL_VAR_R8_COUNT)
        self.assertEqual(full.count("mixed_r4_on"), FULL_VAR_R4_COUNT)
        # R8/R4 计数独立：R4 变量数恒小于 R8（R8 多一处 HIP 消费三元）
        self.assertEqual(FULL_VAR_R8_COUNT, FULL_VAR_R4_COUNT + 1)

    def test_r2_slice_negative_baseline(self) -> None:
        lines = load_lines()
        _start, sl = extract_slice(lines, PARSE_FIRST_LINE)
        self.assertTrue(sl, "slice empty")
        text = "\n".join(sl)
        # 无尾随校验：不读 v[1]；无 abort/fprintf/strcmp 拒绝路径（负锚锁定）
        for marker in SLICE_NEGATIVE_MARKERS:
            self.assertEqual(
                text.count(marker), 0, f"slice negative-marker baseline drift: {marker!r}"
            )
        self.assertEqual(text.count("v[1]"), SLICE_V1_BASELINE)
        self.assertEqual(text.count(GETENV_EXPR), SLICE_GETENV_COUNT)
        self.assertEqual(text.count(RETURN_LINE), 1)

    def test_r3_semantic_table_cct(self) -> None:
        # 编译真解析体逐项实测：unset "" 0 00 0x 1 10 1abc abc " 1" true 2
        # 松散首字符语义逐项锁定：仅首字符 '0' -> OFF，其余恒 ON 且 rc=0/stderr 空
        lines = load_lines()
        _start, sl = extract_slice(lines, PARSE_FIRST_LINE)
        observed = compile_and_run_slice(sl, "r3_semantic")
        for val, exp in SEMANTIC_TABLE:
            rc, got, err = observed.get(repr(val), (-1, None, "missing"))
            self.assertEqual(rc, 0, f"env={val!r} must return 0 (no abort), got rc={rc} stderr={err!r}")
            self.assertEqual(err, "", f"env={val!r} must be silent, got stderr={err!r}")
            self.assertEqual(got, exp, f"env={val!r} expected={exp} got={got}")

    def test_r4_consume_gates_anchored_after_slice(self) -> None:
        lines = load_lines()
        full = "\n".join(lines)
        start, sl = extract_slice(lines, PARSE_FIRST_LINE)
        r4_start, r4_sl = extract_slice(lines, SIBLING_FIRST_LINE)
        self.assertGreaterEqual(r4_start, 0, "sibling mixed_r4_on slice not found")
        self.assertLess(r4_start, start, "mixed_r4_on slice must precede mixed_r8_on slice")
        self.assertEqual(full.count(MAX_INLINE_LINE), FULL_MAX_INLINE_LINE_COUNT)
        self.assertEqual(full.count(HIP_MAX16_LINE), FULL_HIP_MAX16_LINE_COUNT)
        self.assertEqual(full.count(ELSE_MAX_LINE), FULL_ELSE_MAX_LINE_COUNT)
        slice_end_idx = sum(len(l) + 1 for l in lines[: start + len(sl)])
        idx_inline = full.index(MAX_INLINE_LINE)
        idx_hip = full.index(HIP_MAX16_LINE)
        idx_else = full.index(ELSE_MAX_LINE)
        # slice_end_idx 为切片次行行首偏移；消费行紧随切片时两者相等，放行 >=
        self.assertGreaterEqual(idx_inline, slice_end_idx, "max_inline_rows consume must follow parse slice")
        self.assertLess(idx_inline, idx_hip, "HIP max16 consume must follow max_inline_rows")
        self.assertLess(idx_hip, idx_else, "non-HIP fallback must follow HIP branch")
        # ON/OFF 路径（只锁文本门控，不验执行）：ON -> inline 8 / HIP 16；
        # OFF（首字符 '0'）-> 回落 mixed_r4_on ? 4 : 2，HIP 跟随 inline。
        self.assertIn("mixed_r8_on ? 8 : (mixed_r4_on ? 4 : 2)", MAX_INLINE_LINE)
        self.assertIn("mixed_r8_on ? 16 : max_inline_rows", HIP_MAX16_LINE)

    def test_r5_mutants_killed(self) -> None:
        lines = load_lines()
        _start, sl = extract_slice(lines, PARSE_FIRST_LINE)
        _r4_start, r4_sl = extract_slice(lines, SIBLING_FIRST_LINE)
        # (id, subs, 期望规则 ID, 区分用例 repr 片段)
        mutants = [
            ("M1_FLIP_DEFAULT_DEL_NEGATION", [
                ("return !(v && v[0] == '0');", "return (v && v[0] == '0');"),
            ], RULE_SEMANTIC, "env=None"),
            ("M2_CRITERION_CHAR_0_TO_1", [
                ("return !(v && v[0] == '0');", "return !(v && v[0] == '1');"),
            ], RULE_SEMANTIC, "env='0'"),
            ("M3_ADD_TRAILING_EXACT_V1_NUL", [
                ("return !(v && v[0] == '0');",
                 "return !(v && v[0] == '0' && v[1] == '\\0');"),
            ], RULE_SEMANTIC, "env='00'"),
            ("M4_FLIP_COMPARE_EQ_TO_NE", [
                ("return !(v && v[0] == '0');", "return !(v && v[0] != '0');"),
            ], RULE_SEMANTIC, "env=''"),
        ]
        for mid, subs, exp_rule, exp_witness in mutants:
            with self.subTest(mutation=mid):
                mutated = list(sl)  # 变异严格限 R8 切片内存副本
                for old, new in subs:
                    hit = [i for i, ln in enumerate(mutated) if old in ln]
                    self.assertEqual(len(hit), 1, f"{mid}: pattern not exactly once in R8 slice: {old!r}")
                    mutated[hit[0]] = mutated[hit[0]].replace(old, new, 1)
                # 同形态兄弟未被误伤：R4 切片原文不变，变异体仍只含 R8 精确名
                self.assertIn(RETURN_LINE, "\n".join(r4_sl))
                self.assertIn(GETENV_EXPR, "\n".join(mutated))
                self.assertNotIn(SIBLING_GETENV_EXPR, "\n".join(mutated))
                ok, reason = evaluate_slice(mutated, f"mut_{mid.lower()}")
                self.assertFalse(ok, f"{mid} survived evaluator (reason={reason})")
                self.assertIn(exp_rule, reason, f"{mid}: expected rule {exp_rule} missing in {reason!r}")
                self.assertIn(exp_witness, reason, f"{mid}: expected witness {exp_witness} missing in {reason!r}")

    def test_r6_strip_negative_control(self) -> None:
        lines = load_lines()
        _start, sl = extract_slice(lines, PARSE_FIRST_LINE)
        # 空切片评估器必须判红，非空转
        ok, reason = evaluate_slice([], "strip_empty")
        self.assertFalse(ok, "empty slice must be judged RED")
        self.assertIn(RULE_ANCHOR, reason)
        # 切片内删 getenv 行后编译必红（v 未声明），且评估器判红
        stripped = [ln for ln in sl if GETENV_EXPR not in ln]
        self.assertEqual(len(stripped), len(sl) - 1)
        with self.assertRaises(AssertionError):
            compile_and_run_slice(stripped, "strip_getenv_compile")
        ok2, reason2 = evaluate_slice(stripped, "strip_getenv_eval")
        self.assertFalse(ok2, "getenv-stripped slice must be judged RED")
        self.assertTrue(reason2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
