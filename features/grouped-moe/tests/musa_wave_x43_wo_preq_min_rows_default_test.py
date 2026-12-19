#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_WO_PREQ_MIN_ROWS 静默钳制数值合同（默认 2 + [1,5]）。

只锁当前数值形态：解析点在 features/grouped-moe/src/imma_u4_experts.hip
约 :25085-25090（函数内 static const int wo_preq_min_rows lambda）：

    static const int wo_preq_min_rows = []() noexcept -> int {
        const char* v = std::getenv("HERD_MUSA_WO_PREQ_MIN_ROWS");
        if (!v || !*v) return 2;
        int m = std::atoi(v);
        return (m >= 1 && m <= 5) ? m : 2;
    }();

语义为静默数值钳制（当前锁定语义）：unset/"" -> 2；atoi 后落在 [1,5]
取该值；其余（0、6、负数、非数字、越界）回落 2；解析切片内无
abort/具名拒绝（计数基线 0）。本测试只锁数值形态与计数基线，
不验真机性能、不裁决改钳界或收紧 fail-closed。

与兄弟开关无关：HERD_MUSA_MIXED_PREQ_MIN_ROWS（gdn_conv 预量化下限）、
HERD_MUSA_GR_FAST_MIN_ROWS（GR 快速路径下限）、HERD_MUSA_WO_256CTA_INLINE
（独立 fail-closed 开关）各自独立，本文件只锚 WO_PREQ_MIN_ROWS 的
精确 env 字符串，禁止全文 replace 误杀兄弟开关。

与既有覆盖分工：musa_wave_cdm10a_wo_mulsig_moe_test.py:1904 仅在
_run_dispatch 的 env 清理列表中 pop 该 env 名（隔离防护），未断言
缺省 2、[1,5] 语义表，且无「翻转缺省 2->1」或「改钳界」变异体，
不构成重复；本域补齐语义表（编译截取真解析体 CCT）、变异体，
与计数基线（getenv 精确字符串全文 1 次、消费比较 1 次）。
消费点：同函数 :25092 `rows >= 1 && rows < wo_preq_min_rows` 时
走内联 FP32 4096 路径（静默回落到其后路径），只读本文件，不裁决性能。
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
SRC = REPO / "features/grouped-moe/src/imma_u4_experts.hip"

ENV_NAME = "HERD_MUSA_WO_PREQ_MIN_ROWS"
GETENV_EXPR = 'std::getenv("HERD_MUSA_WO_PREQ_MIN_ROWS")'

PARSE_FIRST_LINE = "    static const int wo_preq_min_rows = []() noexcept -> int {"
PARSE_END_MARKER = "    }();"
ANCHOR_LINES = [
    '        const char* v = std::getenv("HERD_MUSA_WO_PREQ_MIN_ROWS");',
    "        if (!v || !*v) return 2;",
    "        int m = std::atoi(v);",
    "        return (m >= 1 && m <= 5) ? m : 2;",
]
CONSUME_MARKER = "rows >= 1 && rows < wo_preq_min_rows"

# 全文计数基线（限 imma_u4_experts.hip 本文件，现场实测写死）
FULL_GETENV_COUNT = 1        # std::getenv("HERD_MUSA_WO_PREQ_MIN_ROWS") 精确串
FULL_ENVNAME_COUNT = 1       # HERD_MUSA_WO_PREQ_MIN_ROWS 字面量出现次数
FULL_VAR_COUNT = 2           # wo_preq_min_rows：定义 1 + 消费比较 1
FULL_CONSUME_COUNT = 1       # rows >= 1 && rows < wo_preq_min_rows
SLICE_ABORT_BASELINE = 0     # 解析切片内 abort/拒绝计数基线（静默钳制）

# 语义表：env 值 -> 期望 wo_preq_min_rows（atoi 语义，现场实测为准）
SEMANTIC_TABLE = [
    (None, 2),
    ("", 2),
    ("0", 2),
    ("1", 1),
    ("5", 5),
    ("6", 2),
    ("-3", 2),
    ("abc", 2),
    ("3x", 3),
]

ABORT_MARKERS = [
    "std::abort",
    "abort(",
    "std::exit",
    "exit(",
    "FATAL",
    "fprintf(stderr",
    "throw ",
    "assert(",
]


def load_lines() -> list[str]:
    return SRC.read_text(encoding="utf-8").splitlines()


def extract_slice(lines: list[str]) -> tuple[int, list[str]]:
    """逐字取解析切片 [start, end]（含 '    }();' 行），返回 (0-based start, lines)."""
    start = None
    for i, ln in enumerate(lines):
        if ln == PARSE_FIRST_LINE:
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


def compile_and_run_slice(slice_lines: list[str], tag: str) -> dict[str, int | None]:
    """把真解析体逐字拼进 int main，编译后按 env 矩阵逐项实测。"""
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n"
        "int main() {\n"
        + "\n".join(slice_lines)
        + '\n  std::printf("%d\\n", wo_preq_min_rows);\n  return 0;\n}\n'
    )
    cache = pathlib.Path(tempfile.gettempdir()) / f"cwd_x43_wo_preq_{tag}"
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
    out: dict[str, int | None] = {}
    for val, _exp in SEMANTIC_TABLE:
        env = os.environ.copy()
        if val is None:
            env.pop(ENV_NAME, None)
        else:
            env[ENV_NAME] = val
        p = subprocess.run([str(exe_p)], env=env, text=True, capture_output=True, timeout=15)
        if p.returncode != 0:
            out[repr(val)] = None
        else:
            out[repr(val)] = int(p.stdout.strip())
    return out


def evaluate_slice(slice_lines: list[str], tag: str) -> tuple[bool, str]:
    """评估器：切片须含全部逐字锚且语义表全对；返回 (ok, reason)。"""
    text = "\n".join(slice_lines)
    for anchor in ANCHOR_LINES:
        if text.count(anchor) != 1:
            return False, f"anchor-not-exactly-once: {anchor!r} count={text.count(anchor)}"
    if GETENV_EXPR not in text:
        return False, f"missing getenv expr {GETENV_EXPR!r}"
    observed = compile_and_run_slice(slice_lines, tag)
    for val, exp in SEMANTIC_TABLE:
        got = observed.get(repr(val))
        if got != exp:
            return False, f"semantic mismatch env={val!r} expected={exp} got={got}"
    return True, "ok"


class TestWoPreqMinRowsDefault(unittest.TestCase):
    def test_r1_parse_anchors_and_counts(self) -> None:
        lines = load_lines()
        full = "\n".join(lines)
        start, sl = extract_slice(lines)
        self.assertGreaterEqual(start, 0, "parse slice not found (PARSE_FIRST_LINE)")
        # 解析行号现场锚（1-based 25086）
        self.assertEqual(start + 1, 25085, f"parse start line drift: {start + 1}")
        self.assertEqual(
            lines[start + 1],
            '        const char* v = std::getenv("HERD_MUSA_WO_PREQ_MIN_ROWS");',
            "getenv line drift",
        )
        for anchor in ANCHOR_LINES:
            self.assertEqual(
                full.count(anchor), 1, f"anchor full-file count != 1: {anchor!r}"
            )
        self.assertEqual(full.count(GETENV_EXPR), FULL_GETENV_COUNT)
        self.assertEqual(full.count(ENV_NAME), FULL_ENVNAME_COUNT)
        self.assertEqual(full.count("wo_preq_min_rows"), FULL_VAR_COUNT)
        self.assertEqual(full.count(CONSUME_MARKER), FULL_CONSUME_COUNT)

    def test_r2_slice_no_abort_baseline(self) -> None:
        lines = load_lines()
        _start, sl = extract_slice(lines)
        self.assertTrue(sl, "slice empty")
        text = "\n".join(sl)
        for marker in ABORT_MARKERS:
            self.assertEqual(
                text.count(marker), SLICE_ABORT_BASELINE,
                f"slice abort-marker baseline drift: {marker!r}",
            )

    def test_r3_semantic_table_cct(self) -> None:
        # 编译截取真解析体逐项实测：unset "" 0 1 5 6 -3 abc 3x
        lines = load_lines()
        _start, sl = extract_slice(lines)
        observed = compile_and_run_slice(sl, "r3_semantic")
        for val, exp in SEMANTIC_TABLE:
            got = observed.get(repr(val))
            self.assertEqual(got, exp, f"env={val!r} expected={exp} got={got}")

    def test_r4_consume_gate_anchored_in_slice_aftermath(self) -> None:
        lines = load_lines()
        start, sl = extract_slice(lines)
        self.assertTrue(sl, "slice empty")
        full = "\n".join(lines)
        consume_idx = full.index(CONSUME_MARKER)
        slice_end_idx = sum(len(l) + 1 for l in lines[: start + len(sl)])
        self.assertGreater(
            consume_idx, slice_end_idx, "consume compare must follow parse slice"
        )
        # 消费形态：rows < wo_preq_min_rows 走内联 FP32 路径（前置 wo_256cta_inline 独立开关在前）
        self.assertIn("rows < wo_preq_min_rows", full)

    def test_r5_mutants_killed(self) -> None:
        lines = load_lines()
        _start, sl = extract_slice(lines)
        mutants = [
            ("M1_FLIP_DEFAULT_2_TO_1", "R1_DEFAULT", [
                ("if (!v || !*v) return 2;", "if (!v || !*v) return 1;"),
            ]),
            ("M2_UPPER_BOUND_5_TO_16", "R2_CLAMP_UPPER", [
                ("return (m >= 1 && m <= 5) ? m : 2;", "return (m >= 1 && m <= 16) ? m : 2;"),
            ]),
            ("M3_LOWER_BOUND_1_TO_2", "R2_CLAMP_LOWER", [
                ("return (m >= 1 && m <= 5) ? m : 2;", "return (m >= 2 && m <= 5) ? m : 2;"),
            ]),
            ("M4_DROP_FALLBACK", "R3_FALLBACK", [
                ("return (m >= 1 && m <= 5) ? m : 2;", "return m;"),
            ]),
        ]
        for mid, _rule, subs in mutants:
            with self.subTest(mutation=mid):
                mutated = list(sl)
                for old, new in subs:
                    hit = [i for i, ln in enumerate(mutated) if old in ln]
                    self.assertEqual(len(hit), 1, f"{mid}: pattern not exactly once")
                    mutated[hit[0]] = mutated[hit[0]].replace(old, new)
                ok, reason = evaluate_slice(mutated, f"mut_{mid.lower()}")
                self.assertFalse(ok, f"{mid} survived evaluator (reason={reason})")
                self.assertTrue(reason, f"{mid}: expected rule id missing")

    def test_r6_strip_negative_control(self) -> None:
        # 剥离负例：删解析点（空切片）评估器必须判红，非空转
        ok, reason = evaluate_slice([], "strip_neg")
        self.assertFalse(ok, "stripped slice must be judged RED")
        self.assertTrue(reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
