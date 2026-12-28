#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wave X43 对抗合同：`HERD_MUSA_U3_WQKV` 单站点松散解析与计数基线。

被测对象（只读）：``features/grouped-moe/src/seams.cpp`` 中带引号精确全名
``std::getenv("HERD_MUSA_U3_WQKV")`` 的恰 1 处解析点（现场逐字，2026-12-17；
行号仅作记录锚，断言以原文锚为准）：

- 站点 S1（:1381-1384，静态 lambda ``u3_wqkv_on``）：
  ``const char* v = std::getenv("HERD_MUSA_U3_WQKV");``
  紧随 ``return v && v[0] == '1';`` —— 松散首字符形态：只看首字符是否为
  ``'1'``，无 ``v[1]`` 末尾校验、无 ``strcmp``、无 ``fprintf``、无
  ``abort``；一切不以 ``'1'`` 开头的值（含 unset、空串、``"0"``、
  ``"abc"``、``" 1"``、``"2"``、``"true"``）均静默回落 false，
  以 ``'1'`` 开头的一切值（含 ``"10"``、``"1abc"``）均判 true。
  即缺省/unset = OFF（opt-in 语义，与相邻 ``u3_dense_on`` 缺省 ON 形态
  刻意相反，见分工）。

消费点门控（一句话/档）：``u3_candidate = use_u4 && u3_dense_on &&
(n_in==2048) && imma_u3_eligible_shape(...) &&
(is_output || (u3_wqkv_on && name 含 "attn_qkv_gate"))`` —— 即
``output.weight``（lm_head）不经本开关直接走 U3 候选；非 output 张量中
仅 ``attn_qkv_gate`` 需本开关为真才成 U3 候选（开关 OFF 时该张量留在
U4 路径）。本测试只锁谓词形态与解析映射，不验执行、不验精度。

语义表（编译截取真解析体逐项实测，见 test_r3）：unset->false、
""->false、"0"->false、"00"->false、"0x"->false、"1"->true、
"10"->true（松散首字符，当前锁定语义）、"1abc"->true（同上）、
"abc"->false、" 1"->false（首字符为空格）、"true"->false、"2"->false。
非法值不 abort、不打 stderr，仅回落 false（现场基线，非 fail-closed）。

与相邻独立开关分工（带引号精确全名单独立计数，本名是 ``U3_*`` 前缀
兄弟，防子串误计）：
- ``HERD_MUSA_U3_EXPERTS``（四站点合同）：
  ``musa_wave_x43_u3_experts_default_test.py`` —— 其 docstring 第 56 行
  已声明 ``HERD_MUSA_U3_WQKV``/``HERD_MUSA_U3_DENSE`` 独立不计入；
- ``HERD_MUSA_U3_DENSE``（同文件紧邻上一 lambda ``u3_dense_on``，其
  ``return !(v && v[0] == '0')`` 缺省 ON，与本开关缺省 OFF 恰相反）：
  同区同形态，由本文件仅作负锚计数区分（``u3_dense_on`` 全仓计数
  基线 2：声明 1 + 消费 1），不断言其语义表；
- ``HERD_MUSA_U3_MOE_R16_SUBR4``（默认 ON，已锁）、
  ``HERD_MUSA_U3_SPLIT_SH``（默认 0，已锁）：各有专属合同，本文件不计入。

前置去重结论（2026-12-17 现场检索 ``features/grouped-moe/tests/``
带引号精确 env 名 ``"HERD_MUSA_U3_WQKV"`` 与变量名 ``u3_wqkv_on``，
逐行精读定性）：

- ``musa_wave_i_u3_test.py:241``：仅 ``assert "HERD_MUSA_U3_WQKV" in
  seams_cpp`` 子串存在断言（``:238-244``「Seams env defaults & wqkv
  opt-in」段），不断言缺省值、合法分支语义、精确计数，无翻转缺省
  变异体；其变异体（:260-265）只针对 prefill/any_u3/exp token——
  不构成去重命中；
- ``musa_wave_x43_u3_experts_default_test.py:56``：仅 docstring 分工
  注记提及本名独立，不锁本开关语义。
故无既有测试同时断言本变量缺省 OFF 语义表与翻转变异体，新建成立。

本测试只锁当前松散语义、静默回落处理与计数基线；不验真机、不主张
收紧为精确匹配或改成 fail-closed、不主张翻转默认。变异体只在内存
副本的解析切片内注入（先截取本解析切片再替换，避开紧邻同形态的
``u3_dense_on`` 解析器）。
"""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe" / "src" / "seams.cpp"

ENV_NAME = "HERD_MUSA_U3_WQKV"
GETENV_NEEDLE = 'std::getenv("HERD_MUSA_U3_WQKV")'
GETENV_BASELINE = 1
WQKV_ON_WORD_BASELINE = 2  # 声明 1 + 消费 1（:1381 + :1387）
DENSE_ON_WORD_BASELINE = 2  # 负锚：声明 1 + 消费 1（:1377 + :1386）

DECL_ANCHOR = "static const bool u3_wqkv_on = [] {"
SLICE_END = "}();"
GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_U3_WQKV");'
RETURN_LINE = "return v && v[0] == '1';"
CONSUMPTION_LINE = (
    '(is_output || (u3_wqkv_on && name.find("attn_qkv_gate")'
    ' != std::string::npos));'
)

# 松散首字符语义表：(env 值；None 表示 unset, 期望 bool)
SEM_CASES: List[Tuple[object, bool]] = [
    (None, False),
    ("", False),
    ("0", False),
    ("00", False),
    ("0x", False),
    ("1", True),
    ("10", True),      # 松散首字符：当前锁定语义（无 v[1] 校验）
    ("1abc", True),    # 同上
    ("abc", False),
    (" 1", False),
    ("true", False),
    ("2", False),
]


def find_slice_span(src: str) -> Tuple[int, int]:
    """返回解析 lambda 切片 (start, end_exclusive)，未找到返回 (-1, -1)。"""
    start = src.find(DECL_ANCHOR)
    if start < 0:
        return -1, -1
    end = src.find(SLICE_END, start)
    if end < 0:
        return -1, -1
    return start, end + len(SLICE_END)


def _order_ok(haystack: str, needles: List[str]) -> bool:
    pos = -1
    for needle in needles:
        nxt = haystack.find(needle, pos + 1)
        if nxt < 0:
            return False
        pos = nxt
    return True


def audit(src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []

    def add(rule: str, detail: str) -> None:
        errs.append((rule, detail))

    # ---- R1: 解析点原文锚与形态（切片限界；紧邻 u3_dense_on 同形态，禁全文替换计数） ----
    start, end = find_slice_span(src)
    if start < 0:
        add("R1_PARSE_SLICE_MISSING",
            f"parse lambda slice anchored by {DECL_ANCHOR!r} not found in seams.cpp")
        add("R1_CONSUMPTION_MISSING", "u3_wqkv_on declaration missing; consumption gate unverifiable")
        return errs
    sl = src[start:end]

    if sl.count(GETENV_LINE) != 1:
        add("R1_GETENV_LINE_MISSING", f"slice must contain exactly one {GETENV_LINE!r}")
    if src.count(GETENV_NEEDLE) != GETENV_BASELINE:
        add("R1_GETENV_COUNT_BAD",
            f"exact getenv({ENV_NAME!r}) count in seams.cpp must stay at baseline "
            f"{GETENV_BASELINE}, got {src.count(GETENV_NEEDLE)}")
    if RETURN_LINE not in sl:
        add("R1_RETURN_MISSING", f"loose first-char return verbatim missing: {RETURN_LINE!r}")
    # 负锚：松散形态不得混入精确校验/校验尾/abort（切片内计数写死）
    for tok, rule in (("v[1]", "R1_V1_CHECK_PRESENT"),
                      ("strcmp", "R1_STRCMP_PRESENT"),
                      ("fprintf", "R1_FPRINTF_PRESENT"),
                      ("abort", "R1_ABORT_PRESENT")):
        if tok in sl:
            add(rule, f"loose slice must not contain {tok!r} (silent fallback, no fail-closed)")
    if sl.count("return") != 1:
        add("R1_RETURN_SHAPE_BAD", "slice must contain exactly one return (the loose first-char return)")
    if not _order_ok(sl, [GETENV_LINE, RETURN_LINE]):
        add("R1_BRANCH_ORDER_BAD", "slice order must be getenv < return")

    # ---- R2: 消费点门控（各档一句话锁定；只锁谓词形态） ----
    if src.count("u3_wqkv_on") != WQKV_ON_WORD_BASELINE:
        add("R2_WQKV_ON_WORD_COUNT_BAD",
            f"'u3_wqkv_on' occurrences must stay at baseline {WQKV_ON_WORD_BASELINE} "
            f"(1 declaration + 1 consumption), got {src.count('u3_wqkv_on')}")
    if CONSUMPTION_LINE not in src:
        add("R2_CONSUMPTION_MISSING",
            f"consumption predicate verbatim missing: {CONSUMPTION_LINE!r}")
    cand_anchor = "const bool u3_candidate ="
    cstart = src.find(cand_anchor)
    if cstart < 0:
        add("R2_U3_CANDIDATE_MISSING", f"{cand_anchor!r} not found")
    else:
        # 只须覆盖到消费谓词行末（含下一行），窗口限于声明之后 400 字符内
        win = src[cstart:cstart + 400]
        for tok in ("use_u4 && u3_dense_on", "int(n_in) == 2048",
                    "gm::imma_u3_eligible_shape(int(n_in), n_out_pad)", "is_output"):
            if tok not in win:
                add("R2_U3_CANDIDATE_SHAPE_BAD", f"u3_candidate window missing {tok!r}")
    # 负锚：相邻 u3_dense_on 计数分开写死，防切片误伤邻居时静默放行
    if src.count("u3_dense_on") != DENSE_ON_WORD_BASELINE:
        add("R2_DENSE_ON_WORD_COUNT_BAD",
            f"neighbour 'u3_dense_on' occurrences must stay at baseline "
            f"{DENSE_ON_WORD_BASELINE} (1 declaration + 1 consumption), "
            f"got {src.count('u3_dense_on')}")

    return errs


def mutate_in_slice(src: str, old: str, new: str) -> str:
    """只在截取的本解析切片内首处替换（切片内须恰 1 次），避开 u3_dense_on。"""
    start, end = find_slice_span(src)
    assert start >= 0, "parse slice not found for mutation"
    sl = src[start:end]
    assert sl.count(old) == 1, f"mutation anchor must occur once in slice: {old!r} (got {sl.count(old)})"
    return src[:start] + sl.replace(old, new, 1) + src[end:]


def build_mutants(src: str) -> List[Tuple[str, str, str]]:
    """(名称, 变异源码, 期望规则 ID)：全部限本解析切片。"""
    start, end = find_slice_span(src)
    assert start >= 0, "parse slice not found for mutants"
    return [
        (
            "M1_flip_default_char_1_to_0",  # 翻转缺省语义：首字符 '1' -> '0'（unset 仍 false，但 "0" 变 true、"1" 变 false）
            mutate_in_slice(src, RETURN_LINE, RETURN_LINE.replace("'1'", "'0'")),
            "R1_RETURN_MISSING",
        ),
        (
            "M2_loose_to_exact_v1_check",  # 松散改精确：加 v[1]=='\\0' 校验（"10"/"1abc" 应被区分）
            mutate_in_slice(src, RETURN_LINE, r"return v && v[0] == '1' && v[1] == '\0';"),
            "R1_V1_CHECK_PRESENT",
        ),
        (
            "M3_invert_predicate",  # 改判据为反向：'1' -> '9' 后 "1" 不再判真、"9x" 判真
            mutate_in_slice(src, RETURN_LINE, RETURN_LINE.replace("'1'", "'9'")),
            "R1_RETURN_MISSING",
        ),
        (
            "M4_add_abort_fallthrough",  # 删静默回落改 fail-closed：return 后追加 abort 行
            mutate_in_slice(src, RETURN_LINE, RETURN_LINE + "\n        std::abort();"),
            "R1_ABORT_PRESENT",
        ),
        (
            "M5_strip_parse_slice",  # 剥离负例：删整段解析点后必须判红（防空转）
            src[:start] + src[end:],
            "R1_PARSE_SLICE_MISSING",
        ),
    ]


class TestWaveX43U3WqkvDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = SEAMS.read_text(encoding="utf-8", errors="strict")

    def test_r1_live_parse_and_consumption_contract(self) -> None:
        errs = audit(self.src)
        self.assertEqual(errs, [], "live seams.cpp must satisfy U3_WQKV loose contract: "
                         + "; ".join(f"{r}: {d}" for r, d in errs))

    def test_r2_clean_fixture_is_nonvacuous(self) -> None:
        # 活源码切片本身即净证人：审计必须静默，剥离后必须判红。
        self.assertEqual(audit(self.src), [])
        start, end = find_slice_span(self.src)
        self.assertGreaterEqual(start, 0)
        stripped = self.src[:start] + self.src[end:]
        self.assertTrue(audit(stripped), "stripping parse slice must turn auditor red")

    def test_r3_semantic_table_compiled_from_live_slice(self) -> None:
        # 编译截取的真解析体（逐字切片 + main 打印结果），子进程逐项实测。
        start, end = find_slice_span(self.src)
        self.assertGreaterEqual(start, 0)
        sl = self.src[start:end]
        self.assertIn(RETURN_LINE, sl)
        harness = (
            "#include <cstdio>\n#include <cstdlib>\n"
            "static const bool u3_wqkv_harness = [] {\n"
            "    const char* v = std::getenv(\"HERD_MUSA_U3_WQKV\");\n"
            + "    " + RETURN_LINE + "\n"
            "}();\n"
            "int main(){ std::printf(\"%d\\n\", u3_wqkv_harness ? 1 : 0); return 0; }\n"
        )
        cxx = os.environ.get("CXX", "c++")
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "harness.cpp"
            exe_path = Path(td) / "harness"
            src_path.write_text(harness, encoding="utf-8")
            comp = subprocess.run([cxx, "-std=c++17", "-O0", "-o", str(exe_path), str(src_path)],
                                  capture_output=True, text=True, timeout=120)
            self.assertEqual(comp.returncode, 0, f"harness compile failed: {comp.stderr}")
            for val, expected in SEM_CASES:
                with self.subTest(env=val):
                    env = dict(os.environ)
                    env.pop(ENV_NAME, None)
                    if val is not None:
                        env[ENV_NAME] = val
                    run = subprocess.run([str(exe_path)], env=env,
                                         capture_output=True, text=True, timeout=30)
                    # 松散回落：不 abort（returncode 0）、不打 stderr，只输出 0/1
                    self.assertEqual(run.returncode, 0,
                                     f"env={val!r}: must not abort, rc={run.returncode} err={run.stderr!r}")
                    self.assertEqual(run.stderr, "",
                                     f"env={val!r}: must not print to stderr, got {run.stderr!r}")
                    self.assertEqual(run.stdout.strip(), "1" if expected else "0",
                                     f"env={val!r}: expected {expected}")

    def test_r4_single_fault_mutants_killed(self) -> None:
        self.assertEqual(audit(self.src), [], "clean source must pass before mutation")
        muts = build_mutants(self.src)
        self.assertGreaterEqual(len(muts), 5)  # 要求至少 3 变异 + 1 剥离负例
        for name, mutated, expected in muts:
            with self.subTest(mutant=name):
                self.assertNotEqual(mutated, self.src, f"{name}: mutation must change the slice")
                ids = [r for r, _ in audit(mutated)]
                self.assertIn(expected, ids, f"{name} escaped; expected {expected}, got {ids}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
