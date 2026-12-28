#!/usr/bin/env python3
"""对抗性静态合同测试（Algorithm G + CCT）：锁住 `HERD_MUSA_QSA_FP16_SEQS8` 默认 OFF 与 fail-closed 形状。

被测文件（只读，不改）：
  - features/turboquant-kv/src/qsa_fp16_musa.hip
    其中 `fp16_seqs8_enabled()`（现场核验约 :121-135）解析环境变量
    `HERD_MUSA_QSA_FP16_SEQS8`；消费点在 `attend_fp16_seqs_musa` 的
    `launch_group` 内（现场核验约 :3836）。

有序需求（N=5，保持优先级）：
  R1 默认 OFF：未设/空（`!v || !*v`）必须逐字命中 `return false;`。
     坐标轴：env 值 {未设, "", "0", "1", 非法} × 发射 {count<=4, count>4}；
     缺省分支错写为 true 时，全部 count>4 的多行路径会被静默改道到
     8-seq 合并扫描——这正是本合同要钉死的第一性形状。
  R2 合法开关：`"1"` -> true、`"0"` -> false，两分支都带单字符末尾校验
     `v[1] == '\\0'` 的逐字形态（现场复核后写死，见下方锚点常量）。
  R3 fail-closed：非法值必须含具名 fprintf（诊断串点名变量
     HERD_MUSA_QSA_FP16_SEQS8）后接 std::abort()，顺序固定为
     缺省 -> "1" -> "0" -> fprintf -> abort；禁止静默回落。
  R4 消费门控：seqs8 发射处以 `fp16_seqs8_enabled()` 为条件
     （`use_seqs8 = fp16_seqs8_enabled() && direct1_max == 0 && count > 4`）
     选择 8-seq 合并扫描，else 回退 seqs4 路径；禁止绕过解析函数的裸
     getenv 直读。现场点数基线（注释写死）：全文件
     `std::getenv("HERD_MUSA_QSA_FP16_SEQS8")` 恰 1 处、变量名总出现恰
     2 处（getenv 串 + fprintf 诊断串）、`fp16_seqs8_enabled()` 恰 2 处
     （定义 + 1 个消费调用）。基线变化意味着新增裸读点或绕过，必须改测试并说明。
  R5 变异体：至少 3 个单点变异 + 1 个剥离负例必须被评估器判红
     （缺省 false->true、删非法值 abort、"0" 分支删除/改 true、
      删整个解析函数），逐个在内存副本上替换，禁止改真实源码求绿。

范围声明（不得混写）：
  - 本测试是静态合同：只锁默认 OFF 与 fail-closed 的源码形状，
    不编译、不运行、不连远端。
  - 该杠杆（8-seq 合并扫描）在 S80 上 ELF SH=258/280（vs seqs4 SH=127/134）、
    5xQSA +0.09 ms 的回归结论，以 AGENTS.md §7.15.4 台账为准；
    本测试不声称已验真机、不声称已验性能。
  - 本测试与 `HERD_MUSA_QSA_FP16_KV` 的非确定性修复无关，不得混写：
    FP16 KV 是 KV 布局开关，本文件锁的是 seqs8 发射路径开关。

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/turboquant-kv/tests/musa_wave_qsa_fp16_seqs8_default_test.py
"""

from __future__ import annotations

import pathlib
import re
import unittest
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_PATH = ROOT / "features/turboquant-kv/src/qsa_fp16_musa.hip"

ENV_NAME = "HERD_MUSA_QSA_FP16_SEQS8"

# 現場复核锚点（qsa_fp16_musa.hip 解析函数体內逐字形态）。
ANCHOR_GETENV = 'std::getenv("HERD_MUSA_QSA_FP16_SEQS8")'
ANCHOR_DEFAULT_FALSE = "if (!v || !*v) return false;"
ANCHOR_ONE_TRUE = "if (v[0] == '1' && v[1] == '\\0') return true;"
ANCHOR_ZERO_FALSE = "if (v[0] == '0' && v[1] == '\\0') return false;"
ANCHOR_INVALID_FPRINTF = '"QSA-FP16: invalid HERD_MUSA_QSA_FP16_SEQS8='
ANCHOR_ABORT = "std::abort();"

# 现场点数基线（全文件，注释版计数；评估器在去注释源码上核对）。
BASELINE_GETENV_COUNT = 1          # std::getenv("HERD_MUSA_QSA_FP16_SEQS8") 恰 1 处
BASELINE_ENV_NAME_COUNT = 2        # 变量名总出现：getenv 串 + fprintf 诊断串
BASELINE_ENABLED_CALL_COUNT = 2    # fp16_seqs8_enabled()：定义 1 + 消费调用 1

ANCHOR_USE_SEQS8 = "const bool use_seqs8 = fp16_seqs8_enabled() && direct1_max == 0 && count > 4;"
ANCHOR_CHUNK8 = "if (use_seqs8 && rem > 4) chunk = std::min(8, rem);"


def strip_comments(src: str) -> str:
    """剥离 // 与 /* */ 注释，保留字符串/字符字面量原文。"""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        elif c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == q:
                    break
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _match_delim(code: str, open_pos: int, op: str, cl: str) -> int:
    depth = 0
    in_str: Optional[str] = None
    i = open_pos
    n = len(code)
    while i < n:
        c = code[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == in_str:
                in_str = None
            i += 1
            continue
        if c in ('"', "'"):
            in_str = c
        elif c == op:
            depth += 1
        elif c == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_enabled_span(clean_src: str) -> Optional[Tuple[int, int, int]]:
    """返回 (start, open_brace, end_exclusive) of fp16_seqs8_enabled definition."""
    m = re.search(r"\bstatic\s+inline\s+bool\s+fp16_seqs8_enabled\s*\(", clean_src)
    if not m:
        return None
    lb = clean_src.find("{", m.end())
    if lb < 0:
        return None
    rb = _match_delim(clean_src, lb, "{", "}")
    if rb < 0:
        return None
    return (m.start(), lb, rb + 1)


def extract_enabled_fn(clean_src: str) -> Optional[str]:
    sp = extract_enabled_span(clean_src)
    return clean_src[sp[0] : sp[2]] if sp else None


def audit_static(clean_src: str) -> List[str]:
    """静态合同评估器：返回 Rule-ID 错误列表（空 = 全绿）。"""
    errs: List[str] = []
    fn = extract_enabled_fn(clean_src)

    # R1+R2+R3：解析函数形状（全部作用域限定在函数体内，避免与同文件
    # 其他 env 开关的同形代码串扰）。
    if fn is None:
        errs.append("R6_STRIPPED: fp16_seqs8_enabled() definition missing")
    else:
        if ANCHOR_GETENV not in fn:
            errs.append("R1_DEFAULT_OFF: function must getenv HERD_MUSA_QSA_FP16_SEQS8")
        if ANCHOR_DEFAULT_FALSE not in fn:
            errs.append(
                "R1_DEFAULT_OFF: unset/empty branch must be verbatim "
                "`if (!v || !*v) return false;` (default OFF)"
            )
        if ANCHOR_ONE_TRUE not in fn:
            errs.append("R2_ON_OFF_BRANCHES: \"1\" -> true branch (with v[1] == '\\0') missing")
        if ANCHOR_ZERO_FALSE not in fn:
            errs.append("R2_ON_OFF_BRANCHES: \"0\" -> false branch (with v[1] == '\\0') missing")
        if "std::fprintf(stderr," not in fn or ANCHOR_INVALID_FPRINTF not in fn:
            errs.append(
                "R3_FAIL_CLOSED: invalid branch must fprintf to stderr naming HERD_MUSA_QSA_FP16_SEQS8"
            )
        if ANCHOR_ABORT not in fn:
            errs.append("R3_FAIL_CLOSED: invalid branch must call std::abort()")
        # 顺序：缺省 -> "1" -> "0" -> fprintf -> abort
        order = [fn.find(a) for a in (ANCHOR_DEFAULT_FALSE, ANCHOR_ONE_TRUE, ANCHOR_ZERO_FALSE,
                                      ANCHOR_INVALID_FPRINTF, ANCHOR_ABORT)]
        if -1 not in order and order != sorted(order):
            errs.append("R3_FAIL_CLOSED: branch order must be default < \"1\" < \"0\" < fprintf < abort")

    # R4：消费门控 + 无裸 getenv（全文件基线计数）。
    if ANCHOR_USE_SEQS8 not in clean_src:
        errs.append(
            "R4_CONSUMPTION_GATE: seqs8 dispatch must gate on "
            "`fp16_seqs8_enabled() && direct1_max == 0 && count > 4`"
        )
    if ANCHOR_CHUNK8 not in clean_src:
        errs.append("R4_CONSUMPTION_GATE: use_seqs8 must widen chunk to 8 (8-seq merged scan)")
    if "ov_fp16_seqs8_scan_kernel<true>" not in clean_src or "ov_fp16_seqs8_scan_kernel<false>" not in clean_src:
        errs.append("R4_CONSUMPTION_GATE: 8-seq scan kernels (true/false) must be launched under use_seqs8")
    if "ov_fp16_seqs4_scan_kernel<true>" not in clean_src:
        errs.append("R4_CONSUMPTION_GATE: seqs4 fallback path (ov_fp16_seqs4_scan_kernel) must remain")
    if clean_src.count(ANCHOR_GETENV) != BASELINE_GETENV_COUNT:
        errs.append(
            f"R4_NO_BARE_GETENV: expected exactly {BASELINE_GETENV_COUNT} getenv of {ENV_NAME} "
            f"(inside parser only), found {clean_src.count(ANCHOR_GETENV)}"
        )
    if clean_src.count(ENV_NAME) != BASELINE_ENV_NAME_COUNT:
        errs.append(
            f"R4_NO_BARE_GETENV: expected exactly {BASELINE_ENV_NAME_COUNT} occurrences of {ENV_NAME} "
            f"(getenv + fprintf), found {clean_src.count(ENV_NAME)}"
        )
    if clean_src.count("fp16_seqs8_enabled()") != BASELINE_ENABLED_CALL_COUNT:
        errs.append(
            f"R4_CONSUMPTION_GATE: expected exactly {BASELINE_ENABLED_CALL_COUNT} "
            f"fp16_seqs8_enabled() (definition + 1 call), found {clean_src.count('fp16_seqs8_enabled()')}"
        )
    return errs


def mutate_fn(clean_src: str, old: str, new: str) -> str:
    """只在解析函数 span 内做单点替换（同形代码不串扰其他开关）。"""
    sp = extract_enabled_span(clean_src)
    assert sp is not None, "mutant setup failed: parser function missing in clean source"
    start, _lb, end = sp
    fn = clean_src[start:end]
    assert old in fn, f"mutant anchor not found in parser function: {old!r}"
    return clean_src[:start] + fn.replace(old, new, 1) + clean_src[end:]


class TestQsaFp16Seqs8Default(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP_PATH.read_text(encoding="utf-8")
        cls.clean = strip_comments(cls.raw)

    # ---- R1 ----
    def test_r1_parser_exists_and_default_off_anchor(self) -> None:
        fn = extract_enabled_fn(self.clean)
        self.assertIsNotNone(fn, "R1_DEFAULT_OFF: fp16_seqs8_enabled() must be defined")
        self.assertIn(ANCHOR_GETENV, fn)
        self.assertIn(
            ANCHOR_DEFAULT_FALSE, fn,
            "R1_DEFAULT_OFF: unset/empty must return false verbatim (default OFF)",
        )

    # ---- R2 ----
    def test_r2_one_true_and_zero_false_anchors(self) -> None:
        fn = extract_enabled_fn(self.clean)
        self.assertIsNotNone(fn)
        self.assertIn(ANCHOR_ONE_TRUE, fn, "R2_ON_OFF_BRANCHES: \"1\" branch with v[1]=='\\0'")
        self.assertIn(ANCHOR_ZERO_FALSE, fn, "R2_ON_OFF_BRANCHES: \"0\" branch with v[1]=='\\0'")

    # ---- R3 ----
    def test_r3_invalid_fprintf_named_and_abort(self) -> None:
        fn = extract_enabled_fn(self.clean)
        self.assertIsNotNone(fn)
        self.assertIn("std::fprintf(stderr,", fn)
        self.assertIn(ANCHOR_INVALID_FPRINTF, fn, "R3_FAIL_CLOSED: diagnostic must name the variable")
        self.assertIn(ANCHOR_ABORT, fn, "R3_FAIL_CLOSED: invalid value must abort")
        order = [fn.find(a) for a in (ANCHOR_DEFAULT_FALSE, ANCHOR_ONE_TRUE, ANCHOR_ZERO_FALSE,
                                      ANCHOR_INVALID_FPRINTF, ANCHOR_ABORT)]
        self.assertNotIn(-1, order)
        self.assertEqual(order, sorted(order), "R3_FAIL_CLOSED: branch order must be default<1<0<fprintf<abort")

    # ---- R4 ----
    def test_r4_consumption_gate_and_baseline_counts(self) -> None:
        self.assertIn(ANCHOR_USE_SEQS8, self.clean)
        self.assertIn(ANCHOR_CHUNK8, self.clean)
        self.assertIn("ov_fp16_seqs8_scan_kernel<true>", self.clean)
        self.assertIn("ov_fp16_seqs8_scan_kernel<false>", self.clean)
        self.assertIn("ov_fp16_seqs4_scan_kernel<true>", self.clean, "seqs4 fallback must remain")
        self.assertEqual(self.clean.count(ANCHOR_GETENV), BASELINE_GETENV_COUNT,
                         "no bare getenv bypass of the parser")
        self.assertEqual(self.clean.count(ENV_NAME), BASELINE_ENV_NAME_COUNT)
        self.assertEqual(self.clean.count("fp16_seqs8_enabled()"), BASELINE_ENABLED_CALL_COUNT)

    def test_audit_clean_source_is_green(self) -> None:
        self.assertEqual(audit_static(self.clean), [])

    # ---- R5: 变异体（内存副本，被测源码只读）----
    def test_r5_mutants_killed(self) -> None:
        cases = [
            # 缺省 return false 改 return true
            ("M1_DEFAULT_TRUE", ANCHOR_DEFAULT_FALSE,
             "if (!v || !*v) return true;", "R1_DEFAULT_OFF"),
            # 删非法值 abort 分支（abort 改静默 false）
            ("M2_ABORT_REMOVED", ANCHOR_ABORT,
             "return false;", "R3_FAIL_CLOSED"),
            # "0" 分支改 true
            ("M3_ZERO_TRUE", ANCHOR_ZERO_FALSE,
             "if (v[0] == '0' && v[1] == '\\0') return true;", "R2_ON_OFF_BRANCHES"),
            # "0" 分支删除（整行清除）
            ("M4_ZERO_DELETED", ANCHOR_ZERO_FALSE, "", "R2_ON_OFF_BRANCHES"),
            # "1" 分支改 false（额外变异）
            ("M5_ONE_FALSE", ANCHOR_ONE_TRUE,
             "if (v[0] == '1' && v[1] == '\\0') return false;", "R2_ON_OFF_BRANCHES"),
        ]
        for name, old, new, expect_rule in cases:
            with self.subTest(mutant=name):
                mutant = mutate_fn(self.clean, old, new)
                self.assertNotEqual(mutant, self.clean, f"{name}: replacement must change source")
                errs = audit_static(mutant)
                self.assertTrue(errs, f"{name}: auditor must go red (non-vacuous)")
                self.assertTrue(
                    any(e.startswith(expect_rule) for e in errs),
                    f"{name}: expected rule {expect_rule}, got {errs}",
                )

    def test_r5_stripping_parser_negative(self) -> None:
        """剥离负例：删整个解析函数后评估器必须判红（非空转）。"""
        sp = extract_enabled_span(self.clean)
        self.assertIsNotNone(sp)
        start, _lb, end = sp
        stripped = self.clean[:start] + self.clean[end:]
        self.assertNotIn("fp16_seqs8_enabled() noexcept", stripped)
        errs = audit_static(stripped)
        self.assertTrue(errs, "stripped parser must be red, not vacuous-green")
        self.assertTrue(any(e.startswith("R6_STRIPPED") for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
