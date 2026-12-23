#!/usr/bin/env python3
"""Wave X43 静态合同：HERD_MUSA_GDN_PREQUANT_R2 解析缺省语义（默认 true + fail-closed）。

被测对象：`features/grouped-moe/src/imma_repack.hip` 中
`imma_musa_gdn_prequant_r2_enabled()`（以唯一签名锚定位，不再依赖绝对行号）。

现场逐字语义表（以 2026-12-17 本地源码为准）：
  - 未设（v == nullptr）      -> true（精确行：if (!v || (v[0]=='1' && v[1]=='\\0')) return true;）
  - 精确 "1"（含 v[1]=='\\0'） -> true
  - 精确 "0"（含 v[1]=='\\0'） -> false
  - 空串 ""                   -> ABORT（v[0]=='\\0'，两条合法分支均假，
                                 落入具名 fprintf + std::abort()；与未设不同，如实锁定，不写成 true）
  - 其余一切非法值            -> ABORT（具名 fprintf(stderr, "[herd-imma] invalid
                                 HERD_MUSA_GDN_PREQUANT_R2='%s' (expected 1|0); refusing to guess\\n", v)
                                 之后 std::abort()）

本文件只锁静态合同形状：
  - 解析函数存在、缺省 true 原文锚、"1"/"0" 末尾校验原文锚、具名 fprintf + abort 及先后序；
  - 精确 env 字符串在 imma_repack.hip 全文的 `std::getenv(...)` 计数基线（恰 1 处，解析函数内，
    不存在绕过解析的裸 getenv 直读）；
  - 消费点门控：全文 `if (imma_musa_gdn_prequant_r2_enabled())` 恰 2 处且定义必须先于
    两处消费点；两处消费点按源序依次对应 gates_r2 与 gates_rN，且每处块内 prequant、
    块后 serp 回退的顺序必须满足 fallback（prequant 在前、serp 在后且 serp 在块后）；
  - 变异体：翻转缺省、删 abort 分支、"0" 改 true、剥离整个解析函数、注入第二处裸 getenv，
    逐个断言评估器判红且命中期望规则 ID。
不声称已验真机：本文件不编译、不连远端、不跑 GPU。
与 HERD_MUSA_GDN_INLINE_R2、HERD_MUSA_GDN_INLINE_0SHFL 均无关，不得混写：
  所有原文锚与变异替换都严格限定在 prequant 解析函数切片内，
  禁止全文 replace（相邻 imma_musa_gdn_inline_r2_enabled 形态同形，误杀即串扰）。
与既有覆盖分工（不冒充首锁派发形态）：
  - musa_wave_cdm10a_gdn_conv_inline_test.py：以编译 harness 锁 INLINE_R2 解析与
    prequant/inline/serp 派发行为（unset/"1"/"0" 经派发结果间接观测），
    其变异体 M1 针对 INLINE_R2 的 abort、M7 针对 16B 对齐守卫，无 prequant 缺省翻转变异。
  - musa_wave_x10b2_inline_gdn_and_mixed45_test.py：以 dispatch harness 锁 0shfl 模式
    与 prequant 派发（含 def_prequant_192 未设行、preq0_* 行），同样无 prequant
    解析静态形态锚、无 getenv 计数基线、无翻转缺省变异体。
  - 本文件补：解析函数静态语义表原文锚、getenv 计数基线、翻转缺省/删 abort/"0"改true
    三变异体与剥离负例。派发行为仍由上述两文件负责。

计数与顺序基线（不依赖绝对行号）：
  - std::getenv("HERD_MUSA_GDN_PREQUANT_R2")：全文恰 1 次，位于解析函数切片内。
  - imma_musa_gdn_prequant_r2_enabled 定义签名：全文恰 1 次；getenv 必须位于该定义之后、
    且定义必须先于 gates_r2 与 gates_rN 两处 if(...) 消费点。
"""

from __future__ import annotations

import pathlib
import unittest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "imma_repack.hip"
ENV_NAME = "HERD_MUSA_GDN_PREQUANT_R2"
FUNC_NAME = "imma_musa_gdn_prequant_r2_enabled"

# ---- 现场原文锚（逐字取自 imma_repack.hip:11725-11737） ----
ANCHOR_DEF = "static inline bool imma_musa_gdn_prequant_r2_enabled() noexcept {"
ANCHOR_GETENV = 'std::getenv("HERD_MUSA_GDN_PREQUANT_R2")'
ANCHOR_DEFAULT_TRUE = "if (!v || (v[0] == '1' && v[1] == '\\0')) return true;"
ANCHOR_ZERO_FALSE = "if (v[0] == '0' && v[1] == '\\0') return false;"
ANCHOR_FPRINTF = "std::fprintf(stderr,"
ANCHOR_INVALID_MSG = "invalid HERD_MUSA_GDN_PREQUANT_R2='%s'"
ANCHOR_ABORT = "std::abort();"
ANCHOR_CONSUME = "if (imma_musa_gdn_prequant_r2_enabled())"

# ---- 唯一性与相对顺序锚（上游代码增删会漂移绝对行号，不锁行号） ----
BASELINE_GETENV_COUNT = 1
EXPECTED_CONSUME = (
    # (消费点标签, 块内 prequant 分发符号, 块后 serp 回退符号)
    ("gates_r2", "imma_mixed2_u4u8_prequant_gdn_conv_r2(", "imma_launch_gdn_mixed2_conv_gates_serp_r2("),
    ("gates_rN", "imma_mixed2_u4u8_prequant_gdn_conv_rN(", "imma_launch_gdn_mixed2_conv_gates_serp_rN("),
)

# 规则 ID（评估器输出）
R0_FUNC_MISSING = "R0_FUNC_MISSING"
R1_DEFAULT_TRUE = "R1_DEFAULT_TRUE"
R2_ZERO_FALSE = "R2_ZERO_FALSE"
R3_FAILCLOSED = "R3_FAILCLOSED"
R4_GETENV_COUNT = "R4_GETENV_COUNT"
R5_CONSUME_DISPATCH = "R5_CONSUME_DISPATCH"
R6_CONSUME_FALLBACK = "R6_CONSUME_FALLBACK"


def extract_slice(text: str) -> tuple[str, int] | None:
    """按花括号平衡提取解析函数定义切片，扫描时跳过字符串/字符字面量与注释。

    返回 (切片文本, 定义起始下标)，找不到返回 None。
    """
    start = text.find(ANCHOR_DEF)
    if start < 0:
        # 退化探测：函数名定义形态（签名锚漂移时仍能定位，但评估器会因缺签名锚判红）
        idx = text.find(f"bool {FUNC_NAME}()")
        if idx < 0:
            return None
        start = text.rfind("static", 0, idx)
        if start < 0:
            start = idx
    brace_open = text.find("{", start)
    if brace_open < 0:
        return None
    depth = 0
    i = brace_open
    n = len(text)
    while i < n:
        c = text[i]
        two = text[i : i + 2]
        if two == "//":
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        if two == "/*":
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if c in ("'", '"'):
            quote = c
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1], start
        i += 1
    return None


def line_of(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def evaluate(full_text: str, slice_text: str | None) -> list[str]:
    """静态合同评估器：返回命中的规则 ID 列表（空 = 全绿）。"""
    errs: list[str] = []
    if slice_text is None:
        return [R0_FUNC_MISSING]
    if ANCHOR_DEF not in slice_text:
        errs.append(R0_FUNC_MISSING)
    if ANCHOR_DEFAULT_TRUE not in slice_text:
        errs.append(R1_DEFAULT_TRUE)
    if ANCHOR_ZERO_FALSE not in slice_text:
        errs.append(R2_ZERO_FALSE)
    # fail-closed：具名 fprintf 与 abort 都在切片内，且 fprintf 在 abort 之前
    pos_fprintf = slice_text.find(ANCHOR_FPRINTF)
    pos_invalid = slice_text.find(ANCHOR_INVALID_MSG)
    pos_abort = slice_text.find(ANCHOR_ABORT)
    if pos_fprintf < 0 or pos_invalid < 0 or pos_abort < 0 or not (pos_fprintf < pos_invalid < pos_abort):
        errs.append(R3_FAILCLOSED)
    # getenv 计数基线：全文恰 1 次且落在切片内（禁止绕过解析的裸直读）
    if full_text.count(ANCHOR_GETENV) != BASELINE_GETENV_COUNT or slice_text.count(ANCHOR_GETENV) != 1:
        errs.append(R4_GETENV_COUNT)
    # 消费点门控：恰 2 处 if(解析())，块内 prequant 在前、块后 serp 回退在后
    consume_positions = []
    idx = full_text.find(ANCHOR_CONSUME)
    while idx >= 0:
        consume_positions.append(idx)
        idx = full_text.find(ANCHOR_CONSUME, idx + 1)
    if len(consume_positions) != len(EXPECTED_CONSUME):
        errs.append(R5_CONSUME_DISPATCH)
        errs.append(R6_CONSUME_FALLBACK)
    else:
        for pos, (_label, preq_sym, serp_sym) in zip(consume_positions, EXPECTED_CONSUME):
            window = full_text[pos : pos + 6000]
            p_preq = window.find(preq_sym)
            p_serp = window.find(serp_sym)
            if p_preq < 0:
                errs.append(R5_CONSUME_DISPATCH)
            if p_serp < 0 or (p_preq >= 0 and p_serp < p_preq):
                errs.append(R6_CONSUME_FALLBACK)
    return errs


def replace_once(container: str, old: str, new: str, label: str) -> str:
    cnt = container.count(old)
    if cnt != 1:
        raise AssertionError(f"变异锚 {label} 在限定作用域内命中 {cnt} 次（期望恰 1 次）：{old!r}")
    return container.replace(old, new, 1)


class TestGdnPrequantR2DefaultContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.full_text = SRC.read_text(encoding="utf-8", errors="ignore")
        extracted = extract_slice(cls.full_text)
        if extracted is None:
            cls.slice_text = None
            cls.slice_start = -1
        else:
            cls.slice_text, cls.slice_start = extracted

    # -- R1/R2/R3/R4 + 基线行号：解析静态合同 --
    def test_r1r2r3_parse_contract_and_relative_anchors(self) -> None:
        self.assertIsNotNone(self.slice_text, f"未找到解析函数切片：{ANCHOR_DEF}")
        assert self.slice_text is not None
        # 函数存在且签名锚为现场形态
        self.assertIn(ANCHOR_DEF, self.slice_text)
        # 定义签名必须全文唯一；getenv 必须在同一解析函数切片内且晚于函数签名。
        self.assertEqual(self.full_text.count(ANCHOR_DEF), 1)
        # 缺省/显式 1 -> true（原文锚）
        self.assertIn(ANCHOR_DEFAULT_TRUE, self.slice_text)
        # 精确 0 -> false（原文锚，含末尾校验 v[1]=='\\0')
        self.assertIn(ANCHOR_ZERO_FALSE, self.slice_text)
        # 非法值分支：具名 fprintf 在 abort 之前（顺序锁 fail-closed）
        self.assertLess(self.slice_text.find(ANCHOR_FPRINTF), self.slice_text.find(ANCHOR_INVALID_MSG))
        self.assertLess(self.slice_text.find(ANCHOR_INVALID_MSG), self.slice_text.find(ANCHOR_ABORT))
        # getenv 唯一性：全文恰 1 次且在切片内
        self.assertEqual(self.full_text.count(ANCHOR_GETENV), BASELINE_GETENV_COUNT)
        self.assertEqual(self.slice_text.count(ANCHOR_GETENV), 1)
        # 相对顺序：函数定义早于 getenv，且 getenv 的绝对位置与切片起点严格对齐。
        getenv_off = self.full_text.find(ANCHOR_GETENV)
        self.assertEqual(getenv_off, self.slice_start + self.slice_text.find(ANCHOR_GETENV))
        self.assertLess(self.slice_start, getenv_off)
        self.assertLess(getenv_off, self.slice_start + len(self.slice_text))
        # 评估器对现场源码全绿（非空转：后续变异体证明它会判红）
        self.assertEqual(evaluate(self.full_text, self.slice_text), [])

    # -- R5/R6：消费点门控与 false 回退既有路径 --
    def test_r5r6_consume_dispatch_and_fallback(self) -> None:
        positions: list[int] = []
        idx = self.full_text.find(ANCHOR_CONSUME)
        while idx >= 0:
            positions.append(idx)
            idx = self.full_text.find(ANCHOR_CONSUME, idx + 1)
        self.assertEqual(len(positions), len(EXPECTED_CONSUME),
                         f"消费点 if({FUNC_NAME}()) 命中 {len(positions)} 处，基线 {len(EXPECTED_CONSUME)} 处")
        # 解析函数定义必须先于所有消费点，消费点本身保持源序 gates_r2 -> gates_rN。
        self.assertLess(self.slice_start, positions[0])
        self.assertLess(positions[0], positions[1])
        for pos, (label, preq_sym, serp_sym) in zip(positions, EXPECTED_CONSUME):
            window = self.full_text[pos : pos + 6000]
            self.assertIn(preq_sym, window, f"{label} 块内未见 prequant 分发 {preq_sym}")
            self.assertIn(serp_sym, window, f"{label} 块后未见 serp 回退 {serp_sym}")
            self.assertLess(window.find(preq_sym), window.find(serp_sym),
                            f"{label} 须块内 prequant 在前、块后 serp 回退在后（false 时回退既有路径）")

    # -- 变异体：逐个断言被杀（只替换内存副本中的切片，全文其余部分不动） --
    def _mutated_full_and_slice(self, mutate) -> tuple[str, str]:
        assert self.slice_text is not None
        new_slice = mutate(self.slice_text)
        new_full = self.full_text[: self.slice_start] + new_slice + self.full_text[self.slice_start + len(self.slice_text) :]
        return new_full, new_slice

    def test_mutants_killed(self) -> None:
        assert self.slice_text is not None

        # M1 翻转缺省：未设由 true 改 false -> 期望红 R1_DEFAULT_TRUE
        def m1(s: str) -> str:
            flipped = "if (!v) return false;\n        if ((v[0] == '1' && v[1] == '\\0')) return true;"
            return replace_once(s, ANCHOR_DEFAULT_TRUE, flipped, "M1")

        full, sl = self._mutated_full_and_slice(m1)
        self.assertIn(R1_DEFAULT_TRUE, evaluate(full, sl))

        # M2 删非法值 abort 分支（abort 改静默 return false）-> 期望红 R3_FAILCLOSED
        def m2(s: str) -> str:
            return replace_once(s, ANCHOR_ABORT, "return false;", "M2")

        full, sl = self._mutated_full_and_slice(m2)
        self.assertIn(R3_FAILCLOSED, evaluate(full, sl))

        # M3 把 "0" 分支改成 return true -> 期望红 R2_ZERO_FALSE
        def m3(s: str) -> str:
            return replace_once(s, ANCHOR_ZERO_FALSE,
                                "if (v[0] == '0' && v[1] == '\\0') return true;", "M3")

        full, sl = self._mutated_full_and_slice(m3)
        self.assertIn(R2_ZERO_FALSE, evaluate(full, sl))

        # M4 剥离负例：删整个解析函数 -> 评估器判红非空转（R0_FUNC_MISSING 且切片为 None）
        stripped_full = self.full_text[: self.slice_start] + self.full_text[self.slice_start + len(self.slice_text) :]
        stripped = extract_slice(stripped_full)
        self.assertIsNone(stripped)
        errs = evaluate(stripped_full, None)
        self.assertTrue(errs, "剥离解析函数后评估器必须判红（非空转）")
        self.assertIn(R0_FUNC_MISSING, errs)

        # M5 注入第二处裸 getenv（绕过解析直读）-> 期望红 R4_GETENV_COUNT
        def m5(s: str) -> str:
            return s  # 切片不变；变异发生在全文副本的消费点之后

        full5, sl5 = self._mutated_full_and_slice(m5)
        anchor_inject_at = full5.find(ANCHOR_CONSUME)
        self.assertGreaterEqual(anchor_inject_at, 0)
        injected = full5[:anchor_inject_at] + ANCHOR_GETENV + "; " + full5[anchor_inject_at:]
        self.assertIn(R4_GETENV_COUNT, evaluate(injected, sl5))


if __name__ == "__main__":
    unittest.main()
