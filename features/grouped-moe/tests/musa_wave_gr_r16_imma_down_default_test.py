#!/usr/bin/env python3
"""Wave X38-3: GR R16 native IMMA down 开关默认 ON + fail-closed 静态合同。

对象：`features/grouped-moe/src/imma_repack.hip` 的
`musa_gr_r16_imma_down_enabled()`（现场 :17862-17873）解析
`HERD_MUSA_GR_R16_IMMA_DOWN`：未设/空 -> true（默认 ON），`"1"` -> true，
`"0"` -> false，非法值具名 fprintf + abort。消费点在 :18849-18857
GR down 发射链：条件命中走 `imma_gr_down_imma_r16_kernel`，else 回退
`imma_gr_down_prequant_r8_2half_grid_kernel`。

本测试只锁静态合同形状（默认 ON、合法分支、fail-closed、消费点门控、
无裸 getenv 直读）；端到端 `b16_288` 隔离结论以 AGENTS.md §7.15/§7.17
台账为准，本测试不声称已验真机。

现场点数基线（2026-12-17 复核 imma_repack.hip）：
- `getenv("HERD_MUSA_GR_R16_IMMA_DOWN")` 全文恰 1 处（:17863，函数内）；
- `musa_gr_r16_imma_down_enabled` 全文恰 2 处（定义 :17862 + 消费点 :18850）。
"""

from pathlib import Path
import unittest

SRC = Path(__file__).resolve().parents[1] / "src" / "imma_repack.hip"

FN_HEADER = "static inline bool musa_gr_r16_imma_down_enabled() noexcept {"
ENV_NAME = "HERD_MUSA_GR_R16_IMMA_DOWN"

ANCHOR_DEFAULT_TRUE = "if (!v || v[0] == '\\0') return true;"
ANCHOR_ONE_TRUE = "if (v[0] == '1' && v[1] == '\\0') return true;"
ANCHOR_ZERO_FALSE = "if (v[0] == '0' && v[1] == '\\0') return false;"
ANCHOR_FPRINTF_OPEN = "std::fprintf(stderr,"
ANCHOR_FPRINTF_NAME = "invalid HERD_MUSA_GR_R16_IMMA_DOWN='%s' (expected unset, 0, or 1)"
ANCHOR_ABORT = "std::abort();"

GATE_ANCHOR = (
    "} else if (!w_down.is_u4 && ((reinterpret_cast<uintptr_t>(fast_seg_u32) & 15u) == 0u) &&\n"
    "                   musa_gr_r16_imma_down_enabled()) {\n"
    "            imma_gr_down_imma_r16_kernel<<<dgrid, 128, 0, s>>>("
)
FALLBACK_KERNEL = "imma_gr_down_prequant_r8_2half_grid_kernel<false, false><<<dgrid_2half_grid, 256, 0, s>>>"


def extract_fn(text: str) -> str:
    """提取解析函数定义全文（头行到匹配的闭合大括号）。"""
    start = text.find(FN_HEADER)
    if start < 0:
        return ""
    depth = 0
    for i in range(start + len(FN_HEADER) - 1, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return ""


def evaluate_fn(fn_text: str) -> list[str]:
    """对函数文本评估 R1..R4，返回红项名（有序）；空 = 全绿。"""
    reds: list[str] = []
    if not fn_text:
        return ["R0_FN_EXISTS", "R1_DEFAULT_TRUE", "R2_ONE_TRUE", "R3_ZERO_FALSE", "R4_FAIL_CLOSED"]
    if FN_HEADER not in fn_text:
        reds.append("R0_FN_EXISTS")
    if ANCHOR_DEFAULT_TRUE not in fn_text:
        reds.append("R1_DEFAULT_TRUE")
    if ANCHOR_ONE_TRUE not in fn_text:
        reds.append("R2_ONE_TRUE")
    if ANCHOR_ZERO_FALSE not in fn_text:
        reds.append("R3_ZERO_FALSE")
    pos_fprintf = fn_text.find(ANCHOR_FPRINTF_OPEN)
    pos_name = fn_text.find(ANCHOR_FPRINTF_NAME)
    pos_abort = fn_text.find(ANCHOR_ABORT)
    if not (0 <= pos_fprintf < pos_name < pos_abort):
        reds.append("R4_FAIL_CLOSED")
    return reds


def evaluate_full(text: str) -> list[str]:
    """对全文副本评估 R1..R5（R5 = 消费点门控 + 无裸 getenv）。"""
    reds = evaluate_fn(extract_fn(text))
    gate_pos = text.find(GATE_ANCHOR)
    if gate_pos < 0:
        reds.append("R5_GATE_ANCHOR")
    else:
        window = text[gate_pos : gate_pos + 1200]
        if FALLBACK_KERNEL not in window:
            reds.append("R5_FALLBACK")
        callee = text.find("musa_gr_r16_imma_down_enabled()", gate_pos)
        launch = text.find("imma_gr_down_imma_r16_kernel<<<", gate_pos)
        if callee < 0 or launch < 0 or callee > launch:
            reds.append("R5_GATE_BEFORE_LAUNCH")
    if text.count('getenv("HERD_MUSA_GR_R16_IMMA_DOWN")') != 1:
        reds.append("R5_SINGLE_GETENV")
    return reds


class GrR16ImmaDownDefaultLiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8")
        cls.fn = extract_fn(cls.text)

    def test_fn_extracted_with_all_anchors(self) -> None:
        self.assertTrue(self.fn, "musa_gr_r16_imma_down_enabled 函数提取为空")
        self.assertIn("\\0", self.fn)
        self.assertIn("std::abort();", self.fn)

    def test_live_fn_green(self) -> None:
        self.assertEqual([], evaluate_fn(self.fn))

    def test_live_full_green(self) -> None:
        self.assertEqual([], evaluate_full(self.text))

    def test_single_getenv_baseline(self) -> None:
        # 点数基线：getenv 该变量全文恰 1 处（:17863 函数内），无裸直读。
        self.assertEqual(1, self.text.count('getenv("HERD_MUSA_GR_R16_IMMA_DOWN")'))
        self.assertEqual(2, self.text.count("musa_gr_r16_imma_down_enabled"))

    def test_consumer_gate_before_launch_and_fallback(self) -> None:
        gate_pos = self.text.find(GATE_ANCHOR)
        self.assertGreaterEqual(gate_pos, 0, "消费点门控锚未命中")
        window = self.text[gate_pos : gate_pos + 1200]
        self.assertIn(FALLBACK_KERNEL, window)
        callee = self.text.find("musa_gr_r16_imma_down_enabled()", gate_pos)
        launch = self.text.find("imma_gr_down_imma_r16_kernel<<<", gate_pos)
        self.assertLess(callee, launch)

    def test_not_implicit_up_domain(self) -> None:
        # 本域只锁 down；up 开关默认 OFF 的锚不得被误锁成 true。
        self.assertIn("musa_gr_r16_imma_up_enabled", self.text)
        self.assertNotIn(
            "if (!v || v[0] == '\\0') return true;\n    if (v[0] == '1' && v[1] == '\\0') return true;\n"
            "    if (v[0] == '0' && v[1] == '\\0') return false;\n    std::fprintf(stderr,\n"
            "                 \"[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_IMMA_UP",
            self.text,
        )


class GrR16ImmaDownMutantTest(unittest.TestCase):
    """变异体在内存全文副本上进行，作用域限解析函数；评估器须逐个判红。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = SRC.read_text(encoding="utf-8")

    def _mutate_fn(self, old: str, new: str) -> str:
        fn = extract_fn(self.text)
        self.assertEqual(1, fn.count(old), f"变异锚非唯一命中: {old!r}")
        return self.text.replace(fn, fn.replace(old, new, 1), 1)

    def test_mutant_m1_default_true_to_false_killed(self) -> None:
        mutated = self._mutate_fn(ANCHOR_DEFAULT_TRUE, "if (!v || v[0] == '\\0') return false;")
        self.assertEqual(["R1_DEFAULT_TRUE"], evaluate_full(mutated))

    def test_mutant_m2_delete_fail_closed_branch_killed(self) -> None:
        block = (
            "    std::fprintf(stderr,\n"
            "                 \"[herd-imma] FATAL: invalid HERD_MUSA_GR_R16_IMMA_DOWN='%s' (expected unset, 0, or 1)\\n\",\n"
            "                 v);\n"
            "    std::abort();\n"
        )
        mutated = self._mutate_fn(block, "")
        self.assertEqual(["R4_FAIL_CLOSED"], evaluate_full(mutated))

    def test_mutant_m3_zero_to_true_killed(self) -> None:
        mutated = self._mutate_fn(ANCHOR_ZERO_FALSE, "if (v[0] == '0' && v[1] == '\\0') return true;")
        self.assertEqual(["R3_ZERO_FALSE"], evaluate_full(mutated))

    def test_mutant_m4_one_to_false_killed(self) -> None:
        mutated = self._mutate_fn(ANCHOR_ONE_TRUE, "if (v[0] == '1' && v[1] == '\\0') return false;")
        self.assertEqual(["R2_ONE_TRUE"], evaluate_full(mutated))

    def test_strip_negative_fn_removed_red(self) -> None:
        fn = extract_fn(self.text)
        self.assertTrue(fn)
        stripped = self.text.replace(fn, "", 1)
        reds = evaluate_full(stripped)
        self.assertTrue(reds, "删解析函数后评估器仍绿 —— 空转")
        self.assertIn("R1_DEFAULT_TRUE", reds)
        self.assertIn("R4_FAIL_CLOSED", reds)


if __name__ == "__main__":
    unittest.main(verbosity=2)
