#!/usr/bin/env python3
"""Wave X43 静态合同: HERD_MUSA_GDN_FP16_FIXED_R8 缺省 true 与 fail-closed 形状.

本文件只锁 `features/leapquant-v3/src/gdn_leap.hip` 中解析函数
`musa_gdn_fp16_fixed_rows_r8_enabled()` (现场约 9927 行, getenv 约 9929 行)
的当前字面语义: 未设/空/"1" -> true (默认 ON), "0" -> false, 非法值
具名 fprintf + std::abort() fail-closed; 以及消费点
`rows >= 5 && rows <= 8` 分支同时要求主体开关与本开关为真.

去重记录 (2026-12-17 现场检索):
- 旧文件 `features/leapquant-v3/tests/musa_wave_x40_gdn_r8_cliff_test.py`
  已动态 CCT 断言缺省 true (其 valid_table: None/""/"1" -> "1", "0" -> "0")
  且含删 abort 变异体 M_DYN_09, R1 静态仅子串断言 env 名与 std::abort()
  (该文件 395-401 行). 但它没有翻转缺省变异体 (缺省 return true 改
  return false)、没有把 "0" 分支改成 return true 的变异体, 静态锚也未
  逐字锁定缺省表达式与零分支. 故不满足"同时断言缺省 true 且含翻转缺省
  变异体"的去重停建条件, 本域按工单新建并在此注明旧提及点.
- `features/grouped-moe/tests/musa_wave_o20r2_adversarial_test.py` 只测
  主体 `musa_gdn_fp16_fixed_rows_enabled`, 与本域独立无关.

边界: 静态合同只锁当前默认 true 与 fail-closed 形状; 不声称已验真机;
与主体 `HERD_MUSA_GDN_FP16_FIXED` (rows 1..4 路径) 的缺省结论独立,
不混写; 与 GDN 线性注意力质量结论无关. 本测试只读被测源码, 变异体
全部作用于内存副本, 作用域限本解析函数切片 (门控变异体限门控锚行).
"""

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GDN = REPO / "features/leapquant-v3/src/gdn_leap.hip"

ENV_R8 = "HERD_MUSA_GDN_FP16_FIXED_R8"
FN_R8 = "musa_gdn_fp16_fixed_rows_r8_enabled"
FN_MAIN = "musa_gdn_fp16_fixed_rows_enabled"

# 现场逐字锚 (gdn_leap.hip:9927-9941, 2026-12-17 复核; 行号仅注释, 断言用原文).
ANCHOR_FN_SIG = "static inline bool musa_gdn_fp16_fixed_rows_r8_enabled() noexcept {"
ANCHOR_GETENV = 'const char* value = std::getenv("HERD_MUSA_GDN_FP16_FIXED_R8");'
ANCHOR_DEFAULT_TRUE = "if (!value || !*value || (value[0] == '1' && value[1] == '\\0')) return true;"
ANCHOR_ZERO_FALSE = "if (value[0] == '0' && value[1] == '\\0') return false;"
ANCHOR_FAILCLOSED_MSG = '"[herd-musa] invalid HERD_MUSA_GDN_FP16_FIXED_R8=\'%s\' "'
ANCHOR_ABORT = "std::abort();"
# 基线: 全文件精确 env 字符串的 getenv 次数 (限 gdn_leap.hip). 现场=1,
# 唯一直读点在解析函数内; 新增第二处裸 getenv 即绕过解析 -> 判红.
BASELINE_GETENV_R8_COUNT = 1
# 门控消费锚 (gdn_leap.hip:9992-9993, 允许换行/空白浮动).
GATE_RE = re.compile(
    r"rows\s*>=\s*5\s*&&\s*rows\s*<=\s*8\s*&&\s*"
    + FN_MAIN + r"\s*\(\s*\)\s*&&\s*\n\s*" + FN_R8 + r"\s*\(\s*\)"
)


def extract_fn_slice(src: str, fn_name: str) -> str:
    """按花括号配平提取函数定义切片; 找不到返回空串."""
    idx = src.find(fn_name)
    if idx < 0:
        return ""
    start = src.rfind("\n", 0, idx) + 1
    brace = src.find("{", idx)
    if brace < 0:
        return ""
    depth = 0
    for i in range(brace, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
    return ""


def evaluate(slice_text: str, full_src: str) -> list:
    """静态评估器: 返回被违反的规则 id 列表 (空 = 全绿). 输入为内存副本."""
    errs = []
    if not slice_text:
        return ["R8_FN_MISSING"]
    if ANCHOR_FN_SIG not in slice_text:
        errs.append("R8_FN_SIG")
    if ANCHOR_GETENV not in slice_text:
        errs.append("R8_GETENV_ANCHOR")
    if ANCHOR_DEFAULT_TRUE not in slice_text:
        errs.append("R8_DEFAULT_TRUE")
    if ANCHOR_ZERO_FALSE not in slice_text:
        errs.append("R8_ZERO_FALSE")
    if ANCHOR_FAILCLOSED_MSG not in slice_text or ANCHOR_ABORT not in slice_text:
        errs.append("R8_FAILCLOSED")
    if full_src.count('std::getenv("HERD_MUSA_GDN_FP16_FIXED_R8")') != BASELINE_GETENV_R8_COUNT:
        errs.append("R8_GETENV_COUNT")
    if not GATE_RE.search(full_src):
        errs.append("R8_GATE")
    return errs


def replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"anchor not unique ({text.count(old)}x): {old[:60]!r}"
    return text.replace(old, new, 1)


class X43GdnFp16FixedR8DefaultTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = GDN.read_text(encoding="utf-8", errors="ignore")
        cls.slice_text = extract_fn_slice(cls.src, FN_R8)

    def test_live_contract_green(self) -> None:
        self.assertTrue(self.slice_text, f"{FN_R8} slice missing in gdn_leap.hip")
        self.assertEqual(evaluate(self.slice_text, self.src), [])

    def test_getenv_baseline_count(self) -> None:
        # 独立复核基线计数本身 (防 evaluate 自证): 精确字符串全文件仅 1 次.
        self.assertEqual(
            self.src.count('std::getenv("HERD_MUSA_GDN_FP16_FIXED_R8")'),
            BASELINE_GETENV_R8_COUNT,
        )

    def test_mutant_flip_default_killed(self) -> None:
        # 变异体1: 翻转缺省 (缺省分支 return true -> return false), 切片内作用.
        mut = replace_once(
            self.slice_text,
            "if (!value || !*value || (value[0] == '1' && value[1] == '\\0')) return true;",
            "if (!value || !*value || (value[0] == '1' && value[1] == '\\0')) return false;",
        )
        self.assertNotEqual(mut, self.slice_text)
        self.assertIn("R8_DEFAULT_TRUE", evaluate(mut, self.src))

    def test_mutant_drop_abort_killed(self) -> None:
        # 变异体2: 删非法值 abort 分支的 std::abort(); 调用.
        mut = replace_once(self.slice_text, ANCHOR_ABORT, "")
        self.assertNotEqual(mut, self.slice_text)
        self.assertIn("R8_FAILCLOSED", evaluate(mut, self.src))

    def test_mutant_zero_true_killed(self) -> None:
        # 变异体3: 把 "0" 分支改成 return true.
        mut = replace_once(
            self.slice_text,
            "if (value[0] == '0' && value[1] == '\\0') return false;",
            "if (value[0] == '0' && value[1] == '\\0') return true;",
        )
        self.assertNotEqual(mut, self.slice_text)
        self.assertIn("R8_ZERO_FALSE", evaluate(mut, self.src))

    def test_mutant_gate_drop_r8_killed(self) -> None:
        # 变异体4 (加严): 门控删去本 R8 解析要求, 只留主体开关.
        mut_src = replace_once(
            self.src,
            "musa_gdn_fp16_fixed_rows_enabled() &&\n               musa_gdn_fp16_fixed_rows_r8_enabled()",
            "musa_gdn_fp16_fixed_rows_enabled()",
        )
        self.assertNotEqual(mut_src, self.src)
        self.assertIn("R8_GATE", evaluate(self.slice_text, mut_src))

    def test_negative_control_stripped_fn_red(self) -> None:
        # 剥离负例: 删本解析函数后评估器必须判红 (非空转).
        errs = evaluate("", self.src)
        self.assertTrue(errs, "empty slice must be red")
        self.assertIn("R8_FN_MISSING", errs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
