#!/usr/bin/env python3
"""Wave X44：rows==3 的 2+1 分解第 3 行输入偏移对抗合同（RED 先行，只读静态审计）。

被审对象（只读，禁止本文件改实现）：
  - features/grouped-moe/src/imma_repack.hip
    imma_mixed_u4u8_decode 的 rows==3 分支：前 2 行走 R2 核（x 基址不变），
    第 3 行（row index 2）输出偏移为 oy[i] + 2*n_out（正确），输入基址须为
    x + 2*2048 == x + 4096。现场锚点（2026-12-17 复核）：launch_rN<1> 调用写
    `x + 2048`（= 第 2 行，row index 1），第 3 行会重复读 row 1 的激活、
    漏读 row 2，属真码 Bug。
  - features/grouped-moe/src/seams.cpp
    herd_imma_qsa_mixed_prep_rN 的 rows==3 host 2+1 分解：第二腿
    desc.x 须为 x + 4096；其余偏移 qg_out+16384（2*8192）、q_out+8192
    （2*4096）、pos+2、turn0+2、at+4 均为 row index 2 的 2 倍步进，正确，
    本合同一并钉死防连带误删。

步进语义：x 行宽恒为 2048 float（n_in==2048 守卫在位），row 2 起点偏移
= 2 * 2048 = 4096。等价写法（4096 / 2*2048 / size_t(2)*2048 等）均放行，
按算术表达式求值后比对，禁止以裸字面量 2048 蒙混。

需求（保序）：
  R1 imma 侧：rows==3 的 R1 腿输入表达式求值 == 4096，且输出腿保留
     `+ size_t(2) * ... n_out` 的 2 倍行偏移语义。
  R2 seams 侧：rows==3 第二腿 desc.x 表达式求值 == 4096，且其余五项
     第二腿偏移（16384/8192/+2/+2/at+4）齐全。
  R3 变异体：把任一被审表达式改回裸 2048（或删第二腿偏移）须被审计杀死；
     正确形态（4096 与 2*2048 两种写法）须通过。

既有合同查重：musa_wave_qsa_prep_rows3_test.py 的 SECOND_LEG_PATTERNS 与
正控样本把 `desc.x = x + 2048` 固化为期望（该测试文件不在本轮 QA 归属内，
仅在交付中报告其钉死位置）；本文件以行宽语义独立复核，二者冲突时以本
合同（2*2048 步进）为准，旧测试须由实现域同步订正。

纯标准库静态审计：不编译、不连远端、不改源码。
Run:
  PYTHONDONTWRITEBYTECODE=1 python3 \
      features/grouped-moe/tests/musa_wave_x44_rows3_input_offset_test.py
"""

from __future__ import annotations

import ast
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
SEAMS_CPP = ROOT / "features/grouped-moe/src/seams.cpp"

X_ROW_STRIDE = 2048
ROW2_OFFSET = 2 * X_ROW_STRIDE  # 4096

# rows==3 的 R1 腿：launch_rN(std::integral_constant<int, 1>{}, x + <expr>, toy)
IMMA_LEG_RE = re.compile(
    r"launch_rN\(\s*std::integral_constant<int,\s*1>\{\}\s*,\s*x\s*\+\s*([^,]+),\s*toy\s*\)"
)
# seams 第二腿：desc.x = x + <expr>;
SEAMS_X_RE = re.compile(r"\bdesc\.x\s*=\s*x\s*\+\s*([^;]+);")

SEAMS_OTHER_OFFSETS = (
    r"\bdesc\.qg_out\s*=\s*qg_out\s*\+\s*16384\b",
    r"\bdesc\.q_out\s*=\s*q_out\s*\+\s*8192\b",
    r"\bdesc\.pos\s*=\s*pos\s*\+\s*2\b",
    r"\bdesc\.turn0\s*=\s*turn0\s*\+\s*2\b",
    r"\bdesc\.at\s*=\s*at\s*\?\s*at\s*\+\s*4\s*:\s*nullptr\b",
)


def eval_offset(expr: str):
    """安全求值纯整型偏移表达式；不支持的形态返回 None（审计判红）。"""
    e = re.sub(r"\b(?:size_t|int|unsigned(?:\s+int)?|long(?:\s+long)?)\s*\(\s*(\d+)\s*\)", r"\1", expr)
    e = re.sub(r"(\d+)u\b", r"\1", e)
    e = re.sub(r"\s+", "", e)
    if not e or re.search(r"[^0-9+*()]", e):
        return None
    try:
        tree = ast.parse(e, mode="eval")
    except SyntaxError:
        return None

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
            left, right = ev(node.left), ev(node.right)
            if left is None or right is None:
                return None
            return left + right if isinstance(node.op, ast.Add) else left * right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            val = ev(node.operand)
            return -val if val is not None else None
        return None

    return ev(tree)


def audit_imma(src: str) -> list[str]:
    errs: list[str] = []
    hits = list(IMMA_LEG_RE.finditer(src))
    if not hits:
        errs.append("R1: rows==3 R1 leg (launch_rN<1>(..., x + <off>, toy)) not found")
    for m in hits:
        val = eval_offset(m.group(1))
        if val != ROW2_OFFSET:
            errs.append(
                f"R1 RED: row-2 input offset `{m.group(1).strip()}` evaluates to {val}, "
                f"expected {ROW2_OFFSET} (= 2 * {X_ROW_STRIDE}); bare 2048 re-reads row 1"
            )
    if not re.search(r"\btoy\[i\]\s*=\s*oy\[i\]\s*\+\s*size_t\(2\)\s*\*\s*size_t\(om\[i\]\.n_out\)", src):
        errs.append("R1: output row-2 offset `oy[i] + size_t(2) * om[i].n_out` missing")
    return errs


def audit_seams(src: str) -> list[str]:
    errs: list[str] = []
    hits = list(SEAMS_X_RE.finditer(src))
    if not hits:
        errs.append("R2: second-leg `desc.x = x + <off>;` not found")
    for m in hits:
        val = eval_offset(m.group(1))
        if val != ROW2_OFFSET:
            errs.append(
                f"R2 RED: desc.x offset `{m.group(1).strip()}` evaluates to {val}, "
                f"expected {ROW2_OFFSET} (= 2 * {X_ROW_STRIDE}); bare 2048 re-reads row 1"
            )
    for pat in SEAMS_OTHER_OFFSETS:
        if not re.search(pat, src):
            errs.append(f"R2: second-leg offset missing: {pat}")
    return errs


GOOD_IMMA = """
        launch_rN(std::integral_constant<int, 2>{}, x, oy);
        for (int i = 0; i < count; ++i) toy[i] = oy[i] + size_t(2) * size_t(om[i].n_out);
        return launch_rN(std::integral_constant<int, 1>{}, x + 4096, toy);
"""
GOOD_IMMA_ALT = GOOD_IMMA.replace("x + 4096", "x + size_t(2) * 2048")
BAD_IMMA = GOOD_IMMA.replace("x + 4096", "x + 2048")

GOOD_SEAMS = """
        desc.rows = 1;
        desc.x = x + 4096;
        desc.qg_out = qg_out + 16384;
        desc.q_out = q_out + 8192;
        desc.pos = pos + 2;
        desc.turn0 = turn0 + 2;
        desc.at = at ? at + 4 : nullptr;
"""
BAD_SEAMS = GOOD_SEAMS.replace("x + 4096", "x + 2048")


class TestRows3InputOffset(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip = REPACK_HIP.read_text(encoding="utf-8", errors="replace")
        cls.seams = SEAMS_CPP.read_text(encoding="utf-8", errors="replace")

    def test_r1_imma_row2_input_offset(self) -> None:
        errs = audit_imma(self.hip)
        self.assertEqual(errs, [], "R1 RED:\n" + "\n".join(errs))

    def test_r2_seams_desc_x_offset(self) -> None:
        errs = audit_seams(self.seams)
        self.assertEqual(errs, [], "R2 RED:\n" + "\n".join(errs))

    def test_r3_mutants_killed(self) -> None:
        self.assertEqual(audit_imma(GOOD_IMMA), [], "R3 positive control (4096) failed")
        self.assertEqual(audit_imma(GOOD_IMMA_ALT), [], "R3 positive control (2*2048) failed")
        self.assertNotEqual(audit_imma(BAD_IMMA), [], "R3 mutant survived: imma bare x+2048")
        self.assertEqual(audit_seams(GOOD_SEAMS), [], "R3 positive control (seams 4096) failed")
        self.assertNotEqual(audit_seams(BAD_SEAMS), [], "R3 mutant survived: desc.x bare x+2048")
        for frag in SEAMS_OTHER_OFFSETS:
            self.assertNotEqual(
                audit_seams(re.sub(frag, "/*deleted*/", GOOD_SEAMS)),
                [],
                f"R3 mutant survived: second-leg offset deleted: {frag}",
            )
        self.assertIsNone(eval_offset("om[i].n_out"))
        self.assertEqual(eval_offset("size_t(2) * 2048"), ROW2_OFFSET)


if __name__ == "__main__":
    unittest.main(verbosity=2)
