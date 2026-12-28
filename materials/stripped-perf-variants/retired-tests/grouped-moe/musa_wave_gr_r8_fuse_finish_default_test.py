#!/usr/bin/env python3
"""Wave X39-1b 对抗性静态合同：GR R8 fuse_finish 默认 0 与 fail-closed（纯静态）。

本测试只锁 `features/grouped-moe/src/imma_repack.hip` 中
`musa_gr_r8_imma_fuse_finish_mode()`（现场复核：约第 18989 行）对环境变量
`HERD_MUSA_GR_R8_IMMA_FUSE_FINISH` 的解析形状，及其消费点
`const int fuse_mode = musa_gr_r8_imma_fuse_finish_mode();`（约第 19612 行）
的 `fuse_fin` 门控表达式：

  R1 缺省：未设/空 env -> return 0（逐字锚 `if (!v || v[0] == '\\0') return 0;`）。
  R2 合法：单字符 `"0".."3"` -> 对应 int（范围检查 + `v[1] == '\\0'`）。
  R3 非法：具名 fprintf（含变量名）+ `std::abort()` fail-closed。
  R4 消费门控：`fuse_mode==1/2/3` 分别受 `rows<=2/4/8` 约束，不存在缺省即融合路径。

边界（Anti-Goodhart）：本测试是纯静态字符串/结构合同，只锁默认与 fail-closed
形状，**不编译、不运行、不声称已验真机**。真实隔离结论（rows 2..4 回退、
rows=8 大赢、默认应收窄至 `rn>=5` 且 FUSE_FINISH 默认 0）以 AGENTS.md §7.17
台账与远端真机 A/B 为准；本测试不复述、不替代该证据。
只读被测 .hip，不读 seams.cpp，不改任何实现源码。
"""
import pathlib
import re
import unittest
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP_SRC = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

FN = "musa_gr_r8_imma_fuse_finish_mode"
ENV_VAR = "HERD_MUSA_GR_R8_IMMA_FUSE_FINISH"
KERNEL_FUSED = "imma_gr_finish_up_imma_r8_kernel"

# 现场逐字锚（2026-12-17 按 imma_repack.hip:18989-18997 复核后写死）。
ANCHOR_DEFAULT = r"if (!v || v[0] == '\0') return 0;"
ANCHOR_LEGAL = r"if (v[0] >= '0' && v[0] <= '3' && v[1] == '\0') return int(v[0] - '0');"
ANCHOR_ILLEGAL_PRINT = "[herd-imma] FATAL: invalid HERD_MUSA_GR_R8_IMMA_FUSE_FINISH='%s' (expected unset, 0, 1, 2, or 3)\\n"
ANCHOR_ABORT = "std::abort();"

CLAUSE_1 = "(fuse_mode == 1 && rows <= 2)"
CLAUSE_2 = "(fuse_mode == 2 && rows <= 4)"
CLAUSE_3 = "(fuse_mode == 3 && rows <= 8)"


def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _find_matching(src: str, start: int, open_ch: str, close_ch: str) -> int:
    depth, i, n = 0, start, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                    continue
                if src[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_fuse_fn(clean: str) -> Optional[Tuple[int, int, str]]:
    """返回 (start, end_exclusive, body)；找不到返回 None。"""
    m = re.search(rf"static\s+inline\s+int\s+{re.escape(FN)}\s*\(\s*\)\s*noexcept\s*\{{", clean)
    if not m:
        return None
    brace_open = clean.find("{", m.start())
    brace_close = _find_matching(clean, brace_open, "{", "}")
    if brace_close == -1:
        return None
    return m.start(), brace_close + 1, clean[m.start() : brace_close + 1]


def evaluate(raw: str) -> List[Tuple[str, str]]:
    """静态合同评估器：返回 (规则ID, 消息) 列表；空列表 = 全绿。"""
    errs: List[Tuple[str, str]] = []

    def add(rid: str, msg: str) -> None:
        errs.append((rid, msg))

    clean = strip_comments(raw)

    # R1/R2/R3：解析函数本体逐字锚。
    ext = extract_fuse_fn(clean)
    if ext is None:
        add("FUSE_FN_MISSING", f"missing definition: {FN}")
    else:
        _, _, fn_body = ext
        if f'"{ENV_VAR}"' not in fn_body:
            add("FUSE_ENV_VAR", f"{FN} must getenv({ENV_VAR})")
        if ANCHOR_DEFAULT not in fn_body:
            add("FUSE_DEFAULT_NOT_ZERO", f"missing default-zero anchor: {ANCHOR_DEFAULT}")
        if ANCHOR_LEGAL not in fn_body:
            add("FUSE_LEGAL_RANGE", f"missing legal 0..3 single-char anchor: {ANCHOR_LEGAL}")
        if "std::fprintf(stderr," not in fn_body or ANCHOR_ILLEGAL_PRINT not in fn_body or ENV_VAR not in fn_body:
            add("FUSE_ILLEGAL_PRINT", "illegal branch must fprintf(stderr, ...) naming " + ENV_VAR)
        if ANCHOR_ABORT not in fn_body:
            add("FUSE_ILLEGAL_ABORT", "illegal branch must call std::abort() (fail-closed)")

    # R4：消费点 fuse_mode + fuse_fin 三子句门控。
    m_mode = re.search(r"const\s+int\s+fuse_mode\s*=\s*" + re.escape(FN) + r"\s*\(\s*\)\s*;", clean)
    if not m_mode:
        add("FUSE_CONSUMER_MISSING", f"missing consumer: const int fuse_mode = {FN}();")
    m_fin = re.search(r"const\s+bool\s+fuse_fin\s*=\s*((?:[^;]|\n)*?)\s*;", clean)
    if not m_fin:
        add("FUSE_FIN_MISSING", "missing consumer: const bool fuse_fin = ...;")
    else:
        expr = m_fin.group(1)
        for clause, rid in ((CLAUSE_1, "FUSE_FIN_ROWS2"), (CLAUSE_2, "FUSE_FIN_ROWS4"), (CLAUSE_3, "FUSE_FIN_ROWS8")):
            if clause not in expr:
                add(rid, f"fuse_fin missing gate clause: {clause}")
        # 不存在缺省即融合路径：fuse_fin 不得放行 mode==0，不得无条件恒真。
        if "fuse_mode == 0" in expr or "fuse_mode >= 0" in expr:
            add("FUSE_FIN_DEFAULT_FUSE", "fuse_fin must not fuse on default mode 0")
        if re.fullmatch(r"\s*(true|1)\s*", expr):
            add("FUSE_FIN_DEFAULT_FUSE", "fuse_fin must not be unconditional true")
    # 融合核（Launch 3 fused）只许在 `if (fuse_fin)` 之内出现。
    if "if (fuse_fin)" not in clean:
        add("FUSE_FIN_GATE_MISSING", "missing gate: if (fuse_fin)")
    elif m_fin is not None:
        gate_pos = clean.find("if (fuse_fin)")
        kern_pos = clean.find(KERNEL_FUSED, gate_pos)
        if kern_pos == -1 or m_fin.start() > gate_pos:
            add("FUSE_FIN_GATE_ORDER", f"{KERNEL_FUSED} must launch after fuse_fin gate definition")

    return errs


def _rule_ids(errs: List[Tuple[str, str]]) -> List[str]:
    return [r for r, _ in errs]


def mutate_in_fn(raw: str, old: str, new: str) -> str:
    """只在解析函数 span 内做一次替换；锚缺失即失败（变异体不得空转）。"""
    ext = extract_fuse_fn(strip_comments(raw))
    # 在原文（raw）上重定位同一定义：strip_comments 保持字符位置近似，改用原文锚定位。
    m = re.search(rf"static\s+inline\s+int\s+{re.escape(FN)}\s*\(\s*\)\s*noexcept\s*\{{", raw)
    if m is None or ext is None:
        raise AssertionError(f"mutant anchor: {FN} definition not found in raw source")
    brace_open = raw.find("{", m.start())
    brace_close = _find_matching(raw, brace_open, "{", "}")
    if brace_close == -1:
        raise AssertionError("mutant anchor: unterminated fuse fn body")
    span = raw[m.start() : brace_close + 1]
    if old not in span:
        raise AssertionError(f"mutant anchor missing in {FN}: {old!r}")
    new_span = span.replace(old, new, 1)
    return raw[: m.start()] + new_span + raw[brace_close + 1 :]


def mutate_once(raw: str, old: str, new: str) -> str:
    if old not in raw:
        raise AssertionError(f"mutant anchor missing: {old!r}")
    return raw.replace(old, new, 1)


ILLEGAL_BLOCK = (
    "    std::fprintf(stderr,\n"
    "                 \"[herd-imma] FATAL: invalid HERD_MUSA_GR_R8_IMMA_FUSE_FINISH='%s' (expected unset, 0, 1, 2, or 3)\\n\",\n"
    "                 v);\n"
    "    std::abort();"
)


class TestGrR8FuseFinishDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP_SRC.read_text(encoding="utf-8")

    def test_r1_fn_exists_and_default_zero_anchor(self) -> None:
        fn = extract_fuse_fn(strip_comments(self.raw))
        self.assertIsNotNone(fn, f"missing definition: {FN}")
        assert fn is not None
        self.assertIn(ANCHOR_DEFAULT, fn[2])
        self.assertNotIn("FUSE_DEFAULT_NOT_ZERO", _rule_ids(evaluate(self.raw)))
        self.assertEqual(evaluate(self.raw), [], "live source must be GREEN under evaluator")

    def test_r2_legal_single_char_range_anchor(self) -> None:
        fn = extract_fuse_fn(strip_comments(self.raw))
        self.assertIsNotNone(fn)
        assert fn is not None
        self.assertIn(ANCHOR_LEGAL, fn[2])
        self.assertNotIn("FUSE_LEGAL_RANGE", _rule_ids(evaluate(self.raw)))

    def test_r3_illegal_named_fprintf_and_abort(self) -> None:
        fn = extract_fuse_fn(strip_comments(self.raw))
        self.assertIsNotNone(fn)
        assert fn is not None
        self.assertIn(f'"{ENV_VAR}"', fn[2])
        self.assertIn("std::fprintf(stderr,", fn[2])
        self.assertIn(ANCHOR_ILLEGAL_PRINT, fn[2])
        self.assertIn(ANCHOR_ABORT, fn[2])
        ids = _rule_ids(evaluate(self.raw))
        self.assertNotIn("FUSE_ILLEGAL_PRINT", ids)
        self.assertNotIn("FUSE_ILLEGAL_ABORT", ids)

    def test_r4_consumer_gate_rows_bounds(self) -> None:
        clean = strip_comments(self.raw)
        self.assertRegex(clean, r"const\s+int\s+fuse_mode\s*=\s*" + re.escape(FN) + r"\s*\(\s*\)\s*;")
        m_fin = re.search(r"const\s+bool\s+fuse_fin\s*=\s*((?:[^;]|\n)*?)\s*;", clean)
        self.assertIsNotNone(m_fin, "missing fuse_fin definition")
        assert m_fin is not None
        for clause in (CLAUSE_1, CLAUSE_2, CLAUSE_3):
            self.assertIn(clause, m_fin.group(1))
        ids = _rule_ids(evaluate(self.raw))
        for rid in ("FUSE_CONSUMER_MISSING", "FUSE_FIN_MISSING", "FUSE_FIN_ROWS2", "FUSE_FIN_ROWS4", "FUSE_FIN_ROWS8"):
            self.assertNotIn(rid, ids)

    def test_r5_no_default_fusion_path(self) -> None:
        # 缺省 mode==0 时 fuse_fin 三子句全假 -> 走 else 分离路径；静态上禁止 mode==0 放行。
        clean = strip_comments(self.raw)
        m_fin = re.search(r"const\s+bool\s+fuse_fin\s*=\s*((?:[^;]|\n)*?)\s*;", clean)
        self.assertIsNotNone(m_fin)
        assert m_fin is not None
        self.assertNotIn("fuse_mode == 0", m_fin.group(1))
        self.assertNotIn("FUSE_FIN_DEFAULT_FUSE", _rule_ids(evaluate(self.raw)))
        self.assertIn("if (fuse_fin)", clean)

    def test_r6_mutants_killed(self) -> None:
        mutants = [
            # M1：缺省 return 0 -> return 2（缺省即融合，必须被 R1 杀）
            ("M1_DEFAULT_RET2", mutate_in_fn(self.raw, ANCHOR_DEFAULT, r"if (!v || v[0] == '\0') return 2;"), "FUSE_DEFAULT_NOT_ZERO"),
            # M2：删非法值 abort 分支 -> 静默 return 0（fail-closed 失效，必须被 R3 两条杀）
            ("M2_DELETE_ABORT", mutate_once(self.raw, ILLEGAL_BLOCK, "    return 0;"), "FUSE_ILLEGAL_ABORT"),
            # M3：rows<=2 上界放宽到 rows<=8（mode==1 越界融合，必须被 R4 杀）
            ("M3_ROWS2_TO_ROWS8", mutate_once(self.raw, CLAUSE_1, "(fuse_mode == 1 && rows <= 8)"), "FUSE_FIN_ROWS2"),
            # M4（附加）：合法上界 '3' -> '2'（mode 3 被误杀，必须被 R2 杀）
            ("M4_LEGAL_UPPER_2", mutate_in_fn(self.raw, "v[0] <= '3'", "v[0] <= '2'"), "FUSE_LEGAL_RANGE"),
            # M5（附加）：mode 3 上界 rows<=8 收缩为 rows<=2（必须被 R4 杀）
            ("M5_ROWS8_TO_ROWS2", mutate_once(self.raw, CLAUSE_3, "(fuse_mode == 3 && rows <= 2)"), "FUSE_FIN_ROWS8"),
        ]
        for name, mutated, expected_rule in mutants:
            with self.subTest(mutant=name):
                ids = _rule_ids(evaluate(mutated))
                self.assertIn(expected_rule, ids, f"{name} not killed; rules={ids}")
                if name == "M2_DELETE_ABORT":
                    self.assertIn("FUSE_ILLEGAL_PRINT", ids)

    def test_r7_negative_control_stripped_fn_red(self) -> None:
        # 剥离负例：删掉整个解析函数后评估器必须判红（非空转绿）。
        clean = strip_comments(self.raw)
        ext = extract_fuse_fn(clean)
        self.assertIsNotNone(ext)
        assert ext is not None
        start, end, _ = ext
        # strip_comments 只删注释不删字符序列长度以外的结构；用原文同名定义 span 删除。
        m = re.search(rf"static\s+inline\s+int\s+{re.escape(FN)}\s*\(\s*\)\s*noexcept\s*\{{", self.raw)
        self.assertIsNotNone(m)
        assert m is not None
        brace_open = self.raw.find("{", m.start())
        brace_close = _find_matching(self.raw, brace_open, "{", "}")
        self.assertNotEqual(brace_close, -1)
        stripped = self.raw[: m.start()] + self.raw[brace_close + 1 :]
        errs = evaluate(stripped)
        self.assertTrue(errs, "negative control vacuous: stripped source must be RED")
        self.assertIn("FUSE_FN_MISSING", _rule_ids(errs))
        # 原文同一评估器必须为绿（对照），证明判红来自剥离而非评估器恒红。
        self.assertEqual(evaluate(self.raw), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
