#!/usr/bin/env python3
"""Wave X43: HERD_MUSA_GDN_SCALE_128CTA 缺省开启语义合同 (静态对抗测试, 只读)。

被测对象 (只读, 本文件不改任何源码):
  `imma_u4_dense_decode_gdn_scale` (`features/grouped-moe/src/imma_u4_experts.hip`,
  现场锚 2026-12-17: 解析语句 :25283-:25286, `std::getenv` 于 :25284) 内的
  `static const bool preq_128cta_on` 解析, 及紧随其后的消费门控 (:25288)。

锁定的当前语义 (松散首字符形态, 与现场逐字一致, 无差异):
  - 缺省开启: 未设 / "" -> true; 任意首字符为 '0' 的值 ("0"/"00"/"0x"/"01") -> false;
    其余任意值 ("1"/"abc"/" 1") -> true。判定式为 `return !(v && v[0] == '0');`。
  - 无尾随校验: 解析切片内没有 `v[1]` 判定, 故 "0x"/"01" 与精确 "0" 等价,
    "abc" 与精确 "1" 等价 —— 这是松散首字符的显式形态, 本测试将其作为当前锁定语义。
  - 无 fail-closed: 解析切片内 `abort` / `std::fprintf` 计数基线为 0 (现场写死),
    任意非法形态值均不会被拒绝。
  - 「是否收紧为精确值校验 / fail-closed、或翻转缺省」属产品裁决缺口, 非本域修复;
    本测试既不主张收紧, 也不翻转缺省, 只把当前松散语义钉死, 使任何收紧改动
    必须显式更新本测试 (锚漂移即红)。

与相邻开关的独立性 (禁止混写):
  - 与 `HERD_MUSA_WO_PERHEAD128_IMMA` (fail-closed 精确 "1"/"0", 其余 abort) 无关;
  - 与 `HERD_MUSA_DENSE_128CTA` (同为 looseON 首字符形态, 但解析点/变量/作用域独立)
    无关; 本文件所有锚均限定在 gdn_scale 解析切片内, 精确 env 字符串计数独立写死,
    全文 replace 式变异一律禁止 (会误杀兄弟开关)。

与既有覆盖的分工:
  - `musa_wave_x38_4_u4_gdn_scale_pokayoke_test.py`: 锁 `resolve_u4_gdn_scale_wo`
    的 asym/eligible 守卫与 3 个 C ABI 入口转发契约 (不含本 env 解析语义);
  - `musa_wave_cdm12_gr_u4_asym_test.py`: 锁 `HERD_MUSA_GR_U4_ASYM` 枚举语义
    (含 abort), 并以桩复刻 gdn_scale 函数头 (不解析本 env);
  - 本文件: 独占 `HERD_MUSA_GDN_SCALE_128CTA` 的缺省/首字符语义表、消费门控
    与计数基线。tests/ 内此前无任何文件引用该精确 env 名或 `preq_128cta_on`
    (2026-12-17 去重核查为空), 故本文件非重复。

不验真机性能/数值; 语义表以编译截取的真实解析语句在 C++ 子进程中逐项实测。
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
HIP = REPO / "features/grouped-moe/src/imma_u4_experts.hip"

ENV = "HERD_MUSA_GDN_SCALE_128CTA"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_GDN_SCALE_128CTA")'
# 现场基线 (2026-12-17, 只读核查 imma_u4_experts.hip 后写死)。
EXPECT_GETENV_COUNT_FULL = 1          # 精确 env 字符串 getenv 全文计数 (本文件内)
EXPECT_GETENV_COUNT_SLICE = 1         # 解析切片内计数
EXPECT_ABORT_COUNT_SLICE = 0          # 切片内 std::abort 计数基线 (无 fail-closed)
EXPECT_FPRINTF_COUNT_SLICE = 0        # 切片内 std::fprintf 计数基线
EXPECT_PARSE_LINE = 25284             # std::getenv 所在行 (现场锚)
EXPECT_CONSUME_LINE = 25288           # 消费门控 if 行 (现场锚)
PARSE_VAR = "preq_128cta_on"
PARSE_HEAD = "static const bool preq_128cta_on = []() noexcept -> bool {"
RETURN_LINE = "return !(v && v[0] == '0');"
CONSUME_GATE = "if ((preq_128cta_on || w.n_in == 2048)"
FALLBACK_GUARD = "if (w.n_in != 4096 || rows > 4) return false;"
SIBLING_ANCHORS = (
    'std::getenv("HERD_MUSA_DENSE_128CTA")',
    'std::getenv("HERD_MUSA_WO_PERHEAD128_IMMA")',
)

# 语义表: (用例名, env 值或 None=unset, 期望解析结果)。期望按 `!(v && v[0]=='0')`。
SEMANTIC_CASES = [
    ("unset", None, True),
    ("empty", "", True),
    ("zero", "0", False),
    ("zero_zero", "00", False),
    ("zero_x", "0x", False),
    ("one", "1", True),
    ("abc", "abc", True),
    ("space_one", " 1", True),
    ("zero_one", "01", False),
]


def strip_comments(src: str) -> str:
    """Remove // and /* */ comments while preserving line numbers and string literals."""
    out = []
    i, n = 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and nxt:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            out.append(c)
            if c == "\\" and nxt:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "'":
            in_chr = True
            out.append(c)
            i += 1
            continue
        if c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def slice_gdn_scale(clean: str) -> tuple[str, int, int]:
    """Return (function_text, start_offset, end_offset) for imma_u4_dense_decode_gdn_scale definition."""
    m = re.search(r"^bool\s+imma_u4_dense_decode_gdn_scale\s*\(", clean, re.M)
    if not m:
        raise AssertionError("imma_u4_dense_decode_gdn_scale definition not found")
    start = m.start()
    brace = clean.index("{", m.end())
    depth = 0
    i = brace
    in_str = in_chr = False
    while i < len(clean):
        c = clean[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
        elif in_chr:
            if c == "\\":
                i += 2
                continue
            if c == "'":
                in_chr = False
        elif c == '"':
            in_str = True
        elif c == "'":
            in_chr = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return clean[start:i + 1], start, i + 1
        i += 1
    raise AssertionError("imma_u4_dense_decode_gdn_scale body not closed")


def evaluate_violations(clean_full: str) -> list[str]:
    """Static rule evaluator. Returns violated rule IDs (empty = contract holds)."""
    bad: list[str] = []
    try:
        fn_text, _, _ = slice_gdn_scale(clean_full)
    except AssertionError as exc:
        return [f"R1_PARSE_ANCHOR:{exc}"]
    # R1_PARSE_ANCHOR: exact getenv anchor + full-file count baseline.
    if clean_full.count(GETENV_ANCHOR) != EXPECT_GETENV_COUNT_FULL or fn_text.count(GETENV_ANCHOR) != EXPECT_GETENV_COUNT_SLICE:
        bad.append("R1_PARSE_ANCHOR")
    # R1_PARSE_FORM: looseON lambda head + first-char return form.
    if PARSE_HEAD not in fn_text or RETURN_LINE not in fn_text or "}();" not in fn_text:
        bad.append("R1_PARSE_FORM")
    # R1_LOOSE_FIRST_CHAR: no v[1] tail validation in the parse slice (locked loose form).
    if re.search(r"\bv\[1\]", fn_text):
        bad.append("R1_LOOSE_FIRST_CHAR")
    # R1_NO_ABORT_BASELINE: no fail-closed rejection in the parse slice (baseline 0).
    abort_n = len(re.findall(r"\babort\s*\(", fn_text))
    fprintf_n = len(re.findall(r"std::fprintf\s*\(", fn_text))
    if abort_n != EXPECT_ABORT_COUNT_SLICE or fprintf_n != EXPECT_FPRINTF_COUNT_SLICE:
        bad.append("R1_NO_ABORT_BASELINE")
    # R2_CONSUME_GATE: parse result selects the 128CTA prequant path (or n_in==2048).
    if CONSUME_GATE not in fn_text:
        bad.append("R2_CONSUME_GATE")
    # R2_FALLBACK_GUARD: false falls back to the legacy inline path guarded below.
    gi, fi = fn_text.find(CONSUME_GATE), fn_text.find(FALLBACK_GUARD)
    if fi < 0 or (gi >= 0 and fi < gi):
        bad.append("R2_FALLBACK_GUARD")
    # R3_SIBLING_STABLE: neighbouring independent switches untouched (anti-collateral).
    for anchor in SIBLING_ANCHORS:
        if anchor not in clean_full:
            bad.append("R3_SIBLING_STABLE")
            break
    return bad


def extract_parse_stmt(fn_text: str) -> str | None:
    m = re.search(
        r"static\s+const\s+bool\s+preq_128cta_on\s*=\s*\[\]\(\)\s*noexcept\s*->\s*bool\s*\{.*?\}\(\);",
        fn_text, re.S)
    return m.group(0) if m else None


def compile_probe(stmt: str, workdir: Path) -> Path:
    src = (
        '#include <cstdlib>\n#include <cstdio>\n'
        'bool probe() {\n' + stmt + '\n    (void)0;\n    return preq_128cta_on;\n}\n'
        'int main() { std::printf("%d\\n", probe() ? 1 : 0); return 0; }\n'
    )
    spath = workdir / "probe.cpp"
    epath = workdir / "probe"
    spath.write_text(src)
    r = subprocess.run(
        ["c++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wno-unused-variable", str(spath), "-o", str(epath)],
        capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise AssertionError(f"probe compile failed:\n{r.stderr[:2000]}")
    return epath


def run_probe(exe: Path, value: str | None) -> bool:
    env = {k: v for k, v in os.environ.items() if k != ENV}
    if value is not None:
        env[ENV] = value
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30, env=env)
    if r.returncode != 0:
        raise AssertionError(f"probe run failed rc={r.returncode} out={r.stdout!r} err={r.stderr[:500]!r}")
    return r.stdout.strip() == "1"


class GdnScale128ctaDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP.read_text(errors="replace")
        cls.clean = strip_comments(cls.raw)
        cls.fn_text, cls.fn_start, cls.fn_end = slice_gdn_scale(cls.clean)
        cls.lines = cls.clean.splitlines()

    def line_of(self, needle: str) -> int:
        for idx, line in enumerate(self.lines, 1):
            if needle in line:
                return idx
        return -1

    # --- 核查项 1/3/4: 静态锚、行号、计数、无 abort 基线、消费门控 ---
    def test_parse_anchor_form_and_counts(self) -> None:
        violations = evaluate_violations(self.clean)
        self.assertEqual([], violations, f"live-source violations: {violations}")
        self.assertEqual(EXPECT_PARSE_LINE, self.line_of(GETENV_ANCHOR),
                         "getenv anchor line drifted from 2026-12-17 field anchor")
        self.assertEqual(EXPECT_CONSUME_LINE, self.line_of(CONSUME_GATE),
                         "consume-gate line drifted from 2026-12-17 field anchor")
        self.assertIn(PARSE_HEAD, self.fn_text)
        self.assertIn(RETURN_LINE, self.fn_text)
        # 松散首字符: 切片内无 v[1] 尾随校验 (显式标注, 非疏漏)。
        self.assertIsNone(re.search(r"\bv\[1\]", self.fn_text),
                          "parse slice gained a v[1] tail check; loose first-char form changed")
        # 无 abort 基线 (现场=0): 任意值不被 fail-closed 拒绝。
        self.assertEqual(0, len(re.findall(r"\babort\s*\(", self.fn_text)))
        self.assertEqual(0, len(re.findall(r"std::fprintf\s*\(", self.fn_text)))
        # 精确计数写死 (限本文件): 全文与切片内各 1 处, 与兄弟开关前缀互不混淆。
        self.assertEqual(EXPECT_GETENV_COUNT_FULL, self.clean.count(GETENV_ANCHOR))
        self.assertEqual(EXPECT_GETENV_COUNT_SLICE, self.fn_text.count(GETENV_ANCHOR))

    def test_consume_gate_and_fallback(self) -> None:
        self.assertIn(CONSUME_GATE, self.fn_text)
        # false 时仅 n_in==2048 仍入 128CTA 预量化路径 (原文门控如实锁定);
        # 其余回退既有 inline r1/r2/r4 路径, 且 n_in!=4096 || rows>4 时返回 false。
        self.assertLess(self.fn_text.index(CONSUME_GATE), self.fn_text.index(FALLBACK_GUARD))
        self.assertIn("imma_u4_dense_decode_prequant(w, cx, y, stream, out_scale)", self.fn_text)

    # --- 核查项 2: 编译截取真解析体的语义表 CCT 子进程实测 ---
    def test_semantics_table_compiled(self) -> None:
        stmt = extract_parse_stmt(self.fn_text)
        self.assertIsNotNone(stmt, "could not extract the live parse statement for compilation")
        with tempfile.TemporaryDirectory() as td:
            exe = compile_probe(stmt, Path(td))
            for name, value, expected in SEMANTIC_CASES:
                with self.subTest(case=name, value=value):
                    self.assertEqual(expected, run_probe(exe, value),
                                     f"{ENV} semantic case {name}={value!r} expected {expected}")

    # --- 核查项 5: 变异体 (内存副本, 限 gdn_scale 切片) 须被杀 ---
    def _mutated_clean(self, old: str, new: str) -> str:
        self.assertEqual(1, self.fn_text.count(old), f"mutation anchor not unique in slice: {old!r}")
        mutated_fn = self.fn_text.replace(old, new, 1)
        return self.clean[:self.fn_start] + mutated_fn + self.clean[self.fn_end:]

    def _behavioral_kill(self, stmt_fn, case_value, case_expected) -> None:
        mutated_clean = stmt_fn()
        mfn, _, _ = slice_gdn_scale(mutated_clean)
        stmt = extract_parse_stmt(mfn)
        self.assertIsNotNone(stmt)
        with tempfile.TemporaryDirectory() as td:
            exe = compile_probe(stmt, Path(td))
            self.assertNotEqual(case_expected, run_probe(exe, case_value),
                                "mutant survived the distinguishing behavioral case")

    def test_mutants_killed(self) -> None:
        # M1 翻转首字符判定 '0'->'1': "0" 族翻转为 true。区分用例: "1" (M1=false, 基线=true)。
        m1 = lambda: self._mutated_clean("v[0] == '0'", "v[0] == '1'")  # noqa: E731
        v1 = evaluate_violations(m1())
        self.assertIn("R1_PARSE_FORM", v1, f"M1 not killed statically: {v1}")
        self._behavioral_kill(m1, "1", True)

        # M2 删除 '0' 分支 (恒 true): "0" 回到 true。区分用例: "0" (M2=true, 基线=false)。
        m2 = lambda: self._mutated_clean(RETURN_LINE, "return true;")  # noqa: E731
        v2 = evaluate_violations(m2())
        self.assertIn("R1_PARSE_FORM", v2, f"M2 not killed statically: {v2}")
        self._behavioral_kill(m2, "0", False)

        # M3 缺省翻转 (等价形态 return (v && v[0]=='0')): unset 翻转为 false。
        # 与 M1 的区分用例为 unset (M1 保持 true / M3 翻 false); 与 M2 的区分同为 unset。
        m3 = lambda: self._mutated_clean(RETURN_LINE, "return (v && v[0] == '0');")  # noqa: E731
        v3 = evaluate_violations(m3())
        self.assertIn("R1_PARSE_FORM", v3, f"M3 not killed statically: {v3}")
        self._behavioral_kill(m3, None, True)

        # M4 剥离负例: 删除解析点整语句后评估器必须判红 (非空转)。
        stmt = extract_parse_stmt(self.fn_text)
        self.assertIsNotNone(stmt)
        self.assertEqual(1, self.fn_text.count(stmt))
        stripped = self.clean[:self.fn_start] + self.fn_text.replace(stmt, "", 1) + self.clean[self.fn_end:]
        v4 = evaluate_violations(stripped)
        self.assertIn("R1_PARSE_ANCHOR", v4, f"M4 strip negative not detected: {v4}")
        self.assertIn("R1_PARSE_FORM", v4, f"M4 strip negative not detected: {v4}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
