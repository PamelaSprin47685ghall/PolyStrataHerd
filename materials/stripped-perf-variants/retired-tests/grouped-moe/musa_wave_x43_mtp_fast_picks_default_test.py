#!/usr/bin/env python3
"""Wave X43 QA contract: HERD_MUSA_MTP_FAST_PICKS exact fail-closed parse lock.

分工 (开工盘点来源, 锚定位以函数名/逐字文本为准, 本文件不写死被测行号):
  * 与 L5 合同分工: `musa_wave_l5_mtp_fast_picks_test.py` 锁 fast_picks 行为合同
    R1-R10 与 S1-S8 静态审计; 其 S2 (该文件 :1126-1156) 仅松散断言
    `!(v && v[0]=='0')` 缺省式, 且当前 6/8 红 (S1/S2/S3/S4/S5/S7 为守卫掩码
    预存红, 与本开关精确收紧无关), 不断言非法值 abort 形态, 不编译真解析体。
    本文件只补三件套: 现场精确形态逐字锁 + 编译截取真解析体的语义表 +
    getenv/函数名计数基线与切片变异体。不重复 L5 的窗口/ticket/RAII 断言面,
    不修 L5。
  * 与 LMHEAD RED 合同分工: `musa_wave_x43_lmhead_fused_argmax_red_test.py`
    锁相邻同形态解析器 `HERD_MUSA_LMHEAD_FUSED_ARGMAX`
    (`musa_lmhead_fused_argmax_enabled()`, 主键在其文件, 已转绿)。本文件带引号
    精确全名独立行计数, 变异限本函数切片, 禁止全文 replace 误伤相邻解析器;
    R5 只锁相邻形态仍在 (互不污染), 不重锁其语义表。
  * 与 BATCH_MTP 合同分工: `HERD_MUSA_BATCH_MTP` (现场盘点
    features/grouped-moe/src/seams.cpp getenv 点, 旧松散 `return !(v && v[0]=='0')`
    无守卫无 abort) 不在本文件断言面内, 仅以带引号计数锁其独立存在。

现场形态 (开工逐字精读 features/grouped-moe/src/seams.cpp
`musa_mtp_fast_picks_enabled()` 切片, 约 :5766-5775, 盘点快照):
  static 初始化 lambda 内: `v = std::getenv("HERD_MUSA_MTP_FAST_PICKS")`;
  守卫 `if (v && *v && (v[1] || (v[0] != '0' && v[0] != '1')))` 后具名
  `std::fprintf(stderr, "[herd] invalid HERD_MUSA_MTP_FAST_PICKS='%s' (expected unset, 0, or 1)\\n", v);`
  紧随 `std::abort();` (同行); 终判 `return !(v && v[0] == '0');`。
  语义: unset/"" -> ON, "0" -> OFF, "1" -> ON; 其余一切非空值 abort。

Ordered requirements (N=5) + CCT axes:
  轴1 env 值 {unset, "", "0", "00", "0x", "1", "10", "1abc", "abc", " 1", "true", "2"}
  轴2 观察面 {静态逐字形态, 进程级布尔输出/信号+具名 stderr, 计数基线, 切片变异存活}
  R1_ENV_EXISTS       解析函数存在; 带引号 getenv 精确计数基线; 函数名全文计数基线。
  R2_ENV_SEMANTICS    守卫/终判逐字形态与相对顺序 (`*v` 空串绕过、`v[1]` 与终判分工);
                      编译真解析体逐值实测合法分支布尔输出。
  R3_INVALID_FAILCLOSED 非法值具名 fprintf (含变量名+原值) 紧随 abort, 进程级信号断言。
  R4_CONSUMPTION      全部调用点门控式逐字锁定 (定义 1 + 调用 1), ON/OFF 路径一句锁定,
                      不验执行。
  R5_NO_COLLATERAL    相邻 LMHEAD 同形态与 BATCH_MTP 各自独立计数仍在 (切片手术不互扰)。
  MUTATION            M1 翻终判字符 (unset 区分) / M2 删 abort 静默回落 (非法值区分) /
                      M3 改守卫判据字符 / M4 删 `v[1]` 尾随校验 ("10"/"00" 区分) /
                      N1 剥离 getenv 行编译必红; 逐体断言期望规则 ID。

本文件只锁当前语义/非法处理/计数基线; 不验真机吞吐, 不主张收紧或翻默认方向。
Run:
    PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x43_mtp_fast_picks_default_test.py
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEAMS = ROOT / "features/grouped-moe/src/seams.cpp"
ENV_NAME = "HERD_MUSA_MTP_FAST_PICKS"
FN = "musa_mtp_fast_picks_enabled"
LMHEAD_ENV = "HERD_MUSA_LMHEAD_FUSED_ARGMAX"
BATCH_ENV = "HERD_MUSA_BATCH_MTP"

GETENV_ANCHOR = f'std::getenv("{ENV_NAME}")'
GUARD_ANCHOR = "if (v && *v && (v[1] || (v[0] != '0' && v[0] != '1')))"
FPRINTF_ANCHOR = (
    f'std::fprintf(stderr, "[herd] invalid {ENV_NAME}='
    + "'%s' (expected unset, 0, or 1)\\n\", v); std::abort();"
)
RETURN_ANCHOR = "return !(v && v[0] == '0');"
CALL_ANCHOR = (
    f"if (!{FN}() || !session_self || prefill_only || "
    "!sym_sampling_is_greedy(s))"
)
# 现场计数基线 (grouped seams.cpp, 带引号全名; 开工盘点逐字复核)。
BASELINE_QUOTED_GETENV = 1
BASELINE_FN_NAME_COUNT = 2  # 定义 1 处 + 调用 1 处

LEGAL_CASES = [
    (None, True),
    ("", True),
    ("0", False),
    ("1", True),
]
ILLEGAL_CASES = ["00", "0x", "10", "1abc", "abc", " 1", "true", "2"]


def strip_comments(src: str) -> str:
    out, i, n = [], 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            out.append(c)
            i += 1
    return "".join(out)


def strip_comments_preserve_lines(src: str) -> str:
    out, i, n = [], 0, len(src)
    in_str = in_chr = False
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if c == "'":
                in_chr = False
            i += 1
        elif c == "/" and nxt == "/":
            while i < n:
                if src[i] == "\n":
                    break
                out.append(" ")
                i += 1
        elif c == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
        else:
            if c == '"':
                in_str = True
            elif c == "'":
                in_chr = True
            out.append(c)
            i += 1
    return "".join(out)


def slice_fn(src: str, name: str):
    """Return (header, full_text, body) of the first definition of `name`, or Nones."""
    m = re.search(rf"\b{re.escape(name)}\s*\(", src)
    if not m:
        return None, None, None
    brace = src.find("{", m.end())
    if brace == -1:
        return None, None, None
    depth, i, n = 0, brace, len(src)
    in_str = in_chr = False
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif in_chr:
            if ch == "\\":
                i += 2
                continue
            if ch == "'":
                in_chr = False
        elif ch == '"':
            in_str = True
        elif ch == "'":
            in_chr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                t_start = src.rfind("\n", 0, m.start()) + 1
                return src[t_start:brace], src[t_start : i + 1], src[brace + 1 : i]
        i += 1
    return None, None, None


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def audit(seams_clean: str):
    """Static verbatim contract on a comment-stripped seams.cpp text. Returns (id,msg) list."""
    errs: list[tuple[str, str]] = []

    def add(code: str, msg: str) -> None:
        errs.append((code, msg))

    _, fn_full, _ = slice_fn(seams_clean, FN)
    if fn_full is None:
        add("R1_ENV_EXISTS", f"{FN}() definition not found in seams.cpp")
        fn_n = ""
    else:
        fn_n = norm(fn_full)

    # ---- R1: existence + quoted-count / fn-name-count baselines ----
    if fn_n and GETENV_ANCHOR not in fn_n:
        add("R1_ENV_EXISTS", f"{FN}() must read env via exact anchor {GETENV_ANCHOR!r}")
    quoted = seams_clean.count(f'"{ENV_NAME}"')
    if quoted != BASELINE_QUOTED_GETENV:
        add("R1_ENV_EXISTS",
            f'quoted "{ENV_NAME}" count baseline={BASELINE_QUOTED_GETENV}, got {quoted} '
            "(new getenv site or renamed parse point?)")
    fn_count = len(re.findall(rf"\b{FN}\b", seams_clean))
    if fn_count != BASELINE_FN_NAME_COUNT:
        add("R1_ENV_EXISTS",
            f"{FN} name-count baseline={BASELINE_FN_NAME_COUNT} (1 def + 1 call), got {fn_count} "
            "(implicit new consumption site?)")

    # ---- R2/R3: exact guard/fprintf/abort/return forms + relative order ----
    if fn_n:
        for anchor, tag in ((GUARD_ANCHOR, "guard"), (FPRINTF_ANCHOR, "fprintf+abort"),
                            (RETURN_ANCHOR, "final return")):
            if anchor not in fn_n:
                rid = "R3_INVALID_FAILCLOSED" if tag != "final return" else "R2_ENV_SEMANTICS"
                add(rid, f"{FN}() missing exact {tag} anchor: {anchor!r}")
        pos_getenv = fn_n.find(GETENV_ANCHOR)
        pos_guard = fn_n.find(GUARD_ANCHOR)
        pos_fprintf = fn_n.find("std::fprintf(stderr,")
        pos_abort = fn_n.find("std::abort();", max(pos_fprintf, 0))
        pos_return = fn_n.find(RETURN_ANCHOR)
        ordered = [pos_getenv, pos_guard, pos_fprintf, pos_abort, pos_return]
        if any(p < 0 for p in ordered) or ordered != sorted(ordered):
            add("R2_ENV_SEMANTICS",
                "relative order must be getenv < guard(if) < fprintf < abort < final return; "
                f"got positions {ordered}")
        if pos_fprintf >= 0 and ENV_NAME not in fn_n[pos_fprintf:]:
            add("R3_INVALID_FAILCLOSED", "fprintf message must name the env var")
        # abort 紧随 fprintf: 同一规范化串内相邻 (现场同行 '; std::abort();')
        if FPRINTF_ANCHOR in fn_n and "std::abort();" not in FPRINTF_ANCHOR:
            add("R3_INVALID_FAILCLOSED", "abort() must immediately follow the named fprintf")
        # 守卫双判据与终判分工: 守卫内 `v[1]` 在终判 `v[0]=='0'` 之前出现
        pos_v1 = fn_n.find("v[1]")
        pos_ret0 = fn_n.find("v[0] == '0'", max(pos_return, 0))
        if not (0 <= pos_v1 < pos_ret0):
            add("R2_ENV_SEMANTICS",
                "guard tail check v[1] must precede final-return v[0]=='0' "
                f"(got v[1]@{pos_v1}, ret0@{pos_ret0})")
        # 空串绕过锚: `*v` 在守卫合取中 ("" 时 *v=='\0' 短路放行至终判->ON)
        if "*v &&" not in fn_n:
            add("R2_ENV_SEMANTICS", "guard must keep `*v &&` empty-string bypass conjunct")

    # ---- R4: consumption gate (verbatim, definition precedes call) ----
    def_pos = seams_clean.find(f"bool {FN}(")
    call_pos = seams_clean.find(CALL_ANCHOR.replace("  ", " "))
    # CALL_ANCHOR is single-spaced already; search on normalized full text instead.
    clean_n = norm(seams_clean)
    if norm(CALL_ANCHOR) not in clean_n:
        add("R4_CONSUMPTION", f"verbatim gate call not found: {CALL_ANCHOR!r}")
    _, elig_full, _ = slice_fn(seams_clean, "sym_session_fast_picks_eligible")
    if elig_full is None or f"{FN}()" not in elig_full:
        add("R4_CONSUMPTION",
            "consumption must live inside sym_session_fast_picks_eligible() "
            "(ON only when greedy && !follow && !reads_logits; OFF otherwise)")
    if def_pos < 0 or (call_pos >= 0 and def_pos > call_pos):
        add("R4_CONSUMPTION", "definition must precede the consumption call site")

    # ---- R5: neighbours independently present (no slice-surgery collateral) ----
    if seams_clean.count(f'"{LMHEAD_ENV}"') != 1:
        add("R5_NO_COLLATERAL", f'quoted "{LMHEAD_ENV}" baseline=1 disturbed')
    _, lm_full, _ = slice_fn(seams_clean, "musa_lmhead_fused_argmax_enabled")
    if lm_full is None or norm(lm_full).count(RETURN_ANCHOR) != 1 \
            or GUARD_ANCHOR not in norm(lm_full):
        add("R5_NO_COLLATERAL",
            "neighbour musa_lmhead_fused_argmax_enabled() exact same-form parse disturbed")
    if seams_clean.count(f'"{BATCH_ENV}"') != 1:
        add("R5_NO_COLLATERAL", f'quoted "{BATCH_ENV}" baseline=1 disturbed')

    return errs


CXX = shutil.which("c++") or shutil.which("g++") or "c++"
PROBE_MAIN = r'''
#include <cstdio>
#include <cstdlib>
@FN@

int main() {
    std::printf("on=%d\n", musa_mtp_fast_picks_enabled() ? 1 : 0);
    return 0;
}
'''


def compile_probe(fn_text: str, td: str, tag: str):
    """Compile extracted fn + main. Returns (exe_path|None, compile_result)."""
    src = PROBE_MAIN.replace("@FN@", fn_text)
    exe = pathlib.Path(td) / f"probe_{tag}"
    r = subprocess.run(
        [CXX, "-std=c++20", "-O1", "-x", "c++", "-", "-o", str(exe)],
        input=src, text=True, capture_output=True, timeout=120,
    )
    return (exe if r.returncode == 0 else None), r


def run_probe(exe: pathlib.Path, val):
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if val is not None:
        env[ENV_NAME] = val
    return subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=30)


def probe_expectations(exe: pathlib.Path):
    """Full semantic table against a compiled probe. Returns (rule_id,msg) errs."""
    errs: list[tuple[str, str]] = []
    for val, expect_on in LEGAL_CASES:
        r = run_probe(exe, val)
        got_on = r.stdout.strip() == "on=1"
        if r.returncode != 0 or got_on != expect_on:
            errs.append(("R2_ENV_SEMANTICS",
                         f"{ENV_NAME}={val!r}: expected rc=0 on={int(expect_on)}, got "
                         f"rc={r.returncode} stdout={r.stdout.strip()!r} stderr={r.stderr.strip()[:200]!r}"))
    for val in ILLEGAL_CASES:
        r = run_probe(exe, val)
        aborted = r.returncode == -6 or r.returncode == 134  # SIGABRT
        named = ENV_NAME in r.stderr and f"'{val}'" in r.stderr and "invalid" in r.stderr
        expected_hint = "(expected unset, 0, or 1)" in r.stderr
        if not (aborted and named and expected_hint):
            errs.append(("R3_INVALID_FAILCLOSED",
                         f"{ENV_NAME}={val!r}: expected SIGABRT + named stderr with value & hint, got "
                         f"rc={r.returncode} stdout={r.stdout.strip()!r} stderr={r.stderr.strip()[:200]!r}"))
    return errs


class MtpFastPicksContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = SEAMS.read_text(encoding="utf-8", errors="replace")
        cls.clean = strip_comments_preserve_lines(cls.raw)
        _, cls.fn_full, _ = slice_fn(cls.clean, FN)
        cls.td = tempfile.TemporaryDirectory(prefix="x43_mtp_fast_picks_")
        cls.addClassCleanup(cls.td.cleanup)
        cls.exe, cls.compile_res = (None, None)
        if cls.fn_full is not None:
            cls.exe, cls.compile_res = compile_probe(cls.fn_full, cls.td.name, "base")

    def audit_ids(self, text: str) -> set[str]:
        return {c for c, _ in audit(text)}

    # ---------- R1 ----------
    def test_r1_env_exists_and_count_baselines(self) -> None:
        self.assertIsNotNone(self.fn_full, f"{FN}() definition slice not extractable")
        self.assertIn(GETENV_ANCHOR, norm(self.fn_full))
        quoted = self.clean.count(f'"{ENV_NAME}"')
        self.assertEqual(BASELINE_QUOTED_GETENV, quoted,
                         f'quoted "{ENV_NAME}" count drifted from baseline')
        fn_count = len(re.findall(rf"\b{FN}\b", self.clean))
        self.assertEqual(BASELINE_FN_NAME_COUNT, fn_count,
                         f"{FN} name count drifted (new implicit consumption site?)")

    # ---------- R2/R3 static forms ----------
    def test_r2r3_exact_forms_and_order(self) -> None:
        errs = audit(self.clean)
        bad = [(c, m) for c, m in errs if c in ("R2_ENV_SEMANTICS", "R3_INVALID_FAILCLOSED", "R1_ENV_EXISTS")]
        self.assertEqual([], bad, f"static form/order contract red: {bad}")

    # ---------- R4 ----------
    def test_r4_consumption_gate(self) -> None:
        bad = [(c, m) for c, m in audit(self.clean) if c == "R4_CONSUMPTION"]
        self.assertEqual([], bad, f"consumption gate contract red: {bad}")
        # 一句锁定: ON 仅在 enabled && greedy && !follow && !reads_logits 时成立,
        # 否则 sym_session_fast_picks_eligible 返回 false 走原 logits 路径 (不验执行)。
        self.assertIn(norm(CALL_ANCHOR), norm(self.clean))

    # ---------- R5 ----------
    def test_r5_no_collateral_neighbours(self) -> None:
        bad = [(c, m) for c, m in audit(self.clean) if c == "R5_NO_COLLATERAL"]
        self.assertEqual([], bad, f"neighbour parse disturbed: {bad}")

    # ---------- Probe: compiled semantic table ----------
    def test_probe_semantic_table(self) -> None:
        self.assertIsNotNone(self.fn_full, f"{FN}() not extractable for probe compile")
        self.assertIsNotNone(self.exe,
                             f"probe compile failed (fn must stay self-contained): "
                             f"{self.compile_res.stderr[:400] if self.compile_res else ''}")
        errs = probe_expectations(self.exe)
        self.assertEqual([], errs, f"compiled semantic table red: {errs}")

    # ---------- Mutants (slice-limited) ----------
    def _splice(self, mut_slice: str) -> str:
        self.assertIsNotNone(self.fn_full)
        self.assertEqual(1, self.clean.count(self.fn_full),
                         "target fn slice must be unique in seams.cpp for safe splice")
        pos = self.clean.find(self.fn_full)
        return self.clean[:pos] + mut_slice + self.clean[pos + len(self.fn_full):]

    def _probe_err_ids(self, mut_text: str, tag: str) -> set[str]:
        _, mfull, _ = slice_fn(mut_text, FN)
        self.assertIsNotNone(mfull, f"{tag}: mutant fn slice not extractable")
        exe, cres = compile_probe(mfull, self.td.name, tag)
        self.assertIsNotNone(exe, f"{tag}: mutant probe compile failed unexpectedly: {cres.stderr[:300]}")
        return {c for c, _ in probe_expectations(exe)}

    def test_mutants_killed_by_exact_rule(self) -> None:
        self.assertIsNotNone(self.fn_full, f"{FN}() not extractable")

        # M1: flip final-return char '0'->'1' (unset distinguishes: ON must stay ON).
        m1 = self.fn_full.replace(RETURN_ANCHOR, "return !(v && v[0] == '1');", 1)
        self.assertNotEqual(m1, self.fn_full, "M1 anchor missing")
        t1 = self._splice(m1)
        with self.subTest(mutant="M1_FLIP_RETURN_CHAR"):
            self.assertIn("R2_ENV_SEMANTICS", self.audit_ids(t1))
            self.assertIn("R2_ENV_SEMANTICS", self._probe_err_ids(t1, "m1"))

        # M2: delete abort -> fprintf then silent fallthrough on illegal values.
        m2 = self.fn_full.replace("std::abort();", "", 1)
        self.assertNotEqual(m2, self.fn_full, "M2 anchor missing")
        t2 = self._splice(m2)
        with self.subTest(mutant="M2_DELETE_ABORT"):
            self.assertIn("R3_INVALID_FAILCLOSED", self.audit_ids(t2))
            self.assertIn("R3_INVALID_FAILCLOSED", self._probe_err_ids(t2, "m2"))

        # M3: guard second-char class '1'->'2' (value "2" distinguishes).
        m3 = self.fn_full.replace("v[0] != '1'", "v[0] != '2'", 1)
        self.assertNotEqual(m3, self.fn_full, "M3 anchor missing")
        t3 = self._splice(m3)
        with self.subTest(mutant="M3_GUARD_CHAR"):
            self.assertIn("R3_INVALID_FAILCLOSED", self.audit_ids(t3))
            self.assertIn("R3_INVALID_FAILCLOSED", self._probe_err_ids(t3, "m3"))

        # M4: drop v[1] tail check (values "10"/"00" distinguish).
        m4 = self.fn_full.replace("v[1] || ", "", 1)
        self.assertNotEqual(m4, self.fn_full, "M4 anchor missing")
        t4 = self._splice(m4)
        with self.subTest(mutant="M4_DROP_V1_TAIL"):
            self.assertIn("R3_INVALID_FAILCLOSED", self.audit_ids(t4))
            self.assertIn("R3_INVALID_FAILCLOSED", self._probe_err_ids(t4, "m4"))

    def test_negative_strip_getenv_line_compile_red(self) -> None:
        self.assertIsNotNone(self.fn_full, f"{FN}() not extractable")
        stripped = re.sub(r"[^\n]*std::getenv\(\"HERD_MUSA_MTP_FAST_PICKS\"\)[^\n]*\n", "", self.fn_full, count=1)
        self.assertNotEqual(stripped, self.fn_full, "N1: getenv line anchor missing in slice")
        exe, cres = compile_probe(stripped, self.td.name, "n1strip")
        self.assertIsNone(exe, "N1 survivors: probe compiled after stripping getenv line")
        self.assertNotEqual(0, cres.returncode)
        # Static side: stripped full text must trip R1.
        t = self._splice(stripped)
        self.assertIn("R1_ENV_EXISTS", self.audit_ids(t))


if __name__ == "__main__":
    unittest.main(verbosity=2)
