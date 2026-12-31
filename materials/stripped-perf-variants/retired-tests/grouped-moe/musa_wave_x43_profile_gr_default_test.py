#!/usr/bin/env python3
"""Wave X43 对抗性静态合同测试：HERD_MUSA_PROFILE_GR 两站点懒解析缺省语义。

被测对象（只读，禁止改源码）：features/grouped-moe/src/imma_repack.hip
  - 站点 A (:16939)：imma_gr_fused_norm_down_and_up_gate_mean 内
      static const bool prof_gr = []() noexcept -> bool {
          const char* v = std::getenv("HERD_MUSA_PROFILE_GR");
          return v && v[0] == '1';
      }();
  - 站点 B (:18717)：imma_gr_r16_single_launch_norm_down_and_up_gate_mean 内同形态 lambda。
  两站点现场形态逐字一致：松散判定（仅首字符 '1' 返 true），无 v[1]=='\\0' 末尾校验，
  无 abort/具名拒绝（与盘点 looseOFF 一致，无差异）。

本测试只锁定当前诊断开关语义（默认 false + 两站点现场松散形态）、
非法值处理（松散形态不 abort，一律按首字符规则返 false/true）与计数基线
（全文 getenv 精确串计数 == 2、env 名全文计数 == 2）；
不验真机性能，不主张收紧为 fail-closed，不主张翻转默认值。
与 HERD_MUSA_PROFILE_GDN_STEP（gdn_leap.hip）、HERD_MUSA_PROFILE_QSA 无关，
本文件禁止混写三者；消费点只读 imma_repack.hip 本文件，不读 seams.cpp。
与 x30b 弱命中分工：musa_wave_x30b_gr_prep_r16_0shfl_test.py:588 仅在宿主函数切片内
断言 HERD_MUSA_PROFILE_GR 与 [herd-prof-gr-r16] 标记存在及捕获守卫，未锁站点 A、
未编译实测缺省语义表、未含翻转缺省变异体与计数基线；本域补齐解析语义表（CCT
子进程逐项实测）、翻转/剥离变异体与全文计数基线。

语义表（当前锁定语义 = 松散首字符判定，注释标明）：
  unset/""/"0"/"00"/"0x"/"abc"/" 1"/"true" -> false
  "1"/"10"/"1abc" -> true      （含尾随字符仍 true，因现场无末尾校验）
全部取值 rc==0（松散形态无 abort 路径）。

Run:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x43_profile_gr_default_test.py
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_wave_x43_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ENV_VAR = "HERD_MUSA_PROFILE_GR"
GETENV_EXACT = 'std::getenv("HERD_MUSA_PROFILE_GR")'
GETENV_LINE = 'const char* v = std::getenv("HERD_MUSA_PROFILE_GR");'
RETURN_LINE = "return v && v[0] == '1';"
FN_A = "imma_gr_fused_norm_down_and_up_gate_mean"
FN_B = "imma_gr_r16_single_launch_norm_down_and_up_gate_mean"
MARKER_A = "[GR-PROF]"
MARKER_B = "[herd-prof-gr-r16]"

# (case_id, env value or None=unset, expected loose result)
CCT_CASES: List[Tuple[str, Optional[str], bool]] = [
    ("UNSET", None, False),
    ("EMPTY", "", False),
    ("ZERO", "0", False),
    ("ZEROZERO", "00", False),
    ("ZEROX", "0x", False),
    ("ONE", "1", True),
    ("TRAILING10", "10", True),
    ("TRAILING1ABC", "1abc", True),
    ("ABC", "abc", False),
    ("SPACE1", " 1", False),
    ("TRUEWORD", "true", False),
]


# ---------------------------------------------------------------------------
# 源码解析助手（注释剥离保留换行；切片限定，禁止全文 replace 误杀兄弟开关）
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str = False
    while i < n:
        c = src[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def extract_function(clean: str, name: str) -> Optional[str]:
    m = re.search(r"(?m)^bool " + re.escape(name) + r"\(", clean)
    if not m:
        return None
    brace = clean.find("{", m.end())
    if brace < 0:
        return None
    depth = 0
    i = brace
    while i < len(clean):
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            if depth == 0:
                return clean[m.start():i + 1]
        i += 1
    return None


def extract_prof_lambda(fn_slice: str) -> Optional[str]:
    """从函数切片内逐字截取 prof_gr 的 []() noexcept -> bool { ... } lambda。"""
    anchor = fn_slice.find(GETENV_LINE)
    if anchor < 0:
        return None
    start = fn_slice.rfind("[]() noexcept -> bool {", 0, anchor)
    if start < 0:
        return None
    depth = 0
    i = fn_slice.find("{", start)
    if i < 0:
        return None
    j = i
    while j < len(fn_slice):
        if fn_slice[j] == "{":
            depth += 1
        elif fn_slice[j] == "}":
            depth -= 1
            if depth == 0:
                return fn_slice[start:j + 1]
        j += 1
    return None


def parse_slice_of(fn_slice: str) -> str:
    lam = extract_prof_lambda(fn_slice)
    return lam or ""


# ---------------------------------------------------------------------------
# 编译截取真解析体 CCT 子进程（两站点分别编译）
# ---------------------------------------------------------------------------

def compile_lambda(lam: str) -> Tuple[Optional[pathlib.Path], str]:
    key = hashlib.sha256(lam.encode()).hexdigest()[:16]
    exe = CACHE_DIR / f"x43_prof_gr_{key}"
    if exe.exists():
        return exe, ""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        return None, "no host C++ compiler"
    code = (
        "#include <cstdio>\n#include <cstdlib>\n"
        f"static const bool prof_gr = {lam}();\n"
        'int main() { std::printf("%d\\n", prof_gr ? 1 : 0); return 0; }\n'
    )
    src = CACHE_DIR / f"x43_prof_gr_{key}.cpp"
    src.write_text(code)
    r = subprocess.run([cxx, "-std=c++17", "-O0", "-o", str(exe), str(src)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return None, r.stderr[-2000:]
    return exe, ""


def run_cct_site(site: str, lam: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    exe, err = compile_lambda(lam)
    if exe is None:
        return [(f"R2_{site}_COMPILE", f"site {site} lambda compile failed: {err}")]
    for case_id, value, expected in CCT_CASES:
        env = dict(os.environ)
        env.pop(ENV_VAR, None)
        if value is not None:
            env[ENV_VAR] = value
        r = subprocess.run([str(exe)], capture_output=True, text=True,
                           env=env, timeout=10)
        got = r.stdout.strip()
        want = "1" if expected else "0"
        if r.returncode != 0:
            errs.append((f"R2_{site}_SEMANTIC_{case_id}_RC",
                         f"site {site} case {case_id}={value!r} rc={r.returncode} "
                         f"out={got!r} err={r.stderr.strip()[:200]!r} (loose form must not abort)"))
        elif got != want:
            errs.append((f"R2_{site}_SEMANTIC_{case_id}",
                         f"site {site} case {case_id}={value!r} got {got} want {want} "
                         f"(locked loose first-char semantics)"))
    return errs


# ---------------------------------------------------------------------------
# 评估器：静态锚 + 计数基线 + 消费点门控 + （可选）CCT 语义表
# ---------------------------------------------------------------------------

def evaluate(src: str, cct_sites: Tuple[str, ...] = ("A", "B")) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    # R1: 全文计数基线（精确 env 字符串 getenv 全文计数写死）
    n_exact = src.count(GETENV_EXACT)
    if n_exact != 2:
        errs.append(("R1_SITES_COUNT",
                     f"getenv exact count={n_exact} want 2 at sites A/B"))
    n_total = src.count(ENV_VAR)
    if n_total != 2:
        errs.append(("R1_ENV_TOTAL_COUNT",
                     f"env name total count={n_total} want 2 (no stray mentions)"))

    slices: Dict[str, Optional[str]] = {
        "A": extract_function(clean, FN_A),
        "B": extract_function(clean, FN_B),
    }
    fn_names = {"A": FN_A, "B": FN_B}
    markers = {"A": MARKER_A, "B": MARKER_B}
    for site in ("A", "B"):
        sl = slices[site]
        if sl is None:
            errs.append((f"R1_{site}_FN_MISSING", f"missing enclosing function {fn_names[site]}"))
            continue
        # 每站点 getenv 原文锚恰 1 处
        if sl.count(GETENV_LINE) != 1:
            errs.append((f"R1_{site}_GETENV_ANCHOR",
                         f"site {site} getenv line count={sl.count(GETENV_LINE)} want 1"))
        # 松散形态逐字锚：return v && v[0] == '1';
        if RETURN_LINE not in sl:
            errs.append((f"R1_{site}_LOOSE_FORM",
                         f"site {site} missing verbatim `{RETURN_LINE}`"))
        ps = parse_slice_of(sl)
        if not ps:
            errs.append((f"R1_{site}_LAMBDA_MISSING",
                         f"site {site} prof_gr lambda not found in slice"))
        else:
            # 现场无末尾校验：解析切片内禁止 v[1]（锁定松散形态，收紧须改测试预期）
            if "v[1]" in ps:
                errs.append((f"R1_{site}_NO_TERMINATOR_CHECK",
                             f"site {site} parse slice contains v[1] terminator check; "
                             f"locked form is loose first-char only"))
            # 非法值形态计数基线：松散形态 abort/具名拒绝计数为 0
            for bad in ("abort", "FATAL", "std::fprintf"):
                if bad in ps:
                    errs.append((f"R1_{site}_NO_ABORT_{bad.upper().replace(':', '_')}",
                                 f"site {site} parse slice contains {bad}; locked loose form has 0"))
        # R4: 消费点门控（同形锚限定各解析切片内）
        if site == "A":
            if "const bool uncaptured = prof_gr &&" not in sl:
                errs.append(("R4_A_GATE_UNCAPTURED",
                             "site A must gate on `const bool uncaptured = prof_gr &&`"))
            if "(rows == 4 || rows == 8)" not in sl:
                errs.append(("R4_A_GATE_ROWS",
                             "site A uncaptured must require (rows == 4 || rows == 8)"))
        else:
            if "const bool do_pgr = prof_gr &&" not in sl:
                errs.append(("R4_B_GATE_DOPGR",
                             "site B must gate on `const bool do_pgr = prof_gr &&`"))
        # capture 守卫须在诊断块之前出现
        cap = sl.find("cudaStreamCaptureStatusNone")
        if cap < 0:
            errs.append((f"R4_{site}_CAPTURE_GUARD",
                         f"site {site} slice missing cudaStreamCaptureStatusNone guard"))
        # 打印标记须位于 if (do_pgr) 块之后（true 才走诊断输出，false 零诊断开销）
        mk = sl.find(markers[site])
        gate = sl.rfind("if (do_pgr) {", 0, mk) if mk >= 0 else -1
        if mk < 0 or gate < 0:
            errs.append((f"R4_{site}_PRINT_GATED",
                         f"site {site} marker {markers[site]} must appear under if (do_pgr)"))
        if site == "A" and sl.count("if (do_pgr) {") < 2:
            errs.append(("R4_A_EVENT_GATED",
                         "site A must gate both event create and print on if (do_pgr)"))

    # R2: 编译截取真解析体逐项实测（当前锁定语义：松散首字符判定）
    for site in cct_sites:
        sl = slices.get(site)
        if sl is None:
            continue
        lam = extract_prof_lambda(sl)
        if lam is None:
            errs.append((f"R2_{site}_LAMBDA_MISSING",
                         f"site {site} cannot compile missing lambda"))
            continue
        errs.extend(run_cct_site(site, lam))
    return errs


# ---------------------------------------------------------------------------
# 变异体（内存副本、限切片替换）
# ---------------------------------------------------------------------------

def replace_after(src: str, anchor_sub: str, old: str, new: str) -> str:
    idx = src.find(anchor_sub)
    assert idx >= 0, f"anchor not found: {anchor_sub[:60]}"
    pos = src.find(old, idx)
    assert pos >= 0, f"old not found after anchor: {old[:60]}"
    return src[:pos] + new + src[pos + len(old):]


def nth_getenv_index(src: str, n: int) -> int:
    idx = -1
    for _ in range(n + 1):
        idx = src.find(GETENV_EXACT, idx + 1)
        assert idx >= 0
    return idx


LAMBDA_BLOCK_RE = re.compile(
    r"static const bool prof_gr = \[\]\(\) noexcept -> bool \{\s*"
    r"const char\* v = std::getenv\(\"HERD_MUSA_PROFILE_GR\"\);\s*"
    r"return v && v\[0\] == '1';\s*\}\(\);"
)


def strip_lambda(src: str, which: str) -> str:
    assert LAMBDA_BLOCK_RE.search(src), "lambda block pattern must match live source"
    if which == "both":
        return LAMBDA_BLOCK_RE.sub("static const bool prof_gr = false;", src)
    if which == "A":
        return LAMBDA_BLOCK_RE.sub("static const bool prof_gr = false;", src, count=1)
    # B: 只删第二处
    first = LAMBDA_BLOCK_RE.search(src)
    head, tail = src[:first.end()], src[first.end():]
    return head + LAMBDA_BLOCK_RE.sub("static const bool prof_gr = false;", tail, count=1)


def rule_ids(errs: List[Tuple[str, str]]) -> List[str]:
    return [r for r, _ in errs]


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

class TestProfileGrDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.src = HIP.read_text()

    def test_r1_live_static_and_counts(self) -> None:
        errs = evaluate(self.src, cct_sites=())
        self.assertEqual(errs, [], f"live static/count/gate contract must pass: {errs}")

    def test_r2_live_cct_semantics_both_sites(self) -> None:
        errs = evaluate(self.src, cct_sites=("A", "B"))
        self.assertEqual(errs, [], f"live loose CCT semantics must pass: {errs}")

    def test_r2_site_lines_pinned(self) -> None:
        lines = self.src.splitlines()
        hits = [i + 1 for i, l in enumerate(lines) if GETENV_EXACT in l]
        self.assertEqual(len(hits), 2, f"want exactly 2 getenv sites, got lines {hits}")
        # 行号钉在盘点邻域（±3 行漂移内），防站点静默增删/错位
        self.assertTrue(abs(hits[0] - 16939) <= 3, f"site A line drifted: {hits[0]} vs 16939")
        self.assertTrue(abs(hits[1] - 18717) <= 3, f"site B line drifted: {hits[1]} vs 18717")

    # ---- 变异体：逐个须被期望规则 ID 杀死（限切片内存副本） ----

    def _assert_mutant_killed(self, mutant: str, expected_rule: str,
                              cct_sites: Tuple[str, ...]) -> None:
        self.assertNotEqual(mutant, self.src, "mutant must differ from live source")
        errs = evaluate(mutant, cct_sites=cct_sites)
        self.assertIn(expected_rule, rule_ids(errs),
                      f"mutant must be killed by {expected_rule}; got {errs}")

    def test_m1_flip_default_site_a(self) -> None:
        # 翻转缺省（站点 A）：unset 由 false 变 true
        m = replace_after(self.src, GETENV_EXACT, RETURN_LINE,
                          "return !v || v[0] == '1';")
        self._assert_mutant_killed(m, "R2_A_SEMANTIC_UNSET", ("A",))

    def test_m2_flip_default_site_b(self) -> None:
        # 翻转缺省（站点 B）：只翻第二站点也须判红
        idx = nth_getenv_index(self.src, 1)
        pos = self.src.find(RETURN_LINE, idx)
        self.assertGreater(pos, idx)
        m = self.src[:pos] + "return !v || v[0] == '1';" + self.src[pos + len(RETURN_LINE):]
        self._assert_mutant_killed(m, "R2_B_SEMANTIC_UNSET", ("B",))

    def test_m3_first_char_9_site_a(self) -> None:
        # 改首字符判定 '1'->'9'：合法 "1" 用例翻转
        m = replace_after(self.src, GETENV_EXACT, "v[0] == '1'", "v[0] == '9'")
        self._assert_mutant_killed(m, "R2_A_SEMANTIC_ONE", ("A",))

    def test_m4_tighten_terminator_site_b(self) -> None:
        # 删松散形态要害反面：擅自加末尾校验使 "10" 由 true 变 false（区分用例锁松散）
        idx = nth_getenv_index(self.src, 1)
        pos = self.src.find(RETURN_LINE, idx)
        self.assertGreater(pos, idx)
        m = (self.src[:pos] + "return v && v[0] == '1' && v[1] == '\\0';"
             + self.src[pos + len(RETURN_LINE):])
        self._assert_mutant_killed(m, "R2_B_SEMANTIC_TRAILING10", ("B",))

    def test_m5_delete_legal_branch_site_a(self) -> None:
        # 删除合法分支：恒 false 使 "1" 用例翻转
        m = replace_after(self.src, GETENV_EXACT, RETURN_LINE, "return false;")
        self._assert_mutant_killed(m, "R2_A_SEMANTIC_ONE", ("A",))

    def test_m6_strip_both_sites_negative_control(self) -> None:
        # 剥离负例：删两解析点后判红非空转
        m = strip_lambda(self.src, "both")
        self.assertNotIn(GETENV_EXACT, m)
        errs = evaluate(m, cct_sites=())
        self.assertIn("R1_SITES_COUNT", rule_ids(errs),
                      f"both-strip must be killed by R1_SITES_COUNT; got {errs}")

    def test_m7_strip_site_a_only_negative_control(self) -> None:
        # 剥离负例：只删站点 A 也须判红（计数与站点 A 锚双锁）
        m = strip_lambda(self.src, "A")
        self.assertEqual(m.count(GETENV_EXACT), 1, "only site A stripped")
        errs = evaluate(m, cct_sites=())
        ids = rule_ids(errs)
        self.assertIn("R1_SITES_COUNT", ids, f"single-strip A must turn red; got {errs}")
        self.assertTrue(any(i.startswith("R1_A_") for i in ids),
                        f"single-strip A must name site A rule; got {errs}")

    def test_m8_strip_site_b_only_negative_control(self) -> None:
        # 剥离负例：只删站点 B 也须判红（计数与站点 B 锚双锁）
        m = strip_lambda(self.src, "B")
        self.assertEqual(m.count(GETENV_EXACT), 1, "only site B stripped")
        errs = evaluate(m, cct_sites=())
        ids = rule_ids(errs)
        self.assertIn("R1_SITES_COUNT", ids, f"single-strip B must turn red; got {errs}")
        self.assertTrue(any(i.startswith("R1_B_") for i in ids),
                        f"single-strip B must name site B rule; got {errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
