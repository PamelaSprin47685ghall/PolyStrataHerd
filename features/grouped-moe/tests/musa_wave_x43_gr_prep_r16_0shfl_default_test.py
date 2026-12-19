#!/usr/bin/env python3
"""Wave X43 独立对抗静态合同：只锁 HERD_MUSA_GR_PREP_R16_0SHFL 解析语义与计数基线。

被测对象（零改动，只读）：
  features/grouped-moe/src/imma_repack.hip 中
  musa_gr_prep_r16_0shfl_enabled()（开工现场行 17904-17913，开工 md5 见本文件运行报告；
  行号以函数名/逐字文本定位，不写死）。

与既有合同的分工（现场盘点来源）：
  - musa_wave_x30b_gr_prep_r16_0shfl_test.py（1407 行）：锁 ZERO_SHFL 核形状、
    256-fiber 0-ULP oracle、SMEM 预算、10 点 CCT 与 >=20 全路径变异体。
    本文件不重复其核行为面；只补它未锁的三件套缺口：
    (a) 完整 12 点语义表（含 "00"/"0x"/" 1" 等尾随/前导空白区分点，并逐项断言
        abort 信号类型与具名 stderr 含变量名+原值）；
    (b) 全文件带引号精确计数基线（防新增隐式消费点）与宿主切片内门控计数；
    (c) 限本解析切片的变异体（含剥离 getenv 负例），变异替换只在截取切片内首处命中，
        避开同形态兄弟解析器（同文件另有 GR_R16_SPLIT_INJ4 / GR_R16_PIGGYBACK_INJ /
        GR_R16_UP_16ROW 等同形态 fail-closed 解析器）。
  - HERD_MUSA_GR_R16_PIGGYBACK_INJ 由 musa_wave_x33e_gr_r16_piggyback_and_finishlo_0shfl_test.py 锁；
    HERD_MUSA_GR_R16_SPLIT_INJ4 由 musa_wave_x25a_gr_down_4cluster_and_inj4_test.py 锁；
    HERD_MUSA_GR_R16_2HALF_GRID 由 musa_wave_x23a_gr_r16_2half_4cluster_test.py 锁。
    三者与本变量同族前缀但带引号精确全名独立，本文件只以带引号全名计数，不以子串混计。

本文件只锁：当前解析语义（默认开启、fail-closed 精确单字符）、非法处理形态、计数基线。
不验真机吞吐/ELF，不验核 0-ULP，不主张收紧或翻转默认。

判定形态（现场逐字）：精确单字符 + fail-closed。
  unset 或 ""        -> true
  "1"              -> true
  "0"              -> false
  其余一切非空值   -> std::fprintf(stderr, ...具名...) 后 std::abort()

运行：
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x43_gr_prep_r16_0shfl_default_test.py -v
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess
import tempfile
import unittest
from typing import List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"

ENV_FN_NAME = "musa_gr_prep_r16_0shfl_enabled"
HOST_FN_NAME = "imma_gr_r16_single_launch_norm_down_and_up_gate_mean"
ENV_VAR = "HERD_MUSA_GR_PREP_R16_0SHFL"
QUOTED_VAR = '"' + ENV_VAR + '"'
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_GR_PREP_R16_0SHFL")'
CALL_ANCHOR = "const bool prep_0shfl = musa_gr_prep_r16_0shfl_enabled();"
FATAL_MARKER = "[herd-imma] FATAL: invalid HERD_MUSA_GR_PREP_R16_0SHFL="

CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "herd_qa_gr_prep_r16_0shfl_default_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 切片提取（字符串感知定界匹配；只截取本函数切片，禁止全文 replace 变异）
# ---------------------------------------------------------------------------

def _match_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i, n = open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                ch = src[i]
                i += 1
                if ch == "\\" and i < n:
                    i += 1
                elif ch == q:
                    break
            continue
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_function_slice(src: str, name: str) -> Optional[Tuple[int, int, int, str]]:
    """返回 (start_offset, end_offset, start_line(1-based), slice_text)。"""
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        lp = m.end() - 1
        rp = _match_delim(src, lp, "(", ")")
        if rp < 0:
            continue
        mb = re.match(r"\s*(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:const\s*)?\{", src[rp + 1:])
        if not mb:
            continue
        lb = rp + 1 + mb.end() - 1
        rb = _match_delim(src, lb, "{", "}")
        if rb < 0:
            continue
        start = src.rfind("\n", 0, m.start()) + 1
        line = src[:start].count("\n") + 1
        return start, rb + 1, line, src[start:rb + 1]
    return None


def audit_slice(slc: str) -> List[Tuple[str, str]]:
    """对截取的解析切片做逐字形态审计，返回 (规则ID, 说明) 错误列表。"""
    errs: List[Tuple[str, str]] = []

    def need(rule: str, cond: bool, msg: str) -> None:
        if not cond:
            errs.append((rule, msg))

    need("X43_SLICE_GETENV_ANCHOR", slc.count(GETENV_ANCHOR) == 1,
         f"slice must contain exactly 1x {GETENV_ANCHOR!r}, got {slc.count(GETENV_ANCHOR)}")
    need("X43_SLICE_DEFAULT_TRUE", "if (!v || v[0] == '\\0') return true;" in slc,
         "default branch must be verbatim `if (!v || v[0] == '\\0') return true;`")
    need("X43_SLICE_ONE_TRUE", "if (v[0] == '1' && v[1] == '\\0') return true;" in slc,
         "\"1\" branch must be verbatim `if (v[0] == '1' && v[1] == '\\0') return true;`")
    need("X43_SLICE_ZERO_FALSE", "if (v[0] == '0' && v[1] == '\\0') return false;" in slc,
         "\"0\" branch must be verbatim `if (v[0] == '0' && v[1] == '\\0') return false;`")
    need("X43_SLICE_V1_TAILCHECKS", slc.count("v[1]") == 2,
         f"tail checks v[1] must appear exactly 2x in slice, got {slc.count('v[1]')}")
    need("X43_SLICE_V0_READS", slc.count("v[0]") == 3,
         f"v[0] reads must be exactly 3x in slice, got {slc.count('v[0]')}")
    need("X43_SLICE_RETURN_COUNTS",
         slc.count("return true;") == 2 and slc.count("return false;") == 1,
         "returns must be 2x `return true;` + 1x `return false;` in slice")
    need("X43_SLICE_FATAL_MARKER", slc.count(FATAL_MARKER) == 1,
         "fatal fprintf marker must appear exactly 1x in slice")
    need("X43_SLICE_ABORT_COUNT", slc.count("std::abort();") == 1,
         "slice must contain exactly 1x std::abort();")
    need("X43_SLICE_FPRINTF_COUNT", slc.count("std::fprintf") == 1,
         "slice must contain exactly 1x std::fprintf")
    fi, ai = slc.find("std::fprintf"), slc.find("std::abort();")
    need("X43_SLICE_FATAL_BEFORE_ABORT", 0 <= fi < ai,
         "invalid path order must be fprintf(stderr,...) before std::abort()")
    # 负锚：不得用宽松解析（strcmp/atoi/strtol 首字符判定等）
    for bad in ("strcmp", "strncmp", "atoi", "strtol", "strtoul"):
        need("X43_SLICE_NO_LOOSE_PARSE", bad not in slc,
             f"slice must not contain loose-parse helper {bad!r}")
    return errs


# ---------------------------------------------------------------------------
# 编译 harness：编译截取真解析体（或切片变异体）后逐值实测
# ---------------------------------------------------------------------------

def compile_slice(slc: str, tag: str) -> Tuple[Optional[pathlib.Path], str]:
    digest = hashlib.md5(slc.encode()).hexdigest()[:12]
    exe = CACHE_DIR / f"x43_{tag}_{digest}"
    if exe.exists():
        return exe, ""
    code = (
        "#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n"
        + slc
        + f"\nint main() {{ std::printf(\"%d\\n\", {ENV_FN_NAME}() ? 1 : 0); return 0; }}\n"
    )
    srcp = CACHE_DIR / f"x43_{tag}_{digest}.cpp"
    srcp.write_text(code)
    r = subprocess.run(["g++", "-O0", "-std=c++17", str(srcp), "-o", str(exe)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return None, f"compile rc={r.returncode}: {r.stderr[:1500]}"
    return exe, ""


# (值, 期望) 期望 True/False=合法返回值；None=必须 abort（见下信号断言）
SEMANTIC_TABLE: List[Tuple[Optional[str], Optional[int]]] = [
    (None, 1),      # unset -> 默认开启
    ("", 1),        # 空串 -> 默认开启
    ("0", 0),       # 精确 "0" -> 关闭
    ("00", None),   # 双零：尾随校验拒绝
    ("0x", None),   # "0x"：尾随校验拒绝
    ("1", 1),       # 精确 "1" -> 开启
    ("10", None),   # "10"：尾随校验拒绝（与松散首字符判定区分）
    ("1abc", None), # "1abc"：尾随校验拒绝
    ("abc", None),  # 非 0/1 首字符
    (" 1", None),   # 前导空格：无 trim
    ("true", None), # 非数字真值串
    ("2", None),    # 超出 0/1 值域
]


def run_one(exe: pathlib.Path, val: Optional[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop(ENV_VAR, None)
    if val is not None:
        env[ENV_VAR] = val
    return subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)


def check_semantic_table(exe: pathlib.Path) -> List[str]:
    errs: List[str] = []
    for val, expect in SEMANTIC_TABLE:
        r = run_one(exe, val)
        if expect is not None:
            if r.returncode != 0 or r.stdout.strip() != str(expect):
                errs.append(f"val={val!r} expect rc=0 stdout={expect}, got rc={r.returncode} "
                            f"stdout={r.stdout!r} stderr={r.stderr!r}")
        else:
            # fail-closed：必须以 SIGABRT 终止（returncode<0 且信号=6），stdout 不得有真值行
            if r.returncode >= 0:
                errs.append(f"val={val!r} must abort via signal, got rc={r.returncode} stdout={r.stdout!r}")
            elif r.returncode != -6:
                errs.append(f"val={val!r} must abort via SIGABRT(-6), got rc={r.returncode} stderr={r.stderr!r}")
            if r.stdout.strip() != "":
                errs.append(f"val={val!r} abort path must not print a value, got stdout={r.stdout!r}")
            if ENV_VAR not in r.stderr:
                errs.append(f"val={val!r} stderr must name {ENV_VAR}, got {r.stderr!r}")
            if val is not None and f"'{val}'" not in r.stderr:
                errs.append(f"val={val!r} stderr must echo original value quoted, got {r.stderr!r}")
            if "FATAL" not in r.stderr:
                errs.append(f"val={val!r} stderr must contain FATAL marker, got {r.stderr!r}")
    return errs


# ---------------------------------------------------------------------------
# 变异：只在截取切片内首处替换（切片已隔离，天然避开兄弟解析器）
# ---------------------------------------------------------------------------

def _mut_first(slc: str, old: str, new: str) -> Optional[str]:
    if old not in slc:
        return None
    return slc.replace(old, new, 1)


def build_slice_mutants(slc: str) -> List[Tuple[str, str, str, str]]:
    """(名, 变异切片, 期望规则ID, 杀伤验证方式)；方式为 static 或 semantic。"""
    muts: List[Tuple[str, str, str, str]] = []

    # V1 翻转缺省：unset/"" 由 true 翻 false（语义表 unset/"" 两行区分；静态缺省锚亦红）
    m = _mut_first(slc, "if (!v || v[0] == '\\0') return true;",
                   "if (!v || v[0] == '\\0') return false;")
    if m is not None:
        muts.append(("V1_FLIP_DEFAULT_ON_TO_OFF", m, "X43_SLICE_DEFAULT_TRUE", "static"))

    # V2 改判据：删尾随校验（v[1]=='\0' 两处一并删 -> "10" 被误判 true、"00" 被误判 false）
    m2 = _mut_first(slc, "v[0] == '1' && v[1] == '\\0'", "v[0] == '1'")
    m2 = _mut_first(m2, "v[0] == '0' && v[1] == '\\0'", "v[0] == '0'") if m2 else None
    if m2 is not None and m2 != slc:
        muts.append(("V2_DROP_TAIL_CHECK", m2, "X43_SLICE_ONE_TRUE", "static"))
        muts.append(("V2_DROP_TAIL_CHECK_SEMANTIC", m2, "X43_SEMANTIC_KILLED", "semantic"))

    # V3 删 abort：非法值静默 return true（静态 abort 计数红；语义上 "2" 由 abort 变 rc=0）
    m3 = _mut_first(slc, "std::abort();", "return true;")
    if m3 is not None:
        muts.append(("V3_DROP_ABORT", m3, "X43_SLICE_ABORT_COUNT", "static"))
        muts.append(("V3_DROP_ABORT_SEMANTIC", m3, "X43_SEMANTIC_KILLED", "semantic"))

    # V4 判据字符翻转："1" 分支误判为 '2'（静态 "1" 锚红；语义上 "1" 跌入 abort）
    m4 = _mut_first(slc, "v[0] == '1'", "v[0] == '2'")
    if m4 is not None:
        muts.append(("V4_CRITERION_CHAR_FLIP", m4, "X43_SLICE_ONE_TRUE", "static"))

    return muts


class TestGrPrepR16ZeroShflDefaultContract(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = HIP.read_text()
        sp = find_function_slice(cls.src, ENV_FN_NAME)
        assert sp is not None, f"{ENV_FN_NAME} not found in imma_repack.hip"
        cls.slice_start, cls.slice_end, cls.slice_line, cls.slice = sp
        hp = find_function_slice(cls.src, HOST_FN_NAME)
        assert hp is not None, f"{HOST_FN_NAME} not found in imma_repack.hip"
        cls.host_line, cls.host = hp[2], hp[3]

    # R1: 解析点存在 + getenv 原文锚 + 逐字形态 + 负锚
    def test_r1_parse_point_and_verbatim_form(self) -> None:
        errs = audit_slice(self.slice)
        self.assertEqual(errs, [],
                         f"live parse slice failed X43 audit (slice at imma_repack.hip:{self.slice_line}): {errs}")

    # R2: 非法形态基线 fprintf-before-abort（切片内相对顺序已由 R1 锁定，这里独立复核锚文本）
    def test_r2_invalid_form_baseline(self) -> None:
        self.assertIn('std::fprintf(stderr,\n                 "[herd-imma] FATAL: invalid '
                      'HERD_MUSA_GR_PREP_R16_0SHFL=\'%s\' (expected unset, 0, or 1)\\n",',
                      self.slice)
        self.assertLess(self.slice.find("std::fprintf"), self.slice.find("std::abort();"))

    # R3: 全文件带引号精确计数基线（限 imma_repack.hip；带引号全名防同族前缀子串误计）
    def test_r3_whole_file_count_baselines(self) -> None:
        self.assertEqual(self.src.count(QUOTED_VAR), 1,
                         f"quoted {QUOTED_VAR} must appear exactly 1x in imma_repack.hip "
                         f"(getenv only; the FATAL text is inside a longer string and must not match)")
        self.assertEqual(self.src.count(GETENV_ANCHOR), 1,
                         "exact getenv anchor must appear exactly 1x")
        self.assertEqual(self.src.count(ENV_FN_NAME), 2,
                         "function name must appear exactly 2x (definition + single call site)")

    # R4: 消费点门控逐字锁定（宿主切片内计数；不验执行、不验性能）
    # ON: prep_0shfl==true -> 模板 ZERO_SHFL=true 的 5 个 prep 发射；OFF: false 发射。
    def test_r4_consumption_gates(self) -> None:
        host = self.host
        self.assertEqual(host.count(CALL_ANCHOR), 1,
                         f"host must contain exactly 1x {CALL_ANCHOR!r} (host at imma_repack.hip:{self.host_line})")
        self.assertEqual(host.count("if (prep_0shfl)"), 5,
                         "host must contain exactly 5x `if (prep_0shfl)` gates")
        self.assertEqual(host.count("imma_gr_prep_norm_quant_r16_kernel<"), 10,
                         "host must launch imma_gr_prep_norm_quant_r16_kernel exactly 10x (5 modes x ON/OFF)")
        self.assertEqual(host.count(", true><<<prep_grid"), 5,
                         'exactly 5 launches must select ZERO_SHFL=true (", true><<<prep_grid")')
        self.assertEqual(host.count(", false><<<prep_grid"), 5,
                         'exactly 5 launches must select ZERO_SHFL=false (", false><<<prep_grid")')
        self.assertEqual(host.count("prep_0shfl"), 7,
                         "prep_0shfl token must be 7x in host (1 assign + 5 if + 1 profile ternary)")
        self.assertEqual(host.count("prep_0shfl ? 1 : 0"), 1,
                         "exactly 1 profile ternary `prep_0shfl ? 1 : 0` in host")

    # R5: 12 点语义表编译实测（unset/""/"0"/"00"/"0x"/"1"/"10"/"1abc"/"abc"/" 1"/"true"/"2"）
    def test_r5_semantic_table_cct(self) -> None:
        exe, err = compile_slice(self.slice, "live")
        self.assertIsNotNone(exe, f"live slice compile failed: {err}")
        errs = check_semantic_table(exe)  # type: ignore[arg-type]
        self.assertEqual(errs, [], "12-point semantic table failed:\n" + "\n".join(errs))

    # R6: 切片限变异体（>=3 独立变异 + 剥离负例），逐个断言期望规则 ID
    def test_r6_slice_limited_mutants(self) -> None:
        muts = build_slice_mutants(self.slice)
        self.assertGreaterEqual(len(muts), 4, f"expected >=4 mutant entries, got {len(muts)}")
        names = {n for n, _, _, _ in muts}
        for required in ("V1_FLIP_DEFAULT_ON_TO_OFF", "V2_DROP_TAIL_CHECK",
                         "V3_DROP_ABORT", "V4_CRITERION_CHAR_FLIP"):
            self.assertIn(required, names, f"missing required mutant {required}")
        for name, mutated, expected_rule, mode in muts:
            self.assertNotEqual(mutated, self.slice, f"mutant {name} is a no-op")
            if mode == "static":
                ids = [r for r, _ in audit_slice(mutated)]
                self.assertIn(expected_rule, ids,
                              f"mutant {name} NOT killed by {expected_rule}; got {ids}")
            else:
                # semantic 杀伤：变异切片必须能编译且语义表至少一项红（证明变异真实改变可观察语义）
                exe, err = compile_slice(mutated, name.lower())
                self.assertIsNotNone(exe, f"mutant {name} must compile for semantic kill: {err}")
                errs = check_semantic_table(exe)  # type: ignore[arg-type]
                self.assertTrue(errs, f"mutant {name} survived semantic table (expected kill by {expected_rule})")

        # 剥离负例：删首行 getenv 后切片编译必红（非空转锚）
        lines = self.slice.splitlines()
        stripped = "\n".join(ln for ln in lines if GETENV_ANCHOR not in ln)
        self.assertNotIn(GETENV_ANCHOR, stripped)
        exe2, err2 = compile_slice(stripped, "stripped_neg")
        self.assertIsNone(exe2, "stripped slice (getenv removed) must fail to compile; "
                                "compile of undeclared-variable slice passing means harness is vacuous")
        self.assertTrue(err2.strip(), "stripped compile failure must carry a diagnostic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
