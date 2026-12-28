#!/usr/bin/env python3
"""
Wave X43 独立对抗性静态合同测试（只锁一个开关的数值语义，不碰实现源码）。

被测对象（现场复核口径，2026-12-17 本机工作区）：
  features/grouped-moe/src/imma_repack.hip:11757
  static inline int imma_musa_gdn_inline_0shfl_mode() noexcept
  解析环境变量 HERD_MUSA_GDN_INLINE_0SHFL（getenv 仅 1 处，括号见下）。

现场判定形态（逐字锁定，禁止臆造）：
  * 精确单字符 + 末尾校验：每个合法分支都是 (v[0] == 'X' && v[1] == '\\0')，
    不是松散首字符判定。反例 "10"/"2x"/"01" 与合法 "1"/"2" 只差长度轴，
    按现场语义一律走非法分支 abort（见语义表 bad_10/bad_2x/bad_01 行）。
  * 非法值处理为 fail-closed：具名 std::fprintf(stderr, "[herd-imma] invalid
    HERD_MUSA_GDN_INLINE_0SHFL='%s' (expected 0|1|2); refusing to guess\\n", v)
    后 std::abort()。本文件按现场写死该形态，不主张改为静默回落。
  * 数值语义表：unset/""／"0" -> 0；"1" -> 1；"2" -> 2；其余（含 "3"/"10"/
    "2x"/"true"/" 1"/"01"/"-1"/"1 "/"00"）-> fprintf + abort。
    语义由「编译截取真解析体切片」的 CCT 子进程逐行实测，不做字面心算。

Algorithm G 坐标（本开关的碰撞轴）：
  轴1 存在性 {unset, present} × 轴2 空串 {v[0]=='\\0'} ×
  轴3 首字符 {'0','1','2',其它/空格} × 轴4 长度 {0,1,>=2} ×
  轴5 结局 {return 0, return 1, return 2, abort}。
  旧「只看首字符」地图会在 ("1", len=1) 与 ("1", len=2) 两行碰撞；
  本表把长度轴拆开后，("1", len>=2)->abort 才是可证伪的见证行。
  unset 与 "" 落同一 return 0，但保留为两个独立行（输入轴不同）。

与既有 musa_wave_x10b2_inline_gdn_and_mixed45_test.py 的分工（精读后定性）：
  * x10b2 已锁：R5a 14 行 env 子进程矩阵（2185-2198 行 ENV_TEST_MATRIX、
    2908-2918 行执行）、R1 的 abort 存在性锚（504-511 行）、R2/seqs4 派发
    形态矩阵、M08 模式门槛 <2-><1 变异体、M19 abort->return 0 变异体。
  * 本域补（x10b2 未含）：缺省翻转变异体（return 0->return 1，原地基线
    锚 + unset/empty/zero 三行语义同时判红）、删 '1' 分支末尾校验的变异体
    ("10" 由 abort 变 MODE=1 判红）、删空串守卫变异体、解析函数整体剥离
    负例、getenv/env 字符串计数基线（全文 getenv 精确串 1 处、env 名串
    2 处、消费点 >=1/<2 各 1 处）、切片内不得混入相邻开关名。
  * 本域不冒充首锁派发形态：0-shfl 内核形状、192-CTA 派发、seqs4 路由
    仍以 x10b2 为准；本域消费点仅核查解析返回值在 imma_repack.hip 内的
    调用/比较锚（20306 行 >=1、20793 行 <2），0 时回退既有路径的文字
    锚随现场，不在本域重验派发执行。

独立性声明：
  * 与 HERD_MUSA_GDN_INLINE_R2、HERD_MUSA_GDN_PREQUANT_R2 无关，不得混写；
    解析切片内出现任一相邻开关名即判红（X43_SLICE_CONTAMINATED）。
  * 禁止读取 seams.cpp（他域占用）；消费点只读 imma_repack.hip 本文件。
  * 静态合同只锁当前数值语义（默认 0 + 精确单字符形态）、非法值处理与
    计数基线。不声称已验真机性能/精度，不主张翻转默认或改 fail-closed。
    本形态已是精确校验 + fail-closed，无「松散/静默待裁决」缺口；
    若未来现场改成松散首字符或静默回落，须产品裁决后另行修本表。

计数基线（現場写死，范围限 imma_repack.hip 原文，注释另计见用例说明）：
  * std::getenv("HERD_MUSA_GDN_INLINE_0SHFL") 精确串：1 处（解析函数内，
    无绕过解析的裸 getenv 直读）。
  * env 名 HERD_MUSA_GDN_INLINE_0SHFL 全文：2 处（getenv 行 + fprintf 串）。
  * imma_musa_gdn_inline_0shfl_mode 调用比较：>= 1 一处、< 2 一处；
    函数名总计 3 处（定义 1 + 消费 2）。
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe/src/imma_repack.hip"
ENV_NAME = "HERD_MUSA_GDN_INLINE_0SHFL"
FN_NAME = "imma_musa_gdn_inline_0shfl_mode"

BUILD_CACHE = Path(tempfile.gettempdir()) / "herd_x43_gdn0shfl_v1"
BUILD_CACHE.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 剥注释 + 花括号匹配提取（字符串/字符字面量内不计深度）
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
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
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _find_matching(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth, i, n = 0, open_idx, len(src)
    while i < n:
        c = src[i]
        if c in ('"', "'"):
            q, i = c, i + 1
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


_FN_SIG = re.compile(
    r"static\s+inline\s+int\s+" + re.escape(FN_NAME) + r"\s*\(\s*\)\s*noexcept\s*\{"
)


def extract_span(stripped: str) -> Optional[Tuple[int, int]]:
    """返回解析函数切片在 stripped 中的 (start,end) 跨度，未找到返回 None。"""
    m = _FN_SIG.search(stripped)
    if not m:
        return None
    brace_open = m.end() - 1
    brace_close = _find_matching(stripped, brace_open, "{", "}")
    if brace_close < 0:
        return None
    return (m.start(), brace_close + 1)


def extract_slice(stripped: str) -> Optional[str]:
    span = extract_span(stripped)
    return stripped[span[0]:span[1]] if span else None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s)


# ---------------------------------------------------------------------------
# CCT 语义表：(label, env值 None=unset, 期望结局) 期望结局 int=return 值，
# None 表示须 fprintf 具名 + abort（rc!=0 且 stderr 含具名串）。
# ---------------------------------------------------------------------------

SEMANTIC_ROWS: Tuple[Tuple[str, Optional[str], Optional[int]], ...] = (
    ("unset", None, 0),
    ("empty", "", 0),
    ("zero", "0", 0),
    ("one", "1", 1),
    ("two", "2", 2),
    ("bad_3", "3", None),
    ("bad_10", "10", None),
    ("bad_2x", "2x", None),
    ("bad_true", "true", None),
    ("bad_sp1", " 1", None),
    ("bad_01", "01", None),
    ("bad_neg1", "-1", None),
    ("bad_1sp", "1 ", None),
    ("bad_00", "00", None),
)

# 现场逐字锚（空白归一化后比较；字符串内字面量逐字保留）
ANCHORS: Dict[str, Sequence[str]] = {
    "X43_ANCHOR_SIG": ("static inline int imma_musa_gdn_inline_0shfl_mode() noexcept",),
    "X43_ANCHOR_GETENV": ('const char* v = std::getenv("HERD_MUSA_GDN_INLINE_0SHFL");',),
    "X43_ANCHOR_DEFAULT": (r"if (!v || !v[0] || (v[0] == '0' && v[1] == '\0')) return 0;",),
    "X43_ANCHOR_ONE": (r"if (v[0] == '1' && v[1] == '\0') return 1;",),
    "X43_ANCHOR_TWO": (r"if (v[0] == '2' && v[1] == '\0') return 2;",),
    "X43_ANCHOR_FPRINTF": (
        "std::fprintf(stderr,",
        "invalid HERD_MUSA_GDN_INLINE_0SHFL='%s'",
        "(expected 0|1|2); refusing to guess",
    ),
    "X43_ANCHOR_ABORT": ("std::abort();",),
}

CONSUMER_GE1 = "imma_musa_gdn_inline_0shfl_mode() >= 1"
CONSUMER_LT2 = "imma_musa_gdn_inline_0shfl_mode() < 2"


# ---------------------------------------------------------------------------
# 编译截取切片的子进程探针
# ---------------------------------------------------------------------------

def build_probe(slice_text: str) -> Path:
    digest = hashlib.sha256(slice_text.encode("utf-8")).hexdigest()[:16]
    exe = BUILD_CACHE / f"probe_{digest}"
    if exe.exists():
        return exe
    cpp = (
        "#include <cstdio>\n#include <cstdlib>\n"
        + slice_text
        + "\nint main() {\n"
        + f'    int m = {FN_NAME}();\n'
        + '    std::printf("MODE=%d\\n", m);\n'
        + "    return 0;\n}\n"
    )
    src = BUILD_CACHE / f"probe_{digest}.cpp"
    src.write_text(cpp, encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++20", "-O2", "-w", "-o", str(exe), str(src)],
        check=True, capture_output=True, text=True, timeout=60,
    )
    return exe


def _run_probe(exe: Path, value: Optional[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    return subprocess.run(
        [str(exe)], env=env, capture_output=True, text=True, timeout=15
    )


# ---------------------------------------------------------------------------
# 评估器：对一份（已剥注释的）源码文本给出全部规则错误。
# 规则 ID 稳定，供变异体逐个断言期望规则被触发。
# ---------------------------------------------------------------------------

def evaluate(stripped: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    sl = extract_slice(stripped)
    if sl is None:
        return [("X43_FN_MISSING", f"missing {FN_NAME}() definition")]
    nsl = _norm(sl)
    whole_norm = _norm(stripped)

    for rule, needles in ANCHORS.items():
        for nd in needles:
            if _norm(nd) not in nsl:
                errs.append((rule, f"anchor missing in {FN_NAME} slice: {nd!r}"))

    # 切片计数基线：getenv/fprintf/abort 各 1 处（切片内逐字）
    for rule, needle, base in (
        ("X43_COUNT_GETENV_SLICE", 'std::getenv("HERD_MUSA_GDN_INLINE_0SHFL")', 1),
        ("X43_COUNT_FPRINTF_SLICE", "std::fprintf(stderr,", 1),
        ("X43_COUNT_ABORT_SLICE", "std::abort();", 1),
    ):
        got = nsl.count(_norm(needle))
        if got != base:
            errs.append((rule, f"{needle!r} in slice count={got}, baseline={base}"))

    # 切片独立性：不得混入相邻开关名（混写即判红）
    for other in ("HERD_MUSA_GDN_INLINE_R2", "HERD_MUSA_GDN_PREQUANT_R2"):
        if other in sl:
            errs.append(("X43_SLICE_CONTAMINATED", f"slice contains neighbour env {other}"))

    # 消费点基线（全文归一化）：>=1/<2 各 1 处，函数名总计 3 处
    for rule, needle, base in (
        ("X43_CONSUMER_GE1_COUNT", CONSUMER_GE1, 1),
        ("X43_CONSUMER_LT2_COUNT", CONSUMER_LT2, 1),
        ("X43_FN_NAME_COUNT", FN_NAME, 3),
    ):
        got = whole_norm.count(needle)
        if got != base:
            errs.append((rule, f"{needle!r} count={got}, baseline={base}"))

    # 无裸 getenv 直读：精确 env 串的 getenv 全文恰 1 处且在切片内
    span = extract_span(stripped)
    assert span is not None
    outside = stripped[: span[0]] + stripped[span[1]:]
    if 'std::getenv("HERD_MUSA_GDN_INLINE_0SHFL")' in outside:
        errs.append(("X43_BARE_GETENV_OUTSIDE", "bare getenv outside parser slice"))
    if stripped.count(ENV_NAME) != 2:
        errs.append((
            "X43_ENV_NAME_COUNT",
            f"env name occurrences={stripped.count(ENV_NAME)}, baseline=2",
        ))

    # 数值语义表：编译真切片子进程逐行实测
    try:
        exe = build_probe(sl)
    except Exception as exc:  # 编译失败本身即红，不静默
        errs.append(("X43_PROBE_BUILD_FAIL", str(exc)))
        return errs
    for label, value, expected in SEMANTIC_ROWS:
        p = _run_probe(exe, value)
        if expected is None:
            if p.returncode == 0:
                errs.append((f"X43_SEM_{label}",
                             f"env={value!r} must abort, got rc=0 out={p.stdout.strip()!r}"))
            elif f"invalid {ENV_NAME}=" not in p.stderr:
                errs.append((f"X43_SEM_{label}",
                             f"env={value!r} abort without named diagnostic: {p.stderr.strip()[:160]!r}"))
        else:
            if p.returncode != 0 or p.stdout.strip() != f"MODE={expected}":
                errs.append((f"X43_SEM_{label}",
                             f"env={value!r} expected MODE={expected}, got rc={p.returncode} "
                             f"out={p.stdout.strip()!r} err={p.stderr.strip()[:160]!r}"))
    return errs


# ---------------------------------------------------------------------------
# 变异体：内存副本替换，作用域限解析函数切片
# ---------------------------------------------------------------------------

def _mutate_slice(stripped: str, old: str, new: str) -> str:
    span = extract_span(stripped)
    assert span is not None, "mutant target slice missing"
    sl = stripped[span[0]:span[1]]
    assert old in sl, f"mutant anchor not in slice: {old!r}"
    mut = sl.replace(old, new, 1)
    return stripped[: span[0]] + mut + stripped[span[1]:]


MUTANTS: Dict[str, Tuple[str, str, str, Tuple[str, ...]]] = {
    # 缺省翻转：default 行 return 0 -> return 1（unset/empty/"0" 三行同变）
    "M1_FLIP_DEFAULT": (
        "return 0;", "return 1;",
        "flips default branch (also covers explicit \"0\")",
        ("X43_ANCHOR_DEFAULT", "X43_SEM_unset", "X43_SEM_empty", "X43_SEM_zero"),
    ),
    # 删非法值拒绝：abort -> return 0（静默回落形态）
    "M2_DELETE_ABORT": (
        "std::abort();", "return 0;",
        "removes fail-closed abort on invalid values",
        ("X43_ANCHOR_ABORT", "X43_SEM_bad_3", "X43_SEM_bad_10"),
    ),
    # 删 '1' 分支末尾校验：长值 "10" 由 abort 变松散首字符 MODE=1
    "M3_DROP_TAIL_ONE": (
        r"(v[0] == '1' && v[1] == '\0')", "(v[0] == '1')",
        "drops v[1]=='\\0' tail check on the '1' branch",
        ("X43_ANCHOR_ONE", "X43_SEM_bad_10"),
    ),
    # 删空串守卫 !v[0]："" 由 return 0 变 abort
    "M4_DROP_EMPTY_GUARD": (
        "!v || !v[0] ||", "!v ||",
        "drops empty-string guard on the default branch",
        ("X43_ANCHOR_DEFAULT", "X43_SEM_empty"),
    ),
}


class WaveX43GdnInline0ShflDefaultTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = HIP.read_text(encoding="utf-8")
        cls.stripped = strip_comments(cls.raw)

    def test_r1_anchors_and_failclosed_form(self) -> None:
        errs = evaluate(self.stripped)
        codes = [c for c, _ in errs]
        for rule in ANCHORS:
            self.assertNotIn(rule, codes, f"{rule} fired on live source: {errs}")
        self.assertNotIn("X43_FN_MISSING", codes)
        self.assertNotIn("X43_SLICE_CONTAMINATED", codes)

    def test_r2_semantic_table_real_subprocess(self) -> None:
        errs = evaluate(self.stripped)
        sem = [(c, d) for c, d in errs if c.startswith("X43_SEM_")]
        self.assertEqual(sem, [], f"semantic table mismatches: {sem}")
        self.assertEqual(errs, [], f"live source must be fully green: {errs}")

    def test_r3_counts_consumers_no_bare_getenv(self) -> None:
        # 原文计数基线（限 imma_repack.hip；不读 seams.cpp）
        self.assertEqual(self.raw.count('std::getenv("HERD_MUSA_GDN_INLINE_0SHFL")'), 1,
                         "baseline: exactly one getenv of this env in imma_repack.hip")
        self.assertEqual(self.raw.count(ENV_NAME), 2,
                         "baseline: env name = getenv line + fprintf line")
        norm = _norm(self.stripped)
        self.assertEqual(norm.count(CONSUMER_GE1), 1, "R2 dispatcher gate >=1 baseline (line ~20306)")
        self.assertEqual(norm.count(CONSUMER_LT2), 1, "seqs4 dispatcher gate <2 baseline (line ~20793)")
        self.assertEqual(norm.count(FN_NAME), 3, "definition + 2 consumersbaseline")
        errs = evaluate(self.stripped)
        bad = [(c, d) for c, d in errs
               if c.startswith(("X43_COUNT_", "X43_CONSUMER_", "X43_FN_NAME", "X43_ENV_NAME", "X43_BARE_"))]
        self.assertEqual(bad, [], f"count/consumer violations: {bad}")

    def test_r4_mutants_killed(self) -> None:
        for mid, (old, new, _desc, expected_rules) in MUTANTS.items():
            with self.subTest(mutant=mid):
                mutated = _mutate_slice(self.stripped, old, new)
                codes = {c for c, _ in evaluate(mutated)}
                for rule in expected_rules:
                    self.assertIn(rule, codes,
                                  f"{mid}: expected rule {rule} not fired; codes={sorted(codes)}")

    def test_r5_strip_function_negative(self) -> None:
        span = extract_span(self.stripped)
        self.assertIsNotNone(span)
        assert span is not None
        stripped_fn = self.stripped[: span[0]] + self.stripped[span[1]:]
        errs = evaluate(stripped_fn)
        codes = {c for c, _ in errs}
        self.assertIn("X43_FN_MISSING", codes, f"strip negative must not be vacuous: {errs}")
        self.assertNotEqual(errs, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
