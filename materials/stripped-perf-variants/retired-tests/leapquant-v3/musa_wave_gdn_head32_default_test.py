#!/usr/bin/env python3
"""Wave GDN HEAD32 默认 false 静态合同对抗测试（独立 QA，只读被测源码）。

去重结论（2026-12-16 现场复核）：在 `features/leapquant-v3/tests/` 与
`features/grouped-moe/tests/` 中检索 env 名 `HERD_MUSA_GDN_HEAD32` 与解析
函数名 `musa_gdn_head32_enabled` 均无命中，目标文件
`musa_wave_gdn_head32_default_test.py` 不存在，故新建本文件（不覆盖任何旧文件）。

背景（现场复核，`features/leapquant-v3/src/gdn_leap.hip`）：
  - 解析函数 `musa_gdn_head32_enabled()` 定义于 :6572-6581，位于
    `#if defined(__MUSA_BUILD__)`（:4840 开、:6582 关）内；`std::getenv` 直读
    于 :6577，返回表达式逐字为
    `return (v && v[0] == '1' && v[1] == '\\0');`，
    进程级 `static const bool enabled` 缓存（:6576），尾部 `return enabled;`。
  - 当前真实语义（按源码字面求值）：未设 -> false、"" -> false、"0" -> false、
    精确 "1"（含单字符末尾校验 `v[1] == '\\0'`）-> true；"2"/"true"/" 1"/"10"/
    "01"/"yes" 等其余任何值 -> false。松散无拒绝：解析切片内无
    `std::fprintf`、无 `std::abort()`、无任何具名拒绝分支，非法值静默回落
    false。本测试把「松散无拒绝」显式锁为当前语义缺口，不在本域改源码收紧，
    不臆造 fail-closed。
  - 消费点恰 2 处：单流路径 :9041 与 seqs.n==1 路径 :9245，均以
    `if (musa_gdn_head32_enabled()) {` 选择 `leap_gdn_skinny_head32_512`
    变体，else 回退既有 slice + finish_shfl 路径；全文件该 env 的
    `getenv` 直读恰 1 处（:6577，解析函数内），不存在裸 getenv 旁路。

本静态合同只锁当前真实语义（默认 false + 精确 "1"）；它不声称已验真机、
不连远端、不主张改 fail-closed。松散语义若与预期不符以现场源码为准，
并在交付记录中注明。

Ordered Requirement List (N=5) & Constrained Combinatorial Testing (CCT)，
Algorithm G 坐标轴：取值轴（unset/""/"0"/"1"/"2"/"true"/" 1"/"10"/"01"/"yes"）
× 构建轴（__MUSA_BUILD__ 视图 / STRATA_USE_HIP 视图）× 消费轴（单流 rows==1
路径 :9041 / seqs.n==1 路径 :9245 × head32 变体 / slice+finish 回退）× 变异轴。
CCT 子集（保序、取物理有意义子集）：
  R1_DEFAULT_FALSE_LOOSE_ANCHORS
      解析函数存在；`std::getenv("HERD_MUSA_GDN_HEAD32")` 与返回表达式原文锚
      `return (v && v[0] == '1' && v[1] == '\\0');` 在函数切片内命中；
      切片内 `std::fprintf`/`std::abort()` 计数恰 0（松散无拒绝当前语义）；
      全文件 getenv 基线恰 1 处；HIP 视图函数零泄漏。
  R2_EXACT_ONE_SEMANTICS_TABLE
      从函数切片抽取返回表达式做字面求值（源码字面求值，非编译截取），
      语义表逐行断言：unset/""/"0"/"2"/"true"/" 1"/"10"/"01"/"yes" 均 false，
      仅 "1" 为 true；静态形状锚与语义表同源（同一表达式既被锚定又被求值）。
  R3_CACHE_AND_ORDER
      函数体内顺序固定：getenv < 返回表达式；`static const bool enabled`
      缓存 + `return enabled;` 保留。
  R4_CONSUMPTION_GATES
      MUSA 视图门控 `if (musa_gdn_head32_enabled()) {` 恰 2 次，各紧邻
      head32 发射；各处 else 回退 slice 发射恰 2 次；无裸 getenv 旁路。
  R5_ADVERSARIAL_MUTANTS
      内存副本单点变异至少 6 个须按预期规则 ID 被判红：恒 true 翻转、
      `!v || v[0] != '0'` 松散翻转、删末尾校验（"10" false->true）、
      去 static 缓存、旁路门控、追加裸 getenv；含剥离负例：删除整个
      解析函数 / 空源码后评估器必须判红（非空转）。
      变异替换一律限解析函数切片（门控/裸 getenv 变异限消费切片），
      禁止全文 replace 误杀别开关。

现场点数基线（写入注释防漂移）：`getenv("HERD_MUSA_GDN_HEAD32")` 全文件
恰 1 处（:6577）；`if (musa_gdn_head32_enabled()) {` 恰 2 处（:9041/:9245）；
解析切片内 `std::abort()` / `std::fprintf` 恰 0 处。
"""
from __future__ import annotations

import pathlib
import re
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

ENV_NAME = "HERD_MUSA_GDN_HEAD32"
FN_NAME = "musa_gdn_head32_enabled"

# 现场逐字锚（gdn_leap.hip :6577 / :6578，2026-12-16 复核原文，禁止凭记忆改写）。
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_GDN_HEAD32")'
GETENV_READ = 'getenv("HERD_MUSA_GDN_HEAD32"'
EXPR_ANCHOR = "return (v && v[0] == '1' && v[1] == '\\0');"
GATE_TEXT = "if (musa_gdn_head32_enabled()) {"

# 语义表（源码字面求值）：仅精确 "1" 为 true，其余全部 false。
SEMANTIC_TABLE: List[Tuple[Optional[str], bool]] = [
    (None, False),
    ("", False),
    ("0", False),
    ("1", True),
    ("2", False),
    ("true", False),
    (" 1", False),
    ("10", False),
    ("01", False),
    ("yes", False),
]

_HEAD32_LAUNCH_RE = (
    r"if \(musa_gdn_head32_enabled\(\)\) \{\s*"
    r"leap_gdn_skinny_head32_512_musa_kernel<<<"
)
_FALLBACK_RE = r"\} else \{\s*leap_gdn_skinny_slice_musa_kernel<<<"


# ============================================================================
# Comment-aware C++ / Preprocessor extraction helpers（与同目录既有测试同源）
# ============================================================================

def strip_comments(src: str) -> str:
    out: List[str] = []
    i = 0
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, macros: Dict[str, int]) -> bool:
    s = re.sub(
        r"\bdefined\s*\(\s*(\w+)\s*\)",
        lambda m: "1" if macros.get(m.group(1), 0) else "0",
        expr,
    )
    s = re.sub(
        r"\bdefined\s+(\w+)\b",
        lambda m: "1" if macros.get(m.group(1), 0) else "0",
        s,
    )
    s = re.sub(
        r"\b([A-Za-z_]\w*)\b",
        lambda m: str(macros.get(m.group(1), 0)),
        s,
    )
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)
    if not re.fullmatch(r"[\s0-9()<>!=+\-*/&|^andornot]+", s):
        return False
    try:
        return bool(eval(s, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception:
        return False


def eval_preprocessor(src: str, macros: Dict[str, int]) -> str:
    """Evaluate `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif` blocks cleanly."""
    clean = strip_comments(src)
    raw_lines = clean.splitlines()
    lines: List[str] = []
    i = 0
    while i < len(raw_lines):
        ln = raw_lines[i]
        while ln.endswith("\\") and i + 1 < len(raw_lines):
            ln = ln[:-1] + raw_lines[i + 1]
            i += 1
        lines.append(ln)
        i += 1

    stack: List[Tuple[bool, bool, bool]] = []
    out: List[str] = []
    for ln in lines:
        m = re.match(r"^\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)$", ln)
        if not m:
            if not stack or stack[-1][2]:
                out.append(ln)
            continue
        kw, rest = m.group(1), m.group(2).strip()
        if kw == "ifdef":
            parent = stack[-1][2] if stack else True
            cond = bool(macros.get(rest.split()[0], 0)) if rest else False
            active = parent and cond
            stack.append((parent, active, active))
        elif kw == "ifndef":
            parent = stack[-1][2] if stack else True
            cond = not bool(macros.get(rest.split()[0], 0)) if rest else True
            active = parent and cond
            stack.append((parent, active, active))
        elif kw == "if":
            parent = stack[-1][2] if stack else True
            cond = _eval_pp_expr(rest, macros) if parent else False
            active = parent and cond
            stack.append((parent, active, active))
        elif kw == "elif":
            if not stack:
                continue
            parent, taken, _ = stack.pop()
            cond = (not taken) and parent and _eval_pp_expr(rest, macros)
            stack.append((parent, taken or cond, cond))
        elif kw == "else":
            if not stack:
                continue
            parent, taken, _ = stack.pop()
            active = parent and (not taken)
            stack.append((parent, True, active))
        elif kw == "endif":
            if stack:
                stack.pop()
    return "\n".join(out)


def match_pair(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def extract_function_def(src: str, name: str) -> Optional[str]:
    clean = strip_comments(src)
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.start()
        start = pos
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        prefix = clean[start:pos]
        if re.search(r"\b(?:return|if|while|for|switch|sizeof|decltype)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.|::|=|\(|!|,|\?|&|\|)\s*$", prefix):
            continue
        hdr = prefix.lstrip()
        real_start = start + (len(prefix) - len(hdr))
        op = m.end() - 1
        cp = match_pair(clean, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        tail = clean[j : j + 200]
        mb = re.match(
            r"(?:(?:const|noexcept|override|final|__attribute__\s*\(\([^)]*\)\))\s*)*\{",
            tail,
        )
        if not mb:
            continue
        bo = j + mb.end() - 1
        bc = match_pair(clean, bo, "{", "}")
        if bc < 0:
            continue
        lines = clean[real_start : bc + 1].splitlines(keepends=True)
        while lines and (lines[0].strip() == "" or lines[0].lstrip().startswith("#")):
            lines.pop(0)
        return "".join(lines)
    return None


def _fn_span(clean: str, name: str) -> Optional[Tuple[int, int]]:
    """Return (start, end_exclusive) of the function definition in comment-stripped text."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        pos = m.start()
        start = pos
        while start > 0 and clean[start - 1] not in ";{}":
            start -= 1
        prefix = clean[start:pos]
        if re.search(r"\b(?:return|if|while|for|switch|sizeof|decltype)\b\s*$", prefix):
            continue
        if re.search(r"(?:->|\.|::|=|\(|!|,|\?|&|\|)\s*$", prefix):
            continue
        op = m.end() - 1
        cp = match_pair(clean, op, "(", ")")
        if cp < 0:
            continue
        j = cp + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        mb = re.match(
            r"(?:(?:const|noexcept|override|final|__attribute__\s*\(\([^)]*\)\))\s*)*\{",
            clean[j : j + 200],
        )
        if not mb:
            continue
        bo = j + mb.end() - 1
        bc = match_pair(clean, bo, "{", "}")
        if bc < 0:
            continue
        hdr = prefix.lstrip()
        real_start = start + (len(prefix) - len(hdr))
        return (real_start, bc + 1)
    return None


# ============================================================================
# 源码字面语义求值：把解析函数返回表达式按 C++ 字面语义对每个取值求值
# ============================================================================

def _extract_return_expr(fn: str) -> Optional[str]:
    """抽取解析函数内第一条 `return ...;` 表达式（lambda 内的判定表达式）。"""
    for m in re.finditer(r"\breturn\s+(.+?);", fn, re.S):
        expr = m.group(1).strip()
        if "v" in expr or expr in ("true", "false"):
            return expr
    return None


def _eval_head32_expr(expr: str, value: Optional[str]) -> bool:
    """按 C++ 字面语义求值返回表达式（v 为 getenv 结果，None 表示未设）。

    短路语义由 Python `and`/`or` 保持；v[0]/v[1] 在空串/单字符时映射为
    字符串终止符 '\\0'，与 C 字符串下标语义一致。
    """
    vnn = value is not None
    v0 = value[0] if (value is not None and len(value) > 0) else "\x00"
    v1 = value[1] if (value is not None and len(value) > 1) else "\x00"
    e = expr
    e = re.sub(r"\*v\b", "v0", e)
    e = e.replace("v[0]", "v0").replace("v[1]", "v1")
    e = re.sub(r"\bv\b", "vnn", e)
    e = e.replace("'\\0'", '"\\x00"')
    e = re.sub(r"'(\\.|[^'])'", lambda m: '"' + m.group(1) + '"', e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    if not re.fullmatch(r"[\s0-9A-Za-z_()<>!=+\-*/&|.'\"\\andornot]+", e):
        raise ValueError(f"表达式超出可求值字符集: {expr!r} -> {e!r}")
    return bool(eval(e, {"__builtins__": {}}, {"vnn": vnn, "v0": v0, "v1": v1}))  # noqa: S307


# ============================================================================
# 静态合同评估器（R1-R4）——基线与全部变异体共用同一判红逻辑
# ============================================================================

def audit(src: str) -> List[Tuple[str, str]]:
    """Return list of `(rule_id, message)` violations for one source snapshot."""
    errs: List[Tuple[str, str]] = []
    clean = strip_comments(src)

    fn = extract_function_def(clean, FN_NAME)
    if fn is None:
        errs.append(("R1_FN_MISSING", f"{FN_NAME}() definition missing"))
    else:
        if GETENV_ANCHOR not in fn:
            errs.append(
                ("R1_GETENV_ANCHOR_MISSING",
                 f"解析函数内 std::getenv 原文锚缺失: {GETENV_ANCHOR}"),
            )
        if EXPR_ANCHOR not in fn:
            errs.append(
                ("R1_EXPR_ANCHOR_MISSING",
                 "返回表达式原文锚缺失（精确 \"1\" + v[1]=='\\0' 逐字形态）"),
            )
        # 当前锁定语义为松散无拒绝：切片内出现拒绝分支即与现场语义漂移，判红。
        # （这是「松散无拒绝」缺口的显式钉子，不主张改 fail-closed。）
        if "std::abort()" in fn or "std::fprintf" in fn or "fprintf(" in fn:
            errs.append(
                ("R1_LOOSE_GUARD_PRESENT",
                 "解析切片内出现 fprintf/abort 拒绝分支，与当前松散无拒绝语义不符"),
            )
        if not re.search(r"\bstatic\s+const\s+bool\s+enabled\b", fn):
            errs.append(("R3_STATIC_CACHE_MISSING", "进程级 static const bool enabled 缓存缺失"))
        if "return enabled;" not in fn:
            errs.append(("R3_RETURN_ENABLED_MISSING", "函数尾部必须 return enabled;"))

        # R2：语义表字面求值（与原文锚同源：同一条返回表达式）。
        expr = _extract_return_expr(fn)
        if expr is None:
            errs.append(("R2_EXPR_EXTRACT_FAIL", "无法从解析函数抽取返回表达式"))
        else:
            for value, expected in SEMANTIC_TABLE:
                try:
                    got = _eval_head32_expr(expr, value)
                except Exception as exc:  # noqa: BLE001
                    errs.append(
                        ("R2_SEMANTICS_EVAL_FAIL",
                         f"取值 {value!r} 求值失败: {exc}"),
                    )
                    continue
                if got != expected:
                    errs.append(
                        ("R2_SEMANTICS_MISMATCH",
                         f"取值 {value!r} 期望 {expected} 实得 {got}（表达式: {expr}）"),
                    )

        # R3 顺序合同：getenv < 返回表达式。
        p_get = fn.find(GETENV_ANCHOR)
        p_expr = fn.find(EXPR_ANCHOR)
        positions = [p_get, p_expr]
        if any(p < 0 for p in positions):
            errs.append(("R3_ORDER_ANCHOR_MISSING", "顺序锚缺失: getenv/return_expr"))
        elif not (p_get < p_expr):
            errs.append(
                ("R3_ORDER_SCRAMBLED",
                 f"解析顺序颠倒: getenv={p_get} return_expr={p_expr}"),
            )

    # 裸 getenv 直读基线：全文件恰 1 处（解析函数内），多一处即旁路绕过解析函数。
    n_reads = len(re.findall(re.escape(GETENV_READ), clean))
    if n_reads != 1:
        errs.append(
            ("R1_SINGLE_GETENV", f"getenv(\"{ENV_NAME}\") 基线应为 1 处，实为 {n_reads} 处"),
        )

    musa_on = eval_preprocessor(src, {"__MUSA_BUILD__": 1})
    hip_on = eval_preprocessor(src, {"STRATA_USE_HIP": 1})

    if extract_function_def(musa_on, FN_NAME) is None:
        errs.append(("R4_MUSA_FN_MISSING", f"{FN_NAME}() 必须在 __MUSA_BUILD__ 视图可见"))
    if extract_function_def(hip_on, FN_NAME) is not None:
        errs.append(("R1_NONMUSA_LEAK", f"{FN_NAME}() 必须只在 __MUSA_BUILD__ 视图可见"))

    n_gates = musa_on.count(GATE_TEXT)
    if n_gates != 2:
        errs.append(
            ("R4_GATE_COUNT",
             f"__MUSA_BUILD__ 视图门控 if (musa_gdn_head32_enabled()) 应恰 2 次，实为 {n_gates} 次"),
        )
    n_launch = len(re.findall(_HEAD32_LAUNCH_RE, musa_on))
    if n_launch != 2:
        errs.append(
            ("R4_HEAD32_LAUNCH_ADJACENT_MISSING",
             f"门控后紧邻 head32 发射应恰 2 处，实为 {n_launch} 处"),
        )
    n_fallback = len(re.findall(_FALLBACK_RE, musa_on))
    if n_fallback != 2:
        errs.append(
            ("R4_FALLBACK_MISSING",
             f"else 回退 slice 发射应恰 2 处，实为 {n_fallback} 处"),
        )

    return errs


def _mutate_fn(clean: str, old: str, new: str) -> str:
    """在解析函数体内做单点替换（限定作用域，避开 mega 等别开关同形锚）。"""
    span = _fn_span(clean, FN_NAME)
    if span is None:
        raise AssertionError(f"cannot locate {FN_NAME} span for mutation")
    s, e = span
    body = clean[s:e]
    if old not in body:
        raise AssertionError(f"mutation anchor not found inside {FN_NAME}: {old!r}")
    return clean[:s] + body.replace(old, new, 1) + clean[e:]


# ============================================================================
# Unit test suite
# ============================================================================

class TestWaveGdnHead32DefaultContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = GDN_HIP.read_text(encoding="utf-8")
        cls.clean_src = strip_comments(cls.raw_src)

    def test_r1_r3_r4_static_contract_baseline(self) -> None:
        """{R1,R3,R4}: getenv/表达式原文锚、松散无拒绝、缓存与顺序、双消费门控与回退。"""
        # 原文（未剥注释）形态亦须命中：含注释行下方的解析体不得被注释冒充。
        self.assertIn(GETENV_ANCHOR, self.raw_src)
        self.assertIn(EXPR_ANCHOR, self.raw_src)
        self.assertIn(GATE_TEXT, self.raw_src)
        errs = audit(self.raw_src)
        self.assertEqual(
            errs,
            [],
            "静态合同违反:\n" + "\n".join(f"  - {rid}: {msg}" for rid, msg in errs),
        )

    def test_r2_semantics_table_literal_eval(self) -> None:
        """{R2}: 返回表达式字面求值锁语义表——仅精确 "1" 为 true，其余全 false。"""
        fn = extract_function_def(self.clean_src, FN_NAME)
        self.assertIsNotNone(fn, "解析函数须可抽取")
        assert fn is not None
        expr = _extract_return_expr(fn)
        self.assertIsNotNone(expr, "返回表达式须可抽取")
        assert expr is not None
        for value, expected in SEMANTIC_TABLE:
            with self.subTest(value=value):
                self.assertEqual(
                    _eval_head32_expr(expr, value),
                    expected,
                    f"取值 {value!r} 语义与现场字面不符（表达式: {expr}）",
                )

    def test_r5_static_mutants_killed_by_exact_rule(self) -> None:
        """{R1,R2,R3,R4,R5}: 6 个内存副本单点变异须按预期规则 ID 判红。"""
        base_errs = audit(self.raw_src)
        self.assertEqual(base_errs, [], f"基线未绿，先修基线再评变异体: {base_errs}")
        clean = self.clean_src

        def bypass_gates() -> str:
            self.assertEqual(clean.count(GATE_TEXT), 2, "门控文本在 clean 中应恰 2 次")
            return clean.replace(GATE_TEXT, "if (true) {")

        mutants: List[Tuple[str, str, str]] = [
            (
                "M1_FLIP_ALWAYS_TRUE",
                _mutate_fn(clean, EXPR_ANCHOR, "return true;"),
                "R1_EXPR_ANCHOR_MISSING",
            ),
            (
                "M2_FLIP_NOT_ZERO_LOOSE",
                _mutate_fn(clean, EXPR_ANCHOR, "return (!v || v[0] != '0');"),
                "R2_SEMANTICS_MISMATCH",
            ),
            (
                "M3_DROP_NUL_CHECK",
                _mutate_fn(clean, EXPR_ANCHOR, "return (v && v[0] == '1');"),
                "R2_SEMANTICS_MISMATCH",
            ),
            (
                "M4_DROP_STATIC_CACHE",
                _mutate_fn(clean, "static const bool enabled", "const bool enabled"),
                "R3_STATIC_CACHE_MISSING",
            ),
            (
                "M5_BYPASS_GATES",
                bypass_gates(),
                "R4_GATE_COUNT",
            ),
            (
                "M6_SECOND_BARE_GETENV",
                self.raw_src + '\nstatic const char* _rogue_head32 = std::getenv("HERD_MUSA_GDN_HEAD32");\n',
                "R1_SINGLE_GETENV",
            ),
        ]

        for name, mutant_src, expected_rule in mutants:
            with self.subTest(mutant=name):
                self.assertNotEqual(mutant_src, self.raw_src, f"变异体 {name} 是空操作")
                errs = audit(mutant_src)
                rule_ids = {rid for rid, _ in errs}
                self.assertIn(
                    expected_rule,
                    rule_ids,
                    f"变异体 {name} 未被 {expected_rule} 杀死; errs={errs}",
                )

        # M3 须由语义表精确捕获："10" 由 false 变 true（删末尾校验的可见后果）。
        with self.subTest(mutant="M3_DROP_NUL_CHECK_semantic_witness"):
            m3_errs = audit(mutants[2][1])
            self.assertTrue(
                any("R2_SEMANTICS_MISMATCH" in rid and "'10'" in msg for rid, msg in m3_errs),
                f"M3 未被 \"10\" 语义行判红; errs={m3_errs}",
            )

    def test_r5_negative_stripped_nonvacuity(self) -> None:
        """{R1,R5}: 剥离负例——删解析函数 / 空源码后评估器必须判红（非空转）。"""
        span = _fn_span(self.clean_src, FN_NAME)
        self.assertIsNotNone(span, "基线源码须能定位解析函数作用域")
        assert span is not None
        s, e = span
        deleted = self.clean_src[:s] + self.clean_src[e:]
        errs = audit(deleted)
        self.assertTrue(errs, "删除解析函数后评估器为空转（未判红）")
        self.assertIn("R1_FN_MISSING", {rid for rid, _ in errs})

        empty_errs = audit("")
        self.assertTrue(empty_errs, "空源码必须判红")
        self.assertIn("R1_FN_MISSING", {rid for rid, _ in empty_errs})


if __name__ == "__main__":
    unittest.main()
