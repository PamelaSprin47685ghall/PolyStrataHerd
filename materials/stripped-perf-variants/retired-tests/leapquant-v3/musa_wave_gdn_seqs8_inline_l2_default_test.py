#!/usr/bin/env python3
"""Wave GDN seqs8 INLINE_L2 默认 OFF 静态合同对抗测试（独立 QA，只读被测源码）。

背景（现场复核，2026-12-16，`features/leapquant-v3/src/gdn_leap.hip`）：
  - 解析函数 `musa_gdn_seqs8_inline_l2_enabled()` 定义于 :5050-5066，解析
    `HERD_MUSA_GDN_SEQS8_INLINE_L2`：未设/""/"0" -> false（默认 OFF），
    "1" -> true，其余非法值具名 fprintf + std::abort() fail-closed。
  - 该杠杆已实测证伪：B=16 时 17xGDN 22.64 -> 23.13 ms/beat、wall
    279.17 -> 266.40 tok/s，必须保持默认 OFF（权威台账见 AGENTS.md §7.15.4）。
  - 消费点 `:10254` 以 `(split_mode == 0) && musa_gdn_seqs8_inline_l2_enabled()`
    门控 seqs8 发射；conv 段（:10295/:10305）与 state 段（:10389-10460）
    共 8 处 `if (seqs8_inline_l2) {` 选择 inline-L2（nol2/convtail）变体，
    else 回退既有 conv/state 路径。

本静态合同只锁「默认 OFF」与「fail-closed」的源码形状；它不声称已验真机。
杠杆的 B=16 回归结论以 §7.15.4 台账为准，本测试不声称已验真机、不连远端。

Ordered Requirement List (N=5) & Constrained Combinatorial Testing (CCT)，
Algorithm G 坐标轴：取值轴（unset/""/"0"/"1"/非法）× 构建轴
（__MUSA_BUILD__ 开/STRATA_USE_HIP 开/皆关）× 发射轴（conv/state ×
dparity/ph128/q8/plain）× 变异轴。CCT 要求子集：
  R1_DEFAULT_OFF_FAIL_CLOSED
      解析函数存在；缺省分支原文锚
      `if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;`
      命中（含注释行下方的解析体）；非法值分支含具名
      `std::fprintf(stderr, "...HERD_MUSA_GDN_SEQS8_INLINE_L2...")` + `std::abort();`；
      全文件该 getenv 直读基线 = 1 处（:5057，解析函数内，禁止裸 getenv 绕过）。
  R2_OPTIN_ONE_TRUE
      `"1"` 合法分支原文锚 `if (v[0] == '1' && v[1] == '\\0') return true;`
      存在（含单字符末尾校验 v[1]=='\\0'）。
  R3_ORDER_AND_CACHE
      同一函数体内顺序固定：getenv < 缺省 false < "1" true < fprintf < abort；
      进程级 `static const bool enabled` 缓存 + `return enabled;` 保留。
  R4_CONSUMPTION_GATE
      `__MUSA_BUILD__` 视图恰含 1 次门控表达式
      `const bool seqs8_inline_l2 = (split_mode == 0) && musa_gdn_seqs8_inline_l2_enabled();`，
      HIP 视图恰含 1 次 `const bool seqs8_inline_l2 = false;` 且函数名零泄漏；
      seqs8 发射恰 8 处 `if (seqs8_inline_l2) {`，conv 双 nol2 发射与
      state 代表性 nol2 发射紧邻门控，各 else 回退既有 conv/state 路径存在。
  R5_ADVERSARIAL_MUTANTS
      内存副本单点变异至少 10 个须按预期规则 ID 被判红（缺省改 true、
      删 abort、删 "0" 析取、"1" 改 false、删 "1" 末尾校验、去 static 缓存、
      旁路门控表达式、删一处 conv 门控、追加裸 getenv、非 MUSA 泄漏）；
      含剥离负例：删除整个解析函数后评估器必须判红（非空转），
      空源码同样判红。

现场点数基线（写入注释防漂移）：`getenv("HERD_MUSA_GDN_SEQS8_INLINE_L2"` 全文件
恰 1 处（:5057）；`if (seqs8_inline_l2)` 恰 8 处；`_nol2_kernel<<<` conv 发射恰 2 处。
"""
from __future__ import annotations

import pathlib
import re
import unittest
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP = ROOT / "features/leapquant-v3/src/gdn_leap.hip"

ENV_NAME = "HERD_MUSA_GDN_SEQS8_INLINE_L2"
FN_NAME = "musa_gdn_seqs8_inline_l2_enabled"
HOST_FN = "leap_q4_gdn_raw_fp16_step_seqs_fused"

# 现场逐字锚（gdn_leap.hip :5058 / :5059，2026-12-16 复核原文，禁止凭记忆改写）。
DEFAULT_ANCHOR = "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return false;"
ONE_ANCHOR = "if (v[0] == '1' && v[1] == '\\0') return true;"
GATE_ANCHOR = (
    "const bool seqs8_inline_l2 = (split_mode == 0) && "
    "musa_gdn_seqs8_inline_l2_enabled();"
)
GATE_FALSE_ANCHOR = "const bool seqs8_inline_l2 = false;"
GETENV_READ = 'getenv("HERD_MUSA_GDN_SEQS8_INLINE_L2"'

_ADJACENCY: Tuple[Tuple[str, str], ...] = (
    (
        "R4_CONV_NOL2_ADJACENT_MISSING",
        r"if \(seqs8_inline_l2\) \{\s*leap_q4_conv_norm_gates_seqs8_nol2_kernel<<<",
    ),
    (
        "R4_CONV_DPARITY_NOL2_ADJACENT_MISSING",
        r"if \(seqs8_inline_l2\) \{\s*leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel<<<",
    ),
    (
        "R4_STATE_PH128_NOL2_ADJACENT_MISSING",
        r"if \(seqs8_inline_l2\) \{\s*leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, true, true><<<",
    ),
    (
        "R4_STATE_Q8_NOL2_ADJACENT_MISSING",
        r"if \(seqs8_inline_l2\) \{\s*leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<true, false, true><<<",
    ),
    (
        "R4_STATE_PLAIN_NOL2_ADJACENT_MISSING",
        r"if \(seqs8_inline_l2\) \{\s*leap_q4_gdn_fp16_head32_512_seqs8_musa_kernel<false, false, true><<<",
    ),
    (
        "R4_STATE_DPARITY_NOL2_ADJACENT_MISSING",
        r"if \(seqs8_inline_l2\) \{\s*leap_q4_gdn_fp16_head32_512_seqs8_dparity_musa_kernel<false, true, true><<<",
    ),
)


# ============================================================================
# Comment-aware C++ / Preprocessor extraction helpers（与同目录 X41 测试同源）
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
        if DEFAULT_ANCHOR not in fn:
            errs.append(
                ("R1_DEFAULT_ANCHOR_MISSING",
                 "缺省分支原文锚缺失（未设/\"\"/\"0\" return false 逐字形态）"),
            )
        if f'"{ENV_NAME}"' not in fn:
            errs.append(("R1_ENV_NOT_IN_FN", f"{FN_NAME}() does not read {ENV_NAME}"))
        if "std::fprintf(stderr," not in fn:
            errs.append(("R1_INVALID_NO_STDERR_FPRINTF", "非法值分支必须 std::fprintf(stderr, ...)"))
        if "std::abort();" not in fn:
            errs.append(("R1_INVALID_NO_ABORT", "非法值分支必须 std::abort();"))
        if not re.search(r"leapquant:\s*invalid\s+HERD_MUSA_GDN_SEQS8_INLINE_L2=", fn):
            errs.append(
                ("R1_INVALID_NO_NAMED_DIAG",
                 "非法值诊断必须具名含 HERD_MUSA_GDN_SEQS8_INLINE_L2"),
            )
        if ONE_ANCHOR not in fn:
            errs.append(
                ("R2_ONE_ANCHOR_MISSING",
                 "\"1\" 合法分支原文锚缺失（含 v[1]=='\\0' 末尾校验）"),
            )
        if not re.search(r"\bstatic\s+const\s+bool\s+enabled\b", fn):
            errs.append(("R3_STATIC_CACHE_MISSING", "进程级 static const bool enabled 缓存缺失"))
        if "return enabled;" not in fn:
            errs.append(("R3_RETURN_ENABLED_MISSING", "函数尾部必须 return enabled;"))

        # 顺序合同：getenv < 缺省 false < "1" true < fprintf < abort。
        p_get = fn.find(GETENV_READ)
        p_def = fn.find(DEFAULT_ANCHOR)
        p_one = fn.find(ONE_ANCHOR)
        p_fp = fn.find("std::fprintf(stderr,")
        p_ab = fn.find("std::abort();")
        positions = [p_get, p_def, p_one, p_fp, p_ab]
        labels = ["getenv", "default_false", "one_true", "fprintf", "abort"]
        if any(p < 0 for p in positions):
            missing = [lab for lab, p in zip(labels, positions) if p < 0]
            errs.append(("R3_ORDER_ANCHOR_MISSING", f"顺序锚缺失: {missing}"))
        elif not (p_get < p_def < p_one < p_fp < p_ab):
            errs.append(
                ("R3_ORDER_SCRAMBLED",
                 f"解析顺序颠倒: getenv={p_get} default={p_def} one={p_one} "
                 f"fprintf={p_fp} abort={p_ab}"),
            )

    # 裸 getenv 直读基线：全文件恰 1 处（解析函数内），多一处即旁路。
    n_reads = len(re.findall(re.escape(GETENV_READ), clean))
    if n_reads != 1:
        errs.append(
            ("R1_SINGLE_GETENV", f"getenv(\"{ENV_NAME}\") 基线应为 1 处，实为 {n_reads} 处"),
        )

    musa_on = eval_preprocessor(src, {"__MUSA_BUILD__": 1})
    hip_on = eval_preprocessor(src, {"STRATA_USE_HIP": 1})

    if musa_on.count(GATE_ANCHOR) != 1:
        errs.append(
            ("R4_GATE_EXPR_MISSING",
             f"__MUSA_BUILD__ 视图门控表达式应恰 1 次，实为 {musa_on.count(GATE_ANCHOR)} 次"),
        )
    if hip_on.count(GATE_FALSE_ANCHOR) != 1:
        errs.append(
            ("R4_GATE_FALSE_MISSING",
             f"HIP 视图 const bool seqs8_inline_l2 = false; 应恰 1 次，实为 {hip_on.count(GATE_FALSE_ANCHOR)} 次"),
        )
    if hip_on.count(f"{FN_NAME}()") != 0:
        errs.append(("R4_NONMUSA_NAME_LEAK", f"{FN_NAME}() 不得泄漏进非 MUSA 视图"))
    if extract_function_def(hip_on, FN_NAME) is not None:
        errs.append(("R1_NONMUSA_LEAK", f"{FN_NAME}() 必须只在 __MUSA_BUILD__ 视图可见"))

    host = extract_function_def(musa_on, HOST_FN)
    if host is None:
        errs.append(("R4_HOST_FN_MISSING", f"{HOST_FN} 发射主机函数缺失"))
    else:
        if host.count(GATE_ANCHOR) != 1:
            errs.append(("R4_HOST_GATE_MISSING", "发射主机内门控表达式应恰 1 次"))
        n_gates = host.count("if (seqs8_inline_l2) {")
        if n_gates != 8:
            errs.append(
                ("R4_GATE_COUNT", f"seqs8 门控点应为 8 处，实为 {n_gates} 处"),
            )
        for rule_id, pat in _ADJACENCY:
            if not re.search(pat, host):
                errs.append((rule_id, f"门控后紧邻发射缺失: {pat}"))
        if not re.search(r"\} else \{\s*leap_q4_conv_norm_gates_seqs8_kernel<<<", host):
            errs.append(("R4_CONV_FALLBACK_MISSING", "conv 段 else 既有路径回退缺失"))
        if not re.search(r"\} else \{\s*leap_q4_conv_norm_gates_seqs8_dparity_kernel<<<", host):
            errs.append(("R4_CONV_DPARITY_FALLBACK_MISSING", "conv dparity 段 else 回退缺失"))
        if host.count("} else if (!seqs8_zero_shfl) {") < 6:
            errs.append(("R4_STATE_FALLBACK_MISSING", "state 段 else-if 回退链不足 6 处"))

    return errs


def _mutate_fn(clean: str, old: str, new: str) -> str:
    """在解析函数体内做单点替换（限定作用域，避开同形兄弟函数 zero_shfl）。"""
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

class TestWaveGdnSeqs8InlineL2DefaultContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_src = GDN_HIP.read_text(encoding="utf-8")
        cls.clean_src = strip_comments(cls.raw_src)

    def test_r1_r2_r3_r4_static_contract_baseline(self) -> None:
        """{R1,R2,R3,R4}: 默认 OFF 原文锚、"1" 合法锚、fail-closed、顺序与缓存、消费门控。"""
        # 原文（未剥注释）形态亦须命中：含注释行下方的解析体不得被注释冒充。
        self.assertIn(DEFAULT_ANCHOR, self.raw_src)
        self.assertIn(ONE_ANCHOR, self.raw_src)
        self.assertIn(GATE_ANCHOR, self.raw_src)
        errs = audit(self.raw_src)
        self.assertEqual(
            errs,
            [],
            "静态合同违反:\n" + "\n".join(f"  - {rid}: {msg}" for rid, msg in errs),
        )

    def test_r5_static_mutants_killed_by_exact_rule(self) -> None:
        """{R1,R2,R3,R4,R5}: 10 个内存副本单点变异须按预期规则 ID 判红。"""
        base_errs = audit(self.raw_src)
        self.assertEqual(base_errs, [], f"基线未绿，先修基线再评变异体: {base_errs}")
        clean = self.clean_src

        def replace_gate_once() -> str:
            old = "(split_mode == 0) && musa_gdn_seqs8_inline_l2_enabled()"
            self.assertEqual(clean.count(old), 1, "门控表达式在 clean 中应恰 1 次")
            return clean.replace(old, "true", 1)

        mutants: List[Tuple[str, str, str]] = [
            (
                "M1_DEFAULT_TRUE",
                _mutate_fn(clean, DEFAULT_ANCHOR, "if (!v || v[0] == '\\0' || (v[0] == '0' && v[1] == '\\0')) return true;"),
                "R1_DEFAULT_ANCHOR_MISSING",
            ),
            (
                "M2_DELETE_ABORT_BRANCH",
                _mutate_fn(clean, "        std::abort();\n", "        return false;\n"),
                "R1_INVALID_NO_ABORT",
            ),
            (
                "M3_DROP_ZERO_DISJUNCT",
                _mutate_fn(clean, " || (v[0] == '0' && v[1] == '\\0')", ""),
                "R1_DEFAULT_ANCHOR_MISSING",
            ),
            (
                "M4_ONE_BRANCH_FALSE",
                _mutate_fn(clean, ONE_ANCHOR, "if (v[0] == '1' && v[1] == '\\0') return false;"),
                "R2_ONE_ANCHOR_MISSING",
            ),
            (
                "M5_DROP_ONE_NUL_CHECK",
                _mutate_fn(clean, ONE_ANCHOR, "if (v[0] == '1') return true;"),
                "R2_ONE_ANCHOR_MISSING",
            ),
            (
                "M6_DROP_STATIC_CACHE",
                _mutate_fn(clean, "static const bool enabled", "const bool enabled"),
                "R3_STATIC_CACHE_MISSING",
            ),
            (
                "M7_BYPASS_GATE_EXPR",
                replace_gate_once(),
                "R4_GATE_EXPR_MISSING",
            ),
            (
                "M8_DROP_ONE_CONV_GATE",
                re.sub(
                    r"if \(seqs8_inline_l2\) \{\s*leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel<<<",
                    "if (false) {\n                leap_q4_conv_norm_gates_seqs8_dparity_nol2_kernel<<<",
                    clean,
                    count=1,
                ),
                "R4_CONV_DPARITY_NOL2_ADJACENT_MISSING",
            ),
            (
                "M9_SECOND_BARE_GETENV",
                self.raw_src + '\nstatic const char* _rogue_inline_l2 = std::getenv("HERD_MUSA_GDN_SEQS8_INLINE_L2");\n',
                "R1_SINGLE_GETENV",
            ),
            (
                "M10_NONMUSA_LEAK",
                clean + "\n" + (extract_function_def(clean, FN_NAME) or "") + "\n",
                "R1_NONMUSA_LEAK",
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
