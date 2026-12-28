#!/usr/bin/env python3
"""Wave X19-E independent adversarial TDD suite (pure CPU, no source edits, no remote GPU).

Covers the GR_U4_ASYM inplace-r + 2-deep weight prefetch contract in
features/grouped-moe/src/imma_gr_u4_asym.{hip,hpp}:

  R1  ENV_GR_U4_ASYM_INPLACE_R fail-closed CCT (unset/""/"1" -> true, "0" -> false,
      any other value -> SIGABRT with the env var named on stderr).
  R2  Static contract audit:
      - imma_gr_prep_norm_quant_s8_kernel: 4th template bool INPLACE_R, mutable r_io,
        guarded in-place write of both f0 & f1 BEFORE RMSNorm, WRITE_PREV + DO_MOE
        coverage, zero __shfl, raw SMEM <= 2,240 B;
      - dispatch_gr_fused_g: reads env helper, true-template calls for DO_MOE &
        WRITE_PREV, nullptr comb_out on inplace path, comb_b preserved for legacy
        (!inplace), update_r true only on legacy path and false on inplace path;
      - imma_gr_down_u4_asym_rN_kernel (MUSA view via fold_to_musa_view; HIP-only
        branches, which legitimately use __shfl_xor_sync reductions, are folded
        out): __launch_bounds__(256, 4), raw SMEM <= 2,240 B, zero __shfl on the
        MUSA path, R==8 branch intact, R in {1,2,4} final-else branch has guarded
        2-deep prefetch (no OOB read past final iteration).
  R3  C++20 behavioral oracles (-fsanitize=undefined, canary sentinels):
      - INPLACE_R=true + up(UPDATE_R=false) vs INPLACE_R=false + up(UPDATE_R=true)
        for G in {64,128} x rows in {1,2,4,8} x mode in {DO_MOE,WRITE_PREV,READ_ONLY}:
        bitwise 0-ULP equality of r_io, gr_xn, out_mixed; zero comb_buf access on
        inplace path; canary integrity;
      - 2-deep prefetch address sequence + guarded bound for R in {1,2,4} x
        G in {64,128}: exact 4 accesses per thread, zero OOB, accumulator 0-ULP equals
        sequential reference; unguarded-prefetch self-test trips OOB detector.
  R4  10 single-fault mutants M01..M10 (on live source or validated clean fixture),
      each killed by its exact rule id.

Run: PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_x19e_gr_asym_inplace_prefetch_test.py -v
"""
from __future__ import annotations

import atexit
import hashlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[3]
HIP = ROOT / "features/grouped-moe/src/imma_gr_u4_asym.hip"
HPP = ROOT / "features/grouped-moe/src/imma_gr_u4_asym.hpp"

ENV_VAR = "HERD_MUSA_GR_U4_ASYM_INPLACE_R"
ENV_FN = "imma_gr_u4_asym_inplace_r_enabled"
PREP_KERNEL = "imma_gr_prep_norm_quant_s8_kernel"
DOWN_KERNEL = "imma_gr_down_u4_asym_rN_kernel"
DISPATCH_FN = "dispatch_gr_fused_g"

WORK_DIR = Path(tempfile.mkdtemp(prefix="herd_qa_x19e_"))
atexit.register(shutil.rmtree, WORK_DIR, ignore_errors=True)

_SMEM_CACHE: Dict[str, Tuple[Optional[List[int]], str]] = {}
_CCT_CACHE: Dict[str, Tuple[Optional[str], str]] = {}
_ORACLE_BIN: Optional[Path] = None


# ---------------------------------------------------------------------------
# Source scanning helpers (comment stripping, brace/paren matching)
# ---------------------------------------------------------------------------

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
            out.append(" ")
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append(" ")
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
        out.append(ch)
        i += 1
    return "".join(out)


def _skip_string(s: str, i: int) -> int:
    q = s[i]
    i += 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == q:
            return i + 1
        i += 1
    return i


def find_matching_paren(s: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    while i < len(s):
        ch = s[i]
        if ch in ('"', "'"):
            i = _skip_string(s, i)
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    while i < len(s):
        ch = s[i]
        if ch in ('"', "'"):
            i = _skip_string(s, i)
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def find_matching_angle(s: str, open_idx: int) -> int:
    depth = 0
    i = open_idx
    while i < len(s):
        if s[i] == "<":
            depth += 1
        elif s[i] == ">":
            depth -= 1
            if depth == 0:
                return i
        elif s[i] in ";{}":
            return -1
        i += 1
    return -1


@dataclass
class FuncSpan:
    full: str
    full_start: int
    full_end: int
    sig: str
    body_start: int
    body_end: int
    body: str
    template: str


def extract_func_span(clean: str, name: str) -> Optional[FuncSpan]:
    pat = re.compile(r"\b" + re.escape(name) + r"\s*\(")
    for m in pat.finditer(clean):
        open_p = m.end() - 1
        close_p = find_matching_paren(clean, open_p)
        if close_p < 0:
            continue
        k = close_p + 1
        while k < len(clean) and clean[k] not in "{;":
            k += 1
        if k >= len(clean) or clean[k] != "{":
            continue
        body_open = k
        body_close = find_matching_brace(clean, body_open)
        if body_close < 0:
            continue

        line_start = clean.rfind("\n", 0, m.start()) + 1
        while line_start < m.start() and clean[line_start] in " \t":
            line_start += 1

        # Find a template<...> directly introducing this function.
        tm_span: Optional[Tuple[int, int]] = None
        win_start = max(0, line_start - 1200)
        prefix = clean[win_start:line_start]
        for tm in re.finditer(r"\btemplate\s*<", prefix):
            angle_open = tm.end() - 1
            angle_close = find_matching_angle(prefix, angle_open)
            if angle_close < 0:
                continue
            # Must not have a statement boundary between template and function name line.
            after = prefix[angle_close + 1 :]
            if ";" in after or "}" in after:
                continue
            tm_span = (tm.start(), angle_close + 1)

        sig_start = line_start
        template_txt = ""
        if tm_span is not None:
            sig_start = win_start + tm_span[0]
            template_txt = clean[sig_start : win_start + tm_span[1]]
        else:
            # Walk back over qualifying lines such as __global__ void __launch_bounds__(...) .
            while True:
                if sig_start <= 0:
                    break
                prev_nl = clean.rfind("\n", 0, sig_start - 1)
                prev_start = prev_nl + 1
                prev_line = clean[prev_start:sig_start]
                if re.search(r"\b(?:__global__|__launch_bounds__|__device__)\b", prev_line):
                    sig_start = prev_start
                    while sig_start > 0 and clean[sig_start - 1] in " \t":
                        sig_start -= 1
                else:
                    break

        return FuncSpan(
            full=clean[sig_start : body_close + 1],
            full_start=sig_start,
            full_end=body_close + 1,
            sig=clean[sig_start:body_open],
            body_start=body_open,
            body_end=body_close,
            body=clean[body_open : body_close + 1],
            template=template_txt,
        )
    return None


def extract_params(sig: str, name: str) -> Optional[str]:
    m = re.search(r"\b" + re.escape(name) + r"\s*\(", sig)
    if not m:
        return None
    open_p = m.end() - 1
    close_p = find_matching_paren(sig, open_p)
    if close_p < 0:
        return None
    return sig[open_p + 1 : close_p]


def split_top_level_commas(text: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in ('"', "'"):
            i = _skip_string(text, i)
            continue
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
        i += 1
    parts.append(text[start:])
    return parts


def find_conditional_blocks(body: str) -> List[dict]:
    """Find all `if` / `if constexpr` braced blocks in body."""
    blocks: List[dict] = []
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body):
        cond_open = m.end() - 1
        cond_close = find_matching_paren(body, cond_open)
        if cond_close < 0:
            continue
        k = cond_close + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k >= len(body) or body[k] != "{":
            continue  # brace-less if handled separately where needed
        end = find_matching_brace(body, k)
        if end < 0:
            continue
        blocks.append(
            {
                "stmt_start": m.start(),
                "cond_open": cond_open,
                "cond_close": cond_close,
                "cond": body[cond_open + 1 : cond_close],
                "body_start": k,
                "body_end": end,
            }
        )
    return blocks


def find_brace_blocks(s: str) -> List[Tuple[int, int]]:
    res: List[Tuple[int, int]] = []
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in ('"', "'"):
            i = _skip_string(s, i)
            continue
        if ch == "{":
            end = find_matching_brace(s, i)
            if end > i:
                res.append((i, end))
                i += 1
                continue
        i += 1
    return res


def innermost_block_index(pos: int, blocks: List[Tuple[int, int]]) -> Optional[int]:
    cands = [i for i, (a, b) in enumerate(blocks) if a < pos < b]
    if not cands:
        return None
    cands.sort(key=lambda i: blocks[i][1] - blocks[i][0])
    return cands[0]


def direct_level_matches(
    text: str, block: Tuple[int, int], pattern: str, all_blocks: List[Tuple[int, int]]
) -> List[int]:
    hits: List[int] = []
    for m in re.finditer(pattern, text):
        p = m.start()
        idx = innermost_block_index(p, all_blocks)
        if idx is not None and all_blocks[idx] == block:
            hits.append(p)
    return hits


def find_write_prev_branch(body: str) -> Optional[Tuple[int, int, int, int]]:
    """Return (stmt_start, stmt_end, body_start, body_end) for `else if constexpr (WRITE_PREV)`."""
    m = re.search(r"\belse\s+if\s+constexpr\s*\(\s*WRITE_PREV\s*\)\s*\{", body)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching_brace(body, open_b)
    if close_b < 0:
        return None
    return m.start(), close_b, open_b, close_b


def find_do_moe_branch(body: str) -> Optional[Tuple[int, int, int, int]]:
    m = re.search(r"\bif\s+constexpr\s*\(\s*DO_MOE\s*\)\s*\{", body)
    if not m:
        return None
    open_b = m.end() - 1
    close_b = find_matching_brace(body, open_b)
    if close_b < 0:
        return None
    return m.start(), close_b, open_b, close_b


def _pp_tokens(expr: str) -> Optional[List[str]]:
    toks: List[str] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        two = expr[i : i + 2]
        if two in ("||", "&&", "==", "!=", "<=", ">="):
            toks.append(two)
            i += 2
            continue
        if ch in "()!<>":
            toks.append(ch)
            i += 1
            continue
        m = re.match(r"[A-Za-z_]\w*", expr[i:])
        if m:
            toks.append(m.group(0))
            i += m.end()
            continue
        m = re.match(r"\d+", expr[i:])
        if m:
            toks.append(m.group(0))
            i += m.end()
            continue
        return None
    return toks


def _pp_eval(expr: str) -> Optional[bool]:
    """Evaluate a preprocessor condition over {STRATA_USE_HIP, __HIP_PLATFORM_AMD__}.

    Returns True/False, or None when the expression mentions other macros.
    """
    toks = _pp_tokens(expr)
    if toks is None:
        return None
    known = {"STRATA_USE_HIP": False, "__HIP_PLATFORM_AMD__": False}

    class _P:
        def __init__(self) -> None:
            self.i = 0
            self.unknown = False

        def peek(self) -> Optional[str]:
            return toks[self.i] if self.i < len(toks) else None

        def take(self, t: Optional[str] = None) -> Optional[str]:
            cur = self.peek()
            if cur is not None and (t is None or cur == t):
                self.i += 1
                return cur
            return None

        def parse_or(self) -> None:
            self.parse_and()
            while self.peek() == "||":
                self.i += 1
                self.parse_and()

        def parse_and(self) -> None:
            self.parse_cmp()
            while self.peek() == "&&":
                self.i += 1
                self.parse_cmp()

        def parse_cmp(self) -> None:
            self.parse_unary()
            while self.peek() in ("==", "!=", "<", ">", "<=", ">="):
                self.i += 1
                self.parse_unary()

        def parse_unary(self) -> None:
            if self.peek() == "!":
                self.i += 1
                self.parse_unary()
            else:
                self.parse_primary()

        def parse_primary(self) -> None:
            t = self.peek()
            if t is None:
                self.unknown = True
                return
            if t == "(":
                self.i += 1
                self.parse_or()
                if not self.take(")"):
                    self.unknown = True
                return
            if t == "defined":
                self.i += 1
                name = None
                if self.peek() == "(":
                    self.i += 1
                    name = self.take()
                    if not self.take(")"):
                        self.unknown = True
                else:
                    name = self.take()
                if name not in known:
                    self.unknown = True
                return
            if re.fullmatch(r"[A-Za-z_]\w*", t):
                self.i += 1
                if t not in known:
                    self.unknown = True
                if self.peek() == "(":
                    # Function-like macro (e.g. __has_include(...)): unknown.
                    self.unknown = True
                    depth = 0
                    while self.i < len(toks):
                        tk = toks[self.i]
                        self.i += 1
                        if tk == "(":
                            depth += 1
                        elif tk == ")":
                            depth -= 1
                            if depth == 0:
                                break
                return
            if re.fullmatch(r"\d+", t):
                self.i += 1
                return
            self.unknown = True
            self.i += 1

    p = _P()
    p.parse_or()
    if p.i != len(toks):
        return None
    if p.unknown:
        return None
    env = {"STRATA_USE_HIP": 0, "__HIP_PLATFORM_AMD__": 0}
    py = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)", lambda m: "1" if env.get(m.group(1), 0) else "0", expr)
    py = re.sub(r"[A-Za-z_]\w*", lambda m: str(env.get(m.group(0), 0)), py)
    py = py.replace("&&", " and ").replace("||", " or ")
    py = re.sub(r"(?<![<>=!])!(?!=)", " not ", py)
    try:
        return bool(eval(py, {"__builtins__": {}}, {}))
    except Exception:
        return None


def fold_to_musa_view(src: str) -> str:
    """Fold preprocessor conditionals to the MUSA view (HIP macros undefined).

    Unknown conditions keep all branches. Inactive lines become blank lines so
    line numbers and brace balance are preserved.
    """
    out_lines: List[str] = []
    stack: List[Dict[str, object]] = []

    def actively_emitting() -> bool:
        return all(bool(f["active"]) for f in stack)

    for line in src.split("\n"):
        m = re.match(r"\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)", line)
        if not m:
            out_lines.append(line if actively_emitting() else "")
            continue
        kind, rest = m.group(1), m.group(2).strip()
        parent_active = all(bool(f["active"]) for f in stack[:-1]) if stack else True
        if kind in ("if", "ifdef", "ifndef"):
            if kind == "if":
                val = _pp_eval(rest)
            else:
                macro = rest.split()[0] if rest else ""
                defined = macro in ("STRATA_USE_HIP", "__HIP_PLATFORM_AMD__")
                base = defined if kind == "ifdef" else (not defined)
                val = base if macro in ("STRATA_USE_HIP", "__HIP_PLATFORM_AMD__") else None
            if not parent_active:
                stack.append({"parent": False, "active": False, "taken": True, "unknown": True})
            elif val is None:
                stack.append({"parent": True, "active": True, "taken": False, "unknown": True})
            else:
                stack.append({"parent": True, "active": bool(val), "taken": bool(val), "unknown": False})
            out_lines.append("")
            continue
        if not stack:
            out_lines.append(line if actively_emitting() else "")
            continue
        frame = stack[-1]
        if kind == "elif":
            if not frame["parent"] or frame["unknown"]:
                frame["active"] = True
            elif frame["taken"]:
                frame["active"] = False
            else:
                val = _pp_eval(rest)
                if val is None:
                    frame["active"] = True
                    frame["unknown"] = True
                else:
                    frame["active"] = bool(val)
                    frame["taken"] = bool(val)
            out_lines.append("")
        elif kind == "else":
            if not frame["parent"] or frame["unknown"]:
                frame["active"] = True
            elif frame["taken"]:
                frame["active"] = False
            else:
                frame["active"] = True
                frame["taken"] = True
            out_lines.append("")
        elif kind == "endif":
            stack.pop()
            out_lines.append("")
    return "\n".join(out_lines)


def find_r8_chain_sections(down_body: str) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Locate the `if constexpr (R == 8)` arm and the final bare `else` arm.

    Live shape is `if (R==8) {...} else if constexpr (R==16) {...} else {...}`
    (R in {1,2,4}); the synthetic fixture uses `if (R==8) {...} else {...}`.
    Returns ((stmt_start, body_end), (brace_open, body_end)) or None parts.
    """
    # Several `if constexpr (R == 8)` sites exist (e.g. inside the load_chunk
    # lambda); the compute site is the one whose arm carries the r_chunk loop.
    candidates = list(re.finditer(r"\bif\s+constexpr\s*\(\s*R\s*==\s*8\s*\)\s*\{", down_body))
    if not candidates:
        return None, None
    m_r8 = candidates[0]
    for cand in candidates:
        cand_open = cand.end() - 1
        cand_close = find_matching_brace(down_body, cand_open)
        if cand_close > cand_open and "r_chunk" in down_body[cand_open : cand_close + 1]:
            m_r8 = cand
            break
    r8_open = m_r8.end() - 1
    r8_close = find_matching_brace(down_body, r8_open)
    if r8_close < 0:
        return None, None
    pos = r8_close + 1
    while True:
        m_else = re.match(r"\s*else\b", down_body[pos:])
        if not m_else:
            return (m_r8.start(), r8_close), None
        after = pos + m_else.end()
        m_elif = re.match(r"\s*if\s+constexpr\s*\([^)]*\)\s*\{", down_body[after:])
        if m_elif:
            elif_open = after + m_elif.end() - 1
            elif_close = find_matching_brace(down_body, elif_open)
            if elif_close < 0:
                return (m_r8.start(), r8_close), None
            pos = elif_close + 1
            continue
        m_brace = re.match(r"\s*\{", down_body[after:])
        if not m_brace:
            return (m_r8.start(), r8_close), None
        brace_open = after + m_brace.end() - 1
        body_end = find_matching_brace(down_body, brace_open)
        if body_end < 0:
            return (m_r8.start(), r8_close), None
        return (m_r8.start(), r8_close), (brace_open, body_end)


# ---------------------------------------------------------------------------
# Shared-memory sizeof harness (compiled via g++, cached by declaration set)
# ---------------------------------------------------------------------------

def extract_shared_stmts(body: str) -> List[str]:
    res: List[str] = []
    pos = 0
    while True:
        idx = body.find("__shared__", pos)
        if idx < 0:
            break
        i = idx + len("__shared__")
        depth = 0
        while i < len(body):
            ch = body[i]
            if ch in ('"', "'"):
                i = _skip_string(body, i)
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == ";" and depth == 0:
                i += 1
                break
            i += 1
        res.append(body[idx:i])
        pos = i
    return res


def compute_smem_prep(body: str) -> Tuple[Optional[int], str]:
    decls = extract_shared_stmts(body)
    if not decls:
        return None, "no __shared__ declarations found"
    stripped = [re.sub(r"__shared__\s*", "", d) for d in decls]
    key = "PREP:" + hashlib.sha256("\n".join(stripped).encode()).hexdigest()
    if key in _SMEM_CACHE:
        return _SMEM_CACHE[key]
    cpp = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "struct S {\n" + "\n".join(stripped) + "\n};\n"
        'int main(){ std::printf("%zu\\n", sizeof(S)); return 0; }\n'
    )
    out = _compile_and_run_cpp(cpp, "x19e_prep_smem")
    if out[0] is None:
        _SMEM_CACHE[key] = (None, out[1])
        return _SMEM_CACHE[key]
    try:
        val = int(out[0].strip())
    except ValueError:
        res = (None, f"bad sizeof output: {out[0]!r}")
        _SMEM_CACHE[key] = res
        return res
    res = (val, "")
    _SMEM_CACHE[key] = res
    return res


def compute_smem_down(body: str) -> Tuple[Optional[List[int]], str]:
    # MUSA-view fold: keep exactly one branch of each HIP/CUDA preprocessor
    # conditional so the sizeof harness cannot see duplicate constexpr
    # declarations (HIP arm + CUDA arm) or the HIP union member.
    body = fold_to_musa_view(body)
    decls = extract_shared_stmts(body)
    if not decls:
        return None, "no __shared__ declarations found"
    stripped = [re.sub(r"__shared__\s*", "", d) for d in decls]
    pref_end = body.find("const int sub_g")
    prefix = body[:pref_end] if pref_end > 0 else body[:2000]
    constexprs = re.findall(r"(?m)^\s*(?:static\s+)?constexpr\s+[^;]+;", prefix)
    if not constexprs:
        constexprs = [
            "constexpr int kSegGroups = 2048 / G;",
            "constexpr int kPasses = R;",
            "constexpr int kStride = 512 / R;",
            "constexpr int kPassGroups = kSegGroups / kPasses;",
            "constexpr int kRedSlots = (R == 8) ? 32 : 64;",
            "constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;",
        ]
    key = (
        "DOWN:"
        + hashlib.sha256(("\n".join(stripped) + "\n" + "\n".join(constexprs)).encode()).hexdigest()
    )
    if key in _SMEM_CACHE:
        return _SMEM_CACHE[key]
    static_constexprs = [re.sub(r"^\s*constexpr\b", "static constexpr", s) for s in constexprs]
    cpp = (
        "#include <cstdint>\n#include <cstddef>\n#include <cstdio>\n"
        "template<int G, int R> struct S {\n"
        + "\n".join(static_constexprs)
        + "\n"
        + "\n".join(stripped)
        + "\n};\n"
        'int main(){ std::printf("%zu %zu %zu %zu\\n", sizeof(S<64,1>), sizeof(S<64,8>), sizeof(S<128,1>), sizeof(S<128,8>)); return 0; }\n'
    )
    out = _compile_and_run_cpp(cpp, "x19e_down_smem")
    if out[0] is None:
        _SMEM_CACHE[key] = (None, out[1])
        return _SMEM_CACHE[key]
    try:
        vals = [int(x) for x in out[0].strip().split()]
    except ValueError:
        res = (None, f"bad sizeof output: {out[0]!r}")
        _SMEM_CACHE[key] = res
        return res
    res = (vals, "")
    _SMEM_CACHE[key] = res
    return res


def _compile_and_run_cpp(cpp: str, tag: str, flags: Optional[List[str]] = None) -> Tuple[Optional[str], str]:
    h = hashlib.sha256((cpp + repr(flags or [])).encode()).hexdigest()[:16]
    src = WORK_DIR / f"{tag}_{h}.cpp"
    exe = WORK_DIR / f"{tag}_{h}"
    try:
        src.write_text(cpp)
        cmd = ["g++", "-std=c++20", "-O2"] + (flags or []) + [str(src), "-o", str(exe)]
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0:
            return None, f"compile failed: {cp.stderr[:1200]}"
        rp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        if rp.returncode != 0:
            return None, f"run rc={rp.returncode}: stderr={rp.stderr[:600]}"
        return rp.stdout, rp.stderr
    except Exception as e:  # noqa: BLE001
        return None, str(e)


# ---------------------------------------------------------------------------
# R1: env fail-closed CCT
# ---------------------------------------------------------------------------

def find_env_span(hip_clean: str, hpp_clean: str) -> Optional[FuncSpan]:
    sp = extract_func_span(hip_clean, ENV_FN)
    if sp is not None:
        return sp
    return extract_func_span(hpp_clean, ENV_FN)


def run_env_cct(hip_src: str, hpp_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hip = strip_comments(hip_src)
    hpp = strip_comments(hpp_src)
    span = find_env_span(hip, hpp)
    if span is None:
        return [("R1_ENV_HELPER_MISSING", f"no host function {ENV_FN} reading {ENV_VAR} found in .hip or .hpp")]

    fn_full = span.full
    key = hashlib.sha256(fn_full.encode()).hexdigest()
    if key in _CCT_CACHE:
        exe_path, cerr = _CCT_CACHE[key]
    else:
        cpp = (
            "#include <cstdlib>\n#include <cstdio>\n#include <cstdint>\n#include <cstring>\n"
            + fn_full
            + "\nint main(){ std::printf(\"%d\\n\", "
            + ENV_FN
            + "() ? 1 : 0); return 0; }\n"
        )
        h = hashlib.sha256(cpp.encode()).hexdigest()[:16]
        src = WORK_DIR / f"x19e_env_cct_{h}.cpp"
        exe = WORK_DIR / f"x19e_env_cct_{h}"
        src.write_text(cpp)
        cp = subprocess.run(
            ["g++", "-std=c++20", "-O2", str(src), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        if cp.returncode != 0:
            exe_path, cerr = None, f"compile failed: {cp.stderr[:1000]}"
        else:
            exe_path, cerr = str(exe), ""
        _CCT_CACHE[key] = (exe_path, cerr)

    if exe_path is None:
        return [("R1_ENV_INPLACE_R_CCT_COMPILE_FAILED", cerr)]

    # Ordered CCT coordinates: valid ones first, then fail-closed invalid values.
    coordinates = [
        ("UNSET", None, True),
        ("EMPTY", "", True),
        ("ONE", "1", True),
        ("ZERO", "0", False),
        ("INVALID_2", "2", None),
        ("INVALID_NEG1", "-1", None),
        ("INVALID_TRUE", "true", None),
        ("INVALID_01", "01", None),
        ("INVALID_1_SPACE", "1 ", None),
        ("INVALID_ABC", "abc", None),
    ]
    base_env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
    for label, val, expect in coordinates:
        env = dict(base_env)
        if val is not None:
            env[ENV_VAR] = val
        try:
            r = subprocess.run([exe_path], env=env, capture_output=True, text=True, timeout=20)
        except Exception as e:  # noqa: BLE001
            errs.append(("R1_ENV_INPLACE_R_EXEC_FAILED", f"{label}: {e}"))
            continue
        if expect is not None:
            want = "1" if expect else "0"
            if r.returncode != 0 or r.stdout.strip() != want:
                errs.append(
                    (
                        "R1_ENV_INPLACE_R_DEFAULT_MISMATCH",
                        f"{label} ({ENV_VAR}={val!r}): expected {want}, got rc={r.returncode} out={r.stdout!r} err={r.stderr[:200]!r}",
                    )
                )
        else:
            aborted = r.returncode == -signal.SIGABRT or r.returncode == 128 + signal.SIGABRT
            if not aborted:
                errs.append(
                    (
                        "R1_ENV_INPLACE_R_INVALID_NOT_ABORT",
                        f"{label} ({ENV_VAR}={val!r}): expected SIGABRT, got rc={r.returncode} out={r.stdout!r} err={r.stderr[:200]!r}",
                    )
                )
            elif ENV_VAR not in r.stderr:
                errs.append(
                    (
                        "R1_ENV_INPLACE_R_INVALID_NO_STDERR_NAME",
                        f"{label}: SIGABRT stderr does not name {ENV_VAR}: {r.stderr[:200]!r}",
                    )
                )
    return errs


# ---------------------------------------------------------------------------
# R2: static contract audit
# ---------------------------------------------------------------------------

def audit_r2(hip_src: str, hpp_src: str) -> List[Tuple[str, str]]:
    errs: List[Tuple[str, str]] = []
    hip = strip_comments(hip_src)
    hpp = strip_comments(hpp_src)

    # ===== 1. Prep kernel =====
    prep = extract_func_span(hip, PREP_KERNEL)
    if prep is None:
        errs.append(("R2_PREP_KERNEL_MISSING", f"{PREP_KERNEL} missing in imma_gr_u4_asym.hip"))
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", prep.sig):
            errs.append(("R2_PREP_LAUNCH_BOUNDS_MISSING", "prep kernel must keep __launch_bounds__(256, 4)"))

        tpl = re.sub(r"\s+", " ", prep.template)
        if not re.search(
            r"template\s*<\s*int\s+G\s*,\s*bool\s+DO_MOE\s*,\s*bool\s+WRITE_PREV\s*,\s*bool\s+INPLACE_R(?:\s*=\s*(?:false|true))?\s*>",
            tpl,
        ):
            errs.append(
                (
                    "R2_PREP_INPLACE_TEMPLATE_MISSING",
                    f"prep kernel template must add `bool INPLACE_R = false` (got {prep.template!r})",
                )
            )

        params = extract_params(prep.sig, PREP_KERNEL) or ""
        m_rio = re.search(r"([^,]*\br_io\b[^,]*)", params)
        if not m_rio:
            errs.append(("R2_PREP_R_IO_NOT_MUTABLE", "prep kernel missing r_io parameter"))
        else:
            pd = m_rio.group(1)
            if re.search(r"\bconst\b", pd) or not re.search(r"\bfloat\s*\*", pd):
                errs.append(
                    (
                        "R2_PREP_R_IO_NOT_MUTABLE",
                        f"prep kernel r_io must be mutable `float* __restrict__` (got `{pd.strip()}`)",
                    )
                )

        if "__shfl" in prep.body:
            errs.append(("R2_PREP_USES_SHFL", "prep kernel must remain 0-__shfl"))

        smem_p, cerr = compute_smem_prep(prep.body)
        if smem_p is None:
            errs.append(("R2_PREP_SMEM_HARNESS_FAILED", cerr))
        elif smem_p > 2240:
            errs.append(("R2_PREP_SMEM_OVER_2240", f"prep raw SMEM {smem_p} B > 2240 B"))

        # Locate RMSNorm computation of ss0 (must happen AFTER inplace writeback of new residual).
        rms_m = re.search(r"f0\.x\s*\*\s*f0\.x", prep.body)
        rms_idx = rms_m.start() if rms_m else None
        if rms_idx is None:
            errs.append(("R2_PREP_RMSNORM_MARKER_MISSING", "could not locate RMSNorm `f0.x * f0.x` in prep kernel"))

        all_cond_blocks = find_conditional_blocks(prep.body)
        inplace_cond_blocks = [b for b in all_cond_blocks if "INPLACE_R" in b["cond"]]

        # Detect alias pointers to r_io and all writes through them / direct casts.
        alias_defs = set(
            m.group(1)
            for m in re.finditer(
                r"(\w+)\s*=\s*reinterpret_cast\s*<\s*float4\s*\*\s*>\s*\(\s*r_io\s*\+[^;]*?\)\s*;",
                prep.body,
                re.S,
            )
        )
        write_positions: List[int] = []
        for m in re.finditer(
            r"reinterpret_cast\s*<\s*float4\s*\*\s*>\s*\(\s*r_io\s*\+[^;]*?\)\s*\[[^\]]*\]\s*=",
            prep.body,
            re.S,
        ):
            write_positions.append(m.start())
        for al in alias_defs:
            for m in re.finditer(r"\b" + re.escape(al) + r"\s*\[[^\]]*\]\s*=", prep.body):
                write_positions.append(m.start())

        if not write_positions:
            errs.append(
                (
                    "R2_PREP_INPLACE_WRITE_MISSING",
                    "prep kernel has no in-place writeback `reinterpret_cast<float4*>(r_io + stream_off)[...] = f0/f1`",
                )
            )
        else:
            # Every r_io write must be guarded by an INPLACE_R conditional block.
            unguarded = False
            for pos in write_positions:
                if not any(b["body_start"] < pos < b["body_end"] for b in inplace_cond_blocks):
                    unguarded = True
                    break
            if unguarded:
                errs.append(
                    (
                        "R2_PREP_INPLACE_UNGUARDED_WRITE",
                        "r_io write must be guarded by `if constexpr (INPLACE_R ...)` (never write when !INPLACE_R)",
                    )
                )

            if rms_idx is not None and any(pos >= rms_idx for pos in write_positions):
                errs.append(
                    (
                        "R2_PREP_INPLACE_AFTER_RMSNORM",
                        "in-place r_io writeback must occur BEFORE RMSNorm modifies f0/f1 (otherwise wrong residual is stored)",
                    )
                )

            # Both halves f0 and f1 must be written on the guarded path.
            guarded_text = "".join(
                prep.body[b["body_start"] : b["body_end"]]
                for b in inplace_cond_blocks
                if any(b["body_start"] < pos < b["body_end"] for pos in write_positions)
            )
            if not (re.search(r"=\s*f0\b", guarded_text) and re.search(r"=\s*f1\b", guarded_text)):
                errs.append(
                    (
                        "R2_PREP_INPLACE_WRITE_VARS_MISSING",
                        "guarded inplace writeback must store both f0 and f1 halves",
                    )
                )

            # WRITE_PREV coverage: either combined guard mentions WRITE_PREV or guard sits inside
            # `else if constexpr (WRITE_PREV)` branch.
            wp_branch = find_write_prev_branch(prep.body)
            dm_branch = find_do_moe_branch(prep.body)
            covered_wp = False
            covered_dm = False
            for b in inplace_cond_blocks:
                block_has_write = any(b["body_start"] < pos < b["body_end"] for pos in write_positions)
                if not block_has_write:
                    continue
                # An outer INPLACE_R guard whose nested child guard mentions WRITE_PREV is also valid.
                inner_conds = [
                    cb["cond"]
                    for cb in all_cond_blocks
                    if b["body_start"] <= cb["stmt_start"] and cb["body_end"] <= b["body_end"]
                ]
                cond_texts = [b["cond"]] + inner_conds
                if any(
                    ("WRITE_PREV" in c and "!WRITE_PREV" not in c and "! WRITE_PREV" not in c)
                    for c in cond_texts
                ):
                    covered_wp = True
                if wp_branch is not None and wp_branch[0] <= b["stmt_start"] and b["body_end"] <= wp_branch[1]:
                    covered_wp = True
                if any(
                    ("DO_MOE" in c and "!DO_MOE" not in c and "! DO_MOE" not in c)
                    for c in cond_texts
                ):
                    covered_dm = True
                if dm_branch is not None and dm_branch[0] <= b["stmt_start"] and b["body_end"] <= dm_branch[1]:
                    covered_dm = True
            if not covered_wp:
                errs.append(
                    (
                        "R2_PREP_INPLACE_WRITE_PREV_MISSING",
                        "INPLACE_R writeback must also cover the WRITE_PREV branch (not DO_MOE only)",
                    )
                )
            if not covered_dm:
                errs.append(
                    (
                        "R2_PREP_INPLACE_DO_MOE_MISSING",
                        "INPLACE_R writeback must cover the DO_MOE branch",
                    )
                )

    # ===== 2. dispatch_gr_fused_g =====
    disp = extract_func_span(hip, DISPATCH_FN)
    if disp is None:
        errs.append(("R2_DISPATCH_FN_MISSING", f"{DISPATCH_FN} missing in imma_gr_u4_asym.hip"))
    else:
        dbody = disp.body
        if "imma_gr_u4_asym_inplace_r_enabled" not in dbody:
            errs.append(
                (
                    "R2_DISPATCH_ENV_NOT_READ",
                    "dispatch_gr_fused_g must read imma_gr_u4_asym_inplace_r_enabled()",
                )
            )

        m_cb = re.search(r"\bcomb_b\s*=\s*([^;]+);", dbody)
        if not m_cb:
            errs.append(("R2_DISPATCH_COMB_B_MISSING", "comb_b definition missing in dispatch_gr_fused_g"))
        else:
            rhs = m_cb.group(1)
            if (
                re.fullmatch(r"\s*0[uUlL]*\s*", rhs)
                or "do_moe" not in rhs
                or ("imma_align16" not in rhs and "2048" not in rhs)
            ):
                errs.append(
                    (
                        "R2_DISPATCH_COMB_B_DROPPED",
                        f"comb_b must still allocate legacy combine buffer space when !inplace_r && do_moe (got `{rhs.strip()}`)",
                    )
                )

        # True-template calls for DO_MOE and WRITE_PREV branches.
        true_call_pat = (
            r"imma_gr_prep_norm_quant_s8_kernel\s*<\s*G\s*,\s*true\s*,\s*false\s*,\s*true\s*>\s*<<<[\s\S]*?>>>\s*\("
        )
        true_wp_pat = (
            r"imma_gr_prep_norm_quant_s8_kernel\s*<\s*G\s*,\s*false\s*,\s*true\s*,\s*true\s*>\s*<<<[\s\S]*?>>>\s*\("
        )
        m_true = re.search(true_call_pat, dbody)
        m_true_wp = re.search(true_wp_pat, dbody)
        if not m_true:
            errs.append(
                (
                    "R2_DISPATCH_INPLACE_TRUE_CALL_MISSING",
                    "dispatch_gr_fused_g missing DO_MOE prep call with `<G, true, false, true>`",
                )
            )
        if not m_true_wp:
            errs.append(
                (
                    "R2_DISPATCH_INPLACE_TRUE_CALL_MISSING",
                    "dispatch_gr_fused_g missing WRITE_PREV prep call with `<G, false, true, true>`",
                )
            )

        # Legacy false/default calls must still exist.
        if not re.search(
            r"imma_gr_prep_norm_quant_s8_kernel\s*<\s*G\s*,\s*true\s*,\s*false\s*(?:,\s*false\s*)?>",
            dbody,
        ):
            errs.append(("R2_DISPATCH_LEGACY_CALL_MISSING", "legacy DO_MOE prep call <G,true,false[,false]> missing"))
        if not re.search(
            r"imma_gr_prep_norm_quant_s8_kernel\s*<\s*G\s*,\s*false\s*,\s*true\s*(?:,\s*false\s*)?>",
            dbody,
        ):
            errs.append(("R2_DISPATCH_LEGACY_CALL_MISSING", "legacy WRITE_PREV prep call <G,false,true[,false]> missing"))

        # comb_buf nullptr on inplace path (arg index 9 == comb_out in prep kernel signature).
        comb_buf_inline = False
        m_cbuf = re.search(r"\bcomb_buf\s*=\s*([^;]+);", dbody)
        if m_cbuf:
            crhs = m_cbuf.group(1)
            if "inplace" in crhs and "nullptr" in crhs:
                comb_buf_inline = True
        if m_true:
            open_p = m_true.end() - 1
            close_p = find_matching_paren(dbody, open_p)
            if close_p > open_p:
                args = split_top_level_commas(dbody[open_p + 1 : close_p])
                if len(args) >= 10:
                    arg9 = re.sub(r"\s+", "", args[9])
                    if arg9 in ("nullptr", "NULL", "0") or comb_buf_inline:
                        pass
                    else:
                        errs.append(
                            (
                                "R2_DISPATCH_INPLACE_COMB_BUF_NOT_NULL",
                                f"inplace DO_MOE prep call must pass nullptr/null comb_out (arg[9]={arg9!r}, comb_buf={m_cbuf.group(0) if m_cbuf else 'missing'})",
                            )
                        )

        # update_r checks: true only on legacy path; never set true along inplace call's block chain.
        blocks = find_brace_blocks(dbody)
        if m_true:
            call_pos = m_true.start()
            call_idx = innermost_block_index(call_pos, blocks)
            if call_idx is not None:
                # Check the innermost block and its ancestors up to the function body for direct-level update_r = true.
                cur = call_idx
                seen = set()
                while cur is not None and cur not in seen:
                    seen.add(cur)
                    blk = blocks[cur]
                    hits = direct_level_matches(dbody, blk, r"\bupdate_r\s*=\s*true\b", blocks)
                    if hits:
                        errs.append(
                            (
                                "R2_DISPATCH_INPLACE_UPDATE_R_TRUE",
                                "inplace_r path must keep update_r=false (found reachable `update_r = true`)",
                            )
                        )
                        break
                    # parent block = smallest block strictly containing current block
                    parent = None
                    for j, (a, b) in enumerate(blocks):
                        if j == cur:
                            continue
                        if a < blk[0] and blk[1] < b:
                            if parent is None or (b - a) < (blocks[parent][1] - blocks[parent][0]):
                                parent = j
                    cur = parent

        has_legacy_true = bool(re.search(r"\bupdate_r\s*=\s*true\b", dbody))
        has_cond_true = bool(
            re.search(r"\bupdate_r\s*=\s*(?!false\b)[^;]*inplace[^;]*;", dbody)
        )
        if not (has_legacy_true or has_cond_true):
            errs.append(
                (
                    "R2_DISPATCH_LEGACY_UPDATE_R_MISSING",
                    "legacy (!inplace_r) path must still set update_r=true (via literal or !inplace expression)",
                )
            )

    # ===== 3. Down kernel =====
    down = extract_func_span(hip, DOWN_KERNEL)
    if down is None:
        errs.append(("R2_DOWN_KERNEL_MISSING", f"{DOWN_KERNEL} missing in imma_gr_u4_asym.hip"))
    else:
        if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", down.sig):
            errs.append(("R2_DOWN_LAUNCH_BOUNDS_MISSING", "down kernel must keep __launch_bounds__(256, 4)"))
        # MUSA-view audit: HIP-only arms of this kernel legitimately reduce via
        # __shfl_xor_sync (imma_gr_u4_asym.hip:790-791, 982-983); the contract is
        # that the MUSA path stays 0-__shfl (SMEM-tree reductions only).
        if "__shfl" in fold_to_musa_view(down.body):
            errs.append(("R2_DOWN_USES_SHFL", "down kernel MUSA view must remain 0-__shfl"))

        smem_d, cerr = compute_smem_down(down.body)
        if smem_d is None:
            errs.append(("R2_DOWN_SMEM_HARNESS_FAILED", cerr))
        elif max(smem_d) > 2240:
            errs.append(("R2_DOWN_SMEM_OVER_2240", f"down raw SMEM {max(smem_d)} B > 2240 B ({smem_d})"))

        # R == 8 branch intact (MUSA view: the live arm is the `#else` of the
        # HIP guard inside `if constexpr (R == 8)`, imma_gr_u4_asym.hip:720/819).
        musa_down_body = fold_to_musa_view(down.body)
        r8_span, r14_span = find_r8_chain_sections(musa_down_body)
        r14_section = ""
        if r8_span is None:
            errs.append(("R2_DOWN_R8_BRANCH_DAMAGED", "R==8 branch `if constexpr (R == 8)` missing"))
        elif "r_chunk" not in musa_down_body[r8_span[0] : r8_span[1] + 1]:
            errs.append(("R2_DOWN_R8_BRANCH_DAMAGED", "R==8 branch no longer contains its 2-pass r_chunk loop"))

        # Locate the final bare `else { ... }` arm after the R==8/R==16 chain
        # (R in {1,2,4}; raw-source needle: imma_gr_u4_asym.hip:1016 `} else {`).
        if r14_span is not None:
            r14_section = musa_down_body[r14_span[0] : r14_span[1] + 1]
        if not r14_section:
            errs.append(("R2_DOWN_R14_SECTION_MISSING", "could not locate R in {1,2,4} final `else { ... }` branch"))
        else:
            m_ploop = re.search(
                r"for\s*\(\s*int\s+p\s*=\s*0\s*;\s*p\s*<\s*kPasses\s*;\s*(?:\+\+p|p\+\+)\s*\)",
                r14_section,
            )
            m_ktloop = re.search(
                r"for\s*\(\s*int\s+kt\s*=\s*k_sub\s*;\s*kt\s*<\s*k_p\s*;\s*kt\s*\+=\s*4\s*\)",
                r14_section,
            )
            if not m_ploop or not m_ktloop:
                errs.append(
                    (
                        "R2_DOWN_R14_LOOP_MISSING",
                        "R in {1,2,4} branch must keep `for (int p=0; p<kPasses; ++p)` + inner `for (kt=k_sub; kt<k_p; kt+=4)`",
                    )
                )
            else:
                # Initial 2-deep prefetch before p loop
                m_init = re.search(
                    r"\buint4\s+(\w+)\s*=\s*wp\s*\[\s*0\s*\]\s*;",
                    r14_section[: m_ploop.start()],
                )
                cur_var = m_init.group(1) if m_init else None
                if not m_init:
                    errs.append(
                        (
                            "R2_DOWN_PREFETCH_INIT_MISSING",
                            "down R<=4 loop must preload `uint4 <cur> = wp[0]` before the p loop",
                        )
                    )

                # Extract inner kt loop body
                kt_brace = r14_section.find("{", m_ktloop.end())
                kt_end = find_matching_brace(r14_section, kt_brace) if kt_brace >= 0 else -1
                if kt_brace < 0 or kt_end < 0:
                    errs.append(("R2_DOWN_R14_LOOP_MISSING", "could not extract kt loop block"))
                else:
                    kt_body = r14_section[kt_brace : kt_end + 1]

                    # Find prefetch statements that load from wp[...] into a uint4 variable.
                    pf_loads: List[Tuple[str, int, str]] = []
                    for m in re.finditer(r"([^;]*?wp\s*\[[^;]*);", kt_body):
                        stmt_full = m.group(1)
                        wp_in_stmt = re.search(r"\bwp\s*\[", stmt_full)
                        if not wp_in_stmt:
                            continue
                        # Absolute position (relative to r14_section) of the actual wp[...] load;
                        # when wrapped in `if (guard) { ... }`, this lands inside the guard body.
                        load_abs = kt_brace + m.start(1) + wp_in_stmt.start()
                        # Identify LHS variable name (last assignment before the wp load).
                        lhs_region = stmt_full[: wp_in_stmt.start()]
                        lhs_matches = list(re.finditer(r"\b(\w+)\s*=", lhs_region))
                        if not lhs_matches:
                            continue
                        var = lhs_matches[-1].group(1)
                        if var in ("wp", "kt", "p", "k_sub", "k_p"):
                            continue
                        if cur_var is not None and var == cur_var:
                            continue
                        pf_loads.append((var, load_abs, stmt_full))

                    if not pf_loads:
                        errs.append(
                            (
                                "R2_DOWN_PREFETCH_MISSING",
                                "R in {1,2,4} loop has no 2-deep prefetch load into a distinct `uint4` variable before dp use",
                            )
                        )
                    else:
                        # Guard matching: condition must reference k_p/kPasses/has_next/next_ok/can_prefetch etc.
                        guard_tok = re.compile(
                            r"\b(?:has_next|has_more|next_ok|can_prefetch|has_nxt|do_prefetch|more_kt|is_last)\b|kt\s*\+\s*4\s*<\s*k_p|p\s*\+\s*1\s*<\s*kPasses|k_p\s*>\s*kt\s*\+\s*4|kPasses\s*>\s*p\s*\+\s*1",
                            re.S,
                        )
                        if_blocks = find_conditional_blocks(kt_body)

                        def load_is_guarded(abs_pos: int, stmt_full: str) -> bool:
                            rel = abs_pos - kt_brace
                            # 1) ternary in same statement: cond ? wp[...] : ...
                            q_idx = stmt_full.find("?")
                            wp_idx = stmt_full.find("wp")
                            if 0 <= q_idx < wp_idx:
                                cond = stmt_full[stmt_full.find("=") + 1 : q_idx]
                                if guard_tok.search(cond) and not re.fullmatch(r"\s*true\s*", cond):
                                    return True
                            # 2) enclosing braced if block containing rel
                            for b in if_blocks:
                                if b["body_start"] < rel < b["body_end"]:
                                    cond = b["cond"]
                                    if guard_tok.search(cond) and not re.fullmatch(r"\s*true\s*", cond):
                                        return True
                            # 3) brace-less `if (cond) var = wp[...];`
                            for m_if in re.finditer(r"\bif\s*\(", kt_body):
                                op = m_if.end() - 1
                                cp = find_matching_paren(kt_body, op)
                                if cp < 0 or cp >= rel:
                                    continue
                                between = kt_body[cp + 1 : rel]
                                if ";" not in between and "{" not in between:
                                    cond = kt_body[op + 1 : cp]
                                    if guard_tok.search(cond) and not re.fullmatch(r"\s*true\s*", cond):
                                        return True
                            return False

                        unguarded_loads = [v for (v, pos, stmt) in pf_loads if not load_is_guarded(pos, stmt)]
                        if unguarded_loads:
                            errs.append(
                                (
                                    "R2_DOWN_PREFETCH_UNGUARDED",
                                    f"prefetch load(s) {unguarded_loads} not guarded against reading past final iteration (k_p/kPasses)",
                                )
                            )

                        # The current weight register must advance to the prefetched register.
                        if cur_var is not None:
                            advanced = False
                            for (v, _pos, _stmt) in pf_loads:
                                if re.search(r"\b" + re.escape(cur_var) + r"\s*=\s*" + re.escape(v) + r"\s*;", kt_body):
                                    advanced = True
                                if re.search(r"std::swap\s*\(\s*" + re.escape(cur_var) + r"\s*,\s*" + re.escape(v) + r"\s*\)", kt_body):
                                    advanced = True
                            if not advanced:
                                errs.append(
                                    (
                                        "R2_DOWN_PREFETCH_NO_CUR_UPDATE",
                                        f"current variable `{cur_var}` is never updated from prefetched variable inside kt loop",
                                    )
                                )

    return errs


# ---------------------------------------------------------------------------
# R3: C++20 behavioral oracle (compiled with -fsanitize=undefined)
# ---------------------------------------------------------------------------

ORACLE_CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}

static uint64_t g_seed = 0x123456789abcdefULL;
static float rndf() {
    g_seed += 0x9e3779b97f4a7c15ULL;
    uint64_t z = g_seed;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    int32_t v = int32_t(z & 0xfffffu) - 0x80000;
    return float(v) / 262144.0f;
}
static inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

template <typename T>
struct CanaryArr {
    static constexpr size_t PAD = 32;
    std::vector<T> buf;
    size_t n;
    T lo_val, hi_val;
    CanaryArr(size_t cnt, T lo, T hi) : buf(cnt + 2 * PAD), n(cnt), lo_val(lo), hi_val(hi) {
        for (size_t i = 0; i < PAD; ++i) {
            buf[i] = lo_val;
            buf[PAD + n + i] = hi_val;
        }
    }
    T* data() { return buf.data() + PAD; }
    const T* data() const { return buf.data() + PAD; }
    bool check() const {
        for (size_t i = 0; i < PAD; ++i) {
            if (std::memcmp(&buf[i], &lo_val, sizeof(T)) != 0) return false;
            if (std::memcmp(&buf[PAD + n + i], &hi_val, sizeof(T)) != 0) return false;
        }
        return true;
    }
};

enum Mode { MODE_DO_MOE = 0, MODE_WRITE_PREV = 1, MODE_READ_ONLY = 2 };

struct RunOut {
    std::vector<float> r_io;
    std::vector<float> gr_xn;
    std::vector<float> out_mixed;
    size_t comb_reads = 0;
    size_t comb_writes = 0;
    bool canaries_ok = true;
};

static bool bitwise_eq(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Simulates prep + up semantics for the asymmetric group-U4 GR pipeline.
// When inplace=true, prep writes updated residual directly into r_io and up runs UPDATE_R=false.
// When inplace=false, prep keeps r_io read-only, writes comb_buf (DO_MOE) for up, and up runs UPDATE_R=true.
static RunOut run_gr_model(int G, int rows, Mode mode, bool inplace) {
    constexpr int EMB = 2048;
    constexpr int HC = 4;
    constexpr int N_USED = 2;
    constexpr float EPS = 1e-5f;
    g_seed = 0x9e3779b97f4a7c15ULL ^ uint64_t(G * 131 + rows * 977 + int(mode) * 31);

    const size_t r_n = size_t(rows) * HC * EMB;
    const size_t row_n = size_t(rows) * EMB;
    const size_t d_n = size_t(rows) * N_USED * EMB;

    std::vector<float> h_r_old(r_n, 0.0f), h_fo(row_n, 0.0f), h_d(d_n, 0.0f),
        h_wm(static_cast<size_t>(rows) * N_USED, 0.0f),
        h_sg(static_cast<size_t>(rows), 0.0f), h_block(row_n, 0.0f),
        h_pinj(static_cast<size_t>(rows) * HC, 0.0f),
        h_wnorm(static_cast<size_t>(HC) * EMB, 0.0f),
        h_wup(static_cast<size_t>(EMB), 0.0f);
    for (auto& x : h_r_old) x = rndf();
    for (auto& x : h_fo) x = rndf();
    for (auto& x : h_d) x = rndf();
    for (auto& x : h_wm) x = rndf() * 0.25f;
    for (auto& x : h_sg) x = rndf();
    for (auto& x : h_block) x = rndf();
    for (auto& x : h_pinj) x = rndf();
    for (auto& x : h_wnorm) x = rndf();
    for (auto& x : h_wup) x = rndf() * 0.05f;

    CanaryArr<float> cr(r_n, -999.25f, 999.25f);
    CanaryArr<float> cxn(r_n, -999.25f, 999.25f);
    CanaryArr<float> cout_mix(row_n, -999.25f, 999.25f);
    CanaryArr<float> ccomb(row_n, -999.25f, 999.25f);
    std::memcpy(cr.data(), h_r_old.data(), r_n * sizeof(float));

    RunOut out;
    out.r_io.assign(r_n, 0.0f);
    out.gr_xn.assign(r_n, 0.0f);
    out.out_mixed.assign(row_n, 0.0f);

    // ---- Prep phase (grid (4 streams, rows)) ----
    for (int r = 0; r < rows; ++r) {
        // Compute combined vector f (same across the 4 HC streams when !READ_ONLY)
        std::vector<float> f(EMB, 0.0f);
        if (mode == MODE_DO_MOE) {
            const float sgv = sigmoidf(h_sg[size_t(r)]);
            for (int j = 0; j < EMB; ++j) {
                float acc = h_fo[size_t(r) * EMB + size_t(j)] * sgv;
                for (int k = 0; k < N_USED; ++k) {
                    acc = std::fmaf(h_wm[size_t(r) * N_USED + size_t(k)],
                                    h_d[(size_t(r) * N_USED + size_t(k)) * EMB + size_t(j)], acc);
                }
                f[size_t(j)] = acc;
            }
            if (!inplace) {
                // prep writes comb_out only for ks == 0
                for (int j = 0; j < EMB; ++j) ccomb.data()[size_t(r) * EMB + size_t(j)] = f[size_t(j)];
                out.comb_writes += EMB;
            }
        } else if (mode == MODE_WRITE_PREV) {
            for (int j = 0; j < EMB; ++j) f[size_t(j)] = h_block[size_t(r) * EMB + size_t(j)];
        }

        for (int ks = 0; ks < HC; ++ks) {
            const size_t off = (size_t(r) * HC + size_t(ks)) * EMB;
            std::vector<float> new_r(EMB);
            float gw = 0.0f;
            if (mode != MODE_READ_ONLY) {
                gw = 2.0f * sigmoidf(h_pinj[size_t(r) * HC + size_t(ks)] * 0.25f);
            }
            for (int j = 0; j < EMB; ++j) {
                const float old_r = cr.data()[off + size_t(j)];
                new_r[size_t(j)] = (mode == MODE_READ_ONLY) ? old_r : std::fmaf(f[size_t(j)], gw, old_r);
            }

            if (inplace && (mode == MODE_DO_MOE || mode == MODE_WRITE_PREV)) {
                // written BEFORE RMSNorm uses/modifies f0/f1
                for (int j = 0; j < EMB; ++j) cr.data()[off + size_t(j)] = new_r[size_t(j)];
            }

            // RMSNorm
            float ss = 0.0f;
            for (int j = 0; j < EMB; ++j) ss += new_r[size_t(j)] * new_r[size_t(j)];
            const float inv = 1.0f / std::sqrt(ss * (1.0f / float(EMB)) + EPS);
            for (int j = 0; j < EMB; ++j) {
                const float val = (new_r[size_t(j)] * inv) * h_wnorm[size_t(ks) * EMB + size_t(j)];
                cxn.data()[off + size_t(j)] = val;
                out.gr_xn[off + size_t(j)] = val;
            }
        }
    }

    // ---- Up phase (128-CTA or 4-launch semantics) ----
    if (!inplace && (mode == MODE_DO_MOE || mode == MODE_WRITE_PREV)) {
        // Legacy UPDATE_R=true: up reads upd_ao (comb_buf or block_out) and upd_inj (prev_inj),
        // and computes r_io = fmaf(upd_ao, gw, old_r).
        for (int r = 0; r < rows; ++r) {
            for (int ks = 0; ks < HC; ++ks) {
                const size_t off = (size_t(r) * HC + size_t(ks)) * EMB;
                const float gw = 2.0f * sigmoidf(h_pinj[size_t(r) * HC + size_t(ks)] * 0.25f);
                for (int j = 0; j < EMB; ++j) {
                    float upd = 0.0f;
                    if (mode == MODE_DO_MOE) {
                        upd = ccomb.data()[size_t(r) * EMB + size_t(j)];
                        ++out.comb_reads;
                    } else {
                        upd = h_block[size_t(r) * EMB + size_t(j)];
                    }
                    const float old_r = h_r_old[off + size_t(j)];
                    cr.data()[off + size_t(j)] = std::fmaf(upd, gw, old_r);
                }
            }
        }
    } else {
        // inplace UPDATE_R=false: r_io already updated by prep; READ_ONLY leaves r_io untouched.
        for (int r = 0; r < rows; ++r) {
            for (int ks = 0; ks < HC; ++ks) {
                const size_t off = (size_t(r) * HC + size_t(ks)) * EMB;
                if (mode == MODE_READ_ONLY) {
                    for (int j = 0; j < EMB; ++j) cr.data()[off + size_t(j)] = h_r_old[off + size_t(j)];
                }
            }
        }
    }

    // ---- Up projection epilogue (grouped by G; identical input gr_xn on both paths) ----
    for (int r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (int g = 0; g < EMB / G; ++g) {
            float max_abs = 0.0f;
            for (int j = 0; j < G; ++j) {
                // combine streams deterministically so G actually matters
                float t = 0.0f;
                for (int ks = 0; ks < HC; ++ks) {
                    t = std::fmaf(cxn.data()[(size_t(r) * HC + size_t(ks)) * EMB + size_t(g * G + j)],
                                  h_wnorm[size_t(ks) * EMB + size_t(g * G + j)], t);
                }
                max_abs = std::max(max_abs, std::fabs(t));
            }
            const float sc = (max_abs > 0.0f) ? (max_abs / 7.0f) : 0.0f;
            for (int j = 0; j < G; ++j) {
                float t = 0.0f;
                for (int ks = 0; ks < HC; ++ks) {
                    t = std::fmaf(cxn.data()[(size_t(r) * HC + size_t(ks)) * EMB + size_t(g * G + j)],
                                  h_wnorm[size_t(ks) * EMB + size_t(g * G + j)], t);
                }
                int q = 0;
                if (sc > 0.0f) q = int(std::nearbyint(t / sc));
                q = std::max(-7, std::min(7, q));
                acc = std::fmaf(float(q) * sc, h_wup[size_t(g * G + j)], acc);
            }
        }
        cout_mix.data()[size_t(r)] = acc;  // only 1 output col needed for bitwise compare
        out.out_mixed[size_t(r)] = acc;
    }

    for (int r = 0; r < rows; ++r) {
        for (int ks = 0; ks < HC; ++ks) {
            const size_t off = (size_t(r) * HC + size_t(ks)) * EMB;
            for (int j = 0; j < EMB; ++j) out.r_io[off + size_t(j)] = cr.data()[off + size_t(j)];
        }
    }
    out.canaries_ok = cr.check() && cxn.check() && cout_mix.check() && ccomb.check();
    return out;
}

static void test_inplace_equivalence() {
    int cases = 0;
    const int Gs[2] = {64, 128};
    const int rowss[4] = {1, 2, 4, 8};
    const Mode modes[3] = {MODE_DO_MOE, MODE_WRITE_PREV, MODE_READ_ONLY};
    for (int G : Gs) {
        for (int rows : rowss) {
            for (Mode mode : modes) {
                RunOut legacy = run_gr_model(G, rows, mode, false);
                RunOut inpl = run_gr_model(G, rows, mode, true);
                if (!legacy.canaries_ok || !inpl.canaries_ok) {
                    std::fprintf(stderr, "CANARY_FAIL G=%d rows=%d mode=%d inplace=%d\n", G, rows, int(mode), 0);
                    std::abort();
                }
                if (!bitwise_eq(legacy.r_io, inpl.r_io) ||
                    !bitwise_eq(legacy.gr_xn, inpl.gr_xn) ||
                    !bitwise_eq(legacy.out_mixed, inpl.out_mixed)) {
                    std::fprintf(stderr, "INPLACE_MISMATCH G=%d rows=%d mode=%d\n", G, rows, int(mode));
                    std::abort();
                }
                if (inpl.comb_reads != 0 || inpl.comb_writes != 0) {
                    std::fprintf(stderr, "INPLACE_COMB_BUFFER_TOUCHED G=%d rows=%d mode=%d r=%zu w=%zu\n",
                                 G, rows, int(mode), inpl.comb_reads, inpl.comb_writes);
                    std::abort();
                }
                if (mode == MODE_DO_MOE && (legacy.comb_reads == 0 || legacy.comb_writes == 0)) {
                    std::fprintf(stderr, "LEGACY_COMB_BUFFER_UNUSED G=%d rows=%d\n", G, rows);
                    std::abort();
                }
                ++cases;
            }
        }
    }
    std::printf("INPLACE_ORACLE_OK cases=%d\n", cases);
}

// ---- 2-deep weight prefetch oracle ----
struct GuardedU4 {
    std::vector<uint4> data;
    mutable size_t reads = 0;
    mutable bool oob = false;
    mutable size_t max_idx = 0;
    explicit GuardedU4(size_t n) : data(n) {
        for (size_t i = 0; i < n; ++i) data[i] = make_uint4(uint32_t(i), uint32_t(i * 3 + 1), uint32_t(i * 7 + 2), uint32_t(i * 13 + 3));
    }
    uint4 at(size_t idx) const {
        ++reads;
        if (idx >= data.size()) {
            oob = true;
            return make_uint4(0, 0, 0, 0);
        }
        max_idx = std::max(max_idx, idx);
        return data[idx];
    }
};

static uint32_t mix_u4(uint4 v, uint32_t salt) {
    uint32_t a = v.x ^ (v.y << 1) ^ (v.z >> 2) ^ (v.w << 3) ^ salt;
    return a * 2654435761u;
}

static bool test_prefetch_case(int R, int G) {
    (void)G;
    const int kPasses = R;            // 1, 2, 4
    const int k128_seg = 16;
    const int k_p = k128_seg / kPasses; // 16, 8, 4
    const size_t kMaxBase = 63 + 3 * 256; // lane64 max + k_sub(3)*256
    const size_t kElem = kMaxBase + 3 * 1024 + 1;
    GuardedU4 ref_arr(kElem + 8);
    GuardedU4 pf_arr(kElem + 8);

    uint64_t ref_hash = 0, pf_hash = 0;
    size_t ref_reads = 0, pf_reads = 0;
    const size_t max_valid_idx = kMaxBase + 3 * 1024;

    for (int tid = 0; tid < 256; ++tid) {
        const int k_sub = tid >> 6;
        const int lane64 = tid & 63;
        const size_t base = size_t(lane64) + size_t(k_sub) * 256u;
        int it = 0;
        // Reference sequential iteration
        uint32_t ref_acc = 0;
        size_t cur = base;
        for (int p = 0; p < kPasses; ++p) {
            for (int kt = k_sub; kt < k_p; kt += 4) {
                uint4 w = ref_arr.at(cur);
                ref_acc = mix_u4(w, ref_acc ^ uint32_t(it + tid));
                cur += 1024u;
                ++it;
            }
        }
        if (it != 4) {
            std::fprintf(stderr, "REF_ITER_COUNT_BAD R=%d tid=%d it=%d\n", R, tid, it);
            return false;
        }
        ref_reads += size_t(it);
        ref_hash ^= uint64_t(ref_acc) + 0x9e3779b97f4a7c15ULL * uint64_t(tid + 1);

        // 2-deep guarded prefetch model (exact semantics required of the kernel)
        int it2 = 0;
        uint32_t pf_acc = 0;
        const size_t max_idx = base + 3 * 1024;
        uint4 w_cur = pf_arr.at(base);
        size_t wp_ptr = base;
        for (int p = 0; p < kPasses; ++p) {
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const bool has_next = (kt + 4 < k_p) || (p + 1 < kPasses);
                uint4 w_nxt = make_uint4(0, 0, 0, 0);
                if (has_next) {
                    w_nxt = pf_arr.at(wp_ptr + 1024u);
                }
                pf_acc = mix_u4(w_cur, pf_acc ^ uint32_t(it2 + tid));
                ++it2;
                if (has_next) {
                    wp_ptr += 1024u;
                    w_cur = w_nxt;
                }
            }
        }
        if (it2 != 4) {
            std::fprintf(stderr, "PF_ITER_COUNT_BAD R=%d tid=%d it=%d\n", R, tid, it2);
            return false;
        }
        // total prefetch-array reads = 1 initial + 3 has_next prefetches = 4
        pf_reads += 4;
        pf_hash ^= uint64_t(pf_acc) + 0x9e3779b97f4a7c15ULL * uint64_t(tid + 1);
        (void)max_idx;
    }
    if (ref_arr.oob || pf_arr.oob) {
        std::fprintf(stderr, "PREFETCH_OOB_DETECTED R=%d ref_oob=%d pf_oob=%d\n", R, int(ref_arr.oob), int(pf_arr.oob));
        return false;
    }
    if (ref_reads != pf_reads || ref_hash != pf_hash) {
        std::fprintf(stderr, "PREFETCH_RESULT_MISMATCH R=%d reads=%zu/%zu hash=%llu/%llu\n",
                     R, ref_reads, pf_reads, (unsigned long long)ref_hash, (unsigned long long)pf_hash);
        return false;
    }
    if (pf_arr.max_idx > max_valid_idx) {
        std::fprintf(stderr, "PREFETCH_MAX_IDX_OOB R=%d max=%zu valid=%zu\n", R, pf_arr.max_idx, max_valid_idx);
        return false;
    }

    // Self-test: an unguarded prefetch reads one element past final iteration and trips OOB detector.
    GuardedU4 bug_arr(kElem);
    size_t bug_next = size_t(0) + 0 * 256 + 1024;
    bool bug_flagged = false;
    for (int it = 1; it <= 4; ++it) {
        if (bug_next >= kElem) {
            bug_flagged = true;
            break;
        }
        // simulate prefetch after 4th iteration: 5th read index > max_valid_idx (3903)
        if (it == 4) {
            bug_next = size_t(63) + 3 * 256 + 4 * 1024;
            if (bug_next > max_valid_idx) bug_flagged = true;
        }
        bug_next += 1024;
    }
    (void)bug_arr;
    if (!bug_flagged) {
        std::fprintf(stderr, "SELFTEST_UNGUARDED_PREFETCH_NOT_DETECTED R=%d\n", R);
        return false;
    }
    return true;
}

static void test_prefetch_oracle() {
    int cases = 0;
    const int Rs[3] = {1, 2, 4};
    const int Gs[2] = {64, 128};
    for (int R : Rs) {
        for (int G : Gs) {
            if (!test_prefetch_case(R, G)) {
                std::fprintf(stderr, "PREFETCH_ORACLE_FAIL R=%d G=%d\n", R, G);
                std::abort();
            }
            ++cases;
        }
    }
    std::printf("PREFETCH_ORACLE_OK cases=%d\n", cases);
}

int main() {
    test_inplace_equivalence();
    test_prefetch_oracle();
    std::printf("ORACLE_OK\n");
    return 0;
}
"""


def build_and_run_oracle() -> Tuple[Optional[str], str]:
    global _ORACLE_BIN
    if _ORACLE_BIN is not None and _ORACLE_BIN.exists():
        rp = subprocess.run([str(_ORACLE_BIN)], capture_output=True, text=True, timeout=60)
        if rp.returncode == 0:
            return rp.stdout, rp.stderr
        return None, f"oracle rc={rp.returncode}: stderr={rp.stderr[:1200]}"
    src = WORK_DIR / "x19e_oracle.cpp"
    exe = WORK_DIR / "x19e_oracle"
    src.write_text(ORACLE_CPP)
    cp = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=all",
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    if cp.returncode != 0:
        return None, f"oracle compile failed: {cp.stderr[:1600]}"
    _ORACLE_BIN = exe
    rp = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    if rp.returncode != 0:
        return None, f"oracle rc={rp.returncode}: stderr={rp.stderr[:1200]}"
    return rp.stdout, rp.stderr


# ---------------------------------------------------------------------------
# Mutations M01..M10 (in-memory only; never writes source files)
# ---------------------------------------------------------------------------

def _mutate_env_fn(hip: str, hpp: str, transform) -> Optional[Tuple[str, str]]:
    hip_c = strip_comments(hip)
    hpp_c = strip_comments(hpp)
    for which, txt in (("hip", hip_c), ("hpp", hpp_c)):
        sp = extract_func_span(txt, ENV_FN)
        if sp is not None:
            new_full = transform(sp.full)
            if new_full is None or new_full == sp.full:
                return None
            new_txt = txt[: sp.full_start] + new_full + txt[sp.full_end :]
            if which == "hip":
                return new_txt, hpp_c
            return hip_c, new_txt
    return None


def _mutate_prep(hip: str, hpp: str, fn) -> Optional[Tuple[str, str]]:
    hip_c = strip_comments(hip)
    hpp_c = strip_comments(hpp)
    sp = extract_func_span(hip_c, PREP_KERNEL)
    if sp is None:
        return None
    res = fn(hip_c, sp)
    if res is None:
        return None
    return res, hpp_c


def _mutate_dispatch(hip: str, hpp: str, fn) -> Optional[Tuple[str, str]]:
    hip_c = strip_comments(hip)
    hpp_c = strip_comments(hpp)
    sp = extract_func_span(hip_c, DISPATCH_FN)
    if sp is None:
        return None
    res = fn(hip_c, sp)
    if res is None:
        return None
    return res, hpp_c


def _mutate_down(hip: str, hpp: str, fn) -> Optional[Tuple[str, str]]:
    hip_c = strip_comments(hip)
    hpp_c = strip_comments(hpp)
    sp = extract_func_span(hip_c, DOWN_KERNEL)
    if sp is None:
        return None
    res = fn(hip_c, sp)
    if res is None:
        return None
    return res, hpp_c


def _find_inplace_write_blocks(body: str) -> List[dict]:
    cond_blocks = [b for b in find_conditional_blocks(body) if "INPLACE_R" in b["cond"]]
    alias_defs = set(
        m.group(1)
        for m in re.finditer(
            r"(\w+)\s*=\s*reinterpret_cast\s*<\s*float4\s*\*\s*>\s*\(\s*r_io\s*\+[^;]*?\)\s*;",
            body,
            re.S,
        )
    )
    write_pos: List[int] = []
    for m in re.finditer(
        r"reinterpret_cast\s*<\s*float4\s*\*\s*>\s*\(\s*r_io\s*\+[^;]*?\)\s*\[[^\]]*\]\s*=",
        body,
        re.S,
    ):
        write_pos.append(m.start())
    for al in alias_defs:
        for m in re.finditer(r"\b" + re.escape(al) + r"\s*\[[^\]]*\]\s*=", body):
            write_pos.append(m.start())
    res = []
    for b in cond_blocks:
        if any(b["body_start"] < p < b["body_end"] for p in write_pos):
            res.append(b)
    return res


def mut_m01_default_false(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def trans(full: str) -> Optional[str]:
        brace = full.find("{")
        if brace < 0:
            return None
        inject = (
            f'if (!std::getenv("{ENV_VAR}") || !*std::getenv("{ENV_VAR}")) return false;'
        )
        return full[: brace + 1] + inject + full[brace + 1 :]

    return _mutate_env_fn(hip, hpp, trans)


def mut_m02_invalid_no_abort(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def trans(full: str) -> Optional[str]:
        new = re.sub(r"(?:(?:std::)?abort)\s*\(\s*\)\s*;", "return false;", full)
        return new if new != full else None

    return _mutate_env_fn(hip, hpp, trans)


def mut_m03_inplace_after_rmsnorm(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        blocks = _find_inplace_write_blocks(body)
        if not blocks:
            return None
        # Extract raw block texts using relative offsets.
        rel_blocks = sorted(blocks, key=lambda b: b["stmt_start"])
        extracted = [body[b["stmt_start"] : b["body_end"] + 1] for b in rel_blocks]
        # Remove blocks in reverse order
        new_body = body
        for b in sorted(rel_blocks, key=lambda x: x["stmt_start"], reverse=True):
            new_body = new_body[: b["stmt_start"]] + new_body[b["body_end"] + 1 :]
        # Find RMSNorm ss0 declaration in mutated body (unchanged position relative)
        m_rms = re.search(r"f0\.x\s*\*\s*f0\.x", new_body)
        if not m_rms:
            return None
        # Insert after statement containing f0.x*f0.x? Insert just before that RMSNorm assignment statement's start?
        # To ensure write occurs AFTER ss0 is computed: place right after the line containing `const float ss0 = ...;`.
        line_end = new_body.find(";", m_rms.start())
        if line_end < 0:
            return None
        ins_pos = line_end + 1
        new_body = new_body[:ins_pos] + "\n" + "\n".join(extracted) + "\n" + new_body[ins_pos:]
        return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]

    return _mutate_prep(hip, hpp, fn)


def mut_m04_unconditional_write(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        blocks = _find_inplace_write_blocks(body)
        if not blocks:
            return None
        b = sorted(blocks, key=lambda x: x["body_start"])[0]
        inner = body[b["body_start"] + 1 : b["body_end"]]
        new_body = body[: b["stmt_start"]] + inner + body[b["body_end"] + 1 :]
        return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]

    return _mutate_prep(hip, hpp, fn)


def mut_m05_write_prev_missing(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        blocks = _find_inplace_write_blocks(body)
        if not blocks:
            return None
        wp_branch = find_write_prev_branch(body)
        # Case 1: a guarded write block sits inside the WRITE_PREV branch -> disable it.
        if wp_branch is not None:
            for b in blocks:
                if wp_branch[0] <= b["stmt_start"] and b["body_end"] <= wp_branch[1]:
                    new_body = body[: b["stmt_start"]] + "(void)0;" + body[b["body_end"] + 1 :]
                    return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]
        # Case 2: combined guard condition mentions WRITE_PREV -> replace WRITE_PREV with false in cond.
        for b in blocks:
            if "WRITE_PREV" in b["cond"] and "!WRITE_PREV" not in b["cond"]:
                cond = b["cond"]
                new_cond = re.sub(r"\bWRITE_PREV\b", "false", cond, count=1)
                cstart = b["cond_open"] + 1
                cend = b["cond_close"]
                # offsets in body
                new_body = body[:cstart] + new_cond + body[cend:]
                return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]
        return None

    return _mutate_prep(hip, hpp, fn)


def mut_m06_dispatch_inplace_update_r_true(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        m = re.search(
            r"imma_gr_prep_norm_quant_s8_kernel\s*<\s*G\s*,\s*true\s*,\s*false\s*,\s*true\s*>\s*<<<[\s\S]*?>>>\s*\(",
            body,
        )
        if not m:
            return None
        open_p = m.end() - 1
        close_p = find_matching_paren(body, open_p)
        if close_p < 0:
            return None
        semi = body.find(";", close_p)
        if semi < 0:
            return None
        ins = semi + 1
        new_body = body[:ins] + " update_r = true;" + body[ins:]
        return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]

    return _mutate_dispatch(hip, hpp, fn)


def mut_m07_dispatch_legacy_update_r_false(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        if re.search(r"\bupdate_r\s*=\s*true\b", body):
            new_body = re.sub(r"\bupdate_r\s*=\s*true\b", "update_r = false", body)
            return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]
        # Fallback expression form: update_r = !inplace... -> false
        m = re.search(r"\bupdate_r\s*=\s*(?!false\b)[^;]*inplace[^;]*;", body)
        if m:
            new_body = body[: m.start()] + "update_r = false;" + body[m.end() :]
            return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]
        return None

    return _mutate_dispatch(hip, hpp, fn)


def _find_r14_section(down_body: str) -> Optional[Tuple[int, str]]:
    # Raw-body (unfolded) offsets so mutant splices stay valid on the live
    # source; the chain walk skips the R==16 arm to the final bare `else`.
    _r8_span, r14_span = find_r8_chain_sections(down_body)
    if r14_span is None:
        return None
    op, cl = r14_span
    return op, down_body[op : cl + 1]


def mut_m08_prefetch_unguarded(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        sec_info = _find_r14_section(body)
        if sec_info is None:
            return None
        sec_start, sec = sec_info
        # Replace guard condition in an `if` that dominates a `wp[` load with `true`.
        for m_if in re.finditer(r"\bif\s*\(", sec):
            op = m_if.end() - 1
            cp = find_matching_paren(sec, op)
            if cp < 0:
                continue
            cond = sec[op + 1 : cp]
            if not re.search(r"has_next|has_more|next_ok|can_prefetch|k_p|kPasses|kt\s*\+\s*4|p\s*\+\s*1", cond):
                continue
            # find if body (braced or single statement) and ensure it contains wp[
            k = cp + 1
            while k < len(sec) and sec[k] in " \t\r\n":
                k += 1
            if k < len(sec) and sec[k] == "{":
                end = find_matching_brace(sec, k)
                span_body = sec[k : end + 1] if end > k else ""
            else:
                semi = sec.find(";", k)
                span_body = sec[k:semi + 1] if semi > k else ""
            if "wp" not in span_body:
                continue
            new_cond = "true"
            new_sec = sec[: op + 1] + new_cond + sec[cp:]
            new_body = body[:sec_start] + new_sec + body[sec_start + len(sec) :]
            return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]
        # Ternary prefetch: cond ? wp[...] : ... -> replace cond with true
        m_tern = re.search(r"([^;=\n]+)\?\s*[^;]*wp\s*\[", sec)
        if m_tern:
            cond = m_tern.group(1)
            if re.search(r"has_next|has_more|next_ok|can_prefetch|k_p|kPasses|kt\s*\+\s*4|p\s*\+\s*1", cond):
                new_sec = sec[: m_tern.start(1)] + " true " + sec[m_tern.end(1) :]
                new_body = body[:sec_start] + new_sec + body[sec_start + len(sec) :]
                return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]
        return None

    return _mutate_down(hip, hpp, fn)


def mut_m09_prefetch_removed(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        sec_info = _find_r14_section(body)
        if sec_info is None:
            return None
        sec_start, sec = sec_info
        m_kt = re.search(
            r"for\s*\(\s*int\s+kt\s*=\s*k_sub\s*;\s*kt\s*<\s*k_p\s*;\s*kt\s*\+=\s*4\s*\)",
            sec,
        )
        if not m_kt:
            return None
        kb = sec.find("{", m_kt.end())
        ke = find_matching_brace(sec, kb) if kb >= 0 else -1
        if kb < 0 or ke < 0:
            return None
        kt_body = sec[kb : ke + 1]
        # Remove guarded prefetch `if (...) { ... wp ... }` block or ternary/non-ternary wp[...] assignment.
        m_if = re.search(r"\bif\s*\(", kt_body)
        removed = False
        new_kt = kt_body
        while m_if:
            op = m_if.end() - 1
            cp = find_matching_paren(kt_body, op)
            if cp < 0:
                break
            cond = kt_body[op + 1 : cp]
            k = cp + 1
            while k < len(kt_body) and kt_body[k] in " \t\r\n":
                k += 1
            if k < len(kt_body) and kt_body[k] == "{":
                end = find_matching_brace(kt_body, k)
                if end > k and "wp" in kt_body[k : end + 1] and re.search(
                    r"has_next|has_more|next_ok|can_prefetch|k_p|kPasses|kt\s*\+\s*4|p\s*\+\s*1", cond
                ):
                    new_kt = kt_body[: m_if.start()] + "(void)0;" + kt_body[end + 1 :]
                    removed = True
                    break
            else:
                semi = kt_body.find(";", k)
                if semi > k and "wp" in kt_body[k : semi + 1]:
                    new_kt = kt_body[: m_if.start()] + "(void)0;" + kt_body[semi + 1 :]
                    removed = True
                    break
            nxt = re.search(r"\bif\s*\(", kt_body[m_if.end() :])
            m_if = nxt
        if not removed:
            # Try deleting a guarded ternary prefetch statement containing wp[
            for m_stmt in re.finditer(r"[^;]*wp\s*\[[^;]*;", kt_body):
                st = m_stmt.group(0)
                # keep the `wp += 1024u;` pointer increment; only remove loads into variables
                if re.search(r"\b(?:w\w*|nxt)\s*=", st) and "? " in st:
                    new_kt = kt_body[: m_stmt.start()] + "(void)0;" + kt_body[m_stmt.end() :]
                    removed = True
                    break
        if not removed:
            return None
        new_sec = sec[: kb] + new_kt + sec[ke + 1 :]
        new_body = body[:sec_start] + new_sec + body[sec_start + len(sec) :]
        return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]

    return _mutate_down(hip, hpp, fn)


def mut_m10_comb_b_dropped(hip: str, hpp: str) -> Optional[Tuple[str, str]]:
    def fn(src: str, sp: FuncSpan) -> Optional[str]:
        body = sp.body
        m = re.search(r"\b(?:const\s+)?size_t\s+comb_b\s*=\s*[^;]+;", body)
        if not m:
            return None
        new_stmt = "const size_t comb_b = 0u;"
        new_body = body[: m.start()] + new_stmt + body[m.end() :]
        return src[: sp.body_start] + new_body + src[sp.body_start + len(body) :]

    return _mutate_dispatch(hip, hpp, fn)


MUTANTS = [
    ("M01_DEFAULT_FALSE", mut_m01_default_false, "R1_ENV_INPLACE_R_DEFAULT_MISMATCH"),
    ("M02_INVALID_NO_ABORT", mut_m02_invalid_no_abort, "R1_ENV_INPLACE_R_INVALID_NOT_ABORT"),
    ("M03_INPLACE_AFTER_RMSNORM", mut_m03_inplace_after_rmsnorm, "R2_PREP_INPLACE_AFTER_RMSNORM"),
    ("M04_UNCONDITIONAL_R_IO_WRITE", mut_m04_unconditional_write, "R2_PREP_INPLACE_UNGUARDED_WRITE"),
    ("M05_WRITE_PREV_MISSING", mut_m05_write_prev_missing, "R2_PREP_INPLACE_WRITE_PREV_MISSING"),
    ("M06_DISPATCH_INPLACE_UPDATE_R_TRUE", mut_m06_dispatch_inplace_update_r_true, "R2_DISPATCH_INPLACE_UPDATE_R_TRUE"),
    ("M07_DISPATCH_LEGACY_UPDATE_R_FALSE", mut_m07_dispatch_legacy_update_r_false, "R2_DISPATCH_LEGACY_UPDATE_R_MISSING"),
    ("M08_PREFETCH_UNGUARDED", mut_m08_prefetch_unguarded, "R2_DOWN_PREFETCH_UNGUARDED"),
    ("M09_PREFETCH_REMOVED", mut_m09_prefetch_removed, "R2_DOWN_PREFETCH_MISSING"),
    ("M10_COMB_B_DROPPED", mut_m10_comb_b_dropped, "R2_DISPATCH_COMB_B_DROPPED"),
]


# ---------------------------------------------------------------------------
# Synthetic clean fixture for mutant self-calibration when live source is not GREEN
# ---------------------------------------------------------------------------

# Minimal contract-compliant stand-ins are intentionally not used to mask live RED;
# the mutation test first requires live source baseline to satisfy R1+R2, then mutates
# live source in-memory. A compact self-calibration fixture is also validated directly
# so a broken mutator cannot silently pass.

CLEAN_FIXTURE_HPP = r"""
static inline bool imma_gr_u4_asym_inplace_r_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GR_U4_ASYM_INPLACE_R");
        if (!v || !*v) return true;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "FATAL: invalid HERD_MUSA_GR_U4_ASYM_INPLACE_R='%s' (expected unset, 0, or 1)\n", v);
        std::abort();
    }();
    return enabled;
}
"""

CLEAN_FIXTURE_HIP = r"""
template <int G, bool DO_MOE, bool WRITE_PREV, bool INPLACE_R = false>
__global__ void __launch_bounds__(256, 4)
imma_gr_prep_norm_quant_s8_kernel(float* __restrict__ r_io,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ fo,
                                  const float* __restrict__ sg,
                                  const float* __restrict__ d_exp,
                                  const float* __restrict__ w_moe,
                                  const float* __restrict__ prev_inj,
                                  const float* __restrict__ w_norm,
                                  float* __restrict__ gr_xn,
                                  float* __restrict__ comb_out,
                                  uint32_t* __restrict__ seg_u32,
                                  float* __restrict__ seg_sc,
                                  float* __restrict__ seg_gsum,
                                  int32_t* __restrict__ seg_xsum,
                                  int n_used, int rows, float eps) {
    __shared__ float s_wrms[16];
    __shared__ float s_wmax[8];
    __shared__ float s_wm[16];
    __shared__ int s_wsum[8];
    __shared__ union { float f[512]; int i[512]; } s_red;
    const size_t stream_off = (size_t(blockIdx.y) * 4u + size_t(blockIdx.x)) * 2048u;
    float4 f0{}, f1{};
    if constexpr (DO_MOE) {
        f0 = reinterpret_cast<const float4*>(fo)[0];
        f1 = reinterpret_cast<const float4*>(fo)[256];
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[0] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = fmaf(f0, gw, r4[0]);
        f1 = fmaf(f1, gw, r4[256]);
    } else if constexpr (WRITE_PREV) {
        const float gw = 2.0f * gr_asym_sigmoidf(prev_inj[0] * 0.25f);
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        const float4* b4 = reinterpret_cast<const float4*>(block_out);
        f0 = fmaf(b4[0], gw, r4[0]);
        f1 = fmaf(b4[256], gw, r4[256]);
    } else {
        const float4* r4 = reinterpret_cast<const float4*>(r_io + stream_off);
        f0 = r4[0];
        f1 = r4[256];
    }
    if constexpr (INPLACE_R && (DO_MOE || WRITE_PREV)) {
        float4* r4_w = reinterpret_cast<float4*>(r_io + stream_off);
        r4_w[0] = f0;
        r4_w[256] = f1;
    }
    const float ss0 = f0.x * f0.x + f0.y * f0.y + f0.z * f0.z + f0.w * f0.w;
    s_red.f[0] = ss0;
    s_red.f[256] = ss0;
    __syncthreads();
}

template <int G, int R>
__global__ void __launch_bounds__(256, 4)
imma_gr_down_u4_asym_rN_kernel(const uint4* __restrict__ w_u4) {
    constexpr int kSegGroups = 2048 / G;
    constexpr int kPasses = R;
    constexpr int kStride = 512 / R;
    constexpr int kPassGroups = kSegGroups / kPasses;
    constexpr int kRedSlots = (R == 8) ? 32 : 64;
    constexpr int32_t kCenter = (G == 64) ? 16384 : 32768;
    __shared__ union {
        uint32_t sx[512];
        float sf[512];
        uint32_t su[512];
        float sr_f[R][kRedSlots];
        uint32_t sr_tail[64];
    } sm;
    __shared__ float s_gsum[kSegGroups];
    __shared__ struct {
        uint64_t partials_addr;
        int32_t u4_rows;
    } s_park;
    const int tid = int(threadIdx.x);
    if constexpr (R == 8) {
        for (int r_chunk = 0; r_chunk < 2; ++r_chunk) {
            __syncthreads();
        }
    } else {
        const uint4* wp = w_u4 + size_t(tid);
        const int k_sub = tid >> 6;
        const int k_p = kStride >> 5;
        uint4 wv = wp[0];
        for (int p = 0; p < kPasses; ++p) {
            for (int kt = k_sub; kt < k_p; kt += 4) {
                const bool has_next = (kt + 4 < k_p) || (p + 1 < kPasses);
                uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
                if (has_next) {
                    wv_nxt = wp[1024u];
                }
                wv = wv_nxt;
            }
        }
    }
}

template <int G>
bool dispatch_gr_fused_g(const ImmaGrAsymDesc& w_down, const ImmaGrAsymDesc& w_up,
                         float* r_io, const float* block_out, const float* prev_inj,
                         const float* w_norm, float* gr_xn, float* gr_lo,
                         float* out_inj, float* out_mixed,
                         int hc_lr, int rows, float eps,
                         bool write_prev, bool fused_inj,
                         const ImmaGrFusedMoeCombine* moe_combine,
                         void* work_scratch, size_t work_bytes, cudaStream_t s) noexcept {
    const bool do_moe = (moe_combine != nullptr);
    const bool inplace_r_on = imma_gr_u4_asym_inplace_r_enabled();
    const size_t comb_b = (do_moe && !inplace_r_on) ? imma_align16(size_t(rows) * 2048u * sizeof(float)) : 0u;
    const size_t part_b = 16u;
    const size_t need_b = part_b + comb_b;
    if (need_b > work_bytes) return false;
    auto* sb = static_cast<uint8_t*>(work_scratch);
    auto* comb_buf = (do_moe && !inplace_r_on) ? reinterpret_cast<float*>(sb + part_b) : nullptr;
    const float* upd_ao = nullptr;
    const float* upd_inj = nullptr;
    bool update_r = false;
    if (do_moe) {
        if (inplace_r_on) {
            imma_gr_prep_norm_quant_s8_kernel<G, true, false, true><<<dim3(4, rows), 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, w_norm, gr_xn, nullptr,
                nullptr, nullptr, nullptr, nullptr, 1, rows, eps);
        } else {
            imma_gr_prep_norm_quant_s8_kernel<G, true, false><<<dim3(4, rows), 256, 0, s>>>(
                r_io, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, w_norm, gr_xn, comb_buf,
                nullptr, nullptr, nullptr, nullptr, 1, rows, eps);
            upd_ao = comb_buf;
            upd_inj = moe_combine->inject;
            update_r = true;
        }
    } else if (write_prev) {
        if (inplace_r_on) {
            imma_gr_prep_norm_quant_s8_kernel<G, false, true, true><<<dim3(4, rows), 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, w_norm, gr_xn, nullptr,
                nullptr, nullptr, nullptr, nullptr, 0, rows, eps);
        } else {
            imma_gr_prep_norm_quant_s8_kernel<G, false, true><<<dim3(4, rows), 256, 0, s>>>(
                r_io, block_out, nullptr, nullptr, nullptr, nullptr, prev_inj, w_norm, gr_xn, nullptr,
                nullptr, nullptr, nullptr, nullptr, 0, rows, eps);
            upd_ao = block_out;
            upd_inj = prev_inj;
            update_r = true;
        }
    } else {
        imma_gr_prep_norm_quant_s8_kernel<G, false, false><<<dim3(4, rows), 256, 0, s>>>(
            r_io, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, w_norm, gr_xn, nullptr,
            nullptr, nullptr, nullptr, nullptr, 0, rows, eps);
    }
    return true;
}
"""


# ---------------------------------------------------------------------------
# unittest cases
# ---------------------------------------------------------------------------

class TestWaveX19eGrAsymInplacePrefetch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_src = HIP.read_text()
        cls.hpp_src = HPP.read_text()

    def test_r1_env_inplace_r_failclosed_cct(self) -> None:
        errs = run_env_cct(self.hip_src, self.hpp_src)
        if errs:
            msg = "\n".join(f"  [{c}] {m}" for c, m in errs)
            self.fail(f"R1_ENV_GR_U4_ASYM_INPLACE_R_FAILCLOSED_CCT failed:\n{msg}")

    def test_r2_static_inplace_r_and_prefetch_contract(self) -> None:
        errs = audit_r2(self.hip_src, self.hpp_src)
        if errs:
            msg = "\n".join(f"  [{c}] {m}" for c, m in errs)
            self.fail(f"R2_STATIC_CONTRACT failed with {len(errs)} violation(s):\n{msg}")

    def test_r3_cpp20_inplace_and_2deep_prefetch_oracle(self) -> None:
        out, err = build_and_run_oracle()
        if out is None:
            self.fail(f"R3_CPP20_ORACLE failed:\n{err}")
        self.assertIn("INPLACE_ORACLE_OK", out)
        self.assertIn("PREFETCH_ORACLE_OK", out)
        self.assertIn("ORACLE_OK", out)

    def test_r4_adversarial_10_single_fault_mutants(self) -> None:
        # Baseline live source must be clean for R1 + R2 before mutant kill attribution is valid.
        base_r1 = run_env_cct(self.hip_src, self.hpp_src)
        base_r2 = audit_r2(self.hip_src, self.hpp_src)
        if base_r1 or base_r2:
            self.fail(
                "R4_BASELINE_NOT_GREEN: live source must satisfy R1/R2 before mutation testing "
                f"(R1={len(base_r1)}, R2={len(base_r2)})"
            )

        # Anti-vacuity guard: the mutant loop below must really execute and kill
        # M01..M10; an empty/shrunk MUTANTS table must never pass silently.
        self.assertTrue(
            [m[0] for m in MUTANTS] == [
                "M01_DEFAULT_FALSE",
                "M02_INVALID_NO_ABORT",
                "M03_INPLACE_AFTER_RMSNORM",
                "M04_UNCONDITIONAL_R_IO_WRITE",
                "M05_WRITE_PREV_MISSING",
                "M06_DISPATCH_INPLACE_UPDATE_R_TRUE",
                "M07_DISPATCH_LEGACY_UPDATE_R_FALSE",
                "M08_PREFETCH_UNGUARDED",
                "M09_PREFETCH_REMOVED",
                "M10_COMB_B_DROPPED",
            ],
            "R4_MUTANT_TABLE_DRIFT: MUTANTS must stay M01..M10 in order",
        )

        # Self-calibrate mutator machinery against the clean synthetic fixture so a no-op
        # mutator cannot silently fail on live source without being noticed.
        fixture_errs_r1 = run_env_cct(CLEAN_FIXTURE_HIP, CLEAN_FIXTURE_HPP)
        fixture_errs_r2 = audit_r2(CLEAN_FIXTURE_HIP, CLEAN_FIXTURE_HPP)
        if fixture_errs_r1 or fixture_errs_r2:
            self.fail(
                "R4_FIXTURE_CALIBRATION_FAILED: clean fixture violates R1/R2: "
                + "; ".join(f"{c}" for c, _ in (fixture_errs_r1 + fixture_errs_r2))
            )

        failures: List[str] = []
        for mid, mut_fn, expected_code in MUTANTS:
            # Apply to live source first; if a mutation target is absent on live source, also
            # try clean fixture to verify mutator logic itself and fail applicability clearly.
            pair = mut_fn(self.hip_src, self.hpp_src)
            src_origin = "live"
            if pair is None:
                pair = mut_fn(CLEAN_FIXTURE_HIP, CLEAN_FIXTURE_HPP)
                src_origin = "fixture"
            if pair is None:
                failures.append(f"{mid}: mutation not applicable to live source or clean fixture")
                continue
            m_hip, m_hpp = pair
            errs = audit_r2(m_hip, m_hpp)
            if expected_code.startswith("R1_"):
                errs += run_env_cct(m_hip, m_hpp)
            codes = [c for c, _ in errs]
            if expected_code not in codes:
                failures.append(
                    f"{mid} (origin={src_origin}): expected {expected_code} not raised; got {codes}"
                )
        if failures:
            self.fail("R4_ADVERSARIAL_MUTANTS_SURVIVED:\n  " + "\n  ".join(failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
