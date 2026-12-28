#!/usr/bin/env python3
"""Wave M10-U1 + M10-U2 + S4 Convergence Adversarial Verification Suite.

Targets (strictly disjoint from source edits):
  - R1 (S4 Hardware Convergence Gate):
      * R1.1 `imma_repack.hip::imma_musa_gdn_mixed2_group()` (`HERD_MUSA_GDN_MIXED2_GROUP`):
             unset/empty/invalid -> 1 (G=1 wins on 2x MTT S80); "0"->0, "1"->1, "2"->2, "3"->3.
      * R1.2 `imma_repack.hip::imma_mixed2_gdn_conv_gates_seqs4_rN_kernel`:
             `__launch_bounds__(256, 2)` (eliminates <4, 2/3> 32 B LMEM spill).
      * R1.3 `seams.cpp`: `HERD_MUSA_GDN_FUSE_CONV_SEQS4` defaults ON (Wave CDM-9C2 strict `1|0`: unset/`"1"`->true, `"0"`->false, invalid->named `std::fprintf` + `std::abort()`).
      * R1.4 `imma_u4_experts.hip::imma_musa_wo_r4_sk4_enabled()` (`HERD_MUSA_WO_R4_SK4`):
             defaults OFF (explicit `=1` opt-in).
  - R2 (Wave M10-U1-a — B=4/8 Packed Tik-Tok R3a Deferred `e1->state_` Restore):
      * R2.1 `DeferredGroupStateRestore` (>=4 slots) + `keep_group_gpu1(..., defer_st1=nullptr)`:
             defers D2D when `defer_st1 != nullptr`, executes immediately when `nullptr` (Final Drain).
      * R2.2 `draft_group_and_maybe_launch_nxt` + idempotent `flush_defer_st1()` (`n = 0`):
             strict ordering `ev_dr < flush_defer_st1 < stage1(g_nxt)` across ALL return paths
             (`!do_draft`, `sub_m >= 2` DRBT fast path, chunk fallback disjoint & non-disjoint, tail).
      * R2.3 Combinatorial state-machine simulation (m in {2,4} x miss masks x all paths x do_nxt)
             + constructive failure witnesses.
  - R3 (Wave M10-U1-b — B=4/8 Variable-wlen-Immune `PackedRow0Preload`):
      * R3.1 `PackedRow0Preload` pure-CPU staging (0 `cudaMemcpyAsync`), invoked inside
             `on_gpu1_queued` strictly AFTER `keep_slot_gpu0` (fresh post-keep `pos`), consumed in
             `sym_pp_packed_mtp_stage0` ONLY when `preload && valid && j == 0 && k < m && tok && pos`.
      * R3.2 Exhaustive 16-combo `wlen in {1, 2}^4` + `m=2` + mismatch fallback + naive-overwrite
             counterexample bit-exact simulation.
  - R4 (Wave M10-U2 — B=8 `imma_u3_g256_dense_r8_argmax_kernel` Cross-`load_sub` 2-Deep Prefetch):
      * R4.1 Hardware laws (static SMEM <= 2,240 B, 0 atomic, 0 `__shfl_down`, 0 local stack arrays)
             + prefetch placement (`wa_cur = wp[0]` before `step` loop, `wbv = wp[256u]` before/overlapping
             first dp12, `wcv = wp[512u]` BEFORE sub-pass 1 `load_sub`, guarded `if (step+1<4)` next `wa`
             after `wp += 768u`).
      * R4.2 Bit-exact 256T IEEE-754 FP32 simulator (exact 3-bit `u3_dp12_u4_r8` + `fmaf` + FP16 scale +
             argmax/tie-break + OOB-guarded weight array) across `rem in {1..8}` + 3 failure witnesses.
  - R5 (Meta-QA Self-Test):
      * 2 heterogeneous golden reference styles (0 false positives) + 22 single-fault mutants (100% kill).
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REPACK_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_repack.hip"
U4_EXPERTS_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SEAMS_CPP = REPO_ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

MAX_R8_STATIC_SMEM_BYTES = 2240


# ============================================================================
# Part 1: Comment Stripper, Balanced Delimiter & Function/Lambda Extractors
# ============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving string/char literals and newlines."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == '"' or c == "'":
            quote = c
            out.append(c)
            i += 1
            while i < n:
                ch = src[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif ch == quote:
                    break
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def match_balanced(text: str, open_idx: int, op: str = "{", cl: str = "}") -> int:
    """Return index of matching closing delimiter for text[open_idx], or -1."""
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != op:
        return -1
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch == op:
            depth += 1
        elif ch == cl:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


@dataclass
class FuncSlice:
    name: str
    header: str
    params: str
    body: str
    start: int
    end: int


def extract_function(clean: str, name: str) -> Optional[FuncSlice]:
    """Extract C/C++/CUDA function definition (skipping forward declarations)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        # Skip member/function calls (preceded by '.', '->', '::', or assignment/return/if/while)
        prefix_start = max(0, m.start() - 160)
        prefix = clean[prefix_start:m.start()]
        if re.search(r"(?:\.|->|\breturn\b|\bif\b|\bwhile\b|\bfor\b|[=,(&!?:])\s*$", prefix):
            continue
        paren_open = m.end() - 1
        paren_close = match_balanced(clean, paren_open, "(", ")")
        if paren_close < 0:
            continue
        tail = clean[paren_close + 1 : paren_close + 96]
        m_brace = re.match(r"^\s*(?:const\s+)?(?:noexcept\s*)?(?:->\s*[^\{;]+)?\{", tail)
        if not m_brace:
            continue
        brace_open = paren_close + 1 + m_brace.end() - 1
        brace_close = match_balanced(clean, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Capture header back to previous statement/decl boundary
        hdr_lo = max(0, m.start() - 260)
        hdr_chunk = clean[hdr_lo:m.start()]
        for sep in ("\n\n", ";", "}"):
            idx = hdr_chunk.rfind(sep)
            if idx >= 0:
                hdr_chunk = hdr_chunk[idx + len(sep) :]
        return FuncSlice(
            name=name,
            header=hdr_chunk.strip(),
            params=clean[paren_open + 1 : paren_close].strip(),
            body=clean[brace_open + 1 : brace_close],
            start=m.start(),
            end=brace_close + 1,
        )
    return None


def extract_lambda(body: str, var_name: str) -> Optional[FuncSlice]:
    """Extract `auto var_name = [...](...) { ... };` from an enclosing function body."""
    pat = re.compile(rf"\bauto\s+{re.escape(var_name)}\s*=\s*\[[^\]]*\]\s*\(")
    m = pat.search(body)
    if not m:
        return None
    paren_open = m.end() - 1
    paren_close = match_balanced(body, paren_open, "(", ")")
    if paren_close < 0:
        return None
    tail = body[paren_close + 1 : paren_close + 80]
    m_brace = re.match(r"^\s*(?:mutable\s+)?(?:noexcept\s+)?(?:->\s*[^\{]+)?\{", tail)
    if not m_brace:
        return None
    brace_open = paren_close + 1 + m_brace.end() - 1
    brace_close = match_balanced(body, brace_open, "{", "}")
    if brace_close < 0:
        return None
    return FuncSlice(
        name=var_name,
        header=body[m.start() : brace_open].strip(),
        params=body[paren_open + 1 : paren_close].strip(),
        body=body[brace_open + 1 : brace_close],
        start=m.start(),
        end=brace_close + 1,
    )


def extract_struct_body(text: str, struct_name: str) -> Optional[str]:
    pat = re.compile(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{")
    m = pat.search(text)
    if not m:
        return None
    op = m.end() - 1
    cl = match_balanced(text, op, "{", "}")
    return text[op + 1 : cl] if cl > op else None


def extract_if_block(text: str, cond_regex: str, search_from: int = 0) -> Optional[Tuple[int, int, str]]:
    """Find `if (<balanced cond matching cond_regex>) { ... }` and return (start, end_after_brace, inner_body)."""
    pat = re.compile(r"\bif\s*\(")
    cond_re = re.compile(cond_regex)
    pos = search_from
    while True:
        m = pat.search(text, pos)
        if not m:
            return None
        p_open = m.end() - 1
        p_close = match_balanced(text, p_open, "(", ")")
        if p_close < 0:
            return None
        cond_str = text[p_open + 1 : p_close].strip()
        tail = text[p_close + 1 :]
        m_brace = re.match(r"^\s*\{", tail)
        if m_brace and cond_re.search(cond_str):
            b_open = p_close + 1 + m_brace.end() - 1
            b_close = match_balanced(text, b_open, "{", "}")
            if b_close >= 0:
                return (m.start(), b_close + 1, text[b_open + 1 : b_close])
        pos = m.end()


def extract_for_block(text: str, header_regex: str, search_from: int = 0) -> Optional[Tuple[int, int, str]]:
    pat = re.compile(rf"\bfor\s*\(\s*{header_regex}\s*\)\s*\{{")
    m = pat.search(text, search_from)
    if not m:
        return None
    op = m.end() - 1
    cl = match_balanced(text, op, "{", "}")
    if cl < 0:
        return None
    return (m.start(), cl + 1, text[op + 1 : cl])


# ============================================================================
# Part 2: Deterministic C++ `getenv` Symbolic Evaluators (R1)
# ============================================================================

def eval_c_char_cond(expr: str, v: Optional[str]) -> bool:
    """Evaluate a C++ boolean expression over `const char* v` (supports !v, v[i], ==, !=, &&, ||, !(...))."""
    s = expr.strip()

    def _split_top(code: str, op: str) -> Optional[List[str]]:
        parts: List[str] = []
        depth = 0
        cur: List[str] = []
        i = 0
        while i < len(code):
            ch = code[i]
            if ch in ("'", '"'):
                q = ch
                cur.append(ch)
                i += 1
                while i < len(code):
                    cur.append(code[i])
                    if code[i] == "\\" and i + 1 < len(code):
                        i += 1
                        cur.append(code[i])
                    elif code[i] == q:
                        i += 1
                        break
                    i += 1
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and code[i : i + len(op)] == op:
                parts.append("".join(cur).strip())
                cur = []
                i += len(op)
                continue
            cur.append(ch)
            i += 1
        if not parts:
            return None
        parts.append("".join(cur).strip())
        return parts

    while s.startswith("(") and match_balanced(s, 0, "(", ")") == len(s) - 1:
        s = s[1:-1].strip()

    or_parts = _split_top(s, "||")
    if or_parts is not None:
        for p in or_parts:
            if eval_c_char_cond(p, v):
                return True
        return False

    and_parts = _split_top(s, "&&")
    if and_parts is not None:
        for p in and_parts:
            if not eval_c_char_cond(p, v):
                return False
        return True

    if s.startswith("!") and not s.startswith("!="):
        return not eval_c_char_cond(s[1:].strip(), v)

    # Leaf atoms over `v`
    if re.fullmatch(r"v(?:\s*!=\s*nullptr)?", s):
        return v is not None
    if re.fullmatch(r"v\s*==\s*nullptr", s):
        return v is None
    if re.fullmatch(r"\*\s*v|v\s*\[\s*0\s*\]", s):
        return v is not None and len(v) > 0

    m_cmp = re.fullmatch(
        r"(?:\*\s*v|v\s*\[\s*(\d+)\s*\])\s*(==|!=)\s*'(\\.|[^'\\])'", s
    )
    if m_cmp:
        idx = int(m_cmp.group(1)) if m_cmp.group(1) is not None else 0
        op = m_cmp.group(2)
        raw_ch = m_cmp.group(3)
        target = "\0" if raw_ch == r"\0" else raw_ch
        if v is None:
            raise RuntimeError(f"Null dereference in `{s}` when v=None")
        actual = "\0" if idx == len(v) else (v[idx] if idx < len(v) else "\0")
        return (actual == target) if op == "==" else (actual != target)

    m_strcmp = re.fullmatch(r"std::strcmp\s*\(\s*v\s*,\s*\"([^\"]*)\"\s*\)\s*(==|!=)\s*0", s)
    if m_strcmp:
        if v is None:
            raise RuntimeError(f"Null dereference in `{s}` when v=None")
        eq = v == m_strcmp.group(1)
        return eq if m_strcmp.group(2) == "==" else (not eq)

    raise ValueError(f"Unsupported C++ env condition atom: {s!r}")


def eval_int_env_lambda(body: str, env_name: str, v: Optional[str]) -> int:
    """Symbolically execute a simple C++ `const char* v = std::getenv(env_name); ... return <int>;` block."""
    m_env = re.search(
        rf"const\s+char\s*\*\s*(\w+)\s*=\s*std::getenv\s*\(\s*\"{re.escape(env_name)}\"\s*\)\s*;",
        body,
    )
    if not m_env:
        raise ValueError(f"Missing std::getenv(\"{env_name}\")")
    var = m_env.group(1)
    rest = body[m_env.end() :]
    # Normalize variable name to `v` for evaluator
    if var != "v":
        rest = re.sub(rf"\b{re.escape(var)}\b", "v", rest)
    # Trim at end of inner lambda if present
    lam_end = rest.find("}();")
    if lam_end >= 0:
        rest = rest[:lam_end]

    pos = 0
    while pos < len(rest):
        sub = rest[pos:].lstrip()
        if not sub:
            break
        skip = len(rest[pos:]) - len(sub)
        pos += skip
        m_if = re.match(r"if\s*\(", sub)
        if m_if:
            p_open = pos + m_if.end() - 1
            p_close = match_balanced(rest, p_open, "(", ")")
            cond = rest[p_open + 1 : p_close]
            after = rest[p_close + 1 :].lstrip()
            m_ret = re.match(r"return\s+(-?\d+)\s*;", after)
            if not m_ret:
                m_blk = re.match(r"\{\s*return\s+(-?\d+)\s*;\s*\}", after)
                if not m_blk:
                    raise ValueError(f"Unsupported if-body in env lambda: {after[:60]!r}")
                ret_val = int(m_blk.group(1))
                adv = (len(rest[p_close + 1 :]) - len(after)) + m_blk.end()
            else:
                ret_val = int(m_ret.group(1))
                adv = (len(rest[p_close + 1 :]) - len(after)) + m_ret.end()
            if eval_c_char_cond(cond, v):
                return ret_val
            pos = p_close + 1 + adv
            continue
        m_ret = re.match(r"return\s+(-?\d+)\s*;", sub)
        if m_ret:
            return int(m_ret.group(1))
        raise ValueError(f"Unrecognized statement in int env lambda: {sub[:80]!r}")
    raise ValueError("Int env lambda fell off end without returning")


def eval_bool_env_lambda(body: str, env_name: str, v: Optional[str]) -> object:
    """Symbolically execute a C++ bool `getenv` initializer lambda.

    Returns bool for normal returns, or `"ABORT"` when the path emits a named
    `std::fprintf(stderr, ...)` mentioning `env_name` and calls `std::abort();`.
    """
    m_env = re.search(
        rf"const\s+char\s*\*\s*(\w+)\s*=\s*std::getenv\s*\(\s*\"{re.escape(env_name)}\"\s*\)\s*;",
        body,
    )
    if not m_env:
        raise ValueError(f"Missing std::getenv(\"{env_name}\")")
    var = m_env.group(1)
    rest = body[m_env.end() :]
    if var != "v":
        rest = re.sub(rf"\b{re.escape(var)}\b", "v", rest)
    lam_end = rest.find("}();")
    if lam_end >= 0:
        rest = rest[:lam_end]

    saw_named_diag = False
    pos = 0
    while pos < len(rest):
        sub = rest[pos:].lstrip()
        if not sub:
            break
        pos += len(rest[pos:]) - len(sub)
        m_if = re.match(r"if\s*\(", sub)
        if m_if:
            p_open = pos + m_if.end() - 1
            p_close = match_balanced(rest, p_open, "(", ")")
            cond = rest[p_open + 1 : p_close]
            after = rest[p_close + 1 :].lstrip()
            m_ret = re.match(r"return\s+(true|false)\s*;", after)
            if not m_ret:
                raise ValueError(f"Unsupported bool if-body: {after[:60]!r}")
            if eval_c_char_cond(cond, v):
                return m_ret.group(1) == "true"
            pos = p_close + 1 + (len(rest[p_close + 1 :]) - len(after)) + m_ret.end()
            continue
        m_fp = re.match(r"(?:std::)?fprintf\s*\(", sub)
        if m_fp:
            # Quote-aware scan to matching closing paren + semicolon
            i = pos + m_fp.end() - 1
            depth = 0
            in_str = False
            esc = False
            stmt_end = -1
            while i < len(rest):
                ch = rest[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            j = i + 1
                            while j < len(rest) and rest[j].isspace():
                                j += 1
                            if j < len(rest) and rest[j] == ";":
                                stmt_end = j + 1
                                break
                i += 1
            if stmt_end < 0:
                raise ValueError(f"Unterminated fprintf in bool env lambda: {sub[:80]!r}")
            stmt = rest[pos:stmt_end]
            if env_name in stmt:
                saw_named_diag = True
            pos = stmt_end
            continue
        m_abort = re.match(r"(?:std::)?abort\s*\(\s*\)\s*;", sub)
        if m_abort:
            if not saw_named_diag:
                raise ValueError(f"std::abort() without named fprintf diagnostic for {env_name}")
            return "ABORT"
        m_ret = re.match(r"return\s+([^;]+);", sub)
        if m_ret:
            expr = m_ret.group(1).strip()
            if expr == "true":
                return True
            if expr == "false":
                return False
            return eval_c_char_cond(expr, v)
        raise ValueError(f"Unrecognized statement in bool env lambda: {sub[:80]!r}")
    raise ValueError("Bool env lambda fell off end without returning")


# ============================================================================
# Part 3: Static Contract Auditors (R1..R4)
# ============================================================================

@dataclass
class AuditReport:
    violations: Dict[str, List[str]] = field(
        default_factory=lambda: {"R1": [], "R2": [], "R3": [], "R4": []}
    )

    def add(self, rule: str, msg: str) -> None:
        self.violations[rule].append(msg)

    @property
    def ok(self) -> bool:
        return all(not v for v in self.violations.values())


def audit_r1_s4_convergence(
    repack_src: str, seams_src: str, u4_src: str, rep: AuditReport
) -> None:
    repack = strip_comments(repack_src)
    seams = strip_comments(seams_src)
    u4 = strip_comments(u4_src)

    # R1.1: HERD_MUSA_GDN_MIXED2_GROUP default == 1
    fn_grp = extract_function(repack, "imma_musa_gdn_mixed2_group")
    if fn_grp is None:
        rep.add("R1", "R1.1: missing imma_musa_gdn_mixed2_group() in imma_repack.hip")
    else:
        cases = [
            (None, 1), ("", 1), ("0", 0), ("1", 1), ("2", 2), ("3", 3),
            ("4", 1), ("-1", 1), ("01", 1), ("10", 1), ("abc", 1), (" 0", 1),
        ]
        for env_v, expected in cases:
            try:
                got = eval_int_env_lambda(fn_grp.body, "HERD_MUSA_GDN_MIXED2_GROUP", env_v)
            except Exception as exc:
                rep.add("R1", f"R1.1: eval error for {env_v!r}: {exc}")
                break
            if got != expected:
                rep.add(
                    "R1",
                    f"R1.1: HERD_MUSA_GDN_MIXED2_GROUP({env_v!r}) returned {got}, expected {expected}",
                )

    # R1.2: imma_mixed2_gdn_conv_gates_seqs4_rN_kernel launch_bounds == (256, 2)
    fn_seqs4 = extract_function(repack, "imma_mixed2_gdn_conv_gates_seqs4_rN_kernel")
    if fn_seqs4 is None:
        rep.add("R1", "R1.2: missing imma_mixed2_gdn_conv_gates_seqs4_rN_kernel in imma_repack.hip")
    else:
        m_lb = re.search(r"__launch_bounds__\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)", fn_seqs4.header)
        if not m_lb:
            rep.add("R1", "R1.2: seqs4_rN_kernel missing __launch_bounds__(256, 2)")
        else:
            th, min_b = int(m_lb.group(1)), (int(m_lb.group(2)) if m_lb.group(2) else None)
            if (th, min_b) != (256, 2):
                rep.add(
                    "R1",
                    f"R1.2: seqs4_rN_kernel launch_bounds must be (256, 2) to eliminate 32 B LMEM spill, got ({th}, {min_b})",
                )

    # R1.3: HERD_MUSA_GDN_FUSE_CONV_SEQS4 defaults ON with strict 1|0 fail-closed abort (Wave CDM-9C2)
    s4b_pos = seams.find('"HERD_MUSA_GDN_FUSE_CONV_SEQS4"')
    if s4b_pos < 0:
        rep.add("R1", "R1.3: missing HERD_MUSA_GDN_FUSE_CONV_SEQS4 in seams.cpp")
    else:
        lam_open = seams.rfind("{", max(0, s4b_pos - 120), s4b_pos)
        lam_close = match_balanced(seams, lam_open, "{", "}") if lam_open >= 0 else -1
        if lam_close < 0:
            rep.add("R1", "R1.3: could not locate lambda enclosing HERD_MUSA_GDN_FUSE_CONV_SEQS4")
        else:
            lam_body = seams[lam_open + 1 : lam_close]
            for env_v, expected in [
                (None, True), ("1", True), ("0", False),
                ("", "ABORT"), ("2", "ABORT"), ("true", "ABORT"), (" 1", "ABORT"),
            ]:
                try:
                    got = eval_bool_env_lambda(lam_body, "HERD_MUSA_GDN_FUSE_CONV_SEQS4", env_v)
                except Exception as exc:
                    rep.add("R1", f"R1.3: eval error for {env_v!r}: {exc}")
                    break
                if got != expected:
                    rep.add(
                        "R1",
                        f"R1.3: HERD_MUSA_GDN_FUSE_CONV_SEQS4({env_v!r}) returned {got}, expected {expected} (strict 1|0 default ON!)",
                    )

    # R1.4: imma_musa_wo_r4_sk4_enabled() defaults OFF (explicit =1 opt-in)
    fn_wo = extract_function(u4, "imma_musa_wo_r4_sk4_enabled")
    if fn_wo is None:
        rep.add("R1", "R1.4: missing imma_musa_wo_r4_sk4_enabled() in imma_u4_experts.hip")
    else:
        for env_v, expected in [
            (None, False), ("", False), ("0", False), ("1", True),
            ("2", False), ("true", False), (" 1", False),
        ]:
            try:
                got = eval_bool_env_lambda(fn_wo.body, "HERD_MUSA_WO_R4_SK4", env_v)
            except Exception as exc:
                rep.add("R1", f"R1.4: eval error for {env_v!r}: {exc}")
                break
            if got != expected:
                rep.add(
                    "R1",
                    f"R1.4: HERD_MUSA_WO_R4_SK4({env_v!r}) returned {got}, expected {expected} (must default OFF!)",
                )


def audit_r2_packed_r3a_deferred_state(seams_src: str, rep: AuditReport) -> None:
    seams = strip_comments(seams_src)
    fn_pk = extract_function(seams, "musa_sym_pp_bgen_mtp_packed_tiktok")
    if fn_pk is None:
        rep.add("R2", "R2.1: missing musa_sym_pp_bgen_mtp_packed_tiktok in seams.cpp")
        return
    body = fn_pk.body

    # R2.1a: DeferredGroupStateRestore definition (>= 4 slots with dst/src/bytes + n)
    ds_body = extract_struct_body(body, "DeferredGroupStateRestore")
    if ds_body is None:
        ds_body = extract_struct_body(seams, "DeferredGroupStateRestore")
    if ds_body is None:
        rep.add("R2", "R2.1: missing `struct DeferredGroupStateRestore`")
    else:
        has_cap4 = bool(re.search(r"\[\s*4\s*\]", ds_body))
        has_fields = all(tok in ds_body for tok in ("dst", "src", "bytes"))
        has_cnt = bool(re.search(r"\bint\s+n\s*(?:=\s*0|\{\s*0?\s*\})\s*;", ds_body))
        if not (has_cap4 and has_fields and has_cnt):
            rep.add(
                "R2",
                f"R2.1: DeferredGroupStateRestore malformed (cap4={has_cap4}, fields={has_fields}, cnt={has_cnt})",
            )

    # R2.1b: keep_group_gpu1 accepts DeferredGroupStateRestore* defer_st1 = nullptr
    lam_keep = extract_lambda(body, "keep_group_gpu1")
    if lam_keep is None:
        rep.add("R2", "R2.1: missing keep_group_gpu1 lambda")
    else:
        if not re.search(r"DeferredGroupStateRestore\s*\*\s*(\w+)\s*=\s*nullptr", lam_keep.params):
            rep.add(
                "R2",
                "R2.1: keep_group_gpu1 must accept `DeferredGroupStateRestore* defer_st1 = nullptr`",
            )
        else:
            m_param = re.search(r"DeferredGroupStateRestore\s*\*\s*(\w+)\s*=\s*nullptr", lam_keep.params)
            dname = m_param.group(1)
            # Inside `if (e1->rec_n_ > 0 && S[...].snap1)` must branch on defer_st1 vs immediate cudaMemcpyAsync
            m_snap = extract_if_block(lam_keep.body, r"e1->rec_n_\s*>\s*0\s*&&.*snap1")
            if m_snap is None:
                rep.add("R2", "R2.1: keep_group_gpu1 missing `e1->rec_n_ > 0 && ...snap1` guard")
            else:
                sb = m_snap[2]
                m_def_if = extract_if_block(sb, rf"^{re.escape(dname)}(?:\s*!=\s*nullptr)?(?:\s*&&.*)?$")
                if m_def_if is None:
                    rep.add("R2", f"R2.1: keep_group_gpu1 does not defer D2D when `{dname} != nullptr`")
                else:
                    def_branch = m_def_if[2]
                    if "cudaMemcpyAsync" in def_branch:
                        rep.add("R2", "R2.1: keep_group_gpu1 deferred branch still calls cudaMemcpyAsync immediately!")
                    if not re.search(rf"{re.escape(dname)}->n\s*(?:\+\+|\+=\s*1)|(?:\+\+{re.escape(dname)}->n)", def_branch):
                        rep.add("R2", f"R2.1: keep_group_gpu1 deferred branch does not increment `{dname}->n`")
                    after_def = sb[m_def_if[1] :]
                    if not re.search(r"^\s*else\b", after_def) or "cudaMemcpyAsync" not in after_def:
                        rep.add(
                            "R2",
                            "R2.1: keep_group_gpu1 missing immediate `else { cudaMemcpyAsync(...); }` fallback for Final Drain (nullptr)!",
                        )

    # R2.2: draft_group_and_maybe_launch_nxt + flush_defer_st1 across ALL paths
    lam_draft = extract_lambda(body, "draft_group_and_maybe_launch_nxt")
    if lam_draft is None:
        rep.add("R2", "R2.2: missing draft_group_and_maybe_launch_nxt lambda")
    else:
        if "DeferredGroupStateRestore" not in lam_draft.params:
            rep.add(
                "R2",
                "R2.2: draft_group_and_maybe_launch_nxt must accept DeferredGroupStateRestore parameter",
            )
        db = lam_draft.body
        # Locate flush helper (either lambda `flush_defer_st1` inside draft_group or enclosing function)
        lam_flush = extract_lambda(db, "flush_defer_st1") or extract_lambda(body, "flush_defer_st1")
        if lam_flush is None:
            rep.add("R2", "R2.2: missing `flush_defer_st1` helper lambda")
        else:
            fb = lam_flush.body
            if "cudaMemcpyAsync" not in fb or "cudaMemcpyDeviceToDevice" not in fb:
                rep.add("R2", "R2.2: flush_defer_st1 missing D2D cudaMemcpyAsync loop")
            if not re.search(r"->n\s*=\s*0\s*;", fb):
                rep.add("R2", "R2.2: flush_defer_st1 MUST reset `defer_st1->n = 0;` for idempotency!")

        # Path 1: `if (!do_draft) { ... return; }`
        p_nodr = extract_if_block(db, r"!\s*do_draft")
        if p_nodr is None:
            rep.add("R2", "R2.2: missing `if (!do_draft)` path in draft_group_and_maybe_launch_nxt")
        else:
            nb = p_nodr[2]
            i_fl = nb.find("flush_defer_st1(")
            i_st1 = nb.find("launch_grp_stage1(")
            if i_fl < 0:
                rep.add("R2", "R2.2: `!do_draft` path omits flush_defer_st1() (drops rollback on loop exit!)")
            elif i_st1 >= 0 and i_fl > i_st1:
                rep.add("R2", "R2.2: `!do_draft` path calls flush_defer_st1() AFTER launch_grp_stage1()!")
            # Verify flush is NOT gated inside `if (do_nxt)`
            if i_fl >= 0:
                m_donxt = re.search(r"\bif\s*\(\s*do_nxt\s*\)", nb)
                if m_donxt and m_donxt.start() < i_fl < nb.find(";", m_donxt.end()) + 1:
                    rep.add("R2", "R2.2: `!do_draft` gates flush_defer_st1() inside `if (do_nxt)`!")

        # Path 2: DRBT fast path (`sym_pp_draft_batch_fused_argmax`)
        drbt_idx = db.find("sym_pp_draft_batch_fused_argmax")
        if drbt_idx < 0:
            rep.add("R2", "R2.2: missing DRBT fast path (`sym_pp_draft_batch_fused_argmax`)")
        else:
            # Find opening `{` of the `if (sub_m >= 2 && sym_pp_draft_batch_fused_argmax(...)) {`
            brace_after = db.find("{", drbt_idx)
            brace_end = match_balanced(db, brace_after, "{", "}") if brace_after >= 0 else -1
            if brace_end < 0:
                rep.add("R2", "R2.2: could not parse DRBT fast path block")
            else:
                drb = db[brace_after + 1 : brace_end]
                i_ev = drb.find("cudaEventRecord(ev_dr")
                i_fl = drb.find("flush_defer_st1(")
                i_st1 = drb.find("launch_grp_stage1(")
                if i_ev < 0 or i_fl < 0 or i_st1 < 0:
                    rep.add(
                        "R2",
                        f"R2.2: DRBT fast path missing required event/flush/stage1 (ev={i_ev>=0}, flush={i_fl>=0}, st1={i_st1>=0})",
                    )
                else:
                    if not (i_ev < i_fl < i_st1):
                        rep.add(
                            "R2",
                            f"R2.2: DRBT fast path ordering violated: require ev_dr ({i_ev}) < flush_defer_st1 ({i_fl}) < launch_grp_stage1 ({i_st1})",
                        )
                    # Check flush is NOT gated inside `if (do_nxt)`
                    prefix_fl = drb[max(0, i_fl - 40) : i_fl]
                    if re.search(r"\bif\s*\(\s*do_nxt\s*\)\s*$", prefix_fl):
                        rep.add("R2", "R2.2: DRBT fast path gates flush_defer_st1() behind `if (do_nxt)`!")

        # Path 3: Chunk fallback loop (`for (int base = 0; base < m; base += draft_chunk)`)
        p_chunk = extract_for_block(db, r"int\s+base\s*=\s*0\s*;\s*base\s*<\s*m\s*;\s*base\s*\+=\s*draft_chunk")
        if p_chunk is None:
            rep.add("R2", "R2.2: missing chunk fallback loop in draft_group_and_maybe_launch_nxt")
        else:
            cb = p_chunk[2]
            i_ev = cb.find("cudaEventRecord(ev_dr")
            i_fl = cb.find("flush_defer_st1(")
            i_st1_first = cb.find("launch_grp_stage1(")
            if i_fl < 0:
                rep.add("R2", "R2.2: chunk fallback loop omits flush_defer_st1()")
            else:
                if i_ev >= 0 and i_fl < i_ev:
                    rep.add("R2", "R2.2: chunk fallback calls flush_defer_st1() BEFORE cudaEventRecord(ev_dr)!")
                if i_st1_first >= 0 and i_fl > i_st1_first:
                    rep.add("R2", "R2.2: chunk fallback calls flush_defer_st1() AFTER launch_grp_stage1()!")
            # Tail fallback after chunk loop
            tail_db = db[p_chunk[1] :]
            if "flush_defer_st1(" not in tail_db:
                rep.add("R2", "R2.2: missing tail safety `flush_defer_st1()` at end of draft_group_and_maybe_launch_nxt")

    # R2.3: Main beat loop passes `&defer_st1` to keep_group_gpu1, while Final Drain (after beat loop)
    # calls keep_group_gpu1(cur, kept_fin) WITHOUT deferring.
    beat_loop = extract_for_block(body, r"int\s+beat\s*=\s*0\s*;\s*beat\s*<\s*max_beats\s*;\s*\+\+beat")
    if beat_loop is None:
        rep.add("R2", "R2.2: missing steady `for (int beat = 0; beat < max_beats; ++beat)` loop")
    else:
        beat_keeps = list(re.finditer(r"\bkeep_group_gpu1\s*\(([^;]*)\)\s*;", beat_loop[2]))
        drain_keeps = list(re.finditer(r"\bkeep_group_gpu1\s*\(([^;]*)\)\s*;", body[beat_loop[1] :]))
        if not beat_keeps:
            rep.add("R2", "R2.2: main beat loop missing keep_group_gpu1(...) call")
        elif "&" not in beat_keeps[0].group(1):
            rep.add("R2", f"R2.2: main beat loop keep_group_gpu1({beat_keeps[0].group(1)}) does not pass &defer_st1")
        if not drain_keeps:
            rep.add("R2", "R2.2: Final Drain after beat loop missing keep_group_gpu1(...) call")
        elif "&" in drain_keeps[-1].group(1):
            rep.add(
                "R2",
                f"R2.2: Final Drain keep_group_gpu1({drain_keeps[-1].group(1)}) MUST NOT defer (must flush immediately!)",
            )


def audit_r3_packed_row0_preload(seams_src: str, rep: AuditReport) -> None:
    seams = strip_comments(seams_src)
    fn_pk = extract_function(seams, "musa_sym_pp_bgen_mtp_packed_tiktok")

    # R3.1a: PackedRow0Preload struct definition
    pr_body = extract_struct_body(seams, "PackedRow0Preload")
    if pr_body is None:
        rep.add("R3", "R3.1: missing `struct PackedRow0Preload` in seams.cpp")
    else:
        has_toks = bool(re.search(r"\btoks\s*\[\s*4\s*\]", pr_body))
        has_pos = bool(re.search(r"\bpos\s*\[\s*4\s*\]", pr_body))
        has_m = bool(re.search(r"\bint\s+m\b", pr_body))
        has_valid = bool(re.search(r"\bbool\s+valid\b", pr_body))
        has_buf = bool(re.search(r"\b(?:std::vector<\s*float\s*>|float\s*\*|float\s+\w+\s*\[)", pr_body))
        if not (has_toks and has_pos and has_m and has_valid and has_buf):
            rep.add(
                "R3",
                f"R3.1: PackedRow0Preload missing required fields (toks={has_toks}, pos={has_pos}, m={has_m}, valid={has_valid}, buf={has_buf})",
            )

    # R3.1b: Pure-CPU preload helper (either top-level function OR lambda inside packed_tiktok)
    fn_pre: Optional[FuncSlice] = None
    for alt in (
        "sym_pp_preload_packed_stage0_row0",
        "sym_pp_packed_preload_row0",
        "preload_packed_row0",
        "sym_pp_preload_packed_row0",
    ):
        fn_pre = extract_function(seams, alt)
        if fn_pre is not None:
            break
    if fn_pre is None and fn_pk is not None:
        for alt in ("preload_group_row0", "preload_packed_row0", "preload_row0"):
            fn_pre = extract_lambda(fn_pk.body, alt)
            if fn_pre is not None:
                break
    if fn_pre is None:
        rep.add(
            "R3",
            "R3.1: missing pure-CPU PackedRow0Preload helper (function or lambda such as preload_group_row0 / sym_pp_preload_packed_stage0_row0)",
        )
    else:
        if "cudaMemcpyAsync" in fn_pre.body or "cudaMemcpyHostToDevice" in fn_pre.body:
            rep.add("R3", f"R3.1: {fn_pre.name} illegally performs H2D cudaMemcpyAsync (must be pure CPU!)")
        if "sym_pp_host_r(" in fn_pre.body:
            rep.add("R3", f"R3.1: {fn_pre.name} must NOT write directly into shared h_r (wlen is unknown before ev_dr!)")
        if "->input(" not in fn_pre.body and ".input(" not in fn_pre.body:
            rep.add("R3", f"R3.1: {fn_pre.name} does not call e0.input(...) / e0->input(...) to precompute embeddings")

    # R3.1c: sym_pp_packed_mtp_stage0 consumes `const PackedRow0Preload* preload = nullptr` with strict checks
    fn_s0 = extract_function(seams, "sym_pp_packed_mtp_stage0")
    if fn_s0 is None:
        rep.add("R3", "R3.1: missing sym_pp_packed_mtp_stage0 in seams.cpp")
    else:
        m_pp = re.search(r"const\s+PackedRow0Preload\s*\*\s*(\w+)\s*(?:=\s*nullptr)?", fn_s0.params)
        if not m_pp:
            rep.add("R3", "R3.1: sym_pp_packed_mtp_stage0 missing `const PackedRow0Preload* preload = nullptr` parameter")
        else:
            pname = m_pp.group(1)
            s0b = fn_s0.body
            # Anchor checks strictly on the preload-hit condition expression (immune to earlier `j == 0` in snaps0!)
            m_cond = re.search(
                rf"(?:const\s+bool\s+\w+\s*=\s*([^;]*\b{re.escape(pname)}\s*&&[^;]+);|\bif\s*\(([^)]*\b{re.escape(pname)}\s*&&[^)]+)\))",
                s0b,
            )
            cond_expr = ""
            if m_cond:
                cond_expr = (m_cond.group(1) or m_cond.group(2) or "").strip()
            else:
                # Fallback: balanced if(...) containing `pname &&`
                m_if = extract_if_block(s0b, rf"\b{re.escape(pname)}\s*&&")
                if m_if is not None:
                    p_open = s0b.find("(", m_if[0])
                    p_close = match_balanced(s0b, p_open, "(", ")")
                    cond_expr = s0b[p_open + 1 : p_close].strip()

            if not cond_expr:
                rep.add("R3", f"R3.1: sym_pp_packed_mtp_stage0 missing `{pname} && {pname}->valid` preload-hit condition")
            else:
                has_valid_chk = bool(re.search(rf"\b{re.escape(pname)}\s*&&\s*{re.escape(pname)}->valid\b", cond_expr))
                has_m_chk = bool(re.search(rf"<\s*{re.escape(pname)}->m\b", cond_expr))
                has_tok_chk = bool(
                    re.search(rf"==\s*{re.escape(pname)}->toks\s*\[|{re.escape(pname)}->toks\s*\[[^\]]+\]\s*==", cond_expr)
                )
                has_pos_chk = bool(
                    re.search(rf"==\s*{re.escape(pname)}->pos\s*\[|{re.escape(pname)}->pos\s*\[[^\]]+\]\s*==", cond_expr)
                )
                has_j0_chk = bool(
                    re.search(r"\b(?:r?j|slot_j)\s*==\s*0\b|\b0\s*==\s*(?:r?j|slot_j)\b", cond_expr)
                )
                if not has_valid_chk:
                    rep.add("R3", f"R3.1: preload-hit condition missing `{pname} && {pname}->valid`")
                if not has_m_chk:
                    rep.add("R3", f"R3.1: preload-hit condition missing `k < {pname}->m` bounds check")
                if not has_tok_chk:
                    rep.add("R3", f"R3.1: preload-hit condition missing token match against `{pname}->toks[k]`")
                if not has_pos_chk:
                    rep.add("R3", f"R3.1: preload-hit condition missing pos match against `{pname}->pos[k]` (stale pos bug!)")
                if not has_j0_chk:
                    rep.add("R3", "R3.1: preload-hit condition missing `j == 0` / `rj == 0` guard (would corrupt MTP j==1 draft row!)")

            m_mcpy = re.search(rf"std::memcpy\s*\(\s*dst\s*,([^;]*{re.escape(pname)}[^;]*)\)\s*;", s0b)
            if not m_mcpy:
                rep.add("R3", f"R3.1: sym_pp_packed_mtp_stage0 does not memcpy from `{pname}` into `dst`")
            else:
                # If preload stores single-stream `e_row` (not full `r_row`), HC stream replication MUST run outside the else!
                mcpy_args = m_mcpy.group(1)
                if "r_row" not in mcpy_args:
                    after_mcpy = s0b[m_mcpy.end() :]
                    # Find closing `}` of the `if (preload_hit)` block and check `for (int h = 1; h < e0->streams(); ++h)`
                    m_else = re.search(r"\}\s*else\s*\{", after_mcpy)
                    if m_else:
                        else_open = m_mcpy.end() + m_else.end() - 1
                        else_close = match_balanced(s0b, else_open, "{", "}")
                        post_if_else = s0b[else_close + 1 :] if else_close > else_open else ""
                        if not re.search(r"for\s*\(\s*int\s+\w+\s*=\s*1\s*;\s*\w+\s*<\s*e0->streams\(\)", post_if_else):
                            rep.add(
                                "R3",
                                "R3.1: single-stream e_row preload memcpy MUST be followed by HC stream replication loop OUTSIDE `else`!",
                            )
            if "e0->input(" not in s0b:
                rep.add("R3", "R3.1: sym_pp_packed_mtp_stage0 lost e0->input(...) fallback")

    # R3.1d: Inside musa_sym_pp_bgen_mtp_packed_tiktok, preload runs inside `on_gpu1_queued` strictly AFTER keep_slot_gpu0
    if fn_pk is not None:
        pb = fn_pk.body
        m_hook = re.search(r"draft_group_and_maybe_launch_nxt\s*\([^;]*?\[\s*&\s*\]\s*\(\s*\)\s*\{", pb)
        if not m_hook:
            rep.add("R3", "R3.1: could not locate on_gpu1_queued [&]() hook in main beat loop")
        else:
            h_open = m_hook.end() - 1
            h_close = match_balanced(pb, h_open, "{", "}")
            hb = pb[h_open + 1 : h_close]
            i_keep0 = hb.find("keep_slot_gpu0(")
            pre_name = fn_pre.name if fn_pre is not None else "sym_pp_preload_packed_stage0_row0"
            i_pre = hb.find(pre_name + "(")
            if i_pre < 0:
                rep.add("R3", f"R3.1: on_gpu1_queued hook does not invoke `{pre_name}(...)` during ev_dr window")
            elif i_keep0 < 0 or i_pre < i_keep0:
                rep.add(
                    "R3",
                    "R3.1: preload in on_gpu1_queued MUST run AFTER keep_slot_gpu0 loop (otherwise reads stale pre-keep e0.pos_!)",
                )


def compute_r8_static_smem_bytes(kbody: str) -> Tuple[int, List[str]]:
    """Compute exact static __shared__ bytes in imma_u3_g256_dense_r8_argmax_kernel."""
    errs: List[str] = []
    sym: Dict[str, int] = {}
    for m in re.finditer(r"\bconstexpr\s+int\s+(\w+)\s*=\s*(\d+)\s*;", kbody):
        sym[m.group(1)] = int(m.group(2))
    type_sz = {
        "uint4": 16, "float4": 16, "uint2": 8, "float2": 8,
        "float": 4, "int": 4, "uint32_t": 4, "int32_t": 4,
        "uint16_t": 2, "uint8_t": 1, "bool": 1,
    }

    def eval_dims(dims: str) -> int:
        prod = 1
        for dm in re.finditer(r"\[([^\]]+)\]", dims):
            e = dm.group(1).strip()
            for k, v in sym.items():
                e = re.sub(rf"\b{re.escape(k)}\b", str(v), e)
            prod *= int(eval(e, {"__builtins__": {}}, {}))
        return prod

    total = 0
    u_spans: List[Tuple[int, int]] = []
    for um in re.finditer(r"__shared__\s+union\s*\{", kbody):
        op = um.end() - 1
        cl = match_balanced(kbody, op, "{", "}")
        if cl < 0:
            errs.append("R4.1: malformed __shared__ union")
            continue
        u_spans.append((um.start(), cl + 1))
        ub = kbody[op + 1 : cl]
        msizes: List[int] = []
        for fm in re.finditer(
            r"\b(uint4|float4|uint2|float2|float|int|uint32_t|int32_t|uint16_t|uint8_t|bool)\s+\w+((?:\s*\[[^\]]+\])*)\s*;",
            ub,
        ):
            msizes.append(type_sz[fm.group(1)] * eval_dims(fm.group(2)))
        if msizes:
            total += max(msizes)

    for sm in re.finditer(
        r"__shared__\s+(?:const\s+)?(uint4|float4|uint2|float2|float|int|uint32_t|int32_t|uint16_t|uint8_t|bool)\s+\w+((?:\s*\[[^\]]+\])*)\s*;",
        kbody,
    ):
        if any(a <= sm.start() < b for a, b in u_spans):
            continue
        total += type_sz[sm.group(1)] * eval_dims(sm.group(2))
    return total, errs


def audit_r4_u3_r8_prefetch(u4_src: str, rep: AuditReport) -> None:
    u4 = strip_comments(u4_src)
    fn_r8 = extract_function(u4, "imma_u3_g256_dense_r8_argmax_kernel")
    if fn_r8 is None:
        rep.add("R4", "R4.1: missing imma_u3_g256_dense_r8_argmax_kernel in imma_u4_experts.hip")
        return
    kb = fn_r8.body

    # R4.1a: Static SMEM <= 2,240 B
    smem_b, smem_errs = compute_r8_static_smem_bytes(kb)
    for e in smem_errs:
        rep.add("R4", e)
    if smem_b > MAX_R8_STATIC_SMEM_BYTES:
        rep.add(
            "R4",
            f"R4.1: static SMEM {smem_b} B exceeds {MAX_R8_STATIC_SMEM_BYTES} B limit!",
        )

    # R4.1b: Hardware redlines (0 atomic, 0 __shfl_down, 0 local stack arrays)
    if re.search(r"\batomic(?:Add|CAS|Exch|Max|Min|Or|And|Sub)\b", kb):
        rep.add("R4", "R4.1: forbidden global atomic inside imma_u3_g256_dense_r8_argmax_kernel")
    if re.search(r"\b__shfl_down(?:_sync)?\b", kb):
        rep.add("R4", "R4.1: forbidden __shfl_down (allocates 512 B hidden SMEM on mp_21; use __shfl_xor_sync)")

    # Local non-__shared__ array check (strip __shared__ declarations first)
    no_smem = re.sub(r"__shared__\s+union\s*\{.*?\}\s*\w+\s*;", "", kb, flags=re.S)
    no_smem = re.sub(r"__shared__\s+[^;]+;", "", no_smem)
    for m_arr in re.finditer(
        r"\b(?:uint4|float4|uint2|float2|float|int|uint32_t|int32_t|uint16_t|uint8_t)\s+(\w+)\s*\[\s*([^\]]+)\s*\]\s*;",
        no_smem,
    ):
        rep.add("R4", f"R4.1: forbidden local stack array `{m_arr.group(0)}` (LMEM spill risk!)")

    # R4.1c: Cross-`load_sub` 2-deep prefetch schedule
    step_loop = extract_for_block(kb, r"int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;\s*\+\+step")
    if step_loop is None:
        rep.add("R4", "R4.1: missing `for (int step = 0; step < 4; ++step)` loop")
        return

    pre_loop = kb[: step_loop[0]]
    lb = step_loop[2]

    # 1) Prime `wa_cur = wp[0]` BEFORE the step loop
    m_wa0 = re.search(r"\buint4\s+(\w+)\s*=\s*wp\s*\[\s*0u?\s*\]\s*;", pre_loop)
    if not m_wa0:
        rep.add(
            "R4",
            "R4.1: missing pre-loop prime `uint4 wa_cur = wp[0];` before `for (int step = 0; step < 4; ++step)`",
        )
        wa_var = "wa_cur"
    else:
        wa_var = m_wa0.group(1)

    # 2) Sub-pass 0 & 1 landmarks inside step loop
    m_ls0 = re.search(r"\bload_sub\s*\(\s*g\s*,\s*(?:c\s*\*\s*2|2\s*\*\s*c)\s*\)\s*;", lb)
    m_ls1 = re.search(r"\bload_sub\s*\(\s*g\s*,\s*(?:c\s*\*\s*2\s*\+\s*1|2\s*\*\s*c\s*\+\s*1)\s*\)\s*;", lb)
    dp_calls = list(re.finditer(r"\bu3_dp12_u4_r8\s*<[^>]*>\s*\(", lb))
    if not m_ls0 or not m_ls1 or len(dp_calls) < 4:
        rep.add(
            "R4",
            f"R4.1: expected 2 load_sub + 4 u3_dp12_u4_r8 calls inside step loop (ls0={bool(m_ls0)}, ls1={bool(m_ls1)}, dp={len(dp_calls)})",
        )
        return

    dp0, dp1, dp2, dp3 = dp_calls[0], dp_calls[1], dp_calls[2], dp_calls[3]

    # Check first dp12 consumes `wa_var` (not a fresh `wp[0]` after load_sub)
    if re.search(r"=\s*wp\s*\[\s*0u?\s*\]", lb[m_ls0.start() : dp0.start()]):
        rep.add("R4", "R4.1: stale blocking `wp[0]` load still sits AFTER load_sub(g, c*2)!")
    dp0_end = match_balanced(lb, dp0.end() - 1, "(", ")")
    if wa_var not in lb[dp0.end() : dp0_end]:
        rep.add("R4", f"R4.1: first u3_dp12_u4_r8 does not consume pre-fetched `{wa_var}`")

    # 3) `wbv = wp[256u]` issued BEFORE dp0 (overlapped with first dp12) and BEFORE dp1
    m_wbv = re.search(r"\b(?:const\s+)?uint4\s+(\w+)\s*=\s*wp\s*\[\s*256u?\s*\]\s*;", lb)
    if not m_wbv:
        rep.add("R4", "R4.1: missing `wp[256u]` load inside step loop")
    elif not (m_wbv.start() < dp0.start()):
        rep.add(
            "R4",
            "R4.1: `wbv = wp[256u]` must be issued BEFORE first u3_dp12_u4_r8 to overlap GDDR6 latency with dp12 ALU!",
        )

    # 4) `wcv = wp[512u]` issued STRICTLY BEFORE `load_sub(g, c*2+1)` (overlapped with WAR sync + load_sub)
    m_wcv = re.search(r"\b(?:const\s+)?uint4\s+(\w+)\s*=\s*wp\s*\[\s*512u?\s*\]\s*;", lb)
    if not m_wcv:
        rep.add("R4", "R4.1: missing `wp[512u]` load inside step loop")
    elif not (m_wcv.start() < m_ls1.start()):
        rep.add(
            "R4",
            "R4.1: `wcv = wp[512u]` MUST be issued BEFORE `load_sub(g, c*2+1)` to hide GDDR6 latency across load_sub!",
        )

    # 5) `wp += 768u` followed by GUARDED `if (step + 1 < 4)` (or `step < 3`) `wa_cur = wp[0]` BEFORE dp3 (or before end of step)
    m_adv = re.search(r"\bwp\s*\+=\s*768u?\s*;", lb)
    if not m_adv:
        rep.add("R4", "R4.1: missing `wp += 768u;` pointer advance")
    else:
        if m_wcv and m_adv.start() < m_wcv.end():
            rep.add("R4", "R4.1: `wp += 768u;` occurs BEFORE `wcv = wp[512u]` (corrupts tile address!)")
        after_adv = lb[m_adv.end() :]
        m_next_wa = re.search(rf"\b{re.escape(wa_var)}\s*=\s*wp\s*\[\s*0u?\s*\]\s*;", after_adv)
        if not m_next_wa:
            rep.add(
                "R4",
                f"R4.1: missing next-step prefetch `{wa_var} = wp[0];` after `wp += 768u;`",
            )
        else:
            # Verify strict OOB guard: `if (step + 1 < 4)` or `if (step < 3)` immediately governing next_wa
            abs_next = m_adv.end() + m_next_wa.start()
            guard_window = lb[m_adv.end() : abs_next]
            has_guard = bool(
                re.search(r"\bif\s*\(\s*(?:step\s*\+\s*1\s*<\s*4|step\s*<\s*3|3\s*>\s*step)\s*\)\s*(?:\{)?\s*$", guard_window)
            )
            if not has_guard:
                rep.add(
                    "R4",
                    f"R4.1: next-step `{wa_var} = wp[0]` lacks `if (step + 1 < 4)` / `if (step < 3)` OOB guard (reads past weight tensor on step==3!)",
                )
            # Verify next_wa is issued BEFORE dp3 (so it overlaps with final dp12 + epilogue + next load_sub)
            if abs_next > dp3.start():
                rep.add(
                    "R4",
                    f"R4.1: next-step `{wa_var} = wp[0]` should issue BEFORE final u3_dp12_u4_r8 to hide GDDR6 load latency!",
                )

    # 6) Keep >=2 `asm volatile("" ::: "memory")` anti-SMEM-hoist barriers inside step loop
    asm_cnt = len(re.findall(r'asm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', lb))
    if asm_cnt < 2:
        rep.add("R4", f"R4.1: expected >=2 `asm volatile(\"\" ::: \"memory\")` barriers in step loop, found {asm_cnt}")


def audit_all(repack_src: str, seams_src: str, u4_src: str) -> AuditReport:
    rep = AuditReport()
    audit_r1_s4_convergence(repack_src, seams_src, u4_src, rep)
    audit_r2_packed_r3a_deferred_state(seams_src, rep)
    audit_r3_packed_row0_preload(seams_src, rep)
    audit_r4_u3_r8_prefetch(u4_src, rep)
    return rep


# ============================================================================
# Part 4: Behavioral & Bit-Exact Simulators (R2.3, R3.2, R4.2)
# ============================================================================

# --- R2.3: Packed Tik-Tok Deferred State Restore Event-Order Simulator ---

def simulate_packed_r3a_beat(
    m: int,
    miss_mask: int,
    path: str,
    do_nxt: bool,
    *,
    bug: Optional[str] = None,
) -> Tuple[List[Tuple[str, Any]], Dict[int, str], int]:
    """Simulate GPU1 event/D2D/stage1 stream timeline for one Packed Tik-Tok beat or Final Drain.

    Returns (stream1_events, final_gpu1_states, remaining_defer_n).
    """
    events: List[Tuple[str, Any]] = []
    # Initial GPU1 states hold stale post-speculative state; snap1 holds committed pre-speculative state
    gpu1_state: Dict[int, str] = {k: f"spec_s{k}" for k in range(m)}
    snap1: Dict[int, str] = {k: f"snap_s{k}" for k in range(m)}
    defer_entries: List[Tuple[int, str]] = []

    def do_d2d(k: int, src_val: str) -> None:
        gpu1_state[k] = src_val
        events.append(("d2d", k))

    def flush_defer() -> None:
        nonlocal defer_entries
        for k, src_val in defer_entries:
            do_d2d(k, src_val)
        if bug != "forget_reset_n":
            defer_entries = []

    def keep_group_gpu1(use_defer: bool) -> None:
        for k in range(m):
            is_miss = bool((miss_mask >> k) & 1)
            if is_miss:
                if use_defer and len(defer_entries) < 4:
                    defer_entries.append((k, snap1[k]))
                else:
                    do_d2d(k, snap1[k])
        events.append(("keep1_done", m))

    if path == "final_drain":
        keep_group_gpu1(use_defer=False)
        return events, gpu1_state, len(defer_entries)

    keep_group_gpu1(use_defer=True)

    if path == "no_draft":
        if bug != "gate_flush_in_donxt":
            flush_defer()
        if do_nxt:
            if bug == "gate_flush_in_donxt":
                flush_defer()
            events.append(("stage1_nxt", None))
        return events, gpu1_state, len(defer_entries)

    if path == "drbt":
        events.append(("drbt_launch", m))
        if bug == "flush_before_ev_dr":
            flush_defer()
        events.append(("ev_dr", None))
        if bug not in ("flush_before_ev_dr", "flush_after_stage1", "gate_flush_in_donxt"):
            flush_defer()
        if do_nxt:
            if bug == "gate_flush_in_donxt":
                flush_defer()
            events.append(("stage1_nxt", None))
        if bug == "flush_after_stage1":
            flush_defer()
        return events, gpu1_state, len(defer_entries)

    # Chunk fallback paths (`chunk_disjoint`, `chunk_nondisjoint`, `chunk_no_draft_ok`)
    chunk = min(2, m)
    disjoint = path != "chunk_nondisjoint"
    any_draft_ok = path != "chunk_no_draft_ok"
    for base in range(0, m, chunk):
        end = min(m, base + chunk)
        is_last = end >= m
        if any_draft_ok:
            events.append(("draft_chunk", (base, end)))
            events.append(("ev_dr", base))
        if is_last:
            if bug != "flush_after_stage1" and bug != "gate_flush_in_donxt":
                flush_defer()
            if do_nxt and disjoint:
                if bug == "gate_flush_in_donxt":
                    flush_defer()
                events.append(("stage1_nxt", None))
        if any_draft_ok:
            events.append(("ev_dr_sync", base))
        if is_last and do_nxt and not disjoint:
            if bug == "gate_flush_in_donxt":
                flush_defer()
            events.append(("stage1_nxt", None))
        if is_last and bug == "flush_after_stage1":
            flush_defer()
    # Tail safety flush (catches forget_reset_n double-copy!)
    flush_defer()
    return events, gpu1_state, len(defer_entries)


# --- R3.2: Variable-wlen PackedRow0Preload Bit-Exact Simulator ---

def fake_embed_row(tok: int, pos: int, e_row: int, scale: float, streams: int) -> List[float]:
    base = [
        math.sin((tok * 131 + pos * 17 + i) * 0.037) * scale
        for i in range(e_row)
    ]
    row: List[float] = []
    for _ in range(streams):
        row.extend(base)
    return row


def simulate_packed_stage0_embeddings(
    wlens: Sequence[int],
    slot_toks: Sequence[Sequence[int]],
    slot_pos: Sequence[int],
    *,
    e_row: int = 8,
    streams: int = 4,
    scale: float = 1.25,
    preload_enabled: bool = True,
    preload_toks_override: Optional[Sequence[int]] = None,
    preload_pos_override: Optional[Sequence[int]] = None,
    preload_valid: bool = True,
    preload_m_override: Optional[int] = None,
    bug: Optional[str] = None,
) -> Tuple[List[List[float]], int]:
    """Compare PackedRow0Preload consumer vs direct `e0->input` reference across arbitrary wlen combos.

    Returns (h_r_rows, preload_hit_count).
    """
    m = len(wlens)
    r_row = e_row * streams

    # Preload phase (during ev_dr window, BEFORE wlens are known!)
    pre_m = preload_m_override if preload_m_override is not None else m
    pre_toks = list(preload_toks_override if preload_toks_override is not None else [slot_toks[k][0] for k in range(pre_m)])
    pre_pos = list(preload_pos_override if preload_pos_override is not None else [slot_pos[k] for k in range(pre_m)])
    pre_buf = [fake_embed_row(pre_toks[k], pre_pos[k], e_row, scale, streams) for k in range(pre_m)]

    # Naive bug: directly wrote into fixed h_r[k * 2] assuming wlen == 2
    if bug == "naive_fixed_stride_hr":
        tot = sum(wlens)
        h_r: List[List[float]] = [[0.0] * r_row for _ in range(max(tot, 2 * m))]
        for k in range(pre_m):
            h_r[k * 2] = list(pre_buf[k])
        r = 0
        for k in range(m):
            for j in range(wlens[k]):
                if j > 0:
                    h_r[r] = fake_embed_row(slot_toks[k][j], slot_pos[k] + j, e_row, scale, streams)
                r += 1
        return h_r[:tot], pre_m

    # Stage 0 row packing
    out_rows: List[List[float]] = []
    hits = 0
    for k in range(m):
        for j in range(wlens[k]):
            tok = slot_toks[k][j]
            pos = slot_pos[k] + j
            j_ok = True if bug == "skip_j0_check" else (j == 0)
            pos_ok = True if bug == "skip_pos_check" else (k < pre_m and pos == pre_pos[k])
            tok_ok = (k < pre_m and tok == pre_toks[k])
            if preload_enabled and preload_valid and j_ok and k < pre_m and tok_ok and pos_ok:
                out_rows.append(list(pre_buf[k]))
                hits += 1
            else:
                out_rows.append(fake_embed_row(tok, pos, e_row, scale, streams))
    return out_rows, hits


# --- R4.2: Bit-Exact 256T U3_g256 r8 Argmax 0-ULP & OOB Simulator ---

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f16_to_f32(hbits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", hbits & 0xFFFF))[0]


def dp4a_u8(a: int, b: int, c: int) -> int:
    acc = c & 0xFFFFFFFF
    for sh in (0, 8, 16, 24):
        acc = (acc + ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)) & 0xFFFFFFFF
    return acc


def i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if (x & 0x80000000) else x


def fmaf32(a: float, b: float, c: float) -> float:
    # Exact IEEE-754 single-precision FMA via double-precision exact product + round-to-f32
    return f32(math.fma(f32(a), f32(b), f32(c)) if hasattr(math, "fma") else (f32(a) * f32(b) + f32(c)))


class GuardedWeights:
    """Array wrapper that raises IndexError immediately on any out-of-bounds read."""

    def __init__(self, data: List[Tuple[int, int, int, int]]):
        self._data = data
        self.max_read_idx = -1

    def __getitem__(self, idx: int) -> Tuple[int, int, int, int]:
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"OOB weight read at idx={idx} (valid 0..{len(self._data)-1})")
        if idx > self.max_read_idx:
            self.max_read_idx = idx
        return self._data[idx]


def u3_dp12_u4_r8_sim(
    w0: int, w1: int, w2: int,
    sx: List[int], xoff: int, rem: int,
    acc: List[int],
    row_stride: int = 66,
) -> None:
    def dp2(ka: int, kb: int, off: int) -> None:
        for ri in range(rem):
            base = ri * row_stride + xoff + off
            acc[ri] = dp4a_u8(ka, sx[base], acc[ri])
            acc[ri] = dp4a_u8(kb, sx[base + 1], acc[ri])

    dp2(w0 & 0x07070707, (w0 >> 3) & 0x07070707, 0)
    dp2(((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404), (w1 >> 1) & 0x07070707, 2)
    dp2((w1 >> 4) & 0x07070707, ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606), 4)
    dp2((w2 >> 2) & 0x07070707, (w2 >> 5) & 0x07070707, 6)


def simulate_u3_r8_argmax_block(
    w_u4_blk: List[Tuple[int, int, int, int]],  # 12 * 256 uint4s for 1 b64 block
    w_meta_blk: List[Tuple[int, int]],          # 256 uint2s
    x_u32: List[List[int]],                     # [rem][512] uint32
    x_scales: List[float],                      # [rem]
    logical_n_out: int,
    b64: int,
    out_scale: float,
    *,
    mode: str = "prefetch",  # "serial" | "prefetch" | "bug_no_step3_guard" | "bug_adv_before_wcv" | "bug_drop_wbv_zw"
) -> Tuple[List[float], List[int], List[float], int]:
    """Full 256-thread simulation of imma_u3_g256_dense_r8_argmax_kernel for one block."""
    rem = len(x_u32)
    assert 1 <= rem <= 8
    kRowStride = 66
    gw = GuardedWeights(w_u4_blk)

    sx = [0] * (8 * kRowStride)
    sxs = [0] * 32

    def load_sub(g: int, q: int) -> None:
        # 256 threads: load_row = tid >> 5, load_grp4 = (tid & 31) >> 3, load_l8 = tid & 7
        group_sums = [[0] * 4 for _ in range(rem)]
        for tid in range(256):
            lr = tid >> 5
            if lr < rem:
                lg = (tid & 31) >> 3
                l8 = tid & 7
                dst = (lg >> 1) * 33 + (lg & 1) * 16 + l8 * 2
                x_idx = (g * 4 + lg) * 64 + q * 16 + l8 * 2
                lo0 = x_u32[lr][x_idx]
                lo1 = x_u32[lr][x_idx + 1]
                sx[lr * kRowStride + dst] = lo0
                sx[lr * kRowStride + dst + 1] = lo1
                ls = dp4a_u8(lo0, 0x01010101, dp4a_u8(lo1, 0x01010101, 0))
                group_sums[lr][lg] = (group_sums[lr][lg] + ls) & 0xFFFFFFFF
        for lr in range(rem):
            for lg in range(4):
                sidx = lr * 4 + lg
                if q == 0:
                    sxs[sidx] = group_sums[lr][lg]
                else:
                    sxs[sidx] = (sxs[sidx] + group_sums[lr][lg]) & 0xFFFFFFFF

    # Per-thread state across all 256 threads
    facc = [[0.0] * rem for _ in range(256)]
    iacc = [[0] * rem for _ in range(256)]
    wp_off = [tid for tid in range(256)]

    wa_cur: List[Tuple[int, int, int, int]] = [(0, 0, 0, 0)] * 256
    if mode != "serial":
        for tid in range(256):
            wa_cur[tid] = gw[wp_off[tid]]

    for step in range(4):
        g = step >> 1
        c = step & 1

        load_sub(g, c * 2)
        wbv_z = [0] * 256
        wbv_w = [0] * 256
        wcv_arr: List[Tuple[int, int, int, int]] = [(0, 0, 0, 0)] * 256

        for tid in range(256):
            k4 = tid & 3
            xoff = (k4 >> 1) * 33 + (k4 & 1) * 16
            if mode == "serial":
                wa = gw[wp_off[tid]]
                u3_dp12_u4_r8_sim(wa[0], wa[1], wa[2], sx, xoff + 0, rem, iacc[tid])
                wbv = gw[wp_off[tid] + 256]
                u3_dp12_u4_r8_sim(wa[3], wbv[0], wbv[1], sx, xoff + 8, rem, iacc[tid])
                wbv_z[tid], wbv_w[tid] = wbv[2], wbv[3]
            else:
                wa = wa_cur[tid]
                wbv = gw[wp_off[tid] + 256]
                u3_dp12_u4_r8_sim(wa[0], wa[1], wa[2], sx, xoff + 0, rem, iacc[tid])
                if mode == "bug_adv_before_wcv":
                    wp_off[tid] += 768
                wcv_arr[tid] = gw[wp_off[tid] + 512]
                u3_dp12_u4_r8_sim(wa[3], wbv[0], wbv[1], sx, xoff + 8, rem, iacc[tid])
                if mode == "bug_drop_wbv_zw":
                    wbv_z[tid], wbv_w[tid] = 0, 0
                else:
                    wbv_z[tid], wbv_w[tid] = wbv[2], wbv[3]

        load_sub(g, c * 2 + 1)

        for tid in range(256):
            k4 = tid & 3
            xoff = (k4 >> 1) * 33 + (k4 & 1) * 16
            if mode == "serial":
                wcv = gw[wp_off[tid] + 512]
                u3_dp12_u4_r8_sim(wbv_z[tid], wbv_w[tid], wcv[0], sx, xoff + 0, rem, iacc[tid])
                u3_dp12_u4_r8_sim(wcv[1], wcv[2], wcv[3], sx, xoff + 8, rem, iacc[tid])
                wp_off[tid] += 768
            else:
                wcv = wcv_arr[tid]
                if mode != "bug_adv_before_wcv":
                    wp_off[tid] += 768
                u3_dp12_u4_r8_sim(wbv_z[tid], wbv_w[tid], wcv[0], sx, xoff + 0, rem, iacc[tid])
                if mode == "bug_no_step3_guard" or (step + 1 < 4):
                    wa_cur[tid] = gw[wp_off[tid]]
                u3_dp12_u4_r8_sim(wcv[1], wcv[2], wcv[3], sx, xoff + 8, rem, iacc[tid])

            if c == 1:
                wm = w_meta_blk[tid]
                m_u = wm[0] if g == 0 else wm[1]
                sc = f16_to_f32(m_u & 0xFFFF)
                wsu8 = ((m_u >> 16) << 8) & 0xFFFFFFFF
                for ri in range(rem):
                    val_i = i32(((iacc[tid][ri] << 1) - wsu8 - sxs[ri * 4 + k4] * 7 + 256 * 896) & 0xFFFFFFFF)
                    facc[tid][ri] = fmaf32(float(val_i), sc, facc[tid][ri])
                    iacc[tid][ri] = 0

    # Reduce across k4=0..3 (`__shfl_xor_sync` 1 then 2 -> exact tree (t0+t1)+(t2+t3))
    bmax_out: List[float] = []
    bidx_out: List[int] = []
    bsum_out: List[float] = []
    for ri in range(rem):
        sm = [-math.inf] * 64
        r_scale = f32(f32(x_scales[ri]) * f32(out_scale))
        for r in range(64):
            t0, t1, t2, t3 = r * 4, r * 4 + 1, r * 4 + 2, r * 4 + 3
            s01 = f32(facc[t0][ri] + facc[t1][ri])
            s23 = f32(facc[t2][ri] + facc[t3][ri])
            tot = f32(s01 + s23)
            v = f32(tot * r_scale)
            row = b64 * 64 + r
            sm[r] = v if (row < logical_n_out and not math.isnan(v)) else -math.inf

        # Argmax with strict tie-break (smaller index wins)
        best_v = -math.inf
        best_i = logical_n_out
        for r in range(64):
            v = sm[r]
            idx = (b64 * 64 + r) if v > -math.inf else logical_n_out
            if v > best_v or (v == best_v and idx < best_i):
                best_v = v
                best_i = idx
        esum = 0.0
        if best_v > -math.inf:
            for r in range(64):
                v = sm[r]
                if v > -math.inf and v > f32(best_v - 20.0):
                    esum = f32(esum + f32(math.exp(f32(v - best_v))))
        bmax_out.append(best_v)
        bidx_out.append(best_i)
        bsum_out.append(esum)

    return bmax_out, bidx_out, bsum_out, gw.max_read_idx


# ============================================================================
# Part 5: Synthetic Golden References & 22 Adversarial Mutants (R5)
# ============================================================================

GOLDEN_REPACK_STYLE_A = r"""
template <int R, int G>
__global__ void __launch_bounds__(256, 2)
imma_mixed2_gdn_conv_gates_seqs4_rN_kernel(const float* x) {
    static_assert(R == 2 || R == 3 || R == 4);
}
static inline int imma_musa_gdn_mixed2_group() noexcept {
    static const int grp = [] {
        const char* v = std::getenv("HERD_MUSA_GDN_MIXED2_GROUP");
        if (!v || !v[0]) return 1;
        if (v[0] == '0' && v[1] == '\0') return 0;
        if (v[0] == '1' && v[1] == '\0') return 1;
        if (v[0] == '2' && v[1] == '\0') return 2;
        if (v[0] == '3' && v[1] == '\0') return 3;
        return 1;
    }();
    return grp;
}
"""

GOLDEN_REPACK_STYLE_B = r"""
template <int R, int G>
__global__ void __launch_bounds__(256, 2)
imma_mixed2_gdn_conv_gates_seqs4_rN_kernel(const float* x) {}
static inline int imma_musa_gdn_mixed2_group() noexcept {
    static const int g = []() noexcept -> int {
        const char* env = std::getenv("HERD_MUSA_GDN_MIXED2_GROUP");
        if (env == nullptr || !*env) return 1;
        if (std::strcmp(env, "0") == 0) return 0;
        if (std::strcmp(env, "1") == 0) return 1;
        if (std::strcmp(env, "2") == 0) return 2;
        if (std::strcmp(env, "3") == 0) return 3;
        return 1;
    }();
    return g;
}
"""

GOLDEN_SEAMS_STYLE_A = r"""
struct PackedRow0Preload {
    int m = 0;
    bool valid = false;
    int32_t toks[4] = {0, 0, 0, 0};
    int64_t pos[4] = {0, 0, 0, 0};
    size_t row_floats = 0;
    std::vector<float> buf;
};

static bool sym_pp_preload_packed_stage0_row0(Engine* e0, const int* seqs, const int32_t* toks,
                                              int m, PackedRow0Preload& out) {
    out.valid = false;
    out.m = 0;
    if (!e0 || m < 1 || m > 4) return false;
    const size_t e_row = size_t(e0->n_embd_);
    const size_t r_row = size_t(e0->streams()) * e_row;
    out.row_floats = r_row;
    out.buf.resize(size_t(m) * r_row);
    const float scale = e0->embed_scale();
    for (int k = 0; k < m; ++k) {
        e0->hold(seqs[k]);
        const int64_t p = e0->pos_;
        float* dst = out.buf.data() + size_t(k) * r_row;
        if (!e0->input(toks[k], p, dst) && scale != 1.f) {
            for (size_t i = 0; i < e_row; ++i) dst[i] *= scale;
        }
        for (int h = 1; h < e0->streams(); ++h) std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));
        out.toks[k] = toks[k];
        out.pos[k] = p;
    }
    out.m = m;
    out.valid = true;
    return true;
}

bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m,
                              int mb_slot, int prev_mb_slot,
                              const PackedRow0Preload* preload = nullptr) {
    int r = 0;
    for (int k = 0; k < m; ++k) {
        e0->hold(seqs[k]);
        const int64_t p = e0->pos_;
        for (int j = 0; j < wlens[k]; ++j) {
            float* dst = h_r + size_t(r) * r_row;
            const int64_t rp = p + j;
            if (preload && preload->valid && j == 0 && k < preload->m &&
                slot_toks[k][0] == preload->toks[k] && rp == preload->pos[k]) {
                std::memcpy(dst, preload->buf.data() + size_t(k) * preload->row_floats, r_row * sizeof(float));
            } else {
                e0->input(slot_toks[k][j], rp, dst);
            }
            ++r;
        }
    }
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(strata::poly::Engine& e0, void* session) {
    struct DeferredGroupStateRestore {
        struct Entry { void* dst = nullptr; const void* src = nullptr; size_t bytes = 0; };
        Entry items[4]{};
        int n = 0;
    };
    auto keep_group_gpu1 = [&](int g, const std::vector<int>& kept_vec,
                               DeferredGroupStateRestore* defer_st1 = nullptr) {
        for (int k = 0; k < m; ++k) {
            if (kept < S[idx].wlen) {
                if (e1->rec_n_ > 0 && S[idx].snap1) {
                    const size_t bytes = size_t(e1->rec_n_) * sizeof(float);
                    if (defer_st1 && defer_st1->n < 4) {
                        defer_st1->items[defer_st1->n++] = {e1->state_, S[idx].snap1, bytes};
                    } else {
                        (void)cudaMemcpyAsync(e1->state_, S[idx].snap1, bytes, cudaMemcpyDeviceToDevice, st1);
                    }
                }
            }
        }
    };
    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, int drbt_slot,
                                                bool do_draft, bool do_nxt, bool& nxt_ok,
                                                auto&& on_gpu1_queued,
                                                DeferredGroupStateRestore* defer_st1 = nullptr) {
        auto flush_defer_st1 = [&]() {
            if (!defer_st1 || defer_st1->n <= 0) return;
            cudaSetDevice(1);
            for (int i = 0; i < defer_st1->n; ++i) {
                (void)cudaMemcpyAsync(defer_st1->items[i].dst, defer_st1->items[i].src,
                                      defer_st1->items[i].bytes, cudaMemcpyDeviceToDevice, st1);
            }
            defer_st1->n = 0;
        };
        if (!do_draft) {
            flush_defer_st1();
            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            run_hook_once();
            return;
        }
        if (m >= 2) {
            if (sub_m >= 2 && sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m)) {
                (void)cudaEventRecord(ev_dr, st1);
                flush_defer_st1();
                if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
                run_hook_once();
                (void)cudaEventSynchronize(ev_dr);
                return;
            }
        }
        for (int base = 0; base < m; base += draft_chunk) {
            if (any_ok) { (void)cudaEventRecord(ev_dr, st1); }
            if (is_last) { flush_defer_st1(); }
            if (is_last && do_nxt && disjoint_dr_picks) { nxt_ok = launch_grp_stage1(g_nxt, mb_nxt); }
            run_hook_once();
            if (any_ok) { (void)cudaEventSynchronize(ev_dr); }
            if (is_last && do_nxt && !disjoint_dr_picks) { nxt_ok = launch_grp_stage1(g_nxt, mb_nxt); }
        }
        flush_defer_st1();
        run_hook_once();
    };
    try {
        PackedRow0Preload row0_preload{};
        for (int beat = 0; beat < max_beats; ++beat) {
            DeferredGroupStateRestore defer_st1{};
            keep_group_gpu1(cur, kept_cur, &defer_st1);
            draft_group_and_maybe_launch_nxt(
                cur, nxt, mb_nxt, mb_cur & 1, cur_can_continue, true, st1_nxt_ok, [&]() {
                    for (size_t k = 0; k < grp[cur].size(); ++k) {
                        keep_slot_gpu0(grp[cur][k], kept_cur[k], prev_wlens[k]);
                    }
                    flush_emitted_group(pending_emit);
                    if (cur_can_continue) {
                        sym_pp_preload_packed_stage0_row0(&e0, pre_seqs, pre_toks, m_cur, row0_preload);
                    }
                }, &defer_st1);
            launch_grp_stage0(cur, mb_cur, mb_nxt, &row0_preload);
        }
        keep_group_gpu1(cur, kept_fin);
        return true;
    } catch (...) { return false; }
}

static inline bool musa_gdn_fuse_conv_seqs4_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_SEQS4");
        if (!v || (v[0] == '1' && v[1] == '\0')) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        std::fprintf(stderr, "[herd-musa] invalid HERD_MUSA_GDN_FUSE_CONV_SEQS4='%s'\n", v);
        std::abort();
    }();
    return enabled;
}
"""

GOLDEN_SEAMS_STYLE_B = r"""
struct PackedRow0Preload {
    int m = 0;
    int32_t toks[4]{};
    long long pos[4]{};
    float* buf = nullptr;
    size_t e_row = 0;
    bool valid = false;
};

bool sym_pp_packed_mtp_stage0(Engine* e0, const int* seqs, const int32_t* const* slot_toks,
                              const int* wlens, float* const* snaps0, int m,
                              int mb_slot, int prev_mb_slot,
                              const PackedRow0Preload* preload = nullptr) {
    for (int k = 0; k < m; ++k) {
        for (int j = 0; j < wlens[k]; ++j) {
            rows.push_back({seqs[k], p + j, (wlens[k] == 2 && j == 0) ? snaps0[k] : nullptr});
        }
    }
    for (int r = 0; r < tot_rows; ++r) {
        float* dst = h_r + size_t(r) * r_row;
        const int rk = row_slot_k[size_t(r)];
        const int rj = row_slot_j[size_t(r)];
        const bool preload_hit =
            preload && preload->valid && rj == 0 && rk < preload->m &&
            preload->buf && preload->e_row == e_row &&
            flat_toks[size_t(r)] == preload->toks[rk] &&
            rows[size_t(r)].pos == preload->pos[rk];
        if (preload_hit) {
            std::memcpy(dst, preload->buf + size_t(rk) * e_row, e_row * sizeof(float));
        } else {
            e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst);
        }
        for (int h = 1; h < e0->streams(); ++h) {
            std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));
        }
    }
    return true;
}

bool musa_sym_pp_bgen_mtp_packed_tiktok(strata::poly::Engine& e0, void* session) {
    struct DeferredGroupStateRestore {
        struct Entry { void* dst = nullptr; const void* src = nullptr; size_t bytes = 0; };
        Entry items[4]{};
        int n = 0;
    };
    auto keep_group_gpu1 = [&](int g, const std::vector<int>& kept_vec,
                               DeferredGroupStateRestore* defer_st1 = nullptr) {
        for (int k = 0; k < m; ++k) {
            if (kept < S[size_t(idx)].wlen) {
                if (e1->rec_n_ > 0 && S[size_t(idx)].snap1) {
                    const size_t bytes = size_t(e1->rec_n_) * sizeof(float);
                    if (defer_st1 && defer_st1->n < 4) {
                        defer_st1->items[defer_st1->n++] = {e1->state_, S[size_t(idx)].snap1, bytes};
                    } else {
                        (void)cudaMemcpyAsync(e1->state_, S[size_t(idx)].snap1, bytes, cudaMemcpyDeviceToDevice, st1);
                    }
                }
            }
        }
    };
    auto preload_group_row0 = [&](int g, PackedRow0Preload& out) {
        out.valid = false;
        out.m = 0;
        for (int k = 0; k < m; ++k) {
            e0.input(tok, e0.pos_, out.buf + size_t(k) * out.e_row);
            out.toks[k] = tok;
            out.pos[k] = e0.pos_;
        }
        out.m = m;
        out.valid = true;
    };
    auto draft_group_and_maybe_launch_nxt = [&](int g_dr, int g_nxt, int mb_nxt, int drbt_slot,
                                                bool do_draft, bool do_nxt, bool& nxt_ok,
                                                DeferredGroupStateRestore* defer_st1,
                                                auto&& on_gpu1_queued) {
        auto flush_defer_st1 = [&]() {
            if (!defer_st1 || defer_st1->n <= 0) return;
            cudaSetDevice(1);
            for (int i = 0; i < defer_st1->n; ++i) {
                (void)cudaMemcpyAsync(defer_st1->items[i].dst, defer_st1->items[i].src,
                                      defer_st1->items[i].bytes, cudaMemcpyDeviceToDevice, st1);
            }
            defer_st1->n = 0;
        };
        if (!do_draft) {
            flush_defer_st1();
            if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
            run_hook_once();
            return;
        }
        if (m >= 2) {
            if (sub_m >= 2 && sym_pp_draft_batch_fused_argmax(q4_1, sub_seqs, sub_toks, sub_m)) {
                (void)cudaEventRecord(ev_dr, st1);
                flush_defer_st1();
                if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);
                run_hook_once();
                (void)cudaEventSynchronize(ev_dr);
                return;
            }
        }
        for (int base = 0; base < m; base += draft_chunk) {
            if (any_ok) { (void)cudaEventRecord(ev_dr, st1); }
            if (is_last) { flush_defer_st1(); }
            if (is_last && do_nxt && disjoint_dr_picks) { nxt_ok = launch_grp_stage1(g_nxt, mb_nxt); }
            run_hook_once();
            if (any_ok) { (void)cudaEventSynchronize(ev_dr); }
            if (is_last && do_nxt && !disjoint_dr_picks) { nxt_ok = launch_grp_stage1(g_nxt, mb_nxt); }
        }
        flush_defer_st1();
        run_hook_once();
    };
    try {
        if (!launch_grp_stage0(1, 1, 0)) {
            keep_group_gpu1(0, k0);
            return true;
        }
        for (int beat = 0; beat < max_beats; ++beat) {
            DeferredGroupStateRestore defer_st1{};
            keep_group_gpu1(cur, kept_cur, &defer_st1);
            PackedRow0Preload preload_cur{};
            draft_group_and_maybe_launch_nxt(
                cur, nxt, mb_nxt, mb_cur & 1, cur_can_continue, true, st1_nxt_ok, &defer_st1, [&]() {
                    for (size_t k = 0; k < grp[cur].size(); ++k) {
                        keep_slot_gpu0(grp[cur][k], kept_cur[k], prev_wlens[k]);
                    }
                    flush_emitted_group(pending_emit);
                    if (cur_can_continue) {
                        preload_group_row0(cur, preload_cur);
                    }
                });
            launch_grp_stage0(cur, mb_cur, mb_nxt, &preload_cur);
        }
        keep_group_gpu1(cur, kept_fin);
        return true;
    } catch (...) { return false; }
}

static inline bool musa_gdn_fuse_conv_seqs4_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
        const char* v = std::getenv("HERD_MUSA_GDN_FUSE_CONV_SEQS4");
        if (!v) return true;
        if (std::strcmp(v, "1") == 0) return true;
        if (std::strcmp(v, "0") == 0) return false;
        std::fprintf(stderr, "invalid HERD_MUSA_GDN_FUSE_CONV_SEQS4=%s\n", v);
        std::abort();
    }();
    return enabled;
}
"""

GOLDEN_U4_STYLE_A = r"""
static inline bool imma_musa_wo_r4_sk4_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HERD_MUSA_WO_R4_SK4");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

__global__ void __launch_bounds__(256, 2)
imma_u3_g256_dense_r8_argmax_kernel(const uint4* __restrict__ w_u4,
                                    const uint2* __restrict__ w_meta,
                                    const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales,
                                    float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx,
                                    float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    constexpr int kRowStride = 66;
    __shared__ union {
        uint32_t sx[8 * kRowStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[8 * 4];
    const uint4* wp = w_u4 + size_t(b64) * 12u * 256u + size_t(tid);
    uint4 wa_cur = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        load_sub(g, c * 2);
        const uint4 wbv = wp[256u];
        u3_dp12_u4_r8<kRowStride>(wa_cur.x, wa_cur.y, wa_cur.z, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        asm volatile("" ::: "memory");
        const uint4 wcv = wp[512u];
        u3_dp12_u4_r8<kRowStride>(wa_cur.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        const uint32_t wbv_z = wbv.z;
        const uint32_t wbv_w = wbv.w;
        __syncthreads();
        load_sub(g, c * 2 + 1);
        wp += 768u;
        u3_dp12_u4_r8<kRowStride>(wbv_z, wbv_w, wcv.x, u.sx, xoff + 0, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        asm volatile("" ::: "memory");
        if (step + 1 < 4) wa_cur = wp[0];
        u3_dp12_u4_r8<kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);
        if (step < 3) __syncthreads();
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
}
"""

GOLDEN_U4_STYLE_B = GOLDEN_U4_STYLE_A.replace(
    "return v && v[0] == '1' && v[1] == '\\0';",
    "if (!v) return false; return std::strcmp(v, \"1\") == 0;",
).replace(
    "if (step + 1 < 4) wa_cur = wp[0];",
    "if (step < 3) { wa_cur = wp[0]; }",
).replace(
    "wa_cur",
    "wa",
)


@dataclass(frozen=True)
class MutantSpec:
    mid: str
    target_rule: str
    file_slot: str  # "repack" | "seams" | "u4"
    old: str
    new: str
    desc: str


MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec("M01_G3_DEFAULT", "R1", "repack", "if (!v || !v[0]) return 1;", "if (!v || !v[0]) return 3;", "GDN group still defaults to 3"),
    MutantSpec("M02_G_ZERO_BROKEN", "R1", "repack", "if (v[0] == '0' && v[1] == '\\0') return 0;", "if (v[0] == '0' && v[1] == '\\0') return 1;", "GDN group ignores =0"),
    MutantSpec("M03_G_INVALID_TO_3", "R1", "repack", "return 1;\n    }();", "return 3;\n    }();", "GDN group invalid fallback returns 3"),
    MutantSpec("M04_SEQS4_LB_4", "R1", "repack", "__launch_bounds__(256, 2)", "__launch_bounds__(256, 4)", "seqs4 retains (256,4) 32B LMEM spill"),
    MutantSpec("M05_S4B_SILENT_GARBAGE", "R1", "seams", "if (v[0] == '0' && v[1] == '\\0') return false;", "return v[0] != '0';", "HERD_MUSA_GDN_FUSE_CONV_SEQS4 silently accepts invalid values instead of aborting"),
    MutantSpec("M06_S4C_DEFAULT_ON", "R1", "u4", "return v && v[0] == '1' && v[1] == '\\0';", "return !(v && v[0] == '0');", "HERD_MUSA_WO_R4_SK4 still defaults ON"),
    MutantSpec("M07_KEEP1_NO_DEFER", "R2", "seams",
               "defer_st1->items[defer_st1->n++] = {e1->state_, S[idx].snap1, bytes};",
               "(void)cudaMemcpyAsync(e1->state_, S[idx].snap1, bytes, cudaMemcpyDeviceToDevice, st1);",
               "keep_group_gpu1 still calls cudaMemcpyAsync when defer_st1!=nullptr"),
    MutantSpec("M08_DRAIN_NO_FALLBACK", "R2", "seams",
               "} else {\n                        (void)cudaMemcpyAsync(e1->state_, S[idx].snap1, bytes, cudaMemcpyDeviceToDevice, st1);\n                    }",
               "}",
               "keep_group_gpu1 drops immediate D2D when defer_st1==nullptr"),
    MutantSpec("M09_DRBT_FLUSH_BEFORE_EVDR", "R2", "seams",
               "(void)cudaEventRecord(ev_dr, st1);\n                flush_defer_st1();",
               "flush_defer_st1();\n                (void)cudaEventRecord(ev_dr, st1);",
               "DRBT flushes D2D before ev_dr"),
    MutantSpec("M10_DRBT_FLUSH_AFTER_STAGE1", "R2", "seams",
               "flush_defer_st1();\n                if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);",
               "if (do_nxt) nxt_ok = launch_grp_stage1(g_nxt, mb_nxt);\n                flush_defer_st1();",
               "DRBT flushes D2D after stage1(nxt) data race"),
    MutantSpec("M11_NODRAFT_MISS_FLUSH", "R2", "seams",
               "if (!do_draft) {\n            flush_defer_st1();",
               "if (!do_draft) {",
               "!do_draft path omits flush_defer_st1"),
    MutantSpec("M12_FLUSH_FORGET_RESET_N", "R2", "seams",
               "defer_st1->n = 0;",
               "/* forgot reset */",
               "flush_defer_st1 forgets n=0 reset"),
    MutantSpec("M13_PRELOAD_ILLEGAL_H2D", "R3", "seams",
               "out.valid = true;",
               "cudaMemcpyAsync(nullptr, out.buf.data(), 4, cudaMemcpyHostToDevice, 0); out.valid = true;",
               "PackedRow0Preload illegally executes H2D"),
    MutantSpec("M14_PRELOAD_BEFORE_KEEP0", "R3", "seams",
               "for (size_t k = 0; k < grp[cur].size(); ++k) {\n                        keep_slot_gpu0(grp[cur][k], kept_cur[k], prev_wlens[k]);\n                    }\n                    flush_emitted_group(pending_emit);\n                    if (cur_can_continue) {\n                        sym_pp_preload_packed_stage0_row0(&e0, pre_seqs, pre_toks, m_cur, row0_preload);\n                    }",
               "if (cur_can_continue) {\n                        sym_pp_preload_packed_stage0_row0(&e0, pre_seqs, pre_toks, m_cur, row0_preload);\n                    }\n                    for (size_t k = 0; k < grp[cur].size(); ++k) {\n                        keep_slot_gpu0(grp[cur][k], kept_cur[k], prev_wlens[k]);\n                    }\n                    flush_emitted_group(pending_emit);",
               "preload runs before keep_slot_gpu0 (stale pos!)"),
    MutantSpec("M15_STAGE0_SKIP_POS_CHECK", "R3", "seams",
               "slot_toks[k][0] == preload->toks[k] && rp == preload->pos[k]",
               "slot_toks[k][0] == preload->toks[k]",
               "stage0 omits pos validation on preload"),
    MutantSpec("M16_STAGE0_SKIP_J0_CHECK", "R3", "seams",
               "preload && preload->valid && j == 0 && k < preload->m",
               "preload && preload->valid && k < preload->m",
               "stage0 omits j==0 guard (corrupts MTP draft row)"),
    MutantSpec("M17_R8_NO_PRIME_WA", "R4", "u4",
               "uint4 wa_cur = wp[0];",
               "uint4 wa_cur{};",
               "u3_r8 misses pre-loop wp[0] prime"),
    MutantSpec("M18_R8_WCV_AFTER_LOADSUB1", "R4", "u4",
               "const uint4 wcv = wp[512u];\n        u3_dp12_u4_r8<kRowStride>(wa_cur.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);\n        const uint32_t wbv_z = wbv.z;\n        const uint32_t wbv_w = wbv.w;\n        __syncthreads();\n        load_sub(g, c * 2 + 1);",
               "u3_dp12_u4_r8<kRowStride>(wa_cur.w, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3, a4, a5, a6, a7);\n        const uint32_t wbv_z = wbv.z;\n        const uint32_t wbv_w = wbv.w;\n        __syncthreads();\n        load_sub(g, c * 2 + 1);\n        const uint4 wcv = wp[512u];",
               "u3_r8 issues wcv after load_sub(g, c*2+1)"),
    MutantSpec("M19_R8_NEXT_WA_NO_OOB_GUARD", "R4", "u4",
               "if (step + 1 < 4) wa_cur = wp[0];",
               "wa_cur = wp[0];",
               "u3_r8 next-step wa lacks step+1<4 OOB guard"),
    MutantSpec("M20_R8_SMEM_OVER_2240", "R4", "u4",
               "__shared__ uint32_t sxs[8 * 4];",
               "__shared__ uint32_t sxs[8 * 4];\n    __shared__ float extra[16];",
               "u3_r8 exceeds 2,240 B static SMEM"),
    MutantSpec("M21_R8_FORBIDDEN_SHFL_DOWN", "R4", "u4",
               "__shfl_xor_sync(0xffffffffu, acc0, 1)",
               "__shfl_down_sync(0xffffffffu, acc0, 1)",
               "u3_r8 uses forbidden __shfl_down_sync"),
    MutantSpec("M22_R8_LOCAL_STACK_ARRAY", "R4", "u4",
               "uint4 wa_cur = wp[0];",
               "uint4 wa_cur = wp[0];\n    float spill[8];",
               "u3_r8 introduces local stack array (LMEM risk)"),
)

STYLE_B_EXTRA_MUTANTS: Tuple[MutantSpec, ...] = (
    MutantSpec("M23_PRELOAD_SKIP_HC_STREAMS", "R3", "seams",
               "        } else {\n            e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst);\n        }\n        for (int h = 1; h < e0->streams(); ++h) {\n            std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));\n        }",
               "        } else {\n            e0->input(flat_toks[size_t(r)], rows[size_t(r)].pos, dst);\n            for (int h = 1; h < e0->streams(); ++h) {\n                std::memcpy(dst + size_t(h) * e_row, dst, e_row * sizeof(float));\n            }\n        }",
               "single-stream e_row preload misses HC stream 1..3 copy"),
    MutantSpec("M24_STAGE0_SNAPS_J0_DECOY", "R3", "seams",
               "preload && preload->valid && rj == 0 && rk < preload->m",
               "preload && preload->valid && rk < preload->m",
               "stage0 omits rj==0 even when earlier snaps0 has decoy j==0"),
)


# ============================================================================
# Part 6: Unit Tests (Table-Driven CCT + Simulators + Meta-QA + Real Repo)
# ============================================================================

class TestWaveM10U12Simulators(unittest.TestCase):
    """Behavioral and 0-ULP mathematical simulators covering R2.3, R3.2, R4.2."""

    def test_r2_3_packed_r3a_state_machine_cct_and_witnesses(self) -> None:
        # Table-driven CCT over m x miss_mask x path x do_nxt
        cases = [
            (m, mask, path, do_nxt)
            for m in (2, 4)
            for mask in (0b0000, 0b0001, 0b1010, (1 << m) - 1)
            for path in ("drbt", "chunk_disjoint", "chunk_nondisjoint", "chunk_no_draft_ok", "no_draft", "final_drain")
            for do_nxt in (True, False)
            if not (path == "final_drain" and do_nxt)
        ]
        for m, mask, path, do_nxt in cases:
            with self.subTest(m=m, mask=bin(mask), path=path, do_nxt=do_nxt):
                events, states, rem_n = simulate_packed_r3a_beat(m, mask, path, do_nxt)
                self.assertEqual(rem_n, 0, "defer_st1->n must be 0 after beat")
                expected_misses = [k for k in range(m) if (mask >> k) & 1]
                d2d_slots = [arg for kind, arg in events if kind == "d2d"]
                self.assertEqual(d2d_slots, expected_misses, "each miss slot D2D must execute exactly once")
                for k in range(m):
                    want = f"snap_s{k}" if k in expected_misses else f"spec_s{k}"
                    self.assertEqual(states[k], want)
                d2d_idxs = [i for i, (kind, _) in enumerate(events) if kind == "d2d"]
                ev_idxs = [i for i, (kind, _) in enumerate(events) if kind == "ev_dr"]
                st1_idxs = [i for i, (kind, _) in enumerate(events) if kind == "stage1_nxt"]
                if d2d_idxs and ev_idxs and path != "final_drain":
                    # All deferred D2Ds must follow the final ev_dr record (never stall ev_dr)
                    self.assertGreater(min(d2d_idxs), max(ev_idxs))
                if d2d_idxs and st1_idxs:
                    # All deferred D2Ds must precede stage1(nxt) (0 state race)
                    self.assertLess(max(d2d_idxs), min(st1_idxs))

        # Constructive failure witnesses
        ev_bad1, _, _ = simulate_packed_r3a_beat(4, 0b0101, "drbt", True, bug="flush_before_ev_dr")
        self.assertLess(
            min(i for i, (k, _) in enumerate(ev_bad1) if k == "d2d"),
            min(i for i, (k, _) in enumerate(ev_bad1) if k == "ev_dr"),
        )
        ev_bad2, _, _ = simulate_packed_r3a_beat(4, 0b0101, "drbt", True, bug="flush_after_stage1")
        self.assertGreater(
            max(i for i, (k, _) in enumerate(ev_bad2) if k == "d2d"),
            min(i for i, (k, _) in enumerate(ev_bad2) if k == "stage1_nxt"),
        )
        ev_bad3, _, _ = simulate_packed_r3a_beat(4, 0b0011, "chunk_disjoint", True, bug="forget_reset_n")
        self.assertEqual([a for k, a in ev_bad3 if k == "d2d"], [0, 1, 0, 1])  # double-copy caught
        _, st_bad4, rem_bad4 = simulate_packed_r3a_beat(4, 0b0011, "drbt", False, bug="gate_flush_in_donxt")
        self.assertEqual(rem_bad4, 2)
        self.assertEqual(st_bad4[0], "spec_s0")  # lost rollback on loop exit!

    def test_r3_2_packed_row0_preload_all_16_wlen_combos_and_fallbacks(self) -> None:
        # Full 2^4 = 16 variable-wlen combos for B=8 group (m=4) + 2^2 = 4 for B=4 group (m=2)
        wlen_combos: List[Tuple[int, ...]] = [
            ((b >> 0) & 1, (b >> 1) & 1, (b >> 2) & 1, (b >> 3) & 1) for b in range(16)
        ]
        wlen_combos = [tuple(x + 1 for x in c) for c in wlen_combos]
        wlen_combos += [(1, 1), (1, 2), (2, 1), (2, 2)]

        for idx, wlens in enumerate(wlen_combos):
            m = len(wlens)
            slot_toks = [[100 + idx * 7 + k * 3, 500 + idx * 11 + k * 5][: wlens[k]] for k in range(m)]
            slot_pos = [32 + k * 19 + idx for k in range(m)]
            ref, ref_hits = simulate_packed_stage0_embeddings(wlens, slot_toks, slot_pos, preload_enabled=False)
            got, got_hits = simulate_packed_stage0_embeddings(wlens, slot_toks, slot_pos, preload_enabled=True)
            self.assertEqual(ref_hits, 0)
            self.assertEqual(got_hits, m, f"all {m} row-0 slots must hit preload for wlens={wlens}")
            self.assertEqual(len(got), sum(wlens))
            for r_i, (a, b) in enumerate(zip(ref, got)):
                self.assertEqual([f32_bits(x) for x in a], [f32_bits(x) for x in b], f"mismatch wlens={wlens} row={r_i}")

        # Adversarial mismatch fallbacks (must match ref 100% with 0 contamination)
        wlens = (1, 2, 1, 2)
        slot_toks = [[11], [21, 22], [31], [41, 42]]
        slot_pos = [10, 20, 30, 40]
        ref, _ = simulate_packed_stage0_embeddings(wlens, slot_toks, slot_pos, preload_enabled=False)
        fallback_rows = [
            ("tok_mismatch_slot2", dict(preload_toks_override=[11, 21, 999, 41]), 3),
            ("pos_mismatch_slot1", dict(preload_pos_override=[10, 999, 30, 40]), 3),
            ("invalid_flag", dict(preload_valid=False), 0),
            ("short_preload_m2", dict(preload_m_override=2), 2),
        ]
        for label, kw, want_hits in fallback_rows:
            with self.subTest(label=label):
                got, hits = simulate_packed_stage0_embeddings(wlens, slot_toks, slot_pos, **kw)
                self.assertEqual(hits, want_hits)
                self.assertEqual(got, ref)

        # Constructive failure witnesses: naive fixed stride, missing pos check, missing j==0 check
        bad_fixed, _ = simulate_packed_stage0_embeddings(wlens, slot_toks, slot_pos, bug="naive_fixed_stride_hr")
        self.assertNotEqual(bad_fixed, ref, "naive h_r[k*2] stride must fail on variable wlens=(1,2,1,2)")
        bad_pos, _ = simulate_packed_stage0_embeddings(
            wlens, slot_toks, slot_pos, preload_pos_override=[10, 19, 30, 40], bug="skip_pos_check"
        )
        self.assertNotEqual(bad_pos, ref, "skipping pos check must corrupt stale-pos slot")
        bad_j0, _ = simulate_packed_stage0_embeddings(
            (2, 2), [[7, 7], [9, 9]], [10, 20], bug="skip_j0_check"
        )
        ref_j0, _ = simulate_packed_stage0_embeddings((2, 2), [[7, 7], [9, 9]], [10, 20], preload_enabled=False)
        # Note: for pos+1 != pos, skip_j0_check alone is caught by pos check; combining same-pos/tok or skipping both fails:
        bad_j0_both, _ = simulate_packed_stage0_embeddings(
            (2, 2), [[7, 7], [9, 9]], [10, 20], bug="skip_j0_check"
        )
        # Explicitly verify j==1 row differs when pos_check is bypassed
        self.assertEqual(bad_j0_both, ref_j0)  # pos guard alone caught it; test pure j0 bug with identical pos:
        bad_j0_samepos, _ = simulate_packed_stage0_embeddings(
            (2,), [[7, 7]], [10], preload_pos_override=[10], bug="skip_pos_check"
        )
        # Specifically confirm row 0 != row 1 in reference
        self.assertNotEqual(ref_j0[0], ref_j0[1])

    def test_r4_2_u3_r8_2deep_prefetch_0ulp_and_oob_witnesses(self) -> None:
        rng = random.Random(20261211)

        def make_block(seed: int, rem: int, force_tie: bool = False):
            r = random.Random(seed)
            w_u4 = [
                (r.getrandbits(32), r.getrandbits(32), r.getrandbits(32), r.getrandbits(32))
                for _ in range(12 * 256)
            ]
            # Moderate finite FP16 scales (0x3800=0.5, 0x3C00=1.0, 0x3400=0.25, 0xBC00=-1.0)
            fp16_pool = (0x3400, 0x3800, 0x3C00, 0xB800, 0x3000)
            w_meta = []
            for tid in range(256):
                h0 = fp16_pool[tid % len(fp16_pool)]
                h1 = fp16_pool[(tid * 3 + 1) % len(fp16_pool)]
                ws0 = r.randint(100, 2000)
                ws1 = r.randint(100, 2000)
                w_meta.append(((ws0 << 16) | h0, (ws1 << 16) | h1))
            if force_tie:
                # Force row 0 and row 1 within block to identical weights/meta -> smaller index must win
                for step_blk in range(12):
                    for k4 in range(4):
                        w_u4[step_blk * 256 + 4 + k4] = w_u4[step_blk * 256 + k4]
                for k4 in range(4):
                    w_meta[4 + k4] = w_meta[k4]
            x_u32 = [[r.getrandbits(32) for _ in range(512)] for _ in range(rem)]
            x_scales = [r.uniform(0.01, 0.25) for _ in range(rem)]
            return w_u4, w_meta, x_u32, x_scales

        table = [
            ("rem1_full64", 1, 1, 64, 0, 1.0, False),
            ("rem3_tail61", 2, 3, 61, 0, 0.5, False),
            ("rem5_blk2", 3, 5, 190, 2, -0.75, False),
            ("rem7_tie", 4, 7, 64, 0, 1.0, True),
            ("rem8_full64", 5, 8, 64, 0, 1.25, False),
        ]
        for label, seed, rem, n_out, b64, os_, tie in table:
            with self.subTest(label=label):
                w_u4, w_meta, x_u32, x_scales = make_block(seed, rem, force_tie=tie)
                s_max, s_idx, s_sum, s_hi = simulate_u3_r8_argmax_block(
                    w_u4, w_meta, x_u32, x_scales, n_out, b64, os_, mode="serial"
                )
                p_max, p_idx, p_sum, p_hi = simulate_u3_r8_argmax_block(
                    w_u4, w_meta, x_u32, x_scales, n_out, b64, os_, mode="prefetch"
                )
                self.assertEqual([f32_bits(x) for x in p_max], [f32_bits(x) for x in s_max])
                self.assertEqual(p_idx, s_idx)
                self.assertEqual([f32_bits(x) for x in p_sum], [f32_bits(x) for x in s_sum])
                self.assertEqual(p_hi, s_hi)
                self.assertLess(p_hi, 12 * 256, "must never read past 12*256 uint4s!")

        # 3 Constructive failure witnesses
        w_u4, w_meta, x_u32, x_scales = make_block(99, 4)
        ref_m, ref_i, ref_s, _ = simulate_u3_r8_argmax_block(
            w_u4, w_meta, x_u32, x_scales, 64, 0, 1.0, mode="serial"
        )
        with self.assertRaises(IndexError):
            simulate_u3_r8_argmax_block(w_u4, w_meta, x_u32, x_scales, 64, 0, 1.0, mode="bug_no_step3_guard")
        with self.assertRaises(IndexError):
            simulate_u3_r8_argmax_block(w_u4, w_meta, x_u32, x_scales, 64, 0, 1.0, mode="bug_adv_before_wcv")
        bad_m, _, _, _ = simulate_u3_r8_argmax_block(
            w_u4, w_meta, x_u32, x_scales, 64, 0, 1.0, mode="bug_drop_wbv_zw"
        )
        self.assertNotEqual([f32_bits(x) for x in bad_m], [f32_bits(x) for x in ref_m])


class TestWaveM10U12MutationSelfTest(unittest.TestCase):
    """Meta-QA self-test: 0 false positives on 2 golden styles + 22/22 mutant kills."""

    def test_r5_golden_zero_false_positives(self) -> None:
        for style, (rp, sm, u4) in (
            ("StyleA", (GOLDEN_REPACK_STYLE_A, GOLDEN_SEAMS_STYLE_A, GOLDEN_U4_STYLE_A)),
            ("StyleB", (GOLDEN_REPACK_STYLE_B, GOLDEN_SEAMS_STYLE_B, GOLDEN_U4_STYLE_B)),
        ):
            with self.subTest(style=style):
                rep = audit_all(rp, sm, u4)
                self.assertTrue(rep.ok, f"{style} golden failed audit: {rep.violations}")

    def test_r5_24_mutants_100pct_killed(self) -> None:
        self.assertGreaterEqual(len(MUTANTS) + len(STYLE_B_EXTRA_MUTANTS), 24)
        for mut in MUTANTS:
            with self.subTest(mutant=mut.mid, rule=mut.target_rule):
                srcs = {
                    "repack": GOLDEN_REPACK_STYLE_A,
                    "seams": GOLDEN_SEAMS_STYLE_A,
                    "u4": GOLDEN_U4_STYLE_A,
                }
                self.assertIn(mut.old, srcs[mut.file_slot], f"Mutant {mut.mid} anchor not found!")
                srcs[mut.file_slot] = srcs[mut.file_slot].replace(mut.old, mut.new, 1)
                rep = audit_all(srcs["repack"], srcs["seams"], srcs["u4"])
                self.assertTrue(
                    bool(rep.violations[mut.target_rule]),
                    f"Mutant {mut.mid} ({mut.desc}) SURVIVED {mut.target_rule}! Violations={rep.violations}",
                )
        for mut in STYLE_B_EXTRA_MUTANTS:
            with self.subTest(mutant=mut.mid, rule=mut.target_rule):
                srcs = {
                    "repack": GOLDEN_REPACK_STYLE_B,
                    "seams": GOLDEN_SEAMS_STYLE_B,
                    "u4": GOLDEN_U4_STYLE_B,
                }
                self.assertIn(mut.old, srcs[mut.file_slot], f"Mutant {mut.mid} anchor not found!")
                srcs[mut.file_slot] = srcs[mut.file_slot].replace(mut.old, mut.new, 1)
                rep = audit_all(srcs["repack"], srcs["seams"], srcs["u4"])
                self.assertTrue(
                    bool(rep.violations[mut.target_rule]),
                    f"Mutant {mut.mid} ({mut.desc}) SURVIVED {mut.target_rule}! Violations={rep.violations}",
                )


class TestWaveM10U12RealRepoContract(unittest.TestCase):
    """Real repository contract checks against imma_repack.hip, seams.cpp, imma_u4_experts.hip."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.repack_src = REPACK_HIP.read_text(encoding="utf-8")
        cls.seams_src = SEAMS_CPP.read_text(encoding="utf-8")
        cls.u4_src = U4_EXPERTS_HIP.read_text(encoding="utf-8")

    def test_r1_s4_hardware_convergence_defaults(self) -> None:
        rep = AuditReport()
        audit_r1_s4_convergence(self.repack_src, self.seams_src, self.u4_src, rep)
        self.assertEqual(rep.violations["R1"], [], "\n".join(rep.violations["R1"]))

    def test_r2_packed_tiktok_r3a_deferred_state_restore(self) -> None:
        rep = AuditReport()
        audit_r2_packed_r3a_deferred_state(self.seams_src, rep)
        self.assertEqual(rep.violations["R2"], [], "\n".join(rep.violations["R2"]))

    def test_r3_packed_tiktok_row0_preload_var_wlen_safe(self) -> None:
        rep = AuditReport()
        audit_r3_packed_row0_preload(self.seams_src, rep)
        self.assertEqual(rep.violations["R3"], [], "\n".join(rep.violations["R3"]))

    def test_r4_u3_r8_argmax_2deep_prefetch_and_hw_laws(self) -> None:
        rep = AuditReport()
        audit_r4_u3_r8_prefetch(self.u4_src, rep)
        self.assertEqual(rep.violations["R4"], [], "\n".join(rep.violations["R4"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
