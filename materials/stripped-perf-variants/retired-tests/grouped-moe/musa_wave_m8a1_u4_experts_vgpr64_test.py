#!/usr/bin/env python3
"""Wave M8-A Slice 1 Adversarial TDD RED & Constrained Combinatorial Test (CCT) Suite.

Exclusive target (Slice 1 — `features/grouped-moe/src/imma_u4_experts.hip` <=64 VGPR cliff, 0-ULP bit-exact):
  - R1: `imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2>` VGPR <= 64 surgery + strict WAR/RAW 0-race:
      * R1.1: `#if defined(__MUSA_BUILD__)`, R==2 static SMEM <= 2,112 B, 0-LMEM, 0-atomic, `#pragma unroll 1`.
      * R1.2: `asm volatile("" ::: "memory")` strictly AFTER `dp_u4_r2(g)` + `g` reload and BEFORE `dp_u4_r2(u)`
              to block 16-word `sm.sx` GVN caching across `g -> u`.
      * R1.3: Eliminate `p_off` & `wgp[8u*256u]` hoist; in-place advancing `wgp += 256u` /
              `wgp += 8u * 256u - 3u * 256u` (exact delta +1280 uint4s; preserves `8u * 256u` for m5a2 &
              90-char guarded `wgp[0]`/`wup[0]` for l5; preserves pre-loop priming `wgp[0]`/`wup[0]`).
      * R1.4: Park CTA-uniform `eid` and `dt_sub` in retired `s_ti[0..1]` via `if (tid == 0)` and reload in
              epilogue — WITH a mandatory convergent `__syncthreads()` strictly BETWEEN the last dedup
              `s_ti[...]` read and the `s_ti[0..1]` overwrite (prevents WAR deadlock/silent corruption!),
              plus a convergent `__syncthreads()` strictly BETWEEN `s_ti[0..1]` write and epilogue read (RAW).
      * R1.5: Kill cross-K-loop `half`/`lt`/`k4`/`kt_beg` live ranges (K-loop uses only `ko_base`), recompute
              `half = tid >> 7`, `lt = tid & 127`, `k4 = lt & 3` after K-loop, and keep `if (half == 0 && k4 == 0)`
              for 100% compatibility with m5a2 & m7a.
  - R2: `u3_dp12_u4_rN`, R==2 helpers, and 3 `imma_u3_g256_dense_rN_{prequant,argmax,argmax_range}_kernel<2>`:
      * R2.1: `u3_dp12_u4_rN` keeps 2-word sliding window (4x `dp2`, all 5 masks) + `asm volatile("" ::: "memory")`
              strictly between `dp2` #2 and `dp2` #3.
      * R2.2: `u3_load_prequant_r2_g0` drops `out_row_half`/`out_dst_pad` (7 params); all 3 kernels call it with
              7 args and delete dead cross-loop `row_half`/`dst_pad` locals.
      * R2.3: All 3 `u3_rN` kernels advance `wp += 768u` (`const uint4* wc = wp;`, `wc[256u]`, `wc[512u]`,
              guarded `wa = wc[768u]`; keep pre-loop `uint4 wa = wp[0];` and `wm.x`/`wm.y`), emit 3
              `asm volatile("" ::: "memory")` scheduling barriers strictly AFTER `dp12` #1/#2/#3 AND strictly
              AFTER `wbv`/`wcv`/`wa` prefetch issue (never blocking prefetch!), and recompute `(rh, dp)` with
              65-word bank pad inside `if (g == 0)` swap bracketed by convergent `__syncthreads()`.
      * R2.4: `u3_quant_f32_r2_g0` (9 params, drops `out_xsc0`/`out_xsc1`) folds 2-row quant into
              `#pragma unroll 1 for (int ri = 0; ri < rem; ++ri)` and parks `sc0/sc1` into retired `s_wmax[0..1]`
              under `if (tid == 0)` bracketed by WAR + RAW `__syncthreads()`; `argmax<2, true>` eliminates
              cross-loop `xsc0`/`xsc1` by reading `rw.s_wmax[ri]` inside a `#pragma unroll 1 for (int ri = 0;
              ri < rem; ++ri)` `emit_row` loop (`argmax_range<2>` likewise folds `emit_row`); R==2 SMEM <= 2,240 B,
              0-LMEM, 0-atomic, R==4 path intact.
  - R3: Algorithm-G Constrained Combinatorial Testing (CCT) 0-ULP Oracles & Concurrency Poisoning:
      * Table 1: `gu_sk2_dedup<2>` pointer-advance exactness, 8-warp async WAR-race poisoning (proves pre-sync
                 `s_ti[0..1]` overwrite deadlocks `a=8` and silently corrupts `a=1`, while post-sync is 100% safe),
                 and full 0-ULP bit-exact output oracle.
      * Table 2: `u3_rN<2>` OOB-trapping `wp += 768u` verification, 256-tid `(rh, dp)` bijection + 65-word pad
                 falsification, `rw.s_wmax[0..1]` + folded `emit_row` (`need_end_sync` race poisoning) 0-ULP oracle.
  - R4: Meta-QA Self-Audit: 2 distinct valid-style Goldens (0 FP) + 16 single-fault negative mutants (100% exact kill).

Pure Python stdlib; runnable via `python3`, `unittest`, or `pytest`.
"""

from __future__ import annotations

import importlib
import math
import os
import random
import re
import struct
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

_schedule = importlib.import_module(".musa_wave_m2_o20_router64_and_o10b_test", __package__) if __package__ else (
    importlib.import_module("musa_wave_m2_o20_router64_and_o10b_test")
)

REPO_ROOT = Path(__file__).resolve().parents[3]
U4_EXPERTS_HIP = REPO_ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"

U3_RN_KERNELS = (
    "imma_u3_g256_dense_rN_prequant_kernel",
    "imma_u3_g256_dense_rN_argmax_kernel",
    "imma_u3_g256_dense_rN_argmax_range_kernel",
)


# =============================================================================
# 1. C++/HIP Lexing, Brace-Matching, Constexpr Pruning & Resource Auditors
# =============================================================================

def strip_comments_preserve_asm_memory(src: str) -> str:
    """Strip C/C++ comments and regular string contents while keeping `"memory"` intact for asm audits."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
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
        if ch == '"':
            j = i + 1
            buf = ['"']
            while j < n:
                c = src[j]
                buf.append(c)
                if c == "\\" and j + 1 < n:
                    j += 1
                    buf.append(src[j])
                elif c == '"':
                    j += 1
                    break
                j += 1
            lit = "".join(buf)
            if lit == '"memory"':
                out.append(lit)
            else:
                out.append('""')
            i = j
            continue
        if ch == "'":
            j = i + 1
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if src[j] == "'":
                    j += 1
                    break
                j += 1
            out.append("''")
            i = j
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching(text: str, open_pos: int, open_ch: str = "{", close_ch: str = "}") -> int:
    if open_pos < 0 or open_pos >= len(text) or text[open_pos] != open_ch:
        return -1
    depth = 0
    for i in range(open_pos, len(text)):
        c = text[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


@dataclass(frozen=True)
class FuncDef:
    name: str
    name_pos: int
    params: str
    body: str
    body_start: int
    body_end: int


def extract_function(clean_src: str, name: str) -> Optional[FuncDef]:
    """Extract function definition (params + brace-matched body) by exact identifier."""
    pat = re.compile(rf"(?<![\w~]){re.escape(name)}\s*\(")
    for m in pat.finditer(clean_src):
        p_open = m.end() - 1
        p_close = find_matching(clean_src, p_open, "(", ")")
        if p_close < 0:
            continue
        # Skip declarations ending with `;` or call expressions
        k = p_close + 1
        while k < len(clean_src) and clean_src[k] in " \t\r\n":
            k += 1
        # Allow trailing qualifiers like `const` / `noexcept`
        tail_m = re.match(r"(?:(?:const|noexcept)\s*)*\{", clean_src[k:])
        if not tail_m:
            continue
        # Reject call-site like `if (foo(...)) {` or `foo(...);`
        pre_line_start = clean_src.rfind("\n", 0, m.start()) + 1
        pre_chunk = clean_src[max(0, m.start() - 160) : m.start()]
        if re.search(r"\b(?:if|while|for|switch|return)\s*\([^)]*$", pre_chunk):
            continue
        if re.search(r"[=,?:]\s*$", clean_src[pre_line_start : m.start()]):
            continue
        b_open = k + tail_m.end() - 1
        b_close = find_matching(clean_src, b_open, "{", "}")
        if b_close < 0:
            continue
        return FuncDef(
            name=name,
            name_pos=m.start(),
            params=clean_src[p_open + 1 : p_close],
            body=clean_src[b_open + 1 : b_close],
            body_start=b_open + 1,
            body_end=b_close,
        )
    return None


def split_top_level_args(arg_str: str) -> List[str]:
    """Split C++ parameter/argument list on top-level commas (respecting `()`, `<>`, `{}`)."""
    s = arg_str.strip()
    if not s:
        return []
    parts: List[str] = []
    cur: List[str] = []
    p_d = b_d = a_d = 0
    for ch in s:
        if ch == "(":
            p_d += 1
        elif ch == ")":
            p_d = max(0, p_d - 1)
        elif ch == "{":
            b_d += 1
        elif ch == "}":
            b_d = max(0, b_d - 1)
        elif ch == "<":
            a_d += 1
        elif ch == ">":
            a_d = max(0, a_d - 1)
        elif ch == "," and p_d == 0 and b_d == 0 and a_d == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def is_inside_musa_build(clean_src: str, pos: int) -> bool:
    """Track nested #if/#ifdef/#ifndef/#elif/#else/#endif stack up to `pos`."""
    stack: List[Tuple[bool, bool]] = []  # (is_musa_guard, currently_active_musa)
    for m in re.finditer(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b([^\n]*)", clean_src[:pos], re.M):
        kind = m.group(1)
        expr = m.group(2).strip()
        if kind in ("if", "ifdef", "ifndef"):
            is_pos_musa = (
                (kind == "ifdef" and re.search(r"\b__MUSA_BUILD__\b", expr) is not None)
                or (kind == "if" and re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr) is not None
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr))
            )
            stack.append((is_pos_musa, is_pos_musa))
        elif kind == "elif":
            if stack:
                is_pos_musa = bool(
                    re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                    and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", expr)
                )
                stack[-1] = (is_pos_musa, is_pos_musa)
        elif kind == "else":
            if stack:
                was_musa, _ = stack[-1]
                stack[-1] = (was_musa, False)
        elif kind == "endif":
            if stack:
                stack.pop()
    return any(active for _, active in stack)


def eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    """Evaluate simple C++ integer/constexpr expressions with ternary `? :`, `&&`, `||`, `u` suffixes."""
    s = expr.strip()
    s = re.sub(r"\b(\d+)(?:ull|ULL|ul|UL|ll|LL|u|U|l|L)\b", r"\1", s)
    s = re.sub(r"\btrue\b", "1", s)
    s = re.sub(r"\bfalse\b", "0", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    s = re.sub(r"!(?!=)", " not ", s)

    # Convert C ternary `cond ? a : b` recursively from innermost parens/expression
    def convert_ternary(t: str) -> str:
        t = t.strip()
        # Locate top-level `?` and matching `:`
        depth = 0
        q_pos = -1
        for idx, ch in enumerate(t):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "?" and depth == 0:
                q_pos = idx
                break
        if q_pos < 0:
            # Recurse into parenthesized subexpressions
            out: List[str] = []
            i = 0
            while i < len(t):
                if t[i] == "(":
                    end = find_matching(t, i, "(", ")")
                    if end > i:
                        out.append("(" + convert_ternary(t[i + 1 : end]) + ")")
                        i = end + 1
                        continue
                out.append(t[i])
                i += 1
            return "".join(out)
        depth = 0
        q_nest = 0
        c_pos = -1
        for idx in range(q_pos + 1, len(t)):
            ch = t[idx]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0:
                if ch == "?":
                    q_nest += 1
                elif ch == ":":
                    if q_nest == 0:
                        c_pos = idx
                        break
                    q_nest -= 1
        if c_pos < 0:
            return t
        cond = convert_ternary(t[:q_pos])
        a = convert_ternary(t[q_pos + 1 : c_pos])
        b = convert_ternary(t[c_pos + 1 :])
        return f"(({a}) if ({cond}) else ({b}))"

    py_expr = convert_ternary(s)
    # Integer division for `/`
    py_expr = re.sub(r"(?<!/)/(?!/)", "//", py_expr)
    return int(eval(py_expr, {"__builtins__": {}}, dict(env)))


def eval_constexpr_bindings(body: str, base_env: Dict[str, int]) -> Dict[str, int]:
    env = dict(base_env)
    for m in re.finditer(r"\bconstexpr\s+(?:int|size_t|unsigned(?:\s+int)?)\s+(\w+)\s*=\s*([^;]+);", body):
        name, rhs = m.group(1), m.group(2)
        try:
            env[name] = eval_int_expr(rhs, env)
        except Exception:
            pass
    return env


def prune_inactive_constexpr(body: str, env: Dict[str, int]) -> str:
    """Prune inactive `if constexpr (...) { ... } else { ... }` branches under `env`."""
    out: List[str] = []
    i = 0
    n = len(body)
    pat = re.compile(r"\bif\s+constexpr\s*\(")
    while i < n:
        m = pat.search(body, i)
        if not m:
            out.append(body[i:])
            break
        out.append(body[i : m.start()])
        c_open = m.end() - 1
        c_close = find_matching(body, c_open, "(", ")")
        if c_close < 0:
            out.append(body[m.start() :])
            break
        cond_str = body[c_open + 1 : c_close]
        try:
            cond_val = bool(eval_int_expr(cond_str, env))
        except Exception:
            out.append(body[m.start() : c_close + 1])
            i = c_close + 1
            continue
        k = c_close + 1
        while k < n and body[k] in " \t\r\n":
            k += 1
        if k < n and body[k] == "{":
            t_close = find_matching(body, k, "{", "}")
            then_txt = body[k + 1 : t_close]
            after_then = t_close + 1
        else:
            semi = body.find(";", k)
            if semi < 0:
                out.append(body[m.start() :])
                break
            then_txt = body[k : semi + 1]
            after_then = semi + 1
        # Check optional `else`
        j = after_then
        while j < n and body[j] in " \t\r\n":
            j += 1
        else_txt = ""
        end_pos = after_then
        if body[j : j + 4] == "else" and (j + 4 >= n or not (body[j + 4].isalnum() or body[j + 4] == "_")):
            e = j + 4
            while e < n and body[e] in " \t\r\n":
                e += 1
            if e < n and body[e] == "{":
                e_close = find_matching(body, e, "{", "}")
                else_txt = body[e + 1 : e_close]
                end_pos = e_close + 1
            elif body[e : e + 2] == "if":
                # Preserve chained `else if` inside an enclosing block for recursion
                # Find statement end roughly by matching next `{...}` or `;`
                semi = body.find(";", e)
                br = body.find("{", e)
                if br >= 0 and (semi < 0 or br < semi):
                    e_close = find_matching(body, br, "{", "}")
                    else_txt = body[e : e_close + 1]
                    end_pos = e_close + 1
                elif semi >= 0:
                    else_txt = body[e : semi + 1]
                    end_pos = semi + 1
            else:
                semi = body.find(";", e)
                if semi >= 0:
                    else_txt = body[e : semi + 1]
                    end_pos = semi + 1
        chosen = then_txt if cond_val else else_txt
        out.append(prune_inactive_constexpr(chosen, env))
        i = end_pos
    return "".join(out)


_TYPE_SIZES = {
    "uint8_t": 1, "int8_t": 1, "char": 1, "bool": 1,
    "uint16_t": 2, "int16_t": 2, "__half": 2, "half": 2,
    "uint32_t": 4, "int32_t": 4, "float": 4, "int": 4,
    "unsigned int": 4, "unsigned": 4,
    "uint64_t": 8, "int64_t": 8, "double": 8, "uint2": 8, "float2": 8,
    "uint4": 16, "float4": 16,
}


def _sizeof_agg_body(agg_body: str, is_union: bool, env: Dict[str, int]) -> int:
    sizes: List[int] = []
    i = 0
    n = len(agg_body)
    while i < n:
        while i < n and agg_body[i] in " \t\r\n;":
            i += 1
        if i >= n:
            break
        m_sub = re.match(r"(struct|union)\s*(?:\w+\s*)?\{", agg_body[i:])
        if m_sub:
            b_open = i + m_sub.end() - 1
            b_close = find_matching(agg_body, b_open, "{", "}")
            sub_sz = _sizeof_agg_body(agg_body[b_open + 1 : b_close], m_sub.group(1) == "union", env)
            semi = agg_body.find(";", b_close + 1)
            sizes.append(sub_sz)
            i = (semi + 1) if semi >= 0 else n
            continue
        semi = agg_body.find(";", i)
        if semi < 0:
            break
        stmt = agg_body[i:semi].strip()
        i = semi + 1
        m_decl = re.match(
            r"(?:const\s+)?(unsigned\s+int|unsigned|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|float4|float2|float|double|uint4|uint2|__half|half|int|char|bool)\s+(\w+)\s*((?:\[[^\]]+\])*)$",
            stmt,
        )
        if m_decl:
            ty = re.sub(r"\s+", " ", m_decl.group(1))
            esz = _TYPE_SIZES.get(ty, 4)
            dims = re.findall(r"\[([^\]]+)\]", m_decl.group(3))
            cnt = 1
            for d in dims:
                cnt *= eval_int_expr(d, env)
            sizes.append(esz * cnt)
    if not sizes:
        return 0
    return max(sizes) if is_union else sum(sizes)


def compute_static_smem_bytes(func_body: str, base_env: Dict[str, int]) -> int:
    """Recursively compute static `__shared__` SMEM bytes after pruning inactive `if constexpr` branches."""
    env = eval_constexpr_bindings(func_body, base_env)
    pruned = prune_inactive_constexpr(func_body, env)
    total = 0
    i = 0
    n = len(pruned)
    pat = re.compile(r"\b__shared__\b")
    while i < n:
        m = pat.search(pruned, i)
        if not m:
            break
        j = m.end()
        while j < n and pruned[j] in " \t\r\n":
            j += 1
        m_agg = re.match(r"(union|struct)\s*(?:\w+\s*)?\{", pruned[j:])
        if m_agg:
            b_open = j + m_agg.end() - 1
            b_close = find_matching(pruned, b_open, "{", "}")
            if b_close < 0:
                break
            total += _sizeof_agg_body(pruned[b_open + 1 : b_close], m_agg.group(1) == "union", env)
            semi = pruned.find(";", b_close + 1)
            i = (semi + 1) if semi >= 0 else n
            continue
        semi = pruned.find(";", j)
        if semi < 0:
            break
        stmt = pruned[j:semi].strip()
        i = semi + 1
        m_decl = re.match(
            r"(?:alignas\([^)]*\)\s*)?(unsigned\s+int|unsigned|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|float4|float2|float|double|uint4|uint2|__half|half|int|char|bool)\s+(\w+)\s*((?:\[[^\]]+\])*)$",
            stmt,
        )
        if m_decl:
            ty = re.sub(r"\s+", " ", m_decl.group(1))
            esz = _TYPE_SIZES.get(ty, 4)
            dims = re.findall(r"\[([^\]]+)\]", m_decl.group(3))
            cnt = 1
            for d in dims:
                cnt *= eval_int_expr(d, env)
            total += esz * cnt
    return total


def find_local_stack_arrays(func_body: str) -> List[str]:
    """Detect non-__shared__ local stack array declarations (0 B/thread LMEM law)."""
    # Strip `__shared__ union/struct { ... } name;` aggregates first so union members aren't misread
    cleaned = func_body
    while True:
        m = re.search(r"\b__shared__\s+(?:union|struct)\s*(?:\w+\s*)?\{", cleaned)
        if not m:
            break
        b_open = m.end() - 1
        b_close = find_matching(cleaned, b_open, "{", "}")
        if b_close < 0:
            break
        semi = cleaned.find(";", b_close + 1)
        end = (semi + 1) if semi >= 0 else (b_close + 1)
        cleaned = cleaned[: m.start()] + " " + cleaned[end:]
    # Strip single-line `__shared__ T arr[N];`
    cleaned = re.sub(r"\b__shared__\b[^;]*;", " ", cleaned)
    findings: List[str] = []
    pat = re.compile(
        r"(?:^|[;{}])\s*(?:const\s+)?(?P<type>unsigned\s+int|uint8_t|int8_t|uint16_t|int16_t|uint32_t|int32_t|uint64_t|int64_t|float4|float2|float|double|uint4|uint2|__half|half|int|char|bool)\s+(?P<name>\w+)\s*\[(?P<sz>[^\]]+)\]"
    )
    for m in pat.finditer(cleaned):
        findings.append(f"{m.group('type')} {m.group('name')}[{m.group('sz')}]")
    return findings


def find_global_atomics(func_body: str) -> List[str]:
    return re.findall(r"\batomic(?:Add|Sub|Exch|Min|Max|Inc|Dec|CAS|And|Or|Xor)\b", func_body)


def find_top_level_syncthreads(block: str) -> List[int]:
    """Return positions of UNCONDITIONAL `__syncthreads()` (penetrates bare `{ ... }` blocks,
    NEVER penetrates conditional `if`/`else`/`for`/`while`/`switch` blocks)."""
    positions: List[int] = []
    # Stack of booleans: True = entered conditional block (if/else/for/while/switch), False = bare unconditional block
    cond_stack: List[bool] = []
    i = 0
    n = len(block)
    while i < n:
        ch = block[i]
        if ch == "{":
            # Look backward from `{` to see if it belongs to a control statement header or bare block
            j = i - 1
            while j >= 0 and block[j] in " \t\r\n":
                j -= 1
            is_cond = False
            if j >= 0 and block[j] == ")":
                # Match back to `(`
                pdepth = 0
                k = j
                while k >= 0:
                    if block[k] == ")":
                        pdepth += 1
                    elif block[k] == "(":
                        pdepth -= 1
                        if pdepth == 0:
                            break
                    k -= 1
                pre = block[max(0, k - 32) : k]
                if re.search(r"\b(?:if|for|while|switch)\s*$", pre) or re.search(r"\bif\s+constexpr\s*$", pre):
                    is_cond = True
            else:
                pre = block[max(0, j - 16) : j + 1]
                if re.search(r"\belse\s*$", pre):
                    is_cond = True
            cond_stack.append(is_cond)
        elif ch == "}":
            if cond_stack:
                cond_stack.pop()
        elif not any(cond_stack) and block.startswith("__syncthreads", i):
            if (i == 0 or not (block[i - 1].isalnum() or block[i - 1] == "_")) and re.match(
                r"__syncthreads\s*\(\s*\)", block[i:]
            ):
                line_start = block.rfind("\n", 0, i) + 1
                stmt_start = max(block.rfind(";", 0, i) + 1, block.rfind("}", 0, i) + 1, block.rfind("{", 0, i) + 1, line_start)
                prefix = block[stmt_start:i]
                if not re.search(r"\b(?:if|else|for|while)\b", prefix):
                    positions.append(i)
                i += len("__syncthreads")
                continue
        i += 1
    return positions


def has_shared_union_var(body: str, var_name: str) -> bool:
    """Detect `__shared__ union { ... } <var_name>;` using proper brace matching."""
    for m in re.finditer(r"\b__shared__\s+union\s*(?:\w+\s*)?\{", body):
        b_open = m.end() - 1
        b_close = find_matching(body, b_open, "{", "}")
        if b_close < 0:
            continue
        tail = body[b_close + 1 : min(len(body), b_close + 40)]
        if re.match(rf"\s*{re.escape(var_name)}\s*;", tail):
            return True
    return False


def extract_if_constexpr_branch(
    body: str, cond_regex: str, body_must_contain: Optional[str] = None
) -> Optional[Tuple[int, int, str]]:
    """Return (body_start, body_end, inner_body) for `if constexpr (<cond_regex>) { ... }`."""
    for m in re.finditer(r"\bif\s+constexpr\s*\(", body):
        c_open = m.end() - 1
        c_close = find_matching(body, c_open, "(", ")")
        if c_close < 0:
            continue
        cond = body[c_open + 1 : c_close].strip()
        if not re.search(cond_regex, cond):
            continue
        k = c_close + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k < len(body) and body[k] == "{":
            b_close = find_matching(body, k, "{", "}")
            if b_close > k:
                inner = body[k + 1 : b_close]
                if body_must_contain is None or re.search(body_must_contain, inner):
                    return (k + 1, b_close, inner)
    return None


def extract_for_loop(body: str, header_regex: str) -> Optional[Tuple[int, int, str, str, bool]]:
    """Return (loop_start, loop_end, header, inner_body, has_unroll1) for matching `for (...) { ... }`."""
    for m in re.finditer(r"\bfor\s*\(", body):
        p_open = m.end() - 1
        p_close = find_matching(body, p_open, "(", ")")
        if p_close < 0:
            continue
        hdr = body[p_open + 1 : p_close]
        if not re.search(header_regex, hdr):
            continue
        k = p_close + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        if k < len(body) and body[k] == "{":
            b_close = find_matching(body, k, "{", "}")
            if b_close > k:
                pre = body[max(0, m.start() - 80) : m.start()]
                has_u1 = bool(re.search(r"#\s*pragma\s+unroll\s+1\b", pre))
                return (m.start(), b_close + 1, hdr, body[k + 1 : b_close], has_u1)
    return None


def iter_calls(block: str, fn_name: str) -> List[Tuple[int, int, List[str]]]:
    """Return (start, end, top_level_args) for every call `fn_name(<...>?)(args)` inside `block`."""
    res: List[Tuple[int, int, List[str]]] = []
    pat = re.compile(rf"(?<!\w){re.escape(fn_name)}\s*(?:<[^>]*>\s*)?\(")
    for m in pat.finditer(block):
        p_open = m.end() - 1
        p_close = find_matching(block, p_open, "(", ")")
        if p_close < 0:
            continue
        args = split_top_level_args(block[p_open + 1 : p_close])
        res.append((m.start(), p_close + 1, args))
    return res


def find_asm_memory_barriers(block: str) -> List[int]:
    """Return start positions of all `asm volatile("" ::: "memory")` barriers in `block`."""
    return [
        m.start()
        for m in re.finditer(
            r'\b(?:__asm__|asm)\s+(?:__volatile__|volatile)\s*\(\s*""\s*:\s*:\s*:\s*"memory"\s*\)',
            block,
        )
    ]


# =============================================================================
# 2. Static Contract Auditors (R1 & R2)
# =============================================================================

def audit_r1_gu_sk2_dedup(u4_src: str) -> List[str]:
    """Audit R1 (`imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel<2>` <=64 VGPR & 0-race contract)."""
    errs: List[str] = []
    clean = strip_comments_preserve_asm_memory(u4_src)
    kname = "imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel"
    fn = extract_function(clean, kname)
    if fn is None:
        return [f"R1.1_GU_MISSING: `{kname}` not found"]

    if not is_inside_musa_build(clean, fn.name_pos):
        errs.append(f"R1.1_GU_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
    if find_global_atomics(fn.body):
        errs.append(f"R1.1_GU_ATOMIC: `{kname}` violates mp_21 0-atomic law")
    lmem = find_local_stack_arrays(fn.body)
    if lmem:
        errs.append(f"R1.1_GU_LMEM: `{kname}` declares local stack array(s) {lmem}")

    for inline_t8 in (0, 1):
        smem = compute_static_smem_bytes(fn.body, {"R": 2, "HAS_SHARED": 1, "INLINE_TOP8": inline_t8})
        if smem <= 0 or smem > 2112:
            errs.append(f"R1.1_GU_R2_SMEM_OVER_2112 (INLINE_TOP8={inline_t8}): static SMEM={smem} B > 2,112 B")

    r2_info = extract_if_constexpr_branch(fn.body, r"\bR\s*==\s*2\b", body_must_contain=r"\bdp_u4_r2\b")
    if r2_info is None:
        return errs + [f"R1.1_GU_NO_R2_BRANCH: `{kname}` missing main K-loop `if constexpr (R == 2)` branch"]
    r2_start, r2_end, r2_body = r2_info
    # Specialize the interleaved path. The split path has a separate address oracle in N18A1.
    if "constexpr int stripes = SPLIT_PROJ ? 8 : 4;" in r2_body:
        r2_body = re.sub(r"\bstripes\b", "4", r2_body).replace("SPLIT_PROJ ? uint4{} : ", "")

    # Locate pass-loop and inner k-loop inside R==2 branch
    pass_loop = extract_for_loop(r2_body, r"\bpass\s*<\s*2\b")
    if pass_loop is None:
        return errs + [f"R1.1_GU_NO_PASS_LOOP: `{kname}<2>` missing `for (int pass = 0; pass < 2; ++pass)`"]
    p_start, p_end, _, p_body, p_u1 = pass_loop
    if not p_u1:
        errs.append(f"R1.1_GU_PASS_NO_UNROLL1: `{kname}<2>` pass-loop missing `#pragma unroll 1`")

    k_loop = extract_for_loop(p_body, r"\bk\s*<\s*4\b")
    if k_loop is None:
        return errs + [f"R1.1_GU_NO_K_LOOP: `{kname}<2>` missing `for (int k = 0; k < 4; ++k)`"]
    _, _, _, k_body, k_u1 = k_loop
    if not k_u1:
        errs.append(f"R1.1_GU_K_NO_UNROLL1: `{kname}<2>` k-loop missing `#pragma unroll 1`")

    # R1.2: `asm volatile("" ::: "memory")` strictly AFTER dp_u4_r2(g) + g reload and BEFORE dp_u4_r2(u)
    dp_calls = iter_calls(k_body, "dp_u4_r2")
    if len(dp_calls) != 2:
        errs.append(f"R1.2_GU_DP_CALL_COUNT: expected 2 `dp_u4_r2` calls in k-loop, got {len(dp_calls)}")
    else:
        g_call, u_call = dp_calls[0], dp_calls[1]
        between = k_body[g_call[1] : u_call[0]]
        asms = find_asm_memory_barriers(between)
        g_reloads = [m.end() for m in re.finditer(r"\bg\s*=\s*wgp\s*\[\s*0\s*\]", between)]
        if not asms:
            errs.append(
                'R1.2_GU_MISSING_GU_BARRIER: missing `asm volatile("" ::: "memory")` between `dp_u4_r2(g)` and `dp_u4_r2(u)`'
            )
        elif g_reloads and asms[-1] < max(g_reloads):
            errs.append(
                'R1.2_GU_BARRIER_BEFORE_G_RELOAD: `asm volatile("" ::: "memory")` must sit AFTER `g = wgp[0]` reload and BEFORE `dp_u4_r2(u)`'
            )

    # R1.3: Eliminate `p_off` & `wgp[8u*256u]` hoist; exact in-place pointer advance + m5a2/l5 compatibility
    if re.search(r"\bp_off\b", r2_body):
        errs.append("R1.3_GU_POFF_REMAINS: `p_off` still present in R==2 path (causes multi-offset hoist VGPR bloat)")
    # Must prime `uint4 g = wgp[0];` and either pre-loop `uint4 u = wup[0];` or CDM-9F-v2 in-loop `const uint4 u = wup[0];`
    pre_pass = r2_body[:p_start]
    g_primed = bool(re.search(r"\bg\s*=\s*wgp\s*\[\s*0\s*\]", pre_pass))
    u_primed = bool(re.search(r"\bu\s*=\s*wup\s*\[\s*0\s*\]", pre_pass))
    u_inloop_load = bool(re.search(r"\b(?:const\s+)?uint4\s+u\s*=\s*wup\s*\[\s*0\s*\]", k_body))
    if not (g_primed and (u_primed or u_inloop_load)):
        errs.append("R1.3_GU_NO_PRIMING: missing pre-loop priming `g = wgp[0]` and `u = wup[0]` (or in-loop `const uint4 u = wup[0]`)")
    # Forbid indexed `wgp[non-zero]` or `wup[non-zero]` inside k-loop
    for ptr in ("wgp", "wup"):
        for idx_m in re.finditer(rf"\b{ptr}\s*\[\s*([^\]]+)\]", k_body):
            idx_e = idx_m.group(1).strip()
            if idx_e not in ("0", "0u", "0U"):
                errs.append(
                    f"R1.3_GU_NONZERO_PTR_INDEX: `{ptr}[{idx_e}]` inside k-loop violates in-place advancing pointer contract"
                )
        require_reload = (ptr == "wgp") or u_primed
        reload_tail = rf"[^}}]*=\s*{ptr}\s*\[\s*0\s*\]" if require_reload else ""
        # Verify `ptr += 256u` on `k + 1 < 4` (or `k < 3`) and exact `+1280` (`8u * 256u - 3u * 256u` or `5u * 256u`) on `pass == 0`
        inc_k = re.search(
            rf"if\s*\(\s*(?:k\s*\+\s*1\s*<\s*4|k\s*<\s*3)\s*\)\s*\{{[^}}]*\b{ptr}\s*\+=\s*([^;]+);{reload_tail}",
            k_body,
        )
        if inc_k is None:
            errs.append(f"R1.3_GU_MISSING_K_ADVANCE_{ptr.upper()}: missing guarded `if (k + 1 < 4) {{ {ptr} += 256u; ... }}`")
        else:
            try:
                step_k = eval_int_expr(inc_k.group(1), {})
            except Exception:
                step_k = -1
            if step_k != 256:
                errs.append(f"R1.3_GU_BAD_K_STEP_{ptr.upper()}: expected +256 uint4 step, got {inc_k.group(1)!r} ({step_k})")
        inc_p = re.search(
            rf"else\s+if\s*\(\s*pass\s*==\s*0\s*\)\s*\{{[^}}]*\b{ptr}\s*\+=\s*([^;]+);{reload_tail}",
            k_body,
        )
        if inc_p is None:
            errs.append(
                f"R1.3_GU_MISSING_PASS_ADVANCE_{ptr.upper()}: missing `else if (pass == 0) {{ {ptr} += 8u * 256u - 3u * 256u; ... }}`"
            )
        else:
            rhs_p = inc_p.group(1)
            try:
                step_p = eval_int_expr(rhs_p, {})
            except Exception:
                step_p = -1
            if step_p != 1280:
                errs.append(
                    f"R1.3_GU_WRONG_PASS_STEP_{ptr.upper()}: Pass 0->1 delta MUST equal 1280 (8*256 - 3*256), got {rhs_p!r} ({step_p})!"
                )

        # Verify l5 90-char window guard compatibility for prefetched pointers (in-loop non-prefetched `u = wup[0]`
        # reads only the current valid stripe and never looks ahead past k==3).
        if require_reload:
            has_l5_guarded_0 = False
            for lm in re.finditer(rf"\b{ptr}\s*\[\s*0\s*\]", k_body):
                line_start = k_body.rfind("\n", 0, lm.start()) + 1
                stmt_start = max(k_body.rfind(";", 0, lm.start()) + 1, line_start)
                ctx = k_body[max(0, stmt_start - 90) : min(len(k_body), lm.end() + 40)]
                if re.search(r"if\s*\([^)]*(?:\bk\s*\+\s*1\s*<\s*4|\bk\s*<\s*3)", ctx):
                    has_l5_guarded_0 = True
                    break
            if not has_l5_guarded_0:
                errs.append(
                    f"R1.3_GU_L5_90CHAR_GUARD_{ptr.upper()}: no `{ptr}[0]` within 90 chars of `if (k + 1 < 4)` guard (breaks l5 audit!)"
                )

    # R1.4: Park `eid` & `dt_sub` in retired `s_ti[0..1]` under `if (tid == 0)` with STRICT WAR + RAW barriers!
    sti_w0 = re.search(r"\bs_ti\s*\[\s*0\s*\]\s*=\s*([^;]+);", pre_pass)
    sti_w1 = re.search(r"\bs_ti\s*\[\s*1\s*\]\s*=\s*([^;]+);", pre_pass)
    if sti_w0 is None or sti_w1 is None:
        errs.append("R1.4_GU_STI_PARK_MISSING: R==2 must park `eid` and `dt_sub` into `s_ti[0]` and `s_ti[1]` before K-loop")
    else:
        if "eid" not in sti_w0.group(1) or "dt_sub" not in sti_w1.group(1):
            errs.append(
                f"R1.4_GU_STI_PARK_VALUES: expected `s_ti[0] = eid` and `s_ti[1] = dt_sub`, got `{sti_w0.group(0)}` / `{sti_w1.group(0)}`"
            )
        # Must be inside `if (tid == 0)`
        tid0_guarded = False
        for tm in re.finditer(r"\bif\s*\(\s*tid\s*==\s*0\s*\)\s*\{", pre_pass):
            tb_end = find_matching(pre_pass, tm.end() - 1, "{", "}")
            if tm.end() <= sti_w0.start() and sti_w1.end() <= tb_end:
                tid0_guarded = True
                break
        if not tid0_guarded:
            errs.append("R1.4_GU_STI_NO_TID0_GUARD: `s_ti[0..1]` writes must be guarded by `if (tid == 0) { ... }`")

        # CRITICAL WAR CHECK: find last dedup read of `s_ti[...]` before R==2 block, and require an
        # UNCONDITIONAL convergent `__syncthreads()` strictly between that read and `s_ti[0]` write!
        before_r2 = fn.body[:r2_start]
        dedup_reads = [m.end() for m in re.finditer(r"\bs_ti\s*\[", before_r2)]
        last_sti_read_abs = dedup_reads[-1] if dedup_reads else 0
        first_sti_write_abs = r2_start + min(sti_w0.start(), sti_w1.start())
        # Check unconditional __syncthreads() in (last_sti_read_abs, r2_start) and in pre_pass[:first_sti_write]
        between_pre_r2 = fn.body[last_sti_read_abs:r2_start]
        pre_r2_syncs = find_top_level_syncthreads(between_pre_r2)
        in_r2_before_write_syncs = find_top_level_syncthreads(pre_pass[: min(sti_w0.start(), sti_w1.start())])
        if not pre_r2_syncs and not in_r2_before_write_syncs:
            errs.append(
                "R1.4_GU_STI_WAR_RACE: FATAL WAR RACE! `s_ti[0..1]` overwritten with zero convergent `__syncthreads()` "
                "after dedup `s_ti[...]` reads — Warp 0 clobbers `s_ti[0..1]` while Warp 1..7 still read `s_ti[0..15]`, "
                "causing GPU HANG deadlock (`a>=8`) or silent dedup corruption (`a>=1`)! Move `if (tid == 0) { s_ti[0..1] = ... }` "
                "AFTER the `sm.sx` load `__syncthreads()` (0 extra sync, 0 extra SMEM) or add a convergent `__syncthreads()` before it."
            )

        # RAW CHECK: at least one convergent __syncthreads() strictly between `s_ti[0..1]` write and epilogue read
        post_write_to_ep_end = r2_body[max(sti_w0.end(), sti_w1.end()) :]
        if not find_top_level_syncthreads(post_write_to_ep_end):
            errs.append("R1.4_GU_STI_RAW_NO_SYNC: missing convergent `__syncthreads()` between `s_ti[0..1]` write and epilogue read")

    # R1.5: Eliminate cross-K-loop `half`/`lt`/`k4`/`kt_beg` live ranges & keep m5a2/m7a-compatible `if (half == 0 && k4 == 0)`
    kloop_leaked = [v for v in ("half", "lt", "k4", "kt_beg") if re.search(rf"\b{v}\b", p_body)]
    if kloop_leaked:
        errs.append(
            f"R1.5_GU_CROSS_LOOP_VAR_LEAK: K-loop references {kloop_leaked} (must precompute `ko_base` before loop)"
        )
    post_kloop = r2_body[p_end:]
    # Must recompute `half = tid >> 7`, `lt = tid & 127`, `k4 = lt & 3` after K-loop (with `half`/`k4` names for m5a2/m7a!)
    recomp_half = re.search(r"\b(?:const\s+)?int\s+half\s*=\s*tid\s*>>\s*7\s*;", post_kloop)
    recomp_lt = re.search(r"\b(?:const\s+)?int\s+lt\s*=\s*tid\s*&\s*127\s*;", post_kloop)
    recomp_k4 = re.search(r"\b(?:const\s+)?int\s+k4\s*=\s*(?:lt|tid)\s*&\s*3\s*;", post_kloop)
    ep_m = re.search(r"\bif\s*\(\s*half\s*==\s*0\s*&&\s*k4\s*==\s*0\s*\)\s*\{", post_kloop)
    if ep_m is None:
        errs.append(
            "R1.5_GU_EPILOGUE_NAME_BREAKS_M5A2: post-K-loop epilogue must use `if (half == 0 && k4 == 0)` "
            "(renaming to `ep_half`/`ep_k4` breaks m5a2 & m7a static contracts!)"
        )
    if not (recomp_half and recomp_lt and recomp_k4):
        errs.append(
            "R1.5_GU_MISSING_POST_LOOP_RECOMPUTE: must recompute `const int half = tid >> 7; const int lt = tid & 127; const int k4 = lt & 3;` AFTER K-loop"
        )
    elif ep_m is not None:
        if not (recomp_half.end() < ep_m.start() and recomp_lt.end() < ep_m.start() and recomp_k4.end() < ep_m.start()):
            errs.append("R1.5_GU_RECOMPUTE_AFTER_EPILOGUE: `half`/`lt`/`k4` recomputation must precede epilogue `if (half == 0 && k4 == 0)`")
        ep_close = find_matching(post_kloop, ep_m.end() - 1, "{", "}")
        ep_blk = post_kloop[ep_m.end() : ep_close] if ep_close > 0 else ""
        # Epilogue must reload BOTH `s_ti[0]` and `s_ti[1]` and must NOT use live pre-loop `eid`/`dt_sub`/`dst_pack`/`tok_pack`
        if not (re.search(r"\bs_ti\s*\[\s*0\s*\]", ep_blk) and re.search(r"\bs_ti\s*\[\s*1\s*\]", ep_blk)):
            errs.append("R1.4_GU_EPILOGUE_NO_STI_RELOAD: epilogue `if (half == 0 && k4 == 0)` must reload `s_ti[0]` and `s_ti[1]`")
        stale = [v for v in ("eid", "dt_sub", "dst_pack", "tok_pack") if re.search(rf"\b{v}\b", ep_blk)]
        if stale:
            errs.append(
                f"R1.4_GU_EPILOGUE_STALE_CROSS_LOOP_SCALARS: epilogue references cross-loop {stale} instead of reloading `s_ti[0..1]`"
            )

    return errs


def _find_g1_swap_block_exact(step_body: str) -> Optional[str]:
    """Locate `if (g == 0)` nested inside `if (c == 1)` (or `if (step == 1)`) inside 4-step loop."""
    m = re.search(r"\bif\s*\(\s*step\s*==\s*1\s*\)\s*\{", step_body)
    if m is not None:
        end = find_matching(step_body, m.end() - 1, "{", "}")
        return step_body[m.end() : end] if end > 0 else None
    for cm in re.finditer(r"\bif\s*\(\s*c\s*==\s*1\s*\)\s*\{", step_body):
        c_end = find_matching(step_body, cm.end() - 1, "{", "}")
        if c_end < 0:
            continue
        c_blk = step_body[cm.end() : c_end]
        gm = re.search(r"\bif\s*\(\s*g\s*==\s*0\s*\)\s*\{", c_blk)
        if gm is not None:
            g_end = find_matching(c_blk, gm.end() - 1, "{", "}")
            return c_blk[gm.end() : g_end] if g_end > 0 else None
    return None


def _audit_preread_step(s_body: str, tag: str, kname: str) -> List[str]:
    errs: List[str] = []
    # Exact ordering of 4x `u3_dp12_u4_rN`, 3x prefetches (`wbv`, `wcv`, guarded `wa = wc[768u]`), and 3x `asm("memory")`!
    dp12_calls = iter_calls(s_body, "u3_dp12_u4_rN")
    if len(dp12_calls) != 4:
        errs.append(f"R2.3_{tag}_DP12_COUNT: expected 4 `u3_dp12_u4_rN` calls, got {len(dp12_calls)}")
    else:
        wbv_m = re.search(r"\bwbv\s*=\s*wc\s*\[\s*256u?\s*\]", s_body)
        wcv_m = re.search(r"\bwcv\s*=\s*wc\s*\[\s*512u?\s*\]", s_body)
        wa_m = re.search(
            r"\bif\s*\(\s*(?:step\s*\+\s*1\s*<\s*4|step\s*<\s*3)\s*\)\s*(?:\{\s*)?wa\s*=\s*wc\s*\[\s*768u?\s*\]\s*;\s*\}?",
            s_body,
        )
        if wbv_m is None or wcv_m is None or wa_m is None:
            errs.append(
                f"R2.3_{tag}_PREFETCH_PATTERN: `{kname}` missing `wbv = wc[256u]`, `wcv = wc[512u]`, or guarded `wa = wc[768u]`"
            )
        else:
            if not (wbv_m.end() < dp12_calls[0][0]):
                errs.append(f"R2.3_{tag}_WBV_ORDER: `wbv = wc[256u]` must be issued BEFORE `u3_dp12` #1")
            if not (dp12_calls[0][1] < wcv_m.start() and wcv_m.end() < dp12_calls[1][0]):
                errs.append(f"R2.3_{tag}_WCV_ORDER: `wcv = wc[512u]` must be issued between `u3_dp12` #1 and #2")
            if not (dp12_calls[2][1] < wa_m.start() and wa_m.end() < dp12_calls[3][0]):
                errs.append(f"R2.3_{tag}_WA_ORDER: guarded `wa = wc[768u]` must be issued between `u3_dp12` #3 and #4")

            # 3 post-prefetch asm("memory") barriers:
            #   b1 in (dp12[0].end, dp12[1].start)
            #   b2 in (dp12[1].end, dp12[2].start)
            #   b3 in (wa_m.end,    dp12[3].start)  <-- STRICTLY AFTER `wa = wc[768u]`!
            b1s = find_asm_memory_barriers(s_body[dp12_calls[0][1] : dp12_calls[1][0]])
            b2s = find_asm_memory_barriers(s_body[dp12_calls[1][1] : dp12_calls[2][0]])
            b3s_all = find_asm_memory_barriers(s_body[dp12_calls[2][1] : dp12_calls[3][0]])
            b3s_after_wa = find_asm_memory_barriers(s_body[wa_m.end() : dp12_calls[3][0]])
            if not b1s:
                errs.append(f"R2.3_{tag}_MISSING_ASM_AFTER_DP1: missing `asm volatile(\"\" ::: \"memory\")` after `u3_dp12` #1")
            if not b2s:
                errs.append(f"R2.3_{tag}_MISSING_ASM_AFTER_DP2: missing `asm volatile(\"\" ::: \"memory\")` after `u3_dp12` #2")
            if not b3s_after_wa:
                if b3s_all:
                    errs.append(
                        f"R2.3_{tag}_ASM3_BEFORE_WA_PREFETCH: `asm volatile(\"\" ::: \"memory\")` #3 sits BEFORE `wa = wc[768u]` (stalls next-step prefetch!)"
                    )
                else:
                    errs.append(f"R2.3_{tag}_MISSING_ASM_AFTER_WA: missing `asm volatile(\"\" ::: \"memory\")` AFTER `wa = wc[768u]` and BEFORE `u3_dp12` #4")

    return errs


def audit_r2_u3_rN_vgpr64(u4_src: str) -> List[str]:
    """Audit R2 (`u3_dp12_u4_rN`, R==2 helpers, and 3 `imma_u3_g256_dense_rN_*` kernels)."""
    errs: List[str] = []
    clean = strip_comments_preserve_asm_memory(u4_src)

    # --- R2.1: u3_dp12_u4_rN ---
    u3dp = extract_function(clean, "u3_dp12_u4_rN")
    if u3dp is None:
        errs.append("R2.1_U3_DP12_MISSING: `u3_dp12_u4_rN` not found")
    else:
        ub = u3dp.body
        dp2_calls = iter_calls(ub, "dp2")
        if len(dp2_calls) != 4:
            errs.append(f"R2.1_U3_DP12_COUNT: expected 4 `dp2(...)` calls, got {len(dp2_calls)}")
        else:
            between_2_3 = ub[dp2_calls[1][1] : dp2_calls[2][0]]
            if not find_asm_memory_barriers(between_2_3):
                errs.append(
                    'R2.1_U3_DP12_MISSING_MID_BARRIER: `u3_dp12_u4_rN` missing `asm volatile("" ::: "memory")` between `dp2` #2 and `dp2` #3'
                )
        for mask_hex in ("0x07070707", "0x03030303", "0x04040404", "0x01010101", "0x06060606"):
            if mask_hex not in ub.lower():
                errs.append(f"R2.1_U3_DP12_MASK_LOST: missing 3-bit cross-word mask `{mask_hex}`")

    # --- R2.2: u3_load_prequant_r2_g0 drops out_row_half / out_dst_pad (7 params) ---
    load_fn = extract_function(clean, "u3_load_prequant_r2_g0")
    if load_fn is None:
        errs.append("R2.2_U3_LOAD_MISSING: `u3_load_prequant_r2_g0` not found")
    else:
        l_params = split_top_level_args(load_fn.params)
        if len(l_params) != 7:
            errs.append(
                f"R2.2_U3_LOAD_PARAM_COUNT: `u3_load_prequant_r2_g0` must have 7 params (drop out_row_half/out_dst_pad), got {len(l_params)}"
            )
        if re.search(r"\bout_row_half\b|\bout_dst_pad\b", load_fn.params + "\n" + load_fn.body):
            errs.append("R2.2_U3_LOAD_STALE_OUT_PARAMS: `u3_load_prequant_r2_g0` still references `out_row_half`/`out_dst_pad`")

    # --- R2.4 (helper): u3_quant_f32_r2_g0 drops out_xsc0/1 (9 params), #pragma unroll 1 loop, parks s_wmax[0..1] ---
    quant_fn = extract_function(clean, "u3_quant_f32_r2_g0")
    if quant_fn is None:
        errs.append("R2.4_U3_QUANT_MISSING: `u3_quant_f32_r2_g0` not found")
    else:
        q_params = split_top_level_args(quant_fn.params)
        if len(q_params) != 9:
            errs.append(
                f"R2.4_U3_QUANT_PARAM_COUNT: `u3_quant_f32_r2_g0` must have 9 params (drop out_xsc0/out_xsc1), got {len(q_params)}"
            )
        if re.search(r"\bout_xsc0\b|\bout_xsc1\b", quant_fn.params + "\n" + quant_fn.body):
            errs.append("R2.4_U3_QUANT_STALE_OUT_XSC: `u3_quant_f32_r2_g0` still references `out_xsc0`/`out_xsc1`")
        q_loop = extract_for_loop(quant_fn.body, r"\bri\s*<\s*rem\b")
        if q_loop is None:
            errs.append("R2.4_U3_QUANT_NO_FOLDED_LOOP: `u3_quant_f32_r2_g0` must fold 2-row quant into `for (int ri = 0; ri < rem; ++ri)`")
        else:
            _, q_loop_end, _, q_loop_body, q_u1 = q_loop
            if not q_u1:
                errs.append("R2.4_U3_QUANT_NO_UNROLL1: `u3_quant_f32_r2_g0` `ri < rem` loop missing `#pragma unroll 1`")
            # Must end with convergent __syncthreads() inside loop before post-loop s_wmax[0..1] write (WAR guard)
            if not find_top_level_syncthreads(q_loop_body):
                errs.append("R2.4_U3_QUANT_LOOP_NO_WAR_SYNC: `u3_quant_f32_r2_g0` loop missing convergent `__syncthreads()` before `s_wmax[0..1]` park")
            post_q = quant_fn.body[q_loop_end:]
            w0 = re.search(r"\bs_wmax\s*\[\s*0\s*\]\s*=\s*[^;]+;", post_q)
            w1 = re.search(r"\bs_wmax\s*\[\s*1\s*\]\s*=\s*[^;]+;", post_q)
            if w0 is None or w1 is None:
                errs.append("R2.4_U3_QUANT_NO_WMAX_PARK: `u3_quant_f32_r2_g0` must park row scales in `s_wmax[0]` and `s_wmax[1]`")
            else:
                # Must be guarded by `if (tid == 0)` AND followed by convergent `__syncthreads()` (RAW guard)
                t0_ok = False
                for tm in re.finditer(r"\bif\s*\(\s*tid\s*==\s*0\s*\)\s*\{", post_q):
                    te = find_matching(post_q, tm.end() - 1, "{", "}")
                    if tm.end() <= w0.start() and w1.end() <= te:
                        t0_ok = True
                        break
                if not t0_ok:
                    errs.append("R2.4_U3_QUANT_WMAX_NO_TID0: `s_wmax[0..1]` writes must be guarded by `if (tid == 0) { ... }`")
                if not find_top_level_syncthreads(post_q[max(w0.end(), w1.end()) :]):
                    errs.append("R2.4_U3_QUANT_WMAX_NO_RAW_SYNC: missing convergent `__syncthreads()` AFTER `s_wmax[0..1]` write!")

    # --- R2.2 / R2.3 / R2.4: All 3 `imma_u3_g256_dense_rN_*` kernels ---
    specs = (
        ("imma_u3_g256_dense_rN_prequant_kernel", False, False, "PREQ"),
        ("imma_u3_g256_dense_rN_argmax_kernel", True, True, "ARGMAX"),
        ("imma_u3_g256_dense_rN_argmax_range_kernel", True, False, "ARGRNG"),
    )
    for kname, has_emit, has_inline_f32, tag in specs:
        fn = extract_function(clean, kname)
        if fn is None:
            errs.append(f"R2.3_{tag}_MISSING: `{kname}` not found")
            continue
        if not is_inside_musa_build(clean, fn.name_pos):
            errs.append(f"R2.3_{tag}_MUSA_GUARD: `{kname}` outside `#if defined(__MUSA_BUILD__)`")
        if find_global_atomics(fn.body):
            errs.append(f"R2.3_{tag}_ATOMIC: `{kname}` violates 0-atomic law")
        lmem = find_local_stack_arrays(fn.body)
        if lmem:
            errs.append(f"R2.3_{tag}_LMEM: `{kname}` declares local stack array(s) {lmem}")

        # SMEM ceiling under R==2
        envs = ([{"R": 2, "INLINE_F32": 0}, {"R": 2, "INLINE_F32": 1}] if has_inline_f32 else [{"R": 2}])
        for env in envs:
            smem = compute_static_smem_bytes(fn.body, env)
            if smem <= 0 or smem > 2240:
                errs.append(f"R2.4_{tag}_SMEM_OVER_2240 ({env}): static SMEM={smem} B > 2,240 B")

        # R==4 path must remain intact (520-word 1-pass or M10-A4 132-word 4-pass)
        if ("520" not in fn.body and "132" not in fn.body) or "R >= 4" not in fn.body:
            errs.append(f"R2.4_{tag}_R4_LOST: `{kname}` lost R==4 path (`132`/`520` / `R >= 4`)")

        # R2.2: All calls to u3_load_prequant_r2_g0 must pass 7 args, and dead `row_half`/`dst_pad` locals removed
        load_calls = iter_calls(fn.body, "u3_load_prequant_r2_g0")
        if not load_calls:
            errs.append(f"R2.2_{tag}_NO_LOAD_CALL: `{kname}` missing `u3_load_prequant_r2_g0` call")
        else:
            for _, _, args in load_calls:
                if len(args) != 7:
                    errs.append(
                        f"R2.2_{tag}_LOAD_ARGC: `{kname}` calls `u3_load_prequant_r2_g0` with {len(args)} args (must be 7!)"
                    )
        if re.search(r"\brow_half\b|\bdst_pad\b", fn.body):
            errs.append(
                f"R2.2_{tag}_STALE_ROW_HALF_DST_PAD: `{kname}` still declares/uses cross-loop `row_half`/`dst_pad`"
            )

        # R2.3: 4-step loop advancing `wp += 768u` + `const uint4* wc = wp;` + 3 post-prefetch asm("memory")
        step_loop = extract_for_loop(fn.body, r"\bstep\s*<\s*4\b")
        if step_loop is None:
            errs.append(f"R2.3_{tag}_NO_STEP_LOOP: `{kname}` missing `for (int step = 0; step < 4; ++step)`")
            continue
        s_start, s_end, _, s_body, s_u1 = step_loop
        if not s_u1:
            errs.append(f"R2.3_{tag}_STEP_NO_UNROLL1: `{kname}` 4-step loop missing `#pragma unroll 1`")
        streamed = "u3_stream128_u4_rN" in s_body
        if not streamed and not re.search(r"\buint4\s+wa\s*=\s*wp\s*\[\s*0\s*\]", fn.body[:s_start]):
            errs.append(f"R2.3_{tag}_NO_PRIME_WA: `{kname}` missing pre-loop `uint4 wa = wp[0];` (required by m7a!)")

        # Forbid old `wp + size_t(step * 3) * 256u` or `wp[size_t((step + 1) * 3) * 256u]`
        if re.search(r"\bwp\s*\+\s*[^;]*\bstep\b", s_body) or re.search(r"\bwp\s*\[\s*[^\]]*\bstep\b", s_body):
            errs.append(
                f"R2.3_{tag}_OLD_STEP_MUL_ADDR: `{kname}` still computes `wp + step*3*256u` or `wp[(step+1)*3*256u]` instead of advancing `wp += 768u`"
            )
        if not streamed and not re.search(r"\bconst\s+uint4\s*\*\s*wc\s*=\s*wp\s*;", s_body):
            errs.append(f"R2.3_{tag}_NO_WC_ALIAS: `{kname}` missing `const uint4* wc = wp;` inside 4-step loop")
        wp_adv = re.search(r"\bwp\s*\+=\s*([^;]+);", s_body)
        if wp_adv is None:
            errs.append(f"R2.3_{tag}_NO_WP_ADVANCE: `{kname}` missing `wp += 768u;` inside 4-step loop")
        else:
            try:
                adv_val = eval_int_expr(wp_adv.group(1), {})
            except Exception:
                adv_val = -1
            if adv_val != 768:
                errs.append(f"R2.3_{tag}_BAD_WP_ADVANCE: `{kname}` advances `wp += {wp_adv.group(1)}` ({adv_val} != 768)")
        if "wm.x" not in s_body or "wm.y" not in s_body:
            errs.append(f"R2.3_{tag}_MISSING_WM_XY: `{kname}` lost `wm.x`/`wm.y` metadata selection")

        if streamed:
            errs.extend(_schedule.audit_stream_step(u4_src, kname))
        else:
            errs.extend(_audit_preread_step(s_body, tag, kname))

        # R2.3: g=0 -> g=1 swap block recomputes `(rh, dp)` on the spot with `* 65` bank pad (never `* 64`!)
        sw_blk = _find_g1_swap_block_exact(s_body)
        if sw_blk is None:
            errs.append(f"R2.3_{tag}_NO_G1_SWAP: `{kname}` missing `if (g == 0)` swap block inside `if (c == 1)`")
        else:
            # For argmax with INLINE_F32, check the non-INLINE_F32 branch for prequant `(rh, dp)` recomputation
            sw_preq = prune_inactive_constexpr(sw_blk, {"R": 2, "INLINE_F32": 0})
            syncs = find_top_level_syncthreads(sw_preq)
            sx_writes = [m.start() for m in re.finditer(r"\bsx\s*\[", sw_preq)]
            if len(syncs) < 2 or not sx_writes or not (syncs[0] < sx_writes[0] and sx_writes[-1] < syncs[-1]):
                errs.append(f"R2.3_{tag}_SWAP_SYNC: `{kname}` g=0->g=1 swap must bracket `sx[...]` writes with convergent `__syncthreads()`")
            has_rh = bool(re.search(r"tid\s*>>\s*7", sw_preq))
            has_lt = bool(re.search(r"tid\s*&\s*127", sw_preq))
            has_pad65 = bool(re.search(r">>\s*5\s*\)?\s*\*\s*65", sw_preq))
            has_bad64 = bool(re.search(r">>\s*5\s*\)?\s*\*\s*64\b", sw_preq))
            if has_bad64 or not (has_rh and has_lt and has_pad65):
                errs.append(
                    f"R2.3_{tag}_SWAP_BAD_RECOMPUTE: `{kname}` swap block must recompute `tid >> 7`, `tid & 127`, and `(lt >> 5) * 65 + (lt & 31) * 2` (65-word pad!)"
                )

        # R2.4: argmax / argmax_range R==2 folded `emit_row` loop + `argmax<2, true>` `rw.s_wmax[ri]`
        if has_inline_f32:
            q_calls = iter_calls(fn.body, "u3_quant_f32_r2_g0")
            if not q_calls:
                errs.append(f"R2.4_{tag}_NO_QUANT_CALL: `{kname}` missing `u3_quant_f32_r2_g0` call")
            else:
                for _, _, qargs in q_calls:
                    if len(qargs) != 9:
                        errs.append(
                            f"R2.4_{tag}_QUANT_ARGC: `{kname}` calls `u3_quant_f32_r2_g0` with {len(qargs)} args (must be 9!)"
                        )
            # Prune kernel for R==2, INLINE_F32==1: must NOT pass/use `xsc0`/`xsc1` across 4-step loop
            # (an unused top-level `float xsc0 = 0.0f, ...;` kept solely for R==4 else-branch is DCE'd -> 0 VGPR!).
            pruned_r2_f32 = prune_inactive_constexpr(fn.body, {"R": 2, "INLINE_F32": 1})
            pruned_no_dead_xsc_decl = re.sub(
                r"\bfloat\s+xsc0\s*=\s*0\.0f(?:\s*,\s*xsc[1-3]\s*=\s*0\.0f)*\s*;",
                "",
                pruned_r2_f32,
            )
            if re.search(r"\bxsc0\b|\bxsc1\b", pruned_no_dead_xsc_decl):
                errs.append(
                    f"R2.4_{tag}_R2_XSC_ALIVE: `{kname}<2, true>` still writes/reads cross-loop `xsc0`/`xsc1` instead of `rw.s_wmax[ri]`"
                )
            p_step = extract_for_loop(pruned_r2_f32, r"\bstep\s*<\s*4\b")
            post_step_f32 = pruned_r2_f32[p_step[1] :] if p_step else ""
            if not re.search(r"\brw\.s_wmax\s*\[", post_step_f32):
                errs.append(
                    f"R2.4_{tag}_NO_RW_WMAX_RELOAD: `{kname}<2, true>` epilogue must reload row scale from `rw.s_wmax[ri]`"
                )
            # `rw` must be visible in `pruned_r2_f32` at function scope (brace-matched `__shared__ union { ... } rw;`)
            if not has_shared_union_var(pruned_r2_f32, "rw"):
                errs.append(f"R2.4_{tag}_NO_RW_UNION: `{kname}<2, true>` missing `__shared__ union {{ ... }} rw;`")

        if has_emit:
            pruned_r2 = prune_inactive_constexpr(
                fn.body, {"R": 2, "INLINE_F32": 1} if has_inline_f32 else {"R": 2}
            )
            p_step = extract_for_loop(pruned_r2, r"\bstep\s*<\s*4\b")
            post_step = pruned_r2[p_step[1] :] if p_step else ""
            emit_loop = extract_for_loop(post_step, r"\bri\s*<\s*rem\b")
            if emit_loop is None:
                errs.append(
                    f"R2.4_{tag}_NO_FOLDED_EMIT_LOOP: `{kname}<2>` must fold `emit_row` into `#pragma unroll 1 for (int ri = 0; ri < rem; ++ri)`"
                )
            else:
                _, _, _, e_body, e_u1 = emit_loop
                if not e_u1:
                    errs.append(f"R2.4_{tag}_EMIT_NO_UNROLL1: `{kname}<2>` folded `emit_row` loop missing `#pragma unroll 1`")
                ecalls = iter_calls(e_body, "emit_row")
                if len(ecalls) != 1:
                    errs.append(f"R2.4_{tag}_EMIT_CALL_COUNT: expected 1 `emit_row` call inside folded loop, got {len(ecalls)}")
                else:
                    # Must pass `ri + 1 < rem` (or `ri == 0 && 1 < rem`) as `need_end_sync`
                    last_arg = ecalls[0][2][-1]
                    if not re.search(r"\bri\s*\+\s*1\s*<\s*rem\b|\bri\s*==\s*0\s*&&\s*(?:1\s*<\s*rem|rem\s*>\s*1)", last_arg):
                        errs.append(
                            f"R2.4_{tag}_EMIT_BAD_END_SYNC: folded `emit_row` need_end_sync arg `{last_arg}` must be `ri + 1 < rem`"
                        )

    return errs


def audit_wave_m8a1_sources(u4_src: str) -> List[str]:
    return audit_r1_gu_sk2_dedup(u4_src) + audit_r2_u3_rN_vgpr64(u4_src)


# =============================================================================
# 3. IEEE-754 Primitives & OOB-Trapping Guarded Buffer
# =============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def fp16_bits_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def f32_to_fp16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f32(x)))[0]


def fmaf32(a: float, b: float, c: float) -> float:
    # Exact fused multiply-add rounded once to IEEE-754 single precision
    return f32(math.fma(f32(a), f32(b), f32(c))) if hasattr(math, "fma") else f32(f32(a) * f32(b) + f32(c))


def u32(x: int) -> int:
    return x & 0xFFFFFFFF


def i32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - 0x100000000 if x & 0x80000000 else x


def dp4a_u8(a: int, b: int, acc: int) -> int:
    s = 0
    for sh in (0, 8, 16, 24):
        s += ((a >> sh) & 0xFF) * ((b >> sh) & 0xFF)
    return u32(acc + s)


def rintf_even(x: float) -> int:
    """IEEE-754 round-to-nearest-even matching GPU `__float2int_rn`."""
    return int(round(f32(x)))


def u4_pack4_u8(v0: float, v1: float, v2: float, v3: float, inv: float) -> Tuple[int, int]:
    packed = 0
    lsum = 0
    for idx, v in enumerate((v0, v1, v2, v3)):
        q = rintf_even(f32(v * inv))
        q = max(-127, min(127, q))
        u = (q + 128) & 0xFF
        packed |= u << (idx * 8)
        lsum += u
    return packed, u32(lsum)


class GuardedArray:
    """Bounds-trapping array that raises IndexError on ANY out-of-range read/write."""

    def __init__(self, data: Sequence):
        self._data = list(data)
        self.read_count = 0

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"GuardedArray OOB read at index {idx} (len={len(self._data)})")
        self.read_count += 1
        return self._data[idx]


# =============================================================================
# 4. Algorithm-G Bit-Exact Oracles & Concurrency Poisoning Simulators (R3)
# =============================================================================

def simulate_gu_sti_race(
    s_ti_init: Sequence[int],
    n: int,
    a: int,
    is_sh: bool,
    mode: str,
) -> Tuple[str, Optional[Tuple[int, int, int, int]]]:
    """Simulate 8-warp (256T) dedup + `s_ti[0..1]` parking under adversarial warp interleaving.

    `mode`:
      - "lockstep": all 8 warps execute dedup synchronously before tid==0 parks `s_ti[0..1]`.
      - "pre_sync_poison": simulates the BUGGY Live Repo order where `s_ti[0..1]` is overwritten BEFORE
        the first convergent `__syncthreads()` — Warp 0 finishes dedup & writes `s_ti[0..1]` before
        Warps 1..7 start dedup!
      - "post_sync_safe": simulates the FIXED order where `s_ti[0..1]` is written AFTER the convergent
        `__syncthreads()` — even with maximally skewed warp speeds, Warps 0..7 must ALL finish dedup
        and cross the barrier before tid==0 touches `s_ti[0..1]`.

    Returns (status, (eid, cnt, dst_pack, tok_pack) or None).
      status in {"EXITED_ALL", "OK", "DEADLOCK_PARTIAL_RETURN", "CORRUPT_WARP_DIVERGENCE"}.
    """
    s_ti = list(s_ti_init)

    def run_dedup_one_warp() -> Optional[Tuple[int, int, int, int]]:
        if is_sh:
            return (0, n, 0x0706050403020100, 0x0706050403020100)
        tok = a >> 3
        slot = a & 7
        eid = s_ti[a]
        if eid < 0:
            return None
        first_in_tok = True
        for s in range(slot):
            if s_ti[tok * 8 + s] == eid:
                first_in_tok = False
        if first_in_tok:
            for idx in range(tok * 8):
                if s_ti[idx] == eid:
                    return None
            cnt = 1
            dst_pack = a
            tok_pack = tok
            for tn in range(tok + 1, n):
                for s in range(8):
                    if s_ti[tn * 8 + s] == eid:
                        da = tn * 8 + s
                        dst_pack |= da << (cnt * 8)
                        tok_pack |= tn << (cnt * 8)
                        cnt += 1
                        break
            return (eid, cnt, dst_pack, tok_pack)
        else:
            return (eid, 1, a, tok)

    warp_res: List[Optional[Tuple[int, int, int, int]]] = [None] * 8

    if mode == "pre_sync_poison":
        # Warp 0 races ahead, computes dedup, and overwrites s_ti[0..1] BEFORE Warps 1..7 read s_ti!
        w0 = run_dedup_one_warp()
        warp_res[0] = w0
        if w0 is not None:
            eid0, _, dst0, tok0 = w0
            dt_sub0 = (dst0 & 0xFFFF) | ((tok0 & 0xFFFF) << 16)
            s_ti[0] = eid0
            s_ti[1] = i32(dt_sub0)
        for w in range(1, 8):
            warp_res[w] = run_dedup_one_warp()
    elif mode in ("lockstep", "post_sync_safe"):
        # Convergent barrier forces all 8 warps to complete dedup BEFORE any warp writes s_ti[0..1]
        for w in range(8):
            warp_res[w] = run_dedup_one_warp()
        if warp_res[0] is not None and all(r is not None for r in warp_res):
            eid0, _, dst0, tok0 = warp_res[0]
            dt_sub0 = (dst0 & 0xFFFF) | ((tok0 & 0xFFFF) << 16)
            s_ti[0] = eid0
            s_ti[1] = i32(dt_sub0)
    else:
        raise ValueError(mode)

    none_cnt = sum(1 for r in warp_res if r is None)
    if none_cnt == 8:
        return ("EXITED_ALL", None)
    if 0 < none_cnt < 8:
        return ("DEADLOCK_PARTIAL_RETURN", None)
    if len(set(warp_res)) != 1:
        return ("CORRUPT_WARP_DIVERGENCE", warp_res[0])
    # Verify epilogue reload from s_ti[0..1] matches warp 0's parked values
    r0 = warp_res[0]
    assert r0 is not None
    expected_dt = u32((r0[2] & 0xFFFF) | ((r0[3] & 0xFFFF) << 16))
    if s_ti[0] != r0[0] or u32(s_ti[1]) != expected_dt:
        return ("CORRUPT_EPILOGUE_RELOAD", r0)
    return ("OK", r0)


def simulate_gu_sk2_dedup_r2(
    seed: int,
    m_sub: int,
    is_sh: bool,
    clamp_limit: float,
    edge: str,
    step_delta_pass: int = 1280,
) -> Tuple[List[int], List[int]]:
    """Bit-exact 0-ULP reference vs Wave M8-A advancing-pointer + s_ti[0..1] reload simulator for gu_sk2_dedup<2>.

    Simulates 1 full CTA (256 threads, 32 output rows, K=2048 = 2 passes x 4 tiles x 256 elements).
    Returns (ref_bits, new_bits) over all `m_sub * 32` outputs.
    """
    rng = random.Random(seed)
    b32 = rng.choice([0, 1, 15])
    b64 = b32 >> 1

    # Build 2 token inputs x_u32[2][512] (each uint32 packs 4x uint8), x_scales[2], x_sums[2]
    x_u32 = [[0] * 512 for _ in range(2)]
    x_scales = [f32(0.0), f32(0.0)]
    x_sums = [0, 0]
    for tk in range(2):
        if edge == "all_zero" and tk == (m_sub - 1):
            for w in range(512):
                x_u32[tk][w] = 0x80808080
            x_scales[tk] = f32(0.0)
            x_sums[tk] = 2048 * 128
        else:
            s_acc = 0
            for w in range(512):
                val = 0
                for b in range(4):
                    if edge == "cancel_large":
                        u = 255 if ((w + b) & 1) == 0 else 1
                    else:
                        u = rng.randint(0, 255)
                    val |= u << (b * 8)
                    s_acc += u
                x_u32[tk][w] = val
            x_scales[tk] = f32(rng.uniform(0.005, 0.05))
            x_sums[tk] = u32(s_acc)

    # Weight tensor for this b64 slice: 16 * 256 uint4s (4-tuple of uint32)
    def rand_u4_slice() -> GuardedArray:
        return GuardedArray(
            [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32))
             for _ in range(16 * 256)]
        )

    g_w = rand_u4_slice()
    u_w = rand_u4_slice()
    wg_sc = [f32(rng.uniform(0.002, 0.03)) for _ in range(32)]
    wu_sc = [f32(rng.uniform(0.002, 0.03)) for _ in range(32)]
    wg_sum = [rng.randint(0, 2048 * 15) for _ in range(32)]
    wu_sum = [rng.randint(0, 2048 * 15) for _ in range(32)]
    g_oscale = f32(1.125 if is_sh else 1.0)
    u_oscale = f32(0.875 if is_sh else 1.0)

    def dp_u4_r2_py(w4: Tuple[int, int, int, int], sx: List[int], ko: int, a0: int, a1: int, has1: bool) -> Tuple[int, int]:
        for ww, off in ((w4[0], 0), (w4[1], 8), (w4[2], 16), (w4[3], 24)):
            lo = ww & 0x0F0F0F0F
            hi = (ww >> 4) & 0x0F0F0F0F
            a0 = dp4a_u8(lo, sx[ko + off], a0)
            a0 = dp4a_u8(hi, sx[ko + off + 4], a0)
            if has1:
                a1 = dp4a_u8(lo, sx[256 + ko + off], a1)
                a1 = dp4a_u8(hi, sx[256 + ko + off + 4], a1)
        return a0, a1

    def run_variant(use_advancing: bool) -> List[int]:
        sx = [0] * 512
        q0_hi = [0] * 256
        q1_hi = [0] * 256
        for tid in range(256):
            sx[tid] = x_u32[0][tid]
            q0_hi[tid] = x_u32[0][256 + tid]
            if m_sub >= 2:
                sx[256 + tid] = x_u32[1][tid]
                q1_hi[tid] = x_u32[1][256 + tid]

        ag0 = [0] * 256
        ag1 = [0] * 256
        au0 = [0] * 256
        au1 = [0] * 256
        wgp_pos = [0] * 256
        wup_pos = [0] * 256
        g_reg: List[Tuple[int, int, int, int]] = [(0, 0, 0, 0)] * 256
        u_reg: List[Tuple[int, int, int, int]] = [(0, 0, 0, 0)] * 256
        ko_base_arr = [0] * 256

        for tid in range(256):
            half = tid >> 7
            lt = tid & 127
            k4 = lt & 3
            lane_off = (b32 & 1) * 128 + lt
            kt_beg = half * 4
            base = lane_off + kt_beg * 256
            wgp_pos[tid] = base
            wup_pos[tid] = base
            ko_base_arr[tid] = kt_beg * 32 + k4
            g_reg[tid] = g_w[base]
            u_reg[tid] = u_w[base]

        for ps in range(2):
            for k in range(4):
                for tid in range(256):
                    ko = ko_base_arr[tid] + k * 32
                    ag0[tid], ag1[tid] = dp_u4_r2_py(g_reg[tid], sx, ko, ag0[tid], ag1[tid], m_sub >= 2)
                    if use_advancing:
                        if k + 1 < 4:
                            wgp_pos[tid] += 256
                            g_reg[tid] = g_w[wgp_pos[tid]]
                        elif ps == 0:
                            wgp_pos[tid] += step_delta_pass
                            g_reg[tid] = g_w[wgp_pos[tid]]
                    else:
                        p_off = ps * 8 * 256
                        if k + 1 < 4:
                            g_reg[tid] = g_w[wgp_pos[tid] + p_off + (k + 1) * 256]
                        elif ps == 0:
                            g_reg[tid] = g_w[wgp_pos[tid] + 8 * 256]

                    au0[tid], au1[tid] = dp_u4_r2_py(u_reg[tid], sx, ko, au0[tid], au1[tid], m_sub >= 2)
                    if use_advancing:
                        if k + 1 < 4:
                            wup_pos[tid] += 256
                            u_reg[tid] = u_w[wup_pos[tid]]
                        elif ps == 0:
                            wup_pos[tid] += step_delta_pass
                            u_reg[tid] = u_w[wup_pos[tid]]
                    else:
                        p_off = ps * 8 * 256
                        if k + 1 < 4:
                            u_reg[tid] = u_w[wup_pos[tid] + p_off + (k + 1) * 256]
                        elif ps == 0:
                            u_reg[tid] = u_w[wup_pos[tid] + 8 * 256]
            if ps == 0:
                for tid in range(256):
                    sx[tid] = q0_hi[tid]
                    if m_sub >= 2:
                        sx[256 + tid] = q1_hi[tid]

        # shfl4 across 4-lane groups (tid & 3)
        def reduce4(arr: List[int]) -> List[int]:
            out = list(arr)
            for base in range(0, 256, 4):
                s = u32(out[base] + out[base + 1] + out[base + 2] + out[base + 3])
                for j in range(4):
                    out[base + j] = s
            return out

        ag0, au0 = reduce4(ag0), reduce4(au0)
        if m_sub >= 2:
            ag1, au1 = reduce4(ag1), reduce4(au1)

        sp_g = [0] * 64
        sp_u = [0] * 64
        for tid in range(256):
            half = tid >> 7
            lt = tid & 127
            k4 = lt & 3
            if half == 1 and k4 == 0:
                col = lt >> 2
                sp_g[col] = ag0[tid]
                sp_u[col] = au0[tid]
                if m_sub >= 2:
                    sp_g[32 + col] = ag1[tid]
                    sp_u[32 + col] = au1[tid]

        out_bits = [0] * (m_sub * 32)
        for tid in range(256):
            half = tid >> 7
            lt = tid & 127
            k4 = lt & 3
            if half == 0 and k4 == 0:
                col = lt >> 2
                wgs7 = u32(wg_sum[col] << 7)
                wus7 = u32(wu_sum[col] << 7)
                wgs_c = f32(wg_sc[col] * g_oscale)
                wus_c = f32(wu_sc[col] * u_oscale)
                for ri in range(m_sub):
                    dg = u32((ag0[tid] if ri == 0 else ag1[tid]) + sp_g[ri * 32 + col])
                    du = u32((au0[tid] if ri == 0 else au1[tid]) + sp_u[ri * 32 + col])
                    sg_i = i32(u32(dg - wgs7 - u32(x_sums[ri] << 3) + (2048 << 10)))
                    su_i = i32(u32(du - wus7 - u32(x_sums[ri] << 3) + (2048 << 10)))
                    gv = f32(f32(sg_i) * f32(wgs_c * x_scales[ri]))
                    uv = f32(f32(su_i) * f32(wus_c * x_scales[ri]))
                    if clamp_limit > 0.0:
                        gv = f32(min(gv, clamp_limit))
                        uv = f32(min(max(uv, -clamp_limit), clamp_limit))
                    silu = f32(gv / f32(1.0 + f32(math.exp(f32(-gv))))) if gv > -88.0 else f32(0.0)
                    out_bits[ri * 32 + col] = f32_bits(f32(silu * uv))
        return out_bits

    return run_variant(False), run_variant(True)


def u3_dp12_py(w0: int, w1: int, w2: int, sx: List[int], xoff: int, rem: int, a0: int, a1: int) -> Tuple[int, int]:
    pairs = (
        (w0 & 0x07070707, (w0 >> 3) & 0x07070707, 0),
        (((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404), (w1 >> 1) & 0x07070707, 2),
        ((w1 >> 4) & 0x07070707, ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606), 4),
        ((w2 >> 2) & 0x07070707, (w2 >> 5) & 0x07070707, 6),
    )
    for ka, kb, off in pairs:
        a0 = dp4a_u8(ka, sx[xoff + off], a0)
        a0 = dp4a_u8(kb, sx[xoff + off + 1], a0)
        if rem >= 2:
            a1 = dp4a_u8(ka, sx[260 + xoff + off], a1)
            a1 = dp4a_u8(kb, sx[260 + xoff + off + 1], a1)
    return a0, a1


def simulate_u3_r2_kernel(
    seed: int,
    variant: str,
    rem: int,
    edge: str,
    block_start: int = 0,
    pad_stride: int = 65,
    missing_emit_end_sync: bool = False,
) -> Tuple[Tuple, Tuple]:
    """Bit-exact 0-ULP reference (old unrolled/indexed) vs Wave M8-A (wp+=768u, recomputed rh/dp,
    rw.s_wmax[0..1], folded emit_row loop) for R==2 U3_g256 dense/argmax/argmax_range.

    Also enforces GuardedArray OOB trapping on `w_u4` (length exactly `12 * 256` uint4s) so an unguarded
    `wc[768u]` on step==3 raises IndexError immediately.
    """
    rng = random.Random(seed)
    local_b = 0
    glob_b64 = block_start + local_b
    logical_n_out = glob_b64 * 64 + (37 if edge == "tail_vocab_oob" else 64)
    out_scale = f32(1.0 / 64.0) if edge != "nan_inf_guard" else f32(1.0)

    # Generate 2 rows of float32 inputs [2][2048] and prequantized x_u32 [2][512], x_scales[2]
    x_f32 = [[f32(0.0)] * 2048 for _ in range(2)]
    x_u32 = [[0x80808080] * 512 for _ in range(2)]
    x_scales = [f32(0.0), f32(0.0)]
    for ri in range(rem):
        if (edge == "all_zero_row0" and ri == 0) or (edge == "all_zero_row1" and ri == 1):
            continue
        amax = f32(0.0)
        for k in range(2048):
            v = f32(rng.uniform(-2.0, 2.0))
            x_f32[ri][k] = v
            amax = f32(max(amax, abs(v)))
        sc = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
        inv = f32(127.0 / amax) if amax > 0.0 else f32(0.0)
        x_scales[ri] = sc
        for w in range(512):
            p, _ = u4_pack4_u8(x_f32[ri][w * 4], x_f32[ri][w * 4 + 1], x_f32[ri][w * 4 + 2], x_f32[ri][w * 4 + 3], inv)
            x_u32[ri][w] = p

    # Weights: EXACTLY 12 * 256 uint4s (strictly trapped by GuardedArray!)
    if edge == "tie_equal_logits":
        # Identical weight across all 64 rows so tie-break must pick smallest valid id!
        lane_w = [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32)) for _ in range(12 * 4)]
        w_u4 = GuardedArray([lane_w[(idx // 256) * 4 + (idx & 3)] for idx in range(12 * 256)])
        m_one = (rng.randint(0, 1000) << 16) | f32_to_fp16_bits(0.025)
        w_meta = GuardedArray([(m_one, m_one) for _ in range(256)])
    else:
        w_u4 = GuardedArray(
            [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32))
             for _ in range(12 * 256)]
        )
        w_meta = GuardedArray(
            [((rng.randint(0, 1800) << 16) | f32_to_fp16_bits(rng.uniform(-0.05, 0.05)),
              (rng.randint(0, 1800) << 16) | f32_to_fp16_bits(rng.uniform(-0.05, 0.05)))
             for _ in range(256)]
        )

    inline_f32 = (variant == "argmax_f32")

    def run_impl(use_m8a: bool) -> Tuple:
        sx = [0] * 520
        sxs = [0] * 16
        rw_wmax = [f32(0.0)] * 8
        q_hi0 = [0x80808080] * 256
        q_hi1 = [0x80808080] * 256
        xsc_reg = [f32(0.0), f32(0.0)]

        if inline_f32:
            # Quantize rem rows into sx[ri*260 + pad_t] and q_hi0/q_hi1
            for ri in range(rem):
                amax = f32(0.0)
                for tid in range(256):
                    for base in (tid * 4, (256 + tid) * 4):
                        for j in range(4):
                            amax = f32(max(amax, abs(x_f32[ri][base + j])))
                sc = f32(amax * f32(1.0 / 127.0)) if amax > 0.0 else f32(0.0)
                inv = f32(127.0 / amax) if amax > 0.0 else f32(0.0)
                xsc_reg[ri] = sc
                wsum_lo = [0] * 8
                wsum_hi = [0] * 8
                for tid in range(256):
                    pad_t = (tid >> 6) * 65 + (tid & 63)
                    if amax > 0.0:
                        p0, ls0 = u4_pack4_u8(*x_f32[ri][tid * 4 : tid * 4 + 4], inv)
                        p1, ls1 = u4_pack4_u8(*x_f32[ri][(256 + tid) * 4 : (256 + tid) * 4 + 4], inv)
                    else:
                        p0, p1, ls0, ls1 = 0x80808080, 0x80808080, 4 * 128, 4 * 128
                    sx[ri * 260 + pad_t] = p0
                    if ri == 0:
                        q_hi0[tid] = p1
                    else:
                        q_hi1[tid] = p1
                    wsum_lo[tid >> 5] = u32(wsum_lo[tid >> 5] + ls0)
                    wsum_hi[tid >> 5] = u32(wsum_hi[tid >> 5] + ls1)
                for g4 in range(4):
                    sxs[ri * 8 + g4] = u32(wsum_lo[g4 * 2] + wsum_lo[g4 * 2 + 1])
                    sxs[ri * 8 + 4 + g4] = u32(wsum_hi[g4 * 2] + wsum_hi[g4 * 2 + 1])
            if use_m8a:
                rw_wmax[0] = xsc_reg[0]
                rw_wmax[1] = xsc_reg[1]
        else:
            for tid in range(256):
                rh = tid >> 7
                lt = tid & 127
                grp = lt >> 5
                dp = grp * 65 + (lt & 31) * 2
                if rh < rem:
                    lo0 = x_u32[rh][lt * 2 + 0]
                    lo1 = x_u32[rh][lt * 2 + 1]
                    sx[rh * 260 + dp + 0] = lo0
                    sx[rh * 260 + dp + 1] = lo1
                    q_hi0[tid] = x_u32[rh][256 + lt * 2 + 0]
                    q_hi1[tid] = x_u32[rh][256 + lt * 2 + 1]
                    sxs[rh * 8 + grp] = u32(sxs[rh * 8 + grp] + dp4a_u8(lo0, 0x01010101, dp4a_u8(lo1, 0x01010101, 0)))
                    sxs[rh * 8 + 4 + grp] = u32(
                        sxs[rh * 8 + 4 + grp] + dp4a_u8(q_hi0[tid], 0x01010101, dp4a_u8(q_hi1[tid], 0x01010101, 0))
                    )

        acc0 = [f32(0.0)] * 256
        acc1 = [f32(0.0)] * 256
        a0 = [0] * 256
        a1 = [0] * 256
        wp_pos = [tid for tid in range(256)]
        wa = [w_u4[wp_pos[tid]] for tid in range(256)]

        for step in range(4):
            g = step >> 1
            c = step & 1
            for tid in range(256):
                k4 = tid & 3
                gidx = g * 4 + k4
                xoff = k4 * 65 + c * 32
                wc_base = wp_pos[tid] if use_m8a else (tid + step * 3 * 256)
                wbv = w_u4[wc_base + 256]
                a0[tid], a1[tid] = u3_dp12_py(wa[tid][0], wa[tid][1], wa[tid][2], sx, xoff + 0, rem, a0[tid], a1[tid])
                c0 = wa[tid][3]
                wcv = w_u4[wc_base + 512]
                a0[tid], a1[tid] = u3_dp12_py(c0, wbv[0], wbv[1], sx, xoff + 8, rem, a0[tid], a1[tid])
                a0[tid], a1[tid] = u3_dp12_py(wbv[2], wbv[3], wcv[0], sx, xoff + 16, rem, a0[tid], a1[tid])
                if step + 1 < 4:
                    wa[tid] = w_u4[wc_base + 768] if use_m8a else w_u4[tid + (step + 1) * 3 * 256]
                a0[tid], a1[tid] = u3_dp12_py(wcv[1], wcv[2], wcv[3], sx, xoff + 24, rem, a0[tid], a1[tid])
                if use_m8a:
                    wp_pos[tid] += 768
                if c == 1:
                    wm = w_meta[tid]
                    m = wm[0] if g == 0 else wm[1]
                    sc = fp16_bits_to_f32(m & 0xFFFF)
                    wsu8 = u32((m >> 16) << 8)
                    d0 = i32(u32((a0[tid] << 1) - wsu8 - u32(sxs[0 * 8 + gidx] * 7) + 256 * 896))
                    acc0[tid] = fmaf32(f32(d0), sc, acc0[tid])
                    if rem >= 2:
                        d1 = i32(u32((a1[tid] << 1) - wsu8 - u32(sxs[1 * 8 + gidx] * 7) + 256 * 896))
                        acc1[tid] = fmaf32(f32(d1), sc, acc1[tid])
                    a0[tid] = 0
                    a1[tid] = 0
            if c == 1 and g == 0:
                for tid in range(256):
                    if inline_f32:
                        pad_t = (tid >> 6) * 65 + (tid & 63)
                        sx[0 * 260 + pad_t] = q_hi0[tid]
                        if rem >= 2:
                            sx[1 * 260 + pad_t] = q_hi1[tid]
                    else:
                        rh = tid >> 7
                        lt = tid & 127
                        dp = (lt >> 5) * (pad_stride if use_m8a else 65) + (lt & 31) * 2
                        if rh < rem:
                            sx[rh * 260 + dp + 0] = q_hi0[tid]
                            sx[rh * 260 + dp + 1] = q_hi1[tid]

        # 4-lane xor reduction (k4 = 0..3)
        def shfl4_f32(arr: List[float]) -> List[float]:
            out = list(arr)
            for b in range(0, 256, 4):
                t01 = f32(out[b] + out[b + 1])
                t23 = f32(out[b + 2] + out[b + 3])
                s = f32(t01 + t23)
                for j in range(4):
                    out[b + j] = s
            return out

        acc0 = shfl4_f32(acc0)
        acc1 = shfl4_f32(acc1)

        if variant == "prequant":
            y_bits: List[int] = []
            for ri in range(rem):
                sc = x_scales[ri]
                for r in range(64):
                    row = glob_b64 * 64 + r
                    if row < logical_n_out:
                        val = f32((acc0[r * 4] if ri == 0 else acc1[r * 4]) * f32(sc * out_scale))
                        y_bits.append(f32_bits(val))
            return tuple(y_bits)

        # Argmax / Argmax_range epilogue (with optional missing_emit_end_sync WAR poisoning!)
        sm = [f32(0.0)] * 64
        results = []
        for ri in range(rem):
            row_xsc = (rw_wmax[ri] if use_m8a else xsc_reg[ri]) if inline_f32 else x_scales[ri]
            for r in range(64):
                row = glob_b64 * 64 + r
                av = acc0[r * 4] if ri == 0 else acc1[r * 4]
                if edge == "nan_inf_guard" and r == 7:
                    v = float("nan")
                else:
                    v = f32(av * f32(row_xsc * out_scale))
                sm[r] = v if (row < logical_n_out and not math.isnan(v)) else float("-inf")
            # Poison: if ri==0 and rem==2 and missing_emit_end_sync, warp 1..7 clobber sm[] with row 1 BEFORE warp 0 reads!
            if use_m8a and missing_emit_end_sync and ri == 0 and rem == 2:
                sc1 = rw_wmax[1] if inline_f32 else x_scales[1]
                for r in range(64):
                    sm[r] = f32(acc1[r * 4] * f32(sc1 * out_scale))
            m_val = float("-inf")
            m_idx = logical_n_out
            for r in range(64):
                vr = sm[r]
                ir = (glob_b64 * 64 + r) if vr > float("-inf") else logical_n_out
                if vr > m_val or (vr == m_val and ir < m_idx):
                    m_val = vr
                    m_idx = ir
            esum = f32(0.0)
            if m_val > float("-inf"):
                for r in range(64):
                    vr = sm[r]
                    if vr > float("-inf") and vr > f32(m_val - 20.0):
                        esum = f32(esum + f32(math.exp(f32(vr - m_val))))
            results.append((f32_bits(m_val), m_idx, f32_bits(esum)))
        return tuple(results)

    return run_impl(False), run_impl(True)


# =============================================================================
# 5. Synthetic Valid-Style Goldens & 16 Single-Fault Negative Mutants (R4 Meta-QA)
# =============================================================================

GOLDEN_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
template <int R, bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, R == 2 ? 4 : 3)
imma_u4_moe_decode_gu_sk2_dedup_rN_256_kernel(const void* const* __restrict__ d_slots_layer,
                                              const float* __restrict__ rl, int n_expert,
                                              int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                              const uint32_t* __restrict__ x_u32,
                                              const float* __restrict__ x_scales,
                                              const uint32_t* __restrict__ x_sums,
                                              float* __restrict__ h_buf,
                                              size_t gate_off, size_t up_off,
                                              size_t gu_scales_off, size_t gu_wsums_off,
                                              int n, int rr, float clamp_limit,
                                              const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                              const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                              float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    constexpr int kSubR = (R == 2) ? 2 : 4;
    constexpr int kSxWords = (R == 2) ? 512 : (kSubR * 512);
    constexpr int kMaxSlots = R * 8;
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a == rr);
    __shared__ union {
        uint32_t sx[kSxWords];
        struct { unsigned int sp_g[kSubR * 32]; unsigned int sp_u[kSubR * 32]; } sp;
        struct { uint64_t wb[2][8]; float tv[kMaxSlots]; } rt;
    } sm;
    __shared__ int32_t s_ti[kMaxSlots];
    if (!is_sh) {
        if (tid < kMaxSlots) s_ti[tid] = (tid < rr) ? d_ids[tid] : -1;
        __syncthreads();
    }
    int cnt = 1; uint64_t dst_pack = 0ULL; uint64_t tok_pack = 0ULL; int eid = 0;
    if (!is_sh) {
        eid = s_ti[a];
        if (eid < 0) return;
        for (int idx = 0; idx < (a >> 3) * 8; ++idx) { if (s_ti[idx] == eid) return; }
        dst_pack = uint64_t(a); tok_pack = uint64_t(a >> 3);
    }
    const uint8_t* g_ptr0 = is_sh ? sh_gate_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + gate_off);
    const uint8_t* u_ptr0 = is_sh ? sh_up_base : (static_cast<const uint8_t*>(d_slots_layer[eid]) + up_off);
    const int h0 = tid >> 7;
    const int lt0 = tid & 127;
    const int k40 = lt0 & 3;
    const int kt0 = (R == 2) ? (h0 * 4) : (h0 * 8);
    const size_t w_base = size_t(b32 >> 1) * 16u * 256u + size_t((b32 & 1) * 128 + lt0) + size_t(kt0) * 256u;
    const uint4* wgp = reinterpret_cast<const uint4*>(g_ptr0) + w_base;
    const uint4* wup = reinterpret_cast<const uint4*>(u_ptr0) + w_base;

    if constexpr (R == 2) {
        const int m_sub = min(2, cnt);
        const uint32_t dt_sub = uint32_t(dst_pack & 0xFFFFu) | (uint32_t(tok_pack & 0xFFFFu) << 16);
        const uint32_t* x0 = x_u32 + size_t((dt_sub >> 16) & 0xFFu) * 512u;
        sm.sx[tid] = x0[tid];
        const uint32_t q0_hi = x0[256 + tid];
        uint32_t q1_hi = 0u;
        if (m_sub >= 2) {
            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;
            sm.sx[256 + tid] = x1[tid];
            q1_hi = x1[256 + tid];
        }
        __syncthreads();
        if (tid == 0) {
            s_ti[0] = eid;
            s_ti[1] = int32_t(dt_sub);
        }
        const int ko_base = kt0 * 32 + k40;
        unsigned int ag0 = 0u, ag1 = 0u, au0 = 0u, au1 = 0u;
        uint4 g = wgp[0];
        uint4 u = wup[0];
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
#pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int ko = ko_base + k * 32;
                dp_u4_r2(g, sm.sx + ko, sm.sx + 256 + ko, ag0, ag1, m_sub >= 2);
                if (k + 1 < 4) { wgp += 256u; g = wgp[0]; } else if (pass == 0) { wgp += 8u * 256u - 3u * 256u; g = wgp[0]; }
                asm volatile("" ::: "memory");
                dp_u4_r2(u, sm.sx + ko, sm.sx + 256 + ko, au0, au1, m_sub >= 2);
                if (k + 1 < 4) { wup += 256u; u = wup[0]; } else if (pass == 0) { wup += 8u * 256u - 3u * 256u; u = wup[0]; }
            }
            if (pass == 0) {
                __syncthreads();
                sm.sx[tid] = q0_hi;
                if (m_sub >= 2) sm.sx[256 + tid] = q1_hi;
                __syncthreads();
            }
        }
        const int half = tid >> 7;
        const int lt = tid & 127;
        const int k4 = lt & 3;
        __syncthreads();
        if (half == 1 && k4 == 0) {
            const int col = lt >> 2;
            sm.sp.sp_g[col] = ag0; sm.sp.sp_u[col] = au0;
        }
        __syncthreads();
        if (half == 0 && k4 == 0) {
            const int ep_eid = s_ti[0];
            const uint32_t ep_dt = uint32_t(s_ti[1]);
            const uint8_t* ep_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);
            const uint8_t* g_ptr = is_sh ? sh_gate_base : (ep_base + gate_off);
            const uint8_t* u_ptr = is_sh ? sh_up_base : (ep_base + up_off);
            (void)ep_dt; (void)g_ptr; (void)u_ptr;
        }
    }
}

template <int R, int RowStride = 520>
__device__ __forceinline__ void u3_dp12_u4_rN(uint32_t w0, uint32_t w1, uint32_t w2,
                                              const uint32_t* __restrict__ sx, int xoff, int rem,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    auto dp2 = [&](uint32_t ka, uint32_t kb, int off) { (void)ka; (void)kb; (void)off; };
    dp2(w0 & 0x07070707u, (w0 >> 3) & 0x07070707u, 0);
    dp2(((w0 >> 6) & 0x03030303u) | ((w1 << 2) & 0x04040404u), (w1 >> 1) & 0x07070707u, 2);
    asm volatile("" ::: "memory");
    dp2((w1 >> 4) & 0x07070707u, ((w1 >> 7) & 0x01010101u) | ((w2 << 1) & 0x06060606u), 4);
    dp2((w2 >> 2) & 0x07070707u, (w2 >> 5) & 0x07070707u, 6);
}

__device__ __forceinline__ void
u3_load_prequant_r2_g0(const uint32_t* __restrict__ x_u32, int row_base, int rem,
                       uint32_t* sx, uint32_t* sxs,
                       uint32_t& q_hi0, uint32_t& q_hi1) {
    const int tid = int(threadIdx.x);
    (void)x_u32; (void)row_base; (void)rem; (void)sx; (void)sxs; (void)q_hi0; (void)q_hi1; (void)tid;
    __syncthreads();
}

__device__ __forceinline__ void
u3_quant_f32_r2_g0(const float* __restrict__ x_f32, int row_base, int rem,
                   uint32_t* sx, uint32_t* sxs, float* s_wmax, uint32_t* s_wsum,
                   uint32_t& q0_hi, uint32_t& q1_hi) {
    const int tid = int(threadIdx.x);
    float sc0 = 0.0f, sc1 = 0.0f;
#pragma unroll 1
    for (int ri = 0; ri < rem; ++ri) {
        if (ri == 0) sc0 = 1.0f; else sc1 = 1.0f;
        __syncthreads();
    }
    if (tid == 0) {
        s_wmax[0] = sc0;
        s_wmax[1] = sc1;
    }
    __syncthreads();
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* __restrict__ w_u4, const uint2* __restrict__ w_meta,
                                      const uint32_t* __restrict__ x_u32, const float* __restrict__ x_scales,
                                      float* __restrict__ y, int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int rem = min(R, total_rows);
    constexpr int kRowStride = (R == 2) ? 260 : 520;
    __shared__ uint32_t sx[R * kRowStride];
    __shared__ uint32_t sxs[R * 8];
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    if constexpr (R == 2) {
        u3_load_prequant_r2_g0(x_u32, 0, rem, sx, sxs, q_hi0, q_hi1);
    }
    const uint4* wp = w_u4 + size_t(tid);
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1; const int c = step & 1; const int gidx = g * 4 + k4;
        const int xoff = ((R == 2) ? k4 : gidx) * 65 + c * 32;
        const uint4* wc = wp;
        const uint4 wbv = wc[256u];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, sx, xoff + 0, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        const uint32_t c0 = wa.w;
        const uint4 wcv = wc[512u];
        u3_dp12_u4_rN<R, kRowStride>(c0, wbv.x, wbv.y, sx, xoff + 8, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, sx, xoff + 16, rem, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wc[768u];
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, sx, xoff + 24, rem, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2 wm = w_meta[size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            (void)m;
            if constexpr (R >= 4) { (void)acc3; }
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads();
                    const int rh = tid >> 7;
                    const int lt = tid & 127;
                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                    if (rh < rem) { sx[rh * 260 + dp + 0] = q_hi0; sx[rh * 260 + dp + 1] = q_hi1; }
                    __syncthreads();
                }
            }
        }
    }
    (void)y; (void)x_scales; (void)logical_n_out; (void)out_scale;
}

template <int R, bool INLINE_F32 = false>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* __restrict__ w_u4, const uint2* __restrict__ w_meta,
                                    const float* __restrict__ x_f32, const uint32_t* __restrict__ x_u32,
                                    const float* __restrict__ x_scales, float* __restrict__ bmax,
                                    int32_t* __restrict__ bidx, float* __restrict__ bsum,
                                    int num_blocks, int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int rem = min(R, total_rows);
    constexpr int kRowStride = (R == 2) ? 260 : 520;
    __shared__ union { uint32_t sx[R * kRowStride]; float sm[64]; } u;
    __shared__ uint32_t sxs[R * 8];
    __shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    if constexpr (R == 2) {
        if constexpr (INLINE_F32) {
            u3_quant_f32_r2_g0(x_f32, 0, rem, u.sx, sxs, rw.s_wmax, rw.s_wsum, q_hi0, q_hi1);
        } else {
            u3_load_prequant_r2_g0(x_u32, 0, rem, u.sx, sxs, q_hi0, q_hi1);
        }
    }
    const uint4* wp = w_u4 + size_t(tid);
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1; const int c = step & 1; const int gidx = g * 4 + k4;
        const int xoff = ((R == 2) ? k4 : gidx) * 65 + c * 32;
        const uint4* wc = wp;
        const uint4 wbv = wc[256u];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, u.sx, xoff + 0, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        const uint32_t c0 = wa.w;
        const uint4 wcv = wc[512u];
        u3_dp12_u4_rN<R, kRowStride>(c0, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, u.sx, xoff + 16, rem, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wc[768u];
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 24, rem, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2 wm = w_meta[size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            (void)m;
            if constexpr (R >= 4) { (void)acc3; }
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads();
                    if constexpr (INLINE_F32) {
                        const int pad_t = (tid >> 6) * 65 + (tid & 63);
                        u.sx[0 * 260 + pad_t] = q_hi0;
                        if (1 < rem) u.sx[1 * 260 + pad_t] = q_hi1;
                    } else {
                        const int rh = tid >> 7;
                        const int lt = tid & 127;
                        const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                        if (rh < rem) { u.sx[rh * 260 + dp + 0] = q_hi0; u.sx[rh * 260 + dp + 1] = q_hi1; }
                    }
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();
    auto emit_row = [&](int ri, float acc_v, float row_xsc, bool need_end_sync) {
        (void)ri; (void)acc_v; (void)row_xsc; (void)bmax; (void)bidx; (void)bsum;
        if (need_end_sync) __syncthreads();
    };
    if constexpr (R == 2) {
#pragma unroll 1
        for (int ri = 0; ri < rem; ++ri) {
            const float row_xsc = INLINE_F32 ? rw.s_wmax[ri] : x_scales[ri];
            emit_row(ri, (ri == 0) ? acc0 : acc1, row_xsc, ri + 1 < rem);
        }
    } else {
        emit_row(0, acc0, x_scales[0], 1 < rem);
    }
    (void)num_blocks; (void)logical_n_out; (void)out_scale;
}

template <int R>
__global__ void __launch_bounds__(256, R == 4 ? 3 : 4)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* __restrict__ w_u4, const uint2* __restrict__ w_meta,
                                          const uint32_t* __restrict__ x_u32, const float* __restrict__ x_scales,
                                          float* __restrict__ bmax, int32_t* __restrict__ bidx, float* __restrict__ bsum,
                                          int block_start, int num_blocks, int logical_n_out, int total_rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int k4 = tid & 3;
    const int rem = min(R, total_rows);
    constexpr int kRowStride = (R == 2) ? 260 : 520;
    __shared__ union { uint32_t sx[R * kRowStride]; float sm[64]; } u;
    __shared__ uint32_t sxs[R * 8];
    uint32_t q_hi0 = 0x80808080u, q_hi1 = 0x80808080u;
    if constexpr (R == 2) {
        u3_load_prequant_r2_g0(x_u32, 0, rem, u.sx, sxs, q_hi0, q_hi1);
    }
    const uint4* wp = w_u4 + size_t(tid);
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint4 wa = wp[0];
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1; const int c = step & 1; const int gidx = g * 4 + k4;
        const int xoff = ((R == 2) ? k4 : gidx) * 65 + c * 32;
        const uint4* wc = wp;
        const uint4 wbv = wc[256u];
        u3_dp12_u4_rN<R, kRowStride>(wa.x, wa.y, wa.z, u.sx, xoff + 0, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        const uint32_t c0 = wa.w;
        const uint4 wcv = wc[512u];
        u3_dp12_u4_rN<R, kRowStride>(c0, wbv.x, wbv.y, u.sx, xoff + 8, rem, a0, a1, a2, a3);
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wbv.z, wbv.w, wcv.x, u.sx, xoff + 16, rem, a0, a1, a2, a3);
        if (step + 1 < 4) wa = wc[768u];
        asm volatile("" ::: "memory");
        u3_dp12_u4_rN<R, kRowStride>(wcv.y, wcv.z, wcv.w, u.sx, xoff + 24, rem, a0, a1, a2, a3);
        wp += 768u;
        if (c == 1) {
            const uint2 wm = w_meta[size_t(tid)];
            const uint32_t m = (g == 0) ? wm.x : wm.y;
            (void)m;
            if constexpr (R >= 4) { (void)acc3; }
            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if constexpr (R == 2) {
                if (g == 0) {
                    __syncthreads();
                    const int rh = tid >> 7;
                    const int lt = tid & 127;
                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;
                    if (rh < rem) { u.sx[rh * 260 + dp + 0] = q_hi0; u.sx[rh * 260 + dp + 1] = q_hi1; }
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();
    auto emit_row = [&](int ri, float acc_v, bool need_end_sync) {
        (void)ri; (void)acc_v; (void)bmax; (void)bidx; (void)bsum;
        if (need_end_sync) __syncthreads();
    };
    if constexpr (R == 2) {
#pragma unroll 1
        for (int ri = 0; ri < rem; ++ri) {
            emit_row(ri, (ri == 0) ? acc0 : acc1, ri + 1 < rem);
        }
    } else {
        emit_row(0, acc0, 1 < rem);
    }
    (void)block_start; (void)num_blocks; (void)logical_n_out; (void)out_scale; (void)x_scales;
}
#endif
"""


def _build_golden_style_b() -> str:
    """Second distinct valid style: explicit pre-park `__syncthreads()` after dedup, `step < 3`, conditional `rw` dim."""
    src = GOLDEN_STYLE_A
    # Style B puts explicit convergent __syncthreads() before `if (tid == 0) { s_ti[0] = eid; ... }` AND keeps post-load sync
    src = src.replace(
        "        __syncthreads();\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }",
        "        __syncthreads();\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }\n        __syncthreads();",
        1,
    )
    # Use `step < 3` guard and conditional rw dimensions
    src = src.replace("if (step + 1 < 4) wa = wc[768u];", "if (step < 3) wa = wc[768u];")
    src = src.replace(
        "__shared__ union { float s_wmax[8]; uint32_t s_wsum[8]; } rw;",
        "__shared__ union { float s_wmax[(R == 2 && INLINE_F32) ? 8 : 1]; uint32_t s_wsum[(R == 2 && INLINE_F32) ? 8 : 1]; } rw;",
    )
    src = src.replace("const int rh = tid >> 7;\n                    const int lt = tid & 127;\n                    const int dp = (lt >> 5) * 65 + (lt & 31) * 2;",
                      "const int r_h = tid >> 7;\n                    const int l_t = tid & 127;\n                    const int d_p = (l_t >> 5) * 65 + (l_t & 31) * 2;")
    src = src.replace("if (rh < rem) { sx[rh * 260 + dp + 0] = q_hi0; sx[rh * 260 + dp + 1] = q_hi1; }",
                      "if (r_h < rem) { sx[r_h * 260 + d_p + 0] = q_hi0; sx[r_h * 260 + d_p + 1] = q_hi1; }")
    # Wrap post-K-loop epilogue in a bare scope `{ ... }` (tests unconditional bare-block sync penetration)
    src = src.replace(
        "        const int half = tid >> 7;\n        const int lt = tid & 127;\n        const int k4 = lt & 3;\n        __syncthreads();\n        if (half == 1 && k4 == 0) {\n            const int col = lt >> 2;\n            sm.sp.sp_g[col] = ag0; sm.sp.sp_u[col] = au0;\n        }\n        __syncthreads();\n        if (half == 0 && k4 == 0) {\n            const int ep_eid = s_ti[0];\n            const uint32_t ep_dt = uint32_t(s_ti[1]);\n            const uint8_t* ep_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);\n            const uint8_t* g_ptr = is_sh ? sh_gate_base : (ep_base + gate_off);\n            const uint8_t* u_ptr = is_sh ? sh_up_base : (ep_base + up_off);\n            (void)ep_dt; (void)g_ptr; (void)u_ptr;\n        }",
        "        {\n            const int half = tid >> 7;\n            const int lt = tid & 127;\n            const int k4 = lt & 3;\n            __syncthreads();\n            if (half == 1 && k4 == 0) {\n                const int col = lt >> 2;\n                sm.sp.sp_g[col] = ag0; sm.sp.sp_u[col] = au0;\n            }\n            __syncthreads();\n            if (half == 0 && k4 == 0) {\n                const int ep_eid = s_ti[0];\n                const uint32_t ep_dt = uint32_t(s_ti[1]);\n                const uint8_t* ep_base = is_sh ? nullptr : static_cast<const uint8_t*>(d_slots_layer[ep_eid]);\n                const uint8_t* g_ptr = is_sh ? sh_gate_base : (ep_base + gate_off);\n                const uint8_t* u_ptr = is_sh ? sh_up_base : (ep_base + up_off);\n                (void)ep_dt; (void)g_ptr; (void)u_ptr;\n            }\n        }",
        1,
    )
    # Include top-level DCE-only `float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;` (for R==4 else branch)
    src = src.replace(
        "__shared__ union { float s_wmax[(R == 2 && INLINE_F32) ? 8 : 1]; uint32_t s_wsum[(R == 2 && INLINE_F32) ? 8 : 1]; } rw;",
        "__shared__ union { float s_wmax[(R == 2 && INLINE_F32) ? 8 : 1]; uint32_t s_wsum[(R == 2 && INLINE_F32) ? 8 : 1]; } rw;\n    float xsc0 = 0.0f, xsc1 = 0.0f, xsc2 = 0.0f, xsc3 = 0.0f;",
    )
    return src


GOLDEN_STYLE_B = _build_golden_style_b()


def _replace_once(src: str, old: str, new: str) -> str:
    assert old in src, f"Mutant anchor not found: {old!r}"
    return src.replace(old, new, 1)


def _replace_nth(src: str, old: str, new: str, n_idx: int) -> str:
    pos = -1
    start = 0
    for _ in range(n_idx + 1):
        pos = src.find(old, start)
        assert pos >= 0, f"Mutant anchor #{n_idx} not found: {old!r}"
        start = pos + len(old)
    return src[:pos] + new + src[pos + len(old) :]


MUTANT_SPECS: Sequence[Tuple[str, str, Callable[[str], str]]] = (
    (
        "M01_GU_MISSING_GU_ASM_BARRIER",
        "R1.2_GU_MISSING_GU_BARRIER",
        lambda s: _replace_once(
            s,
            '                asm volatile("" ::: "memory");\n                dp_u4_r2(u,',
            '                dp_u4_r2(u,',
        ),
    ),
    (
        "M02_GU_WRONG_PASS_STEP_4X256",
        "R1.3_GU_WRONG_PASS_STEP_WGP",
        lambda s: _replace_once(s, "wgp += 8u * 256u - 3u * 256u;", "wgp += 8u * 256u - 4u * 256u;"),
    ),
    (
        "M03_GU_KEEP_POFF_HOIST",
        "R1.3_GU_POFF_REMAINS",
        lambda s: _replace_once(
            s,
            "const int ko = ko_base + k * 32;",
            "const size_t p_off = size_t(pass) * 8u * 256u; const int ko = ko_base + k * 32;",
        ),
    ),
    (
        "M04_GU_STI_WAR_NO_PRE_SYNC",
        "R1.4_GU_STI_WAR_RACE",
        lambda s: _replace_once(
            s,
            "        __syncthreads();\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }",
            "        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }\n        __syncthreads();",
        ),
    ),
    (
        "M05_GU_STI_NO_TID0_GUARD",
        "R1.4_GU_STI_NO_TID0_GUARD",
        lambda s: _replace_once(
            s,
            "        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }",
            "        s_ti[0] = eid;\n        s_ti[1] = int32_t(dt_sub);",
        ),
    ),
    (
        "M06_GU_EPILOGUE_STALE_EID",
        "R1.4_GU_EPILOGUE_STALE_CROSS_LOOP_SCALARS",
        lambda s: _replace_once(
            s,
            "const int ep_eid = s_ti[0];",
            "const int ep_eid = eid; (void)s_ti[0];",
        ),
    ),
    (
        "M07_GU_CROSS_LOOP_HALF_LEAK",
        "R1.5_GU_MISSING_POST_LOOP_RECOMPUTE",
        lambda s: _replace_once(
            s,
            "        const int half = tid >> 7;\n        const int lt = tid & 127;\n        const int k4 = lt & 3;",
            "        const int half = h0;\n        const int lt = lt0;\n        const int k4 = k40;",
        ),
    ),
    (
        "M08_GU_BREAK_M5A2_EPILOGUE_NAME",
        "R1.5_GU_EPILOGUE_NAME_BREAKS_M5A2",
        lambda s: _replace_once(
            s,
            "        if (half == 0 && k4 == 0) {",
            "        if (ep_half == 0 && ep_k4 == 0) {",
        ),
    ),
    (
        "M09_U3_DP12_MISSING_MID_BARRIER",
        "R2.1_U3_DP12_MISSING_MID_BARRIER",
        lambda s: _replace_once(
            s,
            '    asm volatile("" ::: "memory");\n    dp2((w1 >> 4)',
            '    dp2((w1 >> 4)',
        ),
    ),
    (
        "M10_U3_LOAD_STILL_HAS_OUT_PARAMS",
        "R2.2_U3_LOAD_PARAM_COUNT",
        lambda s: _replace_once(
            s,
            "u3_load_prequant_r2_g0(const uint32_t* __restrict__ x_u32, int row_base, int rem,\n                       uint32_t* sx, uint32_t* sxs,\n                       uint32_t& q_hi0, uint32_t& q_hi1)",
            "u3_load_prequant_r2_g0(const uint32_t* __restrict__ x_u32, int row_base, int rem,\n                       uint32_t* sx, uint32_t* sxs,\n                       uint32_t& q_hi0, uint32_t& q_hi1, int& out_row_half, int& out_dst_pad)",
        ),
    ),
    (
        "M11_U3_PREQ_ASM_BEFORE_WA_PREFETCH",
        "R2.3_PREQ_ASM3_BEFORE_WA_PREFETCH",
        lambda s: _replace_once(
            s,
            '        if (step + 1 < 4) wa = wc[768u];\n        asm volatile("" ::: "memory");',
            '        asm volatile("" ::: "memory");\n        if (step + 1 < 4) wa = wc[768u];',
        ),
    ),
    (
        "M12_U3_ARGMAX_MISSING_WP_ADVANCE",
        "R2.3_ARGMAX_NO_WP_ADVANCE",
        lambda s: _replace_nth(s, "wp += 768u;", "// dropped wp advance", 1),
    ),
    (
        "M13_U3_ARGRNG_WRONG_PAD_64",
        "R2.3_ARGRNG_SWAP_BAD_RECOMPUTE",
        lambda s: _replace_nth(s, "const int dp = (lt >> 5) * 65 + (lt & 31) * 2;", "const int dp = (lt >> 5) * 64 + (lt & 31) * 2;", 2),
    ),
    (
        "M14_U3_QUANT_F32_MISSING_RAW_SYNC",
        "R2.4_U3_QUANT_WMAX_NO_RAW_SYNC",
        lambda s: _replace_once(
            s,
            "    if (tid == 0) {\n        s_wmax[0] = sc0;\n        s_wmax[1] = sc1;\n    }\n    __syncthreads();",
            "    if (tid == 0) {\n        s_wmax[0] = sc0;\n        s_wmax[1] = sc1;\n    }",
        ),
    ),
    (
        "M15_U3_ARGMAX_UNROLLED_EMIT_AND_XSC",
        "R2.4_ARGMAX_NO_FOLDED_EMIT_LOOP",
        lambda s: _replace_once(
            s,
            "#pragma unroll 1\n        for (int ri = 0; ri < rem; ++ri) {\n            const float row_xsc = INLINE_F32 ? rw.s_wmax[ri] : x_scales[ri];\n            emit_row(ri, (ri == 0) ? acc0 : acc1, row_xsc, ri + 1 < rem);\n        }",
            "emit_row(0, acc0, INLINE_F32 ? rw.s_wmax[0] : x_scales[0], 1 < rem);\n        if (1 < rem) emit_row(1, acc1, INLINE_F32 ? rw.s_wmax[1] : x_scales[1], false);",
        ),
    ),
    (
        "M16_U3_ARGRNG_LOCAL_STACK_LMEM",
        "R2.3_ARGRNG_LMEM",
        lambda s: _replace_nth(s, "float acc0 = 0.0f,", "float tmp_lmem[2]; float acc0 = 0.0f,", 2),
    ),
    (
        "M17_U3_ARGMAX_R2_XSC_ALIVE",
        "R2.4_ARGMAX_R2_XSC_ALIVE",
        lambda s: _replace_once(
            s,
            "const float row_xsc = INLINE_F32 ? rw.s_wmax[ri] : x_scales[ri];",
            "const float row_xsc = INLINE_F32 ? ((ri == 0) ? xsc0 : xsc1) : x_scales[ri]; (void)rw.s_wmax[ri];",
        ),
    ),
    (
        "M18_GU_STI_SYNC_INSIDE_COND_BRANCH",
        "R1.4_GU_STI_WAR_RACE",
        lambda s: _replace_once(
            s,
            "        if (m_sub >= 2) {\n            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;\n            sm.sx[256 + tid] = x1[tid];\n            q1_hi = x1[256 + tid];\n        }\n        __syncthreads();\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }",
            "        if (m_sub >= 2) {\n            const uint32_t* x1 = x_u32 + size_t((dt_sub >> 24) & 0xFFu) * 512u;\n            sm.sx[256 + tid] = x1[tid];\n            q1_hi = x1[256 + tid];\n            __syncthreads();\n        }\n        if (tid == 0) {\n            s_ti[0] = eid;\n            s_ti[1] = int32_t(dt_sub);\n        }\n        __syncthreads();",
        ),
    ),
)


# =============================================================================
# 6. Compact Table-Driven Test Suite (R1..R4)
# =============================================================================

class TestWaveM8A1U4ExpertsVgpr64(unittest.TestCase):
    # --- R3 Table 1: gu_sk2_dedup<2> WAR/RAW Poisoning + Advancing-Pointer 0-ULP CCT ---
    def test_r3_gu_sti_war_race_poisoning_and_post_sync_proof(self) -> None:
        # Table columns: (case_id, s_ti_init, n, a, is_sh, pre_sync_expected, post_sync_expected)
        s_ti_base = [10, 20, 30, 40, 50, 60, 70, 80, 99, 20, 31, 41, 51, 61, 71, 81]
        cases = (
            # Unique expert in tok=1 (a=8, eid=99): Warp 0 writes s_ti[0]=99 -> Warps 1..7 see s_ti[0]==99 and return -> DEADLOCK!
            ("a8_unique_tok1_deadlock", s_ti_base, 2, 8, False, "DEADLOCK_PARTIAL_RETURN", "OK"),
            # Dedup expert across tok=0/1 (a=1, eid=20, also at s_ti[9]): Warp 0 writes s_ti[0]=20 -> Warps 1..7 set first_in_tok=false -> cnt=1 != 2 CORRUPTION!
            ("a1_dedup_2tok_corrupt", s_ti_base, 2, 1, False, "CORRUPT_WARP_DIVERGENCE", "OK"),
            # Unique expert in tok=1 last slot (a=15, eid=81): Warp 0 writes s_ti[0]=81 -> Warps 1..7 early return -> DEADLOCK!
            ("a15_last_slot_deadlock", s_ti_base, 2, 15, False, "DEADLOCK_PARTIAL_RETURN", "OK"),
            # Duplicate expert inside tok=1 (a=9, eid=20 already in s_ti[1]): all warps exit early before parking
            ("a9_dup_in_tok0_all_exit", s_ti_base, 2, 9, False, "EXITED_ALL", "EXITED_ALL"),
            # Shared expert slot (a=16, is_sh=True): never reads s_ti in dedup
            ("a16_shared_slot", s_ti_base, 2, 16, True, "OK", "OK"),
            # a=0 (tok=0, slot=0, eid=10 unique): s_ti[0] overwritten with same value 10, s_ti[1] overwritten with dt_sub
            ("a0_tok0_slot0_dt_clash", [10, 0, 30, 40, 50, 60, 70, 80, 99, 20, 31, 41, 51, 61, 71, 81], 2, 0, False, "OK", "OK"),
        )
        for cid, sti, n, a, is_sh, exp_pre, exp_post in cases:
            with self.subTest(case=cid):
                st_lock, res_lock = simulate_gu_sti_race(sti, n, a, is_sh, "lockstep")
                st_pre, _ = simulate_gu_sti_race(sti, n, a, is_sh, "pre_sync_poison")
                st_post, res_post = simulate_gu_sti_race(sti, n, a, is_sh, "post_sync_safe")
                self.assertEqual(st_pre, exp_pre, f"{cid}: pre-sync poisoning mismatch")
                self.assertEqual(st_post, exp_post, f"{cid}: post-sync safe status mismatch")
                self.assertEqual(st_post, st_lock)
                self.assertEqual(res_post, res_lock)

    def test_r3_gu_advancing_pointer_0ulp_cct_and_wrong_step_counterexample(self) -> None:
        # Table columns: (seed, m_sub, is_sh, clamp_limit, edge)
        cct_rows = (
            (101, 1, False, 7.0, "normal"),
            (102, 2, False, 7.0, "normal"),
            (103, 2, True, 0.0, "normal"),
            (104, 1, True, 5.5, "all_zero"),
            (105, 2, False, 7.0, "all_zero"),
            (106, 2, False, 7.0, "cancel_large"),
            (107, 2, True, 3.0, "cancel_large"),
        )
        for seed, m_sub, is_sh, cl, edge in cct_rows:
            with self.subTest(seed=seed, m_sub=m_sub, is_sh=is_sh, cl=cl, edge=edge):
                ref_b, new_b = simulate_gu_sk2_dedup_r2(seed, m_sub, is_sh, cl, edge, step_delta_pass=1280)
                self.assertEqual(new_b, ref_b, "0-ULP mismatch on advancing-pointer gu_sk2_dedup<2>!")
        # Counterexample: wrong Pass 0->1 delta (8*256 - 4*256 = 1024 instead of 1280) MUST diverge!
        ref_b, bad_b = simulate_gu_sk2_dedup_r2(102, 2, False, 7.0, "normal", step_delta_pass=1024)
        self.assertNotEqual(bad_b, ref_b, "Counterexample with +1024 step MUST diverge from 0-ULP reference!")

    # --- R3 Table 2: u3_rN<2> (rh, dp) Bijection + Guarded wp+=768u + rw.s_wmax + emit_row 0-ULP CCT ---
    def test_r3_u3_rh_dp_256tid_bijection_and_pad64_counterexample(self) -> None:
        seen = set()
        for tid in range(256):
            rh = tid >> 7
            lt = tid & 127
            grp = lt >> 5
            dp_orig = grp * 65 + (lt & 31) * 2
            dp_recomp = (lt >> 5) * 65 + (lt & 31) * 2
            self.assertEqual(dp_recomp, dp_orig)
            idx0 = rh * 260 + dp_recomp + 0
            idx1 = rh * 260 + dp_recomp + 1
            self.assertLess(idx1, 520)
            self.assertNotIn(idx0, seen)
            self.assertNotIn(idx1, seen)
            seen.add(idx0)
            seen.add(idx1)
        # Every valid non-padding slot in both 260-word halves (2 * 4 * 64 = 512) is covered bijectively!
        self.assertEqual(len(seen), 512)
        for rh in range(2):
            for grp in range(4):
                pad_slot = rh * 260 + grp * 65 + 64
                self.assertNotIn(pad_slot, seen, f"Padding slot {pad_slot} must remain untouched!")

    def test_r3_u3_r2_0ulp_cct_and_poisoning_counterexamples(self) -> None:
        # Table columns: (seed, variant, rem, edge, block_start)
        cct_rows = (
            (201, "prequant", 1, "normal", 0),
            (202, "prequant", 2, "normal", 0),
            (203, "prequant", 2, "all_zero_row1", 0),
            (204, "prequant", 2, "tail_vocab_oob", 1936),
            (205, "argmax_preq", 1, "normal", 0),
            (206, "argmax_preq", 2, "normal", 0),
            (207, "argmax_preq", 2, "tie_equal_logits", 1936),
            (208, "argmax_preq", 2, "nan_inf_guard", 0),
            (209, "argmax_f32", 1, "normal", 0),
            (210, "argmax_f32", 2, "normal", 0),
            (211, "argmax_f32", 2, "all_zero_row0", 0),
            (212, "argmax_f32", 2, "all_zero_row1", 0),
            (213, "argmax_f32", 2, "tie_equal_logits", 0),
            (214, "argmax_f32", 2, "tail_vocab_oob", 1936),
            (215, "argmax_range", 1, "normal", 1936),
            (216, "argmax_range", 2, "normal", 1936),
            (217, "argmax_range", 2, "tie_equal_logits", 1936),
            (218, "argmax_range", 2, "tail_vocab_oob", 1936),
        )
        for seed, variant, rem, edge, bstart in cct_rows:
            with self.subTest(seed=seed, variant=variant, rem=rem, edge=edge, bstart=bstart):
                ref_o, new_o = simulate_u3_r2_kernel(seed, variant, rem, edge, block_start=bstart)
                self.assertEqual(new_o, ref_o, f"0-ULP mismatch for {variant} rem={rem} edge={edge}!")

        # Counterexample 1: wrong `* 64` stride instead of `* 65` MUST diverge on g=1!
        ref_o, bad_pad = simulate_u3_r2_kernel(202, "prequant", 2, "normal", pad_stride=64)
        self.assertNotEqual(bad_pad, ref_o, "Counterexample with pad_stride=64 MUST diverge!")

        # Counterexample 2: missing `need_end_sync` in folded `emit_row` loop for rem==2 MUST corrupt row 0!
        ref_o, bad_sync = simulate_u3_r2_kernel(210, "argmax_f32", 2, "normal", missing_emit_end_sync=True)
        self.assertNotEqual(bad_sync, ref_o, "Counterexample missing emit_row end sync MUST corrupt row 0!")

    # --- R4: Meta-QA (2 Distinct Valid Goldens 0-FP + 16 Single-Fault Negative Mutants 100% Exact Kill) ---
    def test_r4_meta_qa_goldens_zero_fp(self) -> None:
        for name, src in (("GOLDEN_STYLE_A", GOLDEN_STYLE_A), ("GOLDEN_STYLE_B", GOLDEN_STYLE_B)):
            with self.subTest(golden=name):
                errs = audit_wave_m8a1_sources(src)
                self.assertEqual(errs, [], f"{name} produced false positive(s): {errs}")

    def test_r4_meta_qa_16_negative_mutants_exact_kill(self) -> None:
        self.assertGreaterEqual(len(MUTANT_SPECS), 16)
        for mname, expected_tag, mutate_fn in MUTANT_SPECS:
            with self.subTest(mutant=mname):
                mutated = mutate_fn(GOLDEN_STYLE_A)
                errs = audit_wave_m8a1_sources(mutated)
                self.assertTrue(
                    any(expected_tag in e for e in errs),
                    f"Mutant {mname} NOT killed by expected tag `{expected_tag}`! Actual errs={errs}",
                )

    # --- R1 & R2: Live-Repo Static Contract Audit ---
    def test_r1_live_repo_gu_sk2_dedup_contract(self) -> None:
        src = U4_EXPERTS_HIP.read_text(encoding="utf-8")
        errs = audit_r1_gu_sk2_dedup(src)
        self.assertEqual(errs, [], "R1 Live-Repo violations:\n  - " + "\n  - ".join(errs))

    def test_r2_live_repo_u3_rN_vgpr64_contract(self) -> None:
        src = U4_EXPERTS_HIP.read_text(encoding="utf-8")
        errs = audit_r2_u3_rN_vgpr64(src)
        self.assertEqual(errs, [], "R2 Live-Repo violations:\n  - " + "\n  - ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
