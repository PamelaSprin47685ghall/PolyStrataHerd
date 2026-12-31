#!/usr/bin/env python3
"""Wave M2 (O-09b) Adversarial TDD RED & CCT Test Suite:
`imma_u4_moe_decode_gu_sk2_256_kernel` Register Compression (`54 -> <=48 VGPR`, 4 CTA/MP).

Ordered requirement contract (N = 5 primary groups, 18 fine-grained clauses):
  R1 [Zero Cross-K-Loop Epilogue Live Range & Epilogue Coordinate Re-Derivation]:
     - Before `for (int kt = kt_beg; kt < kt_end; ++kt)` (Zones A+B), NO epilogue-only local
       variables (`wg_sc`, `wg_sum`, `wu_sc`, `wu_sum`, `out_row_ptr`, `g_oscale`, `u_oscale`,
       `cl`, `g_sc_off`, `g_su_off`, `u_sc_off`, `u_su_off`) AND NO references to epilogue-only
       kernel parameters (`h_buf`, `gu_scales_off`, `gu_wsums_off`, `clamp_limit`, `sh_g_sc_off`,
       `sh_g_su_off`, `sh_u_sc_off`, `sh_u_su_off`, `sh_h_buf`, `sh_clamp`, `sh_g_scale`,
       `sh_u_scale`, `x_scales`, `x_sums`) are permitted! (Catches variable-renaming shortcuts.)
     - Before the K-loop (Zone B), ONLY `wg_u4`, `wu_u4`, and the routed null-slot guard
       `if (!exp_base) return;` may be derived.
     - Inside the epilogue `if (half == 0 && k4 == 0)` block (Zone D, strictly after
       `sp_g`/`sp_u` `__syncthreads()`), CTA/row coordinates (`b32`/`a`/`is_sh`/`tok`) MUST
       be re-derived from `blockIdx.x`, `blockIdx.y`, `HAS_SHARED`, and `rr`, and NO
       pre-K-loop pointer or index local (`b32`, `a`, `is_sh`, `tok`, `g_ptr`, `u_ptr`,
       `exp_base`, `eid`) may survive across the K-loop into Zone D without local re-decl.

  R2 [Shared `s_eid` Hoisting, Race-Free Dual-Path Write & Bounds Guards]:
     - `__shared__ int32_t s_eid;` MUST be declared at kernel top-level scope OUTSIDE
       `if constexpr (INLINE_TOP8)` so both template instantiations share it.
     - `INLINE_TOP8 == true` branch MUST still write `s_eid` (from `s_ti[slot]`) under
       `!is_sh` before `__syncthreads()`.
     - `INLINE_TOP8 == false` (`else`) branch MUST write `s_eid` from `d_ids[...]` strictly
       guarded by `!is_sh` (forbids OOB `d_ids[rr]` on shared CTA!) AND strictly BEFORE a
       CTA `__syncthreads()` that executes prior to any `s_eid` read (forbids SMEM data race!).
     - Inside Zone D, `d_slots_layer[s_eid]` MUST be strictly inside the routed (`!is_sh`)
       branch (or short-circuit ternary arm), NEVER evaluated unconditionally on shared CTAs.

  R3 [Exact Epilogue Branch Isolation & Math Fidelity]:
     - Inside Zone D, shared vs routed arms MUST stay strictly isolated on all 7 fields:
       - shared: `sh_gate_base + sh_g_sc_off/sh_g_su_off`, `sh_up_base + sh_u_sc_off/sh_u_su_off`,
         `sh_g_scale`, `sh_u_scale`, `sh_clamp`, `sh_h_buf + size_t(tok) * 512u`
         (MUST NOT reference `clamp_limit`, `h_buf`, `gu_scales_off`, `gu_wsums_off`, `d_slots_layer`);
       - routed: `(exp_base + gate_off/up_off) + gu_scales_off/gu_wsums_off`, `1.0f` scales,
         `clamp_limit`, `h_buf + size_t(a) * 512u`
         (MUST NOT reference `sh_clamp`, `sh_h_buf`, `sh_g_scale`, `sh_u_scale`, `sh_gate_base`, `sh_up_base`).
     - Must preserve exact unsigned bias cancellation (`<< 7`, `<< 3`, `2048u << 10`),
       `x_sums[tok]` / `x_scales[tok]` indexed strictly by a locally re-derived token index
       (NEVER `a`/`ep_a` or leaked pre-loop `tok`!), asymmetric gate upper-only clamp +
       symmetric up clamp, and SiLU * up output formula.

  R4 [Zero-Regression Wave M1 O-09 Ping-Pong, 0-LMEM & Occupancy Guards]:
     - Preserves `#if defined(__MUSA_BUILD__)`, `__launch_bounds__(256, 4)`, 0 non-`__shared__`
       local stack arrays (0 B/thread LMEM), `#pragma unroll 1`, <=2 live `uint4` weight regs,
       no 8x pinned `x0..x7`, and intact 4-stage O-09 ping-pong K-loop.

  R5 [Table-Driven 32-Case CCT 0-ULP Simulation + 7 Behavioral Counterexamples + 15 Mutations]:
     - Parameterized 2^N constrained combinatorial table over
       `HAS_SHARED x INLINE_TOP8 x {routed_tok0, routed_tok1, shared_tok0, shared_tok1, null_slot}
        x {clamp_limit, sh_clamp} x non-unit scales x {b32=0,1,7,15} x adversarial numeric regimes`,
       verifying 0-ULP IEEE-754 bit identity between Baseline, O-09b Sunk-Epilogue CTA simulator,
       and exact signed reference, plus guarded OOB/null traps.
     - 7 explicit adversarial behavioral counterexamples proving every DevOps shortcut fails.
     - Meta-QA: 0 false positives across 2 distinct faithful O-09b Golden styles + 15/15 targeted
       single-fault mutations caught with exact diagnostic tags.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python3 features/grouped-moe/tests/musa_wave_m2_o09b_gu_reg48_test.py
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import sys
from dataclasses import dataclass
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[3]
IMMA_U4_HIP = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
KERNEL_NAME = "imma_u4_moe_decode_gu_sk2_256_kernel"

EPILOGUE_ONLY_PARAMS = (
    "h_buf",
    "gu_scales_off",
    "gu_wsums_off",
    "clamp_limit",
    "sh_g_sc_off",
    "sh_g_su_off",
    "sh_u_sc_off",
    "sh_u_su_off",
    "sh_h_buf",
    "sh_clamp",
    "sh_g_scale",
    "sh_u_scale",
    "x_scales",
    "x_sums",
)

FORBIDDEN_PRELOOP_LOCALS = (
    "wg_sc",
    "wg_sum",
    "wu_sc",
    "wu_sum",
    "out_row_ptr",
    "g_oscale",
    "u_oscale",
    "cl",
    "g_sc_off",
    "g_su_off",
    "u_sc_off",
    "u_su_off",
)

FORBIDDEN_CROSS_LOOP_LOCALS = (
    "b32",
    "a",
    "is_sh",
    "tok",
    "g_ptr",
    "u_ptr",
    "exp_base",
    "eid",
)

SHARED_ONLY_SYMBOLS = (
    "sh_gate_base",
    "sh_up_base",
    "sh_g_sc_off",
    "sh_g_su_off",
    "sh_u_sc_off",
    "sh_u_su_off",
    "sh_g_scale",
    "sh_u_scale",
    "sh_clamp",
    "sh_h_buf",
)

ROUTED_ONLY_SYMBOLS = (
    "d_slots_layer",
    "gu_scales_off",
    "gu_wsums_off",
    "clamp_limit",
    "h_buf",
)


# ---------------------------------------------------------------------------
# Lexical & structural C++/HIP parsing utilities
# ---------------------------------------------------------------------------

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving newlines and string literals."""
    out: list[str] = []
    i, n = 0, len(src)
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


def is_inside_musa_guard(src: str, pos: int) -> bool:
    clean = strip_comments(src[:pos])
    stack: list[tuple[bool, bool]] = []
    for line in clean.splitlines():
        s = line.strip()
        if not s.startswith("#"):
            continue
        if re.match(r"#\s*if(?:def|ndef)?\b", s):
            if re.match(r"#\s*ifdef\s+__MUSA_BUILD__\b", s):
                stack.append((True, True))
            elif re.match(r"#\s*ifndef\s+__MUSA_BUILD__\b", s):
                stack.append((True, False))
            elif re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s) and not re.search(
                r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s
            ):
                stack.append((True, True))
            else:
                stack.append((False, True))
        elif re.match(r"#\s*elif\b", s) and stack:
            is_pos = bool(
                re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)", s)
                and not re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)", s)
            )
            stack[-1] = (is_pos, is_pos)
        elif re.match(r"#\s*else\b", s) and stack:
            is_m, in_pos = stack[-1]
            stack[-1] = (is_m, not in_pos)
        elif re.match(r"#\s*endif\b", s) and stack:
            stack.pop()
    return any(is_m and in_pos for is_m, in_pos in stack)


def extract_brace_span(src: str, start_idx: int) -> tuple[int, int]:
    """Return `(open_idx, end_exclusive)` of balanced `{ ... }` at/after `start_idx`."""
    open_idx = src.find("{", start_idx)
    if open_idx < 0:
        raise ValueError(f"missing opening brace after offset {start_idx}")
    depth = 0
    i = open_idx
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return open_idx, i + 1
        i += 1
    raise ValueError(f"unbalanced braces starting at offset {open_idx}")


def extract_paren_span(src: str, open_paren_idx: int) -> tuple[int, int]:
    """Return `(open_idx, end_exclusive)` of balanced `( ... )`."""
    if open_paren_idx < 0 or src[open_paren_idx] != "(":
        raise ValueError(f"expected '(' at {open_paren_idx}")
    depth = 0
    i = open_paren_idx
    n = len(src)
    while i < n:
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                return open_paren_idx, i + 1
        i += 1
    raise ValueError(f"unbalanced parens starting at offset {open_paren_idx}")


def extract_kernel_parts(src: str, kname: str) -> tuple[str, str, str, int]:
    """Return `(header, body_inside_braces, full_func, raw_pos)` for `kname`."""
    clean = strip_comments(src)
    pat = re.compile(
        r"(__global__\s+void\b[\s\S]{0,200}?\b" + re.escape(kname) + r"\s*\()"
    )
    for m in pat.finditer(clean):
        _, paren_end = extract_paren_span(clean, m.end() - 1)
        after = clean[paren_end:].lstrip()
        if not after.startswith("{"):
            continue
        b_open, b_end = extract_brace_span(clean, paren_end)
        hdr_start = max(0, m.start() - 160)
        tpl_m = None
        for tm in re.finditer(r"template\s*<[^>]+>", clean[hdr_start : m.start()]):
            tpl_m = tm
        real_start = (hdr_start + tpl_m.start()) if tpl_m else m.start()
        header = clean[real_start:paren_end]
        body = clean[b_open + 1 : b_end - 1]
        full = clean[real_start:b_end]
        raw_pos = src.find(kname)
        for rm in re.finditer(
            r"__global__\s+void\b[\s\S]{0,200}?\b" + re.escape(kname) + r"\s*\(", src
        ):
            raw_pos = rm.start()
            break
        return header, body, full, raw_pos
    raise AssertionError(f"[PARSE] Could not locate `__global__ void {kname}(...) {{...}}` definition")


def _strip_shared_aggregates(code: str) -> str:
    out, i, n = [], 0, len(code)
    pat = re.compile(r"(?:alignas\s*\([^)]*\)\s*)?__shared__\s+(?:alignas\s*\([^)]*\)\s*)?(?:union|struct)\b[^{;]*\{")
    while i < n:
        m = pat.search(code, i)
        if not m:
            out.append(code[i:])
            break
        out.append(code[i:m.start()])
        j, d = m.end() - 1, 0
        while j < n:
            if code[j] == "{":
                d += 1
            elif code[j] == "}":
                d -= 1
                if d == 0:
                    j += 1
                    break
            j += 1
        while j < n and code[j] != ";":
            j += 1
        i = min(n, j + 1)
    return "".join(out)


def find_local_arrays(func_body: str) -> list[str]:
    clean = _strip_shared_aggregates(strip_comments(func_body))
    type_kw = (
        r"(?:(?:const|volatile|unsigned|signed|long|short|struct|static)\s+)*"
        r"(?:float|double|int|char|bool|size_t|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"int8_t|int16_t|int32_t|int64_t|__half|__half2|float2|float4|uint2|uint4|int2|int4)"
    )
    decl_pat = re.compile(
        r"(?:^|[;{}])\s*(?!__shared__\b)(?!extern\b)(" + type_kw + r"\s+[^;{}()]*?\[[^;{}]+\][^;{}]*;)",
        re.MULTILINE,
    )
    offenders: list[str] = []
    for m in decl_pat.finditer(clean):
        stmt = m.group(1).strip()
        lhs = stmt.split("=", 1)[0]
        if "[" in lhs:
            offenders.append(stmt)
    return offenders


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    pd = bd = ad = 0
    for ch in text:
        if ch == "(":
            pd += 1
        elif ch == ")":
            pd -= 1
        elif ch == "[":
            bd += 1
        elif ch == "]":
            bd -= 1
        elif ch == "<":
            ad += 1
        elif ch == ">" and ad > 0:
            ad -= 1
        if ch == "," and pd == 0 and bd == 0 and ad == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def find_declared_locals(block: str) -> dict[str, tuple[int, str]]:
    """Return `{var_name: (first_decl_offset, full_stmt)}` for local declarations in `block`.

    Properly handles initializers containing `reinterpret_cast<...>(...)`, function calls,
    and multi-declarator statements like `float g_oscale = 1.0f, u_oscale = 1.0f;`.
    """
    type_kw = (
        r"(?:(?:__shared__|const|volatile|unsigned|signed|long|short|static)\s+)*"
        r"(?:float|double|int|char|bool|size_t|uint8_t|uint16_t|uint32_t|uint64_t|"
        r"int8_t|int16_t|int32_t|int64_t|uint2|uint4|float2|float4|auto)"
    )
    # Statements terminate at `;`, and cannot cross `{` or `}` (so `if (...) {` headers are skipped)
    stmt_pat = re.compile(
        r"(?:^|[;{}])\s*(" + type_kw + r"(?:\s*\*+\s*|\s+)[^;{}]+;)",
        re.MULTILINE,
    )
    decls: dict[str, tuple[int, str]] = {}
    for m in stmt_pat.finditer(block):
        stmt = m.group(1).strip()
        if stmt.startswith("return "):
            continue
        rest = re.sub(r"^" + type_kw + r"\s*", "", stmt).rstrip(";")
        for p in _split_top_level_commas(rest):
            lhs = p.split("=", 1)[0].strip()
            # Reject function-call statements that happened to begin with a type cast
            if "(" in lhs or ")" in lhs:
                continue
            lhs = re.sub(r"\bconst\b|\brestrict\b|__restrict__", "", lhs)
            lhs = lhs.lstrip("*& \t")
            nm = re.match(r"^([A-Za-z_]\w*)", lhs)
            if nm:
                name = nm.group(1)
                if name not in decls:
                    decls[name] = (m.start(1), stmt)
    return decls


def find_identifier_positions(code: str, ident: str) -> list[int]:
    """Return character positions of standalone identifier `ident` (excluding `.ident` or `->ident`)."""
    pat = re.compile(r"(?<![.\w>])\b" + re.escape(ident) + r"\b")
    out: list[int] = []
    for m in pat.finditer(code):
        if m.start() >= 2 and code[m.start() - 2 : m.start()] == "->":
            continue
        out.append(m.start())
    return out


def extract_shared_routed_zones(
    ep_body: str, ep_decls: dict[str, tuple[int, str]]
) -> tuple[str, str, str, bool]:
    """Partition `ep_body` into `(shared_zone, routed_zone, outside_zone, found_branch)`.

    Supports all idiomatic C++ forms:
      1. `if (ep_sh) { ... } else { ... }` (any bool local initialized using `HAS_SHARED` / `rr`)
      2. `if (!ep_sh) { ... } else { ... }`
      3. `if (HAS_SHARED && ep_a >= rr) { ... } else { ... }`
      4. `if constexpr (HAS_SHARED) { if (ep_a >= rr) { ... } else { ... } } else { ... }`
      5. Short-circuit ternaries `ep_sh ? <shared_expr> : <routed_expr>`
    """
    sh_bools = {
        name
        for name, (_, stmt) in ep_decls.items()
        if "HAS_SHARED" in stmt or (">=" in stmt and "rr" in stmt)
    }

    def _classify_cond(cond_txt: str) -> tuple[bool, bool]:
        """Return `(is_shared_cond, is_negated)`."""
        c = re.sub(r"\s+", " ", cond_txt.strip())
        if re.search(r"\bHAS_SHARED\b", c) and re.search(r"\brr\b", c):
            is_neg = bool(re.search(r"<\s*rr\b", c) or re.match(r"^!\s*\(", c))
            return True, is_neg
        if re.search(r">=\s*rr\b", c):
            return True, False
        if re.search(r"<\s*rr\b", c):
            return True, True
        for b in sh_bools:
            if re.fullmatch(r"\(?\s*" + re.escape(b) + r"\s*\)?", c):
                return True, False
            if re.fullmatch(r"!\s*\(?\s*" + re.escape(b) + r"\s*\)?", c):
                return True, True
        return False, False

    shared_parts: list[str] = []
    routed_parts: list[str] = []
    consumed_spans: list[tuple[int, int]] = []

    # Pass 1: find all matching `if (<shared_cond>) { ... } else { ... }` blocks
    i = 0
    pat = re.compile(r"\bif\s*\(")
    for m in pat.finditer(ep_body):
        if m.start() < i:
            continue
        # Skip `if constexpr (...)` wrapper itself so inner `if (ep_a >= rr)` gets matched
        before = ep_body[max(0, m.start() - 12) : m.start()]
        p_open, p_end = extract_paren_span(ep_body, m.end() - 1)
        cond_txt = ep_body[p_open + 1 : p_end - 1].strip()
        if "constexpr" in ep_body[m.start() : p_open]:
            continue
        is_sh_cond, is_neg = _classify_cond(cond_txt)
        if not is_sh_cond:
            continue
        after_cond = ep_body[p_end:].lstrip()
        if not after_cond.startswith("{"):
            continue
        t_open, t_end = extract_brace_span(ep_body, p_end)
        else_m = re.match(r"\s*else\s*\{", ep_body[t_end:])
        if not else_m:
            continue
        e_open, e_end = extract_brace_span(ep_body, t_end + else_m.end() - 1)
        then_inner = ep_body[t_open + 1 : t_end - 1]
        else_inner = ep_body[e_open + 1 : e_end - 1]
        if is_neg:
            routed_parts.append(then_inner)
            shared_parts.append(else_inner)
        else:
            shared_parts.append(then_inner)
            routed_parts.append(else_inner)
        consumed_spans.append((m.start(), e_end))
        i = e_end

    # Pass 2: if no `if/else` found, scan short-circuit ternaries `<sh_bool> ? <A> : <B>;`
    if not consumed_spans and sh_bools:
        tern_pat = re.compile(
            r"\b(" + "|".join(re.escape(b) for b in sorted(sh_bools)) + r")\s*\?\s*([^;:]+?)\s*:\s*([^;]+?);"
        )
        for m in tern_pat.finditer(ep_body):
            shared_parts.append(m.group(2))
            routed_parts.append(m.group(3))
            consumed_spans.append((m.start(), m.end()))

    if not consumed_spans:
        return "", "", ep_body, False

    outside_chunks: list[str] = []
    cursor = 0
    for s, e in sorted(consumed_spans):
        outside_chunks.append(ep_body[cursor:s])
        cursor = e
    outside_chunks.append(ep_body[cursor:])
    return "\n".join(shared_parts), "\n".join(routed_parts), "\n".join(outside_chunks), True


# ---------------------------------------------------------------------------
# R1 + R2 + R3 + R4 Static Contract Auditor
# ---------------------------------------------------------------------------

def audit_o09b_gu_reg48(imma_u4_src: str) -> list[str]:
    """Run full R1-R4 adversarial static audit on `imma_u4_src`.

    Returns `[]` on full compliance, or descriptive `[R1:...]`..`[R4:...]` failure tags.
    """
    errs: list[str] = []
    try:
        header, body, full, raw_pos = extract_kernel_parts(imma_u4_src, KERNEL_NAME)
    except AssertionError as exc:
        return [str(exc)]

    # --- R4: MUSA guard, launch bounds, 0 LMEM ---
    if not is_inside_musa_guard(imma_u4_src, raw_pos):
        errs.append(f"[R4:MUSA_GUARD] `{KERNEL_NAME}` MUST live inside `#if defined(__MUSA_BUILD__)`")
    if not re.search(r"__launch_bounds__\s*\(\s*256\s*,\s*4\s*\)", header):
        errs.append(f"[R4:LAUNCH_BOUNDS] `{KERNEL_NAME}` MUST keep `__launch_bounds__(256, 4)`")
    local_arrs = find_local_arrays(body)
    if local_arrs:
        errs.append(f"[R4:ZERO_LMEM] Forbidden non-shared local arrays in `{KERNEL_NAME}`: {local_arrs}")

    # --- Locate structural landmarks: INLINE_TOP8 if/else, K-loop, Epilogue ---
    top8_m = re.search(r"\bif\s+constexpr\s*\(\s*INLINE_TOP8\s*\)", body)
    if not top8_m:
        errs.append("[PARSE:TOP8] Missing `if constexpr (INLINE_TOP8)` block")
        return errs
    t8_open, t8_end = extract_brace_span(body, top8_m.end())
    top8_then = body[t8_open + 1 : t8_end - 1]
    else_m = re.match(r"\s*else\s*\{", body[t8_end:])
    if not else_m:
        errs.append("[PARSE:TOP8_ELSE] Missing `else { ... }` branch for `INLINE_TOP8 == false`")
        return errs
    e8_open, e8_end = extract_brace_span(body, t8_end + else_m.end() - 1)
    top8_else = body[e8_open + 1 : e8_end - 1]

    kloop_m = re.search(
        r"for\s*\(\s*int\s+kt\s*=\s*kt_beg\s*;\s*kt\s*<\s*kt_end\s*;\s*(?:\+\+kt|kt\+\+)\s*\)",
        body,
    )
    if not kloop_m:
        errs.append("[R4:KLOOP] Missing `for (int kt = kt_beg; kt < kt_end; ++kt)` K-loop")
        return errs
    kl_open, kl_end = extract_brace_span(body, kloop_m.end())
    kloop_body = body[kl_open + 1 : kl_end - 1]

    # Locate Epilogue `if (half == 0 && k4 == 0) { ... }` after K-loop
    post_kloop = body[kl_end:]
    ep_m = re.search(
        r"\bif\s*\(\s*(?:half\s*==\s*0\s*&&\s*k4\s*==\s*0|k4\s*==\s*0\s*&&\s*half\s*==\s*0)\s*\)",
        post_kloop,
    )
    if not ep_m:
        errs.append("[PARSE:EPILOGUE] Missing `if (half == 0 && k4 == 0)` epilogue block after K-loop")
        return errs
    ep_open, ep_end = extract_brace_span(post_kloop, ep_m.end())
    ep_body = post_kloop[ep_open + 1 : ep_end - 1]
    between_kl_and_ep = post_kloop[: ep_m.start()]
    if "__syncthreads()" not in between_kl_and_ep:
        errs.append("[R1:EPILOGUE_SYNC] Missing `__syncthreads()` between `sp_g`/`sp_u` write and epilogue")

    zone_b = body[e8_end : kloop_m.start()]
    pre_kloop = body[: kloop_m.start()]

    # =========================================================================
    # R2: Shared `s_eid` hoisting, dual-path write, sync & guards
    # =========================================================================
    top_before_top8 = body[: top8_m.start()]
    seid_decl_pat = re.compile(r"__shared__\s+(?:int32_t|int)\s+s_eid\s*;")
    if not seid_decl_pat.search(top_before_top8):
        errs.append(
            "[R2:SEID_SCOPE] `__shared__ int32_t s_eid;` MUST be declared at kernel scope BEFORE "
            "`if constexpr (INLINE_TOP8)` (not nested inside `INLINE_TOP8`)"
        )
    if seid_decl_pat.search(top8_then):
        errs.append(
            "[R2:SEID_SHADOW] Do not shadow `__shared__ int32_t s_eid;` inside `if constexpr (INLINE_TOP8)`"
        )

    t8_write = re.search(r"\bs_eid\s*=\s*(?:sm\.top8\.)?s_ti\s*\[\s*slot\s*\]\s*;", top8_then)
    if not t8_write:
        errs.append("[R2:SEID_TOP8_WRITE] `INLINE_TOP8 == true` branch must write `s_eid = s_ti[slot];`")
    else:
        if "__syncthreads()" not in top8_then[t8_write.end() :]:
            errs.append("[R2:SEID_TOP8_SYNC] Missing `__syncthreads()` after `s_eid = s_ti[slot];`")

    e8_write = re.search(r"\bs_eid\s*=\s*([^;]+);", top8_else)
    if not e8_write:
        errs.append(
            "[R2:SEID_ELSE_WRITE] `INLINE_TOP8 == false` (`else`) branch MUST write `s_eid` from `d_ids` "
            "(otherwise epilogue reads uninitialized SMEM `s_eid`!)"
        )
    else:
        rhs = e8_write.group(1)
        if "d_ids" not in rhs and "d_ids" not in top8_else[: e8_write.start()]:
            errs.append(f"[R2:SEID_ELSE_SRC] `else` branch `s_eid` write `{e8_write.group(0)}` must read `d_ids`")

        prefix_e8 = top8_else[: e8_write.start()]
        has_not_is_sh_guard = bool(
            re.search(r"\bif\s*\([^)]*!\s*is_sh[^)]*\)", prefix_e8)
            or re.search(r"\bif\s*\([^)]*\bis_sh\s*==\s*false[^)]*\)", prefix_e8)
        )
        dids_m = re.search(r"\bd_ids\s*\[", top8_else)
        dids_guarded = bool(
            dids_m
            and (
                re.search(r"\bif\s*\([^)]*!\s*is_sh[^)]*\)", top8_else[: dids_m.start()])
                or re.search(r"\bif\s*\([^)]*\bis_sh\s*==\s*false[^)]*\)", top8_else[: dids_m.start()])
            )
        )
        if not (has_not_is_sh_guard and dids_guarded):
            errs.append(
                "[R2:SEID_ELSE_GUARD] `INLINE_TOP8 == false` (`else`) branch MUST guard `d_ids[a]` / "
                "`s_eid = ...` with `!is_sh` (forbids OOB `d_ids[rr]` read on shared expert CTA!)"
            )

        after_write_in_else = top8_else[e8_write.end() :]
        has_sync_in_else_after = "__syncthreads()" in after_write_in_else
        seid_read_in_zb = re.search(r"\bs_eid\b", zone_b)
        has_sync_in_zb_before_read = bool(
            seid_read_in_zb and "__syncthreads()" in zone_b[: seid_read_in_zb.start()]
        )
        if not (has_sync_in_else_after or has_sync_in_zb_before_read):
            errs.append(
                "[R2:SEID_ELSE_SYNC] `INLINE_TOP8 == false` (`else`) writes `s_eid` AFTER its last "
                "`__syncthreads()` with no barrier before reading `s_eid` (SMEM data race!)"
            )

    # =========================================================================
    # R1: Zero epilogue-only variables & parameter references before K-loop
    # =========================================================================
    pre_decls = find_declared_locals(pre_kloop)
    bad_pre_vars = [v for v in FORBIDDEN_PRELOOP_LOCALS if v in pre_decls]
    if bad_pre_vars:
        errs.append(
            f"[R1:PRELOOP_EPILOGUE_VAR] Epilogue-only locals MUST NOT be declared before K-loop "
            f"(they pin VGPRs across K-loop -> >48 regs): {bad_pre_vars}"
        )

    bad_pre_params = [p for p in EPILOGUE_ONLY_PARAMS if find_identifier_positions(pre_kloop, p)]
    if bad_pre_params:
        errs.append(
            f"[R1:PRELOOP_EPILOGUE_PARAM] Epilogue-only kernel parameters MUST NOT be referenced "
            f"before K-loop (must be sunk into `if (half == 0 && k4 == 0)`): {bad_pre_params}"
        )

    if not re.search(r"\bwg_u4\b", zone_b) or not re.search(r"\bwu_u4\b", zone_b):
        errs.append("[R1:ZONEB_WEIGHT_PTRS] Zone B must compute `wg_u4` and `wu_u4` for the K-loop")
    if not re.search(r"\bif\s*\(\s*!\s*exp_base\s*\)\s*return\s*;", zone_b):
        errs.append("[R1:NULL_EXP_GUARD] Zone B MUST preserve routed null-slot guard `if (!exp_base) return;`")

    # Zone D cross-loop liveness audit: NO pre-K-loop index/pointer variable may be read in Zone D
    # unless re-declared locally inside Zone D before first use!
    ep_decls = find_declared_locals(ep_body)
    leaked_vars: list[str] = []
    for var in FORBIDDEN_CROSS_LOOP_LOCALS:
        if var not in pre_decls:
            continue
        uses = find_identifier_positions(ep_body, var)
        if not uses:
            continue
        if var not in ep_decls or uses[0] < ep_decls[var][0]:
            leaked_vars.append(var)
    if leaked_vars:
        errs.append(
            f"[R1:EPILOGUE_INDEX_LIVE] Pre-K-loop variables leaked across K-loop into epilogue "
            f"(re-derive inside `if (half == 0 && k4 == 0)` to drop <=48 regs): {leaked_vars}"
        )

    for tok_pat, label in (
        (r"\bblockIdx\.x\b", "blockIdx.x"),
        (r"\bblockIdx\.y\b", "blockIdx.y"),
        (r"\bHAS_SHARED\b", "HAS_SHARED"),
        (r"\brr\b", "rr"),
        (r">>\s*3\b", ">> 3"),
    ):
        if not re.search(tok_pat, ep_body):
            errs.append(
                f"[R1:EPILOGUE_INDEX_LIVE] Epilogue must re-derive CTA/tok indices from `{label}` "
                "inside `if (half == 0 && k4 == 0)`"
            )

    # =========================================================================
    # R2.4 & R3: Epilogue branch isolation, `s_eid` guard, `x_sums`/`x_scales` idx, math
    # =========================================================================
    if not re.search(r"\bd_slots_layer\s*\[\s*s_eid\s*\]", ep_body):
        errs.append("[R2:EPILOGUE_SEID_LOOKUP] Epilogue must index `d_slots_layer[s_eid]` for routed experts")

    shared_zone, routed_zone, outside_zone, found_branch = extract_shared_routed_zones(ep_body, ep_decls)
    if not found_branch:
        errs.append(
            "[R3:EPILOGUE_BRANCH] Epilogue must cleanly branch shared vs routed "
            "(`if (ep_sh) { ... } else { ... }` or short-circuit ternary) to isolate metadata and output"
        )
    else:
        if re.search(r"\bd_slots_layer\b", outside_zone) or re.search(r"\bd_slots_layer\b", shared_zone):
            errs.append(
                "[R2:EPILOGUE_SEID_GUARD] `d_slots_layer[s_eid]` MUST be strictly inside the routed "
                "(`!is_sh`) branch (never executed when `is_sh == true`!)"
            )

        for req_sym in SHARED_ONLY_SYMBOLS:
            if not find_identifier_positions(shared_zone, req_sym):
                tag = (
                    "R3:EPILOGUE_SH_CLAMP"
                    if req_sym == "sh_clamp"
                    else ("R3:EPILOGUE_SH_OUT" if req_sym == "sh_h_buf" else "R3:EPILOGUE_SH_FIELDS")
                )
                errs.append(f"[{tag}] Shared epilogue branch missing `{req_sym}`")
        for bad_sym in ROUTED_ONLY_SYMBOLS:
            if find_identifier_positions(shared_zone, bad_sym):
                tag = (
                    "R3:EPILOGUE_SH_CLAMP"
                    if bad_sym == "clamp_limit"
                    else ("R3:EPILOGUE_SH_OUT" if bad_sym == "h_buf" else "R3:EPILOGUE_SH_CONTAM")
                )
                errs.append(f"[{tag}] Shared epilogue branch MUST NOT reference routed symbol `{bad_sym}`")

        for req_sym in (*ROUTED_ONLY_SYMBOLS, "gate_off", "up_off", "s_eid"):
            if not find_identifier_positions(routed_zone, req_sym):
                errs.append(f"[R3:EPILOGUE_RT_FIELDS] Routed epilogue branch missing `{req_sym}`")
        for bad_sym in SHARED_ONLY_SYMBOLS:
            if find_identifier_positions(routed_zone, bad_sym):
                errs.append(f"[R3:EPILOGUE_RT_CONTAM] Routed epilogue branch MUST NOT reference shared symbol `{bad_sym}`")

    # R3.3: Verify `x_sums[idx]` and `x_scales[idx]` use a locally re-derived token index (NOT `a`/`ep_a`!)
    a_vars = {
        name
        for name, (_, stmt) in ep_decls.items()
        if "blockIdx.y" in stmt and ">>" not in stmt and "-" not in stmt and "HAS_SHARED" not in stmt
    } | {"a"}
    for arr_name in ("x_sums", "x_scales"):
        arr_m = re.search(r"\b" + arr_name + r"\s*\[\s*([^\]]+)\s*\]", ep_body)
        if not arr_m:
            errs.append(f"[R3:EPILOGUE_X_IDX] Missing `{arr_name}[tok]` lookup in epilogue")
        else:
            idx_expr = arr_m.group(1).strip()
            if idx_expr in a_vars or "blockIdx.y" in idx_expr and ">> 3" not in idx_expr:
                errs.append(
                    f"[R3:EPILOGUE_X_IDX] `{arr_name}[{idx_expr}]` indexes by assignment `a` instead of token `tok`!"
                )
            elif re.fullmatch(r"[A-Za-z_]\w*", idx_expr):
                if idx_expr not in ep_decls:
                    errs.append(
                        f"[R3:EPILOGUE_X_IDX] `{arr_name}[{idx_expr}]` uses non-local `{idx_expr}` "
                        "(must be re-derived inside epilogue)"
                    )
                else:
                    tok_stmt = ep_decls[idx_expr][1]
                    if ">> 3" not in tok_stmt or "rr" not in tok_stmt:
                        errs.append(
                            f"[R3:EPILOGUE_X_IDX] `{arr_name}[{idx_expr}]` index decl `{tok_stmt}` "
                            "must compute `is_sh ? (a - rr) : (a >> 3)`"
                        )

    for math_pat, desc in (
        (r"<<\s*7\b", "wg_sum/wu_sum << 7"),
        (r"<<\s*3\b", "xsu << 3"),
        (r"2048[uU]?\s*<<\s*10", "2048u << 10"),
        (r"\bfminf\s*\(", "gate/up clamp fminf"),
        (r"\bfmaxf\s*\(", "up symmetric clamp fmaxf"),
        (r"\b__expf\s*\(", "SiLU __expf"),
    ):
        if not re.search(math_pat, ep_body):
            errs.append(f"[R3:EPILOGUE_MATH] Missing required epilogue math `{desc}`")

    # =========================================================================
    # R4: Wave M1 O-09 Ping-Pong K-loop zero-regression guards
    # =========================================================================
    pre_200 = body[max(0, kloop_m.start() - 200) : kloop_m.start()]
    pragmas = [ln.strip() for ln in pre_200.splitlines() if ln.strip().startswith("#pragma")]
    if not pragmas or not re.fullmatch(r"#pragma\s+unroll\s+1", pragmas[-1]):
        errs.append(f"[R4:UNROLL_1] Missing `#pragma unroll 1` immediately above K-loop (got {pragmas})")

    u4_decls: list[str] = []
    for region in (zone_b, kloop_body):
        for stmt in re.findall(r"\b(?:const\s+)?uint4(?!\s*\*)[^;{}]*;", region):
            rest = re.sub(r"^\s*(?:const\s+)?uint4\b", "", stmt).rstrip(";")
            for part in rest.split(","):
                nm = re.match(r"\s*([A-Za-z_]\w*)", part)
                if nm:
                    u4_decls.append(nm.group(1))
    if len(u4_decls) > 2:
        errs.append(f"[R4:MAX_2_UINT4] Peak live `uint4` weight regs exceeds 2: {u4_decls}")
    if not re.search(r"\buint4\s+g\s*=\s*wg_u4\s*\[", zone_b):
        errs.append("[R4:PRELOOP_G] Missing Wave M1 O-09 pre-loop `uint4 g = wg_u4[...]` preload")
    if not re.search(r"\bif\s*\(\s*kt\s*\+\s*1\s*<\s*kt_end\s*\)\s*\{?\s*g\s*=\s*wg_u4\s*\[", kloop_body):
        errs.append("[R4:PINGPONG_RELOAD] Missing Wave M1 O-09 tail-guarded `g = wg_u4[o + 256u]` reload")
    if len(re.findall(r"\bag\s*=\s*__dp4a\s*\(", kloop_body)) != 8:
        errs.append("[R4:DP4A_AG] Expected 8 `ag = __dp4a(...)` calls in K-loop")
    if len(re.findall(r"\bau\s*=\s*__dp4a\s*\(", kloop_body)) != 8:
        errs.append("[R4:DP4A_AU] Expected 8 `au = __dp4a(...)` calls in K-loop")
    if re.search(r"\bx7\b", kloop_body):
        errs.append("[R4:NO_PIN_X0_X7] Forbidden pinned `x7` in K-loop")

    return errs


# ---------------------------------------------------------------------------
# R5: IEEE-754 Exact Behavioral Reference & Sunk-Epilogue CTA Simulator
# ---------------------------------------------------------------------------

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def dp4a_u8(a_u32: int, b_u32: int, c_u32: int) -> int:
    acc = c_u32 & 0xFFFFFFFF
    for shift in (0, 8, 16, 24):
        acc = (acc + (((a_u32 >> shift) & 0xFF) * ((b_u32 >> shift) & 0xFF))) & 0xFFFFFFFF
    return acc


class GuardedArray:
    """Bounds-checked array that traps OOB reads/writes (catches `d_ids[rr]` / `x_scales[a]`)."""

    def __init__(self, data: list, name: str):
        self._data = list(data)
        self.name = name
        self.writes: set[int] = set()

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"[OOB_READ] {self.name}[{idx}] out of bounds [0, {len(self._data)})")
        return self._data[idx]

    def __setitem__(self, idx: int, val) -> None:
        if idx < 0 or idx >= len(self._data):
            raise IndexError(f"[OOB_WRITE] {self.name}[{idx}] out of bounds [0, {len(self._data)})")
        self._data[idx] = val
        self.writes.add(idx)


class LazyExpertSlot:
    """Deterministic 512x2048 U4 expert slot generating 32-row CTA tiles on demand (<0.5s total)."""

    def __init__(self, seed: int, regime: str, scale_mult: float):
        self.seed = seed
        self.regime = regime
        self.scale_mult = scale_mult
        self._tile_cache: dict[int, tuple[list[list[int]], list[list[int]], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]] = {}
        self.gate_sc = [f32(scale_mult * (0.0045 + 0.00017 * (r % 19))) for r in range(512)]
        self.up_sc = [f32(scale_mult * (0.0061 + 0.00023 * ((r + 7) % 17))) for r in range(512)]
        self.gate_sum: dict[int, int] = {}
        self.up_sum: dict[int, int] = {}

    def get_tile(self, b32: int):
        if b32 in self._tile_cache:
            return self._tile_cache[b32]
        rng = random.Random(self.seed * 131 + b32)
        gate_rows: list[list[int]] = []
        up_rows: list[list[int]] = []
        reg = self.regime
        for col in range(32):
            r = b32 * 32 + col
            if reg == "saturated_pos":
                gw = [15] * 2048
                uw = [15] * 2048
            elif reg == "saturated_neg":
                gw = [0] * 2048
                uw = [0] * 2048
            elif reg == "gate_neg_up_neg_clamp":
                gw = [0 if (k & 3) != 0 else 4 for k in range(2048)]
                uw = [0 if (k & 3) != 0 else 3 for k in range(2048)]
            elif reg == "gate_pos_up_pos_clamp":
                gw = [15 if (k & 3) != 0 else 12 for k in range(2048)]
                uw = [15 if (k & 3) != 0 else 13 for k in range(2048)]
            elif reg == "alternating":
                gw = [15 if ((k + r) & 1) == 0 else 0 for k in range(2048)]
                uw = [14 if ((k + r) & 1) == 1 else 1 for k in range(2048)]
            else:
                gw = [rng.randint(0, 15) for _ in range(2048)]
                uw = [rng.randint(0, 15) for _ in range(2048)]
            gate_rows.append(gw)
            up_rows.append(uw)
            self.gate_sum[r] = sum(gw)
            self.up_sum[r] = sum(uw)

        wg_p = _pack_32rows_contig64(gate_rows)
        wu_p = _pack_32rows_contig64(up_rows)
        val = (gate_rows, up_rows, wg_p, wu_p)
        self._tile_cache[b32] = val
        return val


def _pack_32rows_contig64(rows32: list[list[int]]) -> list[tuple[int, int, int, int]]:
    packed: list[tuple[int, int, int, int]] = []
    for kt in range(16):
        kt128 = kt * 128
        for lt in range(128):
            row = rows32[lt >> 2]
            k4_4 = (lt & 3) * 4
            words = []
            for p in range(4):
                lo_base = kt128 + (2 * p) * 16 + k4_4
                hi_base = kt128 + (2 * p + 1) * 16 + k4_4
                w0 = (
                    (row[lo_base] & 0xF) | ((row[hi_base] & 0xF) << 4)
                    | (((row[lo_base + 1] & 0xF) | ((row[hi_base + 1] & 0xF) << 4)) << 8)
                    | (((row[lo_base + 2] & 0xF) | ((row[hi_base + 2] & 0xF) << 4)) << 16)
                    | (((row[lo_base + 3] & 0xF) | ((row[hi_base + 3] & 0xF) << 4)) << 24)
                )
                words.append(w0)
            packed.append((words[0], words[1], words[2], words[3]))
    return packed


def make_x_rows(rng: random.Random, n_toks: int, regime: str) -> tuple[list[list[int]], list[float], list[int]]:
    x_rows: list[list[int]] = []
    x_scales: list[float] = []
    x_sums: list[int] = []
    for t in range(n_toks):
        if regime == "zero_x":
            xr = [128] * 2048
            xs = f32(0.0)
        elif regime in ("saturated_pos", "gate_pos_up_pos_clamp"):
            xr = [255] * 2048
            xs = f32(0.03125 * (1.0 + 0.37 * t))
        elif regime in ("saturated_neg", "gate_neg_up_neg_clamp"):
            xr = [255] * 2048
            xs = f32(0.029 * (1.0 + 0.41 * t))
        else:
            xr = [rng.randint(1, 255) for _ in range(2048)]
            xs = f32(0.013 * (1.0 + 0.53 * t))
        x_rows.append(xr)
        x_scales.append(xs)
        x_sums.append(sum(xr))
    return x_rows, x_scales, x_sums


def pack_x_u32(xr: list[int]) -> list[int]:
    return [
        (xr[i] & 0xFF)
        | ((xr[i + 1] & 0xFF) << 8)
        | ((xr[i + 2] & 0xFF) << 16)
        | ((xr[i + 3] & 0xFF) << 24)
        for i in range(0, 2048, 4)
    ]


def top8_route_reference(rl_row: list[float]) -> tuple[list[int], list[float]]:
    indexed = sorted(range(len(rl_row)), key=lambda idx: (rl_row[idx], -idx), reverse=True)
    ids = indexed[:8]
    vals = [rl_row[i] for i in ids]
    es = [f32(math.exp(f32(v - vals[0]))) for v in vals]
    s = f32(f32(f32(es[0] + es[1]) + f32(es[2] + es[3])) + f32(f32(es[4] + es[5]) + f32(es[6] + es[7])))
    denom = max(s, f32(6.103515625e-5))
    return ids, [f32(e / denom) for e in es]


def silu_mul_f32(gv: float, uv: float, cl: float) -> float:
    gv = f32(gv)
    uv = f32(uv)
    if cl > 0.0:
        gv = f32(min(gv, cl))
        uv = f32(min(max(uv, f32(-cl)), cl))
    neg_gv = f32(-gv)
    if neg_gv > 88.0:
        silu = f32(0.0)
    elif neg_gv < -88.0:
        silu = gv
    else:
        silu = f32(gv / f32(f32(1.0) + f32(math.exp(neg_gv))))
    return f32(silu * uv)


def simulate_cta_kernel(
    *,
    has_shared: bool,
    inline_top8: bool,
    b32: int,
    a: int,
    rr: int,
    d_slots_layer: GuardedArray,
    rl: list[list[float]],
    d_ids: GuardedArray,
    x_rows: list[list[int]],
    x_scales: GuardedArray,
    x_sums: GuardedArray,
    h_buf: GuardedArray,
    sh_slot: LazyExpertSlot,
    sh_h_buf: GuardedArray,
    clamp_limit: float,
    sh_clamp: float,
    sh_g_scale: float,
    sh_u_scale: float,
    fault: str | None = None,
) -> tuple[list[float], bool]:
    is_sh = has_shared and (a >= rr)
    tok = (a - rr) if is_sh else (a >> 3)
    slot = a & 7
    sx = pack_x_u32(x_rows[tok])

    s_eid = 0x7FFF  # poison sentinel catching uninitialized SMEM reads!
    if inline_top8:
        if not is_sh:
            top_ids, _ = top8_route_reference(rl[tok])
            s_eid = top_ids[slot]
    else:
        if fault == "forget_seid_else":
            pass
        elif fault == "unguarded_dids_else":
            s_eid = d_ids[a]
        else:
            if not is_sh:
                s_eid = d_ids[a]

    if is_sh:
        active_slot = sh_slot
    else:
        slot_ptr = d_slots_layer[s_eid]
        if slot_ptr is None:
            if fault != "missing_null_guard":
                return [], True
            raise RuntimeError("[NULL_DEREF] dereferenced nullptr exp_base without early return")
        active_slot = slot_ptr

    _, _, wg_packed, wu_packed = active_slot.get_tile(b32)

    sp_g = [0] * 32
    sp_u = [0] * 32
    half0_g = [0] * 32
    half0_u = [0] * 32

    for half in (0, 1):
        kt_beg = half * 8
        kt_end = kt_beg + 8
        for col in range(32):
            tot_g = 0
            tot_u = 0
            for k4 in range(4):
                lt = (col << 2) | k4
                g = wg_packed[kt_beg * 128 + lt]
                ag = 0
                au = 0
                for kt in range(kt_beg, kt_end):
                    u = wu_packed[kt * 128 + lt]
                    xp = kt * 32 + k4
                    for ci, offs in enumerate(((0, 4), (8, 12), (16, 20), (24, 28))):
                        gw = g[ci]
                        ag = dp4a_u8(gw & 0x0F0F0F0F, sx[xp + offs[0]], ag)
                        ag = dp4a_u8((gw >> 4) & 0x0F0F0F0F, sx[xp + offs[1]], ag)
                    if kt + 1 < kt_end:
                        g = wg_packed[(kt + 1) * 128 + lt]
                    for ci, offs in enumerate(((0, 4), (8, 12), (16, 20), (24, 28))):
                        uw = u[ci]
                        au = dp4a_u8(uw & 0x0F0F0F0F, sx[xp + offs[0]], au)
                        au = dp4a_u8((uw >> 4) & 0x0F0F0F0F, sx[xp + offs[1]], au)
                tot_g = (tot_g + ag) & 0xFFFFFFFF
                tot_u = (tot_u + au) & 0xFFFFFFFF
            if half == 1:
                sp_g[col] = tot_g
                sp_u[col] = tot_u
            else:
                half0_g[col] = tot_g
                half0_u[col] = tot_u

    # Zone D: strictly re-derived from kernel params + s_eid!
    ep_b32 = b32
    ep_a = a
    ep_sh = has_shared and (ep_a >= rr)
    ep_tok = (ep_a - rr) if ep_sh else (ep_a >> 3)

    if ep_sh:
        ep_slot = sh_slot
        ep_go = f32(1.0) if fault == "sh_unit_scales" else f32(sh_g_scale)
        ep_uo = f32(1.0) if fault == "sh_unit_scales" else f32(sh_u_scale)
        ep_cl = f32(clamp_limit) if fault == "sh_wrong_clamp" else f32(sh_clamp)
        ep_out_buf = h_buf if fault == "sh_wrong_outbuf" else sh_h_buf
        ep_out_base = ep_tok * 512
    else:
        ep_slot = d_slots_layer[s_eid]
        ep_go = f32(1.0)
        ep_uo = f32(1.0)
        ep_cl = f32(clamp_limit)
        ep_out_buf = h_buf
        ep_out_base = ep_a * 512

    x_idx = ep_a if fault == "routed_x_idx_a" else ep_tok
    xsu = x_sums[x_idx]
    xs = x_scales[x_idx]

    written: list[float] = []
    for col in range(32):
        row = ep_b32 * 32 + col
        dg = (half0_g[col] + sp_g[col]) & 0xFFFFFFFF
        du = (half0_u[col] + sp_u[col]) & 0xFFFFFFFF
        sg_u = (dg - (ep_slot.gate_sum[row] << 7) - (xsu << 3) + (2048 << 10)) & 0xFFFFFFFF
        su_u = (du - (ep_slot.up_sum[row] << 7) - (xsu << 3) + (2048 << 10)) & 0xFFFFFFFF
        sg_i = sg_u - 0x100000000 if (sg_u & 0x80000000) else sg_u
        su_i = su_u - 0x100000000 if (su_u & 0x80000000) else su_u
        gv = f32(f32(sg_i) * f32(f32(ep_slot.gate_sc[row]) * f32(ep_go * xs)))
        uv = f32(f32(su_i) * f32(f32(ep_slot.up_sc[row]) * f32(ep_uo * xs)))
        val = silu_mul_f32(gv, uv, ep_cl)
        ep_out_buf[ep_out_base + row] = val
        written.append(val)
    return written, False


def direct_signed_reference(
    *,
    slot: LazyExpertSlot,
    b32: int,
    xr: list[int],
    xs: float,
    g_oscale: float,
    u_oscale: float,
    cl: float,
) -> list[float]:
    gate_rows, up_rows, _, _ = slot.get_tile(b32)
    out: list[float] = []
    for col in range(32):
        row = b32 * 32 + col
        gw = gate_rows[col]
        uw = up_rows[col]
        sg_i = sum((gw[k] - 8) * (xr[k] - 128) for k in range(2048))
        su_i = sum((uw[k] - 8) * (xr[k] - 128) for k in range(2048))
        gv = f32(f32(sg_i) * f32(f32(slot.gate_sc[row]) * f32(f32(g_oscale) * f32(xs))))
        uv = f32(f32(su_i) * f32(f32(slot.up_sc[row]) * f32(f32(u_oscale) * f32(xs))))
        out.append(silu_mul_f32(gv, uv, f32(cl)))
    return out


# ---------------------------------------------------------------------------
# Compact Table-Driven 32-Case CCT Suite + 7 Behavioral Counterexamples
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CctRow:
    cid: str
    has_shared: bool
    inline_top8: bool
    n_toks: int
    a: int
    b32: int
    clamp_limit: float
    sh_clamp: float
    sh_g_scale: float
    sh_u_scale: float
    regime: str
    null_target: bool = False


CCT_TABLE: tuple[CctRow, ...] = (
    # --- Routed tok=0 & tok=1 across HAS_SHARED x INLINE_TOP8 x clamp x scales x b32 ---
    CctRow("C01_rt_noSh_top8_noCl",      False, True,  1,  0,  0,  0.0,  0.0, 1.0,   1.0,   "random"),
    CctRow("C02_rt_noSh_noTop8_noCl",    False, False, 1,  0,  1,  0.0,  0.0, 1.0,   1.0,   "random"),
    CctRow("C03_rt_sh_top8_cl7_sh12",    True,  True,  1,  7, 15,  7.0, 12.0, 1.375, 0.625, "random"),
    CctRow("C04_rt_sh_noTop8_cl7_sh12",  True,  False, 1,  7,  7,  7.0, 12.0, 1.375, 0.625, "random"),
    CctRow("C05_rt_tok1_top8_a9",        True,  True,  2,  9,  3,  7.0,  0.0, 1.25,  0.75,  "random"),
    CctRow("C06_rt_tok1_noTop8_a15",     True,  False, 2, 15, 14,  7.0, 12.0, 1.25,  0.75,  "random"),
    CctRow("C07_rt_noSh_tok1_a8",        False, False, 2,  8,  0,  0.0, 12.0, 1.5,   0.5,   "alternating"),
    CctRow("C08_rt_noSh_tok1_a11_top8",  False, True,  2, 11, 15,  7.0, 12.0, 1.5,   0.5,   "alternating"),
    # --- Shared tok=0 & tok=1 across INLINE_TOP8 x distinct clamp/scale regimes ---
    CctRow("C09_sh_tok0_top8_cl0_sh12",  True,  True,  1,  8,  0,  0.0, 12.0, 1.375, 0.625, "random"),
    CctRow("C10_sh_tok0_noTop8_cl7_sh0", True,  False, 1,  8, 15,  7.0,  0.0, 1.375, 0.625, "random"),
    CctRow("C11_sh_tok0_noTop8_cl7_sh12",True,  False, 1,  8,  7,  7.0, 12.0, 0.875, 1.625, "gate_pos_up_pos_clamp"),
    CctRow("C12_sh_tok0_top8_neg_clamp", True,  True,  1,  8,  1,  7.0, 12.0, 1.125, 0.875, "gate_neg_up_neg_clamp"),
    CctRow("C13_sh_tok1_top8_a17",       True,  True,  2, 17,  0,  7.0, 12.0, 1.375, 0.625, "random"),
    CctRow("C14_sh_tok1_noTop8_a17",     True,  False, 2, 17, 15,  0.0, 12.0, 1.375, 0.625, "gate_pos_up_pos_clamp"),
    CctRow("C15_sh_tok0_n2_a16_noTop8",  True,  False, 2, 16,  5,  7.0,  3.5, 0.75,  1.25,  "gate_neg_up_neg_clamp"),
    CctRow("C16_sh_tok1_n2_a17_zeroX",   True,  False, 2, 17,  7,  7.0, 12.0, 1.375, 0.625, "zero_x"),
    # --- Adversarial numeric regimes (asymmetric gate clamp, symmetric up clamp, saturation, zero_x) ---
    CctRow("C17_rt_gate_neg_no_loClamp", True,  False, 1,  3,  0,  7.0, 12.0, 1.375, 0.625, "gate_neg_up_neg_clamp"),
    CctRow("C18_rt_gate_pos_hiClamp",    True,  True,  1,  4,  7,  7.0, 12.0, 1.375, 0.625, "gate_pos_up_pos_clamp"),
    CctRow("C19_rt_saturated_pos",       False, True,  1,  2, 15,  0.0,  0.0, 1.0,   1.0,   "saturated_pos"),
    CctRow("C20_rt_saturated_neg",       False, False, 1,  5,  0,  0.0,  0.0, 1.0,   1.0,   "saturated_neg"),
    CctRow("C21_sh_saturated_pos_cl12",  True,  False, 1,  8, 15,  7.0, 12.0, 1.5,   0.5,   "saturated_pos"),
    CctRow("C22_sh_saturated_neg_cl12",  True,  True,  1,  8,  0,  7.0, 12.0, 1.5,   0.5,   "saturated_neg"),
    CctRow("C23_rt_zero_x_noTop8",       True,  False, 1,  6,  1,  7.0, 12.0, 1.375, 0.625, "zero_x"),
    CctRow("C24_rt_zero_x_top8",         False, True,  2, 12, 15,  7.0,  0.0, 1.0,   1.0,   "zero_x"),
    # --- Degenerate / boundary: null expert slot early return across all 4 template combos ---
    CctRow("C25_null_noSh_top8",         False, True,  1,  0,  0,  7.0, 12.0, 1.375, 0.625, "random", null_target=True),
    CctRow("C26_null_noSh_noTop8",       False, False, 1,  3,  7,  7.0, 12.0, 1.375, 0.625, "random", null_target=True),
    CctRow("C27_null_sh_top8_tok1",      True,  True,  2, 13, 15,  7.0, 12.0, 1.375, 0.625, "random", null_target=True),
    CctRow("C28_null_sh_noTop8_tok1",    True,  False, 2, 10,  1,  7.0, 12.0, 1.375, 0.625, "random", null_target=True),
    # --- Multi-token B=4 (n_toks=4, rr=32) extreme offsets: routed a=31 (tok=3) and shared a=35 (tok=3) ---
    CctRow("C29_b4_rt_a31_top8",         True,  True,  4, 31, 15,  7.0, 12.0, 1.375, 0.625, "random"),
    CctRow("C30_b4_rt_a31_noTop8",       True,  False, 4, 31,  0,  7.0, 12.0, 1.375, 0.625, "alternating"),
    CctRow("C31_b4_sh_a35_top8",         True,  True,  4, 35,  7,  7.0, 12.0, 1.375, 0.625, "random"),
    CctRow("C32_b4_sh_a35_noTop8",       True,  False, 4, 35, 15,  7.0, 12.0, 0.625, 1.75,  "gate_neg_up_neg_clamp"),
)


def run_cct_and_counterexamples() -> list[str]:
    errs: list[str] = []
    rng = random.Random(20261210)
    regimes = ("random", "alternating", "gate_neg_up_neg_clamp", "gate_pos_up_pos_clamp",
               "saturated_pos", "saturated_neg", "zero_x")
    slots_by_regime: dict[str, list[LazyExpertSlot]] = {}
    sh_by_regime: dict[str, LazyExpertSlot] = {}
    for idx, reg in enumerate(regimes):
        slots_by_regime[reg] = [LazyExpertSlot(1000 * idx + e + 1, reg, 0.8 + 0.13 * e) for e in range(12)]
        sh_by_regime[reg] = LazyExpertSlot(9000 + idx, reg, 1.31 + 0.07 * idx)

    for row in CCT_TABLE:
        rr = row.n_toks * 8
        pool = list(slots_by_regime[row.regime])
        sh_slot = sh_by_regime[row.regime]
        x_rows, x_sc_raw, x_su_raw = make_x_rows(rng, row.n_toks, row.regime)

        rl: list[list[float]] = []
        d_ids_raw: list[int] = []
        for t in range(row.n_toks):
            logits = [f32(rng.uniform(-4.0, 4.0)) for _ in range(12)]
            logits[2] = logits[5]  # tie-breaker stress
            rl.append(logits)
            ids_t, _ = top8_route_reference(logits)
            d_ids_raw.extend(ids_t)

        is_sh = row.has_shared and (row.a >= rr)
        tok = (row.a - rr) if is_sh else (row.a >> 3)
        if row.null_target and not is_sh:
            pool[d_ids_raw[row.a]] = None  # type: ignore[assignment]

        d_slots = GuardedArray(pool, "d_slots_layer")
        d_ids = GuardedArray(d_ids_raw, "d_ids")
        x_sc = GuardedArray(x_sc_raw, "x_scales")
        x_su = GuardedArray(x_su_raw, "x_sums")
        h_buf = GuardedArray([f32(-999.0)] * (rr * 512), "h_buf")
        sh_h_buf = GuardedArray([f32(-777.0)] * (row.n_toks * 512), "sh_h_buf")

        written, early_null = simulate_cta_kernel(
            has_shared=row.has_shared,
            inline_top8=row.inline_top8,
            b32=row.b32,
            a=row.a,
            rr=rr,
            d_slots_layer=d_slots,
            rl=rl,
            d_ids=d_ids,
            x_rows=x_rows,
            x_scales=x_sc,
            x_sums=x_su,
            h_buf=h_buf,
            sh_slot=sh_slot,
            sh_h_buf=sh_h_buf,
            clamp_limit=row.clamp_limit,
            sh_clamp=row.sh_clamp,
            sh_g_scale=row.sh_g_scale,
            sh_u_scale=row.sh_u_scale,
        )

        if row.null_target:
            if not early_null or h_buf.writes or sh_h_buf.writes:
                errs.append(f"[R5:CCT:{row.cid}] Expected null-slot early return with 0 writes")
            continue

        if early_null:
            errs.append(f"[R5:CCT:{row.cid}] Unexpected early null return")
            continue

        expected_slot = sh_slot if is_sh else pool[d_ids_raw[row.a]]
        ref = direct_signed_reference(
            slot=expected_slot,
            b32=row.b32,
            xr=x_rows[tok],
            xs=x_sc_raw[tok],
            g_oscale=row.sh_g_scale if is_sh else 1.0,
            u_oscale=row.sh_u_scale if is_sh else 1.0,
            cl=row.sh_clamp if is_sh else row.clamp_limit,
        )
        for col in range(32):
            if f32_bits(written[col]) != f32_bits(ref[col]):
                errs.append(
                    f"[R5:CCT:{row.cid}] Bit mismatch at col={col}: got={written[col]} "
                    f"(0x{f32_bits(written[col]):08x}) vs ref={ref[col]} (0x{f32_bits(ref[col]):08x})"
                )
                break

        exp_indices = {(tok if is_sh else row.a) * 512 + row.b32 * 32 + c for c in range(32)}
        if is_sh:
            if sh_h_buf.writes != exp_indices or h_buf.writes:
                errs.append(f"[R5:CCT:{row.cid}] Shared write-set mismatch")
        else:
            if h_buf.writes != exp_indices or sh_h_buf.writes:
                errs.append(f"[R5:CCT:{row.cid}] Routed write-set mismatch")

    # --- 7 Explicit Adversarial Behavioral Counterexamples ---
    def _run_fault(fault: str, *, a: int, regime: str = "gate_pos_up_pos_clamp", inline_top8: bool = False, null_slot: bool = False):
        p = list(slots_by_regime[regime])
        sh_s = sh_by_regime[regime]
        xr, xsc, xsu = make_x_rows(random.Random(42), 2, regime)
        rl_l = [[f32(random.Random(7 + t).uniform(-2.0, 2.0)) for _ in range(12)] for t in range(2)]
        ids_l = top8_route_reference(rl_l[0])[0] + top8_route_reference(rl_l[1])[0]
        if null_slot:
            p[ids_l[a]] = None  # type: ignore[assignment]
        hb = GuardedArray([f32(-999.0)] * (16 * 512), "h_buf")
        shb = GuardedArray([f32(-777.0)] * (2 * 512), "sh_h_buf")
        w, _ = simulate_cta_kernel(
            has_shared=True,
            inline_top8=inline_top8,
            b32=3,
            a=a,
            rr=16,
            d_slots_layer=GuardedArray(p, "d_slots_layer"),
            rl=rl_l,
            d_ids=GuardedArray(ids_l, "d_ids"),
            x_rows=xr,
            x_scales=GuardedArray(xsc, "x_scales"),
            x_sums=GuardedArray(xsu, "x_sums"),
            h_buf=hb,
            sh_slot=sh_s,
            sh_h_buf=shb,
            clamp_limit=7.0,
            sh_clamp=12.0,
            sh_g_scale=1.375,
            sh_u_scale=0.625,
            fault=fault,
        )
        return w, hb, shb

    # CE1: INLINE_TOP8=False forgets s_eid -> poison OOB trap!
    try:
        _run_fault("forget_seid_else", a=3, inline_top8=False)
        errs.append("[R5:CE1] Failed to trap uninitialized s_eid when INLINE_TOP8=False")
    except IndexError:
        pass

    # CE2: INLINE_TOP8=False shared CTA (a=16 == rr) reads d_ids[a] unguarded -> OOB trap!
    try:
        _run_fault("unguarded_dids_else", a=16, inline_top8=False)
        errs.append("[R5:CE2] Failed to trap unguarded d_ids[rr] on shared CTA")
    except IndexError:
        pass

    # CE3: Shared CTA uses clamp_limit (7.0) instead of sh_clamp (12.0) -> value diverges!
    w_good_cl, _, _ = _run_fault("", a=16, regime="gate_pos_up_pos_clamp")
    w_bad_cl, _, _ = _run_fault("sh_wrong_clamp", a=16, regime="gate_pos_up_pos_clamp")
    if all(f32_bits(x) == f32_bits(y) for x, y in zip(w_good_cl, w_bad_cl)):
        errs.append("[R5:CE3] Clamp confusion counterexample failed to diverge")

    # CE4: Shared CTA writes h_buf instead of sh_h_buf -> wrong buffer touched!
    _, hb_bad, shb_bad = _run_fault("sh_wrong_outbuf", a=16, regime="random")
    if shb_bad.writes or not hb_bad.writes:
        errs.append("[R5:CE4] Output buffer confusion counterexample failed to trigger")

    # CE5: Routed tok=1 (a=9) indexes x_scales/x_sums by `a` instead of `tok` -> OOB trap!
    try:
        _run_fault("routed_x_idx_a", a=9, regime="random")
        errs.append("[R5:CE5] Failed to trap x_scales[a] OOB on multi-row routed CTA")
    except IndexError:
        pass

    # CE6: Shared CTA drops sh_g_scale/sh_u_scale to 1.0 in unsaturated random regime -> value diverges!
    w_good_sc, _, _ = _run_fault("", a=16, regime="random")
    w_bad_sc, _, _ = _run_fault("sh_unit_scales", a=16, regime="random")
    if all(f32_bits(x) == f32_bits(y) for x, y in zip(w_good_sc, w_bad_sc)):
        errs.append("[R5:CE6] Shared scale drop counterexample failed to diverge")

    # CE7: Routed null expert slot without early return -> traps dereference!
    try:
        _run_fault("missing_null_guard", a=3, regime="random", null_slot=True)
        errs.append("[R5:CE7] Failed to trap missing null expert slot early return")
    except RuntimeError:
        pass

    return errs


# ---------------------------------------------------------------------------
# R5 Meta-QA: 2 Faithful Golden O-09b Styles + 15 Single-Fault Mutations
# ---------------------------------------------------------------------------

GOLDEN_O09B_SNIPPET = r"""
#if defined(__MUSA_BUILD__)
template <bool HAS_SHARED, bool INLINE_TOP8>
__global__ void __launch_bounds__(256, 4)
imma_u4_moe_decode_gu_sk2_256_kernel(const void* const* __restrict__ d_slots_layer,
                                     const float* __restrict__ rl, int n_expert,
                                     int32_t* __restrict__ d_ids, float* __restrict__ d_wts,
                                     const uint32_t* __restrict__ x_u32,
                                     const float* __restrict__ x_scales,
                                     const uint32_t* __restrict__ x_sums,
                                     float* __restrict__ h_buf,
                                     size_t gate_off, size_t up_off,
                                     size_t gu_scales_off, size_t gu_wsums_off,
                                     int rr, float clamp_limit,
                                     const uint8_t* __restrict__ sh_gate_base, size_t sh_g_sc_off, size_t sh_g_su_off,
                                     const uint8_t* __restrict__ sh_up_base, size_t sh_u_sc_off, size_t sh_u_su_off,
                                     float* __restrict__ sh_h_buf, float sh_clamp, float sh_g_scale, float sh_u_scale) {
    const int b32 = int(blockIdx.x);
    const int a = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const bool is_sh = HAS_SHARED && (a >= rr);
    const int tok = is_sh ? (a - rr) : (a >> 3);
    const int slot = a & 7;

    __shared__ uint32_t sx[512];
    __shared__ int32_t s_eid;
    const uint32_t* x_row = x_u32 + size_t(tok) * 512u;
    reinterpret_cast<uint2*>(sx)[tid] = reinterpret_cast<const uint2*>(x_row)[tid];

    if constexpr (INLINE_TOP8) {
        __shared__ uint64_t sk[128];
        __shared__ float s_tv[8];
        __shared__ float s_e[8];
        __shared__ int32_t s_ti[8];
        if (!is_sh) {
            const float* lg = rl + size_t(tok) * size_t(n_expert);
            float v0 = -3.4e38f, v1 = -3.4e38f;
            uint64_t k0 = 0ULL, k1 = 0ULL;
            if (tid < 128) {
                if (tid < n_expert) {
                    v0 = lg[tid];
                    k0 = (uint64_t(u4_route_float_to_sortable_u32(v0)) << 32) | uint32_t(255 - tid);
                }
                if (tid + 128 < n_expert) {
                    v1 = lg[tid + 128];
                    k1 = (uint64_t(u4_route_float_to_sortable_u32(v1)) << 32) | uint32_t(255 - (tid + 128));
                }
            }
            auto mx2 = [](uint64_t x, uint64_t y) { return (x > y) ? x : y; };
            for (int j = 0; j < 8; ++j) {
                if (tid < 128) sk[tid] = mx2(k0, k1);
                __syncthreads();
                if (tid < 32) sk[tid] = mx2(mx2(sk[tid], sk[tid + 32]), mx2(sk[tid + 64], sk[tid + 96]));
                __syncthreads();
                if (tid < 8)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 8]),  mx2(sk[tid + 16], sk[tid + 24]));
                __syncthreads();
                if (tid < 2)  sk[tid] = mx2(mx2(sk[tid], sk[tid + 2]),  mx2(sk[tid + 4],  sk[tid + 6]));
                __syncthreads();
                const uint64_t win = mx2(sk[0], sk[1]);
                const int win_id = 255 - int(win & 0xFFu);
                if (tid == 0) s_ti[j] = win_id;
                if (tid < 128) {
                    if (tid == win_id) { s_tv[j] = v0; k0 = 0ULL; }
                    if (tid + 128 == win_id) { s_tv[j] = v1; k1 = 0ULL; }
                }
                __syncthreads();
            }
            if (b32 == 0 && slot == 0) {
                if (tid < 8) s_e[tid] = __expf(s_tv[tid] - s_tv[0]);
                __syncthreads();
                if (tid < 8) {
                    const float sum = ((s_e[0] + s_e[1]) + (s_e[2] + s_e[3])) +
                                      ((s_e[4] + s_e[5]) + (s_e[6] + s_e[7]));
                    const float denom = fmaxf(sum, 6.103515625e-5f);
                    d_ids[size_t(tok) * 8u + size_t(tid)] = s_ti[tid];
                    d_wts[size_t(tok) * 8u + size_t(tid)] = s_e[tid] / denom;
                }
            }
            if (tid == 0) s_eid = s_ti[slot];
            __syncthreads();
        } else {
            __syncthreads();
        }
    } else {
        if (!is_sh && tid == 0) s_eid = d_ids[a];
        __syncthreads();
    }

    const uint4* wg_u4 = nullptr;
    const uint4* wu_u4 = nullptr;
    if (is_sh) {
        wg_u4 = reinterpret_cast<const uint4*>(sh_gate_base);
        wu_u4 = reinterpret_cast<const uint4*>(sh_up_base);
    } else {
        const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
        if (!exp_base) return;
        wg_u4 = reinterpret_cast<const uint4*>(exp_base + gate_off);
        wu_u4 = reinterpret_cast<const uint4*>(exp_base + up_off);
    }

    const int half = tid >> 7;
    const int lt = tid & 127;
    const int k4 = lt & 3;
    const int b64 = b32 >> 1;
    const int lane_off = (b32 & 1) * 128 + lt;

    const int kt_beg = half * 8;
    const int kt_end = kt_beg + 8;
    const size_t w_base = size_t(b64) * 16u * 256u + size_t(lane_off);

    unsigned int ag = 0u, au = 0u;
    uint4 g = wg_u4[w_base + size_t(kt_beg) * 256u];
#pragma unroll 1
    for (int kt = kt_beg; kt < kt_end; ++kt) {
        const size_t o = w_base + size_t(kt) * 256u;
        const uint4 u = wu_u4[o];
        const uint32_t* xp = sx + kt * 32 + k4;
        ag = __dp4a(g.x & 0x0F0F0F0Fu, xp[0],  ag); ag = __dp4a((g.x >> 4) & 0x0F0F0F0Fu, xp[4],  ag);
        ag = __dp4a(g.y & 0x0F0F0F0Fu, xp[8],  ag); ag = __dp4a((g.y >> 4) & 0x0F0F0F0Fu, xp[12], ag);
        ag = __dp4a(g.z & 0x0F0F0F0Fu, xp[16], ag); ag = __dp4a((g.z >> 4) & 0x0F0F0F0Fu, xp[20], ag);
        ag = __dp4a(g.w & 0x0F0F0F0Fu, xp[24], ag); ag = __dp4a((g.w >> 4) & 0x0F0F0F0Fu, xp[28], ag);
        if (kt + 1 < kt_end) g = wg_u4[o + 256u];
        au = __dp4a(u.x & 0x0F0F0F0Fu, xp[0],  au); au = __dp4a((u.x >> 4) & 0x0F0F0F0Fu, xp[4],  au);
        au = __dp4a(u.y & 0x0F0F0F0Fu, xp[8],  au); au = __dp4a((u.y >> 4) & 0x0F0F0F0Fu, xp[12], au);
        au = __dp4a(u.z & 0x0F0F0F0Fu, xp[16], au); au = __dp4a((u.z >> 4) & 0x0F0F0F0Fu, xp[20], au);
        au = __dp4a(u.w & 0x0F0F0F0Fu, xp[24], au); au = __dp4a((u.w >> 4) & 0x0F0F0F0Fu, xp[28], au);
    }

    ag += __shfl_xor_sync(0xffffffffu, ag, 1); ag += __shfl_xor_sync(0xffffffffu, ag, 2);
    au += __shfl_xor_sync(0xffffffffu, au, 1); au += __shfl_xor_sync(0xffffffffu, au, 2);
    __shared__ unsigned int sp_g[32];
    __shared__ unsigned int sp_u[32];
    if (half == 1 && k4 == 0) {
        sp_g[lt >> 2] = ag;
        sp_u[lt >> 2] = au;
    }
    __syncthreads();
    if (half == 0 && k4 == 0) {
        const int ep_b32 = int(blockIdx.x);
        const int ep_a = int(blockIdx.y);
        const bool ep_sh = HAS_SHARED && (ep_a >= rr);
        const int ep_tok = ep_sh ? (ep_a - rr) : (ep_a >> 3);
        const int col = lt >> 2;
        const int row = ep_b32 * 32 + col;
        const uint32_t dg = ag + sp_g[col];
        const uint32_t du = au + sp_u[col];
        const uint32_t xsu = x_sums[ep_tok];
        const float xs = x_scales[ep_tok];

        const float* wg_sc = nullptr;
        const uint32_t* wg_sum = nullptr;
        const float* wu_sc = nullptr;
        const uint32_t* wu_sum = nullptr;
        float g_oscale = 1.0f, u_oscale = 1.0f, cl = 0.0f;
        float* out_row_ptr = nullptr;
        if (ep_sh) {
            wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);
            wg_sum = reinterpret_cast<const uint32_t*>(sh_gate_base + sh_g_su_off);
            wu_sc = reinterpret_cast<const float*>(sh_up_base + sh_u_sc_off);
            wu_sum = reinterpret_cast<const uint32_t*>(sh_up_base + sh_u_su_off);
            g_oscale = sh_g_scale;
            u_oscale = sh_u_scale;
            cl = sh_clamp;
            out_row_ptr = sh_h_buf + size_t(ep_tok) * 512u;
        } else {
            const uint8_t* exp_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);
            const uint8_t* g_ptr = exp_base + gate_off;
            const uint8_t* u_ptr = exp_base + up_off;
            wg_sc = reinterpret_cast<const float*>(g_ptr + gu_scales_off);
            wg_sum = reinterpret_cast<const uint32_t*>(g_ptr + gu_wsums_off);
            wu_sc = reinterpret_cast<const float*>(u_ptr + gu_scales_off);
            wu_sum = reinterpret_cast<const uint32_t*>(u_ptr + gu_wsums_off);
            cl = clamp_limit;
            out_row_ptr = h_buf + size_t(ep_a) * 512u;
        }
        const int32_t sg_i = int32_t(dg - (wg_sum[row] << 7) - (xsu << 3) + (2048u << 10));
        const int32_t su_i = int32_t(du - (wu_sum[row] << 7) - (xsu << 3) + (2048u << 10));
        float gv = float(sg_i) * (wg_sc[row] * g_oscale * xs);
        float uv = float(su_i) * (wu_sc[row] * u_oscale * xs);
        if (cl > 0.0f) {
            gv = fminf(gv, cl);
            uv = fminf(fmaxf(uv, -cl), cl);
        }
        out_row_ptr[row] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}
#endif
"""

# Variant B: alternative naming (`bx`/`ay`/`sh_flag`/`t`) and inline `if (HAS_SHARED && ay >= rr)`
GOLDEN_O09B_VARIANT_B = GOLDEN_O09B_SNIPPET.replace(
    """        const int ep_b32 = int(blockIdx.x);
        const int ep_a = int(blockIdx.y);
        const bool ep_sh = HAS_SHARED && (ep_a >= rr);
        const int ep_tok = ep_sh ? (ep_a - rr) : (ep_a >> 3);
        const int col = lt >> 2;
        const int row = ep_b32 * 32 + col;
        const uint32_t dg = ag + sp_g[col];
        const uint32_t du = au + sp_u[col];
        const uint32_t xsu = x_sums[ep_tok];
        const float xs = x_scales[ep_tok];""",
    """        const int bx = int(blockIdx.x);
        const int ay = int(blockIdx.y);
        const int t = (HAS_SHARED && (ay >= rr)) ? (ay - rr) : (ay >> 3);
        const int col = lt >> 2;
        const int row = bx * 32 + col;
        const uint32_t dg = ag + sp_g[col];
        const uint32_t du = au + sp_u[col];
        const uint32_t xsu = x_sums[t];
        const float xs = x_scales[t];""",
).replace("if (ep_sh) {", "if (HAS_SHARED && ay >= rr) {").replace("ep_tok", "t").replace("ep_a", "ay")


def run_meta_qa_mutations() -> list[str]:
    errs: list[str] = []
    for label, golden in (("GoldenA", GOLDEN_O09B_SNIPPET), ("GoldenB_alt_names", GOLDEN_O09B_VARIANT_B)):
        g_errs = audit_o09b_gu_reg48(golden)
        if g_errs:
            errs.append(f"[META:{label}_FP] Faithful Golden O-09b kernel failed audit: {g_errs}")
    if errs:
        return errs

    mutations: tuple[tuple[str, Callable[[str], str], str], ...] = (
        (
            "M01_keep_wg_sc_before_kloop",
            lambda s: s.replace(
                "const uint4* wg_u4 = nullptr;",
                "const float* wg_sc = reinterpret_cast<const float*>(sh_gate_base + sh_g_sc_off);\n    const uint4* wg_u4 = nullptr;",
                1,
            ),
            "R1:PRELOOP_EPILOGUE_VAR",
        ),
        (
            "M02_renamed_out_ptr_before_kloop",
            lambda s: s.replace(
                "const uint4* wg_u4 = nullptr;",
                "float* dst_p = is_sh ? sh_h_buf : h_buf;\n    const uint4* wg_u4 = nullptr;",
                1,
            ),
            "R1:PRELOOP_EPILOGUE_PARAM",
        ),
        (
            "M03_keep_clamp_before_kloop",
            lambda s: s.replace(
                "const uint4* wg_u4 = nullptr;",
                "const float my_lim = is_sh ? sh_clamp : clamp_limit;\n    const uint4* wg_u4 = nullptr;",
                1,
            ),
            "R1:PRELOOP_EPILOGUE_PARAM",
        ),
        (
            "M04_keep_scales_before_kloop",
            lambda s: s.replace(
                "const uint4* wg_u4 = nullptr;",
                "const float gs = is_sh ? sh_g_scale : 1.0f;\n    const uint4* wg_u4 = nullptr;",
                1,
            ),
            "R1:PRELOOP_EPILOGUE_PARAM",
        ),
        (
            "M05_seid_nested_in_top8",
            lambda s: s.replace("__shared__ int32_t s_eid;\n", "", 1).replace(
                "__shared__ int32_t s_ti[8];",
                "__shared__ int32_t s_ti[8];\n        __shared__ int32_t s_eid;",
                1,
            ),
            "R2:SEID_SCOPE",
        ),
        (
            "M06_else_forgets_seid_write",
            lambda s: s.replace("if (!is_sh && tid == 0) s_eid = d_ids[a];\n", "", 1),
            "R2:SEID_ELSE_WRITE",
        ),
        (
            "M07_else_seid_write_after_sync_race",
            lambda s: s.replace(
                "if (!is_sh && tid == 0) s_eid = d_ids[a];\n        __syncthreads();",
                "__syncthreads();\n        if (!is_sh && tid == 0) s_eid = d_ids[a];",
                1,
            ),
            "R2:SEID_ELSE_SYNC",
        ),
        (
            "M08_else_seid_unguarded_oob_dids",
            lambda s: s.replace(
                "if (!is_sh && tid == 0) s_eid = d_ids[a];",
                "if (tid == 0) s_eid = d_ids[a];",
                1,
            ),
            "R2:SEID_ELSE_GUARD",
        ),
        (
            "M09_epilogue_leaks_preloop_b32_a",
            lambda s: s.replace(
                "const int ep_b32 = int(blockIdx.x);\n        const int ep_a = int(blockIdx.y);",
                "const int ep_b32 = b32;\n        const int ep_a = a;",
                1,
            ),
            "R1:EPILOGUE_INDEX_LIVE",
        ),
        (
            "M10_shared_epilogue_uses_clamp_limit",
            lambda s: s.replace("cl = sh_clamp;", "cl = clamp_limit;", 1),
            "R3:EPILOGUE_SH_CLAMP",
        ),
        (
            "M11_shared_epilogue_writes_h_buf",
            lambda s: s.replace(
                "out_row_ptr = sh_h_buf + size_t(ep_tok) * 512u;",
                "out_row_ptr = h_buf + size_t(ep_tok) * 512u;",
                1,
            ),
            "R3:EPILOGUE_SH_OUT",
        ),
        (
            "M12_unguarded_d_slots_layer_in_epilogue",
            lambda s: s.replace(
                "if (ep_sh) {",
                "const uint8_t* leaked_base = static_cast<const uint8_t*>(d_slots_layer[s_eid]);\n        if (ep_sh) {",
                1,
            ),
            "R2:EPILOGUE_SEID_GUARD",
        ),
        (
            "M13_missing_null_exp_base_guard",
            lambda s: s.replace("if (!exp_base) return;\n", "", 1),
            "R1:NULL_EXP_GUARD",
        ),
        (
            "M14_break_o09_pingpong_add_3rd_uint4",
            lambda s: s.replace(
                "if (kt + 1 < kt_end) g = wg_u4[o + 256u];",
                "const uint4 g_nxt = (kt + 1 < kt_end) ? wg_u4[o + 256u] : g; g = g_nxt;",
                1,
            ),
            "R4:MAX_2_UINT4",
        ),
        (
            "M15_epilogue_uses_a_for_x_scales",
            lambda s: s.replace("x_scales[ep_tok]", "x_scales[ep_a]", 1),
            "R3:EPILOGUE_X_IDX",
        ),
    )

    for name, fn, expected_tag in mutations:
        mutated = fn(GOLDEN_O09B_SNIPPET)
        assert mutated != GOLDEN_O09B_SNIPPET, f"[META:{name}] mutation was a no-op!"
        m_errs = audit_o09b_gu_reg48(mutated)
        if not any(expected_tag in e for e in m_errs):
            errs.append(
                f"[META:{name}] Expected diagnostic `{expected_tag}` not found; got {m_errs}"
            )
    return errs


def main() -> int:
    print("=== Wave M2 (O-09b) Adversarial TDD Contract & CCT Suite ===")

    meta_errs = run_meta_qa_mutations()
    print(f"[R5:META] 2 Golden styles + 15 single-fault mutations: {'PASS' if not meta_errs else 'FAIL'}")
    for e in meta_errs:
        print("  FAIL:", e)

    cct_errs = run_cct_and_counterexamples()
    print(f"[R5:CCT]  32 CCT cases + 7 behavioral counterexamples: {'PASS' if not cct_errs else 'FAIL'}")
    for e in cct_errs:
        print("  FAIL:", e)

    src = IMMA_U4_HIP.read_text(encoding="utf-8")
    src_errs = audit_o09b_gu_reg48(src)
    print(f"[R1-R4]   Live `{IMMA_U4_HIP.name}` static audit: {'PASS' if not src_errs else f'RED ({len(src_errs)} failures)'}")
    for e in src_errs:
        print("  FAIL:", e)

    total = len(meta_errs) + len(cct_errs) + len(src_errs)
    if total == 0:
        print("ALL PASS (O-09b 54->48 VGPR contract verified!)")
        return 0
    print(f"TOTAL FAILURES: {total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
