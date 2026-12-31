#!/usr/bin/env python3
"""Adversarial RED/GREEN verification suite for Wave X5-P0:
  - GDN Split-V (`leap_q4_gdn_fp16_splitv_scaled_musa_kernel`): S1 + S2 VGPR <= 64
    (s_args 32-bit strides, SMEM V4 <= 1920 B / V2 <= 2176 B, zero cross-barrier o_val_loc,
     serialized APPLY_GATE with memory fences, sunk `sh`, removed `k_off1`, V4 direct 8-lane
     reduction without pass loop, single merged `rsqrtf_fast`, 0-ULP bit-exact left-assoc).
  - GDN Head32-512 (`leap_q4_gdn_raw_fp16_head32_512_musa_body` `WRITE_PH128=true`): 0 B LMEM
    (+0 B SMEM, `s_warp[12..15]` uint32 lo/hi pointer parking for `q8_p`/`out_p` with
     `const volatile uint32_t*` reload, `d_inner` reuse, `uint32_t` offsets, `rcpf_fast`,
     `hsc` sunk into `if (tid == 0)`, 128-bit `float4` s_q load).

Constrained Combinatorial Testing (CCT) + Algorithm G coordinates:
  Ordered requirements (N=8):
    R1: SPLITV_SIG_AND_SMEM
    R2: SPLITV_EPILOGUE_VGPR64
    R3: SPLITV_S2_REDUCE_AND_MATH
    R4: PH128_SMEM_AND_PTR_PARK
    R5: PH128_INNER_VGPR_AND_MATH
    R6: SPLITV_REAL_EXEC_0ULP        (real extracted kernel compiled with g++ -std=c++20 -O2 -Wall -Wextra -Werror)
    R7: PH128_REAL_EXEC_64PTR_EDGE   (real extracted body with hi32!=0 & lo31==1 mmap pointers + edge inputs)
    R8: NEGATIVE_MUTATION_KILL       (adversarial mutations must fail with specific violation codes)
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
GDN_HIP_PATH = REPO_ROOT / "features/leapquant-v3/src/gdn_leap.hip"

MUSA_DEFS = {"__MUSA_BUILD__": 1, "__MUSACC__": 1, "__MUSA_ARCH__": 210}
NON_MUSA_DEFS = {"__MUSA_BUILD__": 0, "__MUSACC__": 0, "__MUSA_ARCH__": 0}

SPLITV_KERNEL_NAME = "leap_q4_gdn_fp16_splitv_scaled_musa_kernel"
HEAD32_BODY_NAME = "leap_q4_gdn_raw_fp16_head32_512_musa_body"


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str


# =============================================================================
# 1. Preprocessor View, Comment Stripper & Brace-Matched Extractor
# =============================================================================

def strip_comments(src: str) -> str:
    """Strip C/C++ comments while preserving line count and string literals."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in ('"', "'"):
            q = ch
            out.append(ch)
            i += 1
            while i < n:
                c = src[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(src[i])
                    i += 1
                elif c == q:
                    break
        elif ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _eval_pp_expr(expr: str, defs: Dict[str, int]) -> Optional[bool]:
    s = strip_comments(expr).strip()
    if not s:
        return None
    if s in ("0", "1"):
        return s == "1"

    def repl_defined(m: re.Match[str]) -> str:
        name = m.group(1) or m.group(2)
        if name in defs:
            return "1" if defs[name] != 0 else "0"
        return "__UNK__"

    s = re.sub(r"\bdefined\s*\(\s*([A-Za-z_]\w*)\s*\)|\bdefined\s+([A-Za-z_]\w*)", repl_defined, s)
    for k, v in defs.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    if "__UNK__" in s:
        return None
    # Reject unknown identifiers
    cleaned = re.sub(r"\b(?:0x[0-9a-fA-F]+|\d+)\b", "", s)
    if re.search(r"[A-Za-z_]\w*", cleaned):
        return None
    py_expr = s.replace("&&", " and ").replace("||", " or ")
    py_expr = re.sub(r"!(?!=)", " not ", py_expr)
    try:
        return bool(eval(py_expr, {"__builtins__": {}}, {}))
    except Exception:
        return None


def preprocess_view(src: str, defs: Dict[str, int]) -> str:
    """Resolve `#if/#ifdef/#ifndef/#elif/#else/#endif` for known macros, keeping unknown branches."""
    lines = src.splitlines(keepends=True)
    # stack entry: (parent_active, branch_taken, cur_active, resolved)
    stack: List[Tuple[bool, bool, bool, bool]] = []
    out: List[str] = []
    for line in lines:
        m = re.match(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", line)
        if not m:
            if all(st[2] for st in stack):
                out.append(line)
            else:
                out.append("\n")
            continue
        kw, rest = m.group(1), m.group(2).strip()
        parent_active = all(st[2] for st in stack)
        if kw in ("if", "ifdef", "ifndef"):
            if kw == "ifdef":
                name = rest.split()[0] if rest else ""
                val = (defs[name] != 0) if name in defs else None
            elif kw == "ifndef":
                name = rest.split()[0] if rest else ""
                val = (defs[name] == 0) if name in defs else None
            else:
                val = _eval_pp_expr(rest, defs)
            if val is None:
                stack.append((parent_active, False, parent_active, False))
                out.append(line if parent_active else "\n")
            else:
                cur = parent_active and val
                stack.append((parent_active, val, cur, True))
                out.append("\n")
        elif kw == "elif":
            if not stack:
                out.append(line)
                continue
            p_act, taken, _, resolved = stack.pop()
            val = _eval_pp_expr(rest, defs) if resolved else None
            if not resolved or val is None:
                stack.append((p_act, False, p_act, False))
                out.append(line if p_act else "\n")
            else:
                cur = p_act and (not taken) and val
                stack.append((p_act, taken or val, cur, True))
                out.append("\n")
        elif kw == "else":
            if not stack:
                out.append(line)
                continue
            p_act, taken, _, resolved = stack.pop()
            if not resolved:
                stack.append((p_act, False, p_act, False))
                out.append(line if p_act else "\n")
            else:
                cur = p_act and (not taken)
                stack.append((p_act, True, cur, True))
                out.append("\n")
        elif kw == "endif":
            if not stack:
                out.append(line)
                continue
            p_act, _, _, resolved = stack.pop()
            out.append(line if (not resolved and p_act) else "\n")
    return "".join(out)


def find_matching_delim(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        c = text[i]
        if c in ('"', "'"):
            q = c
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                elif text[i] == q:
                    i += 1
                    break
                else:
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


def extract_template_function(src: str, name: str) -> Optional[Tuple[str, str, str, str]]:
    """Return (template_header, full_header, params, body) for a template function definition."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        # Ensure this is a definition (matching ')' followed by '{')
        paren_open = src.find("(", m.start())
        paren_close = find_matching_delim(src, paren_open, "(", ")")
        if paren_close < 0:
            continue
        after = src[paren_close + 1 :]
        brace_rel = re.match(r"^\s*\{", after)
        if not brace_rel:
            continue
        brace_open = paren_close + 1 + brace_rel.end() - 1
        brace_close = find_matching_delim(src, brace_open, "{", "}")
        if brace_close < 0:
            continue
        # Walk backwards to nearest `template <...>`
        search_start = max(0, m.start() - 600)
        chunk = src[search_start : m.start()]
        t_matches = list(re.finditer(r"\btemplate\s*<", chunk))
        if not t_matches:
            continue
        t_pos = search_start + t_matches[-1].start()
        ang_open = src.find("<", t_pos)
        ang_close = find_matching_delim(src, ang_open, "<", ">")
        if ang_close < 0 or ang_close > m.start():
            continue
        tmpl_hdr = src[ang_open + 1 : ang_close].strip()
        full_hdr = src[t_pos : brace_open].strip()
        params = src[paren_open + 1 : paren_close].strip()
        body = src[brace_open + 1 : brace_close]
        return tmpl_hdr, full_hdr, params, body
    return None


def _eval_int_const(expr: str, env: Dict[str, int]) -> int:
    s = expr.strip()
    for k, v in env.items():
        s = re.sub(rf"\b{re.escape(k)}\b", str(v), s)
    s = re.sub(r"(\d+)[uUlL]+\b", r"\1", s)
    if re.search(r"[A-Za-z_]", s):
        raise ValueError(f"Unresolved constant expression: {expr!r} -> {s!r}")
    return int(eval(s, {"__builtins__": {}}, {}))


TYPE_SIZE_ALIGN: Dict[str, Tuple[int, int]] = {
    "uint8_t": (1, 1), "std::uint8_t": (1, 1), "int8_t": (1, 1), "bool": (1, 1), "char": (1, 1),
    "uint16_t": (2, 2), "std::uint16_t": (2, 2), "int16_t": (2, 2), "unsigned short": (2, 2),
    "int": (4, 4), "unsigned": (4, 4), "unsigned int": (4, 4),
    "int32_t": (4, 4), "std::int32_t": (4, 4), "uint32_t": (4, 4), "std::uint32_t": (4, 4),
    "float": (4, 4),
    "uint64_t": (8, 8), "std::uint64_t": (8, 8), "int64_t": (8, 8), "std::int64_t": (8, 8),
    "size_t": (8, 8), "std::size_t": (8, 8), "double": (8, 8),
    "uint4": (16, 16), "float4": (16, 16),
}


def _type_layout(type_str: str) -> Tuple[int, int]:
    t = " ".join(type_str.replace("const", "").replace("volatile", "").split())
    if "*" in t:
        return 8, 8
    if t in TYPE_SIZE_ALIGN:
        return TYPE_SIZE_ALIGN[t]
    raise ValueError(f"Unsupported shared type {type_str!r}")


def estimate_static_smem_bytes(body: str, const_env: Dict[str, int]) -> Tuple[int, List[Tuple[str, int]]]:
    """Compute exact C++ static `__shared__` footprint (aligned struct fields + arrays)."""
    total = 0
    decls: List[Tuple[str, int]] = []
    pos = 0
    while True:
        m = re.search(r"\b__shared__\b", body[pos:])
        if not m:
            break
        start = pos + m.end()
        # Handle optional `alignas(...)`
        rest = body[start:].lstrip()
        rest_off = start + (len(body[start:]) - len(rest))
        if rest.startswith("alignas"):
            po = body.find("(", rest_off)
            pc = find_matching_delim(body, po, "(", ")")
            rest = body[pc + 1 :].lstrip()
            rest_off = pc + 1 + (len(body[pc + 1 :]) - len(rest))
        if re.match(r"^struct\b", rest):
            bo = body.find("{", rest_off)
            bc = find_matching_delim(body, bo, "{", "}")
            semi = body.find(";", bc)
            sname = body[bc + 1 : semi].strip()
            sbody = body[bo + 1 : bc]
            off = 0
            max_align = 1
            for raw_stmt in sbody.split(";"):
                stmt = raw_stmt.strip()
                if not stmt:
                    continue
                fm = re.match(r"^(.+?)\s+([A-Za-z_]\w*)(?:\s*\[([^\]]+)\])?$", stmt)
                if not fm:
                    raise ValueError(f"Cannot parse struct field: {stmt!r}")
                sz, al = _type_layout(fm.group(1))
                cnt = _eval_int_const(fm.group(3), const_env) if fm.group(3) else 1
                off = (off + al - 1) & ~(al - 1)
                off += sz * cnt
                max_align = max(max_align, al)
            struct_sz = (off + max_align - 1) & ~(max_align - 1)
            total += struct_sz
            decls.append((f"struct {sname}", struct_sz))
            pos = semi + 1
        else:
            semi = body.find(";", rest_off)
            stmt = body[rest_off:semi].strip()
            fm = re.match(r"^(.+?)\s+([A-Za-z_]\w*)(?:\s*\[([^\]]+)\])?(?:\s*\[([^\]]+)\])?$", stmt)
            if not fm:
                raise ValueError(f"Cannot parse __shared__ decl: {stmt!r}")
            sz, _ = _type_layout(fm.group(1))
            c1 = _eval_int_const(fm.group(3), const_env) if fm.group(3) else 1
            c2 = _eval_int_const(fm.group(4), const_env) if fm.group(4) else 1
            b = sz * c1 * c2
            total += b
            decls.append((fm.group(2), b))
            pos = semi + 1
    return total, decls


def find_enclosing_if_blocks(body: str, cond_regex: str) -> List[Tuple[int, int, str]]:
    """Return list of (start, end, inner_body) for `if (<cond_regex>) { ... }` blocks."""
    out: List[Tuple[int, int, str]] = []
    for m in re.finditer(r"\bif\s*(?:constexpr\s*)?\(", body):
        po = body.find("(", m.start())
        pc = find_matching_delim(body, po, "(", ")")
        if pc < 0:
            continue
        cond = body[po + 1 : pc]
        if not re.search(cond_regex, cond):
            continue
        after = body[pc + 1 :]
        bm = re.match(r"^\s*\{", after)
        if not bm:
            continue
        bo = pc + 1 + bm.end() - 1
        bc = find_matching_delim(body, bo, "{", "}")
        if bc < 0:
            continue
        out.append((m.start(), bc + 1, body[bo + 1 : bc]))
    return out


# =============================================================================
# 2. Static Auditors: R1, R2, R3 (splitv_scaled) & R4, R5 (head32_512 WRITE_PH128)
# =============================================================================

def audit_r1_r2_r3_splitv(hip_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    musa_src = strip_comments(preprocess_view(hip_raw, MUSA_DEFS))
    non_musa_src = strip_comments(preprocess_view(hip_raw, NON_MUSA_DEFS))

    if re.search(r"\bherd::musa_math\b|\b__musa_", non_musa_src):
        errs.append(Violation("R3_NON_MUSA_LEAK", "Non-MUSA view leaks herd::musa_math or __musa_*"))

    fn = extract_template_function(musa_src, SPLITV_KERNEL_NAME)
    if fn is None:
        return errs + [Violation("R1_SPLITV_MISSING", f"{SPLITV_KERNEL_NAME} not found under MUSA view")]
    tmpl_hdr, full_hdr, _params, body = fn

    # ---- R1: 4 template params, static_asserts, launch_bounds, s_args 32-bit strides, SMEM, uint32 loop offsets ----
    tparams = [p.strip() for p in tmpl_hdr.split(",") if p.strip()]
    if len(tparams) != 4:
        errs.append(Violation("R1_TEMPLATE_ARITY", f"Expected strictly 4 template params, got {len(tparams)}: {tmpl_hdr}"))
    if not (
        re.search(r"V_SPLITS\s*==\s*2\s*&&\s*BLOCK_T\s*==\s*512", body)
        and re.search(r"V_SPLITS\s*==\s*4\s*&&\s*BLOCK_T\s*==\s*256", body)
        and re.search(r"FIXED_ROWS\s*==\s*0\s*\|\|\s*FIXED_ROWS\s*==\s*2", body)
        and re.search(r"__launch_bounds__\s*\(\s*BLOCK_T\s*,\s*BLOCK_T\s*==\s*256\s*\?\s*4\s*:\s*2\s*\)", full_hdr)
    ):
        errs.append(Violation("R1_BOUNDS_OR_STATIC_ASSERT", "Broken (2,512)|(4,256) / FIXED_ROWS / __launch_bounds__"))

    sargs_m = re.search(r"\b__shared__\s+struct(?:\s+\w+)?\s*\{(.*?)\}\s*s_args\s*;", body, re.S)
    if not sargs_m:
        errs.append(Violation("R1_SARGS_MISSING", "Missing __shared__ struct { ... } s_args;"))
    else:
        sargs_body = sargs_m.group(1)
        for field in ("z_row_stride", "d_inner", "row_n"):
            fm = re.search(rf"([A-Za-z0-9_:\s]+?)\b{field}\s*;", sargs_body)
            if not fm:
                errs.append(Violation("R1_SARGS_FIELD_MISSING", f"s_args missing `{field}`"))
            else:
                ftype = " ".join(fm.group(1).split())
                if ftype not in ("uint32_t", "std::uint32_t", "unsigned", "unsigned int"):
                    errs.append(Violation("R1_SARGS_64BIT_STRIDE", f"s_args.{field} must be 32-bit uint32_t, got `{ftype}`"))
        if not re.search(r"\b(?:std::)?size_t\s+snap_stride\s*;", sargs_body):
            errs.append(Violation("R1_SNAP_STRIDE_TRUNCATED", "s_args.snap_stride must remain 64-bit size_t"))

    # With z_row_stride/d_inner/row_n as uint32_t, s_args shrinks from 144 B -> <= 136 B
    # (V4: 1936 B -> <= 1928 B; V2: 2192 B -> <= 2184 B). Any remaining 64-bit stride pushes back to 1936/2192 B!
    for v_splits, limit in ((4, 1928), (2, 2184)):
        try:
            smem_b, _ = estimate_static_smem_bytes(
                body, {"kHeadDim": 128, "V_SPLITS": v_splits, "kRowsPerCta": 128 // v_splits}
            )
            if smem_b > limit:
                errs.append(Violation("R1_SMEM_EXCEEDS_BUDGET", f"V_SPLITS={v_splits} static SMEM {smem_b} B > {limit} B"))
        except Exception as exc:
            errs.append(Violation("R1_SMEM_PARSE_ERR", f"SMEM parse error for V_SPLITS={v_splits}: {exc}"))

    # Check row loop for 64-bit size_t row offset arithmetic (allow pointer casts & state row*16u & snap_stride)
    loop_m = re.search(r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*n_rows\s*;\s*\+\+t\s*\)\s*\{", body)
    if not loop_m:
        errs.append(Violation("R1_ROW_LOOP_MISSING", "Main `for (int t = 0; t < n_rows; ++t)` loop missing"))
        loop_body = ""
    else:
        lopen = body.find("{", loop_m.start())
        lclose = find_matching_delim(body, lopen, "{", "}")
        loop_body = body[lopen + 1 : lclose]
        # Strip benign pointer casts and 16-word state-row addressing
        scrubbed = re.sub(r"static_cast\s*<\s*(?:std::)?size_t\s*>\s*\(\s*sa\.\w+\s*\)", "PTR_CAST", loop_body)
        scrubbed = re.sub(r"(?:std::)?size_t\s*\(\s*row\s*\)\s*\*\s*16u?", "STATE_ROW", scrubbed)
        if re.search(r"\b(?:std::)?size_t\b", scrubbed):
            offending = [ln.strip() for ln in scrubbed.splitlines() if re.search(r"\b(?:std::)?size_t\b", ln)]
            errs.append(Violation("R1_LOOP_64BIT_OFFSET", f"64-bit size_t row offset arithmetic remains in loop: {offending[:3]}"))

    # ---- R2: MUSA epilogue single `if (tid < kRowsPerCta)` block, zero cross-barrier o_val_loc, memory fences ----
    upd8_ms = list(re.finditer(r"\braw_fp16_update8_dotq\s*\(", loop_body))
    if len(upd8_ms) != 2:
        errs.append(Violation("R2_UPD8_COUNT", f"Expected 2 raw_fp16_update8_dotq calls, got {len(upd8_ms)}"))
        epilogue = ""
    else:
        epilogue = loop_body[upd8_ms[-1].end() :]

    if re.search(r"\bo_val_loc\b", epilogue):
        errs.append(Violation("R2_OVAL_LOC_LIVE_ACROSS_BARRIER", "Cross-barrier `o_val_loc` must be removed"))

    # Also catch any renamed variable declared before the ss_out __syncthreads() and reused in the epilogue writeback
    rcta_blocks = find_enclosing_if_blocks(epilogue, r"\btid\s*<\s*kRowsPerCta\b")
    ss_blocks = [blk for blk in rcta_blocks if ("ss_out" in blk[2] or "ss_p" in blk[2])]
    if len(ss_blocks) != 1:
        errs.append(Violation("R2_EPILOGUE_BLOCK_COUNT", f"Expected 1 unified `if (tid < kRowsPerCta)` epilogue block with ss_out, found {len(ss_blocks)}"))
    else:
        eb_start, _, eb_body = ss_blocks[0]
        # Check nothing like `float x = ...;` sits at top level of epilogue before the first `if (tid < kRowsPerCta)` holding s_out[tid]
        pre_eb = epilogue[:eb_start]
        # Find the first `if (tid < kRowsPerCta)` that fills s_red[tid]
        first_rcta = rcta_blocks[0][0] if rcta_blocks else eb_start
        between_sync_and_rcta = pre_eb[first_rcta:]
        # Look for a variable assigned `s_out[tid]` outside a local scope before `__syncthreads()`
        sync_in_pre = between_sync_and_rcta.rfind("__syncthreads")
        if sync_in_pre > 0:
            before_sync = epilogue[: first_rcta + sync_in_pre]
            # Any float var declared outside braces right before first_rcta that gets assigned s_out[tid]
            m_leak = re.search(r"\bfloat\s+([A-Za-z_]\w*)\s*=\s*0(?:\.0f?)?\s*;\s*if\s*\(\s*tid\s*<\s*kRowsPerCta\s*\)\s*\{[^}]*\b\1\s*=\s*s_out\s*\[\s*tid\s*\]", before_sync, re.S)
            if m_leak:
                errs.append(Violation("R2_CROSS_BARRIER_OVAL_CACHE", f"Scalar `{m_leak.group(1)}` caches s_out[tid] across __syncthreads()"))

        ss_pos = eb_body.find("ss_out")
        gate_m = re.search(r"\bif\s+constexpr\s*\(\s*APPLY_GATE\s*\)", eb_body)
        if not gate_m:
            errs.append(Violation("R2_APPLY_GATE_NOT_UNIFIED", "`if constexpr (APPLY_GATE)` must stay inside the same `if (tid < kRowsPerCta)` block as `ss_out`"))
        else:
            if ss_pos < 0 or ss_pos > gate_m.start():
                errs.append(Violation("R2_SS_OUT_ORDER", "`ss_out` must precede `APPLY_GATE` inside unified epilogue block"))
            between_ss_gate = eb_body[ss_pos : gate_m.start()]
            if not re.search(r'\basm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', between_ss_gate):
                errs.append(Violation("R2_MISSING_SS_GATE_FENCE", 'Missing `asm volatile("" ::: "memory")` fence between `ss_out` and `APPLY_GATE`'))
            # Inspect APPLY_GATE body
            gbo = eb_body.find("{", gate_m.end())
            gbc = find_matching_delim(eb_body, gbo, "{", "}") if gbo >= 0 else -1
            if gbc < 0:
                errs.append(Violation("R2_APPLY_GATE_MALFORMED", "Malformed `if constexpr (APPLY_GATE)` block"))
            else:
                gbody = eb_body[gbo + 1 : gbc]
                dog_m = re.search(r"\bdev_output_gate\s*\(", gbody)
                fence_ms = list(re.finditer(r'\basm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', gbody))
                on_m = re.search(r"\bsa\.o_norm\b|\bon_p\b", gbody)
                out_m = re.search(r"\bsa\.out\b|\bout_p\b", gbody)
                if not (dog_m and fence_ms and on_m):
                    errs.append(Violation("R2_APPLY_GATE_NOT_SERIALIZED", "APPLY_GATE must compute dev_output_gate, emit asm memory fence, then load o_norm/s_out and store out"))
                else:
                    # Must have a fence AFTER dev_output_gate and BEFORE o_norm load (serializing zb_p vs on_p/out_p)
                    has_sep_fence = any(dog_m.end() < fm.start() < on_m.start() for fm in fence_ms)
                    if not has_sep_fence:
                        errs.append(Violation("R2_GATE_ONORM_FENCE_ORDER", "APPLY_GATE needs `asm volatile(\"\" ::: \"memory\")` after `dev_output_gate(...)` and before `o_norm` load"))
                    if out_m and out_m.start() < dog_m.start():
                        errs.append(Violation("R2_OUT_PTR_HOISTED_BEFORE_GATE", "`sa.out` pointer should be loaded after gate/o_norm computation to avoid overlapping live 64-bit pointers"))
                    if re.search(r"\*\s*\(\s*[^;]*(?:on_p|on_val|o_norm)[^;]*\*[^;]*(?:g_val|dev_output_gate)", gbody):
                        errs.append(Violation("R2_LEFT_ASSOC_BROKEN", "APPLY_GATE must preserve left-associative `(o * on) * g` multiply order"))

    # ---- R3: S2 (`sh` sunk, `k_off1` removed, V4 direct 8-lane reduction, merged L2 rsqrtf_fast, 0-shfl) ----
    if re.search(r"\b__shfl\w*|\b__ballot\w*|\b__all_sync\b|\b__any_sync\b|\batomic[A-Z]\w*", body):
        errs.append(Violation("R3_SHFL_OR_ATOMIC_REMAINS", "splitv_scaled MUSA view must have 0 __shfl*/ballot/atomic"))
    if re.search(r"(?<![A-Za-z0-9_:])(?:rsqrtf|expf|__expf|sqrtf)\s*\(", body):
        errs.append(Violation("R3_RAW_MATH_REMAINS", "splitv_scaled MUSA view must not call raw rsqrtf/expf/sqrtf"))

    dot8_ms = list(re.finditer(r"\braw_fp16_dot8_decay\s*\(", loop_body))
    delta_m = re.search(r"\bdelta\s*=", loop_body)
    if len(dot8_ms) == 2 and delta_m is not None:
        # `sh` must be loaded AFTER dot8/pred reduction, right before `delta`
        sh_m = re.search(r"\bsa\.share\b", loop_body)
        if not sh_m:
            errs.append(Violation("R3_SHARE_LOAD_MISSING", "Missing `sa.share` load"))
        elif sh_m.start() < dot8_ms[0].start():
            errs.append(Violation("R3_SH_NOT_SUNK", "`sh` (`sa.share`) is still loaded before `raw_fp16_dot8_decay` (wastes 1 live VGPR across dot8 + pred reduction)"))
        elif sh_m.start() > delta_m.start():
            errs.append(Violation("R3_SH_AFTER_DELTA", "`sa.share` load appears after `delta`"))

        # No `k_off1`
        if re.search(r"\bk_off1\b", loop_body):
            errs.append(Violation("R3_K_OFF1_REMAINS", "Redundant `k_off1` local must be removed; use `k_off0 + 64`"))
        if not (re.search(r"\bs_k\s*\+\s*k_off0\s*\+\s*64\b", loop_body) and re.search(r"\bs_q\s*\+\s*k_off0\s*\+\s*64\b", loop_body)):
            errs.append(Violation("R3_K_OFF0_PLUS_64_MISSING", "Expected `s_k + k_off0 + 64` and `s_q + k_off0 + 64`"))

        # Merged single rsqrtf_fast in L2 norm (region before first dot8)
        l2_region = loop_body[: dot8_ms[0].start()]
        rsqrt_hits = list(re.finditer(r"\bherd::musa_math::rsqrtf_fast\s*\(", l2_region))
        if len(rsqrt_hits) != 1:
            errs.append(Violation("R3_L2_RSQRT_NOT_MERGED", f"Expected exactly 1 merged `herd::musa_math::rsqrtf_fast` in L2 norm, found {len(rsqrt_hits)}"))

        # Check both 8-lane reductions (pred and o) have V_SPLITS == 4 direct path without pass/r_in/in_pass
        pred_region = loop_body[dot8_ms[-1].end() : delta_m.start()]
        o_region_end = rcta_blocks[0][0] if rcta_blocks else len(epilogue)
        o_region = epilogue[:o_region_end]
        for rname, reg in (("pred", pred_region), ("o", o_region)):
            v4_blks = find_enclosing_if_blocks(reg, r"\bV_SPLITS\s*==\s*4\b")
            if not v4_blks:
                errs.append(Violation("R3_V4_DIRECT_REDUCE_MISSING", f"{rname} reduction missing `if constexpr (V_SPLITS == 4)` direct branch"))
                continue
            v4_body = v4_blks[0][2]
            if re.search(r"\bfor\s*\(|\br_in\b|\bin_pass\b|\bpass\b", v4_body):
                errs.append(Violation("R3_V4_STILL_HAS_PASS_LOOP", f"{rname} V4 direct branch still contains pass/r_in/in_pass loop"))
            for req_tok, pat in (
                ("g >= 4", r"\bg\s*>=\s*4\b"),
                ("g < 4", r"\bg\s*<\s*4\b"),
                ("s_red[b + 0..3]", r"s_red\s*\[\s*\w+\s*\+\s*0\s*\].*s_red\s*\[\s*\w+\s*\+\s*1\s*\].*s_red\s*\[\s*\w+\s*\+\s*2\s*\].*s_red\s*\[\s*\w+\s*\+\s*3\s*\]"),
            ):
                if not re.search(pat, v4_body, re.S):
                    errs.append(Violation("R3_V4_REDUCE_PATTERN", f"{rname} V4 direct branch missing `{req_tok}` (breaks m10q3 contract)"))
            # Verify else branch for V_SPLITS == 2 exists with 2-pass loop
            after_v4 = reg[v4_blks[0][1] :].lstrip()
            if not after_v4.startswith("else"):
                errs.append(Violation("R3_V2_ELSE_MISSING", f"{rname} reduction missing `else` branch for V_SPLITS == 2"))
            elif "for" not in after_v4:
                errs.append(Violation("R3_V2_LOOP_MISSING", f"{rname} V_SPLITS == 2 else branch missing 2-pass loop"))

    return errs


def audit_r4_r5_head32_ph128(hip_raw: str) -> List[Violation]:
    errs: List[Violation] = []
    musa_src = strip_comments(preprocess_view(hip_raw, MUSA_DEFS))
    non_musa_src = strip_comments(preprocess_view(hip_raw, NON_MUSA_DEFS))

    fn = extract_template_function(musa_src, HEAD32_BODY_NAME)
    if fn is None:
        return [Violation("R4_HEAD32_BODY_MISSING", f"{HEAD32_BODY_NAME} not found under MUSA view")]
    _, _, _, body = fn

    # ---- R4: +0 B SMEM, preserve `__shared__ float s_warp[16];`, s_warp[12..15] uint32 pointer parking ----
    if not re.search(r"\bstatic_assert\s*\(\s*!\s*\(\s*WRITE_Q8\s*&&\s*WRITE_PH128\s*\)", body):
        errs.append(Violation("R4_STATIC_ASSERT_MISSING", "Missing `static_assert(!(WRITE_Q8 && WRITE_PH128))`"))
    if not re.search(r"\b__shared__\s+float\s+s_warp\s*\[\s*16\s*\]\s*;", body):
        errs.append(Violation("R4_SWARP_DECL_CHANGED", "Must preserve exact `__shared__ float s_warp[16];` declaration"))
    try:
        smem_b, decls = estimate_static_smem_bytes(body, {"kHeadDim": 128})
        expected_names = ["s_q", "s_k", "s_v", "s_out", "s_warp"]
        got_names = [d[0] for d in decls]
        if smem_b != 2112 or got_names != expected_names:
            errs.append(Violation("R4_SMEM_CHANGED", f"head32_512 SMEM must stay exact 2112 B {expected_names}, got {smem_b} B {got_names}"))
    except Exception as exc:
        errs.append(Violation("R4_SMEM_PARSE_ERR", f"Failed to parse head32_512 SMEM: {exc}"))

    loop_m = re.search(r"\bfor\s*\(\s*int\s+t\s*=\s*0\s*;\s*t\s*<\s*loop_rows\s*;\s*\+\+t\s*\)\s*\{", body)
    if not loop_m:
        return errs + [Violation("R4_LOOP_MISSING", "Main row loop missing in head32_512_musa_body")]
    pre_loop = body[: loop_m.start()]
    lopen = body.find("{", loop_m.start())
    lclose = find_matching_delim(body, lopen, "{", "}")
    loop_body = body[lopen + 1 : lclose]

    # Wave X12-A superseded s_warp[12..15] generic-ptr parking (which degraded addrspace(1) -> addrspace(0)
    # generic ST_B32 trees on mp_21) with native addrspace(1) q8_p/out_p + dead s_out[0..127] single-barrier PH128.
    ph_loop_blks = find_enclosing_if_blocks(loop_body, r"\bWRITE_PH128\b")
    quant_blks = [b for b in ph_loop_blks if "131072" in b[2]]
    if len(quant_blks) != 1:
        errs.append(Violation("R5_QUANT_BLOCK_MISSING", f"Expected 1 `if constexpr (WRITE_PH128)` quantization block, found {len(quant_blks)}"))
        return errs
    qblk = quant_blks[0][2]
    is_x12a_native = (
        "s_out[tid] = val;" in qblk
        and "const volatile uint32_t*" not in loop_body
        and "s_warp + 12" not in pre_loop
    )

    if "__syncthreads" in pre_loop:
        errs.append(Violation("R4_PRELOOP_EXTRA_BARRIER", "Pointer parking before loop must NOT add an extra `__syncthreads()`"))

    if not is_x12a_native:
        ph_aliases = ["WRITE_PH128"] + re.findall(r"\bconstexpr\s+bool\s+([A-Za-z_]\w*)\s*=\s*WRITE_PH128\s*;", pre_loop)
        park_cond_pat = r"\b(?:" + "|".join(re.escape(a) for a in ph_aliases) + r")\b"
        park_blks = find_enclosing_if_blocks(pre_loop, park_cond_pat)
        if not park_blks:
            errs.append(Violation("R4_PTR_PARK_MISSING", "Missing pre-loop `if constexpr (WRITE_PH128)` parking of `q8_p`/`out_p` into `s_warp[12..15]`"))
        else:
            pblk = park_blks[0][2]
            if not re.search(r"\btid\s*==\s*0\b", pblk):
                errs.append(Violation("R4_PTR_PARK_NOT_TID0", "Pre-loop pointer parking must execute under `tid == 0`"))
            if re.search(r"reinterpret_cast\s*<\s*(?:volatile\s+)?(?:std::)?uint64_t\s*\*\s*>", pblk):
                errs.append(Violation("R4_PTR_PARK_U64_ALIGN_UB", "Must park pointers via 32-bit `uint32_t` halves into `s_warp + 12`, not `uint64_t*` cast"))
            if not (
                re.search(r"\bs_warp\s*\+\s*12\b|\bs_warp\s*\[\s*12\s*\]", pblk)
                and re.search(r"\buint32_t\b", pblk)
                and re.search(r">>\s*32\b", pblk)
                and "q8_p" in pblk
                and "out_p" in pblk
            ):
                errs.append(Violation("R4_PTR_PARK_INCOMPLETE", "Pre-loop parking must split both `q8_p` and `out_p` into uint32 lo/hi words in `s_warp[12..15]`"))

        out_write_m = re.search(r"\bif\s+constexpr\s*\(\s*!\s*WRITE_PH128\s*\)", loop_body)
        if not out_write_m:
            errs.append(Violation("R4_OUTP_BRANCH_MISSING", "Missing `if constexpr (!WRITE_PH128)` writeback branch"))
        else:
            obo = loop_body.find("{", out_write_m.end())
            obc = find_matching_delim(loop_body, obo, "{", "}")
            after_out = loop_body[obc + 1 :]
            next_ph = re.search(r"\bif\s+constexpr\s*\(\s*WRITE_PH128\s*\)", after_out)
            out_else = after_out[: next_ph.start()] if next_ph else after_out[:400]
            if not (
                re.search(r"\bconst\s+volatile\s+(?:std::)?uint32_t\s*\*", out_else)
                and re.search(r"\bs_warp\s*\+\s*1[24]\b|\bs_warp\s*\[\s*1[24]\s*\]", out_else)
                and re.search(r"<<\s*32\b", out_else)
            ):
                errs.append(Violation("R4_OUTP_NOT_RELOADED_VOLATILE", "`WRITE_PH128=true` `out_p` writeback must reload pointer from `s_warp[14..15]` via `const volatile uint32_t*`"))

        if not (
            re.search(r"\bconst\s+volatile\s+(?:std::)?uint32_t\s*\*", qblk)
            and re.search(r"\bs_warp\s*\+\s*12\b|\bs_warp\s*\[\s*12\s*\]", qblk)
            and re.search(r"<<\s*32\b", qblk)
        ):
            errs.append(Violation("R4_Q8P_NOT_RELOADED_VOLATILE", "`WRITE_PH128` block must reload `q8_p` from `s_warp[12..13]` via `const volatile uint32_t*`"))
        if re.search(r"\bq8_p\b", qblk):
            errs.append(Violation("R4_RAW_Q8P_LEAKS_IN_LOOP", "`WRITE_PH128` loop body still directly references parameter `q8_p` (allows LLVM LICM hoisting!)"))

        if not re.search(r'\basm\s+volatile\s*\(\s*""\s*:::\s*"memory"\s*\)', qblk):
            errs.append(Violation("R5_ASM_FENCE_MISSING", 'Missing `asm volatile("" ::: "memory")` in WRITE_PH128 block'))
    if re.search(r"\bn_in_ph\b", qblk):
        errs.append(Violation("R5_N_IN_PH_REMAINS", "Must reuse existing `d_inner` instead of introducing `n_in_ph`"))
    if "d_inner" not in qblk:
        errs.append(Violation("R5_D_INNER_NOT_REUSED", "`WRITE_PH128` block must reuse `d_inner`"))
    if re.search(r"\b(?:std::)?size_t\b", qblk):
        errs.append(Violation("R5_64BIT_OFFSET_IN_PH128", "`WRITE_PH128` offsets must use 32-bit `uint32_t`, not `std::size_t`"))
    if re.search(r"127(?:\.0f?)?\s*/\s*amax", qblk):
        errs.append(Violation("R5_SCALAR_FDIV_REMAINS", "MUSA `WRITE_PH128` must replace `127.0f / amax` with `127.0f * herd::musa_math::rcpf_fast(amax)`"))
    if not re.search(r"\bherd::musa_math::rcpf_fast\s*\(\s*amax\s*\)", qblk):
        errs.append(Violation("R5_RCPF_FAST_MISSING", "MUSA `WRITE_PH128` missing `herd::musa_math::rcpf_fast(amax)`"))
    if not re.search(r"\bamax\s*>\s*0(?:\.0f?)?", qblk):
        errs.append(Violation("R5_AMAX_ZERO_GUARD_MISSING", "Missing `amax > 0.0f` 0/0 NaN guard"))

    # Non-MUSA view of WRITE_PH128 must NOT leak rcpf_fast and should retain 127.0f / amax
    fn_non = extract_template_function(non_musa_src, HEAD32_BODY_NAME)
    if fn_non is not None:
        non_qblks = [b for b in find_enclosing_if_blocks(fn_non[3], r"\bWRITE_PH128\b") if "131072" in b[2]]
        if non_qblks and "herd::musa_math" in non_qblks[0][2]:
            errs.append(Violation("R5_NON_MUSA_RCPF_LEAK", "Non-MUSA view leaks `herd::musa_math` inside WRITE_PH128"))

    # `hsc` must NOT live across the 5-step __shfl_xor_sync; must only be computed inside `if (tid == 0)`
    tid0_blks = find_enclosing_if_blocks(qblk, r"\btid\s*==\s*0\b")
    if not tid0_blks:
        errs.append(Violation("R5_TID0_BLOCK_MISSING", "Missing `if (tid == 0)` writeback block in WRITE_PH128"))
    else:
        before_tid0 = qblk[: tid0_blks[0][0]]
        tid0_body = tid0_blks[0][2]
        if re.search(r"\bhsc\b|\bamax\s*\*\s*\(\s*1\.0f\s*/\s*127\.0f\s*\)", before_tid0):
            errs.append(Violation("R5_HSC_LIVE_ACROSS_SHFL", "`hsc` must be sunk into `if (tid == 0)` (do not keep live across 5-step shfl)"))
        if not re.search(r"1\.0f\s*/\s*127\.0f|127\.0f", tid0_body):
            errs.append(Violation("R5_HSC_NOT_IN_TID0", "`if (tid == 0)` must compute head scale `amax * (1.0f / 127.0f)`"))

    # 128-bit float4 LDS load + sequential packing (no 4x concurrent b0..b3 locals)
    if not re.search(r"reinterpret_cast\s*<\s*const\s+float4\s*\*\s*>\s*\(\s*(?:s_q|s_out)\s*\)", qblk):
        errs.append(Violation("R5_FLOAT4_LDS_MISSING", "`WRITE_PH128` must use 128-bit `reinterpret_cast<const float4*>(s_q|s_out)[tid]` load"))
    if re.search(r"\bb0\b.*\bb1\b.*\bb2\b.*\bb3\b", qblk, re.S):
        errs.append(Violation("R5_CONCURRENT_B0_B3_REMAINS", "`WRITE_PH128` must pack qv.{x,y,z,w} sequentially without 4 concurrent `b0..b3` locals"))

    # Ensure s_warp[8..11] isolation is intact (s_warp[8..11] never written inside WRITE_PH128)
    if re.search(r"s_warp\s*\[\s*(?:8|9|10|11)\s*\]\s*=", qblk):
        errs.append(Violation("R4_SWARP_8_11_CLOBBERED", "`WRITE_PH128` must never write `s_warp[8..11]`"))

    return errs


# =============================================================================
# 3. Real-Source C++20 Fiber (ucontext) Execution Harnesses (R6 & R7)
# =============================================================================

def _extract_verbatim_function_text(src: str, name: str) -> str:
    """Extract full verbatim `template <...> ... name(...) { ... }` from preprocessed MUSA source."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(src):
        po = src.find("(", m.start())
        pc = find_matching_delim(src, po, "(", ")")
        if pc < 0:
            continue
        after = src[pc + 1 :]
        bm = re.match(r"^\s*\{", after)
        if not bm:
            continue
        bo = pc + 1 + bm.end() - 1
        bc = find_matching_delim(src, bo, "{", "}")
        if bc < 0:
            continue
        chunk = src[max(0, m.start() - 600) : m.start()]
        tms = list(re.finditer(r"\btemplate\s*<", chunk))
        if not tms:
            continue
        tpos = max(0, m.start() - 600) + tms[-1].start()
        return src[tpos : bc + 1]
    raise RuntimeError(f"Could not extract verbatim template function {name}")


def _rewrite_kernel_for_fiber_sim(fn_src: str) -> str:
    """Adapt extracted HIP/MUSA kernel to run verbatim inside a C++20 ucontext CTA fiber harness.

    - Replaces `__shared__` declarations with references into `g_cta->smem` (so each CTA has clean
      isolated shared memory across fibers, and any out-of-bounds or s_warp overwrite manifests verbatim!).
    - Rewrites MUSA register constraint `"+R"` -> x86-64 `"+r"` in empty asm fences.
    - Strips `__global__`, `__device__`, `__forceinline__`, `__launch_bounds__(...)`.
    """
    s = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", fn_src)
    s = re.sub(r"\b(?:__global__|__device__|__forceinline__|__restrict__)\b", "", s)
    s = re.sub(r"^\s*#\s*pragma\s+unroll[^\n]*$", "", s, flags=re.M)
    s = s.replace('"+R"', '"+r"')
    # Replace `__shared__` storage qualifier with `static thread_local`? NO — all fibers share one OS thread!
    # So `static` inside the function gives every fiber in the CTA the EXACT same shared memory object,
    # and we zero-initialize/poison between CTA launches by making it a per-call struct via `static` +
    # clean reset, OR simpler: `__shared__` -> `static` (since all fibers run sequentially on 1 OS thread,
    # every fiber sees the exact same static object for that template instantiation!).
    # Even better: to prevent stale state leaking across consecutive CTA launches, we inject a tiny
    # reset hook only when `g_cta->reset_smem`? No — `s_args` is always written by tid==0, `s_q/s_k/s_v/s_out/s_red/s_warp`
    # are written before read by the kernel itself! Using `static` ACTUALLY catches uninitialized SMEM reads too!
    s = re.sub(r"\b__shared__\b", "static", s)
    return s


CPP_HARNESS_TEMPLATE = r'''
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sys/mman.h>
#include <ucontext.h>
#include <vector>

struct dim3_sim { unsigned x = 0, y = 0, z = 0; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
struct __half { uint16_t bits; };
struct __half2 { uint16_t lo, hi; };

static dim3_sim threadIdx{0, 0, 0};
static dim3_sim blockIdx{0, 0, 0};

constexpr int kHeadDim = 128;
constexpr std::size_t kRawFp16HeadFloats = (std::size_t(kHeadDim) * std::size_t(kHeadDim)) / 2u;

// Stubs for WRITE_Q8 branch (never instantiated in WRITE_PH128 tests, required for template syntax)
struct LeapQ8Block { uint16_t d, s; int8_t qs[32]; };
namespace strata::kernels {
inline float q8_1_finite(float x) { return x; }
inline float q81_div(float a, float b) { return a / b; }
inline int8_t q8_1_quant(float, float, float) { return 0; }
}

// Exact IEEE-754 binary32 <-> binary16 (round-to-nearest-even)
static inline uint32_t f2u(float f) { return std::bit_cast<uint32_t>(f); }
static inline float u2f(uint32_t u) { return std::bit_cast<float>(u); }

static inline uint16_t f32_to_f16(float f) {
    uint32_t x = f2u(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 255u) return uint16_t(sign | (mant ? (0x7e00u | (mant >> 13)) : 0x7c00u));
    int ne = int(exp) - 127 + 15;
    if (ne >= 31) return uint16_t(sign | 0x7c00u);
    if (ne <= 0) {
        if (ne < -10) return uint16_t(sign);
        mant |= 0x800000u;
        int sh = 14 - ne;
        uint32_t hm = mant >> sh;
        uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t hw = 1u << (sh - 1);
        if (rem > hw || (rem == hw && (hm & 1u))) hm++;
        return uint16_t(sign | hm);
    }
    uint32_t hm = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        hm++;
        if (hm == 0x400u) { hm = 0; if (++ne >= 31) return uint16_t(sign | 0x7c00u); }
    }
    return uint16_t(sign | (uint32_t(ne) << 10) | hm);
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0u) {
        if (mant == 0u) return u2f(sign);
        int e = -14;
        while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
        mant &= 0x3ffu;
        return u2f(sign | (uint32_t(e + 127) << 23) | (mant << 13));
    }
    if (exp == 31u) return u2f(sign | 0x7f800000u | (mant << 13));
    return u2f(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline __half __float2half(float f) { return {f32_to_f16(f)}; }
static inline uint16_t __half_as_ushort(__half h) { return h.bits; }
static inline int __float2int_rn(float x) { return int(std::nearbyintf(x)); }
static inline float musa_fold_sum128_lane(const float* sq, int lane) {
    return ((sq[lane] + sq[lane + 16]) + (sq[lane + 32] + sq[lane + 48])) +
           ((sq[lane + 64] + sq[lane + 80]) + (sq[lane + 96] + sq[lane + 112]));
}

// Deterministic MUSA fast-math model shared between extracted kernel & reference oracle
namespace herd::musa_math {
static inline float rsqrtf_fast(float x) { return 1.0f / std::sqrt(x); }
static inline float rcpf_fast(float x) { return 1.0f / x; }
static inline float sigmoidf_fast(float x) { return 1.0f / (1.0f + std::exp(-x)); }
}

static inline float dev_sigmoid(float x) { return herd::musa_math::sigmoidf_fast(x); }
static inline float dev_output_gate(float x, bool sigmoid_gate) {
    const float sig = dev_sigmoid(x);
    return sigmoid_gate ? sig : (x * sig);
}

static inline bool leap_snap_hit(unsigned snaps, int row) {
    return row >= 0 && row < 32 && ((snaps >> row) & 1u) != 0u;
}
static inline std::size_t leap_snap_off(std::size_t stride, unsigned snaps, int row) {
    return std::size_t(__builtin_popcount(snaps & ((1u << row) - 1u))) * stride;
}
static inline float* leap_snap_of(float* snap, std::size_t stride, unsigned snaps, int row) {
    if (!snap || row < 0 || row >= 31 || ((snaps >> row) & 1u) == 0u) return nullptr;
    const unsigned slot = static_cast<unsigned>(__builtin_popcount(snaps & ((1u << row) - 1u)));
    return snap + std::size_t(slot) * stride;
}

static inline float raw_fp16_dot8_decay(uint4 w, float dc, const float* k8) {
    uint32_t words[4] = {w.x, w.y, w.z, w.w};
    float p = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float f0 = f16_to_f32(uint16_t(words[i] & 0xffffu)) * dc;
        float f1 = f16_to_f32(uint16_t(words[i] >> 16)) * dc;
        p = (i == 0) ? (f0 * k8[0]) : std::fma(f0, k8[2 * i], p);
        p = std::fma(f1, k8[2 * i + 1], p);
    }
    return p;
}

static inline uint4 raw_fp16_update8_dotq(uint4 w, float dc, float delta,
                                          const float* k8, const float* q8, float& o_acc) {
    uint32_t words[4] = {w.x, w.y, w.z, w.w};
    for (int i = 0; i < 4; ++i) {
        float f0 = f16_to_f32(uint16_t(words[i] & 0xffffu)) * dc;
        float nv0 = std::fma(delta, k8[2 * i], f0);
        o_acc = std::fma(nv0, q8[2 * i], o_acc);
        float f1 = f16_to_f32(uint16_t(words[i] >> 16)) * dc;
        float nv1 = std::fma(delta, k8[2 * i + 1], f1);
        o_acc = std::fma(nv1, q8[2 * i + 1], o_acc);
        words[i] = uint32_t(f32_to_f16(nv0)) | (uint32_t(f32_to_f16(nv1)) << 16);
    }
    return {words[0], words[1], words[2], words[3]};
}

// =============================================================================
// Cooperative ucontext CTA + Warp-Shuffle Fiber Scheduler (catches divergent sync!)
// =============================================================================
enum class FiberState { READY, WAIT_CTA, WAIT_SHFL, DONE };

struct FiberCta {
    static constexpr int kMaxT = 512;
    static constexpr std::size_t kStackBytes = 32768;
    int n_threads = 0;
    int cur_tid = -1;
    int cta_waiting = 0;
    int done_cnt = 0;
    int warp_waiting[16] = {};
    float shfl_in[kMaxT] = {};
    int shfl_lane_mask[kMaxT] = {};
    float shfl_out[kMaxT] = {};
    FiberState st[kMaxT] = {};
    ucontext_t main_ctx{};
    ucontext_t ctx[kMaxT]{};
    std::vector<uint8_t> stacks;
    std::function<void()> body;

    static void entry(int tid);
};

static FiberCta* g_fcta = nullptr;

void FiberCta::entry(int tid) {
    g_fcta->body();
    g_fcta->st[tid] = FiberState::DONE;
    g_fcta->done_cnt++;
    swapcontext(&g_fcta->ctx[tid], &g_fcta->main_ctx);
}

static void __syncthreads() {
    auto* f = g_fcta;
    int t = f->cur_tid;
    f->st[t] = FiberState::WAIT_CTA;
    f->cta_waiting++;
    if (f->cta_waiting == f->n_threads) {
        for (int i = 0; i < f->n_threads; ++i) {
            if (f->st[i] == FiberState::WAIT_CTA) f->st[i] = FiberState::READY;
        }
        f->cta_waiting = 0;
    }
    swapcontext(&f->ctx[t], &f->main_ctx);
}

static float __shfl_xor_sync(uint32_t /*mask*/, float val, int lane_mask) {
    auto* f = g_fcta;
    int t = f->cur_tid;
    int w = t >> 5;
    f->shfl_in[t] = val;
    f->shfl_lane_mask[t] = lane_mask;
    f->st[t] = FiberState::WAIT_SHFL;
    f->warp_waiting[w]++;
    if (f->warp_waiting[w] == 32) {
        int base = w << 5;
        for (int l = 0; l < 32; ++l) {
            int src = base + (l ^ f->shfl_lane_mask[base + l]);
            f->shfl_out[base + l] = f->shfl_in[src];
            f->st[base + l] = FiberState::READY;
        }
        f->warp_waiting[w] = 0;
    }
    swapcontext(&f->ctx[t], &f->main_ctx);
    return f->shfl_out[t];
}

static void run_cta(int n_threads, unsigned bx, unsigned by, std::function<void()> fn) {
    static FiberCta cta;
    if (cta.stacks.size() < std::size_t(FiberCta::kMaxT) * FiberCta::kStackBytes) {
        cta.stacks.resize(std::size_t(FiberCta::kMaxT) * FiberCta::kStackBytes);
    }
    cta.n_threads = n_threads;
    cta.cta_waiting = 0;
    cta.done_cnt = 0;
    std::memset(cta.warp_waiting, 0, sizeof(cta.warp_waiting));
    cta.body = std::move(fn);
    g_fcta = &cta;
    blockIdx = {bx, by, 0};

    for (int i = 0; i < n_threads; ++i) {
        cta.st[i] = FiberState::READY;
        getcontext(&cta.ctx[i]);
        cta.ctx[i].uc_stack.ss_sp = cta.stacks.data() + std::size_t(i) * FiberCta::kStackBytes;
        cta.ctx[i].uc_stack.ss_size = FiberCta::kStackBytes;
        cta.ctx[i].uc_link = &cta.main_ctx;
        makecontext(&cta.ctx[i], reinterpret_cast<void (*)()>(FiberCta::entry), 1, i);
    }

    // Interleave fibers in adversarial reverse-warp order to catch missing WAR/RAW barriers!
    while (cta.done_cnt < n_threads) {
        bool progressed = false;
        for (int step = 0; step < n_threads; ++step) {
            int i = (n_threads - 1 - step);
            if (cta.st[i] == FiberState::READY) {
                cta.cur_tid = i;
                threadIdx = {static_cast<unsigned>(i), 0, 0};
                progressed = true;
                swapcontext(&cta.main_ctx, &cta.ctx[i]);
            }
        }
        if (!progressed) {
            std::fprintf(stderr, "DEADLOCK: divergent __syncthreads or __shfl_xor_sync (done=%d/%d, cta_wait=%d)\n",
                         cta.done_cnt, n_threads, cta.cta_waiting);
            std::exit(99);
        }
    }
}

// =============================================================================
// Verbatim Extracted Production Functions from features/leapquant-v3/src/gdn_leap.hip
// =============================================================================
__EXTRACTED_SPLITV__

__EXTRACTED_HEAD32__

// =============================================================================
// Reference Oracles & Combinatorial Witnesses (R6 & R7)
// =============================================================================
static float ref_fold32(const float* p) {
    float b[4] = {};
    for (int j = 0; j < 4; ++j) {
        float q0 = (p[j] + p[j + 16]) + (p[j + 8] + p[j + 24]);
        float q1 = (p[j + 4] + p[j + 20]) + (p[j + 12] + p[j + 28]);
        b[j] = q0 + q1;
    }
    return (b[0] + b[2]) + (b[1] + b[3]);
}

static uint32_t lcg_state = 0x13579bdfu;
static float rand_f(float lo, float hi) {
    lcg_state = lcg_state * 1664525u + 1013904223u;
    float u = float(lcg_state >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

struct SplitvCase {
    const char* name;
    int v_splits;
    int fixed_rows;
    bool apply_gate;
    bool output_sigmoid;
    int k_heads;
    int v_heads;
    int h;
    int rows;
    unsigned snaps;
    int dist_id; // 0=normal, 1=zero, 2=cancel/neg, 3=left_assoc_witness, 4=large/tiny
};

static bool test_splitv_case(const SplitvCase& tc) {
    const int n_rows = (tc.fixed_rows > 0) ? tc.fixed_rows : tc.rows;
    const std::size_t row_n = std::size_t(2 * tc.k_heads + tc.v_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(tc.v_heads) * kHeadDim;
    const std::size_t z_row_stride = row_n + d_inner; // realistic qkv_gate stride (e.g. 16384)
    const std::size_t snap_stride = std::size_t(tc.v_heads) * kRawFp16HeadFloats + 64u;
    const float eps = 1e-6f;

    std::vector<float> qkv(std::size_t(n_rows) * row_n, 0.0f);
    std::vector<float> decay(std::size_t(n_rows) * tc.v_heads, 0.85f);
    std::vector<float> share(std::size_t(n_rows) * tc.v_heads, 0.35f);
    std::vector<float> z_base(std::size_t(n_rows) * z_row_stride, 0.0f);
    std::vector<float> o_norm(kHeadDim, 1.0f);
    std::vector<float> state_init(std::size_t(tc.v_heads) * kRawFp16HeadFloats, 0.0f);

    lcg_state = 0x9e3779b9u ^ uint32_t(tc.v_splits * 17 + tc.rows * 31 + tc.h * 131 + tc.dist_id * 997);
    if (tc.dist_id != 1) {
        for (float& x : qkv) x = (tc.dist_id == 4) ? rand_f(-32.0f, 32.0f) : rand_f(-1.5f, 1.5f);
        for (float& x : z_base) x = rand_f(-3.0f, 3.0f);
        for (float& x : o_norm) x = rand_f(0.25f, 2.75f);
        for (float& x : decay) x = rand_f(0.1f, 0.99f);
        for (float& x : share) x = rand_f(0.05f, 0.95f);
        auto* s16 = reinterpret_cast<uint16_t*>(state_init.data());
        for (std::size_t i = 0; i < state_init.size() * 2u; ++i) {
            float v = (tc.dist_id == 4) ? rand_f(-8.0f, 8.0f) : rand_f(-0.75f, 0.75f);
            s16[i] = f32_to_f16(v);
        }
        if (tc.dist_id == 3) {
            // Craft o_norm and z values where (o * on) * g != o * (on * g) by >= 1 ULP for many lanes!
            for (int i = 0; i < kHeadDim; ++i) {
                o_norm[i] = 1.0f + float(i + 1) * 0.1371913f;
            }
            for (int t = 0; t < n_rows; ++t) {
                for (int i = 0; i < kHeadDim; ++i) {
                    z_base[std::size_t(t) * z_row_stride + std::size_t(tc.h) * kHeadDim + i] =
                        0.31415926f * float((i % 19) - 9) + 0.173205f;
                }
            }
        }
    } else {
        // Zero input: check no NaN and exact 0 outputs
        std::fill(decay.begin(), decay.end(), 0.0f);
        std::fill(share.begin(), share.end(), 0.0f);
    }

    // Run extracted kernel across all V_SPLITS CTAs for head `tc.h`
    std::vector<float> state_got = state_init;
    std::vector<float> out_got(std::size_t(n_rows) * d_inner, -777.0f);
    std::vector<float> ss_got(std::size_t(n_rows) * tc.v_heads * 4u, -888.0f);
    std::vector<float> snap_got(std::size_t(4) * snap_stride, -999.0f);

    const int block_t = (tc.v_splits == 4) ? 256 : 512;
    for (int sub_v = 0; sub_v < tc.v_splits; ++sub_v) {
        auto launch = [&]() {
            float* snap_ptr = tc.snaps ? snap_got.data() : nullptr;
            if (tc.v_splits == 4 && tc.fixed_rows == 0 && tc.apply_gate) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 0>(
                    qkv.data(), decay.data(), share.data(), state_got.data(), out_got.data(), ss_got.data(),
                    z_base.data(), z_row_stride, o_norm.data(), tc.k_heads, tc.v_heads, tc.rows,
                    eps, tc.output_sigmoid, snap_ptr, snap_stride, tc.snaps);
            } else if (tc.v_splits == 4 && tc.fixed_rows == 2 && tc.apply_gate) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, true, 2>(
                    qkv.data(), decay.data(), share.data(), state_got.data(), out_got.data(), ss_got.data(),
                    z_base.data(), z_row_stride, o_norm.data(), tc.k_heads, tc.v_heads, tc.rows,
                    eps, tc.output_sigmoid, snap_ptr, snap_stride, tc.snaps);
            } else if (tc.v_splits == 4 && tc.fixed_rows == 0 && !tc.apply_gate) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<4, 256, false, 0>(
                    qkv.data(), decay.data(), share.data(), state_got.data(), out_got.data(), ss_got.data(),
                    z_base.data(), z_row_stride, o_norm.data(), tc.k_heads, tc.v_heads, tc.rows,
                    eps, tc.output_sigmoid, snap_ptr, snap_stride, tc.snaps);
            } else if (tc.v_splits == 2 && tc.fixed_rows == 0 && tc.apply_gate) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 0>(
                    qkv.data(), decay.data(), share.data(), state_got.data(), out_got.data(), ss_got.data(),
                    z_base.data(), z_row_stride, o_norm.data(), tc.k_heads, tc.v_heads, tc.rows,
                    eps, tc.output_sigmoid, snap_ptr, snap_stride, tc.snaps);
            } else if (tc.v_splits == 2 && tc.fixed_rows == 2 && tc.apply_gate) {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, true, 2>(
                    qkv.data(), decay.data(), share.data(), state_got.data(), out_got.data(), ss_got.data(),
                    z_base.data(), z_row_stride, o_norm.data(), tc.k_heads, tc.v_heads, tc.rows,
                    eps, tc.output_sigmoid, snap_ptr, snap_stride, tc.snaps);
            } else {
                leap_q4_gdn_fp16_splitv_scaled_musa_kernel<2, 512, false, 0>(
                    qkv.data(), decay.data(), share.data(), state_got.data(), out_got.data(), ss_got.data(),
                    z_base.data(), z_row_stride, o_norm.data(), tc.k_heads, tc.v_heads, tc.rows,
                    eps, tc.output_sigmoid, snap_ptr, snap_stride, tc.snaps);
            }
        };
        run_cta(block_t, static_cast<unsigned>(tc.h), static_cast<unsigned>(sub_v), launch);
    }

    // Reference scalar oracle matching exact 0-ULP associativity
    std::vector<float> state_ref = state_init;
    std::vector<float> out_ref(std::size_t(n_rows) * d_inner, -777.0f);
    std::vector<float> ss_ref(std::size_t(n_rows) * tc.v_heads * 4u, -888.0f);
    std::vector<float> snap_ref(std::size_t(4) * snap_stride, -999.0f);

    const int hk = tc.h % tc.k_heads;
    float* st_h = state_ref.data() + std::size_t(tc.h) * kRawFp16HeadFloats;
    float* sn_h = tc.snaps ? (snap_ref.data() + std::size_t(tc.h) * kRawFp16HeadFloats) : nullptr;

    for (int t = 0; t < n_rows; ++t) {
        const float* qkv_t = qkv.data() + std::size_t(t) * row_n;
        float sq[kHeadDim], sk[kHeadDim], sv[kHeadDim], q2[kHeadDim], k2[kHeadDim];
        for (int i = 0; i < kHeadDim; ++i) {
            float qv = qkv_t[hk * kHeadDim + i];
            float kv = qkv_t[(hk + tc.k_heads) * kHeadDim + i];
            q2[i] = qv * qv;
            k2[i] = kv * kv;
            sv[i] = qkv_t[(2 * tc.k_heads + tc.h) * kHeadDim + i];
        }
        float wq[4], wk[4];
        for (int w = 0; w < 4; ++w) {
            wq[w] = ref_fold32(q2 + w * 32);
            wk[w] = ref_fold32(k2 + w * 32);
        }
        float q_ss = (wq[0] + wq[1]) + (wq[2] + wq[3]);
        float k_ss = (wk[0] + wk[1]) + (wk[2] + wk[3]);
        float q_inv = herd::musa_math::rsqrtf_fast(q_ss + eps);
        float k_inv = herd::musa_math::rsqrtf_fast(k_ss + eps);
        for (int i = 0; i < kHeadDim; ++i) {
            sq[i] = qkv_t[hk * kHeadDim + i] * q_inv * 0.08838834764831845f;
            sk[i] = qkv_t[(hk + tc.k_heads) * kHeadDim + i] * k_inv;
        }
        const float dc = decay[std::size_t(t) * tc.v_heads + tc.h];
        const float sh = share[std::size_t(t) * tc.v_heads + tc.h];

        float o_vec[kHeadDim];
        for (int r = 0; r < kHeadDim; ++r) {
            uint4* sp = reinterpret_cast<uint4*>(st_h) + std::size_t(r) * 16u;
            float p0[8], p1[8];
            for (int g = 0; g < 8; ++g) {
                p0[g] = raw_fp16_dot8_decay(sp[g], dc, sk + g * 8);
                p1[g] = raw_fp16_dot8_decay(sp[8 + g], dc, sk + (8 + g) * 8);
            }
            float pt[4];
            for (int g = 0; g < 4; ++g) pt[g] = ((p0[g] + p0[g + 4]) + p1[g]) + p1[g + 4];
            float pred = (pt[0] + pt[1]) + (pt[2] + pt[3]);
            float delta = (sv[r] - pred) * sh;

            float o0[8] = {}, o1[8] = {};
            for (int g = 0; g < 8; ++g) {
                sp[g] = raw_fp16_update8_dotq(sp[g], dc, delta, sk + g * 8, sq + g * 8, o0[g]);
                sp[8 + g] = raw_fp16_update8_dotq(sp[8 + g], dc, delta, sk + (8 + g) * 8, sq + (8 + g) * 8, o1[g]);
            }
            float ot[4];
            for (int g = 0; g < 4; ++g) ot[g] = ((o0[g] + o0[g + 4]) + o1[g]) + o1[g + 4];
            o_vec[r] = (ot[0] + ot[1]) + (ot[2] + ot[3]);
        }
        float o2[kHeadDim];
        for (int r = 0; r < kHeadDim; ++r) o2[r] = o_vec[r] * o_vec[r];
        for (int seg = 0; seg < 4; ++seg) {
            ss_ref[(std::size_t(t) * tc.v_heads + tc.h) * 4u + seg] = ref_fold32(o2 + seg * 32);
        }
        for (int r = 0; r < kHeadDim; ++r) {
            std::size_t oi = std::size_t(t) * d_inner + std::size_t(tc.h) * kHeadDim + r;
            if (tc.apply_gate) {
                float gv = dev_output_gate(z_base[std::size_t(t) * z_row_stride + std::size_t(tc.h) * kHeadDim + r],
                                           tc.output_sigmoid);
                // Strictly left-associative (o * on) * g!
                out_ref[oi] = (o_vec[r] * o_norm[r]) * gv;
            } else {
                out_ref[oi] = o_vec[r];
            }
        }
        if (float* dsn = leap_snap_of(sn_h, snap_stride, tc.snaps, t)) {
            std::memcpy(dsn, st_h, kRawFp16HeadFloats * sizeof(float));
        }
    }

    // Strict 0-ULP bit comparison for head `tc.h`
    for (int t = 0; t < n_rows; ++t) {
        for (int seg = 0; seg < 4; ++seg) {
            std::size_t idx = (std::size_t(t) * tc.v_heads + tc.h) * 4u + seg;
            if (f2u(ss_got[idx]) != f2u(ss_ref[idx])) {
                std::fprintf(stderr, "SPLITV FAIL [%s] ss_out t=%d seg=%d got=0x%08x ref=0x%08x\n",
                             tc.name, t, seg, f2u(ss_got[idx]), f2u(ss_ref[idx]));
                return false;
            }
        }
        for (int r = 0; r < kHeadDim; ++r) {
            std::size_t oi = std::size_t(t) * d_inner + std::size_t(tc.h) * kHeadDim + r;
            if (std::isnan(out_got[oi]) || f2u(out_got[oi]) != f2u(out_ref[oi])) {
                std::fprintf(stderr, "SPLITV FAIL [%s] out t=%d r=%d got=%.9g(0x%08x) ref=%.9g(0x%08x)\n",
                             tc.name, t, r, out_got[oi], f2u(out_got[oi]), out_ref[oi], f2u(out_ref[oi]));
                return false;
            }
        }
    }
    if (std::memcmp(state_got.data(), state_ref.data(), state_got.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "SPLITV FAIL [%s] state_fp16 mismatch\n", tc.name);
        return false;
    }
    if (tc.snaps && std::memcmp(snap_got.data(), snap_ref.data(), snap_got.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "SPLITV FAIL [%s] snap_state mismatch\n", tc.name);
        return false;
    }
    return true;
}

// Allocate real memory with (addr >> 32) != 0 AND (addr & 0x80000000ULL) != 0 to catch truncation/sign-ext!
static void* alloc_hi64_bit31_buf(std::size_t bytes, std::size_t* out_map_len, void** out_map_base) {
    const std::size_t map_len = (bytes + 4096u + 4095u) & ~std::size_t(4095u);
    const uintptr_t hints[] = {
        0x000055aa80000000ULL,
        0x0000623480000000ULL,
        0x0000345680000000ULL,
        0x0000123480000000ULL,
    };
    for (uintptr_t hint : hints) {
        void* p = mmap(reinterpret_cast<void*>(hint), map_len, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            uintptr_t a = reinterpret_cast<uintptr_t>(p);
            if ((a >> 32) != 0u && (a & 0x80000000ULL) != 0u) {
                *out_map_len = map_len;
                *out_map_base = p;
                return p;
            }
            munmap(p, map_len);
        }
    }
    // Fallback: allocate 2.5 GiB virtual reservation (untouched pages cost 0 RSS) and slice an offset with bit31=1
    const std::size_t big = std::size_t(0x80000000ULL) + map_len + 0x10000ULL;
    void* p = mmap(nullptr, big, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) std::exit(98);
    uintptr_t a = reinterpret_cast<uintptr_t>(p);
    uintptr_t chosen = (a & 0x80000000ULL) ? a : ((a + 0x80000000ULL) & ~uintptr_t(4095u));
    if ((chosen >> 32) == 0u || (chosen & 0x80000000ULL) == 0u) {
        std::fprintf(stderr, "Could not synthesize hi32!=0 && lo31==1 address (got 0x%llx)\n",
                     static_cast<unsigned long long>(chosen));
        std::exit(97);
    }
    *out_map_len = big;
    *out_map_base = p;
    return reinterpret_cast<void*>(chosen);
}

struct Ph128Case {
    const char* name;
    int rows;
    int fixed_rows;
    int h;
    bool out_p_nonnull;
    bool q8_p_nonnull;
    bool output_sigmoid;
    int dist_id; // 0=normal, 1=all_zero_head, 2=saturate_and_neg, 3=tie_even_rounding
};

static bool test_head32_ph128_case(const Ph128Case& tc) {
    const int k_heads = 16;
    const int v_heads = 32;
    const int n_rows = (tc.fixed_rows > 0) ? tc.fixed_rows : tc.rows;
    const std::size_t row_n = std::size_t(2 * k_heads + v_heads) * kHeadDim;
    const std::size_t d_inner = std::size_t(v_heads) * kHeadDim;
    const std::size_t z_row_stride = row_n + d_inner;
    const float eps = 1e-6f;

    std::vector<float> qkv(std::size_t(n_rows) * row_n, 0.0f);
    std::vector<float> decay(std::size_t(n_rows) * v_heads, 0.8f);
    std::vector<float> share(std::size_t(n_rows) * v_heads, 0.4f);
    std::vector<float> z_base(std::size_t(n_rows) * z_row_stride, 0.0f);
    std::vector<float> o_norm(kHeadDim, 1.0f);
    std::vector<float> state_init(kRawFp16HeadFloats, 0.0f);

    lcg_state = 0x2468ace1u ^ uint32_t(tc.rows * 19 + tc.h * 97 + tc.dist_id * 509);
    if (tc.dist_id != 1) {
        for (float& x : qkv) x = (tc.dist_id == 2) ? rand_f(-25.0f, 25.0f) : rand_f(-1.2f, 1.2f);
        for (float& x : z_base) x = (tc.dist_id == 2) ? rand_f(-6.0f, 6.0f) : rand_f(-2.0f, 2.0f);
        for (float& x : o_norm) x = rand_f(0.3f, 2.5f);
        auto* s16 = reinterpret_cast<uint16_t*>(state_init.data());
        for (std::size_t i = 0; i < state_init.size() * 2u; ++i) s16[i] = f32_to_f16(rand_f(-0.5f, 0.5f));
    }

    // Allocate out_p and q8_p at adversarial 64-bit addresses (hi32 != 0 && bit31 == 1)
    std::size_t out_map_len = 0, q8_map_len = 0;
    void* out_map_base = nullptr;
    void* q8_map_base = nullptr;
    const std::size_t out_bytes = std::size_t(n_rows) * d_inner * sizeof(float);
    const std::size_t q8_bytes = std::size_t(n_rows) * (d_inner + std::size_t(v_heads) * 8u);
    float* out_buf = static_cast<float*>(alloc_hi64_bit31_buf(out_bytes, &out_map_len, &out_map_base));
    uint8_t* q8_buf = static_cast<uint8_t*>(alloc_hi64_bit31_buf(q8_bytes, &q8_map_len, &q8_map_base));
    std::memset(out_buf, 0x5a, out_bytes);
    std::memset(q8_buf, 0xa5, q8_bytes);

    std::vector<float> state_got = state_init;
    float* out_arg = tc.out_p_nonnull ? out_buf : nullptr;
    void* q8_arg = tc.q8_p_nonnull ? static_cast<void*>(q8_buf) : nullptr;

    // 1) Run WRITE_PH128=true (tested)
    auto launch_ph128 = [&]() {
        if (tc.fixed_rows == 0) {
            leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, false, 0, true>(
                qkv.data(), decay.data(), share.data(), state_got.data(), out_arg,
                z_base.data(), z_row_stride, o_norm.data(), q8_arg,
                tc.h, k_heads, v_heads, tc.rows, eps, tc.output_sigmoid, nullptr, 0, 0);
        } else if (tc.fixed_rows == 2) {
            leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, false, 2, true>(
                qkv.data(), decay.data(), share.data(), state_got.data(), out_arg,
                z_base.data(), z_row_stride, o_norm.data(), q8_arg,
                tc.h, k_heads, v_heads, tc.rows, eps, tc.output_sigmoid, nullptr, 0, 0);
        } else {
            leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, false, 1, true>(
                qkv.data(), decay.data(), share.data(), state_got.data(), out_arg,
                z_base.data(), z_row_stride, o_norm.data(), q8_arg,
                tc.h, k_heads, v_heads, tc.rows, eps, tc.output_sigmoid, nullptr, 0, 0);
        }
    };
    run_cta(512, static_cast<unsigned>(tc.h), 0, launch_ph128);

    // 2) Run baseline WRITE_PH128=false to get exact FP32 `val` reference (and exact state_ref)
    std::vector<float> state_ref = state_init;
    std::vector<float> fp32_ref(std::size_t(n_rows) * d_inner, -555.0f);
    auto launch_ref = [&]() {
        leap_q4_gdn_raw_fp16_head32_512_musa_body<true, false, false, 0, false>(
            qkv.data(), decay.data(), share.data(), state_ref.data(), fp32_ref.data(),
            z_base.data(), z_row_stride, o_norm.data(), nullptr,
            tc.h, k_heads, v_heads, n_rows, eps, tc.output_sigmoid, nullptr, 0, 0);
    };
    run_cta(512, static_cast<unsigned>(tc.h), 0, launch_ref);

    bool ok = true;
    if (std::memcmp(state_got.data(), state_ref.data(), state_got.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "PH128 FAIL [%s] state mismatch\n", tc.name);
        ok = false;
    }
    if (ok && tc.out_p_nonnull) {
        for (int t = 0; t < n_rows; ++t) {
            for (int d = 0; d < kHeadDim; ++d) {
                std::size_t oi = std::size_t(t) * d_inner + std::size_t(tc.h) * kHeadDim + d;
                if (f2u(out_buf[oi]) != f2u(fp32_ref[oi])) {
                    std::fprintf(stderr, "PH128 FAIL [%s] out_p t=%d d=%d got=0x%08x ref=0x%08x\n",
                                 tc.name, t, d, f2u(out_buf[oi]), f2u(fp32_ref[oi]));
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
    }
    if (ok && tc.q8_p_nonnull) {
        const float* h_sc_got = reinterpret_cast<const float*>(q8_buf + std::size_t(n_rows) * d_inner);
        const int32_t* h_bi_got = reinterpret_cast<const int32_t*>(
            q8_buf + std::size_t(n_rows) * (d_inner + std::size_t(v_heads) * sizeof(float)));
        for (int t = 0; t < n_rows && ok; ++t) {
            float amax = 0.0f;
            for (int d = 0; d < kHeadDim; ++d) {
                float v = fp32_ref[std::size_t(t) * d_inner + std::size_t(tc.h) * kHeadDim + d];
                amax = std::fmax(amax, std::fabs(v));
            }
            const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
            const float exp_sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            uint32_t exp_sum = 0;
            const uint8_t* dst = q8_buf + std::size_t(t) * d_inner + std::size_t(tc.h) * kHeadDim;
            for (int d = 0; d < kHeadDim; ++d) {
                uint8_t exp_b = 128u;
                if (amax > 0.0f) {
                    float v = fp32_ref[std::size_t(t) * d_inner + std::size_t(tc.h) * kHeadDim + d];
                    int q = __float2int_rn(v * inv);
                    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                    exp_b = uint8_t(q + 128);
                }
                exp_sum += exp_b;
                if (dst[d] != exp_b) {
                    std::fprintf(stderr, "PH128 FAIL [%s] q8 t=%d d=%d got=%u exp=%u\n",
                                 tc.name, t, d, unsigned(dst[d]), unsigned(exp_b));
                    ok = false;
                    break;
                }
            }
            const std::size_t slot = std::size_t(t) * v_heads + tc.h;
            const int32_t exp_bi = int32_t(131072u - (exp_sum << 3));
            if (ok && (std::isnan(h_sc_got[slot]) || f2u(h_sc_got[slot]) != f2u(exp_sc) || h_bi_got[slot] != exp_bi)) {
                std::fprintf(stderr, "PH128 FAIL [%s] meta t=%d sc got=0x%08x exp=0x%08x | bi got=%d exp=%d\n",
                             tc.name, t, f2u(h_sc_got[slot]), f2u(exp_sc), h_bi_got[slot], exp_bi);
                ok = false;
            }
        }
    } else if (ok && !tc.q8_p_nonnull) {
        // Verify q8_buf untouched when q8_p == nullptr
        for (std::size_t i = 0; i < q8_bytes; ++i) {
            if (q8_buf[i] != 0xa5) {
                std::fprintf(stderr, "PH128 FAIL [%s] q8_buf clobbered despite q8_p==nullptr\n", tc.name);
                ok = false;
                break;
            }
        }
    }

    munmap(out_map_base, out_map_len);
    munmap(q8_map_base, q8_map_len);
    return ok;
}

int main() {
    std::fesetround(FE_TONEAREST);

    const SplitvCase splitv_cases[] = {
        {"v4_r1_gate_silu_h0",      4, 0, true,  false, 16, 32,  0, 1, 0u, 0},
        {"v4_f2_gate_sig_h31_sn1",  4, 2, true,  true,  16, 32, 31, 2, 1u, 0},
        {"v4_r3_nogate_h17_sn3",    4, 0, false, false, 16, 32, 17, 3, 3u, 2},
        {"v4_f2_left_assoc_witness",4, 2, true,  true,  16, 32,  7, 2, 1u, 3},
        {"v4_r2_all_zero_no_nan",   4, 0, true,  false, 16, 32, 15, 2, 1u, 1},
        {"v4_r2_large_tiny_h23",    4, 0, true,  true,  16, 32, 23, 2, 1u, 4},
        {"v2_r1_gate_silu_h0",      2, 0, true,  false, 16, 32,  0, 1, 0u, 0},
        {"v2_f2_gate_sig_h31_sn1",  2, 2, true,  true,  16, 32, 31, 2, 1u, 3},
        {"v2_r3_nogate_h19_sn5",    2, 0, false, false, 16, 32, 19, 3, 5u, 4},
    };
    for (const auto& tc : splitv_cases) {
        if (!test_splitv_case(tc)) return 1;
    }

    const Ph128Case ph_cases[] = {
        {"ph128_r1_outnull_q8hi64_h0",   1, 1,  0, false, true,  false, 0},
        {"ph128_r2_outnull_q8hi64_h31",  2, 2, 31, false, true,  true,  0},
        {"ph128_r2_both_hi64_h17",       2, 2, 17, true,  true,  true,  2},
        {"ph128_r4_both_hi64_h9",        4, 0,  9, true,  true,  false, 2},
        {"ph128_r2_all_zero_amax0",      2, 2,  5, true,  true,  true,  1},
        {"ph128_r2_out_only_q8null",     2, 0, 13, true,  false, false, 0},
        {"ph128_r1_both_null_noop",      1, 1,  3, false, false, true,  0},
    };
    for (const auto& tc : ph_cases) {
        if (!test_head32_ph128_case(tc)) return 2;
    }

    // Verify IEEE-754 sNaN / high-bit31 64-bit pointer bit-patterns survive float s_warp[12..15] uint32_t split/merge untouched
    {
        float sw[16] = {};
        const uint64_t patterns[] = {
            0x7f81234580001234ULL,
            0x7fbfffff80000080ULL,
            0x000055aa80000000ULL,
            0xffffffff7f800001ULL,
        };
        for (uint64_t pat : patterns) {
            auto* sp32 = reinterpret_cast<uint32_t*>(sw + 12);
            sp32[0] = uint32_t(pat);
            sp32[1] = uint32_t(pat >> 32);
            const volatile uint32_t* vsp = reinterpret_cast<const volatile uint32_t*>(sw + 12);
            const uint64_t rec = uint64_t(vsp[0]) | (uint64_t(vsp[1]) << 32);
            if (rec != pat) {
                std::fprintf(stderr, "PTR BIT-PATTERN FAIL: got=0x%016llx exp=0x%016llx\n",
                             static_cast<unsigned long long>(rec), static_cast<unsigned long long>(pat));
                return 3;
            }
        }
    }

    std::printf("PASS: %zu splitv + %zu head32_ph128 real-kernel fiber tests 0-ULP!\n",
                std::size(splitv_cases), std::size(ph_cases));
    return 0;
}
'''


def run_real_kernel_fiber_suite(hip_raw: str) -> Tuple[int, str]:
    musa_src = preprocess_view(hip_raw, MUSA_DEFS)
    splitv_src = _rewrite_kernel_for_fiber_sim(_extract_verbatim_function_text(musa_src, SPLITV_KERNEL_NAME))
    head32_src = _rewrite_kernel_for_fiber_sim(_extract_verbatim_function_text(musa_src, HEAD32_BODY_NAME))
    cpp_src = (
        CPP_HARNESS_TEMPLATE
        .replace("__EXTRACTED_SPLITV__", splitv_src)
        .replace("__EXTRACTED_HEAD32__", head32_src)
    )
    with tempfile.TemporaryDirectory(prefix="wave_x5_p0_") as td:
        src_p = pathlib.Path(td) / "x5_p0_fiber.cpp"
        bin_p = pathlib.Path(td) / "x5_p0_fiber"
        src_p.write_text(cpp_src, encoding="utf-8")
        comp = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             "-D__MUSA_BUILD__=1", "-D__MUSA_ARCH__=210",
             str(src_p), "-o", str(bin_p), "-lm"],
            capture_output=True, text=True, timeout=60,
        )
        if comp.returncode != 0:
            return comp.returncode, f"COMPILE FAILED:\n{comp.stderr}\n{comp.stdout}"
        run = subprocess.run([str(bin_p)], capture_output=True, text=True, timeout=60)
        return run.returncode, (run.stdout + run.stderr).strip()


# =============================================================================
# 4. Synthetic Golden Fixture for R8 Negative Mutation Self-Test
# =============================================================================

SYNTHETIC_GOLDEN_HIP = r'''
#if defined(__MUSA_BUILD__)
template <bool INLINE_L2_QK, bool WRITE_Q8, bool EXACT_SQRT = false, int FIXED_ROWS = 0,
          bool WRITE_PH128 = false>
__device__ __forceinline__ void leap_q4_gdn_raw_fp16_head32_512_musa_body(
    const float* __restrict__ qkv_p,
    const float* __restrict__ dec_p,
    const float* __restrict__ shr_p,
    float* __restrict__ state_h,
    float* __restrict__ out_p,
    const float* __restrict__ z_p,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    void* __restrict__ q8_p,
    int h, int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state_h, std::size_t snap_stride, unsigned snaps) {
    static_assert(!(WRITE_Q8 && WRITE_PH128), "WRITE_Q8 and WRITE_PH128 are mutually exclusive");
    const int tid = int(threadIdx.x);
    const uint32_t d_inner = uint32_t(v_heads) * uint32_t(kHeadDim);
    const int loop_rows = (FIXED_ROWS == 0) ? rows : FIXED_ROWS;
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];
    __shared__ float s_out[kHeadDim];
    __shared__ float s_warp[16];
    if constexpr (WRITE_PH128) {
        if (tid == 0) {
            auto* sp32 = reinterpret_cast<uint32_t*>(s_warp + 12);
            const uint64_t q8_u = reinterpret_cast<uint64_t>(q8_p);
            const uint64_t out_u = reinterpret_cast<uint64_t>(out_p);
            sp32[0] = uint32_t(q8_u);
            sp32[1] = uint32_t(q8_u >> 32);
            sp32[2] = uint32_t(out_u);
            sp32[3] = uint32_t(out_u >> 32);
        }
    }
#pragma unroll 1
    for (int t = 0; t < loop_rows; ++t) {
        __syncthreads();
        float val = 0.0f;
        const uint32_t out_base = uint32_t(t) * d_inner + uint32_t(h) * uint32_t(kHeadDim);
        if (tid < kHeadDim) {
            if constexpr (!WRITE_PH128) {
                out_p[out_base + tid] = val;
            } else {
                const volatile uint32_t* sp32 = reinterpret_cast<const volatile uint32_t*>(s_warp + 12);
                const uint64_t out_u = uint64_t(sp32[2]) | (uint64_t(sp32[3]) << 32);
                auto* out_l = reinterpret_cast<float*>(out_u);
                if (out_l) out_l[out_base + tid] = val;
            }
        }
        if constexpr (WRITE_PH128) {
            const volatile uint32_t* sp32 = reinterpret_cast<const volatile uint32_t*>(s_warp + 12);
            const uint64_t q8_u = uint64_t(sp32[0]) | (uint64_t(sp32[1]) << 32);
            auto* base_u8 = reinterpret_cast<uint8_t*>(q8_u);
            if (base_u8) {
                asm volatile("" ::: "memory");
                if (tid < kHeadDim) {
                    float am = fabsf(val);
                    if ((tid & 31) == 0) s_warp[tid >> 5] = am;
                    s_q[tid] = val;
                }
                __syncthreads();
                if (tid < 32) {
                    const float amax = fmaxf(fmaxf(s_warp[0], s_warp[1]), fmaxf(s_warp[2], s_warp[3]));
#if defined(__MUSA_BUILD__)
                    const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;
#else
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif
                    uint32_t packed = 0x80808080u;
                    uint32_t lsum = 4u * 128u;
                    if (amax > 0.0f) {
                        const float4 qv = reinterpret_cast<const float4*>(s_q)[tid];
                        auto qb = [&](float v) -> uint32_t { return uint32_t(int(v * inv) + 128); };
                        uint32_t b = qb(qv.x); packed = b; lsum = b;
                        b = qb(qv.y); packed |= (b << 8); lsum += b;
                        b = qb(qv.z); packed |= (b << 16); lsum += b;
                        b = qb(qv.w); packed |= (b << 24); lsum += b;
                    }
                    const uint32_t u32_off = (uint32_t(t) * d_inner + uint32_t(h) * 128u) >> 2;
                    reinterpret_cast<uint32_t*>(base_u8)[u32_off + uint32_t(tid)] = packed;
                    float fsum = float(lsum);
                    fsum += __shfl_xor_sync(0xffffffffu, fsum, 16);
                    if (tid == 0) {
                        const uint32_t h_sum = uint32_t(fsum);
                        const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                        const uint32_t h_slot = uint32_t(t) * uint32_t(v_heads) + uint32_t(h);
                        const uint32_t sc_off = uint32_t(loop_rows) * d_inner;
                        const uint32_t bi_off = sc_off + uint32_t(loop_rows) * uint32_t(v_heads) * 4u;
                        reinterpret_cast<float*>(base_u8 + sc_off)[h_slot] = hsc;
                        reinterpret_cast<int32_t*>(base_u8 + bi_off)[h_slot] = int32_t(131072u - (h_sum << 3));
                    }
                }
                if (t + 1 < loop_rows) __syncthreads();
            }
        }
    }
}

template <int V_SPLITS, int BLOCK_T, bool APPLY_GATE = true, int FIXED_ROWS = 0>
__global__ void __launch_bounds__(BLOCK_T, BLOCK_T == 256 ? 4 : 2)
leap_q4_gdn_fp16_splitv_scaled_musa_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ decay,
    const float* __restrict__ share,
    float* __restrict__ state_fp16,
    float* __restrict__ out,
    float* __restrict__ ss_out,
    const float* __restrict__ z_base,
    std::size_t z_row_stride,
    const float* __restrict__ o_norm,
    int k_heads, int v_heads, int rows,
    float eps, bool output_sigmoid,
    float* __restrict__ snap_state, std::size_t snap_stride, unsigned snaps) {
    static_assert((V_SPLITS == 2 && BLOCK_T == 512) || (V_SPLITS == 4 && BLOCK_T == 256), "ok");
    static_assert(FIXED_ROWS == 0 || FIXED_ROWS == 2, "ok");
    constexpr int kRowsPerCta = kHeadDim / V_SPLITS;
    const int tid = int(threadIdx.x);
    const int local_r = tid >> 3;
    const int g = tid & 7;
    __shared__ float s_q[kHeadDim];
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kRowsPerCta];
    __shared__ float s_out[kRowsPerCta];
    __shared__ float s_red[128];
    __shared__ struct {
        uint64_t qkv;
        uint64_t decay;
        uint64_t share;
        uint64_t state_h;
        uint64_t out;
        uint64_t ss_out;
        uint64_t z_base;
        uint64_t o_norm;
        uint64_t snap_state_h;
        std::size_t snap_stride;
        uint32_t z_row_stride;
        uint32_t d_inner;
        uint32_t row_n;
        float eps;
        int k_heads;
        int v_heads;
        int rows;
        int hk;
        int h;
        int sub_v;
        int v0;
        unsigned snaps;
        uint8_t output_sigmoid;
    } s_args;
    const __volatile__ auto& sa = s_args;
    uint4 s0{}, s1{};
    const int n_rows = (FIXED_ROWS > 0) ? FIXED_ROWS : sa.rows;
#pragma unroll 1
    for (int t = 0; t < n_rows; ++t) {
        const float* qkv_t = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.qkv)) + uint32_t(t) * sa.row_n;
        float qk_val = qkv_t[0];
        if (tid < 2 * kHeadDim) {
            const float ss = (tid < kHeadDim)
                ? ((s_red[64] + s_red[65]) + (s_red[66] + s_red[67]))
                : ((s_red[68] + s_red[69]) + (s_red[70] + s_red[71]));
            const float norm_v = qk_val * herd::musa_math::rsqrtf_fast(ss + sa.eps);
            if (tid < kHeadDim) s_q[tid] = norm_v * 0.08838834764831845f;
            else s_k[tid - kHeadDim] = norm_v;
        }
        __syncthreads();
        const uint32_t th_idx = uint32_t(t) * uint32_t(sa.v_heads) + uint32_t(sa.h);
        const float dc = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.decay))[th_idx];
        const int k_off0 = g * 8;
        float p0 = raw_fp16_dot8_decay(s0, dc, s_k + k_off0);
        asm volatile("" ::: "memory");
        float p1 = raw_fp16_dot8_decay(s1, dc, s_k + k_off0 + 64);
        if constexpr (V_SPLITS == 4) {
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = p0;
            __syncthreads();
            float acc_p = 0.0f;
            if (g < 4) acc_p = (p0 + s_red[local_r * 4 + g]) + p1;
            __syncthreads();
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = p1;
            __syncthreads();
            if (g < 4) s_red[local_r * 4 + g] = acc_p + s_red[local_r * 4 + g];
            __syncthreads();
            if (g == 0) {
                const int b = local_r * 4;
                s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
            }
            __syncthreads();
        } else {
            for (int pass = 0; pass < 2; ++pass) {
                const int r_in = local_r - pass * 32;
                const bool in_pass = (r_in >= 0 && r_in < 32);
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = p0;
                __syncthreads();
            }
        }
        const float pred = s_out[local_r];
        const float sh = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.share))[th_idx];
        const float delta = (s_v[local_r] - pred) * sh;
        float o0 = 0.0f, o1 = 0.0f;
        s0 = raw_fp16_update8_dotq(s0, dc, delta, s_k + k_off0, s_q + k_off0, o0);
        asm volatile("" ::: "memory");
        s1 = raw_fp16_update8_dotq(s1, dc, delta, s_k + k_off0 + 64, s_q + k_off0 + 64, o1);
        __syncthreads();
        if constexpr (V_SPLITS == 4) {
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = o0;
            __syncthreads();
            float acc_o = 0.0f;
            if (g < 4) acc_o = (o0 + s_red[local_r * 4 + g]) + o1;
            __syncthreads();
            if (g >= 4) s_red[local_r * 4 + (g - 4)] = o1;
            __syncthreads();
            if (g < 4) s_red[local_r * 4 + g] = acc_o + s_red[local_r * 4 + g];
            __syncthreads();
            if (g == 0) {
                const int b = local_r * 4;
                s_out[local_r] = (s_red[b + 0] + s_red[b + 1]) + (s_red[b + 2] + s_red[b + 3]);
            }
            __syncthreads();
        } else {
            for (int pass = 0; pass < 2; ++pass) {
                const int r_in = local_r - pass * 32;
                const bool in_pass = (r_in >= 0 && r_in < 32);
                if (in_pass && g >= 4) s_red[r_in * 4 + (g - 4)] = o0;
                __syncthreads();
            }
        }
        if (tid < kRowsPerCta) {
            const float ov = s_out[tid];
            s_red[tid] = ov * ov;
        }
        __syncthreads();
        if (tid < kRowsPerCta) {
            {
                if ((tid & 31) == 0) {
                    const uint32_t ss_idx = (uint32_t(t) * uint32_t(sa.v_heads) + uint32_t(sa.h)) * 4u + uint32_t(sa.sub_v);
                    reinterpret_cast<float*>(static_cast<std::size_t>(sa.ss_out))[ss_idx] = 0.0f;
                }
            }
            asm volatile("" ::: "memory");
            {
                const uint32_t h_o = uint32_t(sa.h);
                const uint32_t v0_o = uint32_t(sa.v0);
                float out_v = 0.0f;
                if constexpr (APPLY_GATE) {
                    const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));
                    const float g_val = dev_output_gate(
                        zb_p[uint32_t(t) * sa.z_row_stride + h_o * uint32_t(kHeadDim) + v0_o + uint32_t(tid)],
                        sa.output_sigmoid != 0u);
                    asm volatile("" ::: "memory");
                    const auto* on_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.o_norm));
                    out_v = (s_out[tid] * on_p[v0_o + uint32_t(tid)]) * g_val;
                } else {
                    out_v = s_out[tid];
                }
                const uint32_t out_idx = uint32_t(t) * sa.d_inner + h_o * uint32_t(kHeadDim) + v0_o + uint32_t(tid);
                reinterpret_cast<float*>(static_cast<std::size_t>(sa.out))[out_idx] = out_v;
            }
        }
        __syncthreads();
    }
}
#endif
'''


# =============================================================================
# 5. Table-Driven Test Suite
# =============================================================================

class WaveX5P0GdnVgprLmemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hip_raw = GDN_HIP_PATH.read_text(encoding="utf-8")

    def test_r1_r2_r3_splitv_vgpr64_contracts(self) -> None:
        """[CCT {R1, R2, R3}] Real gdn_leap.hip splitv_scaled S1+S2 structural contracts."""
        errs = audit_r1_r2_r3_splitv(self.hip_raw)
        self.assertEqual(errs, [], f"splitv_scaled S1+S2 contract violations:\n" + "\n".join(f"  [{v.code}] {v.detail}" for v in errs))

    def test_r4_r5_head32_ph128_zero_lmem_contracts(self) -> None:
        """[CCT {R4, R5}] Real gdn_leap.hip head32_512 WRITE_PH128=true 0 B LMEM contracts."""
        errs = audit_r4_r5_head32_ph128(self.hip_raw)
        self.assertEqual(errs, [], f"head32_512 WRITE_PH128 contract violations:\n" + "\n".join(f"  [{v.code}] {v.detail}" for v in errs))

    def test_r6_r7_real_extracted_kernels_0ulp_fiber_sim(self) -> None:
        """[CCT {R6, R7}] Compile & run real extracted splitv_scaled + head32_512 kernels under 256T/512T fibers."""
        rc, out = run_real_kernel_fiber_suite(self.hip_raw)
        self.assertEqual(rc, 0, f"Real-kernel fiber simulation failed (rc={rc}):\n{out}")
        self.assertIn("PASS:", out)

    def test_r8_negative_mutations_killed(self) -> None:
        """[CCT {R8}] Adversarial mutations on golden fixture must be killed by specific violation codes."""
        self.assertEqual(audit_r1_r2_r3_splitv(SYNTHETIC_GOLDEN_HIP), [])
        self.assertEqual(audit_r4_r5_head32_ph128(SYNTHETIC_GOLDEN_HIP), [])

        # Table: (name, auditor, old_snippet, new_snippet, expected_code)
        mutations = [
            (
                "M1_sargs_d_inner_back_to_size_t",
                audit_r1_r2_r3_splitv,
                "uint32_t d_inner;",
                "std::size_t d_inner;",
                "R1_SARGS_64BIT_STRIDE",
            ),
            (
                "M2_restore_cross_barrier_o_val_loc",
                audit_r1_r2_r3_splitv,
                "        if (tid < kRowsPerCta) {\n            const float ov = s_out[tid];\n            s_red[tid] = ov * ov;\n        }",
                "        float o_val_loc = 0.0f;\n        if (tid < kRowsPerCta) {\n            o_val_loc = s_out[tid];\n            s_red[tid] = o_val_loc * o_val_loc;\n        }",
                "R2_OVAL_LOC_LIVE_ACROSS_BARRIER",
            ),
            (
                "M3_drop_ss_gate_memory_fence",
                audit_r1_r2_r3_splitv,
                '            asm volatile("" ::: "memory");\n            {\n                const uint32_t h_o',
                '            /* dropped fence */\n            {\n                const uint32_t h_o',
                "R2_MISSING_SS_GATE_FENCE",
            ),
            (
                "M4_hoist_sh_before_dot8",
                audit_r1_r2_r3_splitv,
                "        const float dc = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.decay))[th_idx];",
                "        const float dc = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.decay))[th_idx];\n        const float sh_early = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.share))[th_idx];",
                "R3_SH_NOT_SUNK",
            ),
            (
                "M5_restore_v4_pass_loop",
                audit_r1_r2_r3_splitv,
                "        if constexpr (V_SPLITS == 4) {\n            if (g >= 4) s_red[local_r * 4 + (g - 4)] = p0;",
                "        if constexpr (V_SPLITS == 4) {\n            for (int pass = 0; pass < 1; ++pass) { const int r_in = local_r; if (g >= 4) s_red[r_in * 4 + (g - 4)] = p0; }",
                "R3_V4_STILL_HAS_PASS_LOOP",
            ),
            (
                "M6_drop_s_warp_hi32_shift",
                audit_r4_r5_head32_ph128,
                "            sp32[1] = uint32_t(q8_u >> 32);\n            sp32[2] = uint32_t(out_u);\n            sp32[3] = uint32_t(out_u >> 32);",
                "            sp32[1] = 0u;\n            sp32[2] = uint32_t(out_u);\n            sp32[3] = 0u;",
                "R4_PTR_PARK_INCOMPLETE",
            ),
            (
                "M7_keep_scalar_fdiv_in_ph128",
                audit_r4_r5_head32_ph128,
                "const float inv = (amax > 0.0f) ? (127.0f * herd::musa_math::rcpf_fast(amax)) : 0.0f;",
                "const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;",
                "R5_SCALAR_FDIV_REMAINS",
            ),
            (
                "M8_hoist_hsc_across_shfl",
                audit_r4_r5_head32_ph128,
                "                    uint32_t packed = 0x80808080u;",
                "                    const float hsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;\n                    uint32_t packed = 0x80808080u;",
                "R5_HSC_LIVE_ACROSS_SHFL",
            ),
            (
                "M9_use_u64_ptr_cast_on_swarp",
                audit_r4_r5_head32_ph128,
                "auto* sp32 = reinterpret_cast<uint32_t*>(s_warp + 12);",
                "auto* sp32 = reinterpret_cast<uint64_t*>(s_warp + 12);",
                "R4_PTR_PARK_U64_ALIGN_UB",
            ),
            (
                "M10_keep_raw_q8p_in_loop",
                audit_r4_r5_head32_ph128,
                "auto* base_u8 = reinterpret_cast<uint8_t*>(q8_u);",
                "auto* base_u8 = static_cast<uint8_t*>(q8_p); (void)q8_u;",
                "R4_RAW_Q8P_LEAKS_IN_LOOP",
            ),
            (
                "M11_break_left_assoc_mul_order",
                audit_r1_r2_r3_splitv,
                "out_v = (s_out[tid] * on_p[v0_o + uint32_t(tid)]) * g_val;",
                "out_v = s_out[tid] * (on_p[v0_o + uint32_t(tid)] * g_val);",
                "R2_LEFT_ASSOC_BROKEN",
            ),
            (
                "M12_drop_gate_onorm_fence",
                audit_r1_r2_r3_splitv,
                '                    asm volatile("" ::: "memory");\n                    const auto* on_p',
                '                    /* dropped gate/onorm fence */\n                    const auto* on_p',
                "R2_APPLY_GATE_NOT_SERIALIZED",
            ),
            (
                "M12b_misplace_gate_fence_before_dog",
                audit_r1_r2_r3_splitv,
                '                    const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));\n'
                '                    const float g_val = dev_output_gate(\n'
                '                        zb_p[uint32_t(t) * sa.z_row_stride + h_o * uint32_t(kHeadDim) + v0_o + uint32_t(tid)],\n'
                '                        sa.output_sigmoid != 0u);\n'
                '                    asm volatile("" ::: "memory");',
                '                    asm volatile("" ::: "memory");\n'
                '                    const auto* zb_p = reinterpret_cast<const float*>(static_cast<std::size_t>(sa.z_base));\n'
                '                    const float g_val = dev_output_gate(\n'
                '                        zb_p[uint32_t(t) * sa.z_row_stride + h_o * uint32_t(kHeadDim) + v0_o + uint32_t(tid)],\n'
                '                        sa.output_sigmoid != 0u);',
                "R2_GATE_ONORM_FENCE_ORDER",
            ),
            (
                "M13_sargs_smem_exceeds_1928",
                audit_r1_r2_r3_splitv,
                "        uint32_t z_row_stride;\n        uint32_t d_inner;",
                "        std::size_t z_row_stride;\n        std::size_t d_inner;",
                "R1_SMEM_EXCEEDS_BUDGET",
            ),
        ]
        for mname, auditor, old_s, new_s, exp_code in mutations:
            with self.subTest(mutation=mname):
                self.assertIn(old_s, SYNTHETIC_GOLDEN_HIP, f"Mutation anchor missing for {mname}")
                mutated = SYNTHETIC_GOLDEN_HIP.replace(old_s, new_s, 1)
                got_codes = {v.code for v in auditor(mutated)}
                self.assertIn(exp_code, got_codes, f"Mutation {mname} escaped! Expected {exp_code}, got {got_codes}")

        # Dynamic runtime negative mutations on in-memory copy of real gdn_leap.hip (never touches disk!):
        # D1: Corrupting left-associative `(o * on) * g` -> `o * (on * g)` must fail 0-ULP left-assoc witness.
        if not audit_r1_r2_r3_splitv(self.hip_raw):
            with self.subTest(mutation="D1_runtime_right_assoc_mul"):
                d1_src, n_sub = re.subn(
                    r"\(\s*s_out\s*\[\s*tid\s*\]\s*\*\s*(on_p\s*\[[^;\n]+\])\s*\)\s*\*\s*([A-Za-z_]\w*)\s*;",
                    r"s_out[tid] * (\1 * \2);",
                    self.hip_raw,
                    count=1,
                )
                self.assertEqual(n_sub, 1, "D1 mutation failed to locate left-associative `(s_out[tid] * on_p[...]) * g_val;`")
                rc_d1, out_d1 = run_real_kernel_fiber_suite(d1_src)
                self.assertNotEqual(rc_d1, 0, f"D1 right-assoc mutation escaped runtime 0-ULP witness!\n{out_d1}")
                self.assertIn("SPLITV FAIL", out_d1)

        # D2: Corrupting WRITE_PH128 pointer/output path must fail runtime 512-fiber hi64 mmap witness!
        if not audit_r4_r5_head32_ph128(self.hip_raw):
            with self.subTest(mutation="D2_runtime_ph128_corrupt"):
                d2_src, n_sub = re.subn(
                    r"uint32_t\s*\(\s*([A-Za-z_]\w*)\s*>>\s*32\s*\)",
                    "0u",
                    self.hip_raw,
                )
                if n_sub < 2:
                    # Wave X12-A removed s_warp[12..15] generic pointer parking; corrupt native WRITE_PH128 bias instead.
                    d2_src, n_sub = re.subn(r"\b131072u\b", "65536u", self.hip_raw, count=1)
                    self.assertEqual(n_sub, 1, "D2 mutation failed to locate WRITE_PH128 131072u anchor")
                rc_d2, out_d2 = run_real_kernel_fiber_suite(d2_src)
                self.assertNotEqual(rc_d2, 0, f"D2 WRITE_PH128 mutation escaped runtime witness!\n{out_d2}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
