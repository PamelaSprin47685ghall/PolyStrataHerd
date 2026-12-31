#!/usr/bin/env python3
"""Wave M10-A Slice 4 & Slice 5 adversarial QA suite.

Covers two strictly disjoint targets in `grouped-moe`:
  - `features/grouped-moe/src/imma_u4_experts.hip`:
      R01-R02: `imma_u3_g256_dense_rN_{prequant,argmax,argmax_range}_kernel<4>`
               4-Pass SMEM <= 3,072 B (4-Cluster cliff), 0 LMEM, 0 atomics,
               single-pass weight read, convergent barriers, rem in {1..4} safety.
      R03-R04: `imma_u4_c64_fw512_sk2_inline_{f32,mulsig}_4096_r4_kernel`
               8-Pass `sm.sx[512]` (SMEM <= 2,650 B <= 3,072 B), 0 LMEM,
               0 atomics, convergent WAR/RAW barriers, exact `__expf` parity.
  - `features/grouped-moe/src/seams.cpp`:
      R05-R07: `sym_pp_draft_rows1_step0_fused_argmax` (DRW2):
               merged m=2 prefix (`q4_mtp_eh_concat(..., 2)` + `2*hc_` d_proj_ +
               `gr_read(B.hc_attn, ..., 2)`), Phase B exception-safe RAII shift
               of ALL 4 pointers (`at_`, `r_`, `xn_`, `gr_inj_attn_`) avoiding the
               upstream `Qwen4::shift_rows` blind spot, consistent `d_hc_head_` ->
               `lm_head` `xn_` addressing, and `blk.40` `g_allow_defer_moe_combine`
               fusion into `d_hc_head_` before `flush_pending_moe_combine()` and
               before `window > 2` `r_ -> hn_+dh` copy.
      R08-R09: `musa_sym_pp_bgen_mtp_tiktok` (N == 2):
               defer `keep_gpu0(cur, kept_cur)` past GPU1 `DRW2/keep1+draft` +
               `sym_pp_window_stage1(nxt)` when `b2_split_b == 0` (default),
               keep early before `sym_lmhead_launch_gpu0` when `b2_split_b > 0`,
               execute strictly BEFORE `sym_pp_preload_stage0_row0` and
               `cudaEventSynchronize(ev_dr)`, and guarantee EXACTLY ONCE across
               all `(b2_split_b, want_next_cur, has_dr, drw2_ok, kept_cur)` paths.
      R10:     Closed-loop Meta-QA: 2 distinct legitimate Golden styles (0 FP)
               and 32 targeted adversarial single-point mutants (100% kill).
"""

from __future__ import annotations

import math
import pathlib
import random
import re
import struct
import unittest
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

if __package__:
    from .musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits
else:
    from musa_wave_m1b_o13_bgen_mtp_ring_test import expand_native_waits

ROOT = pathlib.Path(__file__).resolve().parents[3]
U4_PATH = ROOT / "features" / "grouped-moe" / "src" / "imma_u4_experts.hip"
SEAMS_PATH = ROOT / "features" / "grouped-moe" / "src" / "seams.cpp"

MP21_SMEM_CLIFF_BYTES = 3072
MP21_SMEM_META_U3_BYTES = 532
MP21_SMEM_META_WO4_BYTES = 532
WO4_SMEM_TARGET_BYTES = 2650


# =============================================================================
# 1. C++/HIP Lexical & Structural Parsing Helpers (Anti-Comment / Anti-String)
# =============================================================================

def strip_cpp_comments(src: str, blank_strings: bool = False) -> str:
    out: List[str] = []
    i, n = 0, len(src)
    in_str: Optional[str] = None
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if in_str is not None:
            if ch == "\\" and i + 1 < n:
                out.append("  " if blank_strings else src[i : i + 2])
                i += 2
                continue
            if ch == in_str:
                out.append(" " if blank_strings else ch)
                in_str = None
            else:
                out.append("\n" if ch == "\n" else (" " if blank_strings else ch))
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n and not (src[i] == "*" and i + 1 < n and src[i + 1] == "/"):
                out.append("\n" if src[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append("  ")
                i += 2
            continue
        if ch in ('"', "'"):
            in_str = ch
            out.append(" " if blank_strings else ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_matching_delim(src: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(src)):
        c = src[i]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_function(clean: str, name: str) -> Optional[Tuple[str, str, int, int]]:
    """Return (header_with_template, body_inside_braces, def_start, body_end)."""
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    for m in pat.finditer(clean):
        lparen = m.end() - 1
        rparen = find_matching_delim(clean, lparen, "(", ")")
        if rparen < 0:
            continue
        j = rparen + 1
        while j < len(clean) and clean[j] in " \t\r\n":
            j += 1
        # Skip trailing qualifiers (noexcept, const, override)
        while True:
            qm = re.match(r"(?:noexcept|const|override)\b", clean[j:])
            if not qm:
                break
            j += qm.end()
            while j < len(clean) and clean[j] in " \t\r\n":
                j += 1
        if j >= len(clean) or clean[j] != "{":
            continue
        end_brace = find_matching_delim(clean, j, "{", "}")
        if end_brace < 0:
            continue
        # Walk backwards up to 400 chars for signature + template header
        hstart = max(0, m.start() - 400)
        # Trim to statement/preprocessor boundary (previous ';' or '}' or '#...\n')
        for cut in (clean.rfind("}", hstart, m.start()), clean.rfind(";", hstart, m.start())):
            if cut >= 0:
                hstart = max(hstart, cut + 1)
        for pm in re.finditer(r"^\s*#[^\n]*\n", clean[hstart : m.start()], re.M):
            hstart = hstart + pm.end()
        hdr = clean[hstart:j]
        body = clean[j + 1 : end_brace]
        return hdr, body, m.start(), end_brace + 1
    return None


def is_inside_musa_guard(clean: str, pos: int) -> bool:
    """Track #if/#ifdef/#elif/#else/#endif stack to confirm pos requires __MUSA_BUILD__."""
    stack: List[Tuple[bool, bool]] = []  # (is_musa_positive, branch_active_is_musa)
    for m in re.finditer(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)$", clean[:pos], re.M):
        kw, rest = m.group(1), m.group(2)
        if kw == "ifdef":
            is_m = bool(re.search(r"\b__MUSA_BUILD__\b", rest))
            stack.append((is_m, is_m))
        elif kw == "ifndef":
            is_m = bool(re.search(r"\b__MUSA_BUILD__\b", rest))
            stack.append((is_m, False))
        elif kw == "if":
            has_m = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", rest))
            neg_m = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", rest))
            pos_m = has_m and not neg_m
            stack.append((has_m, pos_m))
        elif kw == "elif":
            if stack:
                has_m = bool(re.search(r"defined\s*\(\s*__MUSA_BUILD__\s*\)|defined\s+__MUSA_BUILD__", rest))
                neg_m = bool(re.search(r"!\s*defined\s*\(\s*__MUSA_BUILD__\s*\)|!\s*defined\s+__MUSA_BUILD__", rest))
                stack[-1] = (has_m, has_m and not neg_m)
        elif kw == "else":
            if stack:
                had_m, was_pos = stack[-1]
                stack[-1] = (had_m, had_m and not was_pos)
        elif kw == "endif":
            if stack:
                stack.pop()
    return any(active for _, active in stack)


def extract_all_if_else_branches(body: str, cond_regex: str) -> List[Tuple[str, Optional[str], int, int]]:
    """Locate ALL `if [constexpr] (<cond_regex>) { then } [else { else_blk }]` blocks."""
    out: List[Tuple[str, Optional[str], int, int]] = []
    pat = re.compile(r"\bif\s*(?:constexpr\s*)?\(")
    for m in pat.finditer(body):
        lp = m.end() - 1
        rp = find_matching_delim(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not re.search(cond_regex, cond):
            continue
        j = rp + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j >= len(body) or body[j] != "{":
            continue
        then_end = find_matching_delim(body, j, "{", "}")
        if then_end < 0:
            continue
        then_blk = body[j + 1 : then_end]
        k = then_end + 1
        while k < len(body) and body[k] in " \t\r\n":
            k += 1
        else_blk: Optional[str] = None
        end_pos = then_end + 1
        if body[k : k + 4] == "else" and (k + 4 >= len(body) or not (body[k + 4].isalnum() or body[k + 4] == "_")):
            k += 4
            while k < len(body) and body[k] in " \t\r\n":
                k += 1
            if k < len(body) and body[k] == "{":
                eend = find_matching_delim(body, k, "{", "}")
                if eend >= 0:
                    else_blk = body[k + 1 : eend]
                    end_pos = eend + 1
        out.append((then_blk, else_blk, m.start(), end_pos))
    return out


def extract_if_else_branches(body: str, cond_regex: str) -> Optional[Tuple[str, Optional[str], int, int]]:
    """Locate first `if [constexpr] (<cond_regex>) { then } [else { else_blk }]`."""
    found = extract_all_if_else_branches(body, cond_regex)
    return found[0] if found else None


def find_local_stack_arrays(body: str) -> List[str]:
    """Detect non-__shared__ local array declarations inside device code (risk LMEM)."""
    # Remove __shared__ unions/structs/arrays and constexpr arrays first
    masked = re.sub(r"__shared__\s+union\s*\{.*?\}\s*\w+\s*;", " ", body, flags=re.S)
    masked = re.sub(r"__shared__\s+struct\s*\{.*?\}\s*\w+\s*;", " ", masked, flags=re.S)
    masked = re.sub(r"__shared__\s+[^;]+;", " ", masked)
    masked = re.sub(r"\bstatic\s+constexpr\s+[^;]+;", " ", masked)
    masked = re.sub(r"\bconstexpr\s+[^;]+;", " ", masked)
    pat = re.compile(
        r"\b(?:float|double|int|unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|"
        r"uint8_t|int8_t|uint64_t|int64_t|uint2|uint4|float2|float4|__half|__half2)\s+"
        r"([A-Za-z_]\w*)\s*\[[^\]]+\]"
    )
    return pat.findall(masked)


def eval_int_expr(expr: str, env: Dict[str, int]) -> int:
    s = expr.strip()
    # Replace C++ ternary `cond ? a : b` recursively
    def _conv_ternary(text: str) -> str:
        # Handle innermost parens or whole expr
        while "?" in text:
            q = text.find("?")
            depth = 0
            c_idx = -1
            for i in range(q + 1, len(text)):
                if text[i] in "([":
                    depth += 1
                elif text[i] in ")]":
                    depth -= 1
                elif text[i] == "?" and depth == 0:
                    # Nested ternary: find matching colon
                    depth += 1
                elif text[i] == ":":
                    if depth == 0:
                        c_idx = i
                        break
                    depth -= 1
            if c_idx < 0:
                break
            cond_s = text[:q].strip()
            t_s = text[q + 1 : c_idx].strip()
            f_s = text[c_idx + 1 :].strip()
            return f"({_conv_ternary(t_s)} if ({cond_s}) else {_conv_ternary(f_s)})"
        return text

    # Strip integer suffixes like 4u, 512u
    s = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", s)
    s = s.replace("&&", " and ").replace("||", " or ")
    # Balance outer parens containing ternary
    def _replace_paren_ternary(m: re.Match[str]) -> str:
        inner = m.group(1)
        return "(" + _conv_ternary(inner) + ")"

    for _ in range(4):
        if "?" not in s:
            break
        s2 = re.sub(r"\(([^()]*\?[^()]*:[^()]*)\)", _replace_paren_ternary, s)
        if s2 == s:
            s = _conv_ternary(s)
            break
        s = s2
    val = eval(s, {"__builtins__": {}}, env)
    return int(val)


TYPE_BYTES = {
    "uint8_t": 1, "int8_t": 1, "char": 1, "bool": 1,
    "uint16_t": 2, "int16_t": 2, "__half": 2,
    "float": 4, "int": 4, "int32_t": 4, "uint32_t": 4, "unsigned": 4, "unsigned int": 4, "__half2": 4,
    "double": 8, "int64_t": 8, "uint64_t": 8, "uint2": 8, "float2": 8,
    "uint4": 16, "float4": 16,
}


def estimate_shared_bytes(body: str, env: Dict[str, int]) -> Tuple[int, List[str]]:
    """Symbolically sum all __shared__ declarations (including union max & struct sum)."""
    local_env = dict(env)
    # Extract `constexpr int NAME = EXPR;`
    for cm in re.finditer(r"\bconstexpr\s+(?:int|size_t|uint32_t)\s+(\w+)\s*=\s*([^;]+);", body):
        try:
            local_env[cm.group(1)] = eval_int_expr(cm.group(2), local_env)
        except Exception:
            pass

    def _array_bytes(type_s: str, dims_s: str) -> int:
        ts = re.sub(r"\s+", " ", type_s.strip())
        elem = TYPE_BYTES.get(ts, 4)
        total_elems = 1
        for dm in re.finditer(r"\[([^\]]+)\]", dims_s):
            total_elems *= eval_int_expr(dm.group(1), local_env)
        return elem * total_elems

    def _struct_or_union_bytes(kind: str, inner: str) -> int:
        # Handle nested structs inside union
        members: List[int] = []
        pos = 0
        while pos < len(inner):
            sm = re.search(r"\b(struct|union)\s*\{", inner[pos:])
            if sm:
                pre = inner[pos : pos + sm.start()]
                for fm in re.finditer(
                    r"\b(unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|int64_t|float4|float2|uint4|uint2|float|double|int|__half2|__half)\s+\w+((?:\s*\[[^\]]+\])*)\s*;",
                    pre,
                ):
                    members.append(_array_bytes(fm.group(1), fm.group(2)))
                lbr = pos + sm.end() - 1
                rbr = find_matching_delim(inner, lbr, "{", "}")
                if rbr < 0:
                    break
                sub_sz = _struct_or_union_bytes(sm.group(1), inner[lbr + 1 : rbr])
                semi = inner.find(";", rbr)
                members.append(sub_sz)
                pos = (semi + 1) if semi >= 0 else (rbr + 1)
            else:
                rem = inner[pos:]
                for fm in re.finditer(
                    r"\b(unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|int64_t|float4|float2|uint4|uint2|float|double|int|__half2|__half)\s+\w+((?:\s*\[[^\]]+\])*)\s*;",
                    rem,
                ):
                    members.append(_array_bytes(fm.group(1), fm.group(2)))
                break
        if not members:
            return 0
        return max(members) if kind == "union" else sum(members)

    total = 0
    notes: List[str] = []
    idx = 0
    while idx < len(body):
        m = re.search(r"\b__shared__\s+", body[idx:])
        if not m:
            break
        start = idx + m.end()
        um = re.match(r"(union|struct)\s*\{", body[start:])
        if um:
            lbr = start + um.end() - 1
            rbr = find_matching_delim(body, lbr, "{", "}")
            if rbr < 0:
                break
            sz = _struct_or_union_bytes(um.group(1), body[lbr + 1 : rbr])
            total += sz
            notes.append(f"{um.group(1)}={sz}B")
            semi = body.find(";", rbr)
            idx = (semi + 1) if semi >= 0 else (rbr + 1)
            continue
        semi = body.find(";", start)
        if semi < 0:
            break
        decl = body[start:semi].strip()
        fm = re.match(
            r"(unsigned\s+int|uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t|uint64_t|int64_t|float4|float2|uint4|uint2|float|double|int|__half2|__half)\s+(\w+)((?:\s*\[[^\]]+\])*)",
            decl,
        )
        if fm:
            sz = _array_bytes(fm.group(1), fm.group(3))
            total += sz
            notes.append(f"{fm.group(2)}={sz}B")
        idx = semi + 1
    return total, notes


def find_divergent_syncthreads(body: str, divergent_id_pat: str = r"\b(?:tid|lane|r|k4|half|head|rh|lt|ri|hloc|l256)\b") -> List[str]:
    """Detect any __syncthreads() nested directly inside a thread-dependent `if (...)` block."""
    issues: List[str] = []
    # Scan all `if (...) { ... }` blocks (excluding `if constexpr`)
    for m in re.finditer(r"\bif\s*\(", body):
        # Skip `if constexpr`
        lp = m.end() - 1
        rp = find_matching_delim(body, lp, "(", ")")
        if rp < 0:
            continue
        cond = body[lp + 1 : rp]
        if not re.search(divergent_id_pat, cond):
            continue
        j = rp + 1
        while j < len(body) and body[j] in " \t\r\n":
            j += 1
        if j < len(body) and body[j] == "{":
            end_b = find_matching_delim(body, j, "{", "}")
            if end_b >= 0 and "__syncthreads" in body[j + 1 : end_b]:
                issues.append(f"divergent `if ({cond.strip()})` contains __syncthreads()")
        else:
            semi = body.find(";", j)
            if semi >= 0 and "__syncthreads" in body[j:semi]:
                issues.append(f"divergent `if ({cond.strip()})` directly guards __syncthreads()")
    return issues


def extract_calls_with_args(body: str, fn_pattern: str) -> List[Tuple[int, str, List[str]]]:
    """Return list of (pos, matched_name, [top-level arg strings]) for calls matching fn_pattern."""
    results: List[Tuple[int, str, List[str]]] = []
    pat = re.compile(rf"({fn_pattern})\s*\(")
    for m in pat.finditer(body):
        lp = m.end() - 1
        rp = find_matching_delim(body, lp, "(", ")")
        if rp < 0:
            continue
        arg_str = body[lp + 1 : rp]
        args: List[str] = []
        cur: List[str] = []
        d_p = d_b = d_c = 0
        for ch in arg_str:
            if ch == "(":
                d_p += 1
            elif ch == ")":
                d_p -= 1
            elif ch == "[":
                d_b += 1
            elif ch == "]":
                d_b -= 1
            elif ch == "{":
                d_c += 1
            elif ch == "}":
                d_c -= 1
            elif ch == "," and d_p == 0 and d_b == 0 and d_c == 0:
                args.append("".join(cur).strip())
                cur = []
                continue
            cur.append(ch)
        if cur or arg_str.strip():
            args.append("".join(cur).strip())
        results.append((m.start(), m.group(1), args))
    return results


# =============================================================================
# 2. IEEE-754 Float32 / FP16 / DP4A Bit-Exact Hardware Simulators (Oracles)
# =============================================================================

def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_add(a: float, b: float) -> float:
    return f32(f32(a) + f32(b))


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def f32_fma(a: float, b: float, c: float) -> float:
    # Accurate single-rounding FMA using exact float arithmetic -> f32
    return f32(math.fma(f32(a), f32(b), f32(c))) if hasattr(math, "fma") else f32(f32(a) * f32(b) + f32(c))


def f16_round(x: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", x))[0])


def dp4a_u8(a_u32: int, b_u32: int, c_u32: int) -> int:
    acc = c_u32 & 0xFFFFFFFF
    for shift in (0, 8, 16, 24):
        acc = (acc + ((a_u32 >> shift) & 0xFF) * ((b_u32 >> shift) & 0xFF)) & 0xFFFFFFFF
    return acc


def i32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - 0x100000000 if (u & 0x80000000) else u


def u3_dp12_row(w0: int, w1: int, w2: int, sx: Sequence[int], base: int, acc: int) -> int:
    ks = (
        w0 & 0x07070707,
        (w0 >> 3) & 0x07070707,
        ((w0 >> 6) & 0x03030303) | ((w1 << 2) & 0x04040404),
        (w1 >> 1) & 0x07070707,
        (w1 >> 4) & 0x07070707,
        ((w1 >> 7) & 0x01010101) | ((w2 << 1) & 0x06060606),
        (w2 >> 2) & 0x07070707,
        (w2 >> 5) & 0x07070707,
    )
    for i, k in enumerate(ks):
        acc = dp4a_u8(k, sx[base + i], acc)
    return acc


# ---- Oracle 1: U3_g256 R=4 (1-Pass 520 ref vs 4-Pass 130 & 128) ----

def sim_u3_r4_block(
    x_u32_rows: List[List[int]],        # [rem][512]
    x_scales: List[float],              # [rem]
    w_u4_tiles: List[List[Tuple[int, int, int, int]]],  # [12][256] uint4
    w_meta: List[Tuple[float, int]],    # [256] -> (sc_g0, ws_g0, sc_g1, ws_g1) encoded per tid
    w_meta_g1: List[Tuple[float, int]],
    rem: int,
    logical_n_out: int,
    glob_b64: int,
    out_scale: float,
    mode: str,                          # "ref_520", "4pass_130", "4pass_128", "bad_stride520_oob", "bad_no_swap", "bad_wrong_sxs"
) -> Tuple[List[List[int]], List[Tuple[int, int, int]]]:
    """Simulate 256-thread CTA for U3_g256 R=4 prequant + argmax_range.

    Returns:
      - y_bits: [rem][64] IEEE-754 f32 bit patterns (for rows < logical_n_out else 0)
      - argmax_sigs: [rem] (bmax_bits, bidx, bsum_bits)
    """
    assert 1 <= rem <= 4
    # Compute exact per-group 64-word sums sxs[ri][0..7]
    sxs = [[0] * 8 for _ in range(4)]
    for ri in range(rem):
        for gidx in range(8):
            s = 0
            for w in range(64):
                s = dp4a_u8(x_u32_rows[ri][gidx * 64 + w], 0x01010101, s)
            sxs[ri][gidx] = s

    # Build sx layout per mode
    if mode == "ref_520":
        stride = 520
        sx = [0] * (4 * stride)
        for ri in range(rem):
            for w in range(512):
                pad = (w >> 6) * 65 + (w & 63)
                sx[ri * stride + pad] = x_u32_rows[ri][w]
    elif mode in ("4pass_130", "bad_no_swap", "bad_wrong_sxs"):
        stride = 130  # 2 x 65-word padded slots per row => 4 * 130 = 520 words = 2,080 B
        sx = [0] * (4 * stride)
    elif mode == "4pass_128":
        stride = 128  # 4 x 32-word unpadded slots per row => 4 * 128 = 512 words = 2,048 B
        sx = [0] * (4 * stride)
    elif mode == "bad_stride520_oob":
        stride = 130
        sx = [0] * (4 * stride)
    else:
        raise ValueError(mode)

    def load_pass_4pass(step: int) -> None:
        g = step >> 1
        c = step & 1
        for ri in range(rem):
            for k4 in range(4):
                gidx = g * 4 + k4
                src_base = gidx * 64 + c * 32
                if stride == 130:
                    dst_base = ri * 130 + (k4 >> 1) * 65 + (k4 & 1) * 32
                else:
                    dst_base = ri * 128 + k4 * 32
                for j in range(32):
                    sx[dst_base + j] = x_u32_rows[ri][src_base + j]

    # Per-thread accumulators [256][4]
    acc_f = [[f32(0.0)] * 4 for _ in range(256)]
    a_u = [[0] * 4 for _ in range(256)]

    if mode in ("4pass_130", "4pass_128", "bad_no_swap", "bad_wrong_sxs", "bad_stride520_oob"):
        load_pass_4pass(0)

    for step in range(4):
        g = step >> 1
        c = step & 1
        if step > 0:
            if mode in ("4pass_130", "4pass_128", "bad_wrong_sxs"):
                load_pass_4pass(step)
            elif mode == "bad_no_swap":
                pass  # Bug witness: forgot to load subsequent step quarters
        base_tile = step * 3
        for tid in range(256):
            k4 = tid & 3
            gidx = g * 4 + k4
            wa = w_u4_tiles[base_tile + 0][tid]
            wb = w_u4_tiles[base_tile + 1][tid]
            wc = w_u4_tiles[base_tile + 2][tid]

            if mode == "ref_520":
                xoff = gidx * 65 + c * 32
                eff_stride = 520
            elif mode == "bad_stride520_oob":
                xoff = gidx * 65 + c * 32
                eff_stride = 520  # Bug witness: OOB against sx[520]
            elif stride == 130:
                xoff = (k4 >> 1) * 65 + (k4 & 1) * 32
                eff_stride = 130
            else:
                xoff = k4 * 32
                eff_stride = 128

            for ri in range(rem):
                b = ri * eff_stride + xoff
                if b + 31 >= len(sx):
                    raise IndexError(f"OOB sx access at {b + 31} >= {len(sx)}")
                acc_i = a_u[tid][ri]
                acc_i = u3_dp12_row(wa[0], wa[1], wa[2], sx, b + 0, acc_i)
                acc_i = u3_dp12_row(wa[3], wb[0], wb[1], sx, b + 8, acc_i)
                acc_i = u3_dp12_row(wb[2], wb[3], wc[0], sx, b + 16, acc_i)
                acc_i = u3_dp12_row(wc[1], wc[2], wc[3], sx, b + 24, acc_i)
                a_u[tid][ri] = acc_i

            if c == 1:
                sc, ws = w_meta[tid] if g == 0 else w_meta_g1[tid]
                wsu8 = (ws << 8) & 0xFFFFFFFF
                for ri in range(rem):
                    sxs_idx = k4 if mode == "bad_wrong_sxs" else gidx
                    sd = i32(((a_u[tid][ri] << 1) - wsu8 - sxs[ri][sxs_idx] * 7 + 256 * 896) & 0xFFFFFFFF)
                    acc_f[tid][ri] = f32_fma(f32(float(sd)), f32(sc), acc_f[tid][ri])
                    a_u[tid][ri] = 0

    # 4-lane shuffle xor(1) then xor(2)
    y_bits = [[0] * 64 for _ in range(rem)]
    argmax_sigs: List[Tuple[int, int, int]] = []
    for ri in range(rem):
        row_vals = [float("-inf")] * 64
        for r in range(64):
            t0 = r * 4
            s01 = f32_add(acc_f[t0][ri], acc_f[t0 + 1][ri])
            s23 = f32_add(acc_f[t0 + 2][ri], acc_f[t0 + 3][ri])
            tot = f32_add(s01, s23)
            g_row = glob_b64 * 64 + r
            if g_row < logical_n_out:
                v = f32_mul(tot, f32_mul(f32(x_scales[ri]), f32(out_scale)))
                y_bits[ri][r] = f32_bits(v)
                row_vals[r] = v if not math.isnan(v) else float("-inf")
        # Exact tie-breaking argmax + online softmax sum over 64 entries
        best_m = float("-inf")
        best_i = logical_n_out
        for r in range(64):
            v = row_vals[r]
            gi = (glob_b64 * 64 + r) if v > float("-inf") else logical_n_out
            if v > best_m or (v == best_m and gi < best_i):
                best_m = v
                best_i = gi
        bsum = f32(0.0)
        if best_m > float("-inf"):
            for r in range(64):
                if row_vals[r] > float("-inf"):
                    bsum = f32_add(bsum, f32(math.exp(f32(row_vals[r] - best_m))))
        argmax_sigs.append((f32_bits(best_m), best_i, f32_bits(bsum)))
    return y_bits, argmax_sigs


# ---- Oracle 2: inline_{f32,mulsig}_4096_r4 (4-Pass sx[1024] ref vs 8-Pass sx[512]) ----

def sim_wo4_4096_r4(
    x_u32_rows: List[List[int]],        # [4][1024] (K=4096 -> 1024 u32 words per row)
    x_scales: List[float],
    x_sums: List[int],
    w_u4_tiles: List[List[Tuple[int, int, int, int]]],  # [32][256] uint4 (32 k128 tiles)
    w_scales: List[float],              # [64]
    w_sums: List[int],                  # [64]
    rows: int,
    logical_n_out: int,
    out_scale: float,
    layout: str,                        # "ref_4pass_1024", "8pass_128_interleaved", "8pass_64_splithalf",
                                        # "8pass_mulsig_128", "bad_half4_stride", "bad_pass4_trunc", "bad_stride256_oob"
) -> List[List[int]]:
    """Bit-exact 512-thread simulation of K=4096 U4 r4 decode."""
    assert 1 <= rows <= 4
    # Replicate thread-held registers:
    # f32 layout: tid in 0..511 holds q_r0 = x[r][tid], q_r1 = x[r][512 + tid]
    # mulsig layout: head=tid>>5 (0..15), lane=tid&31 holds q_r0 = x[r][head*64+lane], q_r1 = x[r][head*64+32+lane]
    q0 = [[0] * 512 for _ in range(4)]
    q1 = [[0] * 512 for _ in range(4)]
    for r in range(4):
        r_src = r if r < rows else 0
        for tid in range(512):
            if layout == "8pass_mulsig_128":
                head, lane = tid >> 5, tid & 31
                q0[r][tid] = x_u32_rows[r_src][head * 64 + lane]
                q1[r][tid] = x_u32_rows[r_src][head * 64 + 32 + lane]
            else:
                q0[r][tid] = x_u32_rows[r_src][tid]
                q1[r][tid] = x_u32_rows[r_src][512 + tid]

    acc = [[0] * 4 for _ in range(512)]

    def dp_row(sx: Sequence[int], base: int, w: Tuple[int, int, int, int], a: int) -> int:
        if base + 28 >= len(sx):
            raise IndexError(f"OOB sx access at {base + 28} >= {len(sx)}")
        for wi, ww in enumerate(w):
            lo = ww & 0x0F0F0F0F
            hi = (ww >> 4) & 0x0F0F0F0F
            a = dp4a_u8(lo, sx[base + wi * 8 + 0], a)
            a = dp4a_u8(hi, sx[base + wi * 8 + 4], a)
        return a

    if layout == "ref_4pass_1024":
        sx = [0] * 1024
        for p in range(4):
            want_hi = p & 1
            use_q1 = p >= 2
            for tid in range(512):
                if (tid >> 8) == want_hi:
                    i = tid & 255
                    for r in range(4):
                        sx[r * 256 + i] = q1[r][tid] if use_q1 else q0[r][tid]
            for tid in range(512):
                half, l256 = tid >> 8, tid & 255
                k4 = l256 & 3
                for kt in range(4):
                    w = w_u4_tiles[p * 8 + half * 4 + kt][l256]
                    ko = (half * 4 + kt) * 32 + k4
                    for r in range(4):
                        acc[tid][r] = dp_row(sx, r * 256 + ko, w, acc[tid][r])

    elif layout in ("8pass_128_interleaved", "8pass_mulsig_128", "bad_half4_stride", "bad_pass4_trunc", "bad_stride256_oob"):
        sx = [0] * 512
        n_passes = 4 if layout == "bad_pass4_trunc" else 8
        row_stride = 256 if layout == "bad_stride256_oob" else 128
        half_k_mul = 4 if layout == "bad_half4_stride" else 2
        for p in range(n_passes):
            for tid in range(512):
                if layout == "8pass_mulsig_128":
                    head, lane = tid >> 5, tid & 31
                    if (head >> 1) == p:
                        hloc = head & 1
                        for r in range(4):
                            sx[r * row_stride + hloc * 64 + lane] = q0[r][tid]
                            sx[r * row_stride + hloc * 64 + 32 + lane] = q1[r][tid]
                else:
                    if (tid >> 7) == (p & 3):
                        i = tid & 127
                        use_q1 = p >= 4
                        for r in range(4):
                            dst = r * row_stride + i
                            if dst >= len(sx):
                                raise IndexError(f"OOB sx write at {dst} >= {len(sx)}")
                            sx[dst] = q1[r][tid] if use_q1 else q0[r][tid]
            for tid in range(512):
                half, l256 = tid >> 8, tid & 255
                k4 = l256 & 3
                for kt in range(2):
                    tile_idx = p * 4 + half * half_k_mul + kt
                    if tile_idx >= 32:
                        raise IndexError(f"OOB weight tile {tile_idx} >= 32")
                    w = w_u4_tiles[tile_idx][l256]
                    ko = (half * half_k_mul + kt) * 32 + k4
                    for r in range(4):
                        acc[tid][r] = dp_row(sx, r * row_stride + ko, w, acc[tid][r])

    elif layout == "8pass_64_splithalf":
        # Split-K=2 dual-half layout: sx[0..255] = 4 rows x 64 words for half==0 (K[0..2047]),
        # sx[256..511] = 4 rows x 64 words for half==1 (K[2048..4095]).
        sx = [0] * 512
        for p in range(8):
            for tid in range(512):
                if (tid >> 6) == p:
                    i = tid & 63
                    for r in range(4):
                        sx[0 * 256 + r * 64 + i] = q0[r][tid]
                        sx[1 * 256 + r * 64 + i] = q1[r][tid]
            for tid in range(512):
                half, l256 = tid >> 8, tid & 255
                k4 = l256 & 3
                for kt in range(2):
                    tile_idx = half * 16 + p * 2 + kt
                    w = w_u4_tiles[tile_idx][l256]
                    ko = kt * 32 + k4
                    for r in range(4):
                        acc[tid][r] = dp_row(sx, half * 256 + r * 64 + ko, w, acc[tid][r])
    else:
        raise ValueError(layout)

    # 4-lane shuffle + half0/half1 reduction + dequant
    out_bits = [[0] * 64 for _ in range(rows)]
    for col in range(64):
        if col >= logical_n_out:
            continue
        ws = f32_mul(f32(w_scales[col]), f32(out_scale))
        wsu7 = (w_sums[col] << 7) & 0xFFFFFFFF
        for r in range(rows):
            s0 = sum(acc[col * 4 + k][r] for k in range(4)) & 0xFFFFFFFF
            s1 = sum(acc[256 + col * 4 + k][r] for k in range(4)) & 0xFFFFFFFF
            dot = (s0 + s1) & 0xFFFFFFFF
            sd = i32((dot - wsu7 - ((x_sums[r] << 3) & 0xFFFFFFFF) + (4096 << 10)) & 0xFFFFFFFF)
            out_bits[r][col] = f32_bits(f32_mul(f32(float(sd)), f32_mul(ws, f32(x_scales[r]))))
    return out_bits


# ---- Oracle 3: DRW2 Merged m=2 Prefix + Phase B 4-Pointer RAII + Defer Combine ----

@dataclass
class Drw2SimOutcome:
    eh_calls: Tuple[int, ...]             # m values of q4_mtp_eh_concat calls
    d_proj_calls: Tuple[int, ...]         # total_s values
    hc_attn_calls: Tuple[int, ...]        # n values
    phaseA_row: int                       # row index seen by block_rows(pos_keep, 1)
    phaseB_at_off: int                    # at_ offset seen by block_attend(pos_next, 1)
    phaseB_r_off: int                     # r_ row offset seen by gr_read_after_write(hc_ffn)
    phaseB_xn_off: int                    # xn_ row offset seen by block_attend
    phaseB_inj_off: int                   # gr_inj_attn_ row offset seen by gr_read_after_write(hc_ffn)
    deferred_fused_into_head: bool        # pending combine consumed by d_hc_head_
    window3_copied_fresh_r: bool          # hn_+dh copy saw post-combine r_[1] (or True if window<=2)
    lmhead_xn_matches_head: bool          # lm_head reads same xn_ slot that d_hc_head_ wrote
    all_ptrs_restored: bool               # at_, r_, xn_, gr_inj_attn_ restored after exit/throw
    allow_defer_reset: bool               # g_allow_defer_moe_combine == False on exit/throw


def sim_drw2_contract(
    opt_window: int,
    df2: bool,
    phaseB_throws: bool,
    head_consumes_pending: bool,
    *,
    bug_miss_gr_inj_shift: bool = False,
    bug_early_flush: bool = False,
    bug_copy_r_before_head: bool = False,
    bug_early_raii_end: bool = False,
    bug_manual_restore_no_raii: bool = False,
) -> Drw2SimOutcome:
    # Engine state offsets (row indices)
    st = {"at": 0, "r": 0, "xn": 0, "inj": 0, "allow_defer": False, "pending_combine": False}
    r_combined = [False, False]  # whether MoE combine has been applied to r_[0], r_[1]
    eh_calls: List[int] = []
    d_proj_calls: List[int] = []
    hc_attn_calls: List[int] = []
    phaseA_row = -1
    phaseB_obs = {"at": -1, "r": -1, "xn": -1, "inj": -1}
    deferred_fused = False
    window3_fresh = True
    head_wrote_xn = -1
    lmhead_read_xn = -1

    try:
        # Merged m=2 prefix
        eh_calls.append(2)
        d_proj_calls.append(8)  # 2 * hc_ (hc_=4)
        hc_attn_calls.append(2)

        # Phase A at row 0
        phaseA_row = st["r"]

        # Phase B shift
        saved = (st["at"], st["r"], st["xn"], st["inj"])
        try:
            st["at"] += 2
            st["r"] += 1
            st["xn"] += 1
            if not bug_miss_gr_inj_shift:
                st["inj"] += 1

            phaseB_obs["at"] = st["at"]
            phaseB_obs["r"] = st["r"]
            phaseB_obs["xn"] = st["xn"]
            phaseB_obs["inj"] = st["inj"]

            if phaseB_throws:
                st["allow_defer"] = not df2
                raise RuntimeError("simulated Phase B failure")

            # blk.40 layer_tail with defer enabled
            st["allow_defer"] = not df2
            if st["allow_defer"]:
                st["pending_combine"] = True
            else:
                r_combined[st["r"]] = True
            st["allow_defer"] = False

            if bug_early_flush and st["pending_combine"]:
                r_combined[st["r"]] = True
                st["pending_combine"] = False

            if bug_copy_r_before_head and opt_window > 2:
                window3_fresh = r_combined[st["r"]]

            # d_hc_head_ gr_read
            if st["pending_combine"] and head_consumes_pending:
                deferred_fused = True
                r_combined[st["r"]] = True
                st["pending_combine"] = False
            head_wrote_xn = st["xn"]

            # Post-head fallback flush
            if st["pending_combine"]:
                r_combined[st["r"]] = True
                st["pending_combine"] = False

            if not bug_copy_r_before_head and opt_window > 2:
                window3_fresh = r_combined[st["r"]]

            if bug_early_raii_end:
                st["at"], st["r"], st["xn"], st["inj"] = saved

            lmhead_read_xn = st["xn"]

            if bug_manual_restore_no_raii:
                st["at"], st["r"], st["xn"], st["inj"] = saved
        finally:
            if not bug_manual_restore_no_raii:
                st["at"], st["r"], st["xn"], st["inj"] = saved
            st["allow_defer"] = False
    except RuntimeError:
        pass

    return Drw2SimOutcome(
        eh_calls=tuple(eh_calls),
        d_proj_calls=tuple(d_proj_calls),
        hc_attn_calls=tuple(hc_attn_calls),
        phaseA_row=phaseA_row,
        phaseB_at_off=phaseB_obs["at"],
        phaseB_r_off=phaseB_obs["r"],
        phaseB_xn_off=phaseB_obs["xn"],
        phaseB_inj_off=phaseB_obs["inj"],
        deferred_fused_into_head=deferred_fused,
        window3_copied_fresh_r=window3_fresh,
        lmhead_xn_matches_head=(head_wrote_xn == lmhead_read_xn) if not phaseB_throws else True,
        all_ptrs_restored=(st["at"] == 0 and st["r"] == 0 and st["xn"] == 0 and st["inj"] == 0),
        allow_defer_reset=(not st["allow_defer"]),
    )


# ---- Oracle 4: B=2 Tik-Tok N==2 keep_gpu0 Defer State Machine ----

@dataclass
class B2Keep0Outcome:
    keep0_count: int
    gpu1_enqueued_before_keep0: bool
    preload_saw_updated_pos: bool
    keep0_before_ev_dr_sync: bool
    e0_pos_eq_e1_pos: bool


def sim_b2_tiktok_keep0(
    b2_split_b: int,
    want_next_cur: bool,
    has_dr: bool,
    drw2_ok: bool,
    kept_cur: int,
    *,
    bug_double_keep0: bool = False,
    bug_inside_want_next: bool = False,
    bug_after_preload: bool = False,
    bug_after_ev_dr: bool = False,
) -> B2Keep0Outcome:
    pos_old = 100
    e0_pos = pos_old
    e1_pos = pos_old + kept_cur
    events: List[str] = []
    keep0_count = 0
    preload_pos = -1

    def do_keep0() -> None:
        nonlocal e0_pos, keep0_count
        e0_pos += kept_cur
        keep0_count += 1
        events.append("keep0")

    # Early keep0: ONLY when b2_split_b > 0 (or buggy unconditional)
    if b2_split_b > 0 or bug_double_keep0:
        do_keep0()

    if want_next_cur and b2_split_b > 0:
        events.append("lmhead_gpu0")

    events.append("drw2" if drw2_ok else "keep1_draft")
    events.append("stage1_nxt")

    # Deferred keep0 when b2_split_b == 0
    if not bug_after_preload and not bug_after_ev_dr:
        if bug_inside_want_next:
            if want_next_cur and has_dr and (b2_split_b <= 0 or bug_double_keep0):
                do_keep0()
        elif b2_split_b <= 0 or bug_double_keep0:
            do_keep0()

    if want_next_cur and has_dr:
        preload_pos = e0_pos
        events.append("preload_row0")

    if bug_after_preload and (b2_split_b <= 0 or bug_double_keep0):
        do_keep0()

    if has_dr:
        events.append("sync_ev_dr")

    if bug_after_ev_dr and (b2_split_b <= 0 or bug_double_keep0):
        do_keep0()

    st1_idx = events.index("stage1_nxt")
    keep0_indices = [i for i, e in enumerate(events) if e == "keep0"]
    ev_dr_idx = events.index("sync_ev_dr") if "sync_ev_dr" in events else len(events)

    gpu1_before = all(k > st1_idx for k in keep0_indices) if b2_split_b == 0 else all(k < st1_idx for k in keep0_indices)
    before_ev = all(k < ev_dr_idx for k in keep0_indices)
    preload_ok = (preload_pos == pos_old + kept_cur) if (want_next_cur and has_dr) else True

    return B2Keep0Outcome(
        keep0_count=keep0_count,
        gpu1_enqueued_before_keep0=gpu1_before,
        preload_saw_updated_pos=preload_ok,
        keep0_before_ev_dr_sync=before_ev,
        e0_pos_eq_e1_pos=(e0_pos == e1_pos),
    )


# =============================================================================
# 3. Source-Contract Auditors (R01..R09)
# =============================================================================

U3_R4_KERNELS = (
    "imma_u3_g256_dense_rN_prequant_kernel",
    "imma_u3_g256_dense_rN_argmax_kernel",
    "imma_u3_g256_dense_rN_argmax_range_kernel",
)

WO4_R4_KERNELS = (
    "imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel",
    "imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel",
)


def audit_r1_r2_u3_g256_r4(u4_src: str) -> List[str]:
    """Audit R01 & R02 on imma_u4_experts.hip."""
    clean = strip_cpp_comments(u4_src, blank_strings=False)
    v: List[str] = []

    for kname in U3_R4_KERNELS:
        fn = extract_function(clean, kname)
        if fn is None:
            v.append(f"R01_MISSING_KERNEL({kname}): function not found")
            continue
        hdr, body, start_pos, _ = fn
        if not is_inside_musa_guard(clean, start_pos):
            v.append(f"R01_MUSA_GUARD({kname}): kernel outside `#if defined(__MUSA_BUILD__)`")
        if re.search(r"\batomic\w*\s*\(", body):
            v.append(f"R01_ATOMIC_FORBIDDEN({kname}): global/shared atomic forbidden in U3 decode")
        bad_arrs = find_local_stack_arrays(body)
        if bad_arrs:
            v.append(f"R01_LMEM_STACK_ARRAY({kname}): local stack array(s) {bad_arrs} risk LMEM > 0")

        # Evaluate symbolic SMEM at R=4 (must include any nested __shared__ such as s_wmax[R*8]!)
        raw_smem, notes = estimate_shared_bytes(body, {"R": 4})
        # Also include any called helper `u3_*_r4_*` __shared__ bytes (anti-hide shortcut)
        for hm in set(re.findall(r"\b(u3_\w+)\s*(?:<[^>]*>)?\s*\(", body)):
            hfn = extract_function(clean, hm)
            if hfn is not None:
                h_smem, h_notes = estimate_shared_bytes(hfn[1], {"R": 4})
                if h_smem > 0:
                    raw_smem += h_smem
                    notes.extend(f"{hm}:{n}" for n in h_notes)

        est_elf_smem = raw_smem + MP21_SMEM_META_U3_BYTES
        if est_elf_smem > MP21_SMEM_CLIFF_BYTES:
            v.append(
                f"R01_U3_R4_SMEM_3KB({kname}): R=4 static SMEM {raw_smem}B + {MP21_SMEM_META_U3_BYTES}B "
                f"= {est_elf_smem}B > {MP21_SMEM_CLIFF_BYTES}B cliff ({', '.join(notes)})"
            )

        # Reject leftover kRowStride == 520 for R == 4
        m_ks = re.search(r"constexpr\s+int\s+kRowStride\s*=\s*([^;]+);", body)
        if m_ks:
            try:
                ks_r4 = eval_int_expr(m_ks.group(1), {"R": 4})
                if ks_r4 > 132:
                    v.append(
                        f"R01_U3_R4_ROWSTRIDE({kname}): kRowStride at R=4 is {ks_r4} (> 132; "
                        f"4*{ks_r4}*4 = {16*ks_r4}B breaks 3 KiB cliff!)"
                    )
            except Exception:
                v.append(f"R01_U3_R4_ROWSTRIDE({kname}): cannot evaluate kRowStride `{m_ks.group(1).strip()}` at R=4")

        # Specific R=4 INLINE_F32 bloat guard: must NOT keep separate `__shared__ float s_wmax[R * 8]`
        if kname == "imma_u3_g256_dense_rN_argmax_kernel":
            if re.search(r"__shared__\s+float\s+s_wmax\s*\[\s*R\s*\*\s*8\s*\]", body):
                v.append(
                    "R01_U3_ARGMAX_EXTRA_SWMAX: remove separate `__shared__ float s_wmax[R * 8]` "
                    "in R==4 INLINE_F32 branch and reuse union `rw.s_wmax`"
                )

        # Single-pass weight read guard: `for (int step = 0; step < 4; ++step)` must NOT be nested
        # inside a multi-pass row-pair loop that reloads 199 MB weights twice!
        m_step = re.search(r"for\s*\(\s*int\s+step\s*=\s*0\s*;\s*step\s*<\s*4\s*;\s*\+\+step\s*\)\s*\{", body)
        if not m_step:
            v.append(f"R01_U3_SINGLE_PASS_STEP({kname}): missing 4-step single-pass weight loop `for (int step = 0; step < 4; ++step)`")
        else:
            step_end = find_matching_delim(body, m_step.end() - 1, "{", "}")
            step_blk = body[m_step.end() : step_end] if step_end > 0 else ""
            # Check no outer `for (...; ... < 2; ...)` wraps the step loop (anti weight-reload shortcut)
            prefix_before_step = body[: m_step.start()]
            # Count unclosed `for (` loops before `step`
            open_for = 0
            for fm in re.finditer(r"\bfor\s*\([^)]*\)\s*\{", prefix_before_step):
                fb_end = find_matching_delim(body, fm.end() - 1, "{", "}")
                if fb_end > m_step.start():
                    open_for += 1
            if open_for > 0:
                v.append(
                    f"R01_U3_WEIGHT_RELOAD_FORBIDDEN({kname}): `for (int step = 0; step < 4; ++step)` "
                    "is nested inside an outer loop (2x weight reload destroys 199 MB lm_head bandwidth!)"
                )

            # R02: Inside `step` loop, R==4 must perform 4-pass sx swap with convergent __syncthreads()!
            # Check that R==4 branch (or unified swap) exists inside step loop and has >= 2 __syncthreads()
            # (or swap helper with >= 2 __syncthreads()).
            r4_swap_syncs = len(re.findall(r"\b__syncthreads\s*\(\s*\)", step_blk))
            for hm in set(re.findall(r"\b(u3_\w+)\s*(?:<[^>]*>)?\s*\(", step_blk)):
                hfn = extract_function(clean, hm)
                if hfn is not None:
                    r4_swap_syncs += len(re.findall(r"\b__syncthreads\s*\(\s*\)", hfn[1]))
            if r4_swap_syncs < 2:
                v.append(
                    f"R02_U3_R4_MISSING_SWAP_BARRIERS({kname}): 4-pass step loop has only {r4_swap_syncs} "
                    "__syncthreads() (need WAR + RAW barriers around quarter swap)"
                )
            # Check step loop specifically handles R == 4 (not ONLY `if constexpr (R == 2)`!)
            if not (
                re.search(r"if\s+constexpr\s*\(\s*R\s*==\s*4\s*\)", step_blk)
                or re.search(r"\belse\s*\{[^}]*(?:sx|u\.sx|swap|q_)", step_blk, re.S)
                or re.search(r"\bstep\s*<\s*3\b|\bstep\s*>\s*0\b|\bstep\s*\+\s*1\s*<\s*4\b", step_blk)
            ):
                v.append(
                    f"R02_U3_R4_NO_STEP_SWAP({kname}): step loop only swaps for R==2; missing R==4 quarter swap"
                )

            # Check R02 divergent barrier inside kernel & called swap helpers
            div = find_divergent_syncthreads(body)
            for hm in set(re.findall(r"\b(u3_\w+)\s*(?:<[^>]*>)?\s*\(", body)):
                hfn = extract_function(clean, hm)
                if hfn is not None:
                    div.extend(f"{hm}: {d}" for d in find_divergent_syncthreads(hfn[1]))
            for d in div:
                v.append(f"R02_U3_DIVERGENT_BARRIER({kname}): {d}")

        # Tail guard `rem` checks for rows 1..3
        if not (re.search(r"\b1\s*<\s*rem\b|\brem\s*>\s*1\b|\bri\s*<\s*rem\b", body)
                and re.search(r"\b3\s*<\s*rem\b|\brem\s*>\s*3\b|\bri\s*<\s*rem\b", body)):
            v.append(f"R02_U3_TAIL_REM_GUARD({kname}): missing `rem` tail guard for rows 1..3")

        # Argmax kernels must keep convergent WAR barrier before union `u.sm`
        if "argmax" in kname:
            m_emit = re.search(r"\bauto\s+emit_row\s*=", body)
            if m_emit:
                before_emit = body[max(0, m_emit.start() - 300) : m_emit.start()]
                if "__syncthreads" not in before_emit:
                    v.append(f"R02_U3_UNION_WAR_BARRIER({kname}): missing __syncthreads() before union `u.sm` epilogue")

    return v


def audit_r3_r4_wo4_4096_r4(u4_src: str) -> List[str]:
    """Audit R03 & R04 on imma_u4_experts.hip."""
    clean = strip_cpp_comments(u4_src, blank_strings=False)
    v: List[str] = []

    for kname in WO4_R4_KERNELS:
        fn = extract_function(clean, kname)
        if fn is None:
            v.append(f"R03_MISSING_KERNEL({kname}): function not found")
            continue
        hdr, body, start_pos, _ = fn
        if not is_inside_musa_guard(clean, start_pos):
            v.append(f"R03_MUSA_GUARD({kname}): kernel outside `#if defined(__MUSA_BUILD__)`")
        if re.search(r"\batomic\w*\s*\(", body):
            v.append(f"R03_ATOMIC_FORBIDDEN({kname}): atomic forbidden in K=4096 r4 decode")
        bad_arrs = find_local_stack_arrays(body)
        if bad_arrs:
            v.append(f"R03_LMEM_STACK_ARRAY({kname}): local stack array(s) {bad_arrs} risk LMEM > 0")

        # Must shrink sm.sx[1024] -> sm.sx[512]
        if re.search(r"\buint32_t\s+sx\s*\[\s*1024\s*\]", body):
            v.append(f"R03_WO4_SX_STILL_1024({kname}): `sm.sx[1024]` (4,096 B) still exceeds 3 KiB cliff; must be `sx[512]`")
        if not re.search(r"\buint32_t\s+sx\s*\[\s*512\s*\]", body):
            v.append(f"R03_WO4_MISSING_SX_512({kname}): missing `uint32_t sx[512]` inside `__shared__ union`")

        raw_smem, notes = estimate_shared_bytes(body, {})
        est_elf = raw_smem + MP21_SMEM_META_WO4_BYTES
        if est_elf > WO4_SMEM_TARGET_BYTES or est_elf > MP21_SMEM_CLIFF_BYTES:
            v.append(
                f"R03_WO4_SMEM_3KB({kname}): static SMEM {raw_smem}B + {MP21_SMEM_META_WO4_BYTES}B = "
                f"{est_elf}B > {WO4_SMEM_TARGET_BYTES}B ({', '.join(notes)})"
            )

        # mulsig must keep __expf, forbid bare expf
        if "mulsig" in kname:
            if re.search(r"(?<![_\w])expf\s*\(", body):
                v.append(f"R03_WO4_MULSIG_EXPF({kname}): bare `expf()` forbidden; must use `__expf()` for 0-ULP parity")
            if not re.search(r"\b__expf\s*\(", body):
                v.append(f"R03_WO4_MULSIG_EXPF({kname}): missing `__expf()`")

        # R04: 8-pass loop covering K=4096 with 2 k128 tiles per pass
        m_pass = re.search(r"for\s*\(\s*int\s+pass\s*=\s*0\s*;\s*pass\s*<\s*8\s*;\s*\+\+pass\s*\)\s*\{", body)
        if not m_pass:
            v.append(f"R04_WO4_8PASS_LOOP({kname}): missing `for (int pass = 0; pass < 8; ++pass)` 8-pass loop")
        else:
            p_end = find_matching_delim(body, m_pass.end() - 1, "{", "}")
            p_blk = body[m_pass.end() : p_end] if p_end > 0 else ""

            # Inner kt loop must be 2 tiles/pass (not 4!)
            if re.search(r"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*4\s*;", p_blk):
                v.append(f"R04_WO4_KT_STILL_4({kname}): inner `kt < 4` with 8 passes would double-read/OOB weights; must be `kt < 2`")
            if not re.search(r"for\s*\(\s*int\s+kt\s*=\s*0\s*;\s*kt\s*<\s*2\s*;", p_blk):
                v.append(f"R04_WO4_KT_2({kname}): missing inner 2-tile loop `for (int kt = 0; kt < 2; ++kt)`")

            # Must NOT retain row stride 256 (`1 * 256`, `2 * 256`, `3 * 256`) on `sm.sx` (would OOB 512!)
            if re.search(r"sm\.sx\s*(?:\[\s*[123]\s*\*\s*256\b|\+\s*[123]\s*\*\s*256\b)", p_blk):
                v.append(
                    f"R04_WO4_STRIDE_256_OOB({kname}): `sm.sx` still indexed with row stride 256 (writes/reads past sx[512]!)"
                )

            # Must NOT retain old `pass * 8` weight stride (8 passes * 8 = 64 tiles > 32 tiles OOB!)
            if re.search(r"\bpass\s*\*\s*8\b", p_blk):
                v.append(
                    f"R04_WO4_WEIGHT_PASS8_OOB({kname}): `pass * 8` with 8 passes overflows 32 k128 weight tiles; "
                    "must be `pass * 4` (interleaved-half) or `pass * 2` (split-half)"
                )
            # Must NOT retain `half * 4` in w_base or ko (4 tiles/half = 128 words/row/half > 512 total!)
            if re.search(r"\bhalf\s*\*\s*4\b", body):
                v.append(
                    f"R04_WO4_HALF4_MISMATCH({kname}): `half * 4` mismatches `sx[512]` 8-pass layout; "
                    "must be `half * 2` (interleaved) or `half * 16` (split-half)"
                )

            # Convergent WAR + RAW barriers inside pass loop: at least 2 __syncthreads() in p_blk
            if len(re.findall(r"\b__syncthreads\s*\(\s*\)", p_blk)) < 2:
                v.append(f"R04_WO4_PASS_BARRIERS({kname}): 8-pass loop needs >= 2 __syncthreads() (inter-pass WAR + load RAW)")

        # Divergent barrier check across entire kernel
        for d in find_divergent_syncthreads(body):
            v.append(f"R04_WO4_DIVERGENT_BARRIER({kname}): {d}")

        # Epilogue WAR barrier before sm.sp alias
        m_sp = re.search(r"sm\.sp\.sp0", body)
        if m_sp:
            pre_sp = body[max(0, m_sp.start() - 240) : m_sp.start()]
            if "__syncthreads" not in pre_sp:
                v.append(f"R04_WO4_EPILOGUE_WAR({kname}): missing __syncthreads() before union-aliased `sm.sp` write")

    return v


def audit_r5_r6_r7_drw2_merge(seams_src: str) -> List[str]:
    """Audit R05, R06, R07 on seams.cpp::sym_pp_draft_rows1_step0_fused_argmax."""
    clean = strip_cpp_comments(seams_src, blank_strings=False)
    v: List[str] = []

    fn = extract_function(clean, "sym_pp_draft_rows1_step0_fused_argmax")
    if fn is None:
        return ["R05_MISSING_DRW2: `sym_pp_draft_rows1_step0_fused_argmax` not found in seams.cpp"]
    _, body, _, _ = fn

    # Isolate the sym_pp_exec_graph lambda body
    m_exec = re.search(r"\bsym_pp_exec_graph\s*\([^;]*?\[&\]\s*\{", body, re.S)
    if not m_exec:
        return ["R05_MISSING_GRAPH_LAMBDA: cannot locate `sym_pp_exec_graph(..., [&] { ... })` in DRW2"]
    g_end = find_matching_delim(body, m_exec.end() - 1, "{", "}")
    if g_end < 0:
        return ["R05_MALFORMED_GRAPH_LAMBDA: unclosed graph lambda in DRW2"]
    gbody = body[m_exec.end() : g_end]

    # --- R05: Merged m=2 prefix ---
    eh_calls = extract_calls_with_args(gbody, r"\bq4_mtp_eh_concat\b")
    if len(eh_calls) != 1:
        v.append(
            f"R05_DRW2_EH_CONCAT_ONCE: expected STRICTLY 1 `q4_mtp_eh_concat` call (merged m=2), found {len(eh_calls)}"
        )
    else:
        _, _, args = eh_calls[0]
        # Signature: (cur, hn, enorm, hnorm, gr_xn, n_embd, hc, m, eps, st) -> arg[7] == m
        if len(args) < 8 or not re.fullmatch(r"2u?", args[7].strip()):
            got_m = args[7] if len(args) >= 8 else "<missing>"
            v.append(f"R05_DRW2_EH_CONCAT_M2: `q4_mtp_eh_concat` m arg must be `2`, got `{got_m}`")

    # d_proj_ must project total_s = 2 * e->hc_ (or 2 * hc), and only be called ONCE (not Phase A + Phase B)
    dproj_lin_calls = extract_calls_with_args(gbody, r"e->lin\b")
    dproj_runs = [c for c in extract_calls_with_args(gbody, r"\brun_d_proj\b")]
    has_2hc = bool(re.search(r"\b2\s*\*\s*(?:e->)?hc_\b|\b(?:e->)?hc_\s*\*\s*2\b", gbody))
    if not has_2hc:
        v.append("R05_DRW2_DPROJ_2HC: missing `2 * e->hc_` total_s for merged m=2 `d_proj_` projection")
    if len(dproj_runs) > 1:
        v.append(f"R05_DRW2_DPROJ_ONCE: `run_d_proj()` called {len(dproj_runs)} times (must merge into 1 call!)")
    elif len(dproj_runs) == 0:
        # Direct e->lin(e->d_proj_, ...) path: verify at most 1 non-fallback d_proj_ call block
        dproj_direct = [c for c in dproj_lin_calls if c[2] and "d_proj_" in c[2][0]]
        if not dproj_direct:
            v.append("R05_DRW2_DPROJ_MISSING: missing `d_proj_` projection call")

    # gr_read(B.hc_attn, ..., 2) strictly ONCE with n == 2
    gr_reads = extract_calls_with_args(gbody, r"e->gr_read\b")
    hc_attn_reads = [c for c in gr_reads if c[2] and "hc_attn" in c[2][0]]
    if len(hc_attn_reads) != 1:
        v.append(
            f"R05_DRW2_HC_ATTN_ONCE: expected STRICTLY 1 `e->gr_read(B.hc_attn, ...)` (merged n=2), "
            f"found {len(hc_attn_reads)}"
        )
    else:
        _, _, gargs = hc_attn_reads[0]
        if len(gargs) < 6 or not re.fullmatch(r"2u?", gargs[5].strip()):
            got_n = gargs[5] if len(gargs) >= 6 else "<missing>"
            v.append(f"R05_DRW2_HC_ATTN_N2: `e->gr_read(B.hc_attn, ...)` n arg must be `2`, got `{got_n}`")

    # Phase A block_rows(pos_keep, 1) must exist and occur AFTER merged hc_attn and BEFORE block_attend
    m_brows = re.search(r"e->block_rows\s*\(\s*pos_keep\s*,\s*1\s*\)", gbody)
    m_battn = re.search(r"e->block_attend\s*\(\s*pos_next\s*,\s*1\s*\)", gbody)
    if not m_brows or not m_battn:
        v.append("R05_DRW2_PHASE_A_B_CALLS: missing `e->block_rows(pos_keep, 1)` or `e->block_attend(pos_next, 1)`")
        return v
    if not (hc_attn_reads and hc_attn_reads[0][0] < m_brows.start() < m_battn.start()):
        v.append("R05_DRW2_PHASE_ORDER: must order merged `gr_read(B.hc_attn, 2)` -> `block_rows(pos_keep, 1)` -> `block_attend(pos_next, 1)`")

    # --- R06: Phase B RAII shift of ALL 4 pointers (at_, r_, xn_, gr_inj_attn_) ---
    between_ab = gbody[m_brows.end() : m_battn.start()]
    # Forbid bare `e->shift_rows` unless gr_inj_attn_ is ALSO explicitly shifted
    if re.search(r"e->shift_rows\s*\(", between_ab) and not re.search(r"gr_inj_attn_\s*\+=", between_ab):
        v.append(
            "R06_DRW2_SHIFT_ROWS_TRAP: `e->shift_rows(1)` does NOT shift `gr_inj_attn_` "
            "(upstream qwen4.cpp:879 omits it!); must shift `gr_inj_attn_` explicitly!"
        )

    # Extract all RAII struct definitions & their destructors declared anywhere before `block_attend`
    # whose enclosing scope remains live through Phase B (`enc_close < 0` means lambda top-level, or `enc_close > m_battn.start()`).
    pre_battn = gbody[: m_battn.start()]
    raii_destructors: List[str] = []
    raii_structs: List[Tuple[str, str, int]] = []  # (sname, sbody, abs_rbr)
    raii_inst_blocks: List[Tuple[int, int]] = []  # enclosing scope of each live RAII guard
    for sm in re.finditer(r"\bstruct\s+(\w+)\s*\{", pre_battn):
        lbr = sm.end() - 1
        rbr = find_matching_delim(pre_battn, lbr, "{", "}")
        if rbr < 0:
            continue
        sbody = pre_battn[lbr + 1 : rbr]
        dm = re.search(rf"~\s*{re.escape(sm.group(1))}\s*\(\s*\)\s*\{{", sbody)
        if not dm:
            continue
        dend = find_matching_delim(sbody, dm.end() - 1, "{", "}")
        if dend < 0:
            continue
        dtor_b = sbody[dm.end() : dend]
        # Only count guards whose enclosing block is still alive when Phase B (`block_attend`) starts!
        abs_pos = sm.start()
        depth = 0
        enc_open = -1
        for i in range(abs_pos - 1, -1, -1):
            if gbody[i] == "}":
                depth += 1
            elif gbody[i] == "{":
                if depth == 0:
                    enc_open = i
                    break
                depth -= 1
        enc_close = find_matching_delim(gbody, enc_open, "{", "}") if enc_open >= 0 else -1
        if enc_close >= 0 and enc_close < m_battn.start():
            continue  # Guard already destroyed before Phase B!
        # Verify this struct actually participates in pointer restoration (not an unrelated guard)
        has_ptr_restore = bool(
            re.search(r"\b(?:at_|r_|xn_|gr_inj_attn_)\s*=", dtor_b)
            or re.search(r"\*\s*&\s*\w+\s*;", sbody)
        )
        if not has_ptr_restore:
            continue
        raii_destructors.append(dtor_b)
        raii_structs.append((sm.group(1), sbody, rbr))
        if enc_open >= 0:
            raii_inst_blocks.append((enc_open, enc_close))

    if not raii_destructors:
        v.append(
            "R06_DRW2_NO_RAII_GUARD: Phase B pointer shifts MUST be owned by an exception-safe RAII struct destructor"
        )

    # Verify ALL 4 pointers are shifted in between_ab AND restored in RAII destructor(s)
    all_dtor_text = "\n".join(raii_destructors)
    ptr_specs = [
        ("at_", r"e->at_\s*(?:\+=\s*2|=\s*[^;]*\+\s*2\b)", r"\b(?:e->)?at_\s*=|\bptr\s*=\s*saved\b"),
        ("r_", r"e->r_\s*(?:\+=\s*(?:dh|size_t\s*\(\s*e->hc_dim_\s*\)|e->hc_dim_)|=\s*[^;]*\+\s*(?:dh|e->hc_dim_))", r"\b(?:e->)?r_\s*=|\b(?:r_ptr|r)\s*=\s*\w+"),
        ("xn_", r"e->xn_\s*(?:\+=\s*(?:e_row|size_t\s*\(\s*e->n_embd_\s*\)|e->n_embd_)|=\s*[^;]*\+\s*(?:e_row|e->n_embd_))", r"\b(?:e->)?xn_\s*=|\b(?:xn_ptr|xn)\s*=\s*\w+"),
        ("gr_inj_attn_", r"e->gr_inj_attn_\s*(?:\+=\s*(?:size_t\s*\(\s*e->hc_\s*\)|e->hc_)|=\s*[^;]*\+\s*(?:size_t\s*\(\s*e->hc_\s*\)|e->hc_))", r"\b(?:e->)?gr_inj_attn_\s*=|\b(?:inj_ptr|inj)\s*=\s*\w+"),
    ]
    # Also allow constructor-based RAII (pointer shifted inside struct ctor or initializer)
    # Check both between_ab (for shifts) and live pre_battn RAII destructors (for restores)
    for pname, shift_pat, dtor_pat in ptr_specs:
        # Check shift expression strictly in between_ab (must NOT shift before block_rows!)
        shifted = bool(re.search(shift_pat, between_ab)) or bool(
            re.search(rf"\b{re.escape(pname)}\b[^;]*\+=", between_ab)
        )
        if not shifted:
            v.append(f"R06_DRW2_MISSING_SHIFT({pname}): Phase B must advance `e->{pname}` to row 1 before `block_attend`")
        # Check restoration inside destructor(s): either mentions `->pname =` / `pname =` directly,
        # or binds reference `e->pname` to a guard member restored in dtor.
        restored = bool(re.search(rf"\b{re.escape(pname)}\s*=", all_dtor_text))
        if not restored:
            # Check reference-member binding pattern like `AtPtrGuard g{e->at_, e->at_}` where struct stores `T*& ref; T* saved; ~G(){ ref = saved; }`
            for sname, sbody, abs_rbr in raii_structs:
                # Check if an instance of sname is initialized with `e->pname` (either inline `} g{...};` or `Type g{...};`)
                after_struct = pre_battn[abs_rbr + 1 :]
                inst_m = re.search(rf"(?:^\s*\w+|{re.escape(sname)}\s+\w+)\s*[\{{\(]([^;]+);", after_struct)
                if inst_m and f"e->{pname}" in inst_m.group(1):
                    dm = re.search(rf"~\s*{re.escape(sname)}\s*\(\s*\)\s*\{{", sbody)
                    if dm:
                        dend = find_matching_delim(sbody, dm.end() - 1, "{", "}")
                        dtor_b = sbody[dm.end() : dend] if dend >= 0 else ""
                        ref_fields = re.findall(r"\*\s*&\s*(\w+)\s*;", sbody)
                        if any(re.search(rf"\b{re.escape(rf)}\s*=", dtor_b) for rf in ref_fields):
                            if len(ref_fields) == 1:
                                restored = True
                            else:
                                for rf in ref_fields:
                                    if pname.rstrip("_") in rf or rf in pname:
                                        if re.search(rf"\b{re.escape(rf)}\s*=", dtor_b):
                                            restored = True
                                if not restored and all(re.search(rf"\b{re.escape(rf)}\s*=", dtor_b) for rf in ref_fields):
                                    if sum(1 for p in ("e->at_", "e->r_", "e->xn_", "e->gr_inj_attn_") if p in inst_m.group(1)) <= len(ref_fields):
                                        restored = True
        if not restored:
            v.append(
                f"R06_DRW2_MISSING_RAII_RESTORE({pname}): `e->{pname}` is not restored inside an RAII destructor "
                "(manual post-call restore leaks on exception!)"
            )

    # Check Phase B RAII guard does NOT close between d_hc_head_ gr_read and lm_head
    head_reads = [c for c in gr_reads if c[2] and "d_hc_head_" in c[2][0]]
    if not head_reads:
        v.append("R07_DRW2_MISSING_D_HC_HEAD: missing `e->gr_read(e->d_hc_head_, ...)`")
        return v
    head_pos = head_reads[0][0]
    m_lm = re.search(r"\b(?:sym_lmhead_run_gpu1|imma_u3_lmhead_argmax)\s*\(", gbody)
    if m_lm:
        for enc_open, enc_close in raii_inst_blocks:
            if enc_close > 0 and head_pos < enc_close < m_lm.start():
                v.append(
                    "R06_DRW2_RAII_SCOPE_SPLITS_HEAD_LMHEAD: Phase B pointer guard closes between "
                    "`gr_read(d_hc_head_)` and `lm_head` (`d_hc_head_` writes shifted `xn_` while `lm_head` reads unshifted `xn_`!)"
                )

    # --- R07: blk.40 g_allow_defer_moe_combine fused into d_hc_head_ ---
    m_tail = re.search(r"e->layer_tail\s*\(\s*L\s*,\s*il\s*,\s*1\s*\)", gbody)
    if not m_tail:
        v.append("R07_DRW2_MISSING_LAYER_TAIL: missing `e->layer_tail(L, il, 1)`")
        return v

    pre_tail = gbody[m_battn.end() : m_tail.start()]
    pre_graph = body[: m_exec.start()]
    save_own_m = re.search(
        r"\b(?:const\s+)?bool\s+([A-Za-z_]\w*)\s*=\s*[^;]*\be->opt_\.window\s*(?:>\s*2|>=\s*3)",
        pre_graph + "\n" + pre_tail,
    )
    save_own_name = save_own_m.group(1) if save_own_m else None
    defer_assigns = list(re.finditer(r"\bg_allow_defer_moe_combine\s*=\s*([^;]+);", pre_tail))
    defer_expr = ""
    if defer_assigns:
        rhs = defer_assigns[-1].group(1).strip()
        if re.fullmatch(r"[A-Za-z_]\w*", rhs) and rhs not in ("true", "false"):
            vm = re.search(rf"\b(?:const\s+)?bool\s+{re.escape(rhs)}\s*=\s*([^;]+);", pre_tail[: defer_assigns[-1].start()])
            if not vm:
                vm = re.search(rf"\b(?:const\s+)?bool\s+{re.escape(rhs)}\s*=\s*([^;]+);", pre_graph)
            defer_expr = vm.group(1).strip() if vm else ""
        else:
            defer_expr = rhs
    if not defer_expr or not re.search(r"!e->df2_|\btrue\b", defer_expr) or re.fullmatch(r"false", defer_expr):
        v.append(
            "R07_DRW2_ENABLE_DEFER_BEFORE_TAIL: must set `g_allow_defer_moe_combine = (!e->df2_ && !e->opt_.dump ...)` "
            "(or true) before `e->layer_tail(L, il, 1)`"
        )
    defer_excludes_w3 = bool(
        re.search(r"e->opt_\.window\s*(?:<=\s*2|<\s*3|==\s*2)", defer_expr)
        or (save_own_name and re.search(rf"!\s*{re.escape(save_own_name)}\b", defer_expr))
    )

    between_tail_head = gbody[m_tail.end() : head_pos]
    if not re.search(r"\bg_allow_defer_moe_combine\s*=\s*false\s*;", between_tail_head):
        v.append("R07_DRW2_RESET_DEFER_AFTER_TAIL: must reset `g_allow_defer_moe_combine = false;` after `layer_tail`")

    # Separate any `if (e->opt_.window > 2)` / `if (save_own)` guarded block from unconditional `between_tail_head`
    w3_pat = r"e->opt_\.window\s*>\s*2"
    if save_own_name:
        w3_pat = rf"(?:e->opt_\.window\s*>\s*2|\b{re.escape(save_own_name)}\b)"
    w3_branches = extract_all_if_else_branches(between_tail_head, w3_pat)
    uncond_between = between_tail_head
    for _, _, ws, we in reversed(w3_branches):
        uncond_between = uncond_between[:ws] + " " + uncond_between[we:]

    # Any flush OUTSIDE `if (e->opt_.window > 2)` cancels fusion on the hot window<=2 path!
    if re.search(r"\bflush_pending_moe_combine\s*\(\s*\)", uncond_between):
        v.append(
            "R07_DRW2_EARLY_FLUSH_KILLS_FUSION: unconditional `flush_pending_moe_combine()` between `layer_tail` and "
            "`gr_read(d_hc_head_)` cancels deferred MoE combine fusion on window <= 2!"
        )
    # If `if (e->opt_.window > 2)` copies `e->r_` BEFORE `d_hc_head_`, it MUST EITHER flush before the copy
    # OR have excluded `window > 2` from `g_allow_defer_moe_combine` (otherwise stale residual bug!).
    for w3_blk, _, _, _ in w3_branches:
        m_cp = re.search(r"\bcudaMemcpyAsync\s*\([^;]*e->r_", w3_blk)
        if m_cp:
            m_fl_w3 = re.search(r"\bflush_pending_moe_combine\s*\(\s*\)", w3_blk)
            flushed_before_copy = bool(m_fl_w3 and m_fl_w3.start() < m_cp.start())
            if not flushed_before_copy and not defer_excludes_w3:
                v.append(
                    "R07_DRW2_STALE_WINDOW3_COPY: `if (e->opt_.window > 2)` copies `e->r_` to `hn_+dh` BEFORE "
                    "`gr_read(d_hc_head_)` without flushing or excluding `window > 2` from defer (stale residual bug!)"
                )

    post_head = gbody[head_pos : m_lm.start() if m_lm else len(gbody)]
    if not re.search(r"\bflush_pending_moe_combine\s*\(\s*\)", post_head):
        v.append(
            "R07_DRW2_POST_HEAD_FLUSH: must call `flush_pending_moe_combine()` AFTER `gr_read(d_hc_head_)` "
            "as fallback safety if `d_hc_head_` did not consume pending combine"
        )
    m_w3 = re.search(r"e->opt_\.window\s*>\s*2", post_head)
    m_fl = re.search(r"\bflush_pending_moe_combine\s*\(\s*\)", post_head)
    if m_w3 and m_fl and m_w3.start() < m_fl.start():
        v.append(
            "R07_DRW2_WINDOW3_BEFORE_FLUSH: `e->opt_.window > 2` copy must occur AFTER `flush_pending_moe_combine()` "
            "so fallback non-fused `d_hc_head_` still leaves fresh `e->r_`"
        )

    return v


def audit_r8_r9_b2_keep0_defer(seams_src: str) -> List[str]:
    """Audit R08 & R09 on seams.cpp::musa_sym_pp_bgen_mtp_tiktok (N == 2)."""
    clean = strip_cpp_comments(seams_src, blank_strings=False)
    v: List[str] = []

    fn = extract_function(clean, "musa_sym_pp_bgen_mtp_tiktok")
    if fn is None:
        return ["R08_MISSING_BGEN_MTP_TIKTOK: `musa_sym_pp_bgen_mtp_tiktok` not found in seams.cpp"]
    _, body, _, _ = fn

    body = expand_native_waits(body)

    # Locate the steady-state `if (N == 2)` block inside the beat loop (skipping warmup/init `if (N == 2)` blocks)
    n2_blocks = extract_all_if_else_branches(body, r"\bN\s*==\s*2\b")
    if not n2_blocks:
        return ["R08_MISSING_N2_BRANCH: cannot locate `if (N == 2)` in `musa_sym_pp_bgen_mtp_tiktok`"]
    n2_blk = next(
        (blk for blk, _, _, _ in n2_blocks if re.search(r"\bsym_pp_window_stage1\s*\(", blk)),
        n2_blocks[-1][0],
    )

    # Key landmarks inside `if (N == 2)`
    m_lm0 = re.search(r"\bsym_lmhead_launch_gpu0\s*\(", n2_blk)
    m_st1 = re.search(r"\bsym_pp_window_stage1\s*\(", n2_blk)
    m_pre = re.search(r"\bsym_pp_preload_stage0_row0\s*\(", n2_blk)
    m_ev = re.search(r"\bcudaEventSynchronize\s*\(\s*ev_dr\s*\)", n2_blk)
    if not (m_lm0 and m_st1 and m_pre and m_ev):
        return [
            "R08_MISSING_LANDMARKS: expected `sym_lmhead_launch_gpu0`, `sym_pp_window_stage1`, "
            "`sym_pp_preload_stage0_row0`, and `cudaEventSynchronize(ev_dr)` inside `if (N == 2)`"
        ]

    # Wave M10-F: If `if (!want_wlen3_cur) { ... } else { ... }` splits default wlen=2 from opt-in wlen=3,
    # isolate the `else` block's own `keep_gpu0` vs its own `ev_dr` sync instead of comparing against wlen=2's `m_ev`!
    wlen3_else_span = None
    wlen3_branches = extract_all_if_else_branches(n2_blk, r"!\s*want_wlen3_cur\b")
    if wlen3_branches:
        _, else_blk, _, end_pos = wlen3_branches[0]
        if else_blk:
            wlen3_else_span = (end_pos - 1 - len(else_blk), end_pos)
            m_ev_else = re.search(r"\bcudaEventSynchronize\s*\(\s*ev_dr\s*\)", else_blk)
            for km_e in re.finditer(r"\bkeep_gpu0\s*\(\s*cur\s*,\s*kept_cur\s*\)\s*;", else_blk):
                if m_ev_else and km_e.start() >= m_ev_else.start():
                    v.append(
                        "R09_KEEP0_AFTER_EV_DR: `keep_gpu0(cur, kept_cur)` after `cudaEventSynchronize(ev_dr)` "
                        "loses overlap with GPU1 draft!"
                    )

    keep0_matches = [
        m for m in re.finditer(r"\bkeep_gpu0\s*\(\s*cur\s*,\s*kept_cur\s*\)\s*;", n2_blk)
        if not (wlen3_else_span and wlen3_else_span[0] <= m.start() < wlen3_else_span[1])
    ]
    if not keep0_matches:
        return ["R09_MISSING_KEEP0: no `keep_gpu0(cur, kept_cur);` call found in `if (N == 2)`"]

    early_k0 = [m for m in keep0_matches if m.start() < m_lm0.start()]
    mid_bad = [m for m in keep0_matches if m_lm0.start() <= m.start() < m_st1.start()]
    after_st1 = [m for m in keep0_matches if m_st1.start() < m.start() < m_ev.start()]
    after_ev = [m for m in keep0_matches if m.start() >= m_ev.start()]

    if mid_bad:
        v.append(
            "R09_KEEP0_IN_GPU1_CRITICAL_PATH: `keep_gpu0(cur, kept_cur)` found between `sym_lmhead_launch_gpu0` "
            "and `sym_pp_window_stage1` (still stalls GPU1 enqueue!)"
        )
    if after_ev:
        v.append(
            "R09_KEEP0_AFTER_EV_DR: `keep_gpu0(cur, kept_cur)` after `cudaEventSynchronize(ev_dr)` "
            "loses overlap with GPU1 draft!"
        )

    def _enclosing_if_conds(src: str, pos: int) -> List[str]:
        """Return list of enclosing `if (...)` conditions (outermost to innermost) around pos."""
        conds: List[str] = []
        for im in re.finditer(r"\bif\s*\(", src[:pos]):
            lp = im.end() - 1
            rp = find_matching_delim(src, lp, "(", ")")
            if rp < 0:
                continue
            j = rp + 1
            while j < len(src) and src[j] in " \t\r\n":
                j += 1
            if j < len(src) and src[j] == "{":
                eb = find_matching_delim(src, j, "{", "}")
                if j < pos < eb:
                    conds.append(src[lp + 1 : rp].strip())
            else:
                semi = src.find(";", j)
                if j <= pos <= semi:
                    conds.append(src[lp + 1 : rp].strip())
        return conds

    # --- R08: Early keep_gpu0 must be guarded by `b2_split_b > 0` (NOT unconditional!) ---
    if len(early_k0) != 1:
        v.append(
            f"R08_EARLY_KEEP0_COUNT: expected exactly 1 early `keep_gpu0(cur, kept_cur)` guarded by "
            f"`b2_split_b > 0` before `sym_lmhead_launch_gpu0`, found {len(early_k0)}"
        )
    else:
        e_conds = _enclosing_if_conds(n2_blk, early_k0[0].start())
        has_split_pos = any(
            re.search(r"\bb2_split_b\s*(?:>\s*0|!=\s*0)\b", c) for c in e_conds
        )
        if not has_split_pos:
            v.append(
                f"R08_EARLY_KEEP0_UNCONDITIONAL: early `keep_gpu0(cur, kept_cur)` is NOT guarded by `b2_split_b > 0` "
                f"(enclosing ifs: {e_conds})"
            )
        # Must NOT be gated on want_next_cur/has_dr alone (if b2_split_b > 0 && !want_next_cur, deferred branch must cover it!)
        early_gates_want = any(re.search(r"\bwant_next_cur\b|\bhas_dr\b", c) for c in e_conds)
    # --- R09: Deferred keep_gpu0 strictly after stage1(nxt), strictly BEFORE preload_row0 & ev_dr ---
    if len(after_st1) != 1:
        v.append(
            f"R09_DEFERRED_KEEP0_COUNT: expected exactly 1 deferred `keep_gpu0(cur, kept_cur)` between "
            f"`sym_pp_window_stage1` and `cudaEventSynchronize(ev_dr)`, found {len(after_st1)}"
        )
    else:
        d_m = after_st1[0]
        # CRITICAL ORDER CHECK: must precede `sym_pp_preload_stage0_row0` (which reads e0->pos_ and bound seq!)
        if d_m.start() > m_pre.start():
            v.append(
                "R09_KEEP0_AFTER_PRELOAD_STALE_POS: deferred `keep_gpu0(cur, kept_cur)` is placed AFTER "
                "`sym_pp_preload_stage0_row0(&e0, ...)` — preload will read stale `e0->pos_` / wrong seq!"
            )
        d_conds = _enclosing_if_conds(n2_blk, d_m.start())
        # Must be mutually exclusive with early keep0 (`b2_split_b <= 0` / `b2_split_b == 0` / `!b2_split_b` / `!keep0_done`)
        has_complementary_guard = any(
            re.search(r"\bb2_split_b\s*(?:==\s*0|<=\s*0)\b|!\s*b2_split_b\b|!\s*\w*keep\w*", c)
            for c in d_conds
        )
        if not has_complementary_guard:
            v.append(
                f"R09_DOUBLE_KEEP0_RISK: deferred `keep_gpu0(cur, kept_cur)` is not guarded as complement of early "
                f"keep0 (`b2_split_b == 0` / `!keep0_done`; enclosing ifs: {d_conds}) -> double keep0 when b2_split_b > 0!"
            )
        # Must NOT be hidden inside `want_next_cur` or `has_dr` or `drw2_ok` (would skip keep0 on final beat!)
        for bad_gate in (r"\bwant_next_cur\b", r"\bhas_dr\b", r"\bdrw2_ok\b", r"\btry_drw2\b"):
            if any(re.search(bad_gate, c) for c in d_conds):
                v.append(
                    f"R09_SKIP_KEEP0_ON_FINAL_BEAT: deferred `keep_gpu0(cur, kept_cur)` is gated by `{bad_gate}` "
                    f"(enclosing ifs: {d_conds}) — leaks GPU0 pos_/GDN state when !want_next_cur!"
                )
        # Cross-check: if early keep0 was gated by `want_next_cur`, deferred MUST use a tracking flag `!keep0_done`
        # rather than `b2_split_b == 0`, otherwise `(b2_split_b > 0, want_next_cur == false)` calls keep0 ZERO times!
        if len(early_k0) == 1 and early_gates_want:
            uses_flag = any(re.search(r"!\s*\w*keep\w*", c) for c in d_conds)
            if not uses_flag:
                v.append(
                    "R09_MISSING_KEEP0_SPLIT_LAST_BEAT: early `keep_gpu0` is gated on `want_next_cur` while "
                    "deferred `keep_gpu0` checks `b2_split_b == 0` -> `(b2_split_b > 0, !want_next_cur)` calls keep0 0 times!"
                )

    return v


# =============================================================================
# 4. Closed-Loop Meta-QA Golden Fixtures (2 Distinct Coding Styles, 0 FP)
# =============================================================================

GOLDEN_U4_STYLE_A = r"""
#if defined(__MUSA_BUILD__)
__device__ __forceinline__ void u3_swap_r4_step(int step, uint32_t* sx, uint32_t q1, uint32_t q2, uint32_t q3, int rem) {
    __syncthreads();
    const int tid = int(threadIdx.x);
    if (step == 0 && rem > 0) sx[tid] = q1;
    __syncthreads();
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* w_u4, const uint2* w_meta,
                                      const uint32_t* x_u32, const float* x_scales,
                                      float* y, int logical_n_out, int total_rows, float out_scale) {
    constexpr int kRowStride = (R == 2) ? 260 : 130;
    __shared__ uint32_t sx[R * kRowStride];
    __shared__ uint32_t sxs[R * 8];
    const int rem = min(R, total_rows - int(blockIdx.y) * R);
    uint32_t q1 = 0u, q2 = 0u, q3 = 0u;
    for (int step = 0; step < 4; ++step) {
        const int g = step >> 1;
        const int c = step & 1;
        if constexpr (R == 4) {
            if (step > 0) u3_swap_r4_step(step, sx, q1, q2, q3, rem);
        }
        if (c == 1) {
            if constexpr (R >= 2) if (1 < rem) {}
            if constexpr (R >= 4) if (3 < rem) {}
        }
    }
}

template <int R, bool INLINE_F32 = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* w_u4, const uint2* w_meta,
                                    const float* x_f32, const uint32_t* x_u32,
                                    const float* x_scales, float* bmax, int32_t* bidx,
                                    float* bsum, int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    constexpr int kRowStride = (R == 2) ? 260 : 130;
    __shared__ union {
        uint32_t sx[R * kRowStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[R * 8];
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
    } rw;
    const int rem = min(R, total_rows - int(blockIdx.y) * R);
    uint32_t q1 = 0u, q2 = 0u, q3 = 0u;
    for (int step = 0; step < 4; ++step) {
        if constexpr (R == 4) {
            if (step > 0) u3_swap_r4_step(step, u.sx, q1, q2, q3, rem);
        }
        if (1 < rem && 3 < rem) {}
    }
    __syncthreads();
    auto emit_row = [&](int ri) { (void)ri; };
    emit_row(0);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* w_u4, const uint2* w_meta,
                                          const uint32_t* x_u32, const float* x_scales,
                                          float* bmax, int32_t* bidx, float* bsum,
                                          int block_start, int num_blocks,
                                          int logical_n_out, int total_rows, float out_scale) {
    constexpr int kRowStride = (R == 2) ? 260 : 130;
    __shared__ union {
        uint32_t sx[R * kRowStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[R * 8];
    const int rem = min(R, total_rows - int(blockIdx.y) * R);
    uint32_t q1 = 0u, q2 = 0u, q3 = 0u;
    for (int step = 0; step < 4; ++step) {
        if constexpr (R == 4) {
            if (step > 0) u3_swap_r4_step(step, u.sx, q1, q2, q3, rem);
        }
        if (1 < rem && 3 < rem) {}
    }
    __syncthreads();
    auto emit_row = [&](int ri) { (void)ri; };
    emit_row(0);
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* w_u4, const float* w_scales,
                                                const uint32_t* w_sums, const float* x,
                                                float* y, int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;
    const uint4* w_base = w_u4 + size_t(blockIdx.x) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((tid >> 7) == (pass & 3)) {
            const int i = tid & 127;
            sm.sx[0 * 128 + i] = 0u;
            sm.sx[1 * 128 + i] = 0u;
            sm.sx[2 * 128 + i] = 0u;
            sm.sx[3 * 128 + i] = 0u;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        for (int kt = 0; kt < 2; ++kt) {
            const int ko = (half * 2 + kt) * 32 + k4;
            (void)wp[kt]; (void)sm.sx[0 * 128 + ko];
        }
    }
    __syncthreads();
    if (half == 1 && k4 == 0) sm.sp.sp0[l256 >> 2] = 0u;
    __syncthreads();
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel(const uint4* w_u4, const float* w_scales,
                                                   const uint32_t* w_sums, const float* att,
                                                   const float* qg, float* y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int head = tid >> 5;
    const int lane = tid & 31;
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct {
            unsigned int sp0[64];
            unsigned int sp1[64];
            unsigned int sp2[64];
            unsigned int sp3[64];
        } sp;
    } sm;
    auto sig = [](float v) -> float { return 1.0f / (1.0f + __expf(-v)); };
    (void)sig(0.0f);
    const uint4* w_base = w_u4 + size_t(blockIdx.x) * 32u * 256u + size_t(half * 2) * 256u + size_t(l256);
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((head >> 1) == pass) {
            const int hloc = head & 1;
            sm.sx[0 * 128 + hloc * 64 + lane] = 0u;
            sm.sx[1 * 128 + hloc * 64 + lane] = 0u;
            sm.sx[2 * 128 + hloc * 64 + lane] = 0u;
            sm.sx[3 * 128 + hloc * 64 + lane] = 0u;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 4) * 256u;
        for (int kt = 0; kt < 2; ++kt) {
            const int ko = (half * 2 + kt) * 32 + k4;
            (void)wp[kt]; (void)sm.sx[0 * 128 + ko];
        }
    }
    __syncthreads();
    if (half == 1 && k4 == 0) sm.sp.sp0[l256 >> 2] = 0u;
    __syncthreads();
}
#endif
"""

GOLDEN_U4_STYLE_B = r"""
#if defined(__MUSA_BUILD__)
template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_prequant_kernel(const uint4* w_u4, const uint2* w_meta,
                                      const uint32_t* x_u32, const float* x_scales,
                                      float* y, int logical_n_out, int total_rows, float out_scale) {
    constexpr int kRowStride = (R == 2) ? 260 : 128;
    __shared__ uint32_t sx[R * kRowStride];
    __shared__ uint32_t sxs[R * 8];
    const int rem = min(R, total_rows - int(blockIdx.y) * R);
    for (int step = 0; step < 4; ++step) {
        if constexpr (R == 4) {
            if (step + 1 < 4) {
                __syncthreads();
                sx[0] = 0u;
                __syncthreads();
            }
        }
        if (rem > 1 && rem > 3) {}
    }
}

template <int R, bool INLINE_F32 = false>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_argmax_kernel(const uint4* w_u4, const uint2* w_meta,
                                    const float* x_f32, const uint32_t* x_u32,
                                    const float* x_scales, float* bmax, int32_t* bidx,
                                    float* bsum, int num_blocks, int logical_n_out,
                                    int total_rows, float out_scale) {
    constexpr int kRowStride = (R == 2) ? 260 : 128;
    __shared__ union {
        uint32_t sx[R * kRowStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[R * 8];
    __shared__ union {
        float s_wmax[8];
        uint32_t s_wsum[8];
    } rw;
    __shared__ float s_xsc[R];
    const int rem = min(R, total_rows - int(blockIdx.y) * R);
    for (int step = 0; step < 4; ++step) {
        if constexpr (R == 4) {
            if (step > 0) {
                __syncthreads();
                u.sx[0] = 0u;
                __syncthreads();
            }
        }
        for (int ri = 0; ri < R; ++ri) { if (ri < rem) {} }
    }
    __syncthreads();
    auto emit_row = [&](int ri) { (void)s_xsc[ri]; };
    emit_row(0);
}

template <int R>
__global__ void __launch_bounds__(256, 4)
imma_u3_g256_dense_rN_argmax_range_kernel(const uint4* w_u4, const uint2* w_meta,
                                          const uint32_t* x_u32, const float* x_scales,
                                          float* bmax, int32_t* bidx, float* bsum,
                                          int block_start, int num_blocks,
                                          int logical_n_out, int total_rows, float out_scale) {
    constexpr int kRowStride = (R == 2) ? 260 : 128;
    __shared__ union {
        uint32_t sx[R * kRowStride];
        float sm[64];
    } u;
    __shared__ uint32_t sxs[R * 8];
    const int rem = min(R, total_rows - int(blockIdx.y) * R);
    for (int step = 0; step < 4; ++step) {
        if constexpr (R == 4) {
            if (step > 0) {
                __syncthreads();
                u.sx[0] = 0u;
                __syncthreads();
            }
        }
        if (1 < rem && 3 < rem) {}
    }
    __syncthreads();
    auto emit_row = [&](int ri) { (void)ri; };
    emit_row(0);
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_f32_4096_r4_kernel(const uint4* w_u4, const float* w_scales,
                                                const uint32_t* w_sums, const float* x,
                                                float* y, int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct { unsigned int sp0[64], sp1[64], sp2[64], sp3[64]; } sp;
    } sm;
    const uint4* w_base = w_u4 + size_t(blockIdx.x) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((tid >> 6) == pass) {
            const int i = tid & 63;
            sm.sx[0 * 64 + i] = 0u;
            sm.sx[256 + 0 * 64 + i] = 0u;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 2) * 256u;
        for (int kt = 0; kt < 2; ++kt) {
            const int ko = kt * 32 + k4;
            (void)wp[kt]; (void)sm.sx[half * 256 + 0 * 64 + ko];
        }
    }
    __syncthreads();
    if (half == 1 && k4 == 0) sm.sp.sp0[l256 >> 2] = 0u;
    __syncthreads();
}

__global__ void __launch_bounds__(512, 2)
imma_u4_c64_fw512_sk2_inline_mulsig_4096_r4_kernel(const uint4* w_u4, const float* w_scales,
                                                   const uint32_t* w_sums, const float* att,
                                                   const float* qg, float* y,
                                                   int logical_n_out, int rows, float out_scale) {
    const int tid = int(threadIdx.x);
    const int half = tid >> 8;
    const int l256 = tid & 255;
    const int k4 = l256 & 3;
    __shared__ union {
        uint32_t sx[512];
        float s_wmax[16];
        uint32_t s_wsum[16];
        struct { unsigned int sp0[64], sp1[64], sp2[64], sp3[64]; } sp;
    } sm;
    auto sig = [](float v) -> float { return 1.0f / (1.0f + __expf(-v)); };
    (void)sig(0.0f);
    const uint4* w_base = w_u4 + size_t(blockIdx.x) * 32u * 256u + size_t(half * 16) * 256u + size_t(l256);
    for (int pass = 0; pass < 8; ++pass) {
        if (pass > 0) __syncthreads();
        if ((tid >> 6) == pass) {
            const int i = tid & 63;
            sm.sx[0 * 64 + i] = 0u;
            sm.sx[256 + 0 * 64 + i] = 0u;
        }
        __syncthreads();
        const uint4* wp = w_base + size_t(pass * 2) * 256u;
        for (int kt = 0; kt < 2; ++kt) {
            const int ko = kt * 32 + k4;
            (void)wp[kt]; (void)sm.sx[half * 256 + 0 * 64 + ko];
        }
    }
    __syncthreads();
    if (half == 1 && k4 == 0) sm.sp.sp0[l256 >> 2] = 0u;
    __syncthreads();
}
#endif
"""

GOLDEN_SEAMS_STYLE_A = r"""
bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot, int split_blocks = 0) {
    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = false;
        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        const int total_s = 2 * e->hc_;
        auto run_d_proj = [&] {
            if (total_s <= e->rows_ && !(e->prompt_lent_ || e->work_lent_)) {
                e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
            } else {
                const int chunk = std::max(1, std::min({8, 31, e->rows_}));
                for (int s = 0; s < total_s; s += chunk) {
                    const int ms = std::min(chunk, total_s - s);
                    e->lin(e->d_proj_, e->gr_xn_ + size_t(s) * size_t(2 * e->n_embd_),
                           e->r_ + size_t(s) * e_row, ms);
                }
            }
        };
        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj();
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        e->block_rows(pos_keep, 1);

        struct PhaseBShiftGuard {
            Qwen4* e;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj;
            ~PhaseBShiftGuard() {
                e->at_ = saved_at;
                e->r_ = saved_r;
                e->xn_ = saved_xn;
                e->gr_inj_attn_ = saved_inj;
            }
        } phase_b_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};
        e->at_ += 2;
        e->r_ += dh;
        e->xn_ += e_row;
        e->gr_inj_attn_ += e->hc_;

        e->block_attend(pos_next, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->moe_card(L, il, 1, false, -1, 0, false);
        g_allow_defer_moe_combine = (!e->df2_ && !e->opt_.dump);
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();
        if (e->opt_.window > 2) {
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        bool lm_ok = false;
        if (split_blocks > 0) {
            lm_ok = gm::sym_lmhead_run_gpu1(*out_u4, e->xn_, 1, dr, e->output_.scale, d_dst, lds, 0, e->st_, split_blocks);
        }
        if (!lm_ok) {
            gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst, lds, 0, e->st_, e->output_.scale, dr);
        }
        (void)cudaMemcpyAsync(h_dst, d_dst, sizeof(*h_dst), cudaMemcpyDeviceToHost, st);
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session, SymSlotLayout* slots, const std::vector<int>& active_b) {
    if (N == 2) {
        bool keep0_done = false;
        if (b2_split_b > 0) {
            keep_gpu0(cur, kept_cur);
            keep0_done = true;
        }
        if (want_next_cur && b2_split_b > 0) {
            wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
        }
        if (try_drw2) {
            drw2_ok = sym_pp_draft_rows1_step0_fused_argmax(q4_1, 0, 0, d_dst, h_dst, 2, mb_cur, 0);
        }
        if (!drw2_ok) {
            keep_gpu1(cur, kept_cur);
            has_dr = want_next_cur ? launch_draft_slot(cur, 2, mb_cur, ev_dr) : false;
        }
        const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);
        if (!keep0_done) {
            keep_gpu0(cur, kept_cur);
            keep0_done = true;
        }
        flush_emitted_tokens(pending_emit);
        bool row0_preloaded = false;
        if (want_next_cur && has_dr) {
            row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
        }
        if (has_dr) {
            cudaSetDevice(1);
            (void)cudaEventSynchronize(ev_dr);
        }
    }
    return true;
}
"""

GOLDEN_SEAMS_STYLE_B = r"""
bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot, int split_blocks = 0) {
    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = false;
        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        const int total_s = e->hc_ * 2;
        e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        e->block_rows(pos_keep, 1);

        struct AtPtrGuard {
            long long*& ptr;
            long long* saved;
            ~AtPtrGuard() { ptr = saved; }
        } at_guard{e->at_, e->at_};
        struct PhaseBRow1Guard {
            float*& r_ref; float* r_saved;
            float*& xn_ref; float* xn_saved;
            float*& inj_ref; float* inj_saved;
            ~PhaseBRow1Guard() { r_ref = r_saved; xn_ref = xn_saved; inj_ref = inj_saved; }
        } pb_guard{e->r_, e->r_, e->xn_, e->xn_, e->gr_inj_attn_, e->gr_inj_attn_};
        e->at_ = at_guard.saved + 2;
        e->r_ = pb_guard.r_saved + e->hc_dim_;
        e->xn_ = pb_guard.xn_saved + e->n_embd_;
        e->gr_inj_attn_ = pb_guard.inj_saved + size_t(e->hc_);

        e->block_attend(pos_next, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->moe_card(L, il, 1, false, -1, 0, false);
        g_allow_defer_moe_combine = (!e->df2_ && !e->opt_.dump);
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();
        if (e->opt_.window > 2) {
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst, lds, 0, e->st_, e->output_.scale, dr);
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session, SymSlotLayout* slots, const std::vector<int>& active_b) {
    if (N == 2) {
        if (b2_split_b > 0) {
            keep_gpu0(cur, kept_cur);
        }
        if (want_next_cur && b2_split_b > 0) {
            wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
        }
        const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);
        flush_emitted_tokens(pending_emit);
        if (b2_split_b == 0) {
            keep_gpu0(cur, kept_cur);
        }
        bool row0_preloaded = false;
        if (want_next_cur && has_dr) {
            row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
        }
        if (has_dr) {
            (void)cudaEventSynchronize(ev_dr);
        }
    }
    return true;
}
"""


GOLDEN_SEAMS_STYLE_C = r"""
bool sym_pp_draft_rows1_step0_fused_argmax(Qwen4* e, int32_t tok_keep, int32_t tok_next,
                                           Likeliest* d_dst, Likeliest* h_dst,
                                           int dst_slot, int host_slot, int split_blocks = 0) {
    sym_pp_exec_graph(e, wkey, /*allow_graph=*/true, [&] {
        DeferMoeCombineGuard dmcg{};
        flush_pending_moe_combine();
        g_allow_defer_moe_combine = false;
        Layer& L = e->layers_[size_t(il)];
        auto& B = e->blocks_[size_t(il)];
        auto run_d_proj = [&](int total_s) {
            e->lin(e->d_proj_, e->gr_xn_, e->r_, total_s);
        };
        struct PhaseBShiftGuard {
            Qwen4* q4;
            long long* saved_at;
            float* saved_r;
            float* saved_xn;
            float* saved_inj_attn;
            ~PhaseBShiftGuard() {
                q4->at_ = saved_at;
                q4->r_ = saved_r;
                q4->xn_ = saved_xn;
                q4->gr_inj_attn_ = saved_inj_attn;
            }
        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};

        q4_mtp_eh_concat(e->cur_, e->hn_ + dh,
                         static_cast<const float*>(e->d_enorm_.p),
                         static_cast<const float*>(e->d_hnorm_.p),
                         e->gr_xn_, e->n_embd_, e->hc_, 2, e->rms_eps_, e->st_);
        run_d_proj(2 * e->hc_);
        e->gr_read(B.hc_attn, e->r_, e->xn_, e->xq_, e->gr_inj_attn_, 2);
        e->block_rows(pos_keep, 1);

        e->at_ = pb_guard.saved_at + 2;
        e->r_ = pb_guard.saved_r + dh;
        e->xn_ = pb_guard.saved_xn + e_row;
        e->gr_inj_attn_ = pb_guard.saved_inj_attn + e->hc_;

        e->block_attend(pos_next, 1);
        e->gr_read_after_write(B.hc_ffn, e->r_, e->ao_, e->gr_inj_attn_, e->xn_, e->xq_, e->gr_inj_ffn_, 1);
        e->moe_router(L, 1);
        e->moe_shared(L, il, 1);
        e->moe_card(L, il, 1, false, -1, 0, false);
        const bool defer_head = (!e->df2_ && !e->opt_.dump && e->opt_.window <= 2);
        g_allow_defer_moe_combine = defer_head;
        e->layer_tail(L, il, 1);
        g_allow_defer_moe_combine = false;
        if (e->opt_.window > 2) {
            flush_pending_moe_combine();
            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);
        flush_pending_moe_combine();
        gm::imma_u3_lmhead_argmax(*out_u4, e->xn_, 1, d_dst, lds, 0, e->st_, e->output_.scale, dr);
    });
    return true;
}

bool musa_sym_pp_bgen_mtp_tiktok(Engine& e0, void* session, SymSlotLayout* slots, const std::vector<int>& active_b) {
    if (N == 2) {
        // Warmup/init N==2 block before steady-state beat loop (must NOT confuse R08/R09 auditor!)
        init_b2_buffers();
    }
    for (int beat = 0; beat < max_beats; ++beat) {
        if (N == 2) {
            bool keep0_done = false;
            if (b2_split_b > 0) {
                keep_gpu0(cur, kept_cur);
                keep0_done = true;
            }
            if (want_next_cur && b2_split_b > 0) {
                wait_guard.armed = gm::sym_lmhead_launch_gpu0(1, dr, e1->output_.scale, st0, b2_split_b);
            }
            const bool st1_nxt_ok = sym_pp_window_stage1(e1, S[nxt].toks, S[nxt].wlen, true, mb_nxt, 0, nullptr, 0);
            if (!keep0_done) {
                keep_gpu0(cur, kept_cur);
                keep0_done = true;
            }
            flush_emitted_tokens(pending_emit);
            if (want_next_cur && has_dr) {
                row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);
            }
            if (has_dr) {
                (void)cudaEventSynchronize(ev_dr);
            }
        }
    }
    return true;
}
"""


# =============================================================================
# 5. Unittest Suite (CCT Oracles + Closed-Loop Meta-QA + Live Repo Audit)
# =============================================================================

class TestWaveM10A4U3R4Wo4Drw2(unittest.TestCase):

    # ---- Oracle 1: U3_g256 R=4 4-Pass CCT (0-ULP + Adversarial Witnesses) ----
    def test_01_oracle_u3_r4_4pass_cct_and_witnesses(self) -> None:
        rng = random.Random(10041)
        # Compact CCT table: (label, rem, logical_n_out, glob_b64, zero_row_idx, layout_mode)
        cct_rows = [
            ("R1_rem1_tail_col", 1, 17, 0, None, "4pass_130"),
            ("R1_rem2_range_off", 2, 131072, 1024, None, "4pass_130"),
            ("R1_rem3_zero_row1", 3, 248320, 3879, 1, "4pass_130"),
            ("R1_rem4_full_130", 4, 248320, 0, 3, "4pass_130"),
            ("R1_rem1_unpad128", 1, 64, 5, None, "4pass_128"),
            ("R1_rem2_unpad128", 2, 61, 0, 0, "4pass_128"),
            ("R1_rem3_unpad128", 3, 192, 2, None, "4pass_128"),
            ("R1_rem4_full_128", 4, 248320, 3879, 2, "4pass_128"),
        ]
        # Shared deterministic weights & metas per test
        w_u4_tiles = [
            [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(256)]
            for _ in range(12)
        ]
        w_meta_g0 = [(f16_round(rng.uniform(0.002, 0.05)), rng.randint(0, 7 * 256)) for _ in range(256)]
        w_meta_g1 = [(f16_round(rng.uniform(0.002, 0.05)), rng.randint(0, 7 * 256)) for _ in range(256)]

        for label, rem, logical_n_out, glob_b64, zero_ri, mode in cct_rows:
            x_rows: List[List[int]] = []
            x_sc: List[float] = []
            for ri in range(rem):
                if ri == zero_ri:
                    x_rows.append([0x80808080] * 512)
                    x_sc.append(0.0)
                else:
                    x_rows.append([rng.getrandbits(32) for _ in range(512)])
                    x_sc.append(f32(rng.uniform(0.01, 0.25)))

            ref_y, ref_am = sim_u3_r4_block(
                x_rows, x_sc, w_u4_tiles, w_meta_g0, w_meta_g1,
                rem, logical_n_out, glob_b64, 0.875, "ref_520"
            )
            got_y, got_am = sim_u3_r4_block(
                x_rows, x_sc, w_u4_tiles, w_meta_g0, w_meta_g1,
                rem, logical_n_out, glob_b64, 0.875, mode
            )
            self.assertEqual(got_y, ref_y, f"[{label}] 0-ULP mismatch on y output")
            self.assertEqual(got_am, ref_am, f"[{label}] 0-ULP mismatch on argmax/softmax signature")

        # Adversarial falsifying witnesses (same rem=4 input)
        x4 = [[rng.getrandbits(32) for _ in range(512)] for _ in range(4)]
        sc4 = [f32(0.05), f32(0.11), f32(0.07), f32(0.19)]
        ref_y, _ = sim_u3_r4_block(x4, sc4, w_u4_tiles, w_meta_g0, w_meta_g1, 4, 64, 0, 1.0, "ref_520")
        # W1a: stride 520 against 520-word sx buffer triggers OOB immediately
        with self.assertRaises(IndexError):
            sim_u3_r4_block(x4, sc4, w_u4_tiles, w_meta_g0, w_meta_g1, 4, 64, 0, 1.0, "bad_stride520_oob")
        # W1b: omitting quarter swap diverges from ref
        bad_noswap, _ = sim_u3_r4_block(x4, sc4, w_u4_tiles, w_meta_g0, w_meta_g1, 4, 64, 0, 1.0, "bad_no_swap")
        self.assertNotEqual(bad_noswap, ref_y, "W1b witness must diverge when quarter swap is omitted")
        # W1c: wrong sxs index (using k4 instead of g*4+k4 on g=1) diverges from ref
        bad_sxs, _ = sim_u3_r4_block(x4, sc4, w_u4_tiles, w_meta_g0, w_meta_g1, 4, 64, 0, 1.0, "bad_wrong_sxs")
        self.assertNotEqual(bad_sxs, ref_y, "W1c witness must diverge when sxs drops g*4 offset")

    # ---- Oracle 2: inline_{f32,mulsig}_4096_r4 8-Pass sx[512] CCT ----
    def test_02_oracle_wo4_8pass_512_cct_and_witnesses(self) -> None:
        rng = random.Random(10042)
        w_u4_tiles = [
            [tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(256)]
            for _ in range(32)
        ]
        w_sc = [f32(rng.uniform(0.005, 0.08)) for _ in range(64)]
        w_su = [rng.randint(0, 15 * 4096) for _ in range(64)]

        cct_rows = [
            ("W4_f32_r1_128", 1, 64, None, "8pass_128_interleaved"),
            ("W4_f32_r2_tail_128", 2, 37, 0, "8pass_128_interleaved"),
            ("W4_f32_r3_128", 3, 64, 2, "8pass_128_interleaved"),
            ("W4_f32_r4_128", 4, 64, None, "8pass_128_interleaved"),
            ("W4_f32_r4_splithalf64", 4, 59, 1, "8pass_64_splithalf"),
            ("W4_mulsig_r1_128", 1, 64, None, "8pass_mulsig_128"),
            ("W4_mulsig_r3_128", 3, 45, 2, "8pass_mulsig_128"),
            ("W4_mulsig_r4_128", 4, 64, None, "8pass_mulsig_128"),
        ]
        for label, rows, logical_n_out, zero_ri, layout in cct_rows:
            x_rows: List[List[int]] = []
            x_sc: List[float] = []
            x_su: List[int] = []
            for r in range(rows):
                if r == zero_ri:
                    words = [0x80808080] * 1024
                    x_sc.append(0.0)
                    x_su.append(4096 * 128)
                else:
                    words = [rng.getrandbits(32) for _ in range(1024)]
                    x_sc.append(f32(rng.uniform(0.01, 0.2)))
                    x_su.append(sum(((w >> sh) & 0xFF) for w in words for sh in (0, 8, 16, 24)))
                x_rows.append(words)

            ref_bits = sim_wo4_4096_r4(
                x_rows, x_sc, x_su, w_u4_tiles, w_sc, w_su, rows, logical_n_out, 1.0, "ref_4pass_1024"
            )
            got_bits = sim_wo4_4096_r4(
                x_rows, x_sc, x_su, w_u4_tiles, w_sc, w_su, rows, logical_n_out, 1.0, layout
            )
            self.assertEqual(got_bits, ref_bits, f"[{label}] 0-ULP mismatch vs 4-pass sx[1024]")

        # Adversarial falsifying witnesses
        x4 = [[rng.getrandbits(32) for _ in range(1024)] for _ in range(4)]
        sc4 = [f32(0.04)] * 4
        su4 = [sum(((w >> sh) & 0xFF) for w in row for sh in (0, 8, 16, 24)) for row in x4]
        ref4 = sim_wo4_4096_r4(x4, sc4, su4, w_u4_tiles, w_sc, w_su, 4, 64, 1.0, "ref_4pass_1024")
        # W2a: forgetting half*4 -> half*2 overflows tile/sx
        with self.assertRaises(IndexError):
            sim_wo4_4096_r4(x4, sc4, su4, w_u4_tiles, w_sc, w_su, 4, 64, 1.0, "bad_half4_stride")
        # W2b: leaving pass < 4 misses half of K=4096
        bad_p4 = sim_wo4_4096_r4(x4, sc4, su4, w_u4_tiles, w_sc, w_su, 4, 64, 1.0, "bad_pass4_trunc")
        self.assertNotEqual(bad_p4, ref4, "W2b witness must diverge when pass loop stops at 4")
        # W2c: leaving row stride 256 overflows sx[512]
        with self.assertRaises(IndexError):
            sim_wo4_4096_r4(x4, sc4, su4, w_u4_tiles, w_sc, w_su, 4, 64, 1.0, "bad_stride256_oob")

    # ---- Oracle 3: DRW2 Merged m=2 Prefix + Phase B RAII + Defer Combine CCT ----
    def test_03_oracle_drw2_state_machine_cct_and_witnesses(self) -> None:
        # CCT rows: (label, opt_window, df2, phaseB_throws, head_consumes, expected_fused)
        cct_rows = [
            ("DRW2_w2_normal_fused", 2, False, False, True, True),
            ("DRW2_w3_normal_fused", 3, False, False, True, True),
            ("DRW2_w3_head_fallback_flush", 3, False, False, False, False),
            ("DRW2_w2_df2_no_defer", 2, True, False, True, False),
            ("DRW2_w3_df2_no_defer", 3, True, False, True, False),
            ("DRW2_w2_phaseB_throw_cleanup", 2, False, True, True, False),
            ("DRW2_w3_phaseB_throw_cleanup", 3, False, True, True, False),
            ("DRW2_w3_df2_throw_cleanup", 3, True, True, True, False),
        ]
        for label, win, df2, throws, consumes, exp_fused in cct_rows:
            out = sim_drw2_contract(win, df2, throws, consumes)
            self.assertEqual(out.eh_calls, (2,), f"[{label}]")
            self.assertEqual(out.d_proj_calls, (8,), f"[{label}]")
            self.assertEqual(out.hc_attn_calls, (2,), f"[{label}]")
            self.assertEqual(out.phaseA_row, 0, f"[{label}]")
            self.assertEqual((out.phaseB_at_off, out.phaseB_r_off, out.phaseB_xn_off, out.phaseB_inj_off), (2, 1, 1, 1), f"[{label}]")
            self.assertEqual(out.deferred_fused_into_head, exp_fused, f"[{label}]")
            self.assertTrue(out.window3_copied_fresh_r, f"[{label}]")
            self.assertTrue(out.lmhead_xn_matches_head, f"[{label}]")
            self.assertTrue(out.all_ptrs_restored, f"[{label}]")
            self.assertTrue(out.allow_defer_reset, f"[{label}]")

        # 5 distinct adversarial witnesses
        w3a = sim_drw2_contract(2, False, False, True, bug_miss_gr_inj_shift=True)
        self.assertEqual(w3a.phaseB_inj_off, 0, "W3a: shift_rows trap leaves gr_inj_attn_ at row 0")
        w3b = sim_drw2_contract(2, False, False, True, bug_early_flush=True)
        self.assertFalse(w3b.deferred_fused_into_head, "W3b: early flush cancels fusion")
        w3c = sim_drw2_contract(3, False, False, True, bug_copy_r_before_head=True)
        self.assertFalse(w3c.window3_copied_fresh_r, "W3c: window>2 copy before d_hc_head_ copies stale r_")
        w3d = sim_drw2_contract(2, False, False, True, bug_early_raii_end=True)
        self.assertFalse(w3d.lmhead_xn_matches_head, "W3d: premature RAII end mismatches lm_head xn_")
        w3e = sim_drw2_contract(2, False, True, True, bug_manual_restore_no_raii=True)
        self.assertFalse(w3e.all_ptrs_restored, "W3e: manual restore without RAII leaks pointers on throw")

    # ---- Oracle 4: B=2 Tik-Tok keep_gpu0 Defer CCT ----
    def test_04_oracle_b2_keep0_defer_cct_and_witnesses(self) -> None:
        # CCT rows covering error-prone interactions:
        # (label, b2_split_b, want_next_cur, has_dr, drw2_ok, kept_cur)
        cct_rows = [
            ("K0_nosplit_steady_drw2_k2", 0, True, True, True, 2),
            ("K0_nosplit_steady_miss_k1", 0, True, True, False, 1),
            ("K0_nosplit_final_beat_k2", 0, False, False, False, 2),
            ("K0_nosplit_final_beat_k1", 0, False, False, False, 1),
            ("K0_nosplit_dr_fail_k2", 0, True, False, False, 2),
            ("K0_split_steady_drw2_k2", 1024, True, True, True, 2),
            ("K0_split_steady_miss_k1", 1024, True, True, False, 1),
            ("K0_split_final_beat_k2", 1024, False, False, False, 2),
            ("K0_split_final_beat_k1", 1024, False, False, False, 1),
            ("K0_split_dr_fail_k1", 1024, True, False, False, 1),
        ]
        for label, sp, wnc, hdr, drw2, kept in cct_rows:
            out = sim_b2_tiktok_keep0(sp, wnc, hdr, drw2, kept)
            self.assertEqual(
                (out.keep0_count, out.gpu1_enqueued_before_keep0, out.preload_saw_updated_pos,
                 out.keep0_before_ev_dr_sync, out.e0_pos_eq_e1_pos),
                (1, True, True, True, True),
                f"[{label}] violated B2 keep0 contract: {out}",
            )

        # 4 distinct adversarial witnesses
        w4a = sim_b2_tiktok_keep0(1024, True, True, True, 2, bug_double_keep0=True)
        self.assertEqual(w4a.keep0_count, 2, "W4a: double keep0 when b2_split_b > 0")
        self.assertFalse(w4a.e0_pos_eq_e1_pos)
        w4b = sim_b2_tiktok_keep0(0, False, False, False, 2, bug_inside_want_next=True)
        self.assertEqual(w4b.keep0_count, 0, "W4b: skipped keep0 on final beat")
        self.assertFalse(w4b.e0_pos_eq_e1_pos)
        w4c = sim_b2_tiktok_keep0(0, True, True, True, 2, bug_after_preload=True)
        self.assertFalse(w4c.preload_saw_updated_pos, "W4c: preload read stale pos_ before keep0")
        w4d = sim_b2_tiktok_keep0(0, True, True, True, 2, bug_after_ev_dr=True)
        self.assertFalse(w4d.keep0_before_ev_dr_sync, "W4d: keep0 after ev_dr loses overlap")

    # ---- Meta-QA: 3 Golden Styles (0 False Positives) ----
    def test_05_meta_qa_goldens_zero_false_positives(self) -> None:
        for name, u4_g, seams_g in (
            ("GOLDEN_STYLE_A", GOLDEN_U4_STYLE_A, GOLDEN_SEAMS_STYLE_A),
            ("GOLDEN_STYLE_B", GOLDEN_U4_STYLE_B, GOLDEN_SEAMS_STYLE_B),
            ("GOLDEN_STYLE_C", GOLDEN_U4_STYLE_A, GOLDEN_SEAMS_STYLE_C),
        ):
            self.assertEqual(audit_r1_r2_u3_g256_r4(u4_g), [], f"{name} false positive in R1/R2")
            self.assertEqual(audit_r3_r4_wo4_4096_r4(u4_g), [], f"{name} false positive in R3/R4")
            self.assertEqual(audit_r5_r6_r7_drw2_merge(seams_g), [], f"{name} false positive in R5/R6/R7")
            self.assertEqual(audit_r8_r9_b2_keep0_defer(seams_g), [], f"{name} false positive in R8/R9")

    # ---- Meta-QA: 35 Targeted Single-Point Adversarial Mutants (100% Kill) ----
    def test_06_meta_qa_35_mutants_100pct_kill(self) -> None:
        def rep_once(src: str, old: str, new: str) -> str:
            self.assertIn(old, src, f"mutant anchor not found: {old!r}")
            return src.replace(old, new, 1)

        def rep_all(src: str, old: str, new: str) -> str:
            self.assertIn(old, src, f"mutant anchor not found: {old!r}")
            return src.replace(old, new)

        u4_mutants: List[Tuple[str, Callable[[str], List[str]], str, str]] = [
            # R01/R02 (11 mutants)
            ("M01_u3_preq_stride520", audit_r1_r2_u3_g256_r4, "R01_U3_R4_SMEM_3KB",
             rep_once(GOLDEN_U4_STYLE_A, "constexpr int kRowStride = (R == 2) ? 260 : 130;",
                      "constexpr int kRowStride = (R == 2) ? 260 : 520;")),
            ("M02_u3_argmax_extra_swmax", audit_r1_r2_u3_g256_r4, "R01_U3_ARGMAX_EXTRA_SWMAX",
             rep_once(GOLDEN_U4_STYLE_A, "    } rw;", "    } rw;\n    __shared__ float s_wmax[R * 8];")),
            ("M03_u3_local_stack_arr", audit_r1_r2_u3_g256_r4, "R01_LMEM_STACK_ARRAY",
             rep_once(GOLDEN_U4_STYLE_A, "uint32_t q1 = 0u, q2 = 0u, q3 = 0u;",
                      "uint32_t q[4]; uint32_t q1 = 0u, q2 = 0u, q3 = 0u;")),
            ("M04_u3_atomic", audit_r1_r2_u3_g256_r4, "R01_ATOMIC_FORBIDDEN",
             rep_once(GOLDEN_U4_STYLE_A, "const int c = step & 1;",
                      "const int c = step & 1; atomicAdd((uint32_t*)0, 1u);")),
            ("M05_u3_outer_weight_reload", audit_r1_r2_u3_g256_r4, "R01_U3_WEIGHT_RELOAD_FORBIDDEN",
             rep_once(GOLDEN_U4_STYLE_A, "    for (int step = 0; step < 4; ++step) {\n        const int g = step >> 1;",
                      "    for (int rp = 0; rp < 2; ++rp) { for (int step = 0; step < 4; ++step) {\n        const int g = step >> 1;")
             .replace("            if constexpr (R >= 4) if (3 < rem) {}\n        }\n    }",
                      "            if constexpr (R >= 4) if (3 < rem) {}\n        }\n    } }", 1)),
            ("M06_u3_drop_swap_sync", audit_r1_r2_u3_g256_r4, "R02_U3_R4_MISSING_SWAP_BARRIERS",
             rep_once(GOLDEN_U4_STYLE_A, "if (step > 0) u3_swap_r4_step(step, sx, q1, q2, q3, rem);",
                      "if (step > 0) sx[0] = q1;")),
            ("M07_u3_divergent_sync_in_swap", audit_r1_r2_u3_g256_r4, "R02_U3_DIVERGENT_BARRIER",
             rep_once(GOLDEN_U4_STYLE_A, "if (step == 0 && rem > 0) sx[tid] = q1;\n    __syncthreads();",
                      "if (tid < 128) { sx[tid] = q1; __syncthreads(); }")),
            ("M08_u3_drop_rem_guard", audit_r1_r2_u3_g256_r4, "R02_U3_TAIL_REM_GUARD",
             rep_once(GOLDEN_U4_STYLE_A, "if (1 < rem && 3 < rem) {}", "if (true) {}")),
            ("M09_u3_drop_union_war_argmax", audit_r1_r2_u3_g256_r4, "R02_U3_UNION_WAR_BARRIER",
             rep_once(GOLDEN_U4_STYLE_A, "    __syncthreads();\n    auto emit_row", "    auto emit_row")),
            ("M10_u3_outside_musa", audit_r1_r2_u3_g256_r4, "R01_MUSA_GUARD",
             rep_once(GOLDEN_U4_STYLE_A, "#if defined(__MUSA_BUILD__)", "#if 1")),
            ("M11_u3_range_missing_r4_swap", audit_r1_r2_u3_g256_r4, "R02_U3_R4_NO_STEP_SWAP",
             GOLDEN_U4_STYLE_A[::-1].replace(
                 "if constexpr (R == 4) {\n            if (step > 0) u3_swap_r4_step(step, u.sx, q1, q2, q3, rem);\n        }"[::-1],
                 "if constexpr (R == 2) { __syncthreads(); __syncthreads(); }"[::-1], 1)[::-1]),
            # R03/R04 (9 mutants)
            ("M12_wo4_f32_sx_1024", audit_r3_r4_wo4_4096_r4, "R03_WO4_SX_STILL_1024",
             rep_once(GOLDEN_U4_STYLE_A, "uint32_t sx[512];", "uint32_t sx[1024];")),
            ("M13_wo4_mulsig_bare_expf", audit_r3_r4_wo4_4096_r4, "R03_WO4_MULSIG_EXPF",
             rep_once(GOLDEN_U4_STYLE_A, "__expf(-v)", "expf(-v)")),
            ("M14_wo4_pass_4_trunc", audit_r3_r4_wo4_4096_r4, "R04_WO4_8PASS_LOOP",
             rep_once(GOLDEN_U4_STYLE_A, "for (int pass = 0; pass < 8; ++pass)",
                      "for (int pass = 0; pass < 4; ++pass)")),
            ("M15_wo4_kt_still_4", audit_r3_r4_wo4_4096_r4, "R04_WO4_KT_STILL_4",
             rep_once(GOLDEN_U4_STYLE_A, "for (int kt = 0; kt < 2; ++kt)",
                      "for (int kt = 0; kt < 4; ++kt)")),
            ("M16_wo4_stride_256_oob", audit_r3_r4_wo4_4096_r4, "R04_WO4_STRIDE_256_OOB",
             rep_once(GOLDEN_U4_STYLE_A, "sm.sx[1 * 128 + i] = 0u;", "sm.sx[1 * 256 + i] = 0u;")),
            ("M17_wo4_weight_pass8_oob", audit_r3_r4_wo4_4096_r4, "R04_WO4_WEIGHT_PASS8_OOB",
             rep_once(GOLDEN_U4_STYLE_A, "size_t(pass * 4) * 256u", "size_t(pass * 8) * 256u")),
            ("M18_wo4_half4_mismatch", audit_r3_r4_wo4_4096_r4, "R04_WO4_HALF4_MISMATCH",
             rep_once(GOLDEN_U4_STYLE_A, "size_t(half * 2) * 256u", "size_t(half * 4) * 256u")),
            ("M19_wo4_drop_interpass_war", audit_r3_r4_wo4_4096_r4, "R04_WO4_PASS_BARRIERS",
             rep_once(GOLDEN_U4_STYLE_A, "if (pass > 0) __syncthreads();", "")),
            ("M20_wo4_divergent_sync", audit_r3_r4_wo4_4096_r4, "R04_WO4_DIVERGENT_BARRIER",
             rep_once(GOLDEN_U4_STYLE_A, "if ((tid >> 7) == (pass & 3)) {\n            const int i = tid & 127;",
                      "if ((tid >> 7) == (pass & 3)) {\n            __syncthreads(); const int i = tid & 127;")),
        ]

        for mname, auditor, exp_tag, msrc in u4_mutants:
            errs = auditor(msrc)
            self.assertTrue(
                any(exp_tag in e for e in errs),
                f"Meta-QA FAILED to kill {mname} with tag `{exp_tag}`; got: {errs}",
            )

        seams_mutants: List[Tuple[str, Callable[[str], List[str]], str, str]] = [
            # R05/R06/R07 (8 mutants)
            ("M21_drw2_eh_m1", audit_r5_r6_r7_drw2_merge, "R05_DRW2_EH_CONCAT_M2",
             rep_once(GOLDEN_SEAMS_STYLE_A, "e->hc_, 2, e->rms_eps_", "e->hc_, 1, e->rms_eps_")),
            ("M22_drw2_dproj_1hc", audit_r5_r6_r7_drw2_merge, "R05_DRW2_DPROJ_2HC",
             rep_once(GOLDEN_SEAMS_STYLE_A, "const int total_s = 2 * e->hc_;", "const int total_s = e->hc_;")),
            ("M23_drw2_hc_attn_n1", audit_r5_r6_r7_drw2_merge, "R05_DRW2_HC_ATTN_N2",
             rep_once(GOLDEN_SEAMS_STYLE_A, "e->gr_inj_attn_, 2);", "e->gr_inj_attn_, 1);")),
            ("M24_drw2_miss_gr_inj_shift", audit_r5_r6_r7_drw2_merge, "R06_DRW2_MISSING_SHIFT(gr_inj_attn_)",
             rep_once(GOLDEN_SEAMS_STYLE_A, "e->gr_inj_attn_ += e->hc_;", "")),
            ("M25_drw2_miss_raii_restore_inj", audit_r5_r6_r7_drw2_merge, "R06_DRW2_MISSING_RAII_RESTORE(gr_inj_attn_)",
             rep_once(GOLDEN_SEAMS_STYLE_A, "e->gr_inj_attn_ = saved_inj;", "")),
            ("M26_drw2_early_raii_scope_end", audit_r5_r6_r7_drw2_merge, "R06_DRW2_RAII_SCOPE_SPLITS_HEAD_LMHEAD",
             rep_once(GOLDEN_SEAMS_STYLE_A, "struct PhaseBShiftGuard {", "{ struct PhaseBShiftGuard {")
             .replace("bool lm_ok = false;", "} bool lm_ok = false;", 1)),
            ("M27_drw2_early_flush_kills_fusion", audit_r5_r6_r7_drw2_merge, "R07_DRW2_EARLY_FLUSH_KILLS_FUSION",
             rep_once(GOLDEN_SEAMS_STYLE_A, "g_allow_defer_moe_combine = false;\n        e->gr_read(e->d_hc_head_",
                      "g_allow_defer_moe_combine = false;\n        flush_pending_moe_combine();\n        e->gr_read(e->d_hc_head_")),
            ("M28_drw2_window3_before_head", audit_r5_r6_r7_drw2_merge, "R07_DRW2_STALE_WINDOW3_COPY",
             rep_once(GOLDEN_SEAMS_STYLE_A, "        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);\n        flush_pending_moe_combine();\n        if (e->opt_.window > 2) {\n            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);\n        }",
                      "        if (e->opt_.window > 2) {\n            (void)cudaMemcpyAsync(e->hn_ + dh, e->r_, size_t(e->hc_dim_) * sizeof(float), cudaMemcpyDeviceToDevice, st);\n        }\n        e->gr_read(e->d_hc_head_, e->r_, e->xn_, e->xq_, nullptr, 1);\n        flush_pending_moe_combine();")),
            # R08/R09 (4 mutants)
            ("M29_keep0_early_unconditional", audit_r8_r9_b2_keep0_defer, "R08_EARLY_KEEP0_UNCONDITIONAL",
             rep_once(GOLDEN_SEAMS_STYLE_A, "if (b2_split_b > 0) {\n            keep_gpu0(cur, kept_cur);\n            keep0_done = true;\n        }",
                      "keep_gpu0(cur, kept_cur); keep0_done = true;")),
            ("M30_keep0_double_when_split", audit_r8_r9_b2_keep0_defer, "R09_DOUBLE_KEEP0_RISK",
             rep_once(GOLDEN_SEAMS_STYLE_A, "if (!keep0_done) {\n            keep_gpu0(cur, kept_cur);\n            keep0_done = true;\n        }",
                      "keep_gpu0(cur, kept_cur);")),
            ("M31_keep0_after_preload_stale_pos", audit_r8_r9_b2_keep0_defer, "R09_KEEP0_AFTER_PRELOAD_STALE_POS",
             rep_once(GOLDEN_SEAMS_STYLE_A,
                      "        if (!keep0_done) {\n            keep_gpu0(cur, kept_cur);\n            keep0_done = true;\n        }\n        flush_emitted_tokens(pending_emit);\n        bool row0_preloaded = false;\n        if (want_next_cur && has_dr) {\n            row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);\n        }",
                      "        flush_emitted_tokens(pending_emit);\n        bool row0_preloaded = false;\n        if (want_next_cur && has_dr) {\n            row0_preloaded = sym_pp_preload_stage0_row0(&e0, sl_cur.next, mb_cur);\n        }\n        if (!keep0_done) {\n            keep_gpu0(cur, kept_cur);\n            keep0_done = true;\n        }")),
            ("M32_keep0_hidden_in_want_next_cur", audit_r8_r9_b2_keep0_defer, "R09_SKIP_KEEP0_ON_FINAL_BEAT",
             rep_once(GOLDEN_SEAMS_STYLE_A,
                      "        if (!keep0_done) {\n            keep_gpu0(cur, kept_cur);\n            keep0_done = true;\n        }",
                      "        if (want_next_cur) { if (!keep0_done) { keep_gpu0(cur, kept_cur); keep0_done = true; } }")),
            # Style C edge-case mutants (R06/R07)
            ("M33_drw2_w3_copy_no_flush_uncond_defer", audit_r5_r6_r7_drw2_merge, "R07_DRW2_STALE_WINDOW3_COPY",
             rep_once(
                 rep_once(GOLDEN_SEAMS_STYLE_C,
                          "const bool defer_head = (!e->df2_ && !e->opt_.dump && e->opt_.window <= 2);",
                          "const bool defer_head = (!e->df2_ && !e->opt_.dump);"),
                 "        if (e->opt_.window > 2) {\n            flush_pending_moe_combine();\n",
                 "        if (e->opt_.window > 2) {\n")),
            ("M34_drw2_defer_var_hardcoded_false", audit_r5_r6_r7_drw2_merge, "R07_DRW2_ENABLE_DEFER_BEFORE_TAIL",
             rep_once(GOLDEN_SEAMS_STYLE_C,
                      "const bool defer_head = (!e->df2_ && !e->opt_.dump && e->opt_.window <= 2);",
                      "const bool defer_head = false;")),
            ("M35_drw2_pre_brows_raii_closes_early", audit_r5_r6_r7_drw2_merge, "R06_DRW2_NO_RAII_GUARD",
             rep_once(
                 rep_once(GOLDEN_SEAMS_STYLE_C,
                          "        struct PhaseBShiftGuard {",
                          "        { struct PhaseBShiftGuard {"),
                 "        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_};",
                 "        } pb_guard{e, e->at_, e->r_, e->xn_, e->gr_inj_attn_}; }")),
        ]

        for mname, auditor, exp_tag, msrc in seams_mutants:
            errs = auditor(msrc)
            self.assertTrue(
                any(exp_tag in e for e in errs),
                f"Meta-QA FAILED to kill {mname} with tag `{exp_tag}`; got: {errs}",
            )

    # ---- Live Repo Audits (TDD RED before Slice 4/5 implementation) ----
    def test_07_live_repo_r1_r2_u3_g256_r4_3kb(self) -> None:
        errs = audit_r1_r2_u3_g256_r4(U4_PATH.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "Live repo U3_g256 R=4 violations:\n  " + "\n  ".join(errs))

    def test_08_live_repo_r3_r4_wo4_4096_r4_3kb(self) -> None:
        errs = audit_r3_r4_wo4_4096_r4(U4_PATH.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "Live repo inline_{f32,mulsig}_4096_r4 violations:\n  " + "\n  ".join(errs))

    def test_09_live_repo_r5_r6_r7_drw2_merge(self) -> None:
        errs = audit_r5_r6_r7_drw2_merge(SEAMS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "Live repo DRW2 merged prefix / defer combine violations:\n  " + "\n  ".join(errs))

    def test_10_live_repo_r8_r9_b2_keep0_defer(self) -> None:
        errs = audit_r8_r9_b2_keep0_defer(SEAMS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(errs, [], "Live repo B=2 Tik-Tok keep_gpu0 defer violations:\n  " + "\n  ".join(errs))


if __name__ == "__main__":
    unittest.main(verbosity=2)
